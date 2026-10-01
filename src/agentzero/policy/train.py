"""Behaviour cloning of the policy on the player's job sessions.

Stage 1 of the plan in ``doc/agentzero-whiteboard.html``: windows of
``--context`` past frames from the job sessions of the ``train`` part of
``splits.json`` (practice sessions are left out), each position scored on
the true action ``--lead`` frames after it (see :mod:`agentzero.policy.data`)
with the IDM's loss (:func:`agentzero.idm.model.idm_loss`: buttons,
sticks, gyro, camera turn and the turn consistency). The ``val`` part's job
sessions validate.

The network starts from an IDM checkpoint (``--init-idm``, e.g.
``runs/v3/best.pt``): its frame encoder already knows how the picture moves
and what the HUD shows, which a policy trained on an hour and a half of
play could not learn from scratch. ``--freeze N`` keeps the first N ResNet
stages fixed (as the IDM's recipe, 2), ``--freeze-encoder`` the whole
per-frame part, so only the causal transformer and the heads learn
(faster, less memory, and the only choice once the per-frame tokens are
cached).

The defaults are sized for a smoke test (300 steps, a validation every 100
over a sample of the validation windows); a real run sets ``--steps`` and
``--val-windows`` (0: all). The rest follows the IDM's trainer
(:mod:`agentzero.idm.train`): AdamW with a lower rate for the pretrained
ResNet stages, warmup then cosine, bf16, augmentation on the GPU, button
weights by rarity, early stopping after ``--patience`` validations without
a better loss, thresholds tuned on the validation windows at the end,
``nice`` and idle IO priority. It refuses to use the GPU while the studio
records (a ``session.json`` under the dataset root without
``stopped_at_unix_ms``).

On the GPU the model is compiled, and ``--checkpointing auto`` decides as
the IDM's :func:`~agentzero.idm.train.use_checkpointing` does: off when
compiled, eagerly (``--no-compile``) on unless the GPU has room (two windows
without it did not fit in the 8.3 GiB a desktop leaves on a 12 GB card).
Loader workers end with the trainer, however it ends
(:func:`~agentzero.data.dataset.exit_with`).

Usage::

    uv run agentzero-policy-train --init-idm runs/v3/best.pt
        [--splits splits.json] [--out runs/policy/NAME] [--steps 300]
        [--batch 4] [--accumulate 2] [--context 64] [--lead 6]
        [--min-context 16] [--freeze 2 | --freeze-encoder] [--patience 4]
        [--checkpointing auto|on|off] [--no-compile]
"""

import argparse
import functools
import json
import math
import os
import random
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, RandomSampler, Subset

from agentzero.data.controller import BUTTON_NAMES
from agentzero.data.dataset import exit_with
from agentzero.data.session import find_sessions, load_session, skipped_sessions
from agentzero.idm.actions import decode, targets
from agentzero.idm.augment import augment
from agentzero.idm.evaluate import evaluate
from agentzero.idm.model import COMPONENT_WEIGHT, button_pos_weight, idm_loss
from agentzero.idm.split import read_splits
from agentzero.idm.train import (
    CHECKPOINTING,
    GIB,
    PATIENCE,
    WEIGHT_DECAY,
    compile_model,
    lr_factor,
    to_device,
    tune_thresholds,
    use_checkpointing,
    yield_to_desktop,
)
from agentzero.policy.actions import LEAD_FRAMES
from agentzero.policy.data import PolicyWindows, button_rates, session_tracks
from agentzero.policy.model import (
    HISTORY,
    Policy,
    PolicyConfig,
    init_from_idm,
    load_policy,
)
from agentzero.refresh import is_recording

MIN_CONTEXT = 16
"""Positions with fewer frames of context are not scored: live, the policy
always has a full window, and the first frames of a window cannot know
what is going on (half a second in, it can)."""

WORKERS = 4
"""Decoding processes for the training windows, as the IDM's trainer
(each holds 0.5 to 1 GB of RAM); the validation windows are decoded in the
main process, so ``--workers`` is all there are."""


def forward(model: Policy, batch: dict) -> dict[str, torch.Tensor]:
    """Run the policy on a batch under bf16 autocast: on its ``frames``, or
    on its ``tokens`` when the per-frame parts are frozen and their tokens
    cached (:mod:`agentzero.policy.tokens`)."""
    if "tokens" in batch:
        scene = batch["scene"].float() if "scene" in batch else None
        tokens = batch["tokens"].float()
        if "cells" in batch and getattr(model, "cell_proj", None) is not None:
            tokens = model.fold_cells(tokens, batch["cells"].float())
        with torch.autocast(batch["tokens"].device.type, torch.bfloat16):
            return model.temporal(tokens, scene)
    with torch.autocast(batch["frames"].device.type, torch.bfloat16):
        return model(batch["frames"], HISTORY)


def make_optimizer(
    model: Policy, lr: float, encoder_lr: float, weight_decay: float = WEIGHT_DECAY
):
    """AdamW: the pretrained ResNet stages at ``encoder_lr``, the rest at
    ``lr``; weight decay on matrices only; frozen parameters left out."""
    pretrained = {id(p) for p in model.encoder.stages.parameters()}
    groups = []
    for is_pretrained, rate in ((True, encoder_lr), (False, lr)):
        for decay in (True, False):
            params = [
                p
                for p in model.parameters()
                if p.requires_grad
                and (id(p) in pretrained) == is_pretrained
                and (p.ndim >= 2) == decay
            ]
            if params:
                groups.append(
                    {
                        "params": params,
                        "lr": rate,
                        "base_lr": rate,
                        "weight_decay": weight_decay if decay else 0.0,
                    }
                )
    return torch.optim.AdamW(groups, fused=torch.cuda.is_available())


@torch.no_grad()
def validate(
    model: Policy,
    loader: DataLoader,
    device: torch.device,
    pos_weight: torch.Tensor | None,
    component_weight: float = COMPONENT_WEIGHT,
    consistency_weight: float = 1.0,
) -> tuple[dict, dict[str, np.ndarray]]:
    """Loss per counted position and :func:`agentzero.idm.evaluate.evaluate`'s
    headline metrics over ``loader``'s windows, the effect-aware ones among
    them (the windows' frames run on, so a press cut by a window's edge
    counts twice), and the copycat scores (:func:`copycat_metrics`) of the
    positions ``lead`` frames or more into their window.

    Returns:
        The metrics, and every position's ``button_probs``, true
        ``buttons`` and ``mask`` (for threshold tuning).
    """
    model.eval()
    thresholds = model.button_thresholds.cpu().numpy()
    lead = model.config.lead
    sums, counted = {}, 0
    truth = {"buttons": [], "sticks": [], "gyro": [], "turn_coef": []}
    predicted = {"buttons": [], "sticks": [], "gyro": [], "button_probs": []}
    if model.config.turn:
        predicted["turn"] = []
    now = {"buttons": [], "sticks": [], "gyro": []}
    masks, seen = [], []
    for batch in loader:
        batch = to_device(batch, device)
        outputs = forward(model, batch)
        losses = idm_loss(
            outputs,
            targets(batch),
            batch["mask"],
            pos_weight,
            component_weight,
            consistency_weight=consistency_weight,
        )
        n = int(batch["mask"].sum())
        for key, value in losses.items():
            sums[key] = sums.get(key, 0.0) + value.item() * n
        counted += n
        decoded = decode(outputs, thresholds)
        t = batch["mask"].shape[1]
        batch["turn_coef"] = batch["turn_coef"][:, None].expand(-1, t, -1)
        for key, rows in truth.items():
            rows.append(batch[key].flatten(0, 1).cpu().numpy())
        for key, rows in predicted.items():
            rows.append(decoded[key].reshape(-1, *decoded[key].shape[2:]))
        masks.append(batch["mask"].flatten().cpu().numpy())
        # The action of the frame each position sees: its target lead
        # frames before, in the same window
        for key, rows in now.items():
            shifted = torch.zeros_like(batch[key])
            shifted[:, lead:] = batch[key][:, :-lead]
            rows.append(shifted.flatten(0, 1).cpu().numpy())
        known = torch.arange(t, device=device) >= lead
        seen.append(known.expand(len(batch["mask"]), -1).flatten().cpu().numpy())
    model.train()
    truth = {k: np.concatenate(v) for k, v in truth.items()}
    # Soft targets (the IDM's probabilities on the corpus) count as pressed
    # past one half
    truth["buttons"] = truth["buttons"] > 0.5
    predicted = {k: np.concatenate(v) for k, v in predicted.items()}
    mask = np.concatenate(masks)
    metrics = evaluate(truth, predicted, mask, effect=True)
    now = {k: np.concatenate(v) for k, v in now.items()}
    now["buttons"] = now["buttons"] > 0.5  # (the corpus's are probabilities)
    copycat = copycat_metrics(truth, now, predicted, mask & np.concatenate(seen))
    losses = {f"loss_{k}": v / max(counted, 1) for k, v in sums.items()}
    frames = {
        "button_probs": predicted["button_probs"],
        "buttons": truth["buttons"],
        "mask": mask,
    }
    summary = {k: v for k, v in metrics["summary"].items() if not isinstance(v, dict)}
    return losses | summary | copycat | {"frames": int(mask.sum())}, frames


def copycat_metrics(truth, now, predicted, mask) -> dict[str, float]:
    """:func:`~agentzero.policy.evaluate.copycat_scores` (the buttons the
    target changes from the frame seen, guessed right; the left stick's and
    the turn's partial r with the target beyond the frame seen) and, among
    those buttons, the share of presses (``keyframe_onset_recall``) and of
    releases (``keyframe_release_recall``) guessed."""
    from agentzero.policy.evaluate import PRESS_BUTTONS, copycat_scores

    scores = copycat_scores(truth, now, predicted, mask)
    cols = [BUTTON_NAMES.index(name) for name in PRESS_BUTTONS]
    target = truth["buttons"][:, cols].astype(bool)
    before = now["buttons"][:, cols] > 0.5
    guess = predicted["buttons"][:, cols].astype(bool)
    onset = target & ~before & mask[:, None]
    release = ~target & before & mask[:, None]
    scores["keyframe_onset_recall"] = float(guess[onset].mean()) if onset.any() else 0.0
    scores["keyframe_release_recall"] = (
        float((~guess[release]).mean()) if release.any() else 0.0
    )
    return scores


def save(
    path: Path, model: Policy, optimizer, step: int, best: float, args, **extra
) -> None:
    """Write a checkpoint that :func:`agentzero.policy.model.load_policy`
    reads; ``extra`` entries go along."""
    torch.save(
        {
            "model": model.state_dict(),
            "config": model.config.to_dict(),
            "optimizer": optimizer.state_dict(),
            "step": step,
            "best_val": best,
            "args": {
                k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()
            },
        }
        | extra,
        path,
    )


def spread(dataset, count: int, seed: int = 0):
    """At most ``count`` of ``dataset``'s items, evenly spread (all for 0)."""
    if count <= 0 or count >= len(dataset):
        return dataset
    return Subset(dataset, np.linspace(0, len(dataset) - 1, count).astype(int).tolist())


def main() -> None:
    """Command line entry point."""
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    parser = argparse.ArgumentParser(description="Train the policy (stage 1, BC).")
    parser.add_argument("--splits", type=Path, default=Path("splits.json"))
    parser.add_argument("--root", type=Path, help="default: the one in splits.json")
    parser.add_argument("--out", type=Path, help="default runs/policy/<date>-<time>")
    parser.add_argument("--init-idm", type=Path, help="IDM checkpoint to start from")
    parser.add_argument(
        "--init-policy",
        type=Path,
        help="policy checkpoint to start from instead (e.g. one trained on "
        "cached tokens, to fine-tune its frame encoder too)",
    )
    parser.add_argument("--steps", type=int, default=300)
    parser.add_argument("--batch", type=int, default=4, help="windows per step")
    parser.add_argument("--accumulate", type=int, default=2, help="parts per step")
    parser.add_argument("--context", type=int, default=64, help="frames per window")
    parser.add_argument("--lead", type=int, default=LEAD_FRAMES, help="frames")
    parser.add_argument("--min-context", type=int, default=MIN_CONTEXT)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--encoder-lr", type=float, default=1e-4)
    parser.add_argument("--warmup", type=int, default=50, help="steps")
    parser.add_argument("--freeze", type=int, default=2, help="ResNet stages frozen")
    parser.add_argument(
        "--freeze-encoder", action="store_true", help="train the transformer only"
    )
    parser.add_argument("--dropout", type=float, default=0.2)
    parser.add_argument("--token-dropout", type=float, default=0.1)
    parser.add_argument("--pos-weight-cap", type=float, default=10.0)
    parser.add_argument("--component-weight", type=float, default=COMPONENT_WEIGHT)
    parser.add_argument("--no-augment", action="store_true")
    parser.add_argument(
        "--checkpointing",
        choices=("auto", "on", "off"),
        default=CHECKPOINTING,
        help="recompute encoder activations (auto: when the GPU lacks room)",
    )
    parser.add_argument("--no-compile", action="store_true")
    parser.add_argument("--workers", type=int, default=WORKERS)
    parser.add_argument("--log-every", type=int, default=10)
    parser.add_argument("--val-every", type=int, default=100)
    parser.add_argument(
        "--val-windows", type=int, default=64, help="validation windows (0: all)"
    )
    parser.add_argument(
        "--patience",
        type=int,
        default=PATIENCE,
        help="validations without a better loss before stopping (0: never)",
    )
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--cpu", action="store_true", help="never use the GPU")
    args = parser.parse_args()
    yield_to_desktop()
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    splits = read_splits(args.splits)
    root = args.root or Path(splits["root"])
    use_gpu = torch.cuda.is_available() and not args.cpu
    recording = [p.name for p in find_sessions(root) if is_recording(p)]
    if use_gpu and recording:
        raise SystemExit(f"the studio is recording {recording}; no GPU work")
    device = torch.device("cuda" if use_gpu else "cpu")
    # One level down: the studio's Predictor lists runs/*/best.pt as IDMs
    args.out = args.out or Path("runs/policy") / datetime.now().astimezone().strftime(
        "%Y%m%d-%H%M%S"
    )
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "args.json").write_text(json.dumps(vars(args), indent=2, default=str))

    # Job sessions only: practice sessions train the IDM, not the policy
    left_out = skipped_sessions()
    names = sorted({r.session for p in ("train", "val") for r in splits[p]} - left_out)
    sessions = [load_session(root / name) for name in names]
    train_tracks = session_tracks(sessions, splits["train"])
    val_tracks = session_tracks(sessions, splits["val"])
    train_set = PolicyWindows(
        train_tracks, args.context, args.lead, 1, args.min_context
    )
    val_all = PolicyWindows(
        val_tracks, args.context, args.lead, args.context, args.min_context
    )
    val_set = spread(val_all, args.val_windows)
    print(
        f"{len(train_tracks)} training and {len(val_tracks)} validation segments "
        f"(job sessions); {len(train_set)} training windows, {len(val_set)} of "
        f"{len(val_all)} validation windows of {args.context} frames; "
        f"lead {args.lead} frames"
    )
    rates = button_rates(train_tracks)
    pos_weight = (
        button_pos_weight(rates, args.pos_weight_cap).to(device)
        if args.pos_weight_cap > 0
        else None
    )

    config = PolicyConfig(
        context=args.context,
        dropout=args.dropout,
        token_dropout=args.token_dropout,
        lead=args.lead,
    )
    model = Policy(config, pretrained=args.init_idm is None)
    if args.init_policy:
        started_from = load_policy(args.init_policy)
        if started_from.config.lead != args.lead:
            raise SystemExit(
                f"{args.init_policy} predicts {started_from.config.lead} frames ahead"
            )
        model.load_state_dict(started_from.state_dict())
        print(f"from {args.init_policy}")
    elif args.init_idm:
        idm = torch.load(args.init_idm, map_location="cpu", weights_only=False)
        counts = init_from_idm(model, idm)
        print(
            f"from {args.init_idm}: {counts['copied']} tensors copied, "
            f"{counts['kept']} kept"
        )
    bias = np.mean([train_tracks[k].bias for k in train_set.track_indices()], 0)
    model.gyro_bias.copy_(torch.from_numpy(bias))
    coefs = [t.turn_coef for t in train_tracks if not np.isnan(t.turn_coef).any()]
    if coefs:  # one fit per game settings: the sessions share it
        model.turn_coef.copy_(torch.from_numpy(np.mean(coefs, 0)))
    model.to(device)
    compiled = device.type == "cuda" and not args.no_compile
    parts = max(1, args.batch // args.accumulate)
    free = torch.cuda.mem_get_info()[0] if device.type == "cuda" else None
    model.encoder.checkpointing = use_checkpointing(
        args.checkpointing, parts, free, compiled
    )
    print(
        f"{parts} windows per forward pass, gradient checkpointing "
        + ("on" if model.encoder.checkpointing else "off")
        + f" ({args.checkpointing}"
        + ("" if free is None else f", {free / GIB:.1f} GiB free")
        + ")"
    )
    if args.freeze_encoder:
        model.encoder.requires_grad_(False)
        if model.flow is not None:
            model.flow.requires_grad_(False)
    for stage in model.encoder.stages[: args.freeze]:
        stage.requires_grad_(False)
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"trainable parameters: {trainable / 1e6:.1f}M")
    optimizer = make_optimizer(model, args.lr, args.encoder_lr)
    if compiled:
        compile_model(model)

    generator = torch.Generator().manual_seed(args.seed)
    sampler = RandomSampler(
        train_set, True, args.steps * args.batch, generator=generator
    )
    loader_args = {
        "num_workers": args.workers,
        "pin_memory": device.type == "cuda",
        "persistent_workers": args.workers > 0,
        "worker_init_fn": functools.partial(exit_with, os.getpid()),
    }
    train_loader = DataLoader(
        train_set, args.batch, sampler=sampler, drop_last=True, **loader_args
    )
    val_loader = DataLoader(val_set, parts, pin_memory=loader_args["pin_memory"])

    log = (args.out / "metrics.jsonl").open("a")
    augmenter = torch.Generator(device).manual_seed(args.seed)
    model.train()
    step, best, stale = 0, math.inf, 0
    started = last = time.time()
    data_time, timed, sums = 0.0, 0, {}
    print(f"training {args.steps} steps, output in {args.out}", flush=True)
    for batch in train_loader:
        data_time += time.time() - last
        batch = to_device(batch, device)
        if not args.no_augment:
            batch = augment(batch, augmenter)
        for group in optimizer.param_groups:
            group["lr"] = group["base_lr"] * lr_factor(step, args.steps, args.warmup)
        optimizer.zero_grad(set_to_none=True)
        losses = {}
        for i in range(args.accumulate):
            part = {k: v[i :: args.accumulate] for k, v in batch.items()}
            part_losses = idm_loss(
                forward(model, part),
                targets(part),
                part["mask"],
                pos_weight,
                args.component_weight,
            )
            (part_losses["total"] / args.accumulate).backward()
            for key, value in part_losses.items():
                losses[key] = losses.get(key, 0.0) + value.detach() / args.accumulate
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        step += 1
        for key, value in losses.items():
            sums[key] = sums.get(key, 0.0) + value.item()
        last = time.time()
        timed += 1
        if step == 1:
            record = {"step": 1, "split": "warmup", "s": last - started}
            log.write(json.dumps(record) + "\n")
            print(
                f"first step in {last - started:.0f} s"
                + (" (compiling)" if compiled else ""),
                flush=True,
            )
            started, data_time, timed, sums = last, 0.0, 0, {}
            continue
        if step % args.log_every == 0 or step == args.steps:
            gpu = device.type == "cuda"
            record = {
                "step": step,
                "split": "train",
                "lr": optimizer.param_groups[-1]["lr"],
                "s_per_step": (last - started) / max(timed, 1),
                "data_s_per_step": data_time / max(timed, 1),
                "gpu_gib": torch.cuda.max_memory_reserved() / GIB if gpu else 0.0,
                "gpu_allocated_gib": torch.cuda.max_memory_allocated() / GIB
                if gpu
                else 0.0,
            } | {f"loss_{k}": v / max(timed, 1) for k, v in sums.items()}
            log.write(json.dumps(record) + "\n")
            log.flush()
            print(
                f"step {step:5}/{args.steps}  loss {record['loss_total']:.3f} "
                f"(buttons {record['loss_buttons']:.3f} sticks "
                f"{record['loss_sticks']:.3f} gyro {record['loss_gyro']:.3f} "
                f"turn {record.get('loss_turn', 0):.3f})  "
                f"{record['s_per_step']:.2f} s/step (data wait "
                f"{record['data_s_per_step']:.2f})  {record['gpu_gib']:.1f} GiB "
                f"reserved, {record['gpu_allocated_gib']:.1f} allocated",
                flush=True,
            )
            started, data_time, timed, sums = time.time(), 0.0, 0, {}
        if step % args.val_every == 0 or step == args.steps:
            validating = time.time()
            val, _ = validate(
                model, val_loader, device, pos_weight, args.component_weight
            )
            improved = val["frames"] > 0 and val["loss_total"] < best
            best = val["loss_total"] if improved else best
            stale = 0 if improved else stale + 1
            log.write(json.dumps({"step": step, "split": "val"} | val) + "\n")
            log.flush()
            print(
                f"  val {step:5}: loss {val['loss_total']:.3f}  button F1 "
                f"{val['button_f1']:.3f}  onset F1 {val['onset_f1']:.3f}  "
                f"turn r x/y {val.get('turn_corr_x', 0):.2f}/"
                f"{val.get('turn_corr_y', 0):.2f}  ({val['frames']} positions, "
                f"{time.time() - validating:.0f} s)" + ("  (best)" if improved else ""),
                flush=True,
            )
            save(args.out / "last.pt", model, optimizer, step, best, args)
            if improved:
                save(args.out / "best.pt", model, optimizer, step, best, args)
            if args.patience and stale >= args.patience:
                print(f"no better loss in {stale} validations; stopping", flush=True)
                break
            started = last = time.time()
            timed, data_time = 0, 0.0

    # Button thresholds with the best F1 on the validation windows
    if not (args.out / "best.pt").is_file():
        log.close()
        return
    saved = torch.load(args.out / "best.pt", map_location="cpu", weights_only=False)
    model.load_state_dict(saved["model"])
    _, frames = validate(model, val_loader, device, pos_weight, args.component_weight)
    thresholds = tune_thresholds(
        frames["button_probs"], frames["buttons"], frames["mask"]
    )
    model.button_thresholds.copy_(torch.from_numpy(thresholds))
    saved["model"] = model.state_dict()
    torch.save(saved, args.out / "best.pt")
    tuned = {
        name: round(float(t), 2)
        for name, t in zip(BUTTON_NAMES, thresholds)
        if t != 0.5
    }
    log.write(json.dumps({"step": saved["step"], "split": "thresholds"} | tuned) + "\n")
    log.close()
    print(f"done; best validation loss {best:.3f} (step {saved['step']}); {args.out}")


if __name__ == "__main__":
    main()
