"""The policy trained on cached tokens: its per-frame layers frozen at an
IDM's weights.

A policy started from an IDM (:func:`~agentzero.policy.model.init_from_idm`)
whose frame encoder and cell motion stay frozen sees, for every frame, a
token no training changes: the IDM's frame vector two frames earlier plus
the cell motion (:func:`agentzero.policy.corpus.policy_tokens`).
``agentzero-label-corpus`` keeps them while it labels (its IDM pass
computes them anyway), for the top-player corpus's jobs and, with
``--sessions``, for the player's own job sessions. Training then runs the
causal transformer and the heads only (12.7M parameters) on windows of
those tokens: a pass over hours of video takes minutes instead of hours,
without decoding. The tokens are fixed, so there is no picture
augmentation; token dropout and dropout remain.

Two stages, the plan's stages 2 and 3:

- ``--corpus``: the IDM's labels of the corpus's jobs (those its index
  still lists: dives marked since the labelling are left out), inside
  waves only: button probabilities as soft targets (calibrated, see
  :func:`calibrated`), the decoded sticks, gyro and camera turn (the IDM's
  actions are in our controller's units at our settings, so the player's
  own camera turn fit applies to them);
- without it: the player's own job sessions (the train part of
  ``--splits``) with their true controller input, from ``--init-idm`` or,
  to fine-tune, from a first stage's checkpoint (``--init``).

Both validate on the player's own held-out sessions (the val part, true
input), which is what the policy should play like, and stop early on that
loss. The checkpoint is an ordinary policy's
(:func:`~agentzero.policy.model.load_policy`), frame encoder included, so
``agentzero-policy-eval`` and ``agentzero-play`` run it on video as any
other.

Usage::

    uv run agentzero-policy-tokens --init-idm runs/v4/best.pt --corpus
        [--cache .cache/corpus/v4] --out runs/policy/v1-azu [--steps N]
    uv run agentzero-policy-tokens --init runs/policy/v1-azu/best.pt
        --out runs/policy/v1 [--steps N]
"""

import argparse
import json
import math
import random
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset, RandomSampler

from agentzero.corpus.store import read_segments
from agentzero.data.controller import BUTTON_NAMES
from agentzero.data.session import find_sessions, load_session, practice_sessions
from agentzero.idm.actions import targets
from agentzero.idm.model import COMPONENT_WEIGHT, button_pos_weight, idm_loss
from agentzero.idm.split import read_splits
from agentzero.idm.train import (
    GIB,
    PATIENCE,
    lr_factor,
    to_device,
    tune_thresholds,
    yield_to_desktop,
)
from agentzero.policy.actions import LEAD_FRAMES
from agentzero.policy.corpus import CACHE, CORPUS
from agentzero.policy.data import session_tracks, window_starts
from agentzero.policy.model import Policy, PolicyConfig, init_from_idm, load_policy
from agentzero.policy.train import MIN_CONTEXT, forward, make_optimizer, save, validate
from agentzero.refresh import ROOT, is_recording


@dataclass
class TokenTrack:
    """A video's tokens and the action at each frame."""

    name: str
    tokens: np.ndarray
    """float16 ``[F, d_model]``: each frame's token (the first frames have
    none; ``ranges`` start after them)."""
    mask: np.ndarray
    """bool ``[F]``: frames whose action counts."""
    buttons: np.ndarray
    """``[F, 22]``: bool, or float32, the IDM's probabilities."""
    sticks: np.ndarray
    """float32 ``[F, 4]`` raw."""
    gyro: np.ndarray
    """float32 ``[F, 3]`` degrees per frame, rest bias removed."""
    bias: np.ndarray
    """float32 ``[3]``: the removed bias."""
    turn_coef: np.ndarray
    """float32 ``[3]``: the camera turn fit, NaN without one."""
    ranges: list[tuple[int, int]]
    """Frame ranges windows (and their targets) stay inside."""


def idm_pos_weight(run: Path) -> np.ndarray:
    """float ``[22]``: the weight each button's pressed frames had in the
    loss of the IDM trained in ``run`` (its ``args.json``: the split's
    training frames, the cap), recomputed as its trainer did."""
    args = json.loads((run / "args.json").read_text())
    cap = args.get("pos_weight_cap", 10.0)
    if not cap:
        return np.ones(len(BUTTON_NAMES), np.float32)
    splits = read_splits(Path(args["splits"]))
    root = Path(args.get("root") or splits["root"])
    pressed, frames = np.zeros(len(BUTTON_NAMES)), 0
    loaded = {}
    for r in splits["train"]:
        if r.session not in loaded:
            loaded[r.session] = load_session(root / r.session)
        actions = loaded[r.session].segment(r.segment).actions
        mask = actions.mask[r.start : r.stop]
        pressed += actions.buttons[r.start : r.stop][mask].sum(0)
        frames += int(mask.sum())
    rates = torch.tensor(pressed / max(frames, 1), dtype=torch.float32)
    return button_pos_weight(rates, cap).numpy()


def calibrated(probs: np.ndarray, pos_weight: np.ndarray) -> np.ndarray:
    """An IDM's button probabilities as probabilities: trained with each
    button's pressed frames weighing ``pos_weight``, it overstates the odds
    of a press by that factor (the weighted loss is least at odds ``w p /
    (1 - p)``), so the odds are divided by it."""
    q = probs.astype(np.float32)
    return q / np.maximum(q + pos_weight * (1 - q), 1e-6)


def corpus_tracks(
    cache: Path,
    turn_coef: np.ndarray,
    bias: np.ndarray,
    pos_weight: np.ndarray | None = None,
    jobs: set[str] | None = None,
) -> list:
    """One track per labelled corpus job under ``cache`` (``<video
    id>/job-NN.npz``, see :func:`agentzero.policy.corpus.save_job`), only
    those named in ``jobs`` (``<video id>/job-NN``) when given: frames with a
    token inside a wave count; the button probabilities are the soft
    targets, :func:`calibrated` with the labelling IDM's ``pos_weight`` when
    given."""
    tracks = []
    for path in sorted(cache.glob("*/job-*.npz")):
        if path.parent.name == "sessions":
            continue
        if jobs is not None and f"{path.parent.name}/{path.stem}" not in jobs:
            continue
        data = np.load(path)
        first = int(np.argmax(data["valid"]))
        tracks.append(
            TokenTrack(
                name=f"{path.parent.name}/{path.stem}",
                tokens=data["tokens"],
                mask=data["in_wave"],
                buttons=data["button_probs"].astype(np.float32)
                if pos_weight is None
                else calibrated(data["button_probs"], pos_weight),
                sticks=data["sticks"],
                gyro=data["gyro"],
                bias=bias,
                turn_coef=turn_coef,
                ranges=[(first, len(data["valid"]))],
            )
        )
    return tracks


def session_token_tracks(sessions, ranges, cache: Path) -> list[TokenTrack]:
    """The job sessions' tracks (:func:`~agentzero.policy.data.session_tracks`)
    with their tokens from ``cache`` (``<session>/<segment stem>.npz``)."""
    tracks = []
    for track in session_tracks(sessions, ranges):
        session, video = track.name.split("/")
        data = np.load(cache / session / f"{Path(video).stem}.npz")
        first = int(np.argmax(data["valid"]))
        frames = min(len(track.mask), len(data["valid"]))
        tracks.append(
            TokenTrack(
                name=track.name,
                tokens=data["tokens"][:frames],
                mask=track.mask[:frames],
                buttons=track.buttons[:frames],
                sticks=track.sticks[:frames],
                gyro=track.gyro[:frames],
                bias=track.bias,
                turn_coef=track.turn_coef,
                ranges=[
                    (max(a, first), min(b, frames))
                    for a, b in track.ranges
                    if min(b, frames) > max(a, first)
                ],
            )
        )
    return tracks


class TokenWindows(Dataset):
    """Windows of tokens with the actions ``lead`` frames later, as
    :class:`~agentzero.policy.data.PolicyWindows` gives frames."""

    def __init__(
        self,
        tracks: list[TokenTrack],
        length: int,
        lead: int,
        stride: int = 1,
        min_context: int = 0,
    ):
        if lead < 1:
            raise ValueError("lead must be at least 1: the frames would show it")
        self.tracks = tracks
        self.length = length
        self.lead = lead
        self.min_context = min_context
        self.windows = [
            (k, start)
            for k, track in enumerate(tracks)
            for start in window_starts(track.ranges, length, lead, stride)
        ]

    def __len__(self) -> int:
        return len(self.windows)

    def __getitem__(self, index: int) -> dict[str, torch.Tensor]:
        k, start = self.windows[index]
        track = self.tracks[k]
        target = np.arange(start, start + self.length) + self.lead
        mask = track.mask[target].copy()
        mask[: max(0, self.min_context - 1)] = False
        return {
            "tokens": torch.from_numpy(track.tokens[start : start + self.length]),
            "mask": torch.from_numpy(mask),
            "buttons": torch.from_numpy(track.buttons[target]),
            "sticks": torch.from_numpy(track.sticks[target]),
            "gyro": torch.from_numpy(track.gyro[target]),
            "turn_coef": torch.from_numpy(track.turn_coef),
            "frame_index": torch.arange(start, start + self.length),
            "target_index": torch.from_numpy(target),
        }


def token_rates(tracks: list[TokenTrack]) -> torch.Tensor:
    """float ``[22]``: each button's pressed share (mean probability) over
    the counted frames of the tracks' ranges."""
    pressed, frames = 0.0, 0
    for track in tracks:
        for start, stop in track.ranges:
            mask = track.mask[start:stop]
            pressed = pressed + track.buttons[start:stop][mask].sum(0)
            frames += int(mask.sum())
    return torch.as_tensor(pressed / max(frames, 1), dtype=torch.float32)


def main() -> None:
    """Command line entry point."""
    parser = argparse.ArgumentParser(
        description="Train the policy's transformer on cached tokens."
    )
    parser.add_argument("--splits", type=Path, default=Path("splits.json"))
    parser.add_argument("--cache", type=Path, help="default .cache/corpus/<idm run>")
    parser.add_argument("--out", type=Path, required=True)
    start = parser.add_mutually_exclusive_group(required=True)
    start.add_argument("--init-idm", type=Path, help="IDM checkpoint to start from")
    start.add_argument("--init", type=Path, help="policy checkpoint to continue")
    parser.add_argument(
        "--corpus", action="store_true", help="train on the corpus's IDM labels"
    )
    parser.add_argument(
        "--corpus-dir", type=Path, default=CORPUS, help="its segments.jsonl"
    )
    parser.add_argument("--steps", type=int, default=4000)
    parser.add_argument("--batch", type=int, default=32, help="windows per step")
    parser.add_argument("--context", type=int, default=64)
    parser.add_argument("--lead", type=int, default=LEAD_FRAMES)
    parser.add_argument("--min-context", type=int, default=MIN_CONTEXT)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--warmup", type=int, default=200)
    parser.add_argument("--dropout", type=float, default=0.2)
    parser.add_argument("--token-dropout", type=float, default=0.1)
    parser.add_argument("--pos-weight-cap", type=float, default=10.0)
    parser.add_argument("--component-weight", type=float, default=COMPONENT_WEIGHT)
    parser.add_argument("--val-every", type=int, default=250)
    parser.add_argument("--patience", type=int, default=PATIENCE)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    yield_to_desktop()
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    splits = read_splits(args.splits)
    root = Path(splits["root"])
    if any(is_recording(p) for p in find_sessions(root)):
        raise SystemExit("the studio is recording; no GPU work")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if args.init_idm is not None:
        idm = torch.load(args.init_idm, map_location="cpu", weights_only=False)
        run = args.init_idm.resolve().parent.name
        # The IDM's sizes: its per-frame layers made the tokens
        sizes = ("d_model", "layers", "heads", "mlp_ratio", "height", "width")
        sizes += ("motion", "pool", "flow", "turn")
        config = PolicyConfig(
            context=args.context,
            dropout=args.dropout,
            token_dropout=args.token_dropout,
            lead=args.lead,
            **{k: v for k, v in idm["config"].items() if k in sizes},
        )
        model = Policy(config, pretrained=False)
        counts = init_from_idm(model, idm)
        print(f"from {args.init_idm}: {counts['copied']} tensors copied")
    else:
        saved = torch.load(args.init, map_location="cpu", weights_only=False)
        run = Path(saved["args"]["cache"]).name if saved["args"].get("cache") else None
        run = run or Path(saved["args"]["init_idm"]).parent.name
        model = load_policy(args.init)
        if model.config.lead != args.lead:
            raise SystemExit(f"{args.init} predicts {model.config.lead} frames ahead")
        print(f"from {args.init} (step {saved['step']})")
    args.cache = args.cache or CACHE / run
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "args.json").write_text(json.dumps(vars(args), indent=2, default=str))

    practice = practice_sessions()
    names = sorted({r.session for p in ("train", "val") for r in splits[p]} - practice)
    sessions = [load_session(root / name) for name in names]
    own_train = session_token_tracks(sessions, splits["train"], args.cache / "sessions")
    val_tracks = session_token_tracks(sessions, splits["val"], args.cache / "sessions")
    bias = np.mean([t.bias for t in own_train], 0).astype(np.float32)
    coefs = [t.turn_coef for t in own_train if not np.isnan(t.turn_coef).any()]
    coef = np.mean(coefs, 0).astype(np.float32)
    if args.corpus:
        # The labels' IDM: runs/<the cache's name>
        weight = idm_pos_weight(ROOT / "runs" / args.cache.name)
        print(
            "labels calibrated for the IDM's button weights: "
            + ", ".join(f"{n} {w:.1f}" for n, w in zip(BUTTON_NAMES, weight) if w != 1),
            flush=True,
        )
        # The corpus's index as it is now: dives marked since are left out
        jobs = {
            f"{job['id']}/job-{job['job']:02d}"
            for job in read_segments(args.corpus_dir / "segments.jsonl")
        }
        train_tracks = corpus_tracks(args.cache, coef, bias, weight, jobs)
        labelled = len(list(args.cache.glob("*/job-*.npz")))
        print(
            f"{len(train_tracks)} of {labelled} labelled jobs in the index "
            "(dives left out)",
            flush=True,
        )
    else:
        train_tracks = own_train
    train_set = TokenWindows(train_tracks, args.context, args.lead, 1, args.min_context)
    val_set = TokenWindows(
        val_tracks, args.context, args.lead, args.context, args.min_context
    )
    counted = sum(int(t.mask.sum()) for t in train_tracks)
    print(
        f"{len(train_tracks)} training tracks "
        f"({'corpus, IDM labels' if args.corpus else 'own job sessions'}), "
        f"{counted / 30 / 3600:.2f} h counted; {len(train_set)} training windows, "
        f"{len(val_set)} validation windows; lead {args.lead} frames",
        flush=True,
    )
    rates = token_rates(train_tracks)
    pos_weight = (
        button_pos_weight(rates, args.pos_weight_cap).to(device)
        if args.pos_weight_cap > 0
        else None
    )
    if args.init_idm is not None:
        model.gyro_bias.copy_(torch.from_numpy(bias))
        model.turn_coef.copy_(torch.from_numpy(coef))
    for part in (model.encoder, model.flow):
        if part is not None:
            part.requires_grad_(False)
    model.to(device)
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"trainable parameters: {trainable / 1e6:.1f}M (frame encoder frozen)")
    optimizer = make_optimizer(model, args.lr, args.lr)

    generator = torch.Generator().manual_seed(args.seed)
    sampler = RandomSampler(
        train_set, True, args.steps * args.batch, generator=generator
    )
    train_loader = DataLoader(train_set, args.batch, sampler=sampler, drop_last=True)
    val_loader = DataLoader(val_set, 64)
    log = (args.out / "metrics.jsonl").open("a")
    model.train()
    best, stale = math.inf, 0
    started = time.time()
    sums, timed = {}, 0
    print(f"training {args.steps} steps, output in {args.out}", flush=True)
    for step, batch in enumerate(train_loader, 1):
        batch = to_device(batch, device)
        for group in optimizer.param_groups:
            group["lr"] = group["base_lr"] * lr_factor(
                step - 1, args.steps, args.warmup
            )
        optimizer.zero_grad(set_to_none=True)
        losses = idm_loss(
            forward(model, batch),
            targets(batch),
            batch["mask"],
            pos_weight,
            args.component_weight,
        )
        losses["total"].backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        timed += 1
        for key, value in losses.items():
            sums[key] = sums.get(key, 0.0) + value.item()
        if step % 50 == 0 or step == args.steps:
            gpu = device.type == "cuda"
            record = {
                "step": step,
                "split": "train",
                "lr": optimizer.param_groups[-1]["lr"],
                "s_per_step": (time.time() - started) / timed,
                "gpu_gib": torch.cuda.max_memory_reserved() / GIB if gpu else 0.0,
            } | {f"loss_{k}": v / timed for k, v in sums.items()}
            log.write(json.dumps(record) + "\n")
            log.flush()
            if step % 250 == 0 or step == args.steps:
                print(
                    f"step {step:5}/{args.steps}  loss {record['loss_total']:.3f} "
                    f"(buttons {record['loss_buttons']:.3f} sticks "
                    f"{record['loss_sticks']:.3f} gyro {record['loss_gyro']:.3f} "
                    f"turn {record.get('loss_turn', 0):.3f})  "
                    f"{record['s_per_step'] * 1000:.0f} ms/step",
                    flush=True,
                )
            started, sums, timed = time.time(), {}, 0
        if step % args.val_every == 0 or step == args.steps:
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
                f"{val.get('turn_corr_y', 0):.2f}" + ("  (best)" if improved else ""),
                flush=True,
            )
            save(args.out / "last.pt", model, optimizer, step, best, args)
            if improved:
                save(args.out / "best.pt", model, optimizer, step, best, args)
            if args.patience and stale >= args.patience:
                print(f"no better loss in {stale} validations; stopping", flush=True)
                break
            started = time.time()

    saved = torch.load(args.out / "best.pt", map_location="cpu", weights_only=False)
    model.load_state_dict(saved["model"])
    _, frames = validate(model, val_loader, device, pos_weight, args.component_weight)
    thresholds = tune_thresholds(
        frames["button_probs"], frames["buttons"] > 0.5, frames["mask"]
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
