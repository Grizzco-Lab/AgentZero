"""Train the IDM on the frame ranges of ``splits.json``.

Every training step takes ``--batch`` windows of ``--clip-len`` frames,
starting at random frames of the training ranges (decoded by DataLoader
workers), and predicts every frame's action (see :mod:`agentzero.idm.model`).
The optimizer is AdamW with a lower learning rate for the pretrained frame
encoder than for the rest, a linear warmup then a cosine decay; the forward
pass runs in bf16.

Every ``--val-every`` steps the model is scored on the validation ranges,
cut into consecutive windows: the loss and a few headline metrics (see
:func:`agentzero.idm.evaluate.evaluate`; frames near a window's edges have
context on one side only, so these are a little worse than
``agentzero-predict`` then ``agentzero-eval``, which average overlapping
windows, weighting each frame by how central it sits). ``last.pt`` is saved
then, and ``best.pt`` when the validation loss is the lowest so far.

Buttons are rare, so each button's pressed frames weigh more in the loss
(``--pos-weight-cap``, see :func:`agentzero.idm.model.button_pos_weight`),
by how rare the button is on the training split. After the last step,
each button's threshold is tuned on the validation windows
(:func:`tune_thresholds`) and saved in ``best.pt`` and ``last.pt``;
metrics with tuned thresholds are optimistic, since the same frames chose
them.

The output folder holds the checkpoints, ``metrics.jsonl`` (one JSON object
per logged training step or validation) and ``args.json``.

Usage::

    uv run agentzero-train [--splits splits.json] [--out runs/NAME]
        [--steps 2000] [--batch 4] [--clip-len 64] [--lr 3e-4]
        [--encoder-lr 1e-4] [--pos-weight-cap 10] [--audio]
        [--pool grid|attention] [--no-motion] [--no-flow]
        [--resume runs/NAME/last.pt]
"""

import argparse
import json
import math
import os
import random
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset, RandomSampler

from agentzero.data.controllable import controllable_mask, read_controllable
from agentzero.data.controller import BUTTON_NAMES
from agentzero.data.dataset import ClipDataset
from agentzero.data.session import load_session
from agentzero.idm.actions import BUTTON_THRESHOLD, decode, gyro_bias, targets
from agentzero.idm.audio import COLUMNS_PER_FRAME, MEL_BANDS, frame_log_mel
from agentzero.idm.evaluate import evaluate
from agentzero.idm.model import (
    AUDIO_DROPOUT,
    CLIP_LEN,
    IDM,
    POS_WEIGHT_CAP,
    IDMConfig,
    button_pos_weight,
    count_parameters,
    idm_loss,
)
from agentzero.idm.split import FrameRange, read_splits

BATCH = 4
"""Clips per step. On an RTX 4070 SUPER (12 GB), 4 x 64 frames at 360p with
gradient checkpointing reserve 7.4 GiB (5.6 GiB allocated) at 1.1 s per step;
6 reserve 9.1 GiB, too close to the limit beside a desktop, and 8 do not fit.
Without checkpointing, 2 fit (7.3 GiB) and run about 15% faster per clip."""

LR = 3e-4
"""Peak learning rate of everything but the pretrained ResNet stages."""

ENCODER_LR = 1e-4
"""Peak learning rate of the pretrained ResNet-18 stages, lower so their
ImageNet features change gently (the stem, pooling and projection learn at
:data:`LR`)."""

WEIGHT_DECAY = 0.05
"""AdamW weight decay, applied to weight matrices and embeddings only."""

THRESHOLD_MIN_PRESSED = 20
"""Pressed validation frames a button needs for its threshold to be tuned;
the others keep :data:`BUTTON_THRESHOLD`."""


class WindowDataset(Dataset):
    """Windows of ``clip_len`` frames inside frame ranges of the sessions.

    Items hold ``frames`` uint8 ``[T, 3, H, W]``, ``mask``, ``buttons``,
    ``sticks`` and ``gyro`` (as :class:`ClipDataset`), and with ``audio``
    also ``mel`` ``[T, COLUMNS_PER_FRAME, MEL_BANDS]`` (zeros without
    sound) and ``has_audio``. ``mask`` is also False on frames where the
    game ignores the controller (:mod:`agentzero.data.controllable`), and
    ``gyro`` has its segment's :func:`~agentzero.idm.actions.gyro_bias`
    removed.
    """

    def __init__(
        self,
        clips: ClipDataset,
        ranges: list[FrameRange],
        stride: int = 1,
        audio: bool = False,
    ):
        """
        Args:
            clips: every segment's clips, with stride 1 (and ``with_audio``
                if ``audio``).
            ranges: the frame ranges windows must stay inside.
            stride: frames between consecutive windows' starts.
            audio: add the per-frame log-mel features.
        """
        self.clips = clips
        self.audio = audio
        segments = {
            (seg.video.parent.name, seg.video.name): k
            for k, seg in enumerate(clips.segments)
        }
        entries = read_controllable()
        self.controllable = [
            torch.from_numpy(
                controllable_mask(
                    seg.video.parent.name, seg.video.name, len(seg.actions), entries
                )
            )
            for seg in clips.segments
        ]
        self.gyro_bias = [
            torch.from_numpy(gyro_bias(seg.actions.gyro, seg.actions.mask))
            for seg in clips.segments
        ]
        self.windows = [
            clips.item_index(segments[(r.session, r.segment)], start)
            for r in ranges
            for start in range(r.start, r.stop - clips.clip_len + 1, stride)
        ]

    def __len__(self) -> int:
        return len(self.windows)

    def segment_indices(self) -> list[int]:
        """Indices (in ``clips.segments``) of the segments windows come from."""
        return sorted({self.clips.locate(w)[0] for w in self.windows})

    def __getitem__(self, index: int) -> dict[str, torch.Tensor]:
        item = self.clips[self.windows[index]]
        k, start = self.clips.locate(self.windows[index])
        keys = ("frames", "buttons", "sticks")
        out = {key: item[key] for key in keys}
        stop = start + len(item["frames"])
        out["mask"] = item["mask"] & self.controllable[k][start:stop]
        out["gyro"] = item["gyro"] - self.gyro_bias[k]
        if self.audio:
            fps = self.clips.segments[k].fps
            frames = len(item["frames"])
            sound = item["audio"]  # padded to exactly frames / fps seconds
            out["has_audio"] = torch.tensor(sound is not None)
            out["mel"] = (
                frame_log_mel(sound, round(sound.shape[1] / frames * fps), frames, fps)
                if sound is not None
                else torch.zeros(frames, COLUMNS_PER_FRAME, MEL_BANDS)
            )
        return out


def button_rates(clips: ClipDataset, ranges: list[FrameRange]) -> torch.Tensor:
    """float ``[22]``: the fraction of frames with controller reports in
    ``ranges`` where each button is pressed."""
    segments = {(seg.video.parent.name, seg.video.name): seg for seg in clips.segments}
    pressed, frames = np.zeros(len(BUTTON_NAMES)), 0
    for r in ranges:
        actions = segments[(r.session, r.segment)].actions
        mask = actions.mask[r.start : r.stop]
        pressed += actions.buttons[r.start : r.stop][mask].sum(0)
        frames += int(mask.sum())
    return torch.tensor(pressed / max(frames, 1), dtype=torch.float32)


def tune_thresholds(
    probs: np.ndarray,
    truth: np.ndarray,
    mask: np.ndarray,
    min_pressed: int = THRESHOLD_MIN_PRESSED,
) -> np.ndarray:
    """Each button's threshold with the best F1 over frames.

    Args:
        probs: float ``[F, 22]``, predicted probabilities.
        truth: bool ``[F, 22]``, pressed buttons.
        mask: bool ``[F]``, frames that count.
        min_pressed: buttons pressed in fewer frames keep
            :data:`BUTTON_THRESHOLD`.

    Returns:
        float32 ``[22]``, thresholds from 0.05 to 0.95 in steps of 0.05.
    """
    candidates = np.arange(1, 20) / 20
    thresholds = np.full(probs.shape[1], BUTTON_THRESHOLD, np.float32)
    p, t = probs[mask], truth[mask]
    for i in range(probs.shape[1]):
        if t[:, i].sum() < min_pressed:
            continue
        predicted = p[:, i, None] > candidates  # [F, candidates]
        hits = (predicted & t[:, i, None]).sum(0)
        f1 = 2 * hits / (predicted.sum(0) + t[:, i].sum())
        thresholds[i] = candidates[f1.argmax()]
    return thresholds


def tune_checkpoint(
    path: Path,
    model: IDM,
    loader: DataLoader,
    device: torch.device,
    pos_weight: torch.Tensor | None,
    log,
) -> None:
    """Tune a checkpoint's button thresholds on ``loader``'s windows
    (:func:`tune_thresholds`), save them in it and log the metrics before
    and after (``split`` ``val-tuned``)."""
    checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    model.load_state_dict(checkpoint["model"])
    model.button_thresholds.fill_(BUTTON_THRESHOLD)
    val, frames = validate(model, loader, device, pos_weight)
    thresholds = tune_thresholds(
        frames["button_probs"], frames["buttons"], frames["mask"]
    )
    model.button_thresholds.copy_(torch.from_numpy(thresholds))
    tuned, _ = validate(model, loader, device, pos_weight)
    checkpoint["model"] = model.state_dict()
    torch.save(checkpoint, path)
    chosen = {
        name: round(float(t), 2)
        for name, t in zip(BUTTON_NAMES, thresholds)
        if t != BUTTON_THRESHOLD
    }
    record = {"step": checkpoint["step"], "split": "val-tuned", "file": path.name}
    log.write(json.dumps(record | {"thresholds": chosen} | tuned) + "\n")
    log.flush()
    print(
        f"{path.name} (step {checkpoint['step']}): thresholds tuned on the "
        f"validation windows {chosen or 'none'}; button F1 "
        f"{val['button_f1']:.3f} -> {tuned['button_f1']:.3f}, onset F1 "
        f"{val['onset_f1']:.3f} -> {tuned['onset_f1']:.3f} (optimistic)"
    )


def lr_factor(step: int, steps: int, warmup: int) -> float:
    """Learning rate multiplier: linear warmup over ``warmup`` steps, then a
    cosine decay to 0 at ``steps``."""
    if step < warmup:
        return (step + 1) / warmup
    progress = (step - warmup) / max(1, steps - warmup)
    return 0.5 * (1 + math.cos(math.pi * min(1.0, progress)))


def make_optimizer(model: IDM, lr: float, encoder_lr: float) -> torch.optim.AdamW:
    """AdamW with the pretrained ResNet stages at ``encoder_lr`` and the rest
    at ``lr``, the stem included (it has to learn motion, which ImageNet
    did not teach it); weight decay only on tensors of two or more
    dimensions (not on biases and norm scales)."""
    groups = []
    pretrained = {id(p) for p in model.encoder.stages.parameters()}
    for is_pretrained, rate in ((True, encoder_lr), (False, lr)):
        params = [
            p for p in model.parameters() if (id(p) in pretrained) == is_pretrained
        ]
        for decay in (True, False):
            chosen = [p for p in params if (p.ndim >= 2) == decay]
            groups.append(
                {
                    "params": chosen,
                    "lr": rate,
                    "base_lr": rate,
                    "weight_decay": WEIGHT_DECAY if decay else 0.0,
                }
            )
    return torch.optim.AdamW(groups, fused=torch.cuda.is_available())


def to_device(batch: dict, device: torch.device) -> dict:
    return {k: v.to(device, non_blocking=True) for k, v in batch.items()}


def forward(model: IDM, batch: dict) -> dict[str, torch.Tensor]:
    """Run the model on a batch under bf16 autocast."""
    with torch.autocast(batch["frames"].device.type, torch.bfloat16):
        return model(batch["frames"], batch.get("mel"), batch.get("has_audio"))


@torch.no_grad()
def validate(
    model: IDM,
    loader: DataLoader,
    device: torch.device,
    pos_weight: torch.Tensor | None = None,
) -> tuple[dict, dict[str, np.ndarray]]:
    """Validation loss and headline metrics over every window of ``loader``.

    Returns:
        The metrics, and every frame's ``button_probs`` ``[F, 22]``,
        true ``buttons`` and ``mask`` (for :func:`tune_thresholds`).
    """
    model.eval()
    thresholds = model.button_thresholds.cpu().numpy()
    sums, windows = {}, 0
    truth = {"buttons": [], "sticks": [], "gyro": []}
    predicted = {"buttons": [], "sticks": [], "gyro": [], "button_probs": []}
    masks = []
    for batch in loader:
        batch = to_device(batch, device)
        outputs = forward(model, batch)
        losses = idm_loss(outputs, targets(batch), batch["mask"], pos_weight)
        n = len(batch["frames"])
        for key, value in losses.items():
            sums[key] = sums.get(key, 0.0) + value.item() * n
        windows += n
        decoded = decode(outputs, thresholds)
        for key, rows in truth.items():
            rows.append(batch[key].flatten(0, 1).cpu().numpy())
        for key, rows in predicted.items():
            rows.append(decoded[key].reshape(-1, *decoded[key].shape[2:]))
        masks.append(batch["mask"].flatten().cpu().numpy())
    model.train()
    truth = {k: np.concatenate(v) for k, v in truth.items()}
    predicted = {k: np.concatenate(v) for k, v in predicted.items()}
    mask = np.concatenate(masks)
    metrics = evaluate(truth, predicted, mask)
    losses = {f"loss_{k}": v / windows for k, v in sums.items()}
    frames = {
        "button_probs": predicted["button_probs"],
        "buttons": truth["buttons"],
        "mask": mask,
    }
    return losses | metrics["summary"], frames


def save(
    path: Path, model, optimizer, step: int, best: float, args, pos_weight
) -> None:
    """Write a checkpoint that :func:`load_model` and ``--resume`` read."""
    torch.save(
        {
            "model": model.state_dict(),
            "config": model.config.to_dict(),
            "optimizer": optimizer.state_dict(),
            "step": step,
            "best_val": best,
            "args": vars(args) | {"out": str(args.out)},
            "button_pos_weight": None if pos_weight is None else pos_weight.tolist(),
        },
        path,
    )


def load_model(path: str | Path, device: str | torch.device = "cpu") -> IDM:
    """Rebuild a trained IDM from a checkpoint, in eval mode."""
    checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    # Checkpoints from before v1 have neither frame differences nor a grid
    config = {"motion": False, "pool": "attention", "flow": False}
    config |= checkpoint["config"]
    model = IDM(IDMConfig(**config), pretrained=False)
    state = checkpoint["model"]
    # Checkpoints from before threshold tuning use the default for all
    state.setdefault("button_thresholds", model.button_thresholds)
    state.setdefault("gyro_bias", model.gyro_bias)
    model.load_state_dict(state)
    return model.to(device).eval()


def main() -> None:
    """Command line entry point."""
    # Let the allocator grow blocks instead of fragmenting memory between the
    # training and validation shapes
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    parser = argparse.ArgumentParser(description="Train the IDM.")
    parser.add_argument("--splits", type=Path, default=Path("splits.json"))
    parser.add_argument("--root", type=Path, help="default: the one in splits.json")
    parser.add_argument("--out", type=Path, help="default runs/idm-<date>-<time>")
    parser.add_argument("--steps", type=int, default=2000)
    parser.add_argument("--batch", type=int, default=BATCH)
    parser.add_argument("--clip-len", type=int, default=CLIP_LEN)
    parser.add_argument("--lr", type=float, default=LR, help="all but the encoder")
    parser.add_argument("--encoder-lr", type=float, default=ENCODER_LR)
    parser.add_argument("--warmup", type=int, default=100, help="steps")
    parser.add_argument(
        "--pos-weight-cap",
        type=float,
        default=POS_WEIGHT_CAP,
        help="largest weight of a rare button's pressed frames (0: all weigh 1)",
    )
    parser.add_argument("--audio", action="store_true", help="also hear the sound")
    parser.add_argument(
        "--pool", default="grid", choices=("grid", "attention"), help="per frame"
    )
    parser.add_argument(
        "--no-flow", action="store_true", help="no cell motion input (v0)"
    )
    parser.add_argument(
        "--no-motion",
        action="store_true",
        help="no frame differences or temporal difference taps in the stem (v0)",
    )
    parser.add_argument(
        "--no-checkpointing",
        action="store_true",
        help="keep activations instead of recomputing them (faster, more memory)",
    )
    parser.add_argument("--workers", type=int, default=8, help="decoding processes")
    parser.add_argument("--log-every", type=int, default=10, help="steps")
    parser.add_argument("--val-every", type=int, default=250, help="steps")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--resume", type=Path, help="checkpoint to continue from")
    args = parser.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    args.out = args.out or Path("runs") / datetime.now().astimezone().strftime(
        "idm-%Y%m%d-%H%M%S"
    )
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "args.json").write_text(
        json.dumps(vars(args), indent=2, default=str) + "\n"
    )

    # Data: sessions named in the split, windows inside its ranges
    splits = read_splits(args.splits)
    root = args.root or Path(splits["root"])
    names = sorted({r.session for part in ("train", "val") for r in splits[part]})
    sessions = [load_session(root / name) for name in names]
    clips = ClipDataset(sessions, args.clip_len, with_audio=args.audio)
    train_set = WindowDataset(clips, splits["train"], 1, args.audio)
    val_set = WindowDataset(clips, splits["val"], args.clip_len, args.audio)
    print(
        f"{len(sessions)} sessions: {len(train_set)} training windows, "
        f"{len(val_set)} validation windows of {args.clip_len} frames"
    )
    rates = button_rates(clips, splits["train"])
    pos_weight = None
    if args.pos_weight_cap > 0:
        pos_weight = button_pos_weight(rates, args.pos_weight_cap)
    print(
        "pressed on the training split (pos_weight): "
        + ", ".join(
            f"{name} {rate:.1%}"
            + ("" if pos_weight is None else f" ({pos_weight[i]:.1f})")
            for i, (name, rate) in enumerate(zip(BUTTON_NAMES, rates.tolist()))
            if rate > 0
        )
    )

    # Model and optimizer
    config = IDMConfig(
        clip_len=args.clip_len,
        audio=args.audio,
        motion=not args.no_motion,
        pool=args.pool,
        flow=not args.no_flow,
    )
    model = IDM(config).to(device)
    model.encoder.checkpointing = not args.no_checkpointing
    # Predictions add back the training sessions' mean gyro bias
    used = train_set.segment_indices()
    bias = torch.stack([train_set.gyro_bias[k] for k in used]).mean(0)
    model.gyro_bias.copy_(bias)
    if pos_weight is not None:
        pos_weight = pos_weight.to(device)
    optimizer = make_optimizer(model, args.lr, args.encoder_lr)
    step, best = 0, math.inf
    if args.resume:
        checkpoint = torch.load(args.resume, map_location="cpu", weights_only=False)
        model.load_state_dict(checkpoint["model"])
        optimizer.load_state_dict(checkpoint["optimizer"])
        step, best = checkpoint["step"], checkpoint["best_val"]
        print(f"resumed from {args.resume} at step {step}")
    params = count_parameters(model)
    print(
        f"parameters: frame encoder {params['encoder'] / 1e6:.1f}M, "
        f"rest {params['rest'] / 1e6:.1f}M, total {params['total'] / 1e6:.1f}M"
    )

    # Random windows, drawn with replacement for exactly the remaining steps
    generator = torch.Generator().manual_seed(args.seed + step)
    sampler = RandomSampler(
        train_set, True, (args.steps - step) * args.batch, generator=generator
    )
    loader_args = {
        "batch_size": args.batch,
        "num_workers": args.workers,
        "pin_memory": True,
        "persistent_workers": args.workers > 0,
    }
    train_loader = DataLoader(train_set, sampler=sampler, drop_last=True, **loader_args)
    val_loader = DataLoader(val_set, **loader_args)

    log = (args.out / "metrics.jsonl").open("a")
    model.train()
    started = last = time.time()
    data_time = 0.0
    sums: dict[str, float] = {}
    print(f"training {args.steps} steps, output in {args.out}")
    for batch in train_loader:
        fetched = time.time()
        data_time += fetched - last
        batch = to_device(batch, device)
        if args.audio:  # audio dropout: sometimes pretend there is no sound
            drop = torch.rand(len(batch["has_audio"]), device=device) < AUDIO_DROPOUT
            batch["has_audio"] = batch["has_audio"] & ~drop
        for group in optimizer.param_groups:
            group["lr"] = group["base_lr"] * lr_factor(step, args.steps, args.warmup)
        losses = idm_loss(
            forward(model, batch), targets(batch), batch["mask"], pos_weight
        )
        optimizer.zero_grad(set_to_none=True)
        losses["total"].backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        step += 1
        for key, value in losses.items():
            sums[key] = sums.get(key, 0.0) + value.item()
        last = time.time()

        if step % args.log_every == 0 or step == args.steps:
            n = args.log_every if step % args.log_every == 0 else step % args.log_every
            elapsed = last - started
            record = {
                "step": step,
                "split": "train",
                "lr": optimizer.param_groups[-1]["lr"],
                "s_per_step": elapsed / n,
                "data_s_per_step": data_time / n,
                "gpu_gib": torch.cuda.max_memory_reserved() / 2**30
                if device.type == "cuda"
                else 0.0,
            } | {f"loss_{k}": v / n for k, v in sums.items()}
            log.write(json.dumps(record) + "\n")
            log.flush()
            eta = (args.steps - step) * record["s_per_step"] / 60
            print(
                f"step {step:5}/{args.steps}  loss {record['loss_total']:.3f} "
                f"(buttons {record['loss_buttons']:.3f} sticks "
                f"{record['loss_sticks']:.3f} gyro {record['loss_gyro']:.3f})  "
                f"lr {record['lr']:.1e}  {record['s_per_step']:.2f} s/step "
                f"(data wait {record['data_s_per_step']:.2f})  "
                f"{record['gpu_gib']:.1f} GiB reserved  eta {eta:.0f} min",
                flush=True,
            )
            sums, data_time, started = {}, 0.0, time.time()

        if step % args.val_every == 0 or step == args.steps:
            val, _ = validate(model, val_loader, device, pos_weight)
            improved = val["loss_total"] < best
            best = min(best, val["loss_total"])
            log.write(json.dumps({"step": step, "split": "val"} | val) + "\n")
            log.flush()
            print(
                f"  val {step:5}: loss {val['loss_total']:.3f}  button F1 "
                f"{val['button_f1']:.3f}  onset F1 {val['onset_f1']:.3f}  stick "
                f"bin acc {val['stick_bin_accuracy']:.3f}  gyro MAE "
                f"{val['gyro_mae']:.3f} corr {val['gyro_corr']:.2f}"
                + ("  (best)" if improved else ""),
                flush=True,
            )
            save(args.out / "last.pt", model, optimizer, step, best, args, pos_weight)
            if improved:
                save(
                    args.out / "best.pt", model, optimizer, step, best, args, pos_weight
                )
            started = last = time.time()

    # Each button's threshold, tuned on the validation windows
    for name in ("best.pt", "last.pt"):
        tune_checkpoint(args.out / name, model, val_loader, device, pos_weight, log)
    log.close()
    print(f"done; best validation loss {best:.3f}; checkpoints in {args.out}")


if __name__ == "__main__":
    main()
