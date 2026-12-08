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

Each training clip is augmented on the GPU (:mod:`agentzero.idm.augment`:
colour, crop and mirror, the same for all its frames; ``--no-augment``
turns it off). ``--freeze N`` keeps the first N pretrained ResNet stages
(1: layer1, 2: layer1 and layer2) as ImageNet trained them; the stem, which
takes the frame differences, keeps learning. Training stops early when the
validation loss has not improved for ``--patience`` validations.

Buttons are rare, so each button's pressed frames weigh more in the loss
(``--pos-weight-cap``, see :func:`agentzero.idm.model.button_pos_weight`),
by how rare the button is on the training split. After the last step,
each button's threshold is tuned on the validation windows
(:func:`tune_thresholds`) and saved in ``best.pt`` and ``last.pt``;
metrics with tuned thresholds are optimistic, since the same frames chose
them.

On the GPU the model is compiled (``torch.compile``, :func:`compile_model`;
``--no-compile`` runs it eagerly): the first step and the first validation
take longer while it compiles, and the first step's time is logged apart
(``split`` ``warmup``). Gradient checkpointing (``--checkpointing``) trades
time for memory; ``auto`` leaves it off for the compiled model, which keeps
few activations anyway, and for the eager one when the GPU has room
(:func:`use_checkpointing`). Without checkpointing, cuDNN times its
convolution algorithms on the first step and keeps the fastest
(``cudnn.benchmark``), whose workspaces take about 1 GiB more. The first
step's peak memory is logged with its time; ``gpu_gib`` then follows the
steady state.

The output folder holds the checkpoints, ``metrics.jsonl`` (one JSON object
per logged training step or validation) and ``args.json``.

Usage::

    uv run agentzero-train [--splits splits.json] [--out runs/NAME]
        [--steps 2000] [--batch 4] [--clip-len 64] [--lr 3e-4]
        [--encoder-lr 1e-4] [--pos-weight-cap 10] [--audio]
        [--pool grid|attention] [--no-motion] [--no-flow] [--no-turn]
        [--no-augment] [--freeze 2] [--dropout 0.2] [--token-dropout 0.1]
        [--component-weight 0.5] [--effect-weight 1] [--patience 4]
        [--accumulate 2] [--checkpointing auto|on|off] [--no-compile]
        [--button-sigma 1] [--burst-gaps] [--turn-window 15]
        [--camera-reset-frames 5] [--resume runs/NAME/last.pt]

The last four are the effect-aware loss options of
:func:`agentzero.idm.model.idm_loss` (off by default): button targets
blurred in time, releases inside a burst of presses left out, the camera
turn also scored averaged over a window, and the frames where Y resets the
camera left out of the aim losses.
"""

import argparse
import functools
import json
import math
import os
import random
import subprocess
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
from torch._inductor import config as inductor_config
from torch.utils.data import DataLoader, Dataset, RandomSampler

from agentzero.data.controllable import controllable_mask, read_controllable
from agentzero.data.controller import BUTTON_NAMES
from agentzero.data.dataset import ClipDataset, exit_with
from agentzero.data.session import load_session, read_sessions
from agentzero.idm.actions import BUTTON_THRESHOLD, decode, gyro_bias, targets
from agentzero.idm.audio import COLUMNS_PER_FRAME, MEL_BANDS, frame_log_mel
from agentzero.idm.augment import augment
from agentzero.idm.evaluate import DEFAULT_MERGE_GAP, MERGE_GAPS, evaluate
from agentzero.idm.model import (
    AUDIO_DROPOUT,
    CLIP_LEN,
    COMPONENT_WEIGHT,
    DROPOUT,
    IDM,
    POS_WEIGHT_CAP,
    TOKEN_DROPOUT,
    IDMConfig,
    button_pos_weight,
    count_parameters,
    idm_loss,
    load_checkpoint,
)
from agentzero.idm.split import FrameRange, read_splits
from agentzero.idm.turn import turn_coef

BATCH = 4
"""Clips per step, run in :data:`ACCUMULATE` forward passes."""

ACCUMULATE = 2
"""Forward passes each step's clips are split into, their gradients summed
(the frame encoder's BatchNorm layers keep ImageNet's statistics, so the
split does not change the step). On an RTX 4070 SUPER (12 GB, the desktop
holding 3 GiB), compiled and without checkpointing, 2 clips of 64 frames at
360p per pass make the fastest step; 4 per pass are slower and reserve
8.6 GiB, which ran out of memory beside the desktop; 1 per pass (``4``)
is nearly as fast in 3.5 GiB, for a GPU with less room (doc/idm.md, Training)."""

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

WORKERS = 4
"""DataLoader decoding processes. Each holds decoders and a few clips in
memory (about 0.5 GiB); 4 keep up with the GPU (0.7 s per step) and leave the
desktop room."""

NICE = 10
"""CPU priority increment training and long predictions start with, so the
desktop stays responsive (their IO also runs at idle priority)."""

FREEZE = 0
"""Pretrained ResNet stages kept frozen by default."""

PATIENCE = 4
"""Validations without a new best loss before training stops."""

CHECKPOINTING = "auto"
"""Gradient checkpointing by default: ``auto`` (:func:`use_checkpointing`),
``on`` or ``off``."""

NO_CHECKPOINTING_GIB = 1.5
"""GPU memory (GiB) eager training needs without checkpointing, besides the
activations (:data:`NO_CHECKPOINTING_GIB_PER_CLIP`): weights, optimizer
state, workspace, and a margin for the desktop."""

NO_CHECKPOINTING_GIB_PER_CLIP = 4.0
"""GPU memory (GiB) the activations of one clip of :data:`CLIP_LEN` frames
at 360p take in eager training without checkpointing (2 clips: 8.2 GiB
allocated)."""

GIB = 2**30


class WindowDataset(Dataset):
    """Windows of ``clip_len`` frames inside frame ranges of the sessions.

    Items hold ``frames`` uint8 ``[T, 3, H, W]``, ``mask``, ``buttons``,
    ``sticks`` and ``gyro`` (as :class:`ClipDataset`), and with ``audio``
    also ``mel`` ``[T, COLUMNS_PER_FRAME, MEL_BANDS]`` (zeros without
    sound) and ``has_audio``. ``mask`` is also False on frames where the
    game ignores the controller (:mod:`agentzero.data.controllable`), and
    ``gyro`` has its segment's :func:`~agentzero.idm.actions.gyro_bias`
    removed. ``turn_coef`` ``[3]`` is the session's camera turn fit
    (:func:`~agentzero.idm.turn.turn_coef`), NaN without one.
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
        sessions = read_sessions()
        self.turn_coef = []
        for seg in clips.segments:
            coef = turn_coef(seg.video.parent.name, sessions)
            self.turn_coef.append(
                torch.full((3,), torch.nan) if coef is None else torch.from_numpy(coef)
            )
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
        out["turn_coef"] = self.turn_coef[k]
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
    component_weight: float = COMPONENT_WEIGHT,
    effect_weight: float = 1.0,
    loss_options: dict | None = None,
) -> None:
    """Tune a checkpoint's button thresholds on ``loader``'s windows
    (:func:`tune_thresholds`), save them in it and log the metrics before
    and after (``split`` ``val-tuned``)."""
    checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    model.load_state_dict(checkpoint["model"])
    model.button_thresholds.fill_(BUTTON_THRESHOLD)
    setup = (model, loader, device, pos_weight, component_weight, effect_weight)
    val, frames = validate(*setup, loss_options)
    thresholds = tune_thresholds(
        frames["button_probs"], frames["buttons"], frames["mask"]
    )
    model.button_thresholds.copy_(torch.from_numpy(thresholds))
    tuned, _ = validate(*setup, loss_options)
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


def yield_to_desktop() -> None:
    """Lower this process's CPU priority by :data:`NICE` and its IO priority
    to idle (``ionice -c3``, skipped when unavailable); on Windows, its
    priority class to below normal. DataLoader workers started afterwards
    inherit both."""
    if hasattr(os, "nice"):
        os.nice(NICE)
    else:  # Windows
        import ctypes

        kernel32 = ctypes.windll.kernel32
        below_normal = 0x4000  # BELOW_NORMAL_PRIORITY_CLASS
        kernel32.SetPriorityClass(kernel32.GetCurrentProcess(), below_normal)
    try:
        subprocess.run(
            ["ionice", "-c3", "-p", str(os.getpid())], check=False, capture_output=True
        )
    except OSError:
        pass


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
    dimensions (not on biases and norm scales). Frozen parameters are left
    out."""
    groups = []
    pretrained = {id(p) for p in model.encoder.stages.parameters()}
    for is_pretrained, rate in ((True, encoder_lr), (False, lr)):
        params = [
            p
            for p in model.parameters()
            if (id(p) in pretrained) == is_pretrained and p.requires_grad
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


def use_checkpointing(
    choice: str, clips: int, free: float | None, compiled: bool
) -> bool:
    """Whether to recompute the frame encoder's activations in the backward
    pass (:attr:`agentzero.idm.model.FrameEncoder.checkpointing`).

    Args:
        choice: ``on``, ``off`` or ``auto``: off for a compiled model, whose
            graph already recomputes the cheap activations instead of
            keeping them (2 clips per pass: 4.0 GiB allocated without
            checkpointing, 4.4 with it, and 17% slower); for an eager one,
            on unless the GPU has ``free`` bytes for
            :data:`NO_CHECKPOINTING_GIB` plus
            :data:`NO_CHECKPOINTING_GIB_PER_CLIP` per clip of a part.
        clips: clips per forward pass (``--batch`` / ``--accumulate``).
        free: free GPU memory in bytes, None on the CPU (which does not
            checkpoint on ``auto``).
        compiled: whether the model runs compiled (:func:`compile_model`).
    """
    if choice != "auto":
        return choice == "on"
    if free is None or compiled:
        return False
    needed = NO_CHECKPOINTING_GIB + NO_CHECKPOINTING_GIB_PER_CLIP * clips
    return free / GIB < needed


def compile_model(model: IDM) -> None:
    """Compile the model in place (:meth:`torch.nn.Module.compile`), for
    fixed shapes: training and validation each compile once per batch shape
    and mode. The parameters and state dict keys stay those of the plain
    model, so checkpoints load into an uncompiled one (:func:`load_model`).
    Inductor compiles in this process: its default pool of a process per
    core stays alive for the whole run beside a desktop."""
    inductor_config.compile_threads = 1
    model.compile(dynamic=False)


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
    component_weight: float = COMPONENT_WEIGHT,
    effect_weight: float = 1.0,
    loss_options: dict | None = None,
) -> tuple[dict, dict[str, np.ndarray]]:
    """Validation loss and headline metrics over every window of ``loader``,
    both per counted frame (v1 averaged the loss over windows, including
    those without a counted frame, which made it look about half as large).
    ``loss_options`` are :func:`~agentzero.idm.model.idm_loss`'s
    effect-aware options, as in training.

    Returns:
        The metrics, and every frame's ``button_probs`` ``[F, 22]``,
        true ``buttons`` and ``mask`` (for :func:`tune_thresholds`).
    """
    model.eval()
    thresholds = model.button_thresholds.cpu().numpy()
    roll = model.config.roll
    sums, counted = {}, 0
    truth = {"buttons": [], "sticks": [], "gyro": [], "turn_coef": []}
    predicted = {"buttons": [], "sticks": [], "gyro": [], "button_probs": []}
    if model.config.turn:
        predicted["turn"] = []
    masks = []
    for batch in loader:
        batch = to_device(batch, device)
        outputs = forward(model, batch)
        losses = idm_loss(
            outputs,
            targets(batch),
            batch["mask"],
            pos_weight,
            component_weight,
            roll,
            effect_weight,
            **(loss_options or {}),
        )
        # The losses are means over the batch's counted frames
        n = int(batch["mask"].sum())
        for key, value in losses.items():
            sums[key] = sums.get(key, 0.0) + value.item() * n
        counted += n
        decoded = decode(outputs, thresholds, roll)
        t = batch["frames"].shape[1]
        batch["turn_coef"] = batch["turn_coef"][:, None].expand(-1, t, -1)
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
    losses = {f"loss_{k}": v / max(counted, 1) for k, v in sums.items()}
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
    """Rebuild a trained IDM from a checkpoint, in eval mode (one saved on
    Linux loads on Windows too: :func:`~agentzero.idm.model.load_checkpoint`)."""
    checkpoint = load_checkpoint(path)
    # Checkpoints from before v1 have neither frame differences nor a grid,
    # and those from before v2 no turn heads, and they trained roll
    config = {
        "motion": False,
        "pool": "attention",
        "flow": False,
        "turn": False,
        "roll": True,
    }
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
    parser.add_argument("--batch", type=int, default=BATCH, help="clips per step")
    parser.add_argument(
        "--accumulate",
        type=int,
        default=ACCUMULATE,
        help="run each step's clips in this many parts (less memory, same step)",
    )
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
    parser.add_argument("--no-turn", action="store_true", help="no camera turn heads")
    parser.add_argument(
        "--no-augment", action="store_true", help="no colour, crop or mirroring"
    )
    parser.add_argument(
        "--freeze", type=int, default=FREEZE, help="pretrained ResNet stages frozen"
    )
    parser.add_argument("--dropout", type=float, default=DROPOUT, help="transformer")
    parser.add_argument(
        "--token-dropout", type=float, default=TOKEN_DROPOUT, help="frame tokens"
    )
    parser.add_argument(
        "--component-weight",
        type=float,
        default=COMPONENT_WEIGHT,
        help="weight of gyro yaw and right stick x within their groups",
    )
    parser.add_argument(
        "--effect-weight",
        type=float,
        default=1.0,
        help="multiplies the camera turn and consistency losses (0: off)",
    )
    parser.add_argument(
        "--button-sigma",
        type=float,
        default=0.0,
        help="blur the button targets in time by a Gaussian of this many frames",
    )
    parser.add_argument(
        "--burst-gaps",
        action="store_true",
        help="releases inside a burst of presses (evaluate.MERGE_GAPS) cost nothing",
    )
    parser.add_argument(
        "--turn-window",
        type=int,
        default=0,
        help="also a loss on the camera turn averaged over this many frames",
    )
    parser.add_argument(
        "--camera-reset-frames",
        type=int,
        default=0,
        help="leave the aim of frames while Y resets the camera and this many "
        "after out of the loss (5 measured)",
    )
    parser.add_argument(
        "--patience",
        type=int,
        default=PATIENCE,
        help="validations without a new best before stopping (0: never)",
    )
    parser.add_argument(
        "--checkpointing",
        choices=("auto", "on", "off"),
        default=CHECKPOINTING,
        help="recompute the frame encoder's activations (less memory, slower); "
        "auto: only when the GPU lacks room",
    )
    parser.add_argument(
        "--no-compile", action="store_true", help="run the model without torch.compile"
    )
    parser.add_argument(
        "--workers", type=int, default=WORKERS, help="decoding processes"
    )
    parser.add_argument("--log-every", type=int, default=10, help="steps")
    parser.add_argument("--val-every", type=int, default=250, help="steps")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--resume", type=Path, help="checkpoint to continue from")
    args = parser.parse_args()
    yield_to_desktop()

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
        turn=not args.no_turn,
        dropout=args.dropout,
        token_dropout=args.token_dropout,
    )
    model = IDM(config).to(device)
    parts = max(1, args.batch // args.accumulate)
    compiled = device.type == "cuda" and not args.no_compile
    free = torch.cuda.mem_get_info()[0] if device.type == "cuda" else None
    model.encoder.checkpointing = use_checkpointing(
        args.checkpointing, parts, free, compiled
    )
    # The shapes never change, so cuDNN can time its convolution algorithms
    # once and keep the fastest: 7% faster steps, for workspaces that take
    # about 1 GiB more (compiled, 2 clips per pass: 7.6 instead of 6.1 GiB
    # reserved), chosen from what is free then. Not with checkpointing,
    # whose savings they would undo (eager: 5.7 instead of 3.8 GiB allocated)
    torch.backends.cudnn.benchmark = not model.encoder.checkpointing
    print(
        f"{parts} clips per forward pass, gradient checkpointing "
        + ("on" if model.encoder.checkpointing else "off")
        + f" ({args.checkpointing}"
        + ("" if free is None else f", {free / GIB:.1f} GiB free")
        + ")"
    )
    for stage in model.encoder.stages[: args.freeze]:
        stage.requires_grad_(False)
    # Predictions add back the training sessions' mean gyro bias
    used = train_set.segment_indices()
    bias = torch.stack([train_set.gyro_bias[k] for k in used]).mean(0)
    model.gyro_bias.copy_(bias)
    if pos_weight is not None:
        pos_weight = pos_weight.to(device)
    loss_options = {
        "button_sigma": args.button_sigma,
        "merge_gaps": torch.tensor(
            [MERGE_GAPS.get(name, DEFAULT_MERGE_GAP) for name in BUTTON_NAMES],
            device=device,
        )
        if args.burst_gaps
        else None,
        "turn_window": args.turn_window,
        "reset_frames": args.camera_reset_frames,
    }
    optimizer = make_optimizer(model, args.lr, args.encoder_lr)
    step, best = 0, math.inf
    if args.resume:
        checkpoint = torch.load(args.resume, map_location="cpu", weights_only=False)
        model.load_state_dict(checkpoint["model"])
        optimizer.load_state_dict(checkpoint["optimizer"])
        step, best = checkpoint["step"], checkpoint["best_val"]
        print(f"resumed from {args.resume} at step {step}")
    if compiled:
        compile_model(model)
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
        "worker_init_fn": functools.partial(exit_with, os.getpid()),
    }
    train_loader = DataLoader(train_set, sampler=sampler, drop_last=True, **loader_args)
    # Validation runs one part's worth of clips at a time, like training
    val_args = loader_args | {"batch_size": max(1, args.batch // args.accumulate)}
    val_loader = DataLoader(val_set, **val_args)

    log = (args.out / "metrics.jsonl").open("a")
    model.train()
    augmenter = torch.Generator(device).manual_seed(args.seed + step)
    stale = 0  # validations since the last new best
    started = last = time.time()
    first_step = step + 1  # timed apart: it compiles and starts the workers
    data_time, timed = 0.0, 0  # timed: steps since started
    sums: dict[str, float] = {}
    print(f"training {args.steps} steps, output in {args.out}")
    for batch in train_loader:
        fetched = time.time()
        data_time += fetched - last
        batch = to_device(batch, device)
        if not args.no_augment:
            batch = augment(batch, augmenter)
        if args.audio:  # audio dropout: sometimes pretend there is no sound
            drop = torch.rand(len(batch["has_audio"]), device=device) < AUDIO_DROPOUT
            batch["has_audio"] = batch["has_audio"] & ~drop
        for group in optimizer.param_groups:
            group["lr"] = group["base_lr"] * lr_factor(step, args.steps, args.warmup)
        optimizer.zero_grad(set_to_none=True)
        # Forward and backward in --accumulate parts, their gradients summed
        losses = {}
        parts = [
            {k: v[i :: args.accumulate] for k, v in batch.items()}
            for i in range(args.accumulate)
        ]
        for part in parts:
            part_losses = idm_loss(
                forward(model, part),
                targets(part),
                part["mask"],
                pos_weight,
                args.component_weight,
                effect_weight=args.effect_weight,
                **loss_options,
            )
            (part_losses["total"] / len(parts)).backward()
            for key, value in part_losses.items():
                losses[key] = losses.get(key, 0.0) + value.detach() / len(parts)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        step += 1
        for key, value in losses.items():
            sums[key] = sums.get(key, 0.0) + value.item()
        last = time.time()
        timed += 1
        if step == first_step:
            warmup = last - started
            record = {"step": step, "split": "warmup", "s": warmup}
            if device.type == "cuda":
                # Compiling and cuDNN's algorithm search held more on this
                # step than training needs: give it back, and measure from here
                record["gpu_gib"] = torch.cuda.max_memory_reserved() / GIB
                torch.cuda.empty_cache()
                torch.cuda.reset_peak_memory_stats()
            log.write(json.dumps(record) + "\n")
            print(
                f"first step in {warmup:.0f} s"
                + (" (compiling the model)" if compiled else ""),
                flush=True,
            )
            started, data_time, timed = last, 0.0, 0

        if step % args.log_every == 0 or step == args.steps:
            n = args.log_every if step % args.log_every == 0 else step % args.log_every
            elapsed = last - started
            record = {
                "step": step,
                "split": "train",
                "lr": optimizer.param_groups[-1]["lr"],
                "s_per_step": elapsed / max(timed, 1),
                "data_s_per_step": data_time / max(timed, 1),
                "gpu_gib": torch.cuda.max_memory_reserved() / GIB
                if device.type == "cuda"
                else 0.0,
                "gpu_allocated_gib": torch.cuda.max_memory_allocated() / GIB
                if device.type == "cuda"
                else 0.0,
            } | {f"loss_{k}": v / n for k, v in sums.items()}
            log.write(json.dumps(record) + "\n")
            log.flush()
            eta = (args.steps - step) * record["s_per_step"] / 60
            print(
                f"step {step:5}/{args.steps}  loss {record['loss_total']:.3f} "
                f"(buttons {record['loss_buttons']:.3f} sticks "
                f"{record['loss_sticks']:.3f} gyro {record['loss_gyro']:.3f} "
                f"turn {record.get('loss_turn', 0):.3f} consistency "
                f"{record.get('loss_consistency', 0):.3f})  "
                f"lr {record['lr']:.1e}  {record['s_per_step']:.2f} s/step "
                f"(data wait {record['data_s_per_step']:.2f})  "
                f"{record['gpu_gib']:.1f} GiB reserved  eta {eta:.0f} min",
                flush=True,
            )
            sums, data_time, timed, started = {}, 0.0, 0, time.time()

        if step % args.val_every == 0 or step == args.steps:
            validating = time.time()
            val, _ = validate(
                model,
                val_loader,
                device,
                pos_weight,
                args.component_weight,
                args.effect_weight,
                loss_options,
            )
            improved = val["loss_total"] < best
            best = min(best, val["loss_total"])
            stale = 0 if improved else stale + 1
            log.write(json.dumps({"step": step, "split": "val"} | val) + "\n")
            log.flush()
            print(
                f"  val {step:5}: loss {val['loss_total']:.3f}  button F1 "
                f"{val['button_f1']:.3f}  onset F1 {val['onset_f1']:.3f}  stick "
                f"bin acc {val['stick_bin_accuracy']:.3f}  gyro MAE "
                f"{val['gyro_mae']:.3f} r pitch/yaw {val['gyro_corr_pitch']:.2f}/"
                f"{val['gyro_corr_yaw']:.2f}  rx r {val['right_stick_x_corr']:.2f}"
                + (
                    f"  turn r x/y {val['turn_corr_x']:.2f}/{val['turn_corr_y']:.2f}"
                    if "turn_corr_x" in val
                    else ""
                )
                + ("  (best)" if improved else "")
                + f"  ({time.time() - validating:.0f} s)",
                flush=True,
            )
            save(args.out / "last.pt", model, optimizer, step, best, args, pos_weight)
            if improved:
                save(
                    args.out / "best.pt", model, optimizer, step, best, args, pos_weight
                )
            if device.type == "cuda":  # likewise for the validation shapes
                torch.cuda.empty_cache()
            started = last = time.time()
            timed = 0
            if args.patience and stale >= args.patience:
                print(f"stopping: no new best in {stale} validations", flush=True)
                break

    # Each button's threshold, tuned on the validation windows
    for name in ("best.pt", "last.pt"):
        tune_checkpoint(
            args.out / name,
            model,
            val_loader,
            device,
            pos_weight,
            log,
            args.component_weight,
            args.effect_weight,
            loss_options,
        )
    log.close()
    print(f"done; best validation loss {best:.3f}; checkpoints in {args.out}")


if __name__ == "__main__":
    main()
