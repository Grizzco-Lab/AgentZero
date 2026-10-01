"""Training the state encoder on the frame store.

Windows of :data:`~agentzero.state.model.CONTEXT` frames (1.6 s at 10 Hz)
are read from the store's entries (:class:`StoreWindows`: the frames from
``frames.mp4``, the targets from :func:`agentzero.state.targets.entry_targets`
and the ink maps from ``ink.npz``), batched by DataLoader workers, and
the model is trained on every frame of every window (the temporal module
is causal, so each frame's heads see its past only). The frames get a
brightness and contrast jitter on the GPU (:func:`jitter`); no flip (the
HUD's place matters) and no crop (the ink map is per patch).

**Splits.** The player's sessions follow ``splits.json``: the ``val``
sessions are held out whole (they are also the probes' held-out jobs);
the corpus's videos are held out by ``--hold-out`` (every n-th video in
id order, 2 of 26 by default), reported as ``val_azu``. Entries without an
own icon still train: their ``egg_in_hand``, ``own_down`` and the events
on them are NaN and simply do not count.

**Sound and classes** (v2). ``--audio`` gives the model each frame's
sound (:mod:`agentzero.state.audio`, ``audio.npz`` of the entries that
have it; a window's sound is dropped at a rate of ``--audio-drop`` and its
level moved by up to :data:`AUDIO_GAIN_DB`, so that the model also works
without it and at another volume); ``--classes DIR`` the class targets of
the store-wide pass (:mod:`agentzero.state.classes`, ``classes.npz`` per
entry and ``groups.json`` in ``DIR``). ``--distill W`` adds W times the
frame encoder's drift from a frozen copy of the pretrained backbone
(:func:`~agentzero.state.model.distill_loss`): v1 lost what the frozen
features knew of the next turn.

**Logging.** ``metrics.jsonl`` in ``--out`` (``train`` rows with
``loss_total``, ``lr``, ``s_per_step`` and each part; ``val`` and
``val_azu`` rows with the loss, each binary head's AUC, the regression
heads' MAE and the class heads' accuracy), ``args.json`` with ``steps``,
``last.pt`` every validation and ``best.pt`` on the best ``val`` loss
(the Pipeline reads them as it reads the IDM's). The run ends with
``done;`` lines, the runner's result.

Usage::

    uv run agentzero-state-train --out runs/state/v1 [--store runs/state-store]
        [--steps 10000] [--batch 8] [--workers 4] [--val-every 500]
        [--lr 3e-4 --backbone-lr 5e-5] [--no-checkpointing] [--hold-out 13]
        [--limit-windows N]  # a smoke test
"""

import argparse
import functools
import json
import os
import random
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset, RandomSampler
from torchcodec.decoders import VideoDecoder

from agentzero.data.dataset import exit_with
from agentzero.idm.split import read_splits
from agentzero.idm.train import yield_to_desktop
from agentzero.state import targets as T
from agentzero.state.audio import FLOOR_DB, load_frames_audio
from agentzero.state.classes import load_classes, read_groups
from agentzero.state.model import (
    AUDIO_SHAPE,
    CLASS_HEADS,
    CLASS_KEYS,
    CONTEXT,
    REGRESSION_HEADS,
    WEAPON_CLASSES,
    FrameEncoder,
    StateConfig,
    StateEncoder,
    distill_loss,
    lr_factor,
    save_checkpoint,
    state_loss,
)
from agentzero.state.objectness import OBJECTS, load_objects
from agentzero.state.store import STORE, read_index
from agentzero.state.targets import INK
from agentzero.state.weapons import frame_weapons

PATIENCE = 6
"""Validations without a better ``val`` loss before training stops."""

JITTER = 0.15
"""Largest brightness and contrast change of a window."""

AUDIO_GAIN_DB = 6.0
"""Largest level change of a window's sound."""

INPUT_KEYS = ("frames", "ink", "objects", "audio", "audio_ok", "weapon_in")
"""A batch's inputs and dense maps; the rest are the heads' targets."""


class StoreWindows(Dataset):
    """Windows of ``context`` store frames with their targets. Each entry's
    targets and ink maps are read in the worker that first needs them and
    kept there (the main process holds only the window list, so spawned
    workers, on Windows, start light)."""

    def __init__(
        self,
        store: Path,
        rows: list[dict],
        context: int,
        stride: int,
        objects: Path = OBJECTS,
        ink: Path = INK,
        audio: bool = False,
        classes: Path | None = None,
        groups: int = 0,
        weapons: dict | None = None,
    ):
        self.store = store
        self.objects = objects
        self.ink = ink
        self.audio = audio
        self.classes = classes
        self.groups = groups
        self.weapons = weapons
        self.context = context
        self.entries = []
        self.windows = []
        for row in rows:
            entry = store / row["name"]
            if not (entry / "ink.npz").is_file():
                continue
            k = len(self.entries)
            self.entries.append((entry, row.get("own_icon"), row["name"]))
            self.windows += [
                (k, s) for s in range(0, row["frames"] - context + 1, stride)
            ]
        self._decoders: dict[int, VideoDecoder] = {}
        self._data: dict[int, tuple] = {}

    def __len__(self) -> int:
        return len(self.windows)

    def data(self, k: int) -> tuple:
        """An entry's targets (with its class targets when asked for), ink
        maps, objectness maps (None without) and sound (None without)."""
        if k not in self._data:
            entry, own, name = self.entries[k]
            ink = np.load(entry / "ink.npz")["ink"]
            targets = T.entry_targets(entry, own, self.ink)
            if self.classes is not None:
                got = load_classes(self.classes / name, len(ink), self.groups)
                if got is None:
                    got = {
                        "class_map": np.full(
                            (len(ink), *ink.shape[1:3]), 255, np.uint8
                        ),
                        "present": np.full((len(ink), self.groups), np.nan, np.float32),
                        "nearest": np.full(
                            (len(ink), self.groups, 3), np.nan, np.float32
                        ),
                    }
                got["present"] = got["present"].astype(np.float16)  # kept small
                got["nearest"] = got["nearest"].astype(np.float16)
                targets.update(got)
            if self.weapons is not None:
                meta = json.loads((entry / "meta.json").read_text())
                held = frame_weapons(
                    self.weapons.get(name, {}),
                    meta.get("waves", []),
                    np.load(entry / "signals.npz")["t_s"],
                )
                targets["weapon"] = np.where(held >= 0, held, np.nan).astype(np.float32)
            sound = None
            if self.audio:
                t_s = np.load(entry / "signals.npz")["t_s"]
                sound = load_frames_audio(entry, t_s)
                if sound is not None:
                    sound = sound.astype(np.float16)
            self._data[k] = (
                targets,
                ink,
                load_objects(self.objects / name, len(ink)),
                sound,
            )
        return self._data[k]

    def __getitem__(self, index: int) -> dict:
        k, start = self.windows[index]
        entry, _, _ = self.entries[k]
        targets, ink, objects, sound = self.data(k)
        if k not in self._decoders:
            self._decoders[k] = VideoDecoder(
                str(entry / "frames.mp4"), seek_mode="exact", num_ffmpeg_threads=1
            )
        stop = min(start + self.context, len(ink))
        frames = self._decoders[k].get_frames_in_range(start, stop).data
        extra = {}
        if self.weapons is not None:
            held = targets["weapon"][start:stop]
            extra["weapon_in"] = torch.from_numpy(
                np.where(np.isnan(held), len(WEAPON_CLASSES), held).astype(np.int64)
            )
        if self.audio:
            if sound is None:
                extra["audio"] = torch.full((stop - start, *AUDIO_SHAPE), FLOOR_DB)
                extra["audio_ok"] = torch.zeros(stop - start, dtype=torch.bool)
            else:
                extra["audio"] = torch.from_numpy(sound[start:stop].astype(np.float32))
                extra["audio_ok"] = torch.ones(stop - start, dtype=torch.bool)
        return {
            **extra,
            "frames": frames,
            "ink": torch.from_numpy(ink[start:stop]),
            "objects": torch.from_numpy(
                objects[start:stop]
                if objects is not None
                else np.full((stop - start, *ink.shape[1:3]), np.nan, np.float32)
            ),
            **{
                key: torch.from_numpy(
                    value[start:stop].astype(np.float32)
                    if value.dtype == np.float16
                    else value[start:stop]
                )
                for key, value in targets.items()
            },
        }


def split_rows(
    index: list[dict], splits_path: Path, hold_out: int
) -> dict[str, list[dict]]:
    """``train``, ``val`` (the player's held-out sessions) and ``val_azu``
    (held-out corpus videos) rows of the store's index."""
    splits = (
        read_splits(splits_path) if splits_path.is_file() else {"train": [], "val": []}
    )
    val_sessions = {r.session for r in splits["val"]}
    train_sessions = {r.session for r in splits["train"]}
    videos = sorted(
        {row["name"].split("/")[0] for row in index if row["kind"] == "job"}
    )
    held = set(videos[hold_out - 1 :: hold_out]) if hold_out else set()
    out: dict[str, list[dict]] = {"train": [], "val": [], "val_azu": []}
    for row in index:
        if row["kind"] == "session":
            if row["session"] in val_sessions:
                out["val"].append(row)
            elif row["session"] in train_sessions or not train_sessions:
                out["train"].append(row)
        elif row["name"].split("/")[0] in held:
            out["val_azu"].append(row)
        else:
            out["train"].append(row)
    return out


def jitter(frames: torch.Tensor, strength: float = JITTER) -> torch.Tensor:
    """uint8 ``[B, T, 3, H, W]`` -> the same, each window's brightness and
    contrast scaled by a random factor in ``1 +- strength``."""
    b = frames.shape[0]
    contrast = 1 + (torch.rand(b, 1, 1, 1, 1, device=frames.device) * 2 - 1) * strength
    brightness = (
        (torch.rand(b, 1, 1, 1, 1, device=frames.device) * 2 - 1) * strength * 255
    )
    x = frames.float()
    mean = x.mean((2, 3, 4), keepdim=True)
    x = (x - mean) * contrast + mean + brightness
    return x.clamp(0, 255).to(torch.uint8)


def auc(score: np.ndarray, truth: np.ndarray) -> float | None:
    """P(a positive outscores a negative), ties half."""
    pos, neg = score[truth > 0.5], np.sort(score[truth <= 0.5])
    if not len(pos) or not len(neg):
        return None
    below = np.searchsorted(neg, pos, "left")
    equal = np.searchsorted(neg, pos, "right") - below
    return float(((below + 0.5 * equal) / len(neg)).mean())


@torch.no_grad()
def validate(model: StateEncoder, loader: DataLoader, device: torch.device) -> dict:
    """The loss and each head's score over a loader."""
    model.eval()
    totals: dict[str, float] = {}
    count = 0
    scores: dict[str, list] = {}
    truths: dict[str, list] = {}
    classes: dict[str, list] = {"present": [], "present_t": [], "near": [], "map": []}
    for batch in loader:
        frames = batch["frames"].to(device, non_blocking=True)
        audio, audio_ok = sound_of(batch, device)
        weapon = batch["weapon_in"].to(device) if "weapon_in" in batch else None
        with torch.autocast(device.type, torch.bfloat16, enabled=device.type == "cuda"):
            out = model(frames, audio, audio_ok, weapon)
        targets = {k: v.to(device) for k, v in batch.items() if k not in INPUT_KEYS}
        loss, parts = state_loss(
            out, targets, batch["ink"].to(device), batch["objects"].to(device)
        )
        if "present" in targets and "present" in out:
            classes["present"].append(torch.sigmoid(out["present"].float()).cpu())
            classes["present_t"].append(targets["present"].cpu())
            err = (out["nearest"].float() - targets["nearest"]).abs()
            classes["near"].append(err[~torch.isnan(err)].cpu())
            pred = out["class_map"].float().argmax(-1)
            truth = targets["class_map"].long()
            on = (truth != 255) & (truth > 0)
            classes["map"].append((pred[on] == truth[on]).float().cpu())
        totals["loss_total"] = totals.get("loss_total", 0.0) + float(loss) * len(frames)
        for name, value in parts.items():
            totals[name] = totals.get(name, 0.0) + value * len(frames)
        count += len(frames)
        for name, target in targets.items():
            if name.endswith("_weight") or name in CLASS_KEYS:
                continue
            weight = targets.get(f"{name}_weight")
            if weight is not None:  # scored where the target was read, not estimated
                target = torch.where(weight >= 1, target, torch.nan)
            logits = out[name].float()
            if logits.dim() > target.dim():
                score = logits.argmax(-1).float()
            else:
                score = (
                    torch.sigmoid(logits) if name not in REGRESSION_HEADS else logits
                )
            scores.setdefault(name, []).append(score.cpu().numpy().ravel())
            truths.setdefault(name, []).append(target.cpu().numpy().ravel())
    model.train()
    result = {k: v / max(count, 1) for k, v in totals.items()}
    for name, parts in scores.items():
        s, t = np.concatenate(parts), np.concatenate(truths[name])
        known = ~np.isnan(t)
        s, t = s[known], t[known]
        if not len(t):
            continue
        if name in REGRESSION_HEADS:
            result[f"{name}_mae"] = float(np.abs(s - t).mean())
        elif name in ("alive", "wave", "weapon"):
            result[f"{name}_acc"] = float((s == t).mean())
        else:
            value = auc(s, t)
            if value is not None:
                result[f"{name}_auc"] = value
            result[f"{name}_rate"] = float(t.mean())
    if classes["present"]:
        p = torch.cat(classes["present"]).flatten(0, -2).numpy()
        t = torch.cat(classes["present_t"]).flatten(0, -2).numpy()
        aucs = []
        for g in range(p.shape[1]):
            known = ~np.isnan(t[:, g])
            value = auc(p[known, g], t[known, g])
            if value is not None and t[known, g].sum() >= 5:
                aucs.append(value)
        if aucs:
            result["present_auc"] = float(np.mean(aucs))
        near = torch.cat(classes["near"])
        if len(near):
            result["nearest_mae"] = float(near.mean())
        hits = torch.cat(classes["map"])
        if len(hits):
            result["class_map_acc"] = float(hits.mean())
    result["windows"] = count
    return result


def sound_of(
    batch: dict, device: torch.device, drop: float = 0.0
) -> tuple[torch.Tensor | None, torch.Tensor | None]:
    """A batch's sound and where it is there, on the device; in training
    (``drop`` > 0) each window's sound dropped at that rate and its level
    moved by up to :data:`AUDIO_GAIN_DB`."""
    if "audio" not in batch:
        return None, None
    audio = batch["audio"].to(device, non_blocking=True)
    ok = batch["audio_ok"].to(device, non_blocking=True)
    if drop > 0:
        b = audio.shape[0]
        keep = torch.rand(b, 1, device=device) >= drop
        ok = ok & keep
        gain = (torch.rand(b, 1, 1, 1, 1, device=device) * 2 - 1) * AUDIO_GAIN_DB
        audio = audio + gain
    return audio, ok


def main() -> None:
    """Command line entry point."""
    parser = argparse.ArgumentParser(description="Train the state encoder.")
    parser.add_argument("--store", type=Path, default=STORE)
    parser.add_argument(
        "--objects", type=Path, default=OBJECTS, help="the objectness maps' folder"
    )
    parser.add_argument(
        "--ink", type=Path, default=INK, help="the ink level files' folder"
    )
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--splits", type=Path, default=Path("splits.json"))
    parser.add_argument("--steps", type=int, default=10000)
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--context", type=int, default=CONTEXT)
    parser.add_argument(
        "--stride", type=int, default=4, help="frames between training windows"
    )
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--val-every", type=int, default=500)
    parser.add_argument(
        "--val-windows", type=int, default=400, help="windows per validation split"
    )
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--backbone-lr", type=float, default=5e-5)
    parser.add_argument("--weight-decay", type=float, default=0.05)
    parser.add_argument("--warmup", type=int, default=300)
    parser.add_argument(
        "--hold-out",
        type=int,
        default=13,
        help="hold out every n-th corpus video (0: none)",
    )
    parser.add_argument("--no-checkpointing", action="store_true")
    parser.add_argument(
        "--audio", action="store_true", help="the frames' sound as a token (v2)"
    )
    parser.add_argument(
        "--audio-drop",
        type=float,
        default=0.25,
        help="rate of windows trained without sound",
    )
    parser.add_argument(
        "--classes",
        type=Path,
        help="the class targets' folder (groups.json, classes.npz)",
    )
    parser.add_argument(
        "--weapons",
        type=Path,
        help="the weapon per wave (weapons-store.json): the weapon head's target",
    )
    parser.add_argument(
        "--weapon-input", action="store_true", help="the weapon in hand as an input too"
    )
    parser.add_argument(
        "--weapon-drop",
        type=float,
        default=0.5,
        help="rate of windows whose weapon input is hidden",
    )
    parser.add_argument(
        "--distill",
        type=float,
        default=0.0,
        help="weight of the drift from the frozen pretrained backbone's tokens (0: none)",
    )
    parser.add_argument(
        "--limit-windows",
        type=int,
        default=0,
        help="train on this many windows (a smoke test)",
    )
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--cpu", action="store_true")
    args = parser.parse_args()
    yield_to_desktop()
    torch.manual_seed(args.seed)
    random.seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device(
        "cuda" if torch.cuda.is_available() and not args.cpu else "cpu"
    )
    args.out.mkdir(parents=True, exist_ok=True)
    index = read_index(args.store)
    rows = split_rows(index, args.splits, args.hold_out)
    groups = len(read_groups(args.classes)) if args.classes else 0
    if args.classes and not groups:
        raise SystemExit(f"no groups in {args.classes}/groups.json")
    weapons = json.loads(args.weapons.read_text()) if args.weapons else None
    extra = {
        "audio": args.audio,
        "classes": args.classes,
        "groups": groups,
        "weapons": weapons,
    }
    train = StoreWindows(
        args.store,
        rows["train"],
        args.context,
        args.stride,
        args.objects,
        args.ink,
        **extra,
    )
    if args.limit_windows:
        train.windows = train.windows[: args.limit_windows]
    vals = {}
    for part in ("val", "val_azu"):
        data = StoreWindows(
            args.store,
            rows[part],
            args.context,
            args.context,
            args.objects,
            args.ink,
            **extra,
        )
        if len(data):
            step = max(1, len(data) // args.val_windows)
            data.windows = data.windows[::step][: args.val_windows]
            vals[part] = data
    print(
        f"train: {len(rows['train'])} entries, {len(train)} windows; "
        + "; ".join(
            f"{part}: {len(rows[part])} entries, {len(data)} windows"
            for part, data in vals.items()
        ),
        flush=True,
    )
    arguments = {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()}
    (args.out / "args.json").write_text(json.dumps(arguments, indent=1) + "\n")
    init = functools.partial(exit_with, os.getpid())
    sampler = RandomSampler(
        train, replacement=True, num_samples=args.steps * args.batch
    )
    loader = DataLoader(
        train,
        args.batch,
        sampler=sampler,
        num_workers=args.workers,
        worker_init_fn=init,
        persistent_workers=args.workers > 0,
        pin_memory=device.type == "cuda",
    )
    val_loaders = {
        part: DataLoader(
            data, args.batch, num_workers=min(2, args.workers), worker_init_fn=init
        )
        for part, data in vals.items()
    }
    heads = dict(CLASS_HEADS)
    if weapons is not None:
        heads["weapon"] = len(WEAPON_CLASSES)
    config = StateConfig(
        audio=args.audio,
        classes=groups,
        class_heads=heads,
        weapon_input=args.weapon_input and weapons is not None,
    )
    model = StateEncoder(config, checkpointing=not args.no_checkpointing).to(device)
    teacher = None
    if args.distill > 0:
        teacher = FrameEncoder(config.backbone).to(device).eval()
        teacher.requires_grad_(False)
    backbone = [p for n, p in model.named_parameters() if n.startswith("frames.")]
    rest = [p for n, p in model.named_parameters() if not n.startswith("frames.")]
    optimizer = torch.optim.AdamW(
        [{"params": backbone, "lr": args.backbone_lr}, {"params": rest, "lr": args.lr}],
        weight_decay=args.weight_decay,
        betas=(0.9, 0.95),
    )
    base_lrs = [g["lr"] for g in optimizer.param_groups]
    metrics = (args.out / "metrics.jsonl").open("a")

    def log(row: dict) -> None:
        metrics.write(json.dumps(row) + "\n")
        metrics.flush()

    best, since_best = float("inf"), 0
    started = time.time()
    step_started = time.time()
    model.train()
    running: dict[str, float] = {}
    for step, batch in enumerate(loader):
        factor = lr_factor(step, args.steps, args.warmup)
        for group, base in zip(optimizer.param_groups, base_lrs):
            group["lr"] = base * factor
        frames = jitter(batch["frames"].to(device, non_blocking=True))
        audio, audio_ok = sound_of(batch, device, args.audio_drop)
        weapon = None
        if "weapon_in" in batch and args.weapon_input:
            weapon = batch["weapon_in"].to(device, non_blocking=True)
            hidden = torch.rand(weapon.shape[0], 1, device=device) < args.weapon_drop
            weapon = torch.where(hidden, len(WEAPON_CLASSES), weapon)
        targets = {k: v.to(device) for k, v in batch.items() if k not in INPUT_KEYS}
        with torch.autocast(device.type, torch.bfloat16, enabled=device.type == "cuda"):
            out = model(frames, audio, audio_ok, weapon)
            far = distill_loss(out, teacher, frames) if teacher is not None else None
        loss, parts = state_loss(
            out, targets, batch["ink"].to(device), batch["objects"].to(device)
        )
        if far is not None:
            loss = loss + args.distill * far
            parts["distill"] = float(far.detach())
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        running["loss_total"] = running.get("loss_total", 0.0) + float(loss.detach())
        for name, value in parts.items():
            running[name] = running.get(name, 0.0) + value
        if (step + 1) % 10 == 0:
            now = time.time()
            row = {
                "step": step + 1,
                "split": "train",
                "lr": optimizer.param_groups[1]["lr"],
                "s_per_step": (now - step_started) / 10,
            }
            row.update({k: v / 10 for k, v in running.items()})
            if device.type == "cuda":
                row["gpu_gib"] = round(torch.cuda.max_memory_reserved() / 2**30, 2)
            log(row)
            running.clear()
            step_started = now
            if (step + 1) % 100 == 0:
                print(
                    f"step {step + 1}/{args.steps} loss {row['loss_total']:.3f} ({row['s_per_step']:.2f} s/step)",
                    flush=True,
                )
        if (step + 1) % args.val_every == 0 or step + 1 == args.steps:
            for part, val_loader in val_loaders.items():
                result = validate(model, val_loader, device)
                log({"step": step + 1, "split": part, **result})
                summary = " ".join(
                    f"{k} {v:.3f}"
                    for k, v in result.items()
                    if isinstance(v, float)
                    and (k.endswith(("_auc", "_mae", "_acc")) or k == "loss_total")
                )
                print(f"  {part} at {step + 1}: {summary}", flush=True)
                if part == "val":
                    save_checkpoint(
                        args.out / "last.pt", model, step + 1, {"val": result}
                    )
                    if result["loss_total"] < best:
                        best, since_best = result["loss_total"], 0
                        save_checkpoint(
                            args.out / "best.pt", model, step + 1, {"val": result}
                        )
                    else:
                        since_best += 1
            if "val" not in val_loaders:
                save_checkpoint(args.out / "last.pt", model, step + 1)
            if since_best >= PATIENCE:
                print(
                    f"stopping: no better val loss for {PATIENCE} validations",
                    flush=True,
                )
                break
    hours = (time.time() - started) / 3600
    memory = (
        f"; {torch.cuda.max_memory_reserved() / 2**30:.1f} GiB of GPU memory"
        if device.type == "cuda"
        else ""
    )
    print(
        f"done; best val loss {best:.3f}; {step + 1} steps in {hours:.2f} h{memory}",
        flush=True,
    )


if __name__ == "__main__":
    main()
