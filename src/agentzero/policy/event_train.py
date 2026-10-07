"""Training the event policy (:mod:`agentzero.policy.events`) on cached
tokens and the state encoder's features.

One stage, on Azu's jobs: those the feature cache holds (``--features``,
:mod:`agentzero.policy.objects`; the state store's subset of the corpus),
with the IDM's labels from the token cache (``--cache``, as
``agentzero-policy-tokens --corpus`` reads them: the other buttons as
calibrated soft targets, the sticks, gyro and camera turn as decoded; ZR
and the movement as the event states, :func:`~agentzero.policy.events.event_arrays`).
Held out, never trained on: the corpus videos of ``--hold-out`` and the
encoder's own held-out videos (``--encoder-held``, every 13th video of
the store as its trainer holds them out), which validate (``val_azu``,
the checkpoint chosen on its loss), and the player's held-out sessions of
``--splits`` (``val``, true input), which validate too and tune the other
buttons' thresholds; the player's sessions are never trained on, and the
bot's own runs never read.

Everything a step needs is kept on the GPU, the tracks concatenated
(:class:`EventData`): a batch is ``--batch`` windows of ``--context``
frames gathered by index, each position's encoder features those of the
newest store frame at or before it (frame ``t`` reads store frame ``t //
3``), its own actions those of the frame before its target.

``--no-state``, ``--no-objects`` and ``--no-actions`` leave an input out
(ablations); ``--spatial`` adds the encoder's patch features as a grid
(:mod:`agentzero.policy.spatial`). ``--null-filter`` gives the training
frames inside runs of :data:`~agentzero.policy.events.NULL_RUN` or more
null actions (no button, the sticks at rest, no camera turn:
:func:`~agentzero.policy.events.null_frames`) the weight
``--null-weight`` (0: left out), as VPT took them out of its data.
``metrics.jsonl`` (``train`` rows; ``val`` and ``val_azu`` rows with each
loss part and each hazard's AUC), ``args.json``, ``last.pt`` and
``best.pt`` go to ``--out``, as the Pipeline reads them, and with
``--save-every N`` the weights every ``N`` steps (``stepN.pt``, the
buttons' thresholds tuned on ``val`` as ``best.pt``'s are), for scoring
a longer run by its free play rather than its validation loss. ``--init``
starts from another run's weights (fine-tuning).

Usage::

    uv run python -m agentzero.policy.event_train --features runs/events/features/v2d
        --out runs/policy/ev1 [--steps 8000] [--no-state] [--no-objects]
"""

import argparse
import ctypes
import json
import math
import random
import struct
import time
import zipfile
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

from agentzero.corpus.store import read_segments
from agentzero.data.controller import BUTTON_NAMES
from agentzero.data.session import find_sessions, load_session, skipped_sessions
from agentzero.idm.actions import targets
from agentzero.idm.model import button_pos_weight, load_checkpoint
from agentzero.idm.split import read_splits
from agentzero.idm.train import GIB, lr_factor, tune_thresholds, yield_to_desktop
from agentzero.policy.actions import LEAD_FRAMES
from agentzero.policy.corpus import CACHE, CORPUS
from agentzero.policy.data import session_tracks, window_starts
from agentzero.policy.events import (
    ACTION_FEATURES,
    ADVERSARY_TARGETS,
    HAZARDS,
    NULL_RUN,
    ZR,
    ZR_LATCH,
    EventConfig,
    EventPolicy,
    adversary_loss,
    build_event_policy,
    combo_of,
    entropy,
    event_arrays,
    event_loss,
    hazard_targets,
    latched_buttons,
    null_frames,
    null_runs,
)
from agentzero.policy.objects import EVERY, SLOT_FEATURES, load_features
from agentzero.policy.spatial import GRID, Pack, Packs, open_packs
from agentzero.policy.tokens import calibrated, idm_pos_weight
from agentzero.policy.train import MIN_CONTEXT, WEIGHT_DECAY, make_optimizer, save
from agentzero.refresh import ROOT, is_recording
from agentzero.state.store import STORE

IDM = ROOT / "runs" / "v4" / "best.pt"
"""The IDM whose tokens and labels the token cache holds."""

ENCODER_HOLD_OUT = 13
"""The state encoder's trainer holds out every 13th corpus video of the
store (in id order): the policy holds them out too and validates on
them."""


@dataclass
class Track:
    """A video's frames as :class:`EventData` keeps them, before they are
    concatenated."""

    name: str
    tokens: np.ndarray
    count: np.ndarray
    buttons: np.ndarray
    sticks: np.ndarray
    gyro: np.ndarray
    turn_coef: np.ndarray
    ranges: list[tuple[int, int]]
    events: object
    features: dict | None
    raw_zr: np.ndarray | None = None
    """bool ``[F]``: ZR as the labels read it frame by frame (the IDM's
    threshold, 0.7; the player's button), for the burst reading's truth."""
    weight: np.ndarray | None = None
    """float32 ``[F]``: each target frame's weight in the loss (None: 1;
    the null-action filter's)."""
    combo: np.ndarray | None = None
    """int8 ``[F]``: the joint buttons' combination at each frame (the
    labels latched as the evaluation reads them; None: no joint head)."""
    spatial_rows: np.ndarray | None = None
    """int64 ``[ceil(F / 3)]``: each store frame's row in the spatial pack
    (None: no grid)."""


def npz_member(path: Path, key: str) -> np.ndarray:
    """A member of an npz file as a read-only memory map when the file
    stores it uncompressed (as the token cache does), so that a run over
    many jobs keeps their tokens in the page cache rather than its own
    memory; read whole otherwise."""
    with zipfile.ZipFile(path) as archive:
        info = archive.getinfo(f"{key}.npy")
    if info.compress_type != zipfile.ZIP_STORED:
        return np.load(path)[key]
    with open(path, "rb") as f:
        f.seek(info.header_offset)
        local = f.read(30)  # the member's local header, then its name and extra
        name, extra = struct.unpack("<HH", local[26:30])
        f.seek(info.header_offset + 30 + name + extra)
        version = np.lib.format.read_magic(f)
        read = (
            np.lib.format.read_array_header_1_0
            if version == (1, 0)
            else np.lib.format.read_array_header_2_0
        )
        shape, fortran, dtype = read(f)
        offset = f.tell()
    order = "F" if fortran else "C"
    return np.memmap(path, dtype, mode="r", shape=shape, offset=offset, order=order)


def give_back() -> None:
    """Return the memory freed so far to the system (glibc keeps freed
    arrays of a megabyte or so in its heap once its threshold for mapping
    them grew; Linux only, nothing elsewhere)."""
    try:
        ctypes.CDLL("libc.so.6").malloc_trim(0)
    except OSError, AttributeError:
        pass


def encoder_held_out(store: Path = STORE, every: int = ENCODER_HOLD_OUT) -> set[str]:
    """The corpus videos the state encoder's trainer holds out (every
    ``every``-th of the store's videos in id order, as
    :func:`agentzero.state.train.split_rows` picks them)."""
    rows = json.loads((store / "index.json").read_text())
    videos = sorted({r["name"].split("/")[0] for r in rows if r["kind"] == "job"})
    return set(videos[every - 1 :: every]) if every else set()


def null_weight(
    data, thresholds: np.ndarray, weight: float, run: int = NULL_RUN
) -> np.ndarray:
    """float32 ``[F]``: a token cache entry's frames weighted 1, those
    inside runs of ``run`` or more null actions ``weight``
    (:func:`~agentzero.policy.events.null_frames`, the buttons latched at
    the IDM's ``thresholds``)."""
    held = latched_buttons(data["button_probs"].astype(np.float32), thresholds)
    null = null_runs(null_frames(held, data["sticks"], data["turn"]), run)
    return np.where(null, weight, 1.0).astype(np.float32)


def corpus_track(
    cache: Path,
    name: str,
    features: Path | None,
    coef: np.ndarray,
    pos_weight: np.ndarray,
    null: tuple | None = None,
    joint: tuple | None = None,
) -> Track | None:
    """A labelled corpus job (``<video>/job-NN``) with its events and
    features; None when the feature cache lacks it (the policy learns only
    from the jobs it has features of, whichever inputs it reads), no
    features with ``features`` None. ``null`` (the IDM's thresholds, the
    weight and the run length) weights its null-action runs
    (:func:`null_weight`); ``joint`` (the IDM's thresholds and the joint
    buttons' indices) gives its combinations (:attr:`Track.combo`)."""
    if features is not None and not (features / f"{name}.npz").is_file():
        return None
    data = np.load(cache / f"{name}.npz")
    frames = len(data["valid"])
    found = None if features is None else load_features(features, name, frames)
    probs = data["button_probs"].astype(np.float32)
    first = int(np.argmax(data["valid"]))
    weight = None if null is None else null_weight(data, *null)
    combo = None
    if joint is not None:
        thresholds, buttons = joint
        combo = combo_of(latched_buttons(probs, thresholds), buttons).astype(np.int8)
    return Track(
        name=name,
        tokens=npz_member(cache / f"{name}.npz", "tokens"),
        count=data["in_wave"] & data["valid"],
        buttons=calibrated(probs, pos_weight),
        sticks=data["sticks"].astype(np.float32),
        gyro=data["gyro"].astype(np.float32),
        turn_coef=coef,
        ranges=[(first, frames)],
        events=event_arrays(probs, data["sticks"]),
        features=found,
        raw_zr=probs[:, ZR] > ZR_LATCH[0],
        weight=weight,
        combo=combo,
    )


def attach_spatial(
    tracks: list[Track], pack: Pack | Packs, sessions: bool = False
) -> list[Track]:
    """The tracks the spatial pack holds, each with its rows
    (:attr:`Track.spatial_rows`); those it lacks are left out, named.
    ``sessions``: the tracks are session segments (``<session>/<video>``,
    entries ``sessions/<session>/<stem>``)."""
    kept = []
    for t in tracks:
        name = t.name
        if sessions:
            session, video = name.split("/")
            name = f"sessions/{session}/{Path(video).stem}"
        if name not in pack:
            print(f"no spatial grid for {t.name}; left out", flush=True)
            continue
        t.spatial_rows = pack.rows(name, (len(t.count) + EVERY - 1) // EVERY)
        kept.append(t)
    return kept


def session_event_tracks(
    sessions, ranges, cache: Path, features: Path | None, joint: list[int] | None = None
) -> list[Track]:
    """The player's job sessions' segments (``ranges`` of a split part) with
    their true input, events and features (none with ``features`` None),
    and with ``joint`` (button indices) their combinations."""
    out = []
    for track in session_tracks(sessions, ranges):
        session, video = track.name.split("/")
        stem = Path(video).stem
        data = np.load(cache / "sessions" / session / f"{stem}.npz")
        frames = min(len(track.mask), len(data["valid"]))
        found = None
        if features is not None:
            found = load_features(features, f"sessions/{session}/{stem}", frames)
            if found is None:
                print(f"no features for {track.name}; left out", flush=True)
                continue
        first = int(np.argmax(data["valid"]))
        out.append(
            Track(
                name=track.name,
                tokens=data["tokens"][:frames],
                count=track.mask[:frames],
                buttons=track.buttons[:frames],
                sticks=track.sticks[:frames].astype(np.float32),
                gyro=track.gyro[:frames].astype(np.float32),
                turn_coef=track.turn_coef,
                ranges=[
                    (max(a, first), min(b, frames))
                    for a, b in track.ranges
                    if min(b, frames) > max(a, first)
                ],
                events=event_arrays(track.buttons[:frames], track.sticks[:frames]),
                features=found,
                raw_zr=track.buttons[:frames, ZR].copy(),
                combo=None
                if joint is None
                else combo_of(track.buttons[:frames], joint).astype(np.int8),
            )
        )
    return out


class EventData:
    """Tracks concatenated, read by windows (see the module docs): kept on
    ``storage`` (default ``device``; training keeps them in host memory, so
    that runs beside each other fit the GPU), each batch put on ``device``.
    With ``spatial`` (the tracks' rows in it attached, :func:`attach_spatial`)
    each batch has the spatial grid too: read from the pack's memory map
    with host storage, else kept whole on the device. ``lean`` (training's
    sets) keeps the tokens where the tracks have them (the token cache's
    memory maps, :func:`npz_member`), read window by window, and lets go of
    each track's own arrays once concatenated, so that a run over a
    thousand jobs holds about half of its data in its own memory and none
    of it twice."""

    def __init__(
        self,
        tracks: list[Track],
        device: torch.device,
        storage: torch.device | None = None,
        spatial: Pack | Packs | None = None,
        lean: bool = False,
    ):
        self.names = [t.name for t in tracks]
        self.device = device
        self.storage = device if storage is None else storage
        frames = [len(t.count) for t in tracks]
        self.offsets = np.cumsum([0, *frames])[:-1]
        stores = [(n + EVERY - 1) // EVERY for n in frames]
        self.store_offsets = np.cumsum([0, *stores])[:-1]
        self.tracks = tracks

        def cat(get, dtype=None, drop=None):
            arrays = [np.asarray(get(t)) for t in tracks]
            out = torch.from_numpy(np.concatenate(arrays))
            del arrays
            if lean and drop is not None:  # the tracks' own copies go at once
                for t in tracks:
                    drop(t)
                give_back()
            return (out if dtype is None else out.to(dtype)).to(self.storage)

        def field(name):
            return lambda t: setattr(t, name, None)

        def feature(name):
            return lambda t: t.features.pop(name, None)

        self.lean = lean
        self.tokens = self.token_maps = None
        if lean:  # each track's tokens where it has them, read by windows
            self.token_maps = [t.tokens for t in tracks]
        else:
            self.tokens = cat(lambda t: t.tokens, torch.float16)
        for t in tracks:  # the tracks' own copies are not read again
            t.tokens = None
        self.count = cat(lambda t: t.count, torch.bool)
        self.buttons = cat(lambda t: t.buttons, torch.float32, field("buttons"))
        self.sticks = cat(lambda t: t.sticks, torch.float32, field("sticks"))
        self.gyro = cat(lambda t: t.gyro, torch.float32, field("gyro"))
        self.zr = cat(lambda t: t.events.zr, torch.bool)
        self.move = cat(lambda t: t.events.move, torch.bool)
        self.actions = cat(lambda t: t.events.actions, torch.float16)
        self.push = cat(lambda t: t.events.push, torch.long)
        self.start = cat(lambda t: t.events.start, torch.bool, field("events"))
        self.turn_coef = torch.from_numpy(
            np.stack([t.turn_coef for t in tracks]).astype(np.float32)
        ).to(self.storage)
        self.features = tracks[0].features is not None
        has_signals = self.features and "signals" in tracks[0].features
        if self.features:
            self.state = cat(
                lambda t: t.features["state"], torch.float16, feature("state")
            )
            self.slot_group = cat(
                lambda t: t.features["slot_group"], torch.int8, feature("slot_group")
            )
            self.slot_box = cat(
                lambda t: t.features["slot_box"], torch.float16, feature("slot_box")
            )
            self.shares = cat(
                lambda t: t.features["shares"], torch.float16, feature("shares")
            )
        self.signals = None
        if has_signals:
            self.signals = cat(
                lambda t: t.features["signals"], torch.float16, feature("signals")
            )
        self.combo = None
        if tracks and tracks[0].combo is not None:
            self.combo = cat(lambda t: t.combo, torch.int8)
        self.weight = None
        if any(t.weight is not None for t in tracks):
            self.weight = cat(
                lambda t: (
                    np.ones(len(t.count), np.float32) if t.weight is None else t.weight
                ),
                torch.float16,
            )
        self.spatial = self.spatial_pack = self.spatial_rows = None
        if spatial is not None:  # the grid: read from the pack's rows
            self.spatial_rows = np.concatenate([t.spatial_rows for t in tracks])
            self.spatial_pack = spatial
            if self.storage.type != "cpu":  # a set to score: on the device whole
                rows = spatial.read(self.spatial_rows)
                self.spatial = torch.from_numpy(rows).to(self.storage)
        if lean:  # what training reads is concatenated: the tracks keep their ranges
            for t in tracks:
                t.buttons = t.sticks = t.gyro = t.events = t.features = None
                t.raw_zr = t.weight = t.combo = None
            give_back()

    def spatial_at(self, store: torch.Tensor) -> torch.Tensor:
        """int8 ``[..., rows, cols, channels]``: the spatial grid of the
        store frames ``store`` (global indices, any shape), on
        ``device``: from the device's copy, or read from the pack's memory
        map (each row once)."""
        if self.spatial is not None:
            return self.spatial[store.to(self.storage)].to(self.device)
        index = store.cpu().numpy()
        rows, inverse = np.unique(self.spatial_rows[index], return_inverse=True)
        found = torch.from_numpy(self.spatial_pack.read(rows))
        inverse = torch.from_numpy(inverse.reshape(index.shape))
        return found.to(self.device)[inverse.to(self.device)]

    def windows(self, length: int, lead: int, stride: int) -> np.ndarray:
        """int64 ``[n, 2]``: (track, first frame) of every window whose
        targets stay inside its track's ranges (the frame before the first
        target too)."""
        rows = [
            (k, s)
            for k, t in enumerate(self.tracks)
            for s in window_starts(t.ranges, length, lead, stride)
        ]
        return np.array(rows, np.int64).reshape(-1, 2)

    def counted(self) -> int:
        """Frames that count, over the tracks' ranges."""
        return sum(int(t.count[a:b].sum()) for t in self.tracks for a, b in t.ranges)

    def batch(
        self, windows: np.ndarray, length: int, lead: int, min_context: int = 0
    ) -> dict[str, torch.Tensor]:
        """The batch of ``windows`` (rows of :meth:`windows`), on
        ``device``."""
        device = self.storage
        track = torch.from_numpy(windows[:, 0]).to(device)
        first = torch.from_numpy(windows[:, 1]).to(device)
        offsets = torch.from_numpy(self.offsets).to(device)[track]
        stores = torch.from_numpy(self.store_offsets).to(device)[track]
        pos = torch.arange(length, device=device)
        local = first[:, None] + pos
        seen = offsets[:, None] + local
        target = seen + lead
        around = torch.cat(
            [target[:, :1] - 1, target], 1
        )  # the frame before, then targets
        mask = self.count[target] & (pos >= max(0, min_context - 1))
        if self.token_maps is not None:  # window by window from the maps
            rows = [self.token_maps[k][a : a + length] for k, a in windows]
            tokens = torch.from_numpy(np.stack(rows)).to(device)
        else:
            tokens = self.tokens[seen]
        batch = {
            "tokens": tokens,
            "actions": self.actions[target - 1],
            "buttons": self.buttons[target],
            "sticks": self.sticks[target],
            "gyro": self.gyro[target],
            "turn_coef": self.turn_coef[track],
            "mask": mask,
            "count": self.count[around],
            "zr": self.zr[around],
            "move": self.move[around],
            "push": self.push[target],
            "start": self.start[target],
        }
        if self.features:
            store = stores[:, None] + local // EVERY
            batch |= {
                "state": self.state[store],
                "slot_group": self.slot_group[store],
                "slot_box": self.slot_box[store],
                "shares": self.shares[store],
            }
            if self.signals is not None:
                batch["signals"] = self.signals[store]
        if self.weight is not None:
            batch["weight"] = self.weight[target]
        if self.combo is not None:
            batch["combo"] = self.combo[target]
        if self.device != self.storage:
            batch = {k: v.to(self.device, non_blocking=True) for k, v in batch.items()}
        if self.spatial_rows is not None:
            batch["spatial"] = self.spatial_at(stores[:, None] + local // EVERY)
        return batch

    def rates(self) -> dict[str, float]:
        """Each hazard's rate: its state's changes per frame of that state
        before them (pairs of counted frames)."""
        count = self.count[1:] & self.count[:-1]
        out = {}
        for name in ("zr", "move"):
            state = getattr(self, name)
            before, now = state[:-1], state[1:]
            out[f"{name}_on"] = float(
                (count & ~before & now).sum() / (count & ~before).sum()
            )
            out[f"{name}_off"] = float(
                (count & before & ~now).sum() / (count & before).sum()
            )
        return out


INPUT_KEYS = (
    "state",
    "signals",
    "slot_group",
    "slot_box",
    "shares",
    "spatial",
    "actions",
)


def model_inputs(batch: dict) -> dict:
    """The inputs :meth:`~agentzero.policy.events.EventPolicy.fuse` reads."""
    return {k: batch[k] for k in INPUT_KEYS if k in batch}


def auc(scores: np.ndarray, labels: np.ndarray) -> float:
    """The area under the ROC curve (ties shared), NaN without both
    classes."""
    from scipy.stats import rankdata

    labels = labels.astype(bool)
    positives, negatives = labels.sum(), (~labels).sum()
    if not positives or not negatives:
        return float("nan")
    ranks = rankdata(scores)
    return float(
        (ranks[labels].sum() - positives * (positives + 1) / 2)
        / (positives * negatives)
    )


@torch.no_grad()
def validate(
    model: EventPolicy,
    data: EventData,
    args,
    pos_weight,
    hazard_entropy,
    keep_probs: bool = False,
) -> tuple[dict, dict]:
    """The loss parts per counted target over ``data``'s windows (stride a
    window), each hazard's AUC at the frames of its state, and with
    ``keep_probs`` the buttons' probabilities and truth for threshold
    tuning."""
    model.eval()
    windows = data.windows(args.context, args.lead, args.context)
    sums, weights = {}, {}
    scores = {h: [] for h in HAZARDS}
    labels = {h: [] for h in HAZARDS}
    read_back = {k: ([], []) for k in ADVERSARY_TARGETS[:2]}
    probs, truth, masks = [], [], []
    for a in range(0, len(windows), 64):
        batch = data.batch(
            windows[a : a + 64], args.context, args.lead, args.min_context
        )
        with torch.autocast(data.device.type, torch.bfloat16):
            states = model.event_states(batch["tokens"], model_inputs(batch))
            outputs = model.read(states)
        target = targets(batch)
        losses = event_loss(outputs, target, batch, pos_weight, hazard_entropy)
        if model.state_adversary_head is not None:
            losses["adversary"], logits = adversary_loss(model, states, batch, 0.0)
            chosen = batch["mask"] & batch["count"][:, :-1]
            for k, name in enumerate(read_back):
                read_back[name][0].append(logits[..., k][chosen].cpu().numpy())
                read_back[name][1].append(
                    batch["actions"][..., ACTION_FEATURES.index(name)][chosen]
                    .float()
                    .cpu()
                    .numpy()
                    > 0.5
                )
        frames = float(batch["mask"].sum())
        for key, value in losses.items():
            sums[key] = sums.get(key, 0.0) + float(value) * frames
            weights[key] = weights.get(key, 0.0) + frames
        hazard, weight = hazard_targets(batch)
        weight = weight * batch["mask"][..., None].float()
        logits = outputs["hazards"].float()
        for k, name in enumerate(HAZARDS):
            chosen = weight[..., k] > 0
            scores[name].append(logits[..., k][chosen].cpu().numpy())
            labels[name].append(hazard[..., k][chosen].cpu().numpy())
        if keep_probs:
            probs.append(
                torch.sigmoid(outputs["buttons"].float()).flatten(0, 1).cpu().numpy()
            )
            truth.append(batch["buttons"].flatten(0, 1).cpu().numpy() > 0.5)
            masks.append(batch["mask"].flatten().cpu().numpy())
    model.train()
    metrics = {f"loss_{k}": sums[k] / max(weights[k], 1.0) for k in sums}
    metrics["frames"] = weights.get("total", 0.0)
    for name in HAZARDS:
        s, y = np.concatenate(scores[name]), np.concatenate(labels[name])
        metrics[f"auc_{name}"] = auc(s, y)
        metrics[f"rate_{name}"] = float(y.mean()) if len(y) else float("nan")
    for name, (s, y) in read_back.items():  # how well the adversary reads it back
        if s:
            metrics[f"adversary_auc_{name}"] = auc(np.concatenate(s), np.concatenate(y))
    extra = {}
    if keep_probs:
        extra = {
            "button_probs": np.concatenate(probs),
            "buttons": np.concatenate(truth),
            "mask": np.concatenate(masks),
        }
    return metrics, extra


def load_data(args, device):
    """Training, ``val_azu`` and ``val`` data, the camera's turn fit and the
    gyro bias the corpus is read with (the player's training sessions'),
    and the spatial pack (None without ``--spatial``)."""
    splits = read_splits(args.splits)
    root = Path(splits["root"])
    left_out = skipped_sessions()
    train_names = sorted({r.session for r in splits["train"]} - left_out)
    own_train = session_tracks(
        [load_session(root / n) for n in train_names], splits["train"]
    )
    bias = np.mean([t.bias for t in own_train], 0).astype(np.float32)
    coefs = [t.turn_coef for t in own_train if not np.isnan(t.turn_coef).any()]
    coef = np.mean(coefs, 0).astype(np.float32)
    pos_weight = idm_pos_weight(args.idm.parent)
    null = joint = joint_buttons = None
    if args.null_filter or args.joint:  # the IDM's thresholds, as the evaluation's
        saved = load_checkpoint(args.idm)
        thresholds = saved["model"]["button_thresholds"].float().numpy()
        if args.null_filter:  # the training jobs' null-action runs, weighted
            null = (thresholds, args.null_weight, args.null_run)
        if args.joint:
            joint_buttons = [BUTTON_NAMES.index(n) for n in args.joint]
            joint = (thresholds, joint_buttons)
    jobs = [
        f"{j['id']}/job-{j['job']:02d}"
        for j in read_segments(args.corpus_dir / "segments.jsonl")
        if (args.cache / f"{j['id']}/job-{j['job']:02d}.npz").is_file()
    ]
    held = encoder_held_out() if args.encoder_held else set()
    if args.hold_out:
        held |= {
            line.strip()
            for line in args.hold_out.read_text().splitlines()
            if line.strip()
        }
    if args.limit_jobs:
        jobs = [j for j in jobs if (args.features / f"{j}.npz").is_file()]
        jobs = (
            jobs[: args.limit_jobs] + [j for j in jobs if j.split("/")[0] in held][:2]
        )
    train, val_azu = [], []
    features = None if args.all_jobs else args.features
    for name in jobs:
        if name.split("/")[0] in args.test_videos:
            continue  # the test set: never read while training
        is_held = name in held or name.split("/")[0] in held
        if is_held and args.all_jobs and not (args.features / f"{name}.npz").is_file():
            continue  # the same held-out jobs as the runs with features
        weigh = None if is_held else null  # validation reads every frame
        track = corpus_track(args.cache, name, features, coef, pos_weight, weigh, joint)
        if track is None:
            continue
        (val_azu if is_held else train).append(track)
    val_names = sorted({r.session for r in splits["val"]} - left_out)
    if args.limit_jobs:
        val_names = val_names[:2]
    val = session_event_tracks(
        [load_session(root / n) for n in val_names],
        splits["val"],
        args.cache,
        features,
        joint_buttons,
    )
    pack = open_packs(args.spatial) if args.spatial else None
    if pack is not None:
        train, val_azu = attach_spatial(train, pack), attach_spatial(val_azu, pack)
        val = attach_spatial(val, pack, sessions=True)
    print(
        f"{len(train)} training jobs, {len(val_azu)} held-out jobs (val_azu), "
        f"{len(val)} held-out session segments (val)",
        flush=True,
    )
    if null is not None:
        weights = np.concatenate([t.weight[t.count] for t in train])
        print(
            f"null-action filter: {np.mean(weights < 1):.2%} of the counted training "
            f"frames in runs of {args.null_run} or more, weighted {args.null_weight}",
            flush=True,
        )
    host = torch.device("cpu")
    return (
        EventData(train, device, host, pack, lean=True),
        EventData(val_azu, device, host, pack, lean=True) if val_azu else None,
        EventData(val, device, host, pack, lean=True) if val else None,
        coef,
        bias,
        pack,
    )


def save_weights(path: Path, model: EventPolicy, step: int, best: float, args, **extra):
    """A checkpoint of the weights alone (no optimizer's state), as
    :func:`~agentzero.policy.events.load_event_policy` reads it."""
    torch.save(
        {
            "model": model.state_dict(),
            "config": model.config.to_dict(),
            "step": step,
            "best_val": best,
            "args": {
                k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()
            },
        }
        | extra,
        path,
    )


def main() -> None:
    """Command line entry point."""
    parser = argparse.ArgumentParser(description="Train the event policy.")
    parser.add_argument(
        "--features",
        type=Path,
        required=True,
        help="the encoder's feature cache: its jobs are the ones trained on",
    )
    parser.add_argument("--cache", type=Path, default=CACHE / "v4")
    parser.add_argument("--corpus-dir", type=Path, default=CORPUS)
    parser.add_argument("--splits", type=Path, default=Path("splits.json"))
    parser.add_argument("--idm", type=Path, default=IDM)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--hold-out", type=Path, help="more corpus videos or jobs")
    parser.add_argument(
        "--encoder-held",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="hold out the state encoder's own held-out videos (default)",
    )
    parser.add_argument(
        "--test-videos",
        nargs="*",
        default=["KD6OO2oZyxA"],
        help="held-out videos never read here (the evaluation's test set)",
    )
    parser.add_argument("--steps", type=int, default=8000)
    parser.add_argument("--batch", type=int, default=32)
    parser.add_argument("--context", type=int, default=240)
    parser.add_argument("--lead", type=int, default=LEAD_FRAMES)
    parser.add_argument("--min-context", type=int, default=MIN_CONTEXT)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--warmup", type=int, default=200)
    parser.add_argument("--dropout", type=float, default=0.2)
    parser.add_argument("--token-dropout", type=float, default=0.1)
    parser.add_argument("--weight-decay", type=float, default=WEIGHT_DECAY)
    parser.add_argument("--pos-weight-cap", type=float, default=10.0)
    parser.add_argument("--val-every", type=int, default=250)
    parser.add_argument("--patience", type=int, default=8)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--no-state", action="store_true", help="leave the state out")
    parser.add_argument("--no-objects", action="store_true", help="leave the slots out")
    parser.add_argument("--no-actions", action="store_true", help="no own actions")
    parser.add_argument(
        "--adversary-weight",
        type=float,
        default=0.0,
        help="a state adversary reads the own state before the target (and how "
        "long it has lasted) off the transformer through a gradient reversed "
        "at this weight, so the states carry less of it (Wen et al. 2020)",
    )
    parser.add_argument(
        "--spatial",
        type=Path,
        nargs="+",
        help="spatial packs (agentzero.policy.spatial; several made with one basis are "
        "read as one): the grid read beside the tokens",
    )
    parser.add_argument(
        "--null-filter",
        action="store_true",
        help="weight the training frames inside null-action runs --null-weight "
        "(VPT's filter)",
    )
    parser.add_argument("--null-weight", type=float, default=0.0)
    parser.add_argument("--null-run", type=int, default=NULL_RUN)
    parser.add_argument(
        "--save-every",
        type=int,
        default=0,
        help="keep the weights every N steps (stepN.pt; 0: none)",
    )
    parser.add_argument(
        "--joint",
        type=lambda text: tuple(n for n in text.split(",") if n),
        default=(),
        help="buttons modelled jointly too (VPT's joint head), e.g. zl,b,a,r",
    )
    parser.add_argument(
        "--init",
        type=Path,
        help="start from this event checkpoint's weights (the same inputs): "
        "fine-tuning, e.g. on Azu alone after all the players",
    )
    parser.add_argument("--limit-jobs", type=int, default=0, help="a smoke test")
    parser.add_argument(
        "--all-jobs",
        action="store_true",
        help="every labelled job, tokens and own actions only (no encoder input; "
        "--features still names the held-out jobs)",
    )
    args = parser.parse_args()
    if args.all_jobs:
        args.no_state = args.no_objects = True
    yield_to_desktop()
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    splits = read_splits(args.splits)
    if any(is_recording(p) for p in find_sessions(Path(splits["root"]))):
        raise SystemExit("the studio is recording; no GPU work")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    train, val_azu, val, coef, bias, pack = load_data(args, device)
    idm = load_checkpoint(args.idm)
    sizes = ("d_model", "layers", "heads", "mlp_ratio", "height", "width")
    sizes += ("motion", "pool", "flow", "turn")
    table = json.loads((args.features / "groups.json").read_text())
    groups = [g["name"] for g in table["groups"]]
    # The encoder's heads beside its state, read with it
    no_signals = args.no_state or train.signals is None
    signals = 0 if no_signals else int(train.signals.shape[1])
    config = EventConfig(
        context=args.context,
        dropout=args.dropout,
        token_dropout=args.token_dropout,
        lead=args.lead,
        rope=True,
        state=0 if args.no_state else int(train.state.shape[1]),
        groups=0 if args.no_objects else len(groups),
        slots=0 if args.no_objects else int(train.slot_group.shape[1]),
        actions=not args.no_actions,
        group_names=groups,
        group_table=table["table"],
        encoder=table["checkpoint"],
        signals=signals,
        signal_names=table.get("signals", []) if signals else [],
        joint=tuple(args.joint),
        spatial=0 if pack is None else pack.channels,
        spatial_grid=GRID if pack is None else tuple(pack.grid),
        state_adversary=args.adversary_weight > 0,
        **{k: v for k, v in idm["config"].items() if k in sizes},
    )
    model = build_event_policy(config, idm)
    if args.init:  # every weight, the frozen parts' too, from that run
        start = torch.load(args.init, map_location="cpu", weights_only=False)
        model.load_state_dict(start["model"])
    model.gyro_bias.copy_(torch.from_numpy(bias))
    model.turn_coef.copy_(torch.from_numpy(coef))
    if pack is not None:  # the grid's PCA, which live play applies
        model.spatial_net.set_basis(pack.basis)
    model.to(device)
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    rates = train.rates()
    hazard_entropy = torch.tensor([entropy(rates[h]) for h in HAZARDS], device=device)
    button_rates = train.buttons[train.count].mean(0).cpu()
    pos_weight = button_pos_weight(button_rates, args.pos_weight_cap).to(device)
    windows = train.windows(args.context, args.lead, 1)
    print(
        f"{len(train.names)} tracks, {train.counted() / 30 / 3600:.2f} h counted, "
        f"{len(windows)} windows; hazard rates "
        + ", ".join(f"{h} {rates[h]:.4f}" for h in HAZARDS)
        + f"; {trainable / 1e6:.1f}M trainable; inputs: tokens"
        + ("" if args.no_state else " + state")
        + (f" + {signals} of its heads" if signals else "")
        + (
            ""
            if args.no_objects
            else f" + {config.slots} slots of {config.groups} groups"
        )
        + ("" if pack is None else f" + a {pack.grid} grid of {pack.channels}")
        + ("" if args.no_actions else " + own actions")
        + (f"; a joint head over {'+'.join(args.joint)}" if args.joint else "")
        + (
            f"; state adversary at {args.adversary_weight}"
            if args.adversary_weight > 0
            else ""
        ),
        flush=True,
    )
    args.out.mkdir(parents=True, exist_ok=True)
    record = vars(args) | {"rates": rates, "action_features": ACTION_FEATURES}
    record |= {"slot_features": SLOT_FEATURES, "train_jobs": train.names}
    (args.out / "args.json").write_text(json.dumps(record, indent=1, default=str))
    optimizer = make_optimizer(model, args.lr, args.lr, args.weight_decay)
    log = (args.out / "metrics.jsonl").open("a")
    rng = np.random.default_rng(args.seed)
    best, stale = math.inf, 0
    started, sums, timed = time.time(), {}, 0
    model.train()
    for step in range(1, args.steps + 1):
        for group in optimizer.param_groups:
            group["lr"] = group["base_lr"] * lr_factor(
                step - 1, args.steps, args.warmup
            )
        chosen = windows[rng.integers(0, len(windows), args.batch)]
        batch = train.batch(chosen, args.context, args.lead, args.min_context)
        with torch.autocast(device.type, torch.bfloat16):
            states = model.event_states(batch["tokens"], model_inputs(batch))
            outputs = model.read(states)
        losses = event_loss(outputs, targets(batch), batch, pos_weight, hazard_entropy)
        if args.adversary_weight > 0:
            losses["adversary"], _ = adversary_loss(
                model, states, batch, args.adversary_weight
            )
            losses["total"] = losses["total"] + losses["adversary"]
        optimizer.zero_grad(set_to_none=True)
        losses["total"].backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        timed += 1
        for key, value in losses.items():
            sums[key] = sums.get(key, 0.0) + value.item()
        if step % 50 == 0 or step == args.steps:
            row = {
                "step": step,
                "split": "train",
                "lr": optimizer.param_groups[-1]["lr"],
                "s_per_step": (time.time() - started) / timed,
                "gpu_gib": torch.cuda.max_memory_reserved() / GIB
                if device.type == "cuda"
                else 0.0,
            } | {f"loss_{k}": v / timed for k, v in sums.items()}
            log.write(json.dumps(row) + "\n")
            log.flush()
            if step % 250 == 0:
                print(
                    f"step {step}/{args.steps}  loss {row['loss_total']:.3f}  hazards "
                    f"{row['loss_hazards']:.3f}  direction {row['loss_direction']:.3f}  "
                    f"{row['s_per_step'] * 1000:.0f} ms/step",
                    flush=True,
                )
            started, sums, timed = time.time(), {}, 0
        if args.save_every and step % args.save_every == 0:
            if val is not None:  # the other buttons' thresholds, as best.pt's
                _, frames = validate(model, val, args, pos_weight, hazard_entropy, True)
                model.button_thresholds.copy_(
                    torch.from_numpy(
                        tune_thresholds(
                            frames["button_probs"], frames["buttons"], frames["mask"]
                        )
                    )
                )
            save_weights(
                args.out / f"step{step}.pt", model, step, best, args, rates=rates
            )
            started = time.time()
        if step % args.val_every == 0 or step == args.steps:
            parts = {}
            for split, data in (("val_azu", val_azu), ("val", val)):
                if data is None:
                    continue
                metrics, _ = validate(model, data, args, pos_weight, hazard_entropy)
                parts[split] = metrics
                log.write(json.dumps({"step": step, "split": split} | metrics) + "\n")
            log.flush()
            score = parts["val_azu"]["loss_total"] if "val_azu" in parts else -step
            improved = score < best
            best = min(best, score)
            stale = 0 if improved else stale + 1
            print(
                f"  val {step}: "
                + "  ".join(
                    f"{s} loss {m['loss_total']:.3f} hazards {m['loss_hazards']:.3f} AUC "
                    + "/".join(f"{m[f'auc_{h}']:.3f}" for h in HAZARDS)
                    for s, m in parts.items()
                )
                + ("  (best)" if improved else ""),
                flush=True,
            )
            extra = {"rates": rates}
            save(args.out / "last.pt", model, optimizer, step, best, args, **extra)
            if improved:
                save(args.out / "best.pt", model, optimizer, step, best, args, **extra)
            if args.patience and stale >= args.patience:
                print(f"no better val_azu loss in {stale} validations; stopping")
                break
            started = time.time()
    saved = torch.load(args.out / "best.pt", map_location="cpu", weights_only=False)
    model.load_state_dict(saved["model"])
    if val is not None:  # the other buttons' thresholds, on the player's frames
        _, frames = validate(model, val, args, pos_weight, hazard_entropy, True)
        thresholds = tune_thresholds(
            frames["button_probs"], frames["buttons"], frames["mask"]
        )
        model.button_thresholds.copy_(torch.from_numpy(thresholds))
    thresholds = model.button_thresholds.cpu().numpy()
    saved["model"] = model.state_dict()
    torch.save(saved, args.out / "best.pt")
    tuned = {
        n: round(float(t), 2) for n, t in zip(BUTTON_NAMES, thresholds) if t != 0.5
    }
    log.write(json.dumps({"step": saved["step"], "split": "thresholds"} | tuned) + "\n")
    log.close()
    print(f"done; best val_azu loss {best:.3f} (step {saved['step']}); {args.out}")


if __name__ == "__main__":
    main()
