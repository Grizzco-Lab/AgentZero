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
``--freeze`` freezes spans of 4 to 15 frames to a still screen;
``--freeze-whole`` makes that share of the windows still throughout, each
position its own frame's still view with the actions that followed
(:meth:`EventData.set_freeze_whole`): the bot's view once it has stood
for a while, which the standstill probe (:mod:`agentzero.policy.standstill`,
its ``held`` context) reads.
``metrics.jsonl`` (``train`` rows; ``val`` and ``val_azu`` rows with each
loss part and each hazard's AUC), ``args.json``, ``last.pt`` and
``best.pt`` go to ``--out``, as the Pipeline reads them, and with
``--save-every N`` the weights every ``N`` steps (``stepN.pt``, the
buttons' thresholds tuned on ``val`` as ``best.pt``'s are), for scoring
a longer run by its free play rather than its validation loss. ``--init``
starts from another run's weights (fine-tuning). ``--frame-weights`` weighs
each training job's targets by the frame weights an npz holds for it
(``<video>__job-NN``: one a frame; :mod:`agentzero.policy.own_value`'s
advantage weights, AWR), every part of the loss alike; the jobs it lacks,
and the held-out ones, weigh 1. ``--goal`` gives the policy the
player's own return to come at each target as an input (return-conditioned
imitation, :data:`~agentzero.policy.events.GOAL_FEATURES`; left out of
``--goal-drop`` of the windows, unknown for the jobs the file lacks and the
held-out ones); live play and the scorings ask for the checkpoint's
``goal_default`` (``agentzero.policy.own_value set-goal``).

Usage::

    uv run python -m agentzero.policy.event_train --features runs/events/features/v2d
        --out runs/policy/ev1 [--steps 8000] [--no-state] [--no-objects]
"""

import argparse
import ctypes
import functools
import json
import math
import random
import struct
import time
import zipfile
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from agentzero.corpus.store import read_segments
from agentzero.data.controller import BUTTON_NAMES
from agentzero.data.session import find_sessions, load_session, skipped_sessions
from agentzero.idm.actions import BUTTON_THRESHOLD, targets, turn
from agentzero.idm.model import button_pos_weight, load_checkpoint
from agentzero.idm.predict import FPS
from agentzero.idm.split import read_splits
from agentzero.idm.train import GIB, lr_factor, tune_thresholds, yield_to_desktop
from agentzero.policy.actions import LEAD_FRAMES
from agentzero.policy.chunks import (
    MANEUVER_WEIGHT,
    ahead_loss,
    chunk_frames,
    chunk_total,
    direct_loss,
    load_maneuvers,
    maneuver_loss,
    read_val_waves,
    track_sources,
)
from agentzero.policy.corpus import CACHE, CORPUS
from agentzero.policy.data import session_tracks, window_starts
from agentzero.policy.events import (
    ACTION_FEATURES,
    ADVERSARY_TARGETS,
    GOAL_FEATURES,
    GOAL_SCALE,
    HAZARDS,
    NULL_RUN,
    WEAPON_CLASSES,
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
from agentzero.policy.spatial import (
    AIM_FRAMES,
    GRID,
    Pack,
    Packs,
    aim_offsets,
    open_packs,
)
from agentzero.policy.tokens import calibrated, idm_pos_weight
from agentzero.policy.totals import (
    TOTAL_BUTTONS,
    TOTAL_INDEX,
    GraphedTotals,
    held_runs,
    totals_loss,
)
from agentzero.policy.train import MIN_CONTEXT, WEIGHT_DECAY, make_optimizer, save
from agentzero.refresh import ROOT, is_recording
from agentzero.state.store import STORE

IDM = ROOT / "runs" / "v4" / "best.pt"
"""The IDM whose tokens and labels the token cache holds."""

WAVES = ROOT / "runs" / "scores" / "waves.json"
"""Stage, weapon and mode of every wave of the corpus's jobs and the
player's sessions (:mod:`agentzero.state.waves`), which the experts are
routed by."""

WEAPON_CONFIDENCE = 0.5
"""Least confidence of a wave's weapon read for its frames to take its
class (else none: the shared trunk alone)."""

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
    the null-action filter's, times the frame weights')."""
    combo: np.ndarray | None = None
    """int8 ``[F]``: the joint buttons' combination at each frame (the
    labels latched as the evaluation reads them; None: no joint head)."""
    motion: np.ndarray | None = None
    """float16 ``[F, 32]``: the IDM's cell motion at each frame (its flow
    part's input, the token cache's ``motion``), for a policy without it
    (``noflow``)."""
    spatial_rows: np.ndarray | None = None
    """int64 ``[ceil(F / 3)]``: each store frame's row in the spatial pack
    (None: no grid)."""
    weapon: np.ndarray | None = None
    """int8 ``[F]``: the weapon class in hand at each frame (an index into
    :data:`~agentzero.policy.events.WEAPON_CLASSES`, -1 none or unknown;
    :func:`weapon_frames`), for a policy with experts."""
    goal: np.ndarray | None = None
    """float16 ``[F, 2]``: the hindsight goal at each target frame
    (:func:`~agentzero.policy.events.goal_features` of the own return to
    come, ``--goal``; None: unknown)."""
    turn: np.ndarray | None = None
    """float32 ``[F, 2]``: the camera's motion in each frame (pixels at 640 x
    360): the IDM's turn label for the corpus (the token cache's ``turn``);
    None: from the input's gyro and stick by the turn fit (the player's
    sessions)."""
    val: np.ndarray | None = None
    """bool ``[F]``: the frames of the track's validation waves
    (``--val-waves``; None: none)."""
    held: np.ndarray | None = None
    """bool ``[F, 8]``: the running totals' buttons
    (:data:`~agentzero.policy.totals.TOTAL_BUTTONS`) held, latched (the IDM's
    probabilities through its thresholds' latch; the player's own buttons)."""
    held_run: np.ndarray | None = None
    """uint8 ``[F, 8]``: each of those holds' running length
    (:func:`~agentzero.policy.totals.held_runs`)."""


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


def folders(value) -> list[Path]:
    """A folder or several (``--features A B``, ``--cache A B``) as a list."""
    if value is None:
        return []
    return (
        [Path(v) for v in value] if isinstance(value, (list, tuple)) else [Path(value)]
    )


def holder(where, name: str) -> Path | None:
    """The first of the folders ``where`` holding the file ``name``."""
    for folder in folders(where):
        if (folder / name).is_file():
            return folder
    return None


PR_SET_THP_DISABLE, PR_THP_DISABLE_EXCEPT_ADVISED = 41, 2
"""``prctl``'s call for a process's transparent huge pages, and its flag that
leaves them to the memory a program asks them for (Linux 6.18 on)."""


def give_back() -> None:
    """Return the memory freed so far to the system (glibc keeps freed
    arrays of a megabyte or so in its heap once its threshold for mapping
    them grew; Linux only, nothing elsewhere), and keep it returned: where
    transparent huge pages are ``always``, the kernel fills the holes this
    leaves in the heap again, 2 MB for each page still in use beside them
    (khugepaged, for hours: a trainer grew by 3 GB an hour with no more in
    use), so from here on this process and those it starts have huge pages
    only where they ask for them, as numpy does for arrays of 4 MB and more
    (nowhere on a kernel without that flag)."""
    try:
        libc = ctypes.CDLL("libc.so.6")
        if libc.prctl(PR_SET_THP_DISABLE, 1, PR_THP_DISABLE_EXCEPT_ADVISED, 0, 0):
            libc.prctl(PR_SET_THP_DISABLE, 1, 0, 0, 0)
        libc.malloc_trim(0)
    except OSError, AttributeError:
        pass


Wave = tuple[float, float, int]
"""A wave as :func:`wave_weapons` gives it: ``start_s``, ``end_s`` and the
weapon class's index."""


def wave_weapons(path: Path = WAVES) -> dict[str, list[Wave]]:
    """Each job's waves (``waves.json``'s rows by entry name: ``<video>/job-NN``
    for the corpus, ``sessions/<session>/<stem>`` for the player's) as
    ``(start_s, end_s, class)`` in order, ``class`` the index of the weapon's
    class in :data:`~agentzero.policy.events.WEAPON_CLASSES` when read with
    :data:`WEAPON_CONFIDENCE` or more, else -1."""
    out: dict[str, list[Wave]] = {}
    for row in json.loads(Path(path).read_text())["rows"]:
        weapon = row["weapon"]
        known = (
            weapon.get("class") in WEAPON_CLASSES
            and (weapon.get("confidence") or 0.0) >= WEAPON_CONFIDENCE
        )
        k = WEAPON_CLASSES.index(weapon["class"]) if known else -1
        wave = (float(row["start_s"]), float(row["end_s"]), k)
        out.setdefault(row["job"], []).append(wave)
    return {name: sorted(waves) for name, waves in out.items()}


WAVE_AGREEMENT = 0.99
"""Least share of a job's frames whose being in a wave its times (read off
its first wave, :func:`corpus_times`) give as the token cache's
``in_wave`` does, for its weapons to be taken."""


def corpus_times(in_wave: np.ndarray, waves: list[Wave]) -> np.ndarray | None:
    """float64 ``[F]``: a corpus job's frames' times in its video, read off
    its first wave (the token cache's ``in_wave`` comes on at the first frame
    at or after the wave's ``start_s``, a frame every 1/30 s); None when the
    waves those times put the frames in agree with ``in_wave`` on fewer than
    :data:`WAVE_AGREEMENT` of them (another table of waves)."""
    if not waves or not in_wave.any():
        return None
    first = int(np.argmax(in_wave))
    times = waves[0][0] + (np.arange(len(in_wave)) - first) / FPS
    inside = np.zeros(len(times), bool)
    for start, end, _ in waves:
        inside |= (times >= start) & (times < end)
    return times if np.mean(inside == in_wave) >= WAVE_AGREEMENT else None


def weapon_frames(
    waves: list[Wave], times: np.ndarray | None, frames: int
) -> np.ndarray:
    """int8 ``[frames]``: the weapon class in hand at each frame (``times``,
    in its video): the class of the last wave started by then (the weapon is
    handed out as a wave starts and kept through the break after it), the
    first wave's before it; -1 throughout without waves or times."""
    if not waves or times is None:
        return np.full(frames, -1, np.int8)
    starts = np.array([start for start, _, _ in waves])
    classes = np.array([k for _, _, k in waves], np.int8)
    return classes[np.clip(np.searchsorted(starts, times, side="right") - 1, 0, None)]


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


class FrameWeights:
    """The frame weights of ``--frame-weights`` (npz files, the first holding
    a job giving its weights; :mod:`agentzero.policy.own_value`), each job's
    read when asked for."""

    def __init__(self, paths: list[Path]):
        self.files = [np.load(path) for path in paths]
        self.names = [set(f.files) for f in self.files]

    def get(self, name: str) -> np.ndarray | None:
        """float32 ``[F]``: the job's weights (``<video>/job-NN``), None
        without any."""
        key = name.replace("/", "__")
        for f, names in zip(self.files, self.names):
            if key in names:
                return f[key].astype(np.float32)
        return None


def goal_frames(returns: np.ndarray | None, frames: int) -> np.ndarray:
    """float16 ``[frames, 2]``: the goal at each frame from the own return to
    come there (``--goal``'s, :func:`~agentzero.policy.events.goal_features`;
    unknown past its end or without one)."""
    out = np.zeros((frames, len(GOAL_FEATURES)), np.float32)
    if returns is not None:
        n = min(frames, len(returns))
        out[:n, 0] = returns[:n] / GOAL_SCALE
        out[:n, 1] = 1.0
    return out.astype(np.float16)


def framed(weight: np.ndarray, frames: int) -> np.ndarray:
    """``weight`` cut or padded with 1 to ``frames``."""
    out = np.ones(frames, np.float32)
    out[: min(frames, len(weight))] = weight[:frames]
    return out


@functools.cache
def idm_thresholds(path: Path = IDM) -> np.ndarray:
    """float32 ``[22]``: the labelling IDM's tuned press thresholds, which
    its probabilities' latch reads them with (the default threshold for
    every button where the checkpoint is not there, as in the tests)."""
    if not Path(path).is_file():
        return np.full(len(BUTTON_NAMES), BUTTON_THRESHOLD, np.float32)
    saved = load_checkpoint(path)
    return saved["model"]["button_thresholds"].float().numpy()


def latched_holds(held: np.ndarray) -> dict[str, np.ndarray]:
    """A track's ``held`` (bool ``[F, 8]``) and ``held_run`` fields."""
    return {"held": held, "held_run": held_runs(held)}


def camera_motion(track: Track) -> np.ndarray:
    """float32 ``[F, 2]``: a track's camera motion a frame: its ``turn`` (the
    IDM's label), else the turn of its gyro and stick by its fit (NaN where
    the fit is unknown)."""
    if track.turn is not None:
        return np.asarray(track.turn, np.float32)
    return turn(
        track.gyro.astype(np.float64), track.sticks.astype(np.float64), track.turn_coef
    ).astype(np.float32)


def range_stops(track: Track) -> np.ndarray:
    """int64 ``[F]``: the end (exclusive, in the track) of the range each of
    the track's frames is in, 0 for the frames outside them; the global
    ends once the tracks are concatenated (:class:`EventData` adds the
    offsets)."""
    out = np.zeros(len(track.count), np.int64)
    for first, stop in track.ranges:
        out[first:stop] = stop
    return out


def corpus_track(
    cache: Path,
    name: str,
    features: Path | None,
    coef: np.ndarray,
    pos_weight: np.ndarray,
    null: tuple | None = None,
    joint: tuple | None = None,
    waves: dict | None = None,
    frame_weight: np.ndarray | None = None,
) -> Track | None:
    """A labelled corpus job (``<video>/job-NN``) with its events and
    features; None when the feature cache lacks it (the policy learns only
    from the jobs it has features of, whichever inputs it reads), no
    features with ``features`` None. ``null`` (the IDM's thresholds, the
    weight and the run length) weights its null-action runs
    (:func:`null_weight`); ``joint`` (the IDM's thresholds and the joint
    buttons' indices) gives its combinations (:attr:`Track.combo`);
    ``waves`` (:func:`wave_weapons`) its weapon classes (:attr:`Track.weapon`);
    ``frame_weight`` (``--frame-weights``) multiplies its targets' weights."""
    feature_root = None if features is None else holder(features, f"{name}.npz")
    if features is not None and feature_root is None:
        return None
    path = holder(cache, f"{name}.npz") / f"{name}.npz"
    data = np.load(path)
    frames = len(data["valid"])
    feats = None
    if feature_root is not None:
        feats = load_features(feature_root, name, frames)
    probs = data["button_probs"].astype(np.float32)
    first = int(np.argmax(data["valid"]))
    weight = None if null is None else null_weight(data, *null)
    if frame_weight is not None:
        weight = framed(frame_weight, frames) * (1.0 if weight is None else weight)
    weapon = None
    if waves is not None:
        own = waves.get(name, [])
        weapon = weapon_frames(own, corpus_times(data["in_wave"], own), frames)
    combo = None
    if joint is not None:
        thresholds, buttons = joint
        combo = combo_of(latched_buttons(probs, thresholds), buttons).astype(np.int8)
    return Track(
        name=name,
        tokens=npz_member(path, "tokens"),
        motion=npz_member(path, "motion") if "motion" in data.files else None,
        count=data["in_wave"] & data["valid"],
        buttons=calibrated(probs, pos_weight),
        sticks=data["sticks"].astype(np.float32),
        gyro=data["gyro"].astype(np.float32),
        turn_coef=coef,
        ranges=[(first, frames)],
        events=event_arrays(probs, data["sticks"]),
        features=feats,
        raw_zr=probs[:, ZR] > ZR_LATCH[0],
        weight=weight,
        combo=combo,
        weapon=weapon,
        turn=data["turn"].astype(np.float32) if "turn" in data.files else None,
        **latched_holds(latched_buttons(probs, idm_thresholds())[:, TOTAL_INDEX]),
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
    sessions,
    ranges,
    cache: Path,
    features: Path | None,
    joint: list[int] | None = None,
    waves: dict | None = None,
) -> list[Track]:
    """The player's job sessions' segments (``ranges`` of a split part) with
    their true input, events and features (none with ``features`` None),
    with ``joint`` (button indices) their combinations and with ``waves``
    (:func:`wave_weapons`) their weapon classes (a frame every 1/30 s from
    the segment's start)."""
    out = []
    for track in session_tracks(sessions, ranges):
        session, video = track.name.split("/")
        stem = Path(video).stem
        entry = f"sessions/{session}/{stem}"
        data = np.load(holder(cache, f"{entry}.npz") / f"{entry}.npz")
        frames = min(len(track.mask), len(data["valid"]))
        found = None
        if features is not None:
            root = holder(features, f"{entry}.npz")
            found = None if root is None else load_features(root, entry, frames)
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
                motion=data["motion"][:frames] if "motion" in data.files else None,
                weapon=None
                if waves is None
                else weapon_frames(
                    waves.get(entry, []), np.arange(frames) / FPS, frames
                ),
                **latched_holds(track.buttons[:frames][:, TOTAL_INDEX].astype(bool)),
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
        aim_frames: int = 0,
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
        self.freeze = None
        self.whole = None
        self.aim = None
        if aim_frames:  # where the crosshair will be, from the labels' camera turn
            self.aim = cat(
                lambda t: aim_offsets(
                    turn(
                        t.gyro.astype(np.float64),
                        t.sticks.astype(np.float64),
                        t.turn_coef,
                    ),
                    aim_frames,
                ),
                torch.float16,
            )
        self.tokens = self.token_maps = None
        self.motion = self.motion_maps = None
        has_motion = bool(tracks) and all(t.motion is not None for t in tracks)
        if lean:  # each track's tokens where it has them, read by windows
            self.token_maps = [t.tokens for t in tracks]
            if has_motion:
                self.motion_maps = [t.motion for t in tracks]
        else:
            self.tokens = cat(lambda t: t.tokens, torch.float16)
            if has_motion:
                self.motion = cat(lambda t: t.motion, torch.float16)
        for t in tracks:  # the tracks' own copies are not read again
            t.tokens = t.motion = None
        self.count = cat(lambda t: t.count, torch.bool)
        self.turn = cat(camera_motion, torch.float32, field("turn"))
        self.val = cat(
            lambda t: np.zeros(len(t.count), bool) if t.val is None else t.val,
            torch.bool,
            field("val"),
        )
        width = len(TOTAL_BUTTONS)
        self.held = cat(
            lambda t: (
                np.zeros((len(t.count), width), bool) if t.held is None else t.held
            ),
            torch.bool,
            field("held"),
        )
        """bool ``[N, 8]``: the running totals' buttons held, latched."""
        self.held_run = cat(
            lambda t: (
                np.zeros((len(t.count), width), np.uint8)
                if t.held_run is None
                else t.held_run
            ),
            torch.uint8,
            field("held_run"),
        )
        """bool ``[N]``: the validation waves' frames (``--val-waves``)."""
        self._val_sums = None
        """float32 ``[N, 2]``: the camera's motion in each frame
        (:func:`camera_motion`), which a direct chunk's camera is graded on."""
        self.stop = cat(lambda t: range_stops(t), torch.int64)
        starts = np.repeat(self.offsets, frames)
        self.stop = torch.where(
            self.stop > 0, self.stop + torch.from_numpy(starts).to(self.storage), 0
        )
        """Each frame's range end (global, exclusive; 0 outside every
        range), which a chunk's frames stay before."""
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
        self.weapon = None
        if any(t.weapon is not None for t in tracks):
            self.weapon = cat(
                lambda t: (
                    np.full(len(t.count), -1, np.int8) if t.weapon is None else t.weapon
                ),
                torch.int8,
            )
        self.goal = None
        self.goal_drop = 0.0
        if any(t.goal is not None for t in tracks):  # unknown where a track has none
            self.goal = cat(
                lambda t: (
                    np.zeros((len(t.count), len(GOAL_FEATURES)), np.float16)
                    if t.goal is None
                    else t.goal
                ),
                torch.float16,
            )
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
                t.turn = t.val = t.held = t.held_run = None
                t.raw_zr = t.weight = t.combo = t.weapon = t.goal = None
            give_back()

    def set_goal_drop(self, share: float, seed: int = 0) -> None:
        """Leave the goal out (unknown) of ``share`` of each batch's windows,
        so that the policy also learns to act without one."""
        self.goal_drop = share
        self.goal_rng = np.random.default_rng(seed + 7)

    def set_freeze(
        self,
        stills,
        share: float,
        frames: tuple[int, int],
        at_starts: float,
        seed: int = 0,
    ) -> None:
        """Stillness augmentation: in ``share`` of the windows a batch holds,
        the inputs of ``frames`` (a range) frames in a row are frozen: each
        such frame's token is the still token (:class:`~agentzero.policy.stillness.Stills`)
        of the frame before the span, and its state, slots, shares and grid
        are that frame's; the targets keep their labels. ``at_starts`` of the
        spans end at a movement start of the window (where there is one),
        the rest anywhere, so that starts must come from what is on screen
        rather than from the picture's motion."""
        self.use_stills(stills)
        self.freeze = (share, frames, at_starts)
        self.freeze_rng = np.random.default_rng(seed)

    def use_stills(self, stills) -> None:
        """Read still tokens from ``stills``
        (:class:`~agentzero.policy.stillness.Stills`): ``still_rows``, each
        global store frame's row there (the newest it keeps at or before
        it)."""
        rows, has = [], []
        for t in self.tracks:
            need = (len(t.count) + EVERY - 1) // EVERY
            if t.name in stills:
                rows.append(stills.rows(t.name, need))
            else:  # none kept: its windows are never made still
                rows.append(np.full(need, -1, np.int64))
            has.append(t.name in stills)
        self.still_rows = np.concatenate(rows)
        self.has_stills = np.array(has, bool)
        """Whether each track has still tokens (the pack's entries): the
        others' windows are never made still."""
        missing = int((~self.has_stills).sum())
        if missing:
            print(f"{missing} tracks without still tokens: never still", flush=True)
        self.stills = stills

    def set_freeze_whole(self, stills, share: float, seed: int = 0) -> None:
        """Still windows: in ``share`` of the windows a batch holds, every
        position shows its own frame still, as the bot sees the world once it
        has stood for a while: its token is that frame's still token (the
        newest the pack keeps at or before it: every third store frame, at
        most 8 frames before) and its state, signals, slots, shares and grid
        are that kept frame's; the targets keep their labels, the next
        actions after that view. The batch marks the windows (``whole``,
        bool ``[B]``), whose positions :func:`window_states` reads each
        alone: a window that shows one frame throughout reads the same at
        any of its positions as that frame alone, so each position stands
        for its own frame repeated over the whole context."""
        self.use_stills(stills)
        self.whole = share
        self.whole_rng = np.random.default_rng([seed, 1])  # apart from the spans'

    def apply_whole(
        self,
        batch: dict,
        chosen: np.ndarray,
        stores: torch.Tensor,
        local: torch.Tensor,
    ) -> None:
        """Make the windows ``chosen`` (indices) still windows
        (:meth:`set_freeze_whole`) in ``batch`` in place; ``stores`` each
        window's first global store frame, ``local`` each position's frame
        in its track (on the storage)."""
        if not len(chosen):
            return
        b = torch.from_numpy(chosen).to(stores.device)
        every = self.stills.every
        kept = stores[b][:, None] + (local[b] // EVERY) // every * every
        rows = self.still_rows[kept.cpu().numpy()]
        still = np.asarray(self.stills.data[rows.reshape(-1)], np.float32)
        still = torch.from_numpy(still).view(*rows.shape, -1)
        for name in ("tokens", "motion", *HELD_INPUTS):
            if name not in batch:
                continue
            x = batch[name]
            if name == "tokens":
                value = still
            elif name == "motion":  # a still screen has no cell motion
                value = torch.zeros_like(x[: len(b)])
            elif name == "spatial":
                value = self.spatial_at(kept)
            else:
                value = getattr(self, name)[kept]
            x[b.to(x.device)] = value.to(x.device, x.dtype)

    def frozen_spans(self, batch: dict, length: int) -> list[tuple[int, int, int]]:
        """The windows of a batch to freeze and where: ``(window, held,
        last)`` (:meth:`set_freeze`)."""
        share, (low, high), at_starts = self.freeze
        rng = self.freeze_rng
        move = batch["move"].cpu().numpy()
        spans = []
        for b in np.flatnonzero(rng.random(len(move)) < share):
            n = int(rng.integers(low, high + 1))
            starts = np.flatnonzero(move[b, 1:] & ~move[b, :-1])
            starts = starts[starts >= n]
            if len(starts) and rng.random() < at_starts:
                last = int(rng.choice(starts))
            else:
                last = int(rng.integers(n, length))
            spans.append((int(b), last - n, last))
        return spans

    def apply_freeze(self, batch: dict, spans, store: torch.Tensor) -> None:
        """Freeze ``spans`` (:meth:`frozen_spans`) in ``batch`` in place;
        ``store`` the global store frame of each window's every position."""
        if not spans:
            return
        spans = [  # only the frames the still pack keeps
            span
            for span in spans
            if self.still_rows[store[span[0], span[1]].item()] >= 0
        ]
        if not spans:
            return
        held = np.array([store[b, h].item() for b, h, _ in spans])
        still = torch.from_numpy(
            np.asarray(self.stills.data[self.still_rows[held]], np.float32)
        )
        for i, (b, h, last) in enumerate(spans):
            tokens = batch["tokens"]
            tokens[b, h + 1 : last + 1] = still[i].to(tokens.device, tokens.dtype)
            if "motion" in batch:  # a still screen has no cell motion
                batch["motion"][b, h + 1 : last + 1] = 0
            for name in (
                "state",
                "signals",
                "slot_group",
                "slot_box",
                "shares",
                "spatial",
            ):
                if name in batch:
                    batch[name][b, h + 1 : last + 1] = batch[name][b, h]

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

    def val_hits(self, windows: np.ndarray, extent: int) -> np.ndarray:
        """int64 ``[n]``: each window's frames (``extent`` from its start: those
        it reads and grades) that lie in validation waves."""
        if self._val_sums is None:
            flags = self.val.cpu().numpy().astype(np.int64)
            self._val_sums = np.concatenate([[0], np.cumsum(flags)])
        start = self.offsets[windows[:, 0]] + windows[:, 1]
        stop = np.minimum(start + extent, len(self._val_sums) - 1)
        return self._val_sums[stop] - self._val_sums[start]

    def counted(self) -> int:
        """Frames that count, over the tracks' ranges."""
        return sum(int(t.count[a:b].sum()) for t in self.tracks for a, b in t.ranges)

    def batch(
        self,
        windows: np.ndarray,
        length: int,
        lead: int,
        min_context: int = 0,
        ahead: int = 0,
    ) -> dict[str, torch.Tensor]:
        """The batch of ``windows`` (rows of :meth:`windows`), on
        ``device``; with ``ahead``, the labels from the frame before the
        first target to ``ahead - 1`` frames past the last
        (:mod:`agentzero.policy.chunks`' strips: ``ahead_valid``, the frames
        that count inside the window's range, ``ahead_zr``, ``ahead_move``,
        ``ahead_buttons``, ``ahead_sticks``, ``ahead_gyro``, ``ahead_push``
        and ``ahead_start``, each ``[B, T + ahead, ...]``) and
        ``ahead_from``, the positions past ``min_context``."""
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
        motion = None
        if self.token_maps is not None:  # window by window from the maps
            rows = [self.token_maps[k][a : a + length] for k, a in windows]
            tokens = torch.from_numpy(np.stack(rows)).to(device)
            if self.motion_maps is not None:
                rows = [self.motion_maps[k][a : a + length] for k, a in windows]
                motion = torch.from_numpy(np.stack(rows)).to(device)
        else:
            tokens = self.tokens[seen]
            if self.motion is not None:
                motion = self.motion[seen]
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
        if ahead:  # every frame of each target's chunk (training's chunks)
            strip = target[:, :1] - 1 + torch.arange(length + ahead, device=device)
            inside = strip < self.stop[target[:, 0]][:, None]
            strip = strip.clamp(max=len(self.count) - 1)
            batch |= {
                "ahead_valid": self.count[strip] & inside,
                "ahead_zr": self.zr[strip],
                "ahead_move": self.move[strip],
                "ahead_buttons": self.buttons[strip],
                "ahead_sticks": self.sticks[strip],
                "ahead_gyro": self.gyro[strip],
                "ahead_turn": self.turn[strip],
                "ahead_held": self.held[strip],
                "ahead_run": self.held_run[strip],
                "ahead_push": self.push[strip],
                "ahead_start": self.start[strip],
                "ahead_from": pos >= max(0, min_context - 1),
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
        if motion is not None:  # the tokens' cell motion (a noflow policy's)
            batch["motion"] = motion
        if self.weight is not None:
            batch["weight"] = self.weight[target]
        if self.goal is not None:  # the return to come from each target
            goal = self.goal[target]
            if self.goal_drop > 0:  # some windows unconditioned (training only)
                drop = self.goal_rng.random(len(windows)) < self.goal_drop
                goal[torch.from_numpy(drop).to(goal.device)] = 0
            batch["goal"] = goal
        if self.combo is not None:
            batch["combo"] = self.combo[target]
        if self.weapon is not None:  # the weapon in hand at the frame seen
            batch["weapon"] = self.weapon[seen].long()
        if self.aim is not None:  # from the frame seen
            batch["aim"] = self.aim[seen]
        if self.device != self.storage:
            batch = {k: v.to(self.device, non_blocking=True) for k, v in batch.items()}
        if self.spatial_rows is not None:
            batch["spatial"] = self.spatial_at(stores[:, None] + local // EVERY)
        if self.freeze is not None:  # stillness augmentation (training only)
            spans = self.frozen_spans(batch, length)
            self.apply_freeze(batch, spans, stores[:, None] + local // EVERY)
        if self.whole is not None:  # still windows (training only)
            pick = self.whole_rng.random(len(windows)) < self.whole
            pick &= self.has_stills[windows[:, 0]]  # only tracks with still tokens
            self.apply_whole(batch, np.flatnonzero(pick), stores, local)
            batch["whole"] = torch.from_numpy(pick).to(self.device)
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


HELD_INPUTS = ("state", "signals", "slot_group", "slot_box", "shares", "spatial")
"""The inputs a still window holds at each position's kept frame
(:meth:`EventData.set_freeze_whole`), as stillness augmentation freezes
them beside the tokens."""

INPUT_KEYS = (
    "state",
    "signals",
    "slot_group",
    "slot_box",
    "shares",
    "spatial",
    "actions",
    "weapon",
    "goal",
)


def model_inputs(batch: dict) -> dict:
    """The inputs :meth:`~agentzero.policy.events.EventPolicy.fuse` reads."""
    return {k: batch[k] for k in INPUT_KEYS if k in batch}


def add_chunk_losses(
    model: EventPolicy,
    outputs: dict,
    batch: dict,
    pos_weight,
    hazard_entropy,
    losses: dict,
    later_weight: float = 1.0,
) -> None:
    """A chunked policy's losses (:mod:`agentzero.policy.chunks`) added to the
    target's (``losses``, :func:`~agentzero.policy.events.event_loss`'s) in
    place: the target's total kept as ``target``, the total becoming the
    chunk's (each later frame weighing ``later_weight`` against the target,
    :func:`~agentzero.policy.chunks.chunk_total`)."""
    c = model.config
    losses["target"] = losses["total"]
    if c.ahead > 1:
        part = ahead_loss(outputs, batch, pos_weight, hazard_entropy, c.ahead)
        losses |= part
        losses["total"] = chunk_total(
            losses["total"], part["ahead"], c.ahead, later_weight
        )
    if c.maneuvers:
        part = maneuver_loss(
            outputs,
            batch,
            model.maneuver_prototypes,
            c.maneuver_frames,
            c.maneuver_bin,
        )
        losses |= part
        later = MANEUVER_WEIGHT * part["maneuver"]
        losses["total"] = chunk_total(
            losses["total"], later, c.maneuver_frames, later_weight
        )


def window_states(
    model: EventPolicy,
    tokens: torch.Tensor,
    inputs: dict,
    whole: torch.Tensor | None = None,
) -> torch.Tensor:
    """The transformer's states of a batch's windows
    (:meth:`~agentzero.policy.events.EventPolicy.event_states`), each position
    of a still window (``whole``, bool ``[B]``,
    :meth:`EventData.set_freeze_whole`) read alone: rotary attention turns
    the keys only, so a window that shows one frame throughout (its values
    alike) reads the same at each of its positions as that frame alone, and
    each position of a still window stands for its own frame repeated over
    the whole context."""
    if whole is None or not bool(whole.any()):
        return model.event_states(tokens, inputs)
    t = tokens.shape[1]
    still = torch.nonzero(whole)[:, 0]
    rest = torch.nonzero(~whole)[:, 0]

    def alone(x: torch.Tensor) -> torch.Tensor:  # [n, T, ...] -> [n * T, 1, ...]
        return x[still].reshape(len(still) * t, 1, *x.shape[2:])

    states = model.event_states(alone(tokens), {k: alone(v) for k, v in inputs.items()})
    parts, order = [states.reshape(len(still), t, -1)], [still]
    if len(rest):
        parts.append(
            model.event_states(tokens[rest], {k: v[rest] for k, v in inputs.items()})
        )
        order.append(rest)
    return torch.cat(parts)[torch.argsort(torch.cat(order))]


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
    aims = ([], [])
    ahead = chunk_frames(model.config)
    for a in range(0, len(windows), 64):
        batch = data.batch(
            windows[a : a + 64], args.context, args.lead, args.min_context, ahead
        )
        with torch.autocast(data.device.type, torch.bfloat16):
            tokens = model.input_tokens(batch["tokens"], batch.get("motion"))
            states = model.event_states(tokens, model_inputs(batch))
            outputs = model.read(states, grid=batch.get("spatial"))
        target = targets(batch)
        losses = event_loss(
            outputs, target, batch, pos_weight, hazard_entropy, aim_head=model.aim_head
        )
        if ahead:
            add_chunk_losses(
                model,
                outputs,
                batch,
                pos_weight,
                hazard_entropy,
                losses,
                getattr(args, "later_weight", 1.0),
            )
        if "aim_offset" in outputs:  # the expected place against the target's
            known = batch["mask"] & torch.isfinite(batch["aim"].float()).all(-1)
            px = outputs["aim_offset"].float() * known.new_tensor(
                model.aim_head.cell_px, dtype=torch.float32
            )
            aims[0].append(px[known].cpu().numpy())
            aims[1].append(batch["aim"].float()[known].cpu().numpy())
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
    if aims[0]:  # the aim head's expected place against the target's, per axis
        got, want = np.concatenate(aims[0]), np.concatenate(aims[1])
        for k, axis in enumerate("xy"):
            if len(got) > 2 and got[:, k].std() > 0 and want[:, k].std() > 0:
                metrics[f"aim_r_{axis}"] = float(
                    np.corrcoef(got[:, k], want[:, k])[0, 1]
                )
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
        for corpus_dir in args.corpus_dir
        for j in read_segments(corpus_dir / "segments.jsonl")
        if holder(args.cache, f"{j['id']}/job-{j['job']:02d}.npz") is not None
    ]
    only = getattr(args, "only_jobs", None)
    if only is not None:  # another run's jobs (pixel_train --train-features)
        jobs = [j for j in jobs if j in only]
    wave_weapon = None
    if args.experts or args.only_weapon or args.weapon_input or args.weapon_head:
        wave_weapon = wave_weapons(args.waves)
    weighed = FrameWeights(args.frame_weights) if args.frame_weights else None
    goals = FrameWeights([args.goal]) if args.goal else None
    waves = read_val_waves(args.val_waves) if args.val_waves else None
    held = encoder_held_out() if args.encoder_held else set()
    if waves is not None:  # every video trains; its validation waves are masked
        held, args.test_videos = set(), []
    if args.hold_out and waves is None:
        held |= {
            line.strip()
            for line in args.hold_out.read_text().splitlines()
            if line.strip()
        }
    if args.limit_jobs:
        jobs = [j for j in jobs if holder(args.features, f"{j}.npz") is not None]
        jobs = (
            jobs[: args.limit_jobs] + [j for j in jobs if j.split("/")[0] in held][:2]
        )
    train, val_azu = [], []
    features = None if args.all_jobs else args.features
    for name in jobs:
        if name.split("/")[0] in args.test_videos:
            continue  # the test set: never read while training
        is_held = name in held or name.split("/")[0] in held
        if is_held and args.all_jobs and holder(args.features, f"{name}.npz") is None:
            continue  # the same held-out jobs as the runs with features
        weigh = None if is_held else null  # validation reads every frame
        frame_weight = None if is_held or weighed is None else weighed.get(name)
        track = corpus_track(
            args.cache,
            name,
            features,
            coef,
            pos_weight,
            weigh,
            joint,
            wave_weapon,
            frame_weight,
        )
        if track is None:
            continue
        if waves is not None:
            track.val = wave_frames(len(track.count), waves.get(name, []))
        if goals is not None and not is_held:  # the held-out jobs: unknown
            track.goal = goal_frames(goals.get(name), len(track.count))
        (val_azu if is_held else train).append(track)
    if args.train_share < 1:  # a share of the jobs, nested across shares
        keep = shared_jobs([t.name for t in train], args.train_share)
        train = [t for t in train if t.name in keep]
    if args.train_sessions:  # the player's own sessions, true input
        names, rows = train_names, splits["train"]
        if waves is not None:  # every usable session, its validation waves masked
            names = sorted(
                {r.session for part in ("train", "val") for r in splits[part]}
                - left_out
            )
            rows = splits["train"] + splits["val"]
        tracks = session_event_tracks(
            [load_session(root / n) for n in names],
            rows,
            args.cache,
            features,
            joint_buttons,
            wave_weapon,
        )
        for t in tracks:
            if waves is not None:
                t.val = wave_frames(len(t.count), waves.get(t.name, []))
        train += tracks
    val_names = sorted({r.session for r in splits["val"]} - left_out)
    if waves is not None:  # the sessions' validation is in their waves
        val_names = []
    if args.limit_jobs:
        val_names = val_names[:2]
    val = session_event_tracks(
        [load_session(root / n) for n in val_names],
        splits["val"],
        args.cache,
        features,
        joint_buttons,
        wave_weapon,
    )
    if wave_weapon is not None:
        for part, tracks in (("training", train), ("val_azu", val_azu), ("val", val)):
            weapon_coverage(part, tracks)
        if args.only_weapon:  # that class's frames alone count
            k = WEAPON_CLASSES.index(args.only_weapon)
            for t in [*train, *val_azu, *val]:
                t.count = t.count & (t.weapon == k)
            train = [t for t in train if t.count.any()]
            val_azu = [t for t in val_azu if t.count.any()]
            val = [t for t in val if t.count.any()]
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
    if weighed is not None:
        print(weights_summary(train, weighed), flush=True)
    host = torch.device("cpu")
    aim = args.aim_frames if args.aim else 0
    return (
        EventData(train, device, host, pack, lean=True, aim_frames=aim),
        EventData(val_azu, device, host, pack, lean=True, aim_frames=aim)
        if val_azu
        else None,
        EventData(val, device, host, pack, lean=True, aim_frames=aim) if val else None,
        coef,
        bias,
        pack,
    )


def wave_frames(frames: int, waves: list[tuple[int, int]]) -> np.ndarray | None:
    """bool ``[frames]``: a track's validation waves' frames (None: none)."""
    if not waves:
        return None
    out = np.zeros(frames, bool)
    for a, b in waves:
        out[max(0, a) : min(frames, b)] = True
    return out


def shared_jobs(names: list[str], share: float) -> set[str]:
    """``share`` of the jobs ``names``, the first by their names' SHA-1, so
    that a smaller share's jobs are a larger one's too (a data-scaling
    curve's points nest)."""
    import hashlib

    order = sorted(names, key=lambda n: hashlib.sha1(n.encode()).hexdigest())
    return set(order[: round(share * len(order))])


def direct_first(args) -> int:
    """The first position of a window a direct policy's loss counts: the
    positions with ``min_context`` frames of context."""
    return max(0, args.min_context - 1)


def weapon_loss(logits: torch.Tensor, weapon: torch.Tensor) -> dict:
    """The weapon head's cross-entropy (``weapon``) and agreement
    (``weapon_acc``) a frame against the banner's class (``weapon`` long
    ``[B, T]``, -1 unknown and left out), from its ``logits`` ``[B, T,
    classes]``."""
    known = weapon >= 0
    count = known.sum().clamp(min=1)
    ce = F.cross_entropy(
        logits.float().flatten(0, -2),
        weapon.clamp(min=0).long().flatten(),
        reduction="none",
    ).view_as(weapon)
    with torch.no_grad():
        right = (logits.argmax(-1) == weapon) & known
    return {"weapon": (ce * known).sum() / count, "weapon_acc": right.sum() / count}


def first_chunk(x: torch.Tensor, first: int, frames: int, t: int) -> torch.Tensor:
    """Each window's first counted position's chunk of a strip ``x`` (the
    ``frames`` frames from its target, :func:`~agentzero.policy.chunks.strip_windows`)."""
    from agentzero.policy.chunks import strip_windows

    return strip_windows(x[:, first:], frames, t)[:, 0, 1:]


@torch.no_grad()
def chunk_anchors(
    train: EventData, windows: np.ndarray, args, config, count: int = 20000
) -> torch.Tensor:
    """The plans' anchors (``EventConfig.plans``,
    :func:`~agentzero.policy.totals.plan_anchors`) from ``count`` training
    windows' chunks (drawn with the run's seed) whose frames all count and
    whose camera is known."""
    from agentzero.policy.totals import plan_anchors, stick_vectors

    rng = np.random.default_rng(args.seed + 5)
    chosen = windows[rng.choice(len(windows), min(count, len(windows)), replace=False)]
    first, frames = direct_first(args), config.direct
    sticks, cameras = [], []
    for a in range(0, len(chosen), 256):
        batch = train.batch(
            chosen[a : a + 256], args.span, args.lead, args.min_context, frames
        )
        t = batch["mask"].shape[1] - first
        take = functools.partial(first_chunk, first=first, frames=frames, t=t)
        ok = take(batch["ahead_valid"]).all(-1) & batch["ahead_from"][first]
        camera = take(batch["ahead_turn"]).float()
        ok = ok & torch.isfinite(camera).all(-1).all(-1)
        sticks.append(stick_vectors(take(batch["ahead_sticks"]))[ok].cpu())
        cameras.append(camera[ok].cpu())
    return plan_anchors(torch.cat(sticks), torch.cat(cameras), config.plans)


@torch.no_grad()
def validate_direct(
    model: EventPolicy, data: EventData, args, windows: np.ndarray | None = None
) -> dict:
    """A direct policy's loss parts and agreements over ``data``'s targets,
    each read once with a whole context (windows of ``span`` frames whose
    counted positions tile the targets; or the ``windows`` given)."""
    model.eval()
    first = direct_first(args)
    stride = model.config.direct if model.config.window else args.span - first
    if windows is None:
        windows = data.windows(args.span, args.lead, max(1, stride))
    sums, weights = {}, {}
    for a in range(0, len(windows), 32):
        batch = data.batch(
            windows[a : a + 32],
            args.span,
            args.lead,
            args.min_context,
            model.config.direct,
        )
        with torch.autocast(data.device.type, torch.bfloat16):
            tokens = model.input_tokens(batch["tokens"], batch.get("motion"))
            states = model.event_states(tokens, model_inputs(batch))
            outputs = model.direct_outputs(states[:, first:])
            weapon = None
            if model.weapon_head is not None and "weapon" in batch:
                weapon = model.weapon_logits(tokens, model_inputs(batch))
        if model.config.totals:
            losses = totals_loss(
                outputs,
                batch,
                model.config.direct,
                first,
                model.config.totals,
                getattr(args, "technique_weight", 0.0),
                getattr(args, "totals_anchor", 0.0),
            )
            losses["direct"] = losses["totals"]
        else:
            losses = direct_loss(outputs, batch, model.config.direct, first)
        if weapon is not None:
            losses |= weapon_loss(weapon, batch["weapon"])
        frames = float(batch["mask"][:, first:].sum())
        for key, value in losses.items():
            sums[key] = sums.get(key, 0.0) + float(value) * frames
            weights[key] = weights.get(key, 0.0) + frames
    model.train()
    metrics = {f"loss_{k}": sums[k] / max(weights[k], 1.0) for k in sums}
    metrics["loss_total"] = metrics.get("loss_direct", float("nan"))
    metrics["frames"] = weights.get("direct", 0.0)
    return metrics


def weights_summary(train: list[Track], weighed: FrameWeights) -> str:
    """A line on the frame weights of the training jobs that have them."""
    chosen = [t for t in train if weighed.get(t.name) is not None]
    if not chosen:
        return "frame weights: none of the training jobs has any"
    w = np.concatenate([t.weight[t.count] for t in chosen])
    counted = sum(int(t.count.sum()) for t in train)
    quantiles = "/".join(f"{np.quantile(w, q):.2f}" for q in (0.1, 0.5, 0.9))
    return (
        f"frame weights: {len(chosen)} of {len(train)} training jobs "
        f"({len(w) / max(counted, 1):.1%} of the counted frames), their weights "
        f"mean {w.mean():.3f}, 10/50/90% {quantiles}, max {w.max():.2f}, effective "
        f"share {w.sum() ** 2 / (w**2).sum() / len(w):.2f}"
    )


def weapon_coverage(part: str, tracks: list[Track]) -> None:
    """Print how the counted frames of ``tracks`` fall into the weapon
    classes (:attr:`Track.weapon`)."""
    classes = np.concatenate([t.weapon[t.count] for t in tracks]) if tracks else []
    if not len(classes):
        return
    shares = [
        f"{name} {np.mean(classes == k):.1%}"
        for k, name in enumerate(WEAPON_CLASSES)
        if (classes == k).any()
    ]
    print(
        f"{part}: weapons of the counted frames: {', '.join(shares)}; "
        f"unknown {np.mean(classes < 0):.1%}",
        flush=True,
    )


DECISION_CONTEXT = 200
"""A decision frame counts in a window when at least this many frames of
the window come before it (its context)."""


def decision_frames(
    data: EventData, events: Path | None, still: bool, still_px: float = 0.5
) -> dict[int, np.ndarray]:
    """The targets worth more (``--oversample``), per track: the frames of
    the kills and boss encounters of ``events`` (the perception work's
    ``events.json``: store frames of the last seconds before each kill, a
    store frame ``k`` the frames ``3 k`` to ``3 k + 2``; throws left out),
    and with ``still`` the movement starts the labels show after a still
    camera (the 10 frames before turning under ``still_px`` a frame on
    average: the starts a still screen must give)."""
    by_name = {name: k for k, name in enumerate(data.names)}
    out: dict[int, set] = {}
    if events is not None:
        for event in json.loads(events.read_text()):
            k = by_name.get(event.get("entry"))
            if k is None or event.get("kind") == "throw":
                continue
            for frame, *_ in event["frames"]:
                out.setdefault(k, set()).update(
                    range(EVERY * frame, EVERY * frame + EVERY)
                )
    if still:
        move = data.move.cpu().numpy()
        gyro = data.gyro.cpu().numpy().astype(np.float64)
        sticks = data.sticks.cpu().numpy().astype(np.float64)
        coef = data.turn_coef.cpu().numpy().astype(np.float64)
        for k, a in enumerate(data.offsets):
            n = len(data.tracks[k].count)
            m = move[a : a + n]
            if not np.isfinite(coef[k]).all():
                continue
            speed = np.abs(turn(gyro[a : a + n], sticks[a : a + n], coef[k])).sum(1)
            recent = np.convolve(speed, np.ones(10) / 10)[
                :n
            ]  # the 10 frames up to each
            starts = np.flatnonzero(m[1:] & ~m[:-1]) + 1
            starts = starts[(starts >= 10) & (recent[starts - 1] < still_px)]
            out.setdefault(k, set()).update(starts.tolist())
    return {k: np.array(sorted(v), np.int64) for k, v in out.items()}


def decision_windows(
    windows: np.ndarray, frames: dict[int, np.ndarray], context: int, lead: int
) -> np.ndarray:
    """The rows of ``windows`` (``(track, first)``) that hold a decision
    frame (:func:`decision_frames`) as a target with at least
    :data:`DECISION_CONTEXT` frames before it in the window."""
    keep = np.zeros(len(windows), bool)
    for k, wanted in frames.items():
        rows = np.flatnonzero(windows[:, 0] == k)
        if not len(rows) or not len(wanted):
            continue
        first = windows[rows, 1]
        for chunk in range(0, len(wanted), 256):  # [windows, targets] in pieces
            position = wanted[None, chunk : chunk + 256] - lead - first[:, None]
            hit = ((position >= DECISION_CONTEXT) & (position < context)).any(1)
            keep[rows[hit]] = True
    return windows[keep]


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


RESUME = "resume.pt"
"""The run's state in ``--out`` for ``--resume`` (:func:`save_resume`)."""

STOP = "STOP"
"""A file in ``--out`` that stops the run within 100 steps, its state saved
first (a GPU wanted back: win11 by day)."""

RESUME_INFO = "resume.json"
"""What :data:`RESUME` holds, beside it (:func:`write_resume_info`)."""

RESUME_MINUTES = 60.0
"""The user's checkpoint rule (10-10): a run's state is saved by time, when
this many minutes have passed since its start or its last save, and at
every epoch's end before the epoch is validated or scored."""


def code_commit() -> str | None:
    """The commit of the code running: a snapshot's ``COMMIT`` beside its
    package (``runs/chunks/run.py``'s), else its checkout's ``HEAD``."""
    import subprocess

    import agentzero

    package = Path(agentzero.__file__).resolve().parent
    marker = package.parent / "COMMIT"
    if marker.is_file():
        return marker.read_text().strip()
    try:
        out = subprocess.run(
            ["git", "-C", str(package), "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            check=True,
        )
    except OSError, subprocess.CalledProcessError:
        return None
    return out.stdout.strip()


def jobs_digest(names: list[str]) -> str:
    """A SHA-1 of a run's tracks (their names, sorted): two runs' data told
    apart at a glance."""
    import hashlib

    return hashlib.sha1("\n".join(sorted(names)).encode()).hexdigest()


def write_resume_info(path: Path, info: dict) -> None:
    """:data:`RESUME_INFO`: what a saved state is (the step, epoch and data
    position, the wall time since the run's start, the data and its digest,
    the validation waves, the code's commit, the arguments), written beside
    and renamed over."""
    info = {
        "saved_at": datetime.now().astimezone().isoformat(timespec="seconds")
    } | info
    part = path.with_name(path.name + ".part")
    part.write_text(json.dumps(info, indent=1, default=str) + "\n")
    part.replace(path)


GENERATORS = ("goal_rng", "freeze_rng", "whole_rng")
"""The training data's random generators that a resumed run takes up again."""


def save_resume(
    path: Path, model, optimizer, step: int, best, stale, generators, wall_s=0.0
):
    """The run's state after ``step`` for ``--resume``: the weights, the
    optimizer's state, the validations' best and how many since, every
    random generator (numpy's by name, torch's) and the training's wall time
    so far (``wall_s``); written beside and renamed over, so a run stopped
    while writing keeps the one before."""
    state = {
        "wall_s": wall_s,
        "model": model.state_dict(),
        "optimizer": optimizer.state_dict(),
        "step": step,
        "best_val": best,
        "stale": stale,
        "generators": {k: g.bit_generator.state for k, g in generators.items()},
        "torch_rng": torch.get_rng_state(),
        "cuda_rng": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [],
    }
    part = path.with_name(path.name + ".part")
    torch.save(state, part)
    part.replace(path)


def keep_rows_until(path: Path, step: int) -> None:
    """``metrics.jsonl`` as it was after ``step`` (a resumed run logs the
    later steps again; a line torn by the stop is dropped)."""
    if not path.exists():
        return
    kept = []
    for line in path.read_text().splitlines():
        try:
            row = json.loads(line)
        except json.JSONDecodeError:
            continue
        if row.get("step", 0) <= step:
            kept.append(line + "\n")
    part = path.with_name(path.name + ".part")
    part.write_text("".join(kept))
    part.replace(path)


def main() -> None:
    """Command line entry point."""
    parser = argparse.ArgumentParser(description="Train the event policy.")
    parser.add_argument(
        "--features",
        type=Path,
        nargs="+",
        required=True,
        help="the encoder's feature caches (the first holding an entry gives it; "
        "the first's groups.json): their jobs are the ones trained on",
    )
    parser.add_argument(
        "--cache",
        type=Path,
        nargs="+",
        default=[CACHE / "v4"],
        help="the token caches (the first holding a job gives it)",
    )
    parser.add_argument(
        "--corpus-dir",
        type=Path,
        nargs="+",
        default=[CORPUS],
        help="the corpora whose jobs are trained on (the player's own archive, "
        "agentzero.policy.corpus.OWN_ARCHIVE, beside the top players' to take it in)",
    )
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
        "--spatial-pool",
        type=int,
        nargs=2,
        default=None,
        metavar=("ROWS", "COLS"),
        help="average the grid into these cells before the token's convolution",
    )
    parser.add_argument(
        "--aim",
        action="store_true",
        help="the aim head: where the crosshair will be --aim-frames on, over the "
        "grid's cells, feeding the camera turn's head (needs --spatial)",
    )
    parser.add_argument("--aim-frames", type=int, default=AIM_FRAMES)
    parser.add_argument(
        "--aim-pool",
        type=int,
        nargs=2,
        default=None,
        metavar=("ROWS", "COLS"),
        help="the cells the aim head reads the grid at (default the grid's own)",
    )
    parser.add_argument(
        "--freeze",
        type=float,
        default=0.0,
        help="stillness augmentation: the share of windows with a span of frames "
        "frozen to a still screen (needs --stills)",
    )
    parser.add_argument("--freeze-frames", type=int, nargs=2, default=[4, 15])
    parser.add_argument(
        "--freeze-starts",
        type=float,
        default=0.5,
        help="the share of the frozen spans that end at a movement start",
    )
    parser.add_argument(
        "--freeze-whole",
        type=float,
        default=0.0,
        help="the share of windows still throughout: each position its own "
        "frame's still view, its state, slots and grid held there, the next "
        "actions as they were (needs --stills)",
    )
    parser.add_argument(
        "--stills",
        type=Path,
        help="the still tokens' pack (agentzero.policy.stillness)",
    )
    parser.add_argument(
        "--layers",
        type=int,
        default=0,
        help="the transformer's layers (default the IDM's)",
    )
    parser.add_argument("--heads", type=int, default=0, help="its heads (the IDM's)")
    parser.add_argument(
        "--hidden",
        type=int,
        default=0,
        help="its width (the tokens' by default; wider: projected in)",
    )
    parser.add_argument(
        "--noflow",
        action="store_true",
        help="tokens without the IDM's cell motion (its flow part as for no motion): "
        "the picture's own motion is not handed to the policy directly",
    )
    parser.add_argument(
        "--experts",
        action="store_true",
        help="an expert per weapon class, hard routed by the wave's weapon "
        "(--waves): a feed-forward block added to the transformer's states",
    )
    parser.add_argument(
        "--only-weapon",
        choices=WEAPON_CLASSES,
        help="learn (and validate) on the waves of this weapon class alone",
    )
    parser.add_argument(
        "--waves",
        type=Path,
        default=WAVES,
        help="every wave's weapon (agentzero.state.waves), for --experts and "
        "--only-weapon",
    )
    parser.add_argument(
        "--oversample",
        type=float,
        default=1.0,
        help="draw the windows that hold a decision frame (--decisions, "
        "--decision-still) this many times as often",
    )
    parser.add_argument(
        "--decisions",
        type=Path,
        help="the perception work's kill and boss events (events.json)",
    )
    parser.add_argument(
        "--decision-still",
        action="store_true",
        help="movement starts after a still camera count as decisions too",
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
    parser.add_argument(
        "--frame-weights",
        type=Path,
        nargs="+",
        help="npz files of frame weights per job (<video>__job-NN; "
        "agentzero.policy.own_value weights): the training jobs' targets weighed "
        "by them (AWR), the others 1",
    )
    parser.add_argument(
        "--goal",
        type=Path,
        help="an npz of each job's own return to come per frame (<video>__job-NN; "
        "agentzero.policy.own_value goals): read as the hindsight goal "
        "(return-conditioned imitation), unknown for the jobs it lacks and the "
        "held-out ones",
    )
    parser.add_argument(
        "--goal-drop",
        type=float,
        default=0.25,
        help="the share of the training windows with the goal left out",
    )
    parser.add_argument(
        "--ahead",
        type=int,
        default=0,
        help="the per-frame chunk (agentzero.policy.chunks): every frame's heads "
        "from the target to AHEAD - 1 frames after it, the loss the mean over "
        "them (30: a second, 60: two)",
    )
    parser.add_argument(
        "--maneuvers",
        type=Path,
        help="a maneuver vocabulary (agentzero.policy.chunks maneuvers): a "
        "categorical over its prototypes of the chunk from each target",
    )
    parser.add_argument(
        "--maneuver-k",
        type=int,
        default=128,
        help="the vocabulary's size, of the file's",
    )
    parser.add_argument(
        "--later-weight",
        type=float,
        default=1.0,
        help="each later frame of the chunk against the target (1: every frame "
        "alike; 1 / (H - 1): the chunk an auxiliary loss as heavy as the target)",
    )
    parser.add_argument(
        "--direct",
        type=int,
        default=0,
        help="the direct chunk (the user's design): the raw keys of the DIRECT frames "
        "from each target, a plain loss a frame, nothing else (no hazards, no head for "
        "the next frame apart)",
    )
    parser.add_argument(
        "--span",
        type=int,
        default=0,
        help="frames of a training window (default --context); longer than the "
        "context, attention is banded at the context and only the positions with a "
        "whole context count (give --min-context the context)",
    )
    parser.add_argument(
        "--window",
        action="store_true",
        help="the user's window scheme (with --direct; give --lead 1): one prediction "
        "a window of --context frames, from its newest position after attention over "
        "the whole window both ways, of the --direct frames right after it",
    )
    parser.add_argument(
        "--totals",
        choices=("forward", "both", "early"),
        help="with --direct: grade the chunk by each key's running totals with this "
        "time weighting (agentzero.policy.totals) instead of frame by frame",
    )
    parser.add_argument(
        "--technique-weight",
        type=float,
        default=0.0,
        help="--totals: the techniques' running totals' weight in the loss (0: none)",
    )
    parser.add_argument(
        "--totals-anchor",
        type=float,
        default=0.0,
        help="--totals: the weight of a plain cross-entropy a frame of the totals' "
        "buttons beside their totals (the chance held at the mean, not the median)",
    )
    parser.add_argument(
        "--plans",
        type=int,
        default=0,
        help="--totals: the stick and the camera as this many candidate plans, "
        "graded by the nearest one alone, each with a score (0: their paths "
        "regressed, which shrinks them where the way is unsure)",
    )
    parser.add_argument(
        "--weapon-head",
        action="store_true",
        help="the weapon class in hand read from each frame's features, against "
        "the banner's class, its distribution read beside the tokens",
    )
    parser.add_argument(
        "--weapon-weight",
        type=float,
        default=1.0,
        help="--weapon-head: the weight of its cross-entropy",
    )
    parser.add_argument(
        "--graph-loss",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="--totals on the GPU: the loss as CUDA graphs (two launches a step "
        "instead of hundreds of kernels); --no-graph-loss runs it as it is",
    )
    parser.add_argument(
        "--weapon-input",
        action="store_true",
        help="read the wave's weapon class (--waves, the banners' reads) beside the "
        "tokens",
    )
    parser.add_argument(
        "--window-stride",
        type=int,
        default=4,
        help="frames between the training windows' starts (--window)",
    )
    parser.add_argument(
        "--passes",
        type=float,
        default=0.0,
        help="--window: passes over every training window, each shuffled (the steps "
        "follow from them; 0: --steps, windows drawn at random)",
    )
    parser.add_argument(
        "--val-waves",
        type=Path,
        help="validation waves (agentzero.policy.chunks val-waves): every video "
        "trains, no window touches these waves, validation lies wholly inside "
        "them (by source); instead of --hold-out and the held-out sessions",
    )
    parser.add_argument(
        "--train-share",
        type=float,
        default=1.0,
        help="train on this share of the training jobs (nested by their names' "
        "SHA-1: a data-scaling curve)",
    )
    parser.add_argument(
        "--train-sessions",
        action="store_true",
        help="also the player's training sessions of --splits (true input; not the "
        "bot's, the idle controller's or practice)",
    )
    parser.add_argument(
        "--val-at-start",
        action="store_true",
        help="validate once before the first step too (the losses at initialisation)",
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="go on from --out's resume.pt when it is there (the weights, the "
        "optimizer's state, the step, the random generators; the metrics after it "
        "dropped), else start; the same command line restarts a run that stopped",
    )
    parser.add_argument(
        "--stop-after",
        type=int,
        default=0,
        help="--passes: stop after this many passes, the learning rate's schedule "
        "still that of --passes (the first epochs of a longer run, to compare "
        "runs at equal epochs)",
    )
    parser.add_argument(
        "--resume-minutes",
        type=float,
        default=RESUME_MINUTES,
        help="write resume.pt (and resume.json beside it) when this many minutes "
        "have passed since the run's start or its last save, and at each pass's "
        "end before its validation (--passes); removed when the run ends",
    )
    parser.add_argument(
        "--resume-every",
        type=int,
        default=0,
        help="also every N steps (0: by time alone)",
    )
    parser.add_argument("--limit-jobs", type=int, default=0, help="a smoke test")
    parser.add_argument(
        "--all-jobs",
        action="store_true",
        help="every labelled job, tokens and own actions only (no encoder input; "
        "--features still names the held-out jobs)",
    )
    args = parser.parse_args()
    if args.aim and not args.spatial:
        parser.error("--aim reads the grid: give --spatial")
    if sum([args.ahead > 1, bool(args.maneuvers), args.direct > 0]) > 1:
        parser.error("one kind of chunk at a time: --ahead, --maneuvers or --direct")
    args.span = args.span or args.context
    if args.span < args.context:
        parser.error("--span is at least the context")
    if args.window:  # one prediction a window: its newest position alone
        if not args.direct:
            parser.error("--window predicts a direct chunk: give --direct")
        args.span = args.context
        args.min_context = args.context
    prototypes, maneuver_frames, maneuver_bin = None, 0, 1
    if args.maneuvers:
        prototypes, maneuver_frames, maneuver_bin = load_maneuvers(
            args.maneuvers, args.maneuver_k
        )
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
    if (args.freeze > 0 or args.freeze_whole > 0) and args.stills is None:
        parser.error("--freeze and --freeze-whole need --stills")
    train, val_azu, val, coef, bias, pack = load_data(args, device)
    if args.goal:  # some windows without their goal: the policy without one too
        train.set_goal_drop(args.goal_drop, args.seed)
    if args.freeze > 0 or args.freeze_whole > 0:
        from agentzero.policy.stillness import Stills

        stills = Stills(args.stills)
        if args.freeze > 0:  # stillness augmentation of the training windows
            train.set_freeze(
                stills,
                args.freeze,
                tuple(args.freeze_frames),
                args.freeze_starts,
                args.seed,
            )
        if args.freeze_whole > 0:  # still windows: the bot's view once it stood
            train.set_freeze_whole(stills, args.freeze_whole, args.seed)
    idm = load_checkpoint(args.idm)
    sizes = ("d_model", "layers", "heads", "mlp_ratio", "height", "width")
    sizes += ("motion", "pool", "flow", "turn")
    table = json.loads((args.features[0] / "groups.json").read_text())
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
        goal=len(GOAL_FEATURES) if args.goal else 0,
        joint=tuple(args.joint),
        spatial=0 if pack is None else pack.channels,
        spatial_grid=GRID if pack is None else tuple(pack.grid),
        spatial_pool=tuple(args.spatial_pool or ()),
        aim=args.aim,
        aim_pool=tuple(args.aim_pool or ()),
        aim_frames=args.aim_frames,
        noflow=args.noflow,
        experts=WEAPON_CLASSES if args.experts else (),
        state_adversary=args.adversary_weight > 0,
        ahead=args.ahead if args.ahead > 1 else 0,
        direct=args.direct,
        banded=(args.direct > 0 or args.span > args.context) and not args.window,
        window=args.window,
        totals=args.totals or "",
        weapon_input=args.weapon_input,
        plans=args.plans,
        weapon_head=args.weapon_head,
        maneuvers=0 if prototypes is None else len(prototypes),
        maneuver_frames=maneuver_frames,
        maneuver_bin=maneuver_bin,
        **{k: v for k, v in idm["config"].items() if k in sizes},
    )
    if args.layers or args.heads or args.hidden:  # a transformer of its own size
        config.layers = args.layers or config.layers
        config.heads = args.heads or config.heads
        config.hidden = args.hidden or config.hidden
    model = build_event_policy(config, idm)
    if prototypes is not None:  # the vocabulary rides in the checkpoint
        model.maneuver_prototypes.copy_(torch.from_numpy(prototypes))
    strip_frames = chunk_frames(config)
    if args.init:  # every weight, the frozen parts' too, from that run
        start = torch.load(args.init, map_location="cpu", weights_only=False)
        missing, unexpected = model.load_state_dict(start["model"], strict=False)
        fresh = ("experts.", "ahead_head.", "maneuver_")  # parts that may be new
        new = [k for k in missing if not k.startswith(fresh)]
        if new or unexpected:  # only the experts may be new (they start at zero)
            raise ValueError(f"--init: missing {new}, unexpected {unexpected}")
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
    windows = train.windows(
        args.span, args.lead, args.window_stride if args.window else 1
    )
    val_windows = None
    if args.val_waves:  # no training window touches a validation wave
        extent = args.span + args.lead - 1 + strip_frames
        before = len(windows)
        windows = windows[train.val_hits(windows, extent) == 0]
        tiles = train.windows(args.span, args.lead, max(1, strip_frames or 60))
        tiles = tiles[train.val_hits(tiles, extent) == extent]
        source = track_sources(args.val_waves)
        of = np.array([source.get(train.names[k], "") for k in tiles[:, 0]])
        val_windows = {"val_waves": tiles} | {
            f"val_{src}": tiles[of == src] for src in sorted(set(of)) if src
        }
        print(
            f"validation waves: {before - len(windows)} of {before} training windows "
            "touch them and are left out; validation windows inside them: "
            + ", ".join(f"{k} {len(v)}" for k, v in val_windows.items()),
            flush=True,
        )
    order = None
    per_pass = 0
    if args.passes:  # every window once a pass, each pass shuffled
        per_pass = math.ceil(len(windows) / args.batch)
        args.steps = math.ceil(args.passes * len(windows) / args.batch)
        args.val_every = args.save_every = per_pass  # each epoch: kept, validated
        order = np.random.default_rng(args.seed + 11)
    pool, share = None, 0.0
    if args.oversample > 1:  # decision windows drawn more often
        frames = decision_frames(train, args.decisions, args.decision_still)
        pool = decision_windows(windows, frames, args.context, args.lead)
        extra = (args.oversample - 1) * len(pool)
        share = extra / (len(windows) + extra) if len(pool) else 0.0
        print(
            f"oversampling: {sum(len(v) for v in frames.values())} decision frames in "
            f"{len(frames)} tracks, {len(pool)} windows ({len(pool) / len(windows):.2%}) "
            f"each drawn {args.oversample:g} times as often: {share:.1%} of a batch",
            flush=True,
        )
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
        + (f"; decision windows x{args.oversample:g}" if args.oversample > 1 else "")
        + ("; frame weights (AWR)" if args.frame_weights else "")
        + (
            f"; the own return to come as its goal ({args.goal_drop:.0%} left out)"
            if args.goal
            else ""
        )
        + ("; tokens without their cell motion" if args.noflow else "")
        + (
            f"; {args.freeze:.0%} of the windows frozen still for "
            f"{args.freeze_frames[0]}-{args.freeze_frames[1]} frames "
            f"({args.freeze_starts:.0%} ending at a movement start)"
            if args.freeze > 0
            else ""
        )
        + (
            f"; {args.freeze_whole:.0%} of the windows still throughout (each "
            "position its own frame's still view)"
            if args.freeze_whole > 0
            else ""
        )
        + (
            f"; the aim head over {tuple(args.aim_pool or pack.grid)} cells, "
            f"{args.aim_frames} frames on"
            if args.aim
            else ""
        )
        + (
            f"; state adversary at {args.adversary_weight}"
            if args.adversary_weight > 0
            else ""
        )
        + (
            f"; every frame's heads over the {config.ahead} frames from the target"
            if config.ahead
            else ""
        )
        + (
            f"; a categorical over {config.maneuvers} maneuvers of "
            f"{config.maneuver_frames} frames"
            if config.maneuvers
            else ""
        )
        + (
            f"; the raw keys of the {config.direct} frames from each target, a plain "
            f"loss a frame, windows of {args.span} frames, positions from "
            f"{direct_first(args)} counted ({args.span - direct_first(args)} a window)"
            if config.direct
            else ""
        )
        + (
            f"; one prediction a window of {args.context} (both ways), windows every "
            f"{args.window_stride} frames, {args.passes:g} passes: {args.steps} steps"
            if args.window
            else ""
        )
        + (
            f"; graded by the keys' running totals ({config.totals}, techniques "
            f"weighed {args.technique_weight:g})"
            if config.totals
            else ""
        )
        + ("; the weapon class read beside the tokens" if config.weapon_input else "")
        + (f"; {args.train_share:.0%} of the jobs" if args.train_share < 1 else "")
        + ("; the player's training sessions too" if args.train_sessions else ""),
        flush=True,
    )
    args.out.mkdir(parents=True, exist_ok=True)
    record = vars(args) | {"rates": rates, "action_features": ACTION_FEATURES}
    record |= {"slot_features": SLOT_FEATURES, "train_jobs": train.names}
    (args.out / "args.json").write_text(json.dumps(record, indent=1, default=str))
    optimizer = make_optimizer(model, args.lr, args.lr, args.weight_decay)
    rng = np.random.default_rng(args.seed)
    generators = {"rng": rng} | {
        name: getattr(train, name) for name in GENERATORS if hasattr(train, name)
    }
    schedule = np.zeros(0, np.int64)  # the shuffled passes' order (--passes)
    best, stale, first_step = math.inf, 0, 1
    wall_before, began_run = 0.0, time.time()  # the training's wall time so far
    counted_h = train.counted() / 30 / 3600
    resume = args.out / RESUME
    if args.resume and resume.exists():  # go on where it stopped
        saved = torch.load(resume, map_location="cpu", weights_only=False)
        model.load_state_dict(saved["model"])
        optimizer.load_state_dict(saved["optimizer"])
        for name, state in saved["generators"].items():
            generators[name].bit_generator.state = state
        torch.set_rng_state(saved["torch_rng"])
        if saved["cuda_rng"] and device.type == "cuda":
            torch.cuda.set_rng_state_all(saved["cuda_rng"])
        best, stale, first_step = saved["best_val"], saved["stale"], saved["step"] + 1
        wall_before = saved.get("wall_s", 0.0)
        keep_rows_until(args.out / "metrics.jsonl", saved["step"])
        if order is not None:  # the passes' order as drawn by then
            while len(schedule) < saved["step"] * args.batch:
                schedule = np.concatenate([schedule, order.permutation(len(windows))])
        print(
            f"resumed from {resume} after step {saved['step']} (best validation "
            f"{best:.4f}, {stale} since)",
            flush=True,
        )
        del saved
    if config.plans and first_step == 1:  # each plan's anchor: a way the chunks go
        anchors = chunk_anchors(train, windows, args, config)
        model.plan_anchors.copy_(anchors.to(model.plan_anchors.device))
        ends = torch.cumsum(anchors, 1)[:, -1]
        print(
            f"{config.plans} plans' anchors (k-means of the chunks' paths), where "
            "each ends after the chunk (stick sum, camera px): "
            + "; ".join(
                f"({x:.0f}, {y:.0f}) ({cx:.0f}, {cy:.0f})"
                for x, y, cx, cy in ends.tolist()
            ),
            flush=True,
        )
    log = (args.out / "metrics.jsonl").open("a")
    started, sums, timed = time.time(), None, 0
    last_saved = time.time()  # the run's start counts as a save (the hourly rule)
    if config.totals:  # on the GPU as CUDA graphs (see GraphedTotals)
        loss_args = (
            config.direct,
            direct_first(args),
            config.totals,
            args.technique_weight,
            args.totals_anchor,
        )
        if device.type == "cuda" and args.graph_loss:
            step_totals = GraphedTotals(*loss_args)
        else:

            def step_totals(outputs, batch):
                return totals_loss(outputs, batch, *loss_args)

    model.train()
    if args.val_at_start and val_windows is not None and first_step == 1:
        for split, w in val_windows.items():
            if len(w):
                metrics = validate_direct(model, train, args, w)
                log.write(json.dumps({"step": 0, "split": split} | metrics) + "\n")
        log.flush()
    for step in range(first_step, args.steps + 1):
        for group in optimizer.param_groups:
            group["lr"] = group["base_lr"] * lr_factor(
                step - 1, args.steps, args.warmup
            )
        if order is not None:  # the next windows of the shuffled passes
            a = (step - 1) * args.batch
            while len(schedule) < a + args.batch:
                schedule = np.concatenate([schedule, order.permutation(len(windows))])
            chosen = windows[schedule[a : a + args.batch]]
        else:
            chosen = windows[rng.integers(0, len(windows), args.batch)]
        if share > 0:  # some of the batch from the decision windows
            n = rng.binomial(args.batch, share)
            chosen[:n] = pool[rng.integers(0, len(pool), n)]
        batch = train.batch(
            chosen, args.span, args.lead, args.min_context, strip_frames
        )
        with torch.autocast(device.type, torch.bfloat16):
            tokens = model.input_tokens(batch["tokens"], batch.get("motion"))
            states = window_states(
                model, tokens, model_inputs(batch), batch.get("whole")
            )
            if config.direct:  # the counted positions' raw keys alone
                outputs = model.direct_outputs(states[:, direct_first(args) :])
            else:
                outputs = model.read(states, grid=batch.get("spatial"))
            weapon = None
            if config.weapon_head:  # each frame's own reading of the weapon
                weapon = model.weapon_logits(tokens, model_inputs(batch))
        if config.totals:  # the running totals (the user's design)
            losses = step_totals(outputs, batch)
            losses["total"] = losses["totals"]
        elif config.direct:
            losses = direct_loss(outputs, batch, config.direct, direct_first(args))
            losses["total"] = losses["direct"]
        else:
            losses = event_loss(
                outputs,
                targets(batch),
                batch,
                pos_weight,
                hazard_entropy,
                aim_head=model.aim_head,
            )
        if strip_frames and not config.direct:  # every frame of each target's chunk
            add_chunk_losses(
                model,
                outputs,
                batch,
                pos_weight,
                hazard_entropy,
                losses,
                args.later_weight,
            )
        if weapon is not None:
            losses |= weapon_loss(weapon, batch["weapon"])
            losses["total"] = losses["total"] + args.weapon_weight * losses["weapon"]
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
        if step % 100 == 0 and (args.out / STOP).exists():  # stop on request
            wall = wall_before + time.time() - began_run
            save_resume(resume, model, optimizer, step, best, stale, generators, wall)
            write_resume_info(
                args.out / RESUME_INFO,
                {"file": RESUME, "why": "stopped on request", "step": step,
                 "epoch": step / per_pass if per_pass else None, "wall_s": round(wall),
                 "dataset": {"tracks": len(train.names), "jobs_sha1": jobs_digest(train.names)},
                 "code": code_commit(), "args": vars(args)},
            )  # fmt: skip
            (args.out / STOP).unlink(missing_ok=True)
            log.close()
            print(f"stopped on request after step {step}; --resume goes on from here")
            return
        values = torch.stack([v.detach().float() for v in losses.values()])
        sums = values if sums is None else sums + values  # on the device: no wait
        if step % 50 == 0 or step == args.steps:
            row = {
                "step": step,
                "split": "train",
                "lr": optimizer.param_groups[-1]["lr"],
                "s_per_step": (time.time() - started) / timed,
                "gpu_gib": torch.cuda.max_memory_reserved() / GIB
                if device.type == "cuda"
                else 0.0,
            } | {f"loss_{k}": v / timed for k, v in zip(losses, sums.tolist())}
            log.write(json.dumps(row) + "\n")
            log.flush()
            if step % 250 == 0 and config.totals:
                print(
                    f"step {step}/{args.steps}  loss {row['loss_total']:.3f}  buttons' "
                    f"totals {row['loss_totals_buttons']:.3f}  others "
                    f"{row['loss_totals_others']:.4f}  stick path "
                    f"{row['loss_totals_stick']:.3f}  camera path "
                    f"{row['loss_totals_camera']:.3f}  agree "
                    f"{row['loss_totals_acc_buttons']:.3f}  "
                    + (
                        f"scores {row['loss_totals_scores']:.3f} pushed "
                        f"{row['loss_totals_pushed']:.3f} top plan "
                        f"{row['loss_totals_plan_top']:.2f}  "
                        if "loss_totals_scores" in row
                        else ""
                    )
                    + (
                        f"weapon {row['loss_weapon']:.3f} ({row['loss_weapon_acc']:.2f})  "
                        if "loss_weapon" in row
                        else ""
                    )
                    + f"{row['s_per_step'] * 1000:.0f} ms/step",
                    flush=True,
                )
            elif step % 250 == 0 and config.direct:
                print(
                    f"step {step}/{args.steps}  loss {row['loss_total']:.3f}  buttons "
                    f"{row['loss_direct_buttons']:.4f}  stick {row['loss_direct_sticks']:.3f}"
                    f"  camera {row['loss_direct_camera']:.3f} "
                    f"({row['loss_direct_camera_px']:.0f} px off at the end)  agree "
                    f"buttons/stick {row['loss_direct_acc_buttons']:.3f}/"
                    f"{row['loss_direct_acc_sticks']:.3f}  {row['s_per_step'] * 1000:.0f} ms/step",
                    flush=True,
                )
            elif step % 250 == 0:
                print(
                    f"step {step}/{args.steps}  loss {row['loss_total']:.3f}  hazards "
                    f"{row['loss_hazards']:.3f}  direction {row['loss_direction']:.3f}  "
                    + (
                        f"target {row['loss_target']:.3f}  "
                        if "loss_target" in row
                        else ""
                    )
                    + (
                        f"ahead {row['loss_ahead']:.3f}  "
                        if "loss_ahead" in row
                        else ""
                    )
                    + (
                        f"maneuver {row['loss_maneuver']:.3f}  "
                        if "loss_maneuver" in row
                        else ""
                    )
                    + f"{row['s_per_step'] * 1000:.0f} ms/step",
                    flush=True,
                )
            started, sums, timed = time.time(), None, 0
        if args.save_every and step % args.save_every == 0:  # (resume.pt after it)
            if val is not None and not config.direct:  # thresholds, as best.pt's
                _, frames = validate(model, val, args, pos_weight, hazard_entropy, True)
                model.button_thresholds.copy_(
                    torch.from_numpy(
                        tune_thresholds(
                            frames["button_probs"], frames["buttons"], frames["mask"]
                        )
                    )
                )
            name = f"epoch{step // per_pass}.pt" if per_pass else f"step{step}.pt"
            save_weights(args.out / name, model, step, best, args, rates=rates)
            started = time.time()
        epoch_end = bool(per_pass) and step % per_pass == 0
        hourly = time.time() - last_saved >= args.resume_minutes * 60
        every = args.resume_every and step % args.resume_every == 0
        if (epoch_end or hourly or every) and step < args.steps:  # --resume's state
            wall = wall_before + time.time() - began_run
            save_resume(resume, model, optimizer, step, best, stale, generators, wall)
            write_resume_info(
                args.out / RESUME_INFO,
                {
                    "file": RESUME,
                    "why": "epoch end"
                    if epoch_end
                    else "hourly"
                    if hourly
                    else "steps",
                    "step": step,
                    "epoch": step / per_pass if per_pass else None,
                    "windows_seen": step * args.batch,
                    "wall_s": round(wall),
                    "dataset": {
                        "tracks": len(train.names),
                        "hours_counted": round(counted_h, 2),
                        "jobs_sha1": jobs_digest(train.names),
                        "features": args.features,
                        "caches": args.cache,
                        "corpus_dirs": args.corpus_dir,
                    },
                    "val_waves": args.val_waves,
                    "code": code_commit(),
                    "args": vars(args),
                },
            )
            last_saved = started = time.time()
        if step % args.val_every == 0 or step == args.steps:
            parts = {}
            if val_windows is not None:  # inside the validation waves, by source
                for split, w in val_windows.items():
                    if not len(w):
                        continue
                    metrics = validate_direct(model, train, args, w)
                    parts[split] = metrics
                    log.write(
                        json.dumps({"step": step, "split": split} | metrics) + "\n"
                    )
            for split, data in (("val_azu", val_azu), ("val", val)):
                if data is None or val_windows is not None:
                    continue
                if config.direct:
                    metrics = validate_direct(model, data, args)
                else:
                    metrics, _ = validate(model, data, args, pos_weight, hazard_entropy)
                parts[split] = metrics
                log.write(json.dumps({"step": step, "split": split} | metrics) + "\n")
            log.flush()
            main_split = "val_waves" if val_windows is not None else "val_azu"
            score = parts[main_split]["loss_total"] if main_split in parts else -step
            improved = score < best
            best = min(best, score)
            stale = 0 if improved else stale + 1
            if config.totals:
                said = "  ".join(
                    f"{s} loss {m['loss_total']:.4f} buttons' totals "
                    f"{m['loss_totals_buttons']:.3f} stick {m['loss_totals_stick']:.3f} "
                    f"camera {m['loss_totals_camera']:.3f}"
                    + (
                        f" weapon {m['loss_weapon_acc']:.3f}"
                        if "loss_weapon_acc" in m
                        else ""
                    )
                    for s, m in parts.items()
                )
            elif config.direct:
                said = "  ".join(
                    f"{s} loss {m['loss_total']:.4f} agree buttons/stick "
                    f"{m['loss_direct_acc_buttons']:.4f}/{m['loss_direct_acc_sticks']:.3f}"
                    f" camera {m['loss_direct_camera_px']:.0f} px off at 2 s"
                    for s, m in parts.items()
                )
            else:
                said = "  ".join(
                    f"{s} loss {m['loss_total']:.3f} hazards {m['loss_hazards']:.3f} AUC "
                    + "/".join(f"{m[f'auc_{h}']:.3f}" for h in HAZARDS)
                    for s, m in parts.items()
                )
            print(
                f"  val {step}: " + said + ("  (best)" if improved else ""), flush=True
            )
            extra = {"rates": rates}
            save(args.out / "last.pt", model, optimizer, step, best, args, **extra)
            if improved:
                save(args.out / "best.pt", model, optimizer, step, best, args, **extra)
            if args.patience and stale >= args.patience:
                print(f"no better val_azu loss in {stale} validations; stopping")
                break
            if per_pass and args.stop_after and step >= args.stop_after * per_pass:
                print(f"stopping after {args.stop_after} passes (--stop-after)")
                break
            started = time.time()
    saved = torch.load(args.out / "best.pt", map_location="cpu", weights_only=False)
    model.load_state_dict(saved["model"])
    if val is not None and not config.direct:  # thresholds, on the player's frames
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
    resume.unlink(missing_ok=True)  # the run is over
    (args.out / RESUME_INFO).unlink(missing_ok=True)
    print(f"done; best val_azu loss {best:.3f} (step {saved['step']}); {args.out}")


if __name__ == "__main__":
    main()
