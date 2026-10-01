"""The event policy scored against the frame policies, before any live test.

On held-out play (``--sets``: ``azu_test``, Azu's videos that neither the
policies nor the state encoder trained on, ``KD6OO2oZyxA``, against the
IDM's labels; ``azu_val``, the encoder's own held-out videos, which the
event policy chose its checkpoint on; ``val``, the player's held-out
sessions of ``--splits``, true input), every policy runs frame by frame as
live play runs it (each layer's keys and values kept; a frame policy's
scene features as it reads them), each counted range from its first frame:

- **Free running** (``--seeds`` draws): the actions decoded as play decodes
  them, an event policy's own decoded actions fed back as its input
  (:class:`~agentzero.policy.events.EventDecoder`), a frame policy's ZR
  and stick through :class:`~agentzero.policy.actions.ButtonSampler` and
  :class:`~agentzero.policy.actions.StickSampler`. The pictures are the
  recording's, so they show the player's actions, not the policy's: open
  loop, as every offline score here (it favours copying what the
  pictures show).
- **Teacher forced**: an event policy fed the true actions, each hazard's
  AUC and cross-entropy at the frames of its state; a frame policy's own
  probability for the same frames (ZR's, the push mass; one less them for
  the stops) as its score.

Scores (:func:`event_scores`), for ZR and the movement: the share of
frames held, starts a minute, mean hold, starts and stops F1 within
:data:`TOLERANCE` frames (the stick-joint agent's ``move_score``), and the
frames agreeing, each on the event states
(:func:`~agentzero.policy.events.zr_state`,
:func:`~agentzero.policy.events.move_state`) and on a second reading: ZR
frame by frame with releases of at most :data:`ZR_BURST` frames merged
(bursts), the stick pushed when its bins are not the rest bins
(``move_score``'s). ``--ablations`` also runs the event policies with the
objects emptied or taken from another moment of the same video, and the
state likewise; :func:`conditional` reads the starts and stops by what the
slots show (a Salmonid near the crosshair, one elsewhere, none; a threat
on screen or not), the truth's and the policy's on the same frames.

``--calibrate SET`` first fits each event policy's hazard scales on that
set (:func:`calibrate`; ``azu_val``, never the test) so that its draws
start and stop as often as the truth there, and scores it with them.

**Replays** (``--videos``): recorded sessions without a truth to score
against, the bot's own live runs above all (the frames a policy saw live
while it stood still; never trained on), each policy run free from rest
over the frames (:func:`video_inputs` makes their tokens, scene features
and encoder features once): how much of the time it would move and shoot,
how often it would start, how soon the first time. The pictures stay the
bot's, so after a start they no longer follow: the time to the first
start and the rates while the pictures stand still are what they say.

Usage::

    uv run python -m agentzero.policy.event_eval --features runs/events/features/v2d
        --out runs/scores/events/ev1 --events runs/policy/ev1/best.pt
        --baselines runs/policy/f12-yes/best.pt runs/policy/advbs/best.pt
        [--sets azu_test val] [--seeds 8] [--ablations] [--calibrate azu_val]
        [--videos DATASET/bot-2026-09-30_20-51-18 ...]
"""

import argparse
import json
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

from agentzero.corpus.store import read_segments
from agentzero.data.session import load_session, skipped_sessions
from agentzero.idm.actions import STICK, STICK_REST_BINS, stick_class_grid, stick_rest
from agentzero.idm.split import read_splits
from agentzero.policy.actions import (
    ButtonSampler,
    StickSampler,
    StickSmoother,
    sample_odds,
)
from agentzero.policy.corpus import CACHE, CORPUS
from agentzero.policy.data import session_tracks
from agentzero.policy.event_train import (
    IDM,
    EventData,
    Track,
    auc,
    corpus_track,
    encoder_held_out,
    session_event_tracks,
)
from agentzero.policy.events import (
    HAZARD_SCALES,
    HAZARDS,
    ZR,
    EventDecoder,
    EventStream,
    event_arrays,
    load_event_policy,
    merge_gaps,
    runs_of,
)
from agentzero.policy.model import KeyValues, load_policy
from agentzero.policy.objects import (
    EVERY,
    FEATURES,
    Encoder,
    entry_slots,
    group_kind,
)
from agentzero.policy.scene import SCENE_DIM, load_scene, scene_index
from agentzero.policy.tokens import idm_pos_weight
from agentzero.state.signals import small

TOLERANCE = 4
"""Frames an event may be off and still match (``move_score``'s)."""

ZR_BURST = 2
"""Releases of ZR of at most this many frames merged in the burst reading."""

NEAR = 0.35
"""A slot's distance to the crosshair (half screens) that counts as near."""

ABLATIONS = ("full", "objects_empty", "objects_moved", "state_moved")
"""The inputs an event policy is scored with: as they are; the slots and
shares emptied; the slots and shares of another moment of the same video
(half the video later, around its end); the state likewise."""


@dataclass
class Streams:
    """A set's counted ranges run as parallel streams: stream ``b`` sees
    frames ``first[b]`` to ``first[b] + steps[b] - 1`` of track
    ``track[b]`` (frame numbers within the track), its targets ``lead``
    frames later."""

    track: np.ndarray
    first: np.ndarray
    steps: np.ndarray

    def seen(self, step: int) -> np.ndarray:
        """Each stream's frame seen at ``step`` (its last one once done)."""
        return self.first + np.minimum(step, self.steps - 1)


def set_streams(data: EventData, lead: int, seeds: int = 1) -> Streams:
    """A stream per counted range of each track, ``seeds`` times each (the
    copies of a range next to each other)."""
    rows = [
        (k, a, b - a - lead)
        for k, t in enumerate(data.tracks)
        for a, b in t.ranges
        if b - a - lead > 0
    ]
    rows = np.array([r for r in rows for _ in range(seeds)], np.int64).reshape(-1, 3)
    return Streams(rows[:, 0], rows[:, 1], rows[:, 2])


def load_sets(args, names: list[str], device) -> dict[str, EventData]:
    """The evaluation sets' tracks, with their truth and features."""
    splits = read_splits(args.splits)
    root = Path(splits["root"])
    left_out = skipped_sessions()
    train_names = sorted({r.session for r in splits["train"]} - left_out)
    own_train = session_tracks(
        [load_session(root / n) for n in train_names], splits["train"]
    )
    coefs = [t.turn_coef for t in own_train if not np.isnan(t.turn_coef).any()]
    coef = np.mean(coefs, 0).astype(np.float32)
    pos_weight = idm_pos_weight(IDM.parent)
    jobs = [
        f"{j['id']}/job-{j['job']:02d}"
        for j in read_segments(args.corpus_dir / "segments.jsonl")
    ]
    out = {}
    for name in names:
        if name == "val":
            sessions = sorted({r.session for r in splits["val"]} - left_out)
            tracks = session_event_tracks(
                [load_session(root / n) for n in sessions],
                splits["val"],
                args.cache,
                args.features,
            )
        else:
            videos = set(args.test_videos) if name == "azu_test" else encoder_held_out()
            tracks = [
                corpus_track(args.cache, j, args.features, coef, pos_weight)
                for j in jobs
                if j.split("/")[0] in videos
            ]
            tracks = [t for t in tracks if t is not None]
        out[name] = EventData(tracks, device)
        hours = out[name].counted() / 30 / 3600
        print(f"{name}: {len(tracks)} tracks, {hours:.2f} h counted", flush=True)
    return out


def scene_features(root: Path, data: EventData) -> torch.Tensor:
    """float16 ``[frames, SCENE_DIM]`` on the data's device: each frame's
    SigLIP scene features as a frame policy reads them."""
    out = torch.zeros(
        len(data.tokens), SCENE_DIM, dtype=torch.float16, device=data.device
    )
    for k, t in enumerate(data.tracks):
        n = len(t.count)
        scene = load_scene(root, t.name, n)[scene_index(np.arange(n))]
        a = int(data.offsets[k])
        out[a : a + n] = torch.from_numpy(scene).to(data.device)
    return out


def store_index(
    data: EventData, streams: Streams, seen: np.ndarray, moved: bool
) -> np.ndarray:
    """The global store frame each stream reads at its frames ``seen``
    (``[B, ...]``; the newest at or before each); ``moved``: the one half
    its track later (around the end)."""
    shape = (-1, *[1] * (seen.ndim - 1))
    store = seen // EVERY
    if moved:
        frames = np.array([len(data.tracks[k].count) for k in streams.track])
        total = ((frames + EVERY - 1) // EVERY).reshape(shape)
        store = (store + total // 2) % total
    return data.store_offsets[streams.track].reshape(shape) + store


@torch.no_grad()
def run_event_policy(
    model,
    data: EventData,
    streams: Streams,
    free: bool,
    ablation: str = "full",
    seed: int = 0,
) -> dict[str, np.ndarray]:
    """One pass of an event policy over the streams, its own decoded
    actions fed back (``free``) or the true ones. Returns per stream and
    step ``hazards`` ``[B, steps, 4]`` and, free, the decoded ``zr``,
    ``moving`` ``[B, steps]`` and ``stick`` ``[B, steps, 2]``."""
    device = data.device
    lead = model.config.lead
    b, steps = len(streams.track), int(streams.steps.max())
    stream = EventStream(model, b)
    local = np.stack([streams.seen(i) for i in range(steps)], 1)  # [B, steps]

    def on_device(a: np.ndarray) -> torch.Tensor:
        return torch.from_numpy(a).to(device)

    seen = on_device(data.offsets[streams.track][:, None] + local)
    state_at = on_device(store_index(data, streams, local, ablation == "state_moved"))
    objects_at = on_device(
        store_index(data, streams, local, ablation == "objects_moved")
    )
    decoder = None
    if free:
        decoder = EventDecoder(b, getattr(model, "hazard_scales", None), seed=seed)
        before = seen[:, 0] + lead - 1
        decoder.reset(data.zr[before].cpu().numpy(), data.move[before].cpu().numpy())
    hazards = torch.zeros(b, steps, len(HAZARDS), device=device)
    out = {}
    if free:
        out |= {
            "zr": np.zeros((b, steps), bool),
            "moving": np.zeros((b, steps), bool),
            "stick": np.zeros((b, steps, 2), np.float32),
        }
    for i in range(steps):
        inputs = {}
        if model.state_proj is not None:
            inputs["state"] = data.state[state_at[:, i]]
        if model.slot_out is not None:
            index = objects_at[:, i]
            groups, boxes = data.slot_group[index], data.slot_box[index]
            shares = data.shares[index]
            if ablation == "objects_empty":
                groups = torch.full_like(groups, -1)
                boxes, shares = torch.zeros_like(boxes), torch.zeros_like(shares)
            inputs |= {"slot_group": groups, "slot_box": boxes, "shares": shares}
        if model.action_proj is not None:
            if decoder is None:
                inputs["actions"] = data.actions[seen[:, i] + lead - 1]
            else:
                inputs["actions"] = torch.from_numpy(decoder.features()).to(device)
        with torch.autocast(device.type, torch.bfloat16):
            logits = stream.step(data.tokens[seen[:, i]], inputs, every_head=False)
        hazards[:, i] = torch.sigmoid(logits["hazards"].float())
        if decoder is not None:
            direction = torch.softmax(logits["direction"].float(), -1).cpu().numpy()
            zr, stick = decoder.step(hazards[:, i].cpu().numpy(), direction)
            out["zr"][:, i] = zr
            out["moving"][:, i] = decoder.moving
            out["stick"][:, i] = stick
    out["hazards"] = hazards.cpu().numpy()
    return out


@torch.no_grad()
def run_frame_policy(
    model, data: EventData, scene: torch.Tensor | None, streams: Streams
) -> dict[str, np.ndarray]:
    """A rotary frame policy's probabilities over the streams: ZR's ``zr``
    ``[B, steps]`` and the left stick's pairs of bins ``joint`` ``[B, steps,
    11, 11]``."""
    device = data.device
    b, steps = len(streams.track), int(streams.steps.max())
    c = model.config
    caches = [KeyValues(c.context) for _ in range(c.layers)]
    local = np.stack([streams.seen(i) for i in range(steps)], 1)
    seen = torch.from_numpy(data.offsets[streams.track][:, None] + local).to(device)
    zr = torch.zeros(b, steps, device=device)
    joint = torch.zeros(b, steps, 11, 11, device=device)
    for i in range(steps):
        x = data.tokens[seen[:, i]].float()[:, None]
        if model.scene_proj is not None:
            x = x + model.scene_proj(scene[seen[:, i]].float()[:, None])
        if model.in_proj is not None:
            x = model.in_proj(x)
        with torch.autocast(device.type, torch.bfloat16):
            states = model.transformer(x, torch.tensor([i], device=device), caches)
            logits = model.read(states)
        zr[:, i] = torch.sigmoid(logits["buttons"][:, 0, ZR].float())
        sticks = torch.softmax(logits["sticks"][:, 0, :2].float(), -1)
        if "stick_joint" in logits:
            classes = torch.softmax(logits["stick_joint"][:, 0].float(), -1)
            grid = torch.from_numpy(stick_class_grid()).float().to(device)
            joint[:, i] = torch.einsum("bc,cxy->bxy", classes, grid)
        else:
            joint[:, i] = sticks[:, 0, :, None] * sticks[:, 1, None, :]
    return {"zr": zr.cpu().numpy(), "joint": joint.cpu().numpy()}


def decode_frame_policy(model, probs: dict, seeds: int) -> list[dict]:
    """A frame policy's ZR and stick as play draws them, once per seed:
    ``zr``, ``moving`` ``[B, steps]`` and ``stick`` ``[B, steps, 2]``."""
    b, steps = probs["zr"].shape
    threshold = float(model.button_thresholds[ZR])
    press, release = sample_odds()
    out = []
    for s in range(seeds):
        rng = np.random.default_rng(s)
        buttons = ButtonSampler(
            np.full(b, threshold),
            np.full(b, press[ZR]),
            np.full(b, release[ZR]),
            rng=rng,
        )
        sticks = [StickSampler(rng=rng) for _ in range(b)]
        smoothers = [StickSmoother() for _ in range(b)]
        row = {
            "zr": np.zeros((b, steps), bool),
            "moving": np.zeros((b, steps), bool),
            "stick": np.zeros((b, steps, 2), np.float32),
        }
        for i in range(steps):
            row["zr"][:, i] = buttons.step(probs["zr"][:, i])
            for k in range(b):
                raw = sticks[k].step(probs["joint"][k, i])
                row["stick"][k, i] = smoothers[k].step(np.r_[raw, 0.0, 0.0])[:2]
                row["moving"][k, i] = sticks[k].held.pressed[0]
        out.append(row)
    return out


# ------------------------------------------------------------------- scores


def near(events: np.ndarray, tolerance: int) -> np.ndarray:
    """Frames within ``tolerance`` of an event."""
    out = events.copy()
    for k in range(1, tolerance + 1):
        out[k:] |= events[:-k]
        out[:-k] |= events[k:]
    return out


def event_f1(guess: np.ndarray, truth: np.ndarray, tolerance: int = TOLERANCE) -> float:
    """F1 of events matched within ``tolerance`` frames (``move_score``'s)."""
    if not truth.any() or not guess.any():
        return 0.0
    p = (guess & near(truth, tolerance)).sum() / guess.sum()
    r = (truth & near(guess, tolerance)).sum() / truth.sum()
    return float(2 * p * r / max(p + r, 1e-9))


def edges(state: np.ndarray, segs) -> tuple[np.ndarray, np.ndarray]:
    """bool starts and stops of ``state`` inside each segment (a segment's
    first frame is never one)."""
    on = np.zeros(len(state), bool)
    off = np.zeros(len(state), bool)
    for a, b in segs:
        s = state[a:b]
        on[a + 1 : b] = s[1:] & ~s[:-1]
        off[a + 1 : b] = ~s[1:] & s[:-1]
    return on, off


def rhythm(state: np.ndarray, segs) -> dict[str, float]:
    """Share held, starts a minute and the mean of the holds whole inside
    a segment."""
    frames = sum(b - a for a, b in segs)
    starts, holds = 0, []
    for a, b in segs:
        on, off = runs_of(state[a:b])
        starts += int((on > 0).sum())
        holds += [int(y - x) for x, y in zip(on, off) if x > 0 and y < b - a]
    return {
        "held": float(sum(state[a:b].sum() for a, b in segs) / max(frames, 1)),
        "per_min": starts / max(frames / 1800, 1e-9),
        "mean_hold": float(np.mean(holds)) if holds else float("nan"),
    }


def pushed_bins(stick: np.ndarray) -> np.ndarray:
    """The left stick out of the rest bins (``move_score``'s reading)."""
    bins = STICK.encode(np.asarray(stick, np.float64))
    return (bins[..., 0] != STICK_REST_BINS[0]) | (bins[..., 1] != STICK_REST_BINS[1])


def targets_of(data: EventData, streams: Streams, lead: int) -> np.ndarray:
    """int ``[B, steps]``: each stream's target frame at each step."""
    steps = int(streams.steps.max())
    return np.stack([streams.seen(i) for i in range(steps)], 1) + lead


def truths(data: EventData, streams: Streams, lead: int) -> dict[str, np.ndarray]:
    """The truth at every stream's targets, ``[B, steps]`` each: ``mask``
    (counted, and inside the stream), ``zr``, ``moving`` (the event states),
    ``zr_raw`` and ``pushed_raw``, and ``zr_before`` and ``moving_before``
    (the states at the frame before each target)."""
    u = targets_of(data, streams, lead)
    inside = np.arange(u.shape[1])[None] < streams.steps[:, None]
    keys = (
        "mask",
        "zr",
        "moving",
        "zr_raw",
        "pushed_raw",
        "zr_before",
        "moving_before",
    )
    out = {k: np.zeros(u.shape, bool) for k in keys}
    for b, k in enumerate(streams.track):
        t = data.tracks[k]
        out["mask"][b] = t.count[u[b]] & t.count[u[b] - 1] & inside[b]
        out["zr"][b] = t.events.zr[u[b]]
        out["moving"][b] = t.events.move[u[b]]
        out["zr_raw"][b] = t.raw_zr[u[b]]
        out["pushed_raw"][b] = pushed_bins(t.sticks[u[b], :2])
        out["zr_before"][b] = t.events.zr[u[b] - 1]
        out["moving_before"][b] = t.events.move[u[b] - 1]
    return out


def flat(rows: np.ndarray) -> np.ndarray:
    """``[B, steps, ...]`` streams one after another, a False (or 0) frame
    between two so that no segment runs across them."""
    pad = np.zeros((rows.shape[0], 1, *rows.shape[2:]), rows.dtype)
    return np.concatenate([rows, pad], 1).reshape(-1, *rows.shape[2:])


def event_scores(truth: dict, guess: dict) -> dict:
    """The scores of one decoding ``guess`` (``zr``, ``moving`` ``[B,
    steps]``, ``stick`` ``[B, steps, 2]``) against ``truth``
    (:func:`truths`), the streams pooled (see the module docs)."""
    mask = flat(truth["mask"])
    segs = list(zip(*runs_of(mask)))
    readings = {
        "zr": (truth["zr"], guess["zr"]),
        "zr_burst": (
            np.stack([merge_gaps(r, ZR_BURST) for r in truth["zr_raw"]]),
            np.stack([merge_gaps(r, ZR_BURST) for r in guess["zr"]]),
        ),
        "move": (truth["moving"], guess["moving"]),
        "move_bins": (truth["pushed_raw"], pushed_bins(guess["stick"])),
    }
    out = {}
    for name, (true, got) in readings.items():
        true, got = flat(true), flat(got)
        on_t, off_t = edges(true, segs)
        on_g, off_g = edges(got, segs)
        out[name] = {
            "truth": rhythm(true, segs),
            "policy": rhythm(got, segs),
            "start_f1": event_f1(on_g, on_t),
            "stop_f1": event_f1(off_g, off_t),
            "agree": float((true == got)[mask].mean()),
        }
    return out


def mean_scores(rows: list):
    """The mean of nested score dicts (over seeds)."""
    if isinstance(rows[0], dict):
        return {k: mean_scores([r[k] for r in rows]) for k in rows[0]}
    return float(np.nanmean(rows))


HAZARD_STATES = {
    "zr_on": ("zr", True),
    "zr_off": ("zr", False),
    "move_on": ("moving", True),
    "move_off": ("moving", False),
}
"""Each hazard's state and whether it starts (True) or stops it."""


def teacher_scores(truth: dict, scores: dict, hazard: bool) -> dict:
    """Each hazard's AUC at the frames of its state from per-target scores
    (``zr_on`` etc. ``[B, steps]``); for an event policy's hazards
    (``hazard``) also their cross-entropy and mean against the rate."""
    out = {}
    for name, (state, on) in HAZARD_STATES.items():
        before = truth[f"{state}_before"]
        frames = truth["mask"] & (~before if on else before)
        label = truth[state][frames] if on else ~truth[state][frames]
        score = scores[name][frames]
        row = {
            "auc": auc(score, label),
            "rate": float(label.mean()),
            "frames": int(frames.sum()),
        }
        if hazard:
            p = np.clip(score, 1e-6, 1 - 1e-6)
            row["bce"] = float(-(label * np.log(p) + ~label * np.log(1 - p)).mean())
            row["mean_hazard"] = float(p.mean())
        out[name] = row
    return out


def slot_conditions(
    data: EventData, streams: Streams, kinds: list[str], steps: int
) -> dict[str, np.ndarray]:
    """bool ``[B, steps]`` per condition, from the slots at each stream's
    frame seen: ``salmonid_near`` (a Salmonid's slot within :data:`NEAR` of
    the crosshair), ``salmonid_far`` (one on screen, none near),
    ``no_salmonid``, ``threat`` (a threat's slot) and ``no_threat``."""
    table = np.array([*kinds, "none"])
    near_s = np.zeros((len(streams.track), steps), bool)
    any_s = np.zeros_like(near_s)
    threat = np.zeros_like(near_s)
    seen_all = np.stack([streams.seen(i) for i in range(steps)], 1)
    for b, k in enumerate(streams.track):
        seen = seen_all[b]
        f = data.tracks[k].features
        group = f["slot_group"][seen // EVERY].astype(np.int64)
        distance = f["slot_box"][seen // EVERY, :, 3].astype(np.float32)
        kind = table[np.where(group >= 0, group, len(kinds))]
        salmonid = (kind == "lesser") | (kind == "threat")
        any_s[b] = salmonid.any(-1)
        near_s[b] = (salmonid & (distance <= NEAR)).any(-1)
        threat[b] = (kind == "threat").any(-1)
    return {
        "salmonid_near": near_s,
        "salmonid_far": any_s & ~near_s,
        "no_salmonid": ~any_s,
        "threat": threat,
        "no_threat": ~threat,
    }


def change_rate(state: np.ndarray, frames: np.ndarray, on: bool) -> float:
    """Starts per released frame (``on``) or stops per held frame of a
    state ``[B, steps]`` among the pairs of frames ``frames`` marks (at the
    later one)."""
    before, now = state[:, :-1], state[:, 1:]
    ok = frames[:, 1:] & frames[:, :-1]
    base = ok & (~before if on else before)
    changed = base & (now if on else ~now)
    return float(changed.sum() / max(base.sum(), 1))


def conditional(truth: dict, guess: dict, conditions: dict) -> dict:
    """ZR's start rate by the Salmonids' slots and the movement's start and
    stop rates by the threats', the truth's and the decoding's."""
    out = {}
    for who, states in (("truth", truth), ("policy", guess)):
        rows = {}
        for c in ("salmonid_near", "salmonid_far", "no_salmonid"):
            rows[f"zr_on|{c}"] = change_rate(
                states["zr"], truth["mask"] & conditions[c], True
            )
        for c in ("threat", "no_threat"):
            frames = truth["mask"] & conditions[c]
            rows[f"move_on|{c}"] = change_rate(states["moving"], frames, True)
            rows[f"move_off|{c}"] = change_rate(states["moving"], frames, False)
        out[who] = rows
    out["frames"] = {c: int((truth["mask"] & v).sum()) for c, v in conditions.items()}
    return out


VIDEOS = FEATURES.parent / "videos"
"""Cached inputs of the replayed sessions (:func:`video_inputs`), a folder
per state encoder run."""


@torch.no_grad()
def video_inputs(
    session: Path, encoder_path: Path, groups: list[dict], device, out: Path = VIDEOS
) -> dict[str, np.ndarray]:
    """A recorded session's first segment as every policy reads it,
    computed once into ``<out>/<session>.npz``: ``tokens`` and ``valid``
    (the IDM's, as the token cache's), ``scene`` (SigLIP 2's, every third
    frame) and the encoder's features (:mod:`agentzero.policy.objects`:
    frames ``0, 3, 6, ...`` of the recorded file at 448 x 252)."""
    from torchcodec.decoders import VideoDecoder

    from agentzero.data.dataset import decodable_frames, open_video
    from agentzero.idm.predict import predict_frames
    from agentzero.idm.train import load_model
    from agentzero.policy.corpus import policy_tokens
    from agentzero.policy.scene import SceneEncoder, encode

    path = out / f"{session.name}.npz"
    if path.is_file():
        return dict(np.load(path))
    segment = load_session(session).segments[0]
    frames = decodable_frames(segment)
    idm = load_model(IDM, device)
    small_video = open_video(segment, idm.config.height, idm.config.width, threads=0)
    kept: dict = {}
    predict_frames(
        idm,
        lambda a, b: small_video.get_frames_in_range(a, b).data,
        frames,
        tokens=kept,
    )
    tokens, valid = policy_tokens(idm, kept, frames)
    del idm, kept
    samples = (frames + EVERY - 1) // EVERY
    scene = encode(
        SceneEncoder(device),
        lambda index: small_video.get_frames_at((index * EVERY).tolist()).data,
        samples,
    )
    full = VideoDecoder(str(segment.source), dimension_order="NHWC", seek_mode="exact")

    def chunks():
        for a in range(0, samples, 32):
            index = (np.arange(a, min(samples, a + 32)) * EVERY).tolist()
            pictures = np.stack(
                [small(f) for f in full.get_frames_at(index).data.numpy()]
            )
            yield torch.from_numpy(pictures).permute(0, 3, 1, 2).contiguous()

    encoder = Encoder(encoder_path, groups, device)
    features = encoder.entry(chunks())
    features |= entry_slots(
        features["group_map"], features["group_conf"], encoder.table
    )
    arrays = {"tokens": tokens, "valid": valid, "scene": scene} | features
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, **arrays)
    return arrays


def replay_data(name: str, arrays: dict, device) -> EventData:
    """A replayed session as :class:`EventData`: every frame with a token
    counts; no truth (released, at rest)."""
    frames = len(arrays["valid"])
    buttons = np.zeros((frames, 22), bool)
    sticks = np.tile(np.r_[stick_rest(), 2100.0, 2100.0], (frames, 1)).astype(
        np.float32
    )
    track = Track(
        name=name,
        tokens=arrays["tokens"],
        count=arrays["valid"].astype(bool),
        buttons=buttons,
        sticks=sticks,
        gyro=np.zeros((frames, 3), np.float32),
        turn_coef=np.full(3, np.nan, np.float32),
        ranges=[(int(np.argmax(arrays["valid"])), frames)],
        events=event_arrays(buttons, sticks),
        features={k: arrays[k] for k in ("state", "slot_group", "slot_box", "shares")},
        raw_zr=np.zeros(frames, bool),
    )
    return EventData([track], device)


def replay_scores(decoded: dict) -> dict:
    """What a free run over a replay did (``zr``, ``moving`` ``[B,
    steps]``, the streams pooled): the share of frames held, starts a
    minute and the first start's time (seconds, NaN without one), for ZR
    and the movement."""
    out = {}
    for name in ("zr", "moving"):
        state = decoded[name]
        firsts = []
        starts = 0
        for row in state:
            on = np.flatnonzero(row[1:] & ~row[:-1]) + 1
            starts += len(on)
            firsts.append(on[0] / 30 if len(on) else np.nan)
        out[name] = {
            "held": float(state.mean()),
            "per_min": starts / (state.size / 1800),
            "first_s": float(np.nanmean(firsts)) if np.isfinite(firsts).any() else None,
            "never": float(np.mean(np.isnan(firsts))),
        }
    return out


def replay(args, device) -> dict:
    """The ``--videos`` replays (see the module docs)."""
    groups = json.loads((args.features / "groups.json").read_text())
    encoder_path = Path(groups["checkpoint"])
    named = json.loads(args.groups.read_text())["groups"]
    out = {}
    for session in args.videos:
        out_dir = VIDEOS / encoder_path.parent.name
        arrays = video_inputs(session, encoder_path, named, device, out_dir)
        data = replay_data(session.name, arrays, device)
        streams = set_streams(data, 4, args.seeds)
        single = set_streams(data, 4)
        rows = {}
        for path in args.baselines:
            model = load_policy(path, device)
            scene = torch.from_numpy(
                arrays["scene"][scene_index(np.arange(len(arrays["valid"])))]
            ).to(device)
            probs = run_frame_policy(model, data, scene, single)
            decoded = decode_frame_policy(model, probs, args.seeds)
            push = 1 - probs["joint"][..., STICK_REST_BINS[0], STICK_REST_BINS[1]]
            stacked = {k: np.concatenate([d[k] for d in decoded]) for k in decoded[0]}
            rows[run_name(path)] = replay_scores(stacked) | {
                "mean_push_mass": float(push.mean()),
                "mean_zr_prob": float(probs["zr"].mean()),
            }
        for path in args.events:
            model = load_event_policy(path, device)
            free = run_event_policy(model, data, streams, True)
            rest = ~free["moving"][:, :-1]
            released = ~free["zr"][:, :-1]
            rows[run_name(path)] = replay_scores(free) | {
                "mean_move_on": float(free["hazards"][:, 1:, 2][rest].mean()),
                "mean_zr_on": float(free["hazards"][:, 1:, 0][released].mean()),
            }
        out[session.name] = rows
        for name, r in rows.items():
            print(
                f"replay {session.name} {name}: moving {r['moving']['held']:.2f} "
                f"({r['moving']['per_min']:.1f}/min, first {r['moving']['first_s']} s), "
                f"ZR {r['zr']['held']:.2f} ({r['zr']['per_min']:.1f}/min, first "
                f"{r['zr']['first_s']} s)",
                flush=True,
            )
    return out


CALIBRATION_ROUNDS = 3
"""Rounds of :func:`calibrate`'s fit."""


def calibrate(
    model,
    data: EventData,
    lead: int = 4,
    seeds: int = 4,
    rounds: int = CALIBRATION_ROUNDS,
) -> dict[str, float]:
    """Each hazard's odds scale (:data:`~agentzero.policy.events.HAZARD_SCALES`)
    fitted so that the free-running draws over ``data`` (a validation set,
    never the test) start and stop each state as often per frame of the
    state before as the truth does: each round multiplies a scale by the
    truth's rate over the draws' (a hazard's odds follow its scale where
    the hazards are small)."""
    scales = dict(getattr(model, "hazard_scales", None) or HAZARD_SCALES)
    streams = set_streams(data, lead, seeds)
    truth = truths(data, streams, lead)
    for _ in range(rounds):
        model.hazard_scales = dict(scales)
        free = run_event_policy(model, data, streams, True)
        for name, (state, on) in HAZARD_STATES.items():
            want = change_rate(truth[state], truth["mask"], on)
            got = change_rate(free[state], truth["mask"], on)
            scales[name] *= want / max(got, 1e-6)
    model.hazard_scales = scales
    return scales


def run_name(path: Path) -> str:
    """A checkpoint's name in the scores: its run's, with the file's stem
    when it is not ``best`` (``f12-yes-azu@last``)."""
    return path.parent.name + ("" if path.stem == "best" else f"@{path.stem}")


def summary_line(row: dict) -> str:
    """ZR's and the movement's start and stop F1 and their rates."""
    parts = []
    for name in ("zr", "zr_burst", "move", "move_bins"):
        r = row["free"][name]
        parts.append(
            f"{name} F1 {r['start_f1']:.2f}/{r['stop_f1']:.2f} held "
            f"{r['policy']['held']:.2f} ({r['truth']['held']:.2f}) "
            f"{r['policy']['per_min']:.0f}/min ({r['truth']['per_min']:.0f})"
        )
    auc_row = " ".join(f"{h} {row['teacher'][h]['auc']:.2f}" for h in HAZARDS)
    return "; ".join(parts) + f"; AUC {auc_row}"


def calibrated_scales(args, path: Path, model, device) -> dict[str, float]:
    """The hazard scales fitted on ``--calibrate``'s set, once per
    checkpoint (kept in ``<out>/scales.json``)."""
    store = args.out / "scales.json"
    known = json.loads(store.read_text()) if store.is_file() else {}
    key = f"{path}@{args.calibrate}"
    if key not in known:
        data = load_sets(args, [args.calibrate], device)[args.calibrate]
        known[key] = calibrate(model, data)
        store.write_text(json.dumps(known, indent=1) + "\n")
        print(f"{path}: scales fitted on {args.calibrate}: {known[key]}", flush=True)
    return known[key]


def main() -> None:
    """Command line entry point."""
    parser = argparse.ArgumentParser(description="Score event and frame policies.")
    parser.add_argument("--features", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--events", type=Path, nargs="*", default=[])
    parser.add_argument("--baselines", type=Path, nargs="*", default=[])
    parser.add_argument("--sets", nargs="*", default=["azu_test", "val"])
    parser.add_argument("--seeds", type=int, default=8)
    parser.add_argument("--ablations", action="store_true")
    parser.add_argument(
        "--calibrate",
        metavar="SET",
        help="fit each event policy's hazard scales on this set first (azu_val)",
    )
    parser.add_argument("--cache", type=Path, default=CACHE / "v4")
    parser.add_argument("--scene", type=Path, default=CACHE / "scene")
    parser.add_argument("--corpus-dir", type=Path, default=CORPUS)
    parser.add_argument("--splits", type=Path, default=Path("splits.json"))
    parser.add_argument("--test-videos", nargs="*", default=["KD6OO2oZyxA"])
    parser.add_argument(
        "--videos", type=Path, nargs="*", default=[], help="sessions to replay"
    )
    parser.add_argument(
        "--groups",
        type=Path,
        default=Path("runs/state-masks/groups.json"),
        help="the named groups the features were made with (for --videos)",
    )
    args = parser.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    args.out.mkdir(parents=True, exist_ok=True)
    result_path = args.out / "out.json"
    result = json.loads(result_path.read_text()) if result_path.is_file() else {}
    groups = json.loads((args.features / "groups.json").read_text())["groups"]
    kinds = [group_kind(g["name"]) for g in groups]
    if args.videos:  # first: quick, and their inputs are cached for other runs
        result["replays"] = replay(args, device)
        result_path.write_text(json.dumps(result, indent=1) + "\n")
    sets = load_sets(args, args.sets, device)

    def keep(set_name: str, key: str, row: dict, began: float) -> None:
        result.setdefault(set_name, {})[key] = row
        result_path.write_text(json.dumps(result, indent=1) + "\n")
        took = time.time() - began
        print(f"{set_name} {key} ({took:.0f} s): {summary_line(row)}", flush=True)

    for set_name, data in sets.items():
        single = set_streams(data, 4)
        seeded = set_streams(data, 4, args.seeds)
        truth = truths(data, single, 4)
        truth_seeded = truths(data, seeded, 4)
        steps = int(single.steps.max())
        conditions = slot_conditions(data, single, kinds, steps)
        scene = None
        for path in args.baselines:
            began = time.time()
            model = load_policy(path, device)
            if model.config.lead != 4 or not model.config.rope:
                raise SystemExit(f"{path}: a rotary policy of lead 4 is expected")
            if scene is None and model.scene_proj is not None:
                scene = scene_features(args.scene, data)
            probs = run_frame_policy(model, data, scene, single)
            decoded = decode_frame_policy(model, probs, args.seeds)
            push = 1 - probs["joint"][..., STICK_REST_BINS[0], STICK_REST_BINS[1]]
            np.savez_compressed(
                args.out / f"{set_name}-{run_name(path)}.npz",
                zr=probs["zr"].astype(np.float16),
                push=push.astype(np.float16),
                free_zr=np.stack([d["zr"] for d in decoded]),
                free_moving=np.stack([d["moving"] for d in decoded]),
                free_pushed=np.stack([pushed_bins(d["stick"]) for d in decoded]),
                **{f"truth_{k}": v for k, v in truth.items()},
            )
            scores = {"zr_on": probs["zr"], "zr_off": 1 - probs["zr"]}
            scores |= {"move_on": push, "move_off": 1 - push}
            cond = [conditional(truth, d, conditions) for d in decoded]
            row = {
                "kind": "frame",
                "free": mean_scores([event_scores(truth, d) for d in decoded]),
                "teacher": teacher_scores(truth, scores, hazard=False),
                "conditional": cond[0]
                | {"policy": mean_scores([c["policy"] for c in cond])},
            }
            keep(set_name, run_name(path), row, began)
        for path in args.events:
            model = load_event_policy(path, device)
            if args.calibrate:
                scales = calibrated_scales(args, path, model, device)
                model.hazard_scales = scales
            for ablation in ABLATIONS if args.ablations else ("full",):
                if ablation.startswith("objects") and model.slot_out is None:
                    continue
                if ablation == "state_moved" and model.state_proj is None:
                    continue
                began = time.time()
                taught = run_event_policy(model, data, single, False, ablation)
                h = taught["hazards"]
                scores = {name: h[..., k] for k, name in enumerate(HAZARDS)}
                free = run_event_policy(model, data, seeded, True, ablation)
                if ablation == "full":  # the frames, for readings of one's own
                    np.savez_compressed(
                        args.out / f"{set_name}-{run_name(path)}.npz",
                        teacher=h.astype(np.float16),
                        free_zr=free["zr"],
                        free_moving=free["moving"],
                        free_pushed=pushed_bins(free["stick"]),
                        **{f"truth_{k}": v for k, v in truth.items()},
                    )
                rows, conds = [], []
                for s in range(args.seeds):
                    pick = np.arange(s, len(seeded.track), args.seeds)
                    guess = {k: free[k][pick] for k in ("zr", "moving", "stick")}
                    sub = {k: v[pick] for k, v in truth_seeded.items()}
                    rows.append(event_scores(sub, guess))
                    conds.append(conditional(sub, guess, conditions))
                row = {
                    "kind": "event",
                    "free": mean_scores(rows),
                    "teacher": teacher_scores(truth, scores, hazard=True),
                    "conditional": conds[0]
                    | {"policy": mean_scores([c["policy"] for c in conds])},
                }
                key = run_name(path) + ("" if ablation == "full" else f":{ablation}")
                keep(set_name, key, row, began)
    print(f"done; {result_path}", flush=True)


if __name__ == "__main__":
    main()
