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
  the stops) as its score; and the camera's turn (:func:`turn_scores`):
  the turn head's expected turn against the truth's, and toward a
  Salmonid off the crosshair, the truth's and the policy's.

Scores (:func:`event_scores`), for ZR and the movement: the share of
frames held, starts a minute, mean hold, starts and stops F1 within
:data:`TOLERANCE` frames (the stick-joint agent's ``move_score``), and the
frames agreeing, each on the event states
(:func:`~agentzero.policy.events.zr_state`,
:func:`~agentzero.policy.events.move_state`) and on a second reading: ZR
frame by frame with releases of at most :data:`ZR_BURST` frames merged
(bursts), the stick pushed when its bins are not the rest bins
(``move_score``'s). ``--ablations`` also runs the event policies with the
objects emptied or taken from another moment of the same video, the
state likewise, and the spatial grid (``--spatial``, a pack of
:mod:`agentzero.policy.spatial`, which the sets and replays then carry)
emptied or moved (``--ablate`` names a few of them instead); :func:`conditional` reads the starts and stops by what the
slots show (a Salmonid near the crosshair, one elsewhere, none; a threat
on screen or not), the truth's and the policy's on the same frames
(kept with an event policy's frames as ``cond_*``). Every event policy is
read at its own lead, against the truth ``lead`` frames after the frames
it saw (the frame policies at 4), so that a lead sweep's scores compare.

``--calibrate SET`` first fits each event policy's hazard scales on that
set (:func:`calibrate`; ``azu_val``, never the test) so that its draws
start and stop as often as the truth there, and scores it with them;
``--save`` also fits the other buttons' odds there
(:func:`fit_button_odds`) and keeps both in the checkpoint
(:func:`~agentzero.policy.events.save_calibration`), which
``agentzero-play`` then draws with. Every event policy's score has the
other buttons' presses a minute and holds against the truth's
(:func:`held_buttons`), drawn with the checkpoint's odds.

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
        [--sets azu_test val] [--seeds 8] [--ablations] [--calibrate azu_val [--save]]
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
from agentzero.data.controller import BUTTON_NAMES
from agentzero.data.session import load_session, skipped_sessions
from agentzero.idm.actions import (
    STICK,
    STICK_REST_BINS,
    TURN,
    stick_class_grid,
    stick_rest,
    turn,
)
from agentzero.idm.model import load_checkpoint
from agentzero.idm.split import read_splits
from agentzero.policy.actions import (
    MIN_PRESSES,
    ButtonSampler,
    StickSampler,
    StickSmoother,
    sample_odds,
)
from agentzero.policy.corpus import CACHE, CORPUS
from agentzero.policy.data import session_tracks
from agentzero.policy.event_train import (
    IDM,
    WAVES,
    EventData,
    Track,
    attach_spatial,
    auc,
    corpus_track,
    encoder_held_out,
    holder,
    session_event_tracks,
    wave_weapons,
)
from agentzero.policy.events import (
    HAZARD_SCALES,
    HAZARDS,
    WEAPON_CLASSES,
    ZR,
    ZR_LATCH,
    ComboSampler,
    EventDecoder,
    EventStream,
    event_arrays,
    latch,
    load_event_policy,
    merge_gaps,
    runs_of,
    save_calibration,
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
from agentzero.policy.spatial import AIM_FRAMES, Pack, Packs, aim_offsets, open_packs
from agentzero.policy.tokens import idm_pos_weight
from agentzero.state.signals import small

TOLERANCE = 4
"""Frames an event may be off and still match (``move_score``'s)."""

ZR_BURST = 2
"""Releases of ZR of at most this many frames merged in the burst reading."""

NEAR = 0.35
"""A slot's distance to the crosshair (half screens) that counts as near."""

ABLATIONS = (
    "full",
    "objects_empty",
    "objects_moved",
    "state_moved",
    "spatial_empty",
    "spatial_moved",
    "weapon_none",
)
"""The inputs an event policy is scored with: as they are; the slots and
shares emptied; the slots and shares of another moment of the same video
(half the video later, around its end); the state likewise; the spatial
grid emptied (every cell at the PCA's mean) or moved likewise; no weapon
known (a policy with experts: the shared trunk alone)."""

COMBO_BUTTONS = ("zr", "zl", "b", "a", "r")
"""The main buttons whose combinations the draws are read by
(:func:`combo_scores`): ZR (from the hazards) and the joint head's."""

AIM = (0.1, 0.8)
"""How far from the crosshair (half screens) the nearest Salmonid's slot
lies for a frame to count in the turn toward it (:func:`turn_scores`):
off the crosshair, on screen."""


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
    copies of a range next to each other); at lead 0 a range starts a frame
    late, so that every target has its frame before in the track."""
    rows = [
        (k, a, b - a - lead)
        for k, t in enumerate(data.tracks)
        for a, b in ((max(a, 1 - lead), b) for a, b in t.ranges)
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
    pack = open_packs(args.spatial) if getattr(args, "spatial", None) else None
    waves_file = getattr(args, "waves", WAVES)  # the weapon in hand, when read
    waves = wave_weapons(waves_file) if waves_file and waves_file.is_file() else None
    out = {}
    for name in names:
        if name == "val":
            sessions = sorted({r.session for r in splits["val"]} - left_out)
            tracks = session_event_tracks(
                [load_session(root / n) for n in sessions],
                splits["val"],
                args.cache,
                args.features,
                waves=waves,
            )
            if pack is not None:
                tracks = attach_spatial(tracks, pack, sessions=True)
        else:
            if name == "azu_test":
                videos = set(args.test_videos)
            elif args.val_videos:
                videos = set(args.val_videos.read_text().split())
            else:
                videos = encoder_held_out()
            tracks = [
                corpus_track(
                    args.cache, j, args.features, coef, pos_weight, waves=waves
                )
                for j in jobs
                if j.split("/")[0] in videos
            ]
            tracks = [t for t in tracks if t is not None]
            if pack is not None:
                tracks = attach_spatial(tracks, pack)
        only = getattr(args, "only_weapon", None)
        if only:  # that weapon class's frames alone count
            if waves is None:
                raise ValueError(f"--only-weapon needs {waves_file}")
            k = WEAPON_CLASSES.index(only)
            for t in tracks:
                t.count = t.count & (t.weapon == k)
            tracks = [t for t in tracks if t.count.any()]
        out[name] = EventData(tracks, device, spatial=pack)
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
    buttons: bool = False,
    turns: bool = False,
) -> dict[str, np.ndarray]:
    """One pass of an event policy over the streams, its own decoded
    actions fed back (``free``) or the true ones. Returns per stream and
    step ``hazards`` ``[B, steps, 4]``, free the decoded ``zr``, ``moving``
    ``[B, steps]`` and ``stick`` ``[B, steps, 2]``, with ``buttons`` every
    button's probability (float16 ``[B, steps, 22]``) and with ``turns``
    the turn head's expected turn (float32 ``[B, steps, 2]``, pixels a
    frame)."""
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
    spatial_at = None
    if model.spatial_net is not None:
        spatial_at = on_device(
            store_index(data, streams, local, ablation == "spatial_moved")
        )
    centers = torch.from_numpy(TURN.centers()).to(device)
    decoder = None
    if free:
        decoder = EventDecoder(b, getattr(model, "hazard_scales", None), seed=seed)
        before = seen[:, 0] + lead - 1
        decoder.reset(data.zr[before].cpu().numpy(), data.move[before].cpu().numpy())
    hazards = torch.zeros(b, steps, len(HAZARDS), device=device)
    out = {}
    if buttons:
        out["buttons"] = np.zeros((b, steps, len(BUTTON_NAMES)), np.float16)
    if turns:
        out["turn"] = np.zeros((b, steps, 2), np.float32)
    aiming = turns and getattr(model, "aim_head", None) is not None
    if aiming:
        out["aim"] = np.zeros((b, steps, 2), np.float32)
        cell_px = torch.tensor(model.aim_head.cell_px, device=device)
    joint = buttons and model.joint_head is not None
    if joint:
        out["joint"] = np.zeros((b, steps, model.joint_head.out_features), np.float16)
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
        if model.signal_proj is not None:  # the state's heads, moved with it
            inputs["signals"] = data.signals[state_at[:, i]]
        if model.slot_out is not None:
            index = objects_at[:, i]
            groups, boxes = data.slot_group[index], data.slot_box[index]
            shares = data.shares[index]
            if ablation == "objects_empty":
                groups = torch.full_like(groups, -1)
                boxes, shares = torch.zeros_like(boxes), torch.zeros_like(shares)
            inputs |= {"slot_group": groups, "slot_box": boxes, "shares": shares}
        if spatial_at is not None:
            grid = data.spatial_at(spatial_at[:, i])
            if ablation == "spatial_empty":
                grid = torch.zeros_like(grid)
            inputs["spatial"] = grid
        if getattr(model, "experts", None) is not None:  # the weapon in hand
            if data.weapon is None or ablation == "weapon_none":
                inputs["weapon"] = torch.full((b,), -1, device=device)
            else:
                inputs["weapon"] = data.weapon[seen[:, i]].long()
        if model.action_proj is not None:
            if decoder is None:
                inputs["actions"] = data.actions[seen[:, i] + lead - 1]
            else:
                inputs["actions"] = torch.from_numpy(decoder.features()).to(device)
        token = data.tokens[seen[:, i]]
        if model.config.noflow:  # the tokens without their cell motion
            token = model.input_tokens(token, data.motion[seen[:, i]])
        with torch.autocast(device.type, torch.bfloat16):
            logits = stream.step(token, inputs, every_head=buttons or turns)
        hazards[:, i] = torch.sigmoid(logits["hazards"].float())
        if buttons:
            pressed = torch.sigmoid(logits["buttons"].float())
            out["buttons"][:, i] = pressed.half().cpu().numpy()
        if turns:
            expected = torch.softmax(logits["turn"].float(), -1) @ centers
            out["turn"][:, i] = expected.cpu().numpy()
        if aiming:  # where the aim head puts the crosshair, pixels
            out["aim"][:, i] = (logits["aim_offset"].float() * cell_px).cpu().numpy()
        if joint:
            probs = torch.softmax(logits["joint"].float(), -1)
            out["joint"][:, i] = probs.half().cpu().numpy()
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


def aim_targets(
    data: EventData, streams: Streams, kinds: list[str], steps: int
) -> tuple[np.ndarray, np.ndarray]:
    """The Salmonid nearest the crosshair by the slots at each stream's
    frame seen: its slot's centre, float32 ``[B, steps, 2]`` (half screens
    right and down of the crosshair), and bool ``[B, steps]`` where one
    lies within :data:`AIM` of it."""
    table = np.array([*kinds, "none"])
    where = np.zeros((len(streams.track), steps, 2), np.float32)
    has = np.zeros((len(streams.track), steps), bool)
    seen_all = np.stack([streams.seen(i) for i in range(steps)], 1)
    for b, k in enumerate(streams.track):
        f = data.tracks[k].features
        index = seen_all[b] // EVERY
        group = f["slot_group"][index].astype(np.int64)
        box = f["slot_box"][index].astype(np.float32)
        kind = table[np.where(group >= 0, group, len(kinds))]
        salmonid = (kind == "lesser") | (kind == "threat")
        first = np.argmax(salmonid, -1)  # the slots come nearest first
        pick = box[np.arange(len(index)), first]
        has[b] = salmonid.any(-1) & (pick[:, 3] >= AIM[0]) & (pick[:, 3] <= AIM[1])
        where[b] = pick[:, :2]
    return where, has


def pearson(a: np.ndarray, b: np.ndarray) -> float:
    """Pearson's r, NaN with fewer than 3 pairs or no spread."""
    if len(a) < 3 or a.std() == 0 or b.std() == 0:
        return float("nan")
    return float(np.corrcoef(a, b)[0, 1])


def truth_turns(data: EventData, streams: Streams, frames: np.ndarray) -> np.ndarray:
    """float ``[B, steps, 2]``: the labels' camera turn (training's target,
    :func:`~agentzero.idm.actions.turn`) at each stream's ``frames``."""
    out = np.zeros((*frames.shape, 2), np.float64)
    for b, k in enumerate(streams.track):
        t = data.tracks[k]
        f = np.clip(frames[b], 0, len(t.gyro) - 1)
        out[b] = turn(t.gyro[f], t.sticks[f], t.turn_coef)
    return out


def truth_aims(
    data: EventData, streams: Streams, seen: np.ndarray, frames: int = AIM_FRAMES
) -> np.ndarray:
    """float ``[B, steps, 2]``: where the crosshair truly went ``frames`` frames
    after each stream's frame seen (pixels in that frame's picture,
    :func:`~agentzero.policy.spatial.aim_offsets` of the labels' turn); NaN
    past a track's end."""
    out = np.full((*seen.shape, 2), np.nan)
    cache: dict = {}
    for b, k in enumerate(streams.track):
        if k not in cache:
            t = data.tracks[k]
            cache[k] = aim_offsets(turn(t.gyro, t.sticks, t.turn_coef), frames)
        out[b] = cache[k][np.clip(seen[b], 0, len(cache[k]) - 1)]
    return out


def turn_scores(
    data: EventData,
    streams: Streams,
    lead: int,
    guess: np.ndarray,
    mask: np.ndarray,
    kinds: list[str],
    aim: np.ndarray | None = None,
) -> dict:
    """The camera's turn: the policy's expected turn (``guess`` ``[B, steps,
    2]``, pixels a frame at 640 x 360) against the truth's at the targets
    (:func:`~agentzero.idm.actions.turn` of the labels, as training's
    targets) over the frames ``mask`` counts and the truth's turn is known
    (``r_x``, ``r_y``: Pearson's r per axis), and toward the Salmonid
    nearest the crosshair where one lies within :data:`AIM`
    (:func:`aim_targets`), the truth's and the policy's: ``toward``, the
    mean turn along the direction to it; ``aim_r_x`` and ``aim_r_y``, the
    correlation of each axis's turn with its place; ``mean_abs``, the mean
    size of the turn (both axes)."""
    u = targets_of(data, streams, lead)
    seen = u - lead
    truth = truth_turns(data, streams, u)
    past = truth_turns(data, streams, seen)  # the last turn the frames show
    known = mask & np.isfinite(truth).all(-1) & np.isfinite(past).all(-1)
    where, has = aim_targets(data, streams, kinds, guess.shape[1])
    near = known & has
    unit = where / np.maximum(np.linalg.norm(where, axis=-1, keepdims=True), 1e-6)
    out = {
        "r_x": pearson(guess[..., 0][known], truth[..., 0][known]),
        "r_y": pearson(guess[..., 1][known], truth[..., 1][known]),
        # copying: the turn the frames show, against the turn to come
        "r_past_x": pearson(guess[..., 0][known], past[..., 0][known]),
        "r_past_y": pearson(guess[..., 1][known], past[..., 1][known]),
        "truth_r_past_x": pearson(truth[..., 0][known], past[..., 0][known]),
        "truth_r_past_y": pearson(truth[..., 1][known], past[..., 1][known]),
        "frames": int(known.sum()),
        "aim_frames": int(near.sum()),
    }
    for who, value in (("truth", truth), ("policy", guess)):
        along = (value * unit).sum(-1)
        out[who] = {
            "toward": float(along[near].mean()) if near.any() else float("nan"),
            "aim_r_x": pearson(value[..., 0][near], where[..., 0][near]),
            "aim_r_y": pearson(value[..., 1][near], where[..., 1][near]),
            "mean_abs": float(np.abs(value[known]).mean()) if known.any() else 0.0,
        }
    # where the crosshair will be in 0.4 s: the aim head's, and the turn held
    went = truth_aims(data, streams, seen)
    ok = known & np.isfinite(went).all(-1)
    held = -guess * AIM_FRAMES  # the predicted turn kept for the 0.4 s
    out["aim"] = {
        "held_r_x": pearson(held[..., 0][ok], went[..., 0][ok]),
        "held_r_y": pearson(held[..., 1][ok], went[..., 1][ok]),
        "past_r_x": pearson(-past[..., 0][ok], went[..., 0][ok]),
        "past_r_y": pearson(-past[..., 1][ok], went[..., 1][ok]),
        "mean_abs": np.abs(went[ok]).mean(0).tolist() if ok.any() else [0.0, 0.0],
    }
    if aim is not None:
        error = np.linalg.norm(aim - went, axis=-1)[ok]
        out["aim"] |= {
            "head_r_x": pearson(aim[..., 0][ok], went[..., 0][ok]),
            "head_r_y": pearson(aim[..., 1][ok], went[..., 1][ok]),
            "head_error_px": float(np.median(error)) if ok.any() else float("nan"),
        }
    return out


STILL_PX = 0.5
"""Mean camera turn (pixels a frame) under which the frames seen show a
still camera, for :func:`still_hazards`."""

STILL_FRAMES = 10
"""The frames seen the camera's stillness is read over."""


def still_hazards(
    data: EventData,
    streams: Streams,
    lead: int,
    hazards: np.ndarray,
    truth: dict,
    kinds: list[str] | None = None,
) -> dict:
    """The standstill's cause, teacher forced: at the targets where the
    player rests (and where ZR is released), the policy's mean start hazard
    against the truth's start rate, by how still the camera was over the
    :data:`STILL_FRAMES` frames seen before (still: under :data:`STILL_PX`
    pixels a frame; turning: four times that or more). A policy that starts
    far less often than the truth when the picture is still copies
    stillness. With ``kinds`` (the slots' groups' kinds), the still frames
    also split by whether a Salmonid or an egg lies within :data:`NEAR` of
    the crosshair (``still_near``, ``still_none``): a policy that starts
    from the scene starts more often there."""
    u = targets_of(data, streams, lead)
    seen = u - lead
    motion = np.zeros(u.shape)
    for k in range(STILL_FRAMES):
        motion += np.abs(truth_turns(data, streams, np.maximum(seen - k, 0))).sum(-1)
    motion /= STILL_FRAMES
    groups = {"still": motion < STILL_PX, "turning": motion >= 4 * STILL_PX}
    if kinds is not None:  # still, with a Salmonid or an egg by the crosshair or not
        table = np.array([*kinds, "none"])
        near = np.zeros(u.shape, bool)
        for b, k in enumerate(streams.track):
            f = data.tracks[k].features
            index = seen[b] // EVERY
            group = f["slot_group"][index].astype(np.int64)
            distance = f["slot_box"][index, :, 3].astype(np.float32)
            kind = table[np.where(group >= 0, group, len(kinds))]
            wanted = (kind == "lesser") | (kind == "threat") | (kind == "egg")
            near[b] = (wanted & (distance <= NEAR)).any(-1)
        groups["still_near"] = groups["still"] & near
        groups["still_none"] = groups["still"] & ~near
    out = {}
    for name, column, state in (("move_on", 2, "moving"), ("zr_on", 0, "zr")):
        rest = truth["mask"] & ~truth[f"{state}_before"]
        for group, chosen in groups.items():
            frames = rest & chosen
            out[f"{name}|{group}"] = {
                "truth": float(truth[state][frames].mean())
                if frames.any()
                else float("nan"),
                "policy": float(hazards[..., column][frames].mean())
                if frames.any()
                else float("nan"),
                "frames": int(frames.sum()),
            }
    return out


APPROACH_STORE = 10
"""Store frames (1 s) over which an approach is read."""

APPROACH_GROW = 1.2
"""How much a thing's size (the square root of its share of the screen)
grows over :data:`APPROACH_STORE` for the player to be approaching it."""

TRACK_JUMP = 0.25
"""How far (half screens) a thing may move between two store frames and
still be the one followed."""

TRACK_MISS = 2
"""Store frames in a row a thing followed may go unseen (hidden, or its
patches read as another group of another kind for a moment)."""

APPROACH_TARGETS = {
    "egg": ("golden egg",),
    "basket": ("basket",),
    "salmonid": ("lesser", "threat"),
}
"""What an approach is read toward: groups' names or kinds (the golden eggs
alone of the eggs; every Salmonid, whose groups flicker between a Cohock, its
pan and its hair)."""


def approaches(features: dict, groups: list[str], wanted: tuple) -> tuple:
    """bool ``[K]`` each, per store frame of an entry (``features``: its
    slots): ``seen``, a thing of the ``wanted`` groups or kinds
    (:data:`APPROACH_TARGETS`; ``groups``: the slots' groups' names) on screen,
    the nearest to the crosshair the one followed, and ``approach``, that
    thing followed for :data:`APPROACH_STORE` store frames (the nearest slot
    of a wanted group within :data:`TRACK_JUMP` a store frame of where it was
    last seen, unseen for at most :data:`TRACK_MISS` in a row) and its size,
    when last seen, grown by :data:`APPROACH_GROW` or more: the player closing
    in on it, whichever way the stick points (experts strafe and come in
    diagonally while they look around)."""
    hits = np.array([n in wanted or group_kind(n) in wanted for n in groups] + [False])
    group = features["slot_group"].astype(np.int64)
    box = features["slot_box"].astype(np.float32)
    hit = hits[np.where(group >= 0, group, len(groups))]
    k_frames = len(group)
    seen = hit.any(1)
    approach = np.zeros(k_frames, bool)
    first = np.argmax(hit, 1)
    for k in np.flatnonzero(seen[: k_frames - APPROACH_STORE]):
        x, y, size = box[k, first[k], :3]
        last, missed = size, 0
        for j in range(k + 1, k + APPROACH_STORE + 1):
            d = np.where(hit[j], np.hypot(box[j, :, 0] - x, box[j, :, 1] - y), np.inf)
            i = int(np.argmin(d))
            if d[i] <= TRACK_JUMP * (missed + 1):
                x, y, last, missed = box[j, i, 0], box[j, i, 1], box[j, i, 2], 0
            elif (missed := missed + 1) > TRACK_MISS:
                break
        else:
            approach[k] = last >= APPROACH_GROW * max(size, 1e-3)
    return seen, approach


def approach_scores(
    data: EventData,
    streams: Streams,
    lead: int,
    groups: list[str],
    moving: np.ndarray,
    truth_moving: np.ndarray,
    cosine: np.ndarray,
    mask: np.ndarray,
) -> dict:
    """At the moments the player (the footage's) closes in on an egg, the
    basket or a Salmonid over the next 1.5 s (:func:`approaches`, at the
    frames seen): how often that happens while one is on screen, and how
    often the player and the draws move then (``moving``, ``truth_moving``
    ``[B, steps]`` at the targets), against the moments one is on screen and
    not approached; with the draws' push against the player's (``cosine``)
    while approaching. Open loop: the footage stays the player's."""
    steps = moving.shape[1]
    seen_all = np.stack([streams.seen(i) for i in range(steps)], 1)
    out = {}
    for name, wanted in APPROACH_TARGETS.items():
        on = np.zeros(moving.shape, bool)
        closing = np.zeros(moving.shape, bool)
        cache: dict = {}
        for b, k in enumerate(streams.track):
            if k not in cache:
                cache[k] = approaches(data.tracks[k].features, groups, wanted)
            seen_k, approach_k = cache[k]
            index = np.minimum(seen_all[b] // EVERY, len(seen_k) - 1)
            on[b], closing[b] = seen_k[index], approach_k[index]
        on &= mask
        closing &= mask
        apart = on & ~closing

        def share(state, frames):
            return float(state[frames].mean()) if frames.any() else float("nan")

        both = closing & moving & truth_moving
        out[name] = {
            "approach_share": share(closing, on),
            "frames": int(closing.sum()),
            "truth_moving|approach": share(truth_moving, closing),
            "policy_moving|approach": share(moving, closing),
            "truth_moving|apart": share(truth_moving, apart),
            "policy_moving|apart": share(moving, apart),
            "cosine|approach": float(cosine[both].mean())
            if both.any()
            else float("nan"),
        }
    return out


TOWARD_KINDS = {
    "egg": ("egg",),
    "basket": ("basket",),
    "salmonid": ("lesser", "threat"),
}
"""The things the movement is read toward (kinds of the slots' groups)."""

OFF_CENTRE = 0.15
"""How far sideways (half screens) a thing lies for a push toward it to show
in the stick's x."""


def move_toward(
    data: EventData,
    streams: Streams,
    lead: int,
    kinds: list[str],
    stick: np.ndarray,
    moving: np.ndarray,
    truth_stick: np.ndarray,
    truth_moving: np.ndarray,
) -> dict:
    """Moving with purpose, open loop: on the frames where one moves and the
    nearest thing of a kind (:data:`TOWARD_KINDS`) lies at least
    :data:`OFF_CENTRE` to a side, the share of them where the left stick
    pushes to that side, the truth's and the draws' (``stick`` ``[B, steps,
    2]`` raw, ``moving`` ``[B, steps]``; 0.5 is no purpose); and
    ``direction``, on the frames where both push, the mean cosine between
    the draws' push and the truth's and the share within 45 degrees (a
    push the way the player pushes: the direction head's purpose, open
    loop)."""
    steps = stick.shape[1]
    table = np.array([*kinds, "none"])
    seen_all = np.stack([streams.seen(i) for i in range(steps)], 1)
    rest_x = stick_rest()[0]
    out = {}
    for name, wanted in TOWARD_KINDS.items():
        side = np.zeros(moving.shape)
        for b, k in enumerate(streams.track):
            f = data.tracks[k].features
            index = seen_all[b] // EVERY
            group = f["slot_group"][index].astype(np.int64)
            box = f["slot_box"][index].astype(np.float32)
            kind = table[np.where(group >= 0, group, len(kinds))]
            hit = np.isin(kind, wanted)
            first = np.argmax(hit, -1)
            x = box[np.arange(len(index)), first, 0]
            side[b] = np.where(hit.any(-1) & (np.abs(x) >= OFF_CENTRE), np.sign(x), 0)
        row = {}
        for who, s_, m_ in (
            ("truth", truth_stick, truth_moving),
            ("policy", stick, moving),
        ):
            push = np.sign(s_[..., 0] - rest_x)
            frames = m_ & (side != 0) & (push != 0)
            row[who] = (
                float((push == side)[frames].mean()) if frames.any() else float("nan")
            )
            row[f"{who}_frames"] = int(frames.sum())
        out[name] = row
    # the way it pushes, against the way the truth pushes on the same frames
    both = moving & truth_moving
    a = stick - stick_rest()
    b = truth_stick - stick_rest()
    cos = (a * b).sum(-1) / np.maximum(
        np.linalg.norm(a, axis=-1) * np.linalg.norm(b, axis=-1), 1e-6
    )
    out["_cosine"] = np.where(both, cos, np.nan)
    out["direction"] = {
        "cosine": float(cos[both].mean()) if both.any() else float("nan"),
        "within_45": float((cos[both] >= np.cos(np.pi / 4)).mean())
        if both.any()
        else float("nan"),
        "frames": int(both.sum()),
    }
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


@torch.no_grad()
def replay_motion(session: Path, model, out: Path | None = None) -> np.ndarray:
    """float16 ``[F, 32]``: the IDM's cell motion of a replayed session's
    first segment (frame ``t``'s since frame ``t - 1``, as the token cache
    keeps it), for a policy without it; computed once into
    ``<VIDEOS>/motion/<session>.npy``."""
    from agentzero.data.dataset import decodable_frames, open_video

    out = out or VIDEOS / "motion"
    path = out / f"{session.name}.npy"
    if path.is_file():
        return np.load(path)
    segment = load_session(session).segments[0]
    frames = decodable_frames(segment)
    c = model.config
    video = open_video(segment, c.height, c.width, threads=0)
    device = next(model.parameters()).device
    motion = np.zeros((frames, model.flow.motion.out_dim), np.float16)
    for a in range(0, frames, 256):
        b = min(frames, a + 256)
        clip = video.get_frames_in_range(max(a - 1, 0), b).data.to(device)[None]
        cells = model.flow.motion(clip)[0].float().cpu().numpy()
        motion[a:b] = cells[1:] if a > 0 else cells
    out.mkdir(parents=True, exist_ok=True)
    np.save(path, motion)
    return motion


def replay_data(
    name: str, arrays: dict, device, spatial: Pack | Packs | None = None
) -> EventData:
    """A replayed session as :class:`EventData`: every frame with a token
    counts; no truth (released, at rest); with the spatial grid when
    ``spatial`` holds it (``replay/<name>``)."""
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
        features={
            k: arrays[k]
            for k in ("state", "slot_group", "slot_box", "shares", "signals")
            if k in arrays
        },
        raw_zr=np.zeros(frames, bool),
        motion=arrays.get("motion"),
    )
    entry = f"replay/{name}"
    if spatial is None or entry not in spatial:
        return EventData([track], device)
    track.spatial_rows = spatial.rows(entry, (frames + EVERY - 1) // EVERY)
    return EventData([track], device, spatial=spatial)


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
    groups = json.loads((args.features[0] / "groups.json").read_text())
    encoder_path = Path(groups["checkpoint"])
    named = json.loads(args.groups.read_text())["groups"]
    pack = open_packs(args.spatial) if args.spatial else None
    out = {}
    for session in args.videos:
        out_dir = VIDEOS / encoder_path.parent.name
        arrays = video_inputs(session, encoder_path, named, device, out_dir)
        noflow = [p for p in args.events if load_event_policy(p, "cpu").config.noflow]
        if noflow:  # the cell motion, for the policies without it in their tokens
            first = load_event_policy(noflow[0], device)
            arrays = dict(arrays, motion=replay_motion(session, first))
            del first
        data = replay_data(session.name, arrays, device, pack)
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
            if model.spatial_net is not None and data.spatial_rows is None:
                print(f"replay {session.name}: no spatial grid; {path} left out")
                continue
            free = run_event_policy(model, data, streams, True)
            rest = ~free["moving"][:, :-1]
            released = ~free["zr"][:, :-1]
            rows[run_name(path)] = replay_scores(free) | {
                "mean_move_on": float(free["hazards"][:, 1:, 2][rest].mean()),
                "mean_zr_on": float(free["hazards"][:, 1:, 0][released].mean()),
            }
        footage = {}  # the run's own frames: how often the bot closed in, live
        names = [g["name"] for g in named]
        for name, wanted in APPROACH_TARGETS.items():
            seen_k, approach_k = approaches(arrays, names, wanted)
            footage[name] = (
                float(approach_k[seen_k].mean()) if seen_k.any() else float("nan")
            )
        out[session.name] = rows | {"_footage": footage}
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


BUTTON_ROUNDS = 4
"""Rounds of :func:`fit_button_odds`' fit."""

BUTTON_STEP = 10.0
"""The most a round of :func:`fit_button_odds` multiplies or divides an
odds by (a button the draws never pressed would otherwise jump)."""


def held_buttons(args, data: EventData, streams: Streams, lead: int) -> np.ndarray:
    """bool ``[B, steps, 22]``: each button held at every stream's targets:
    the player's own presses, or for Azu's jobs the IDM's labels read as
    ZR's are, through :data:`~agentzero.policy.events.ZR_LATCH` scaled to
    each button's own threshold (the IDM's, tuned on the player's frames:
    B and A 0.8, R and ZR 0.7, Y 0.65, ZL 0.6; released below 3/7 of it).
    Read from the token cache (``args.cache``), as the tracks were."""
    saved = load_checkpoint(IDM)  # saved on Linux, read on either OS
    on = saved["model"]["button_thresholds"].float().numpy()
    off = on * ZR_LATCH[1] / ZR_LATCH[0]
    u = targets_of(data, streams, lead)
    out = np.zeros((*u.shape, len(on)), bool)
    read = {}
    for b, k in enumerate(streams.track):
        if k not in read:
            t = data.tracks[k]
            if t.buttons.dtype == bool:  # the player's own
                read[k] = t.buttons
            else:
                entry = f"{t.name}.npz"
                probs = np.load(holder(args.cache, entry) / entry)["button_probs"]
                probs = probs.astype(np.float32)
                read[k] = np.stack(
                    [latch(probs[:, i], on[i], off[i]) for i in range(len(on))], 1
                )
        out[b] = read[k][u[b]]
    return out


def draw_buttons(
    probs: np.ndarray,
    thresholds: np.ndarray,
    press: np.ndarray,
    release: np.ndarray,
    seed: int = 0,
) -> np.ndarray:
    """bool ``[B, steps, n]``: the buttons drawn from each stream's
    probabilities ``[B, steps, n]`` as play draws them
    (:class:`~agentzero.policy.actions.ButtonSampler` at the thresholds and
    odds ``[n]``)."""
    b, steps, n = probs.shape
    sampler = ButtonSampler(
        np.tile(thresholds, b),
        np.tile(press, b),
        np.tile(release, b),
        rng=np.random.default_rng(seed),
    )
    out = np.zeros(probs.shape, bool)
    for i in range(steps):
        out[:, i] = sampler.step(probs[:, i].reshape(-1)).reshape(b, n)
    return out


def button_rates(pressed: np.ndarray, mask: np.ndarray) -> dict[str, np.ndarray]:
    """Per button, from held states ``[B, steps, n]`` over the pairs of
    frames ``mask`` ``[B, steps]`` counts: ``on`` (starts per released
    frame), ``off`` (stops per held frame), ``starts``, ``per_min`` and
    ``hold`` (mean frames held per start), each ``[n]``."""
    ok = (mask[:, 1:] & mask[:, :-1])[..., None]
    before, now = pressed[:, :-1], pressed[:, 1:]
    released, held = ok & ~before, ok & before
    starts = (released & now).sum((0, 1))
    held_frames = (ok & now).sum((0, 1))
    minutes = max(int(ok[..., 0].sum()), 1) / 1800
    return {
        "on": starts / np.maximum(released.sum((0, 1)), 1),
        "off": (held & ~now).sum((0, 1)) / np.maximum(held.sum((0, 1)), 1),
        "starts": starts,
        "per_min": starts / minutes,
        "hold": held_frames / np.maximum(starts, 1),
    }


def fit_button_odds(
    probs: np.ndarray,
    truth: np.ndarray,
    mask: np.ndarray,
    thresholds: np.ndarray,
    seeds: int = 4,
    rounds: int = BUTTON_ROUNDS,
) -> tuple[np.ndarray, np.ndarray]:
    """Each button's press and release odds
    (:class:`~agentzero.policy.actions.ButtonSampler`'s, at its threshold)
    fitted so that draws from ``probs`` ``[B, steps, 22]`` press it as often
    per released frame, and let it go as often per held frame, as ``truth``
    does over ``mask``: as :func:`calibrate` fits the hazards, each round
    multiplies the odds by the truth's rate over the draws' (at most
    :data:`BUTTON_STEP` times). Buttons the truth presses fewer than
    :data:`~agentzero.policy.actions.MIN_PRESSES` times keep the frame
    policies' odds (:data:`~agentzero.policy.actions.SAMPLE_ODDS`), and ZR,
    drawn from its hazards, too."""
    press, release = (x.astype(np.float64) for x in sample_odds())
    want = button_rates(truth, mask)
    fit = want["starts"] >= MIN_PRESSES
    fit[ZR] = False

    def step(odds, wanted, got):
        factor = np.clip(wanted / np.maximum(got, 1e-9), 1 / BUTTON_STEP, BUTTON_STEP)
        return np.where(fit, odds * factor, odds)

    for _ in range(rounds):
        got = [
            button_rates(draw_buttons(probs, thresholds, press, release, s), mask)
            for s in range(seeds)
        ]
        press = step(press, want["on"], np.mean([g["on"] for g in got], 0))
        release = step(release, want["off"], np.mean([g["off"] for g in got], 0))
    return press, release


SHOWN_BUTTONS = ("b", "r", "a", "y", "zl", "down", "r_stick")
"""The buttons a score's line shows (:func:`summary_line`)."""


def button_scores(
    probs: np.ndarray,
    truth: np.ndarray,
    mask: np.ndarray,
    thresholds: np.ndarray,
    odds: tuple[np.ndarray, np.ndarray] | None,
) -> dict:
    """Each button but ZR, pressed by the truth or the draws (``odds``, else
    the frame policies'): presses a minute and mean hold (frames), the
    truth's and the draws'."""
    press, release = sample_odds() if odds is None else odds
    drawn = button_rates(draw_buttons(probs, thresholds, press, release), mask)
    true = button_rates(truth, mask)
    out = {}
    for i, name in enumerate(BUTTON_NAMES):
        if i == ZR or not (true["starts"][i] or drawn["starts"][i]):
            continue
        out[name] = {
            "truth": {
                "per_min": float(true["per_min"][i]),
                "hold": float(true["hold"][i]),
            },
            "policy": {
                "per_min": float(drawn["per_min"][i]),
                "hold": float(drawn["hold"][i]),
            },
        }
    return out


def bits_of(combo: np.ndarray, count: int) -> np.ndarray:
    """bool ``[..., count]``: the buttons a combination holds (bit ``k``
    the ``k``-th)."""
    return (combo[..., None] >> np.arange(count) & 1).astype(bool)


def draw_joint(probs: np.ndarray, hold: float, seed: int = 0) -> np.ndarray:
    """int64 ``[B, steps]``: the combinations drawn from the joint head's
    probabilities ``[B, steps, combos]`` as play would draw them
    (:class:`~agentzero.policy.events.ComboSampler`)."""
    b, steps, _ = probs.shape
    sampler = ComboSampler(b, hold, rng=np.random.default_rng(seed))
    out = np.zeros((b, steps), np.int64)
    for i in range(steps):
        out[:, i] = sampler.step(probs[:, i])
    return out


def change_share(combo: np.ndarray, mask: np.ndarray) -> float:
    """Changes of combination per pair of counted frames (``[B, steps]``)."""
    ok = mask[:, 1:] & mask[:, :-1]
    return float(((combo[:, 1:] != combo[:, :-1]) & ok).sum() / max(ok.sum(), 1))


def fit_joint_hold(
    probs: np.ndarray, truth: np.ndarray, mask: np.ndarray, rounds: int = 12
) -> float:
    """The :class:`~agentzero.policy.events.ComboSampler` hold whose draws
    from ``probs`` change combination as often per frame as ``truth``
    (``[B, steps]`` combinations) over ``mask``: bisection (the changes
    fall as the hold grows)."""
    want = change_share(truth, mask)
    lo, hi = 0.0, 0.995
    if change_share(draw_joint(probs, hi), mask) >= want:
        return hi
    if change_share(draw_joint(probs, lo), mask) <= want:
        return lo
    for _ in range(rounds):
        mid = (lo + hi) / 2
        if change_share(draw_joint(probs, mid), mask) > want:
            lo = mid
        else:
            hi = mid
    return (lo + hi) / 2


def combo_scores(truth: np.ndarray, guess: np.ndarray, mask: np.ndarray) -> dict:
    """The main buttons' combinations (:data:`COMBO_BUTTONS`), truth and
    draws ``[B, steps]`` over ``mask``: each one's share, the share with
    none held (VPT's null action, the sticks aside), the total variation
    between the two distributions and how often the combination changes."""
    n = 1 << len(COMBO_BUTTONS)
    t = np.bincount(truth[mask], minlength=n) / max(mask.sum(), 1)
    g = np.bincount(guess[mask], minlength=n) / max(mask.sum(), 1)
    names = [
        "+".join(b for k, b in enumerate(COMBO_BUTTONS) if c >> k & 1) or "none"
        for c in range(n)
    ]
    return {
        "none": {"truth": float(t[0]), "policy": float(g[0])},
        "tv": float(np.abs(t - g).sum() / 2),
        "changes": {
            "truth": change_share(truth, mask),
            "policy": change_share(guess, mask),
        },
        "shares": {
            name: {"truth": float(a), "policy": float(b)}
            for name, a, b in zip(names, t, g)
            if a >= 0.001 or b >= 0.001
        },
    }


def main_combo(held: np.ndarray) -> np.ndarray:
    """int64 ``[B, steps]``: the :data:`COMBO_BUTTONS` combination of held
    buttons ``[B, steps, 22]``."""
    index = [BUTTON_NAMES.index(n) for n in COMBO_BUTTONS]
    return (held[..., index].astype(np.int64) << np.arange(len(index))).sum(-1)


def calibrated_joint(args, path: Path, model, data: EventData) -> float:
    """The joint head's hold fitted on ``--calibrate``'s set
    (:func:`fit_joint_hold`), once per checkpoint (``<out>/scales.json``)."""
    store = args.out / "scales.json"
    known = json.loads(store.read_text()) if store.is_file() else {}
    key = f"{path}@{args.calibrate}:joint"
    if key not in known:
        lead = model.config.lead
        streams = set_streams(data, lead)
        probs = run_event_policy(model, data, streams, True, buttons=True)["joint"]
        index = [BUTTON_NAMES.index(n) for n in model.config.joint]
        held = held_buttons(args, data, streams, lead)[..., index]
        truth = (held.astype(np.int64) << np.arange(len(index))).sum(-1)
        mask = truths(data, streams, lead)["mask"]
        known[key] = fit_joint_hold(probs.astype(np.float32), truth, mask)
        store.write_text(json.dumps(known, indent=1) + "\n")
        print(
            f"{path}: joint hold fitted on {args.calibrate}: {known[key]:.3f}",
            flush=True,
        )
    return float(known[key])


def calibrated_buttons(
    args, path: Path, model, data: EventData
) -> tuple[np.ndarray, np.ndarray]:
    """The other buttons' odds fitted on ``--calibrate``'s set
    (:func:`fit_button_odds`), the model's own ZR and movement drawn with
    its current hazard scales; once per checkpoint (kept in
    ``<out>/scales.json``)."""
    store = args.out / "scales.json"
    known = json.loads(store.read_text()) if store.is_file() else {}
    key = f"{path}@{args.calibrate}:buttons"
    if key not in known:
        lead = model.config.lead
        streams = set_streams(data, lead)
        probs = run_event_policy(model, data, streams, True, buttons=True)["buttons"]
        truth = held_buttons(args, data, streams, lead)
        mask = truths(data, streams, lead)["mask"]
        thresholds = model.button_thresholds.cpu().numpy()
        before = button_scores(probs, truth, mask, thresholds, None)
        press, release = fit_button_odds(probs, truth, mask, thresholds)
        after = button_scores(probs, truth, mask, thresholds, (press, release))
        known[key] = {"press": press.tolist(), "release": release.tolist()}
        store.write_text(json.dumps(known, indent=1) + "\n")
        print(
            f"{path}: other buttons fitted on {args.calibrate}, presses a minute "
            "(truth; frame policies' odds -> fitted): "
            + ", ".join(
                f"{n} {after[n]['truth']['per_min']:.1f}; "
                f"{before[n]['policy']['per_min']:.1f} -> {after[n]['policy']['per_min']:.1f}"
                for n in SHOWN_BUTTONS
                if n in after and n in before
            ),
            flush=True,
        )
    found = known[key]
    return np.asarray(found["press"]), np.asarray(found["release"])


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
    line = "; ".join(parts) + f"; AUC {auc_row}"
    if "turn" in row:  # the camera's turn, and toward a Salmonid (the truth's)
        t = row["turn"]
        line += (
            f"; turn r {t['r_x']:.2f}/{t['r_y']:.2f} toward "
            f"{t['policy']['toward']:.2f} ({t['truth']['toward']:.2f}) aim r "
            f"{t['policy']['aim_r_x']:.2f} ({t['truth']['aim_r_x']:.2f})"
        )
    if "buttons" in row:  # presses a minute, the draws' (the truth's)
        line += "; per min " + " ".join(
            f"{n} {r['policy']['per_min']:.1f} ({r['truth']['per_min']:.1f})"
            for n, r in row["buttons"].items()
            if n in SHOWN_BUTTONS
        )
    return line


@dataclass
class LeadView:
    """A set read at one lead: its streams (one per range, and ``seeds``
    copies), the truth at their targets, the slots' conditions at the
    frames seen, and every button's truth (made when first needed)."""

    single: Streams
    seeded: Streams
    truth: dict
    truth_seeded: dict
    conditions: dict
    pressed: np.ndarray | None = None

    def parts(self) -> tuple:
        return (
            self.single,
            self.seeded,
            self.truth,
            self.truth_seeded,
            self.conditions,
        )


def lead_view(data: EventData, lead: int, seeds: int, kinds: list[str]) -> LeadView:
    """``data`` read at ``lead`` (see :class:`LeadView`): every policy is
    scored against the truth at its own targets, ``lead`` frames after the
    frames it saw."""
    single = set_streams(data, lead)
    seeded = set_streams(data, lead, seeds)
    return LeadView(
        single=single,
        seeded=seeded,
        truth=truths(data, single, lead),
        truth_seeded=truths(data, seeded, lead),
        conditions=slot_conditions(data, single, kinds, int(single.steps.max())),
    )


def calibrated_scales(
    args, path: Path, model, device, data: EventData | None = None
) -> dict[str, float]:
    """The hazard scales fitted on ``--calibrate``'s set (``data``, loaded
    when not given), once per checkpoint (kept in ``<out>/scales.json``)."""
    store = args.out / "scales.json"
    known = json.loads(store.read_text()) if store.is_file() else {}
    key = f"{path}@{args.calibrate}"
    if key not in known:
        if data is None:
            data = load_sets(args, [args.calibrate], device)[args.calibrate]
        known[key] = calibrate(model, data, model.config.lead)
        store.write_text(json.dumps(known, indent=1) + "\n")
        print(f"{path}: scales fitted on {args.calibrate}: {known[key]}", flush=True)
    return known[key]


def main() -> None:
    """Command line entry point."""
    parser = argparse.ArgumentParser(description="Score event and frame policies.")
    parser.add_argument("--features", type=Path, nargs="+", required=True)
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
    parser.add_argument(
        "--save",
        action="store_true",
        help="with --calibrate: fit the other buttons' odds too and keep both "
        "in each event checkpoint",
    )
    parser.add_argument("--cache", type=Path, nargs="+", default=[CACHE / "v4"])
    parser.add_argument("--scene", type=Path, default=CACHE / "scene")
    parser.add_argument("--corpus-dir", type=Path, default=CORPUS)
    parser.add_argument("--splits", type=Path, default=Path("splits.json"))
    parser.add_argument("--test-videos", nargs="*", default=["KD6OO2oZyxA"])
    parser.add_argument(
        "--val-videos",
        type=Path,
        help="a file of azu_val's videos (default: the encoder's held-out ones "
        "in the store's index)",
    )
    parser.add_argument(
        "--videos", type=Path, nargs="*", default=[], help="sessions to replay"
    )
    parser.add_argument(
        "--spatial",
        type=Path,
        nargs="+",
        help="the spatial packs the sets and replays carry (for policies that read it)",
    )
    parser.add_argument(
        "--skip-done",
        action="store_true",
        help="leave out the event policies out.json scored on every set already "
        "(a run that stopped goes on)",
    )
    parser.add_argument(
        "--ablate",
        nargs="*",
        choices=ABLATIONS[1:],
        help="these ablations only (instead of --ablations' every one)",
    )
    parser.add_argument(
        "--groups",
        type=Path,
        default=Path("runs/state-masks/groups.json"),
        help="the named groups the features were made with (for --videos)",
    )
    parser.add_argument(
        "--waves",
        type=Path,
        default=WAVES,
        help="every wave's weapon (agentzero.state.waves), which a policy with "
        "experts is routed by (read when it is there)",
    )
    parser.add_argument(
        "--only-weapon",
        choices=WEAPON_CLASSES,
        help="score on the waves of this weapon class alone (every set)",
    )
    args = parser.parse_args()
    if args.save and not args.calibrate:
        parser.error("--save needs --calibrate")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    args.out.mkdir(parents=True, exist_ok=True)
    result_path = args.out / "out.json"
    result = json.loads(result_path.read_text()) if result_path.is_file() else {}
    groups = json.loads((args.features[0] / "groups.json").read_text())["groups"]
    kinds = [group_kind(g["name"]) for g in groups]
    if args.skip_done:  # those scored on every set (and replay) already

        def scored(path: Path) -> bool:
            name = run_name(path)
            sets = all(name in result.get(s, {}) for s in args.sets)
            replays = result.get("replays", {})
            return sets and all(name in replays.get(v.name, {}) for v in args.videos)

        skipped = [p for p in args.events if scored(p)]
        args.events = [p for p in args.events if not scored(p)]
        if skipped:
            print(f"scored already: {', '.join(map(run_name, skipped))}", flush=True)
        if not args.events and not args.baselines:
            print(f"done; {result_path}", flush=True)
            return
    if args.save:  # the draws fitted on validation, into the checkpoints
        data = load_sets(args, [args.calibrate], device)[args.calibrate]
        for path in args.events:
            model = load_event_policy(path, device)
            model.hazard_scales = calibrated_scales(args, path, model, device, data)
            odds = calibrated_buttons(args, path, model, data)
            hold = None
            if model.joint_head is not None:
                hold = calibrated_joint(args, path, model, data)
            save_calibration(path, model.hazard_scales, odds, args.calibrate, hold)
            print(f"{path}: its fitted draws kept in the checkpoint", flush=True)
        del data
    if args.videos:  # first: quick, and their inputs are cached for other runs
        for session, rows in replay(args, device).items():
            result.setdefault("replays", {}).setdefault(session, {}).update(rows)
        result_path.write_text(json.dumps(result, indent=1) + "\n")
    sets = load_sets(args, args.sets, device)

    def keep(set_name: str, key: str, row: dict, began: float) -> None:
        result.setdefault(set_name, {})[key] = row
        result_path.write_text(json.dumps(result, indent=1) + "\n")
        took = time.time() - began
        print(f"{set_name} {key} ({took:.0f} s): {summary_line(row)}", flush=True)

    for set_name, data in sets.items():
        # the set read at each lead a policy is scored at (its own)
        views = {4: lead_view(data, 4, args.seeds, kinds)}
        single, seeded, truth, truth_seeded, conditions = views[4].parts()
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
            lead = model.config.lead
            if lead not in views:
                views[lead] = lead_view(data, lead, args.seeds, kinds)
            at = views[lead]
            single, seeded, truth, truth_seeded, conditions = at.parts()
            if args.ablate:
                ablations = ("full", *args.ablate)
            else:
                ablations = ABLATIONS if args.ablations else ("full",)
            for ablation in ablations:
                if ablation.startswith("objects") and model.slot_out is None:
                    continue
                if ablation == "state_moved" and model.state_proj is None:
                    continue
                if ablation.startswith("spatial") and model.spatial_net is None:
                    continue
                began = time.time()
                full = ablation == "full"
                taught = run_event_policy(
                    model, data, single, False, ablation, turns=True
                )
                h = taught["hazards"]
                scores = {name: h[..., k] for k, name in enumerate(HAZARDS)}
                free = run_event_policy(
                    model, data, seeded, True, ablation, buttons=full
                )
                if ablation == "full":  # the frames, for readings of one's own
                    extra = {"turn_policy": taught["turn"].astype(np.float16)}
                    if "aim" in taught:
                        extra["aim_policy"] = taught["aim"].astype(np.float16)
                    np.savez_compressed(
                        args.out / f"{set_name}-{run_name(path)}.npz",
                        teacher=h.astype(np.float16),
                        free_zr=free["zr"],
                        free_moving=free["moving"],
                        free_pushed=pushed_bins(free["stick"]),
                        **{f"truth_{k}": v for k, v in truth.items()},
                        **{f"cond_{k}": v for k, v in conditions.items()},
                        **extra,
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
                    "lead": lead,
                    "free": mean_scores(rows),
                    "teacher": teacher_scores(truth, scores, hazard=True),
                    "conditional": conds[0]
                    | {"policy": mean_scores([c["policy"] for c in conds])},
                }
                # the camera's turn, teacher forced (each ablation: does the
                # turn read what was taken away?)
                row["turn"] = turn_scores(
                    data,
                    single,
                    lead,
                    taught["turn"],
                    truth["mask"],
                    kinds,
                    taught.get("aim"),
                )
                if full:  # the standstill's cause and the movement's purpose
                    row["still"] = still_hazards(data, single, lead, h, truth, kinds)
                    u = targets_of(data, seeded, lead)
                    truth_stick = np.stack(
                        [
                            data.tracks[k].sticks[np.clip(u[b], 0, None), :2]
                            for b, k in enumerate(seeded.track)
                        ]
                    )
                    toward = move_toward(
                        data,
                        seeded,
                        lead,
                        kinds,
                        free["stick"],
                        free["moving"] & truth_seeded["mask"],
                        truth_stick,
                        truth_seeded["moving"] & truth_seeded["mask"],
                    )
                    cosine = np.nan_to_num(toward.pop("_cosine"), nan=0.0)
                    row["toward"] = toward  # the stick's side and way: side numbers
                    row["approach"] = approach_scores(
                        data,
                        seeded,
                        lead,
                        [g["name"] for g in groups],
                        free["moving"],
                        truth_seeded["moving"],
                        cosine,
                        truth_seeded["mask"],
                    )
                if full:  # the other buttons, drawn with the checkpoint's odds
                    if at.pressed is None:
                        at.pressed = held_buttons(args, data, seeded, lead)
                    thresholds = model.button_thresholds.cpu().numpy()
                    row["buttons"] = button_scores(
                        free["buttons"],
                        at.pressed,
                        truth_seeded["mask"],
                        thresholds,
                        model.button_odds,
                    )
                    # the main buttons' combinations, drawn each button alone
                    press, release = model.button_odds or sample_odds()
                    drawn = draw_buttons(free["buttons"], thresholds, press, release)
                    drawn[..., ZR] = free["zr"]
                    mask = truth_seeded["mask"]
                    truth_combo = main_combo(at.pressed)
                    row["combos"] = {
                        "factored": combo_scores(truth_combo, main_combo(drawn), mask)
                    }
                    if model.joint_head is not None:  # and drawn together
                        hold = model.joint_hold
                        if hold is None:
                            hold = calibrated_joint(args, path, model, data)
                        combos = draw_joint(free["joint"].astype(np.float32), hold)
                        held = drawn.copy()
                        index = [BUTTON_NAMES.index(n) for n in model.config.joint]
                        held[..., index] = bits_of(combos, len(index))
                        row["combos"]["joint"] = combo_scores(
                            truth_combo, main_combo(held), mask
                        )
                        rates = button_rates(held, mask)
                        true = button_rates(at.pressed, mask)
                        row["buttons_joint"] = {
                            name: {
                                "truth": {
                                    "per_min": float(true["per_min"][i]),
                                    "hold": float(true["hold"][i]),
                                },
                                "policy": {
                                    "per_min": float(rates["per_min"][i]),
                                    "hold": float(rates["hold"][i]),
                                },
                            }
                            for name, i in zip(model.config.joint, index)
                        }
                key = run_name(path) + ("" if ablation == "full" else f":{ablation}")
                keep(set_name, key, row, began)
    print(f"done; {result_path}", flush=True)


if __name__ == "__main__":
    main()
