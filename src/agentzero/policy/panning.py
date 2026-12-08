"""Where the crosshair ends up: an approximate closed loop by panning.

The standstill probe (:mod:`agentzero.policy.standstill`) reads one decision.
Live, the bot's turn moves its next picture, and its next decision reads
that. From a moment of rest, as the bot's (frame ``t`` still over the whole
window, every input held: the probe's ``held`` context), each step here
applies the policy's own turn to the picture and lets it decide again:

- the turn: the turn head's mean, which play sends as gyro (pixels a frame of
  a 640 x 360 picture, the IDM's units, :func:`~agentzero.idm.actions.turn`),
  applied ``lead`` frames after the frame it was decided on, as the policy
  predicts the input that far ahead;
- the picture: frame ``t`` shifted by the turns so far (:func:`pan_frames`:
  the content by the turn, the crosshair the other way; the edges
  replicated, the HUD's corners where they are), its token made by the
  policy's per-frame parts from the last ``HISTORY + 1`` panned frames, as
  live (a turn shows as motion; in bfloat16, within 0.9999 cosine of
  float32's);
- the objects: the slots' centres (:func:`pan_slots`, those off screen left
  out) and the spatial grid (:func:`pan_grid`) shifted alike; the encoder's
  state, HUD heads and the groups' shares stay frame ``t``'s.

The player does not move: this measures aiming only. Limits: a turn is a
shift (no 3D rotation, no parallax), the player stays where he is, the
targets stay where they are.

With ``--kills`` (the rewards labelling's ``kills.json``: each own Boss
Salmonid kill the detector saw, its class, its track's last box and time),
the loop also runs from the moments :data:`KILL_BEFORE_S` before each kill
(:func:`kill_moments`): the target is the boss that was killed next, its
last box mapped back into frame ``t``'s picture by the player's own turns
from ``t`` to the kill (the boss held where it was), kept where it is on
screen and off the crosshair (farther than :data:`NEAR_PX`). Read
(:func:`kill_readings`): the distance to it at :data:`MARKS`, the share on
it after 1, 2 and 3 s, and how fast the first second turns toward it
(``toward``, pixels a frame closer), for each policy beside the player's own
turns, holding still and turning at his speed in a random direction.
``--kills-only`` runs those moments alone.

At the probe's moments of rest with a target on screen (a golden egg, the
basket, a Salmonid), per policy (:func:`readings`): the crosshair's distance
to the nearest target's centre at :data:`MARKS` steps; the share ending on a
target (within its blob's radius or :data:`NEAR_PX` of its centre); and the
share ending on the target the player's own crosshair reached over the next
:data:`OWN_FRAMES` frames (2 s). Beside them: the player's crosshair (his
turns; his walking left out), holding still, and turning at his mean speed
in a random direction (:data:`DRAWS` directions a moment).

Usage::

    uv run python -m agentzero.policy.panning --events runs/policy/ev5/step18000.pt ...
        --features runs/events/features/v6 --spatial runs/events/spatial/full16
        --out runs/scores/panning [--sets azu_test val] [--limit 1200] [--steps 90]
"""

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from agentzero.corpus.store import read_segments
from agentzero.idm.actions import TURN, turn
from agentzero.idm.split import read_splits
from agentzero.policy.corpus import CACHE, CORPUS
from agentzero.policy.event_eval import load_sets
from agentzero.policy.event_train import EventData, model_inputs
from agentzero.policy.events import EventPolicy, load_event_policy
from agentzero.policy.model import HISTORY
from agentzero.policy.objects import EVERY, HUD
from agentzero.policy.spatial import SCALE, SCREEN
from agentzero.policy.standstill import (
    HELD,
    MOMENT_CONTEXT,
    moments,
    target_table,
    wmean,
)
from agentzero.policy.stillness import frame_reader

STEPS = 90
"""Frames (3 s) the loop runs."""

MARKS = (0, 15, 30, 60, 90)
"""Steps the readings are kept at."""

NEAR_PX = 40.0
"""A crosshair within this many pixels of a target's centre (or within its
blob's radius) is on it."""

OWN_FRAMES = 60
"""Frames (2 s) over which the target the player turned to is read."""

DRAWS = 8
"""Random directions a moment for the baseline that turns at the player's
mean speed."""

HALF = np.array([SCREEN[1] / 2, SCREEN[0] / 2], np.float32)
"""Pixels in half a screen (x, y) at 640 x 360."""

FPS = 30

KILL_BEFORE_S = 2.0
"""Seconds before an own boss kill its moment is taken (``--kills``)."""

KILL_MARKS = (30, 60, 90)
"""Steps at which being on the killed boss is read."""


def target_slots(
    data: EventData, m: dict, groups: list[str]
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Each moment's targets at frame ``t`` (the slots of a golden egg, the
    basket or a Salmonid, :func:`~agentzero.policy.standstill.target_table`):
    centres (float ``[N, S, 2]``, pixels right and down of the crosshair),
    radii (float ``[N, S]``, of a disc of the blob's area) and which slots
    hold one (bool ``[N, S]``)."""
    table = target_table(groups)
    out = []
    for k, t in zip(m["track"], m["seen"]):
        f = data.tracks[k].features
        group = f["slot_group"][t // EVERY].astype(np.int64)
        box = f["slot_box"][t // EVERY].astype(np.float32)
        valid = table[np.where(group >= 0, group, len(table) - 1)] > 0
        area = box[:, 2] ** 2 * SCREEN[0] * SCREEN[1]
        out.append((box[:, :2] * HALF, np.sqrt(area / math.pi), valid))
    return tuple(np.stack(x) for x in zip(*out))


def pan_frames(
    frames: torch.Tensor, shift: torch.Tensor, hud: torch.Tensor | None = None
) -> torch.Tensor:
    """uint8 ``[B, 3, H, W]``: the pictures with their content moved by
    ``shift`` (float ``[B, 2]``, pixels right and down; the crosshair goes
    the other way), the edges replicated, the pixels under ``hud`` (bool
    ``[H, W]``) as they were."""
    b, _, h, w = frames.shape
    theta = torch.zeros(b, 2, 3, device=frames.device)
    theta[:, 0, 0] = theta[:, 1, 1] = 1.0
    theta[:, 0, 2] = -2 * shift[:, 0] / w
    theta[:, 1, 2] = -2 * shift[:, 1] / h
    grid = F.affine_grid(theta, (b, 3, h, w), align_corners=False)
    out = F.grid_sample(frames.float(), grid, "bilinear", "border", align_corners=False)
    out = out.round_().clamp_(0, 255).byte()
    return out if hud is None else torch.where(hud, frames, out)


def pan_slots(
    group: torch.Tensor, box: torch.Tensor, shift: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """The slots (group ``[B, S]``, box ``[B, S, 5]``) with their centres and
    distances moved by ``shift`` (``[B, 2]`` pixels), those off screen left
    out (group -1, numbers 0)."""
    box = box.float().clone()
    half = torch.from_numpy(HALF).to(box.device)
    box[..., :2] += (shift / half)[:, None]
    box[..., 3] = torch.hypot(box[..., 0], box[..., 1])
    gone = (box[..., :2].abs() > 1).any(-1) | (group < 0)
    box[gone] = 0
    return torch.where(gone, torch.full_like(group, -1), group), box


def pan_grid(grid: torch.Tensor, shift: torch.Tensor) -> torch.Tensor:
    """float ``[B, rows, cols, channels]`` (unit variance, as
    :func:`~agentzero.policy.spatial.as_input` reads floats): the grid
    (int8 as the pack keeps it, or floats) moved by ``shift`` (``[B, 2]``
    pixels of the picture it covers), the edges replicated."""
    x = grid.float() / SCALE if grid.dtype == torch.int8 else grid.float()
    x = x.permute(0, 3, 1, 2)
    b = x.shape[0]
    shift = shift.to(x.device)
    theta = torch.zeros(b, 2, 3, device=x.device)
    theta[:, 0, 0] = theta[:, 1, 1] = 1.0
    theta[:, 0, 2] = -2 * shift[:, 0] / SCREEN[1]
    theta[:, 1, 2] = -2 * shift[:, 1] / SCREEN[0]
    sampled = F.grid_sample(
        x,
        F.affine_grid(theta, tuple(x.shape), align_corners=False),
        "bilinear",
        "border",
        align_corners=False,
    )
    return sampled.permute(0, 2, 3, 1)


def hud_pixels(height: int, width: int) -> torch.Tensor:
    """bool ``[height, width]``: the HUD's corners
    (:data:`~agentzero.policy.objects.HUD`) at a picture's size."""
    mask = torch.from_numpy(HUD).float()[None, None]
    return F.interpolate(mask, (height, width), mode="nearest")[0, 0] > 0.5


def decide(
    model: EventPolicy, tokens: torch.Tensor, window: dict, centers: torch.Tensor
) -> torch.Tensor:
    """float ``[B, 2]``: the turn head's mean (pixels a frame) at the last
    position of the windows ``tokens`` with inputs ``window``."""
    return decide_chunk(model, tokens, window, centers, 1)[:, 0]


def decide_chunk(
    model: EventPolicy,
    tokens: torch.Tensor,
    window: dict,
    centers: torch.Tensor,
    frames: int,
) -> torch.Tensor:
    """float ``[B, frames, 2]``: the turns of the target and the ``frames -
    1`` after it, from the last position of the windows: a per-frame
    chunk's turn heads' means, a maneuver policy's most likely prototype's
    turn, and for a policy without a chunk (or past its end) the last one
    held."""
    from agentzero.policy.chunks import TURN_UNIT
    from agentzero.policy.events import split_ahead

    with torch.autocast(tokens.device.type, torch.bfloat16):
        states = model.event_states(tokens, window)[:, -1:]
        grid = window.get("spatial")
        logits = model.read(states, grid=None if grid is None else grid[:, -1:])
    if "direct" in logits:  # the camera's motion of each frame
        from agentzero.policy.events import split_direct

        motion = split_direct(logits["direct"][:, 0].float())["camera"][:, :frames]
        turns = list(motion.unbind(1))
        turns += [turns[-1]] * max(0, frames - len(turns))
        return torch.stack(turns, 1)
    turns = [torch.softmax(logits["turn"][:, 0].float(), -1) @ centers]
    if "ahead" in logits:
        later = split_ahead(logits["ahead"][:, 0].float())["turn"]
        turns += list((torch.softmax(later, -1) @ centers).unbind(1))
    elif "maneuver" in logits:
        c = model.config
        k = logits["maneuver"][:, 0].float().argmax(-1)
        chosen = (
            model.maneuver_prototypes[k].float().repeat_interleave(c.maneuver_bin, 1)
        )
        turns += list((chosen[:, 1:, 8:10] * TURN_UNIT).unbind(1))
    turns = turns[:frames] + [turns[-1]] * max(0, frames - len(turns))
    return torch.stack(turns, 1)


@torch.no_grad()
def pan(
    model: EventPolicy,
    data: EventData,
    m: dict,
    pictures: torch.Tensor,
    steps: int = STEPS,
    batch: int = 32,
    every: int = 1,
) -> tuple[np.ndarray, np.ndarray]:
    """The loop (see the module docs) from each moment's frame ``t``
    (``pictures``, uint8 ``[N, 3, H, W]`` at the policy's size): the
    picture's shift after each step (float ``[N, steps + 1, 2]``, pixels;
    the crosshair at minus it in frame ``t``'s picture) and the turn decided
    at each (``[N, steps + 1, 2]``, pixels a frame). ``every`` > 1: the
    policy decides every ``every`` frames only, as live play when a step
    takes that long, the frames in between taking its chunk's later frames
    in turn (:func:`decide_chunk`; a policy without a chunk holds its
    turn)."""
    device = data.device
    c = model.config
    hud = hud_pixels(c.height, c.width).to(device)
    centers = torch.from_numpy(TURN.centers()).float().to(device)
    n = len(m["seen"])
    shifts = np.zeros((n, steps + 1, 2), np.float32)
    turns = np.zeros((n, steps + 1, 2), np.float32)
    windows = np.stack([m["track"], m["seen"] - c.context + 1], 1)
    for a in range(0, n, batch):
        part = slice(a, min(n, a + batch))
        inputs = model_inputs(data.batch(windows[part], c.context, c.lead))
        held = {k: v[:, -1] for k, v in inputs.items() if k in HELD}  # frame t's
        if "spatial" in held:  # as floats, which shift by fractions of a cell
            held["spatial"] = pan_grid(
                held["spatial"], torch.zeros(len(held["spatial"]), 2)
            )
        window = {k: v for k, v in inputs.items() if k not in held}
        for k, v in held.items():  # frame t's over the whole window
            window[k] = v[:, None].expand(-1, c.context, *v.shape[1:]).clone()
        first = pictures[part].to(device)
        recent = [first] * (HISTORY + 1)
        with torch.autocast(device.type, torch.bfloat16):  # every token alike
            token = model.tokens(torch.stack(recent, 1), HISTORY)[:, -1]
        tokens = token[:, None].expand(-1, c.context, -1).clone()
        shift = torch.zeros(len(first), 2, device=device)
        decided = []

        plan = None
        if every > 1:  # the first decision's chunk for the frames until the next
            plan = decide_chunk(model, tokens, window, centers, every)
            decided.append(plan[:, 0])
        else:
            decided.append(decide(model, tokens, window, centers))
        for j in range(1, steps + 1):
            if j >= c.lead:  # the turn decided lead frames before lands now
                shift = shift + decided[j - c.lead]
            frame = pan_frames(first, shift, hud)
            recent = [*recent[1:], frame]
            with torch.autocast(device.type, torch.bfloat16):
                token = model.tokens(torch.stack(recent, 1), HISTORY)[:, -1]
            new = {"tokens": token}
            if "slot_group" in held:
                new["slot_group"], new["slot_box"] = pan_slots(
                    held["slot_group"], held["slot_box"], shift
                )
            if "spatial" in held:
                new["spatial"] = pan_grid(held["spatial"], shift)
            tokens = torch.cat([tokens[:, 1:], token[:, None].to(tokens.dtype)], 1)
            for k, v in new.items():
                if k != "tokens":
                    x = window[k]
                    window[k] = torch.cat([x[:, 1:], v[:, None].to(x.dtype)], 1)
            if plan is None:
                decided.append(decide(model, tokens, window, centers))
            elif j % every == 0:
                plan = decide_chunk(model, tokens, window, centers, every)
                decided.append(plan[:, 0])
            else:
                decided.append(plan[:, j % every])
            shifts[part, j] = shift.cpu().numpy()
        turns[part] = torch.stack(decided, 1).cpu().numpy()
    return shifts, turns


def player_shifts(data: EventData, m: dict, steps: int = STEPS) -> np.ndarray:
    """float ``[N, steps + 1, 2]``: the picture's shift over the player's own
    next frames (his camera turn, :func:`~agentzero.idm.actions.turn`), NaN
    where unknown or past his track."""
    out = np.full((len(m["seen"]), steps + 1, 2), np.nan, np.float32)
    for i, (k, t) in enumerate(zip(m["track"], m["seen"])):
        tr = data.tracks[k]
        if t + steps >= len(tr.gyro):
            continue
        turns = turn(
            tr.gyro[t + 1 : t + steps + 1].astype(np.float64),
            tr.sticks[t + 1 : t + steps + 1].astype(np.float64),
            tr.turn_coef.astype(np.float64),
        )
        out[i, 1:] = np.cumsum(turns, 0)
        out[i, 0] = 0
    return out


def own_targets(
    shift: np.ndarray, centres: np.ndarray, radii: np.ndarray, valid: np.ndarray
) -> np.ndarray:
    """int ``[N]``: the target the player's crosshair is on after
    :data:`OWN_FRAMES` frames (his shifts ``[N, steps + 1, 2]``), -1 where on
    none."""
    cross = -shift[:, OWN_FRAMES]
    d = np.linalg.norm(centres - cross[:, None], axis=-1)
    d = np.where(valid, d, np.inf)
    nearest = np.argmin(d, 1)
    rows = np.arange(len(d))
    on = d[rows, nearest] <= np.maximum(radii[rows, nearest], NEAR_PX)
    return np.where(on & np.isfinite(d[rows, nearest]), nearest, -1)


def readings(
    shift: np.ndarray,
    centres: np.ndarray,
    radii: np.ndarray,
    valid: np.ndarray,
    weight: np.ndarray,
    own: np.ndarray,
) -> dict:
    """A trajectory's readings (``shift`` ``[N, steps + 1, 2]``, the picture's
    shift after each step): ``distance`` to the nearest target's centre at
    each of :data:`MARKS` (pixels), ``on`` a target and ``on_own`` (the one
    the player's crosshair reached, ``own``) after 60 and 90 frames, and
    ``speed``, the mean turn (pixels a frame)."""
    cross = -shift  # the crosshair in frame t's picture
    d = np.linalg.norm(centres[:, None] - cross[:, :, None], axis=-1)
    d = np.where(valid[:, None], d, np.inf)
    reach = d <= np.maximum(radii, NEAR_PX)[:, None]
    known = np.isfinite(shift).all((1, 2))
    nearest = d.min(-1)
    steps = shift.shape[1] - 1
    out = {
        "distance": {
            str(k): wmean(nearest[:, k], weight, known) for k in MARKS if k <= steps
        },
        "on": {},
        "on_own": {},
        "speed": wmean(
            np.linalg.norm(np.diff(shift, axis=1), axis=-1).mean(1), weight, known
        ),
        "moments": int(known.sum()),
    }
    rows = np.arange(len(d))
    for k in (60, 90):
        if k > steps:
            continue
        out["on"][str(k)] = wmean(reach[:, k].any(-1).astype(float), weight, known)
        mine = own >= 0
        hit = reach[rows, k, np.maximum(own, 0)].astype(float)
        out["on_own"][str(k)] = wmean(hit, weight, known & mine)
    out["own_moments"] = int((known & (own >= 0)).sum())
    return out


def kill_moments(
    data: EventData,
    kills: dict,
    jobs: dict,
    context: int,
    lead: int,
    steps: int = STEPS,
    before_s: float = KILL_BEFORE_S,
) -> dict:
    """The moments ``before_s`` before each own boss kill of the tracks
    (``kills``: ``kills.json``'s lists by job, each kill's ``class``, ``t_s``,
    the time of its track's last box in the video, and that ``box``, x0, y0,
    x1, y1 as shares of the screen): ``track`` and ``seen`` (frame ``t``),
    ``weight`` (1), ``target`` (float ``[N, 2]``, the boss's centre in frame
    ``t``'s picture, pixels right and down of the crosshair: its last box's
    centre less the player's own turns from ``t`` to it), ``radius`` (of a
    disc of the box's area) and ``boss``; only kills in a wave whose moment
    has ``context`` frames before it and ``steps + lead`` after, the boss on
    screen there and off the crosshair."""
    out = {k: [] for k in ("track", "seen", "weight", "target", "radius", "boss")}
    for k, tr in enumerate(data.tracks):
        job = jobs.get(tr.name)
        if job is None:
            continue
        first, end = tr.ranges[0][0], len(tr.count)
        coef = tr.turn_coef.astype(np.float64)
        if not np.isfinite(coef).all():
            continue
        for kill in kills.get(tr.name, []):
            f = round((kill["t_s"] - job["start_s"]) * FPS)
            t = f - round(before_s * FPS)
            if t - context + 1 < first or t + steps + lead >= end or f >= end:
                continue
            if not (tr.count[t] and tr.count[f]):
                continue
            turns = turn(
                tr.gyro[t + 1 : f + 1].astype(np.float64),
                tr.sticks[t + 1 : f + 1].astype(np.float64),
                coef,
            )
            x0, y0, x1, y1 = kill["box"]
            seen_at_kill = np.array(
                [((x0 + x1) / 2 - 0.5) * SCREEN[1], ((y0 + y1) / 2 - 0.5) * SCREEN[0]]
            )
            target = seen_at_kill - turns.sum(0)
            if (np.abs(target) > HALF).any() or np.linalg.norm(target) <= NEAR_PX:
                continue
            area = max(x1 - x0, 0) * max(y1 - y0, 0) * SCREEN[0] * SCREEN[1]
            out["track"].append(k)
            out["seen"].append(t)
            out["weight"].append(1.0)
            out["target"].append(target)
            out["radius"].append(math.sqrt(area / math.pi))
            out["boss"].append(kill["class"])
    return {
        "track": np.array(out["track"], np.int64),
        "seen": np.array(out["seen"], np.int64),
        "weight": np.array(out["weight"], np.float32),
        "target": np.array(out["target"], np.float32).reshape(-1, 2),
        "radius": np.array(out["radius"], np.float32),
        "boss": np.array(out["boss"]),
    }


def kill_readings(shift: np.ndarray, target: np.ndarray, radius: np.ndarray) -> dict:
    """A trajectory's readings against the killed boss (``shift`` ``[N, steps
    + 1, 2]``; ``target`` ``[N, 2]`` and ``radius`` ``[N]``, :func:`kill_moments`):
    the mean ``distance`` to its centre at :data:`MARKS` (pixels), the share
    ``on`` it (within its radius or :data:`NEAR_PX`) after :data:`KILL_MARKS`
    steps, and ``toward``, pixels a frame closer over the first second."""
    cross = -shift
    d = np.linalg.norm(target[:, None] - cross, axis=-1)
    known = np.isfinite(d).all(1)
    reach = d <= np.maximum(radius, NEAR_PX)[:, None]
    steps = shift.shape[1] - 1
    one = min(FPS, steps)
    out = {
        "distance": {
            str(k): float(d[known, k].mean()) if known.any() else float("nan")
            for k in MARKS
            if k <= steps
        },
        "on": {
            str(k): float(reach[known, k].mean()) if known.any() else float("nan")
            for k in KILL_MARKS
            if k <= steps
        },
        "toward": float(((d[:, 0] - d[:, one]) / one)[known].mean())
        if known.any()
        else float("nan"),
        "moments": int(known.sum()),
    }
    return out


def random_shifts(speed: float, n: int, steps: int, rng) -> np.ndarray:
    """float ``[DRAWS, n, steps + 1, 2]``: turning at ``speed`` pixels a frame
    in a random direction from the start."""
    angle = rng.uniform(0, 2 * np.pi, (DRAWS, n))
    way = np.stack([np.cos(angle), np.sin(angle)], -1)
    return way[:, :, None] * speed * np.arange(steps + 1)[None, None, :, None]


def fmt(x) -> str:
    return "  -  " if x is None or not np.isfinite(x) else f"{x:5.2f}"


def table(rows: dict, set_name: str) -> list[str]:
    """A set's table: a line per trajectory."""
    head = " ".join(f"{'d' + k:>5s}" for k in map(str, MARKS))
    lines = [
        (
            f"{set_name}: the crosshair after a still moment, panned (distance to "
            "the nearest target, px; on a target and on the one the player "
            "reached, after 60 and 90 frames; mean turn px/f)"
        ),
        f"{'':26s} {head}  on60  on90 own60 own90 speed",
    ]
    for name, r in rows.items():
        if name.startswith("_"):
            continue
        d = " ".join(f"{r['distance'].get(str(k), np.nan):5.0f}" for k in MARKS)
        lines.append(
            f"{name:26s} {d} {fmt(r['on'].get('60'))} {fmt(r['on'].get('90'))} "
            f"{fmt(r['on_own'].get('60'))} {fmt(r['on_own'].get('90'))} "
            f"{fmt(r['speed'])}"
        )
    return lines


def kill_loop(args, data, kills, jobs, context, lead, set_name, result) -> None:
    """The loop from the moments before each own boss kill (:func:`kill_moments`)
    for each policy of ``args.events``, its readings against the boss killed
    (:func:`kill_readings`) into ``result[set_name]["kill"]``, beside the
    player's own turns, holding still and a random direction at his speed."""
    m = kill_moments(data, kills, jobs, context, lead, args.steps, args.kill_before)
    rows = result.setdefault(set_name, {}).setdefault("kill", {})
    if not len(m["seen"]):
        print(f"{set_name}: no kill moments", flush=True)
        return
    player = player_shifts(data, m, args.steps)
    target, radius = m["target"], m["radius"]
    rows["player"] = kill_readings(player, target, radius)
    rows["still"] = kill_readings(np.zeros_like(player), target, radius)
    speed = float(np.nanmean(np.linalg.norm(np.diff(player, axis=1), axis=-1)))
    draws = random_shifts(speed, len(target), args.steps, np.random.default_rng(1))
    each = [kill_readings(s, target, radius) for s in draws]
    rows["random"] = {
        "distance": {
            k: float(np.mean([e["distance"][k] for e in each]))
            for k in each[0]["distance"]
        },
        "on": {k: float(np.mean([e["on"][k] for e in each])) for k in each[0]["on"]},
        "toward": float(np.mean([e["toward"] for e in each])),
        "moments": each[0]["moments"],
    }
    bosses = dict(zip(*np.unique(m["boss"], return_counts=True)))
    print(
        f"{set_name}: {len(target)} moments {args.kill_before:g} s before an own boss "
        f"kill, the boss on screen {np.linalg.norm(target, axis=-1).mean():.0f} px from "
        f"the crosshair ({', '.join(f'{b} {n}' for b, n in sorted(bosses.items()))}); "
        f"the player on it after 1/2 s "
        f"{rows['player']['on'].get('30', np.nan):.2f}/{rows['player']['on'].get('60', np.nan):.2f}",
        flush=True,
    )
    pictures = None
    for path in args.events:
        began = time.time()
        model = load_event_policy(path, data.device)
        name = path.parent.name + ("" if path.stem == "best" else f"@{path.stem}")
        name += f"@every-{args.every}" if args.every > 1 else ""
        if model.spatial_net is not None and data.spatial_rows is None:
            print(f"{set_name}: no grid for {name}; left out (--spatial)")
            continue
        if pictures is None:  # frame t of each moment, at the policies' size
            parts = []
            for k in np.unique(m["track"]):
                reader = frame_reader(
                    data, data.tracks[k].name, model.config.height, model.config.width
                )
                parts.append(reader(m["seen"][m["track"] == k]))
            pictures = torch.cat(parts)
            order = np.concatenate(
                [np.flatnonzero(m["track"] == k) for k in np.unique(m["track"])]
            )
            m = {k: v[order] for k, v in m.items()}  # the pictures' order
            target, radius = m["target"], m["radius"]
        shifts, _ = pan(model, data, m, pictures, args.steps, args.batch, args.every)
        rows[name] = kill_readings(shifts, target, radius)
        np.savez_compressed(
            args.out / f"{set_name}-kill-{name}.npz",
            shift=shifts.astype(np.float16),
            track=m["track"],
            seen=m["seen"],
            target=target,
        )
        r = rows[name]
        print(
            f"{set_name} kill {name} ({time.time() - began:.0f} s): distance "
            + "/".join(f"{r['distance'][k]:.0f}" for k in r["distance"])
            + " px; on the boss after 1/2/3 s "
            + "/".join(f"{r['on'][k]:.2f}" for k in r["on"])
            + f"; toward {r['toward']:+.2f} px/f",
            flush=True,
        )


def main() -> None:
    """Command line entry point."""
    parser = argparse.ArgumentParser(description="The crosshair, panned.")
    parser.add_argument("--events", type=Path, nargs="+", required=True)
    parser.add_argument("--features", type=Path, nargs="+", required=True)
    parser.add_argument("--cache", type=Path, nargs="+", default=[CACHE / "v4"])
    parser.add_argument("--spatial", type=Path, nargs="+")
    parser.add_argument("--splits", type=Path, default=Path("splits.json"))
    parser.add_argument("--corpus-dir", type=Path, default=CORPUS)
    parser.add_argument("--sets", nargs="+", default=["azu_test", "val"])
    parser.add_argument("--test-videos", nargs="*", default=["KD6OO2oZyxA"])
    parser.add_argument("--val-videos", type=Path)
    parser.add_argument(
        "--per-cell", type=int, default=250, help="the standstill probe's moments"
    )
    parser.add_argument(
        "--limit", type=int, default=1200, help="moments a set at most (at random)"
    )
    parser.add_argument("--steps", type=int, default=STEPS)
    parser.add_argument("--batch", type=int, default=16, help="moments at once")
    parser.add_argument(
        "--kills",
        type=Path,
        help="the rewards labelling's kills.json: also from the moments before each "
        "own boss kill, on the boss killed",
    )
    parser.add_argument("--kill-before", type=float, default=KILL_BEFORE_S)
    parser.add_argument(
        "--every",
        type=int,
        default=1,
        help="decide every K frames only, the frames between taking the chunk's "
        "later frames (live play when a step takes K frames; the rows get @every-K)",
    )
    parser.add_argument(
        "--kills-only", action="store_true", help="the kill moments alone"
    )
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    args.out.mkdir(parents=True, exist_ok=True)
    result_path = args.out / "out.json"
    result = json.loads(result_path.read_text()) if result_path.is_file() else {}
    groups = json.loads((args.features[0] / "groups.json").read_text())["groups"]
    names = [g["name"] for g in groups]
    root = Path(read_splits(args.splits)["root"])
    jobs = {
        f"{j['id']}/job-{j['job']:02d}": j
        for j in read_segments(args.corpus_dir / "segments.jsonl")
    }
    configs = [load_event_policy(p, "cpu").config for p in args.events]
    lead = configs[0].lead
    context = max(MOMENT_CONTEXT, *(c.context for c in configs))
    sets = load_sets(args, args.sets, torch.device("cpu"))
    kills = json.loads(args.kills.read_text()) if args.kills else None
    for set_name, data in sets.items():
        data.root, data.corpus, data.jobs = root, args.corpus_dir, jobs
        data.device = device
        if kills is not None:
            kill_loop(args, data, kills, jobs, context, lead, set_name, result)
            result_path.write_text(json.dumps(result, indent=1) + "\n")
        if args.kills_only:
            continue
        m = moments(data, names, lead, context, args.per_cell)
        centres, radii, valid = target_slots(data, m, names)
        keep = (m["motion"] <= 1) & valid.any(1)  # at rest, a target on screen
        player = player_shifts(data, m, max(args.steps, OWN_FRAMES))
        keep &= np.isfinite(player).all((1, 2))
        chosen = np.flatnonzero(keep)
        if len(chosen) > args.limit:
            rng = np.random.default_rng(0)
            chosen = np.sort(rng.choice(chosen, args.limit, replace=False))
        m = {k: v[chosen] for k, v in m.items() if len(v) == len(keep)}
        centres, radii, valid = centres[chosen], radii[chosen], valid[chosen]
        player, weight = player[chosen], m["weight"]
        own = own_targets(player, centres, radii, valid)
        player = player[:, : args.steps + 1]  # the loop's frames
        rows = result.setdefault(set_name, {})
        rows["player"] = readings(player, centres, radii, valid, weight, own)
        rows["still"] = readings(
            np.zeros_like(player), centres, radii, valid, weight, own
        )
        speed = rows["player"]["speed"]
        draws = random_shifts(speed, len(chosen), args.steps, np.random.default_rng(1))
        each = [readings(s, centres, radii, valid, weight, own) for s in draws]
        rows["random"] = {
            "distance": {
                k: float(np.mean([e["distance"][k] for e in each]))
                for k in each[0]["distance"]
            },
            "on": {
                k: float(np.mean([e["on"][k] for e in each])) for k in each[0]["on"]
            },
            "on_own": {
                k: float(np.mean([e["on_own"][k] for e in each]))
                for k in each[0]["on_own"]
            },
            "speed": speed,
            "moments": each[0]["moments"],
        }
        print(
            f"{set_name}: {len(chosen)} moments at rest with a target on screen; the "
            f"player's crosshair on a target after 2 s at {rows['player']['on'].get('60', np.nan):.2f}, "
            f"{rows['player']['own_moments']} moments on one",
            flush=True,
        )
        reader = None
        pictures = None
        for path in args.events:
            began = time.time()
            model = load_event_policy(path, device)
            name = path.parent.name + ("" if path.stem == "best" else f"@{path.stem}")
            name += f"@every-{args.every}" if args.every > 1 else ""
            if model.spatial_net is not None and data.spatial_rows is None:
                print(f"{set_name}: no grid for {name}; left out (--spatial)")
                continue
            if pictures is None:  # frame t of each moment, at the policies' size
                parts = []
                for k in np.unique(m["track"]):
                    reader = frame_reader(
                        data,
                        data.tracks[k].name,
                        model.config.height,
                        model.config.width,
                    )
                    parts.append(reader(m["seen"][m["track"] == k]))
                pictures = torch.cat(parts)
            shifts, turns = pan(
                model, data, m, pictures, args.steps, args.batch, args.every
            )
            rows[name] = readings(shifts, centres, radii, valid, weight, own)
            np.savez_compressed(
                args.out / f"{set_name}-{name}.npz",
                shift=shifts.astype(np.float16),
                turn=turns.astype(np.float16),
                track=m["track"],
                seen=m["seen"],
            )
            result_path.write_text(json.dumps(result, indent=1) + "\n")
            r = rows[name]
            print(
                f"{set_name} {name} ({time.time() - began:.0f} s): distance "
                + "/".join(f"{r['distance'][k]:.0f}" for k in r["distance"])
                + f" px; on a target after 60/90 {r['on'].get('60', np.nan):.2f}/{r['on'].get('90', np.nan):.2f}"
                f", on the player's {r['on_own'].get('60', np.nan):.2f}; speed {r['speed']:.2f} px/f",
                flush=True,
            )
        lines = table(rows, set_name)
        print("\n".join(lines), flush=True)
        (args.out / f"{set_name}.txt").write_text("\n".join(lines) + "\n")
        result_path.write_text(json.dumps(result, indent=1) + "\n")
    print(f"done; {result_path}", flush=True)


if __name__ == "__main__":
    main()
