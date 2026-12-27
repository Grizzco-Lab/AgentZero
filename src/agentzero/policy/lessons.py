"""Lessons in seeing, from the game's own memory (ev13 from 25 December).

A policy that learns from players' inputs alone does not learn to see. After
200 hours of them ev13's trunk told water from ground, and an enemy from
nothing, no better than ImageNet's does as it comes; a new head on that eye
chose no better than its own plans; and a small network that is *told* where
everything is keeps out of the water and turns to the enemies much as the
player does, from half an hour of that player's games. What a player does next says too
little about what the picture holds.

The emulator's games are filmed with the game's state beside them
(:mod:`agentzero.rl`), which says it all. So beside the players' films a step
reads some of those (:class:`Lessons`), whoever played them, and learns from
them what is there, not what the one who played did:

- **What is at a place of the picture**, off the trunk's map there
  (:class:`~agentzero.policy.around.PlacesHead`): water or ground, a lesser
  Salmonid, a boss, an egg, the basket.
- **What is round the player** (:mod:`agentzero.policy.around`), :data:`WAYS` ways
  from where the camera looks: how near the water is, the enemies, the eggs, the
  basket, what is behind the player too (most of the water one walks into is not on
  the screen: it was, some seconds ago). Each picture draws a map of what it shows,
  and those of the last eight seconds are laid over one another; what they say is
  added to the state the plans are read from: the policy is told what its eye saw.
- **Which of its plans lead into the water** (:func:`wet_ahead`) it then says
  itself, by what it says is round the player: play weighs them by it
  (:attr:`~agentzero.policy.pixels.PixelLive.shun`), and each lesson measures
  how far into the water its choice goes with and without
  (:func:`into_water`). That is a measure and not a loss: as one it taught the
  plans within 500 steps to curl up on the spot (the stick turning 52 degrees a
  frame, a player's 4.5), which keeps out of the water too and needs no eye.

**The hands** (``--hands``, ``--hands-weight``): what to do next is graded too,
as what the players of the recordings did, over the same windows and single
pictures: what to do with an enemy behind, an empty tank or the water near,
which good players' recordings hold little of and the policy's own games are
full of. ``coach``: some of the games were played by a bot that plays from the
game's memory, and it is what that did (:func:`hands_of`). ``drill``: what a few
rules would have done from each moment of any of the games
(:mod:`agentzero.rl.drill`, :func:`drilled`), whoever played it.

A game's truth is one file (:func:`truth_of`, ``python -m
agentzero.policy.lessons make``) of a row every third frame of its film, the
policy's own ten a second, and its teacher's inputs of every frame; the films
stay where they are.
"""

import argparse
import copy
import json
import math
import shutil
from collections import deque
from collections.abc import Iterable
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, replace
from itertools import pairwise
from pathlib import Path
from zlib import crc32

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

from agentzero.data.controller import BUTTON_NAMES
from agentzero.policy import pixels
from agentzero.policy.around import (
    ASKED,
    ASPECT,
    BASKET,
    BASKET_NEAR,
    CLOSE_AT,
    KINDS,
    MARK,
    MARKS,
    MOVE_SCALE,
    NEAR,
    POSE,
    POSE_SCALE,
    SAID,
    SHUT,
    SPREAD,
    TAN_HALF_FOV,
    TIDES,
    WAS,
    WATER_AT,
    WAYS,
    aside,
    facing,
    in_picture,
    parts_of,
    places_round,
    split,
    standing,
    unplaced,
    wider,
)
from agentzero.policy.pixels import (
    EVERY,
    Clip,
    ClipReader,
    clip_windows,
    cut_context,
    mirror_,
    rgb_frames,
    tint_,
)
from agentzero.policy.stage import heart_loss, stage_loss
from agentzero.policy.totals import (
    RUN_CAP,
    TOTAL_BUTTONS,
    TOTAL_INDEX,
    held_runs,
    on_device,
    totals_loss,
)

SHORE_STEP, SHORE_FAR = 0.5, 12.0
"""How finely, and how far, each way is walked to find where its water begins."""

LESSERS = 3
"""The first kinds of Salmonid are the lesser ones, the next the Snatcher, which
harms nobody, then the bosses (``gameplay_data.tables``' ``salmonid_kinds``)."""

MOST_FOES, MOST_EGGS = 12, 6

FIGURES = {
    0: ((0.7, 0.8, 0.8, 1), (1.8, 0.8, 0.8, 1)),
    1: ((1.0, 1.3, 1.1, 1), (2.6, 1.4, 1.1, 1), (3.9, 1.2, 0.9, 1)),
    2: ((0.7, 0.6, 0.7, 1),),
    3: ((1.2, 1.0, 1.3, 0),),
    4: ((1.0, 1.3, 1.1, 1), (3.0, 1.9, 1.4, 1), (5.0, 1.8, 1.2, 1), (7.0, 1.8, 1.5, 0)),
    5: ((0.4, 1.2, 1.2, 1), (2.4, 3.4, 2.8, 0)),
    6: ((1.5, 1.9, 1.6, 1),),
    7: ((1.3, 1.3, 1.4, 1), (3.4, 1.5, 1.4, 1)),
    8: ((1.0, 1.2, 1.2, 1), (3.0, 1.5, 1.3, 1), (6.4, 1.6, 2.8, 0), (10, 1.6, 1.5, 0)),
    9: ((0.4, 0.9, 0.6, 1), (0.4, 3.2, 1.2, 0), (3.5, 2.2, 3.0, 0)),
    10: ((1.0, 1.4, 1.1, 1), (2.6, 1.6, 1.3, 1), (4.2, 1.0, 0.8, 0)),
    11: ((1.5, 0.8, 1.6, 1), (4.5, 0.8, 1.6, 1), (7.5, 0.8, 1.6, 1), (10.5, 1.5, 2, 0)),
    12: ((0.3, 1.1, 0.5, 1), (4.0, 2.2, 4.5, 0)),
    13: ((1.4, 2.0, 1.5, 1), (3.4, 2.0, 1.4, 1), (5.0, 1.2, 0.9, 1)),
    14: ((0.2, 3.2, 0.7, 1), (0.2, 4.6, 2.8, 0)),
}
"""What each kind of Salmonid looks like: ellipses, each its middle's height above the
Salmonid's place, half its width and half its height in the game's units, and whether
it is always there (a Steelhead's bomb, a Stinger's upper pots and a leaping
Flipper-Flopper are not). Measured on pictures cut out to one scale."""

UNKNOWN = ((2.0, 2.5, 3.0, 0),)
"""Any other's."""

WIDE = np.array(
    [max(w for _, w, _, on in f if on or k == 3) for k, f in FIGURES.items()]
)
"""Half as wide as each kind of Salmonid is, in the game's units."""

EEL, EEL_BODY = 11, (0.0, 0.95, 0.75, 1)
"""The state's attacks that are points of a Steel Eel's body, each the middle of one of
its showers, and what is there."""

MOST_SPOTS = 48
"""Ellipses kept of a picture, those of the nearest Salmonids first."""

SPOT_FAR = 40.0
"""How far off a Salmonid is too small to be asked for."""

FIGURE_BOX = (0.12, -0.1, 0.65)
"""Where the player's own figure hides the ground: its half width, top and
bottom, of the picture's from -1 to 1."""


WAVE_FRAMES = 6000
"""What a wave's timer reads until it begins (the game's 60 a second)."""

COUNTDOWN = 816
"""Frames from where the harness hands a game over, the player on the ground,
to its first wave's beginning."""

TEACHER = "teacher"
"""What the harness's log calls a command of its teacher's (``mode``)."""

AHEAD = 60
"""The frames of a chunk: how far on a teacher's inputs are graded."""

INPUT_LAG = 3
"""Presents (60 a second) from a command to the state that shows it: the
gyro's rate goes best with the camera's turn that much later, in ten games of
the teacher's alike."""

DELAYS = range(-8, 3)
"""From which present to which, counted from the one written beside it, the state may
be that a film's picture shows (:func:`agreement`)."""

TELLING = 40
"""Pictures that tell a film's delay; one with fewer takes its run's."""

JUMP = 60.0
"""Degrees a frame that no camera turns: it was put elsewhere."""

TIDE_TURNS = (650, 150)
"""The frames before a wave begins between which its tide comes in."""

SOON = 180
"""How many frames ahead the maps look at the water: they call water what will be under
three seconds from now. A high tide comes in over the end of a countdown, and with a
map of what was wet by then four of ten games were lost on a beach that was still dry."""


# The truth of a game


def _between(a, b, f: float):
    """The state at the present ``f`` between two rows: the nearer one, its camera and
    its player where they were then."""
    t = (f - a.f) / max(b.f - a.f, 1)
    near = a if t < 0.5 else b
    if not 0 < t < 1 or b.f - a.f > 6:
        return near
    turn = a.rotation + t * (b.rotation - a.rotation)
    turn = turn / np.linalg.norm(turn, axis=1, keepdims=True)
    eye = a.camera_position + t * (b.camera_position - a.camera_position)
    stood = a.player.position + t * (b.player.position - a.player.position)
    me = copy.replace(near.player, position=stood)
    players = [me, *near.players[1:]]
    return copy.replace(near, rotation=turn, camera_position=eye, players=players)


def agreement(video: Path, shown: np.ndarray, rows: list) -> tuple[np.ndarray, int]:
    """How well a film's pictures fit the game's state at each of :data:`DELAYS`
    presents from those written beside them (-1 to 1), and how many of them told:
    each is foretold from the one before it by the camera's turn between the two (what
    is far moves by nothing else), wherever that turn changes from picture to picture.

    The state's rows run ahead of the pictures: the game has already played on when a
    picture is presented. At -3 the pictures of a game agree at 0.46, at 0 at 0.10. The
    truth was taken at 0 until 26 December, and a camera turning at 400 degrees a
    second had everything up to 30 degrees from where the picture shows it."""
    none = np.zeros(len(DELAYS)), 0
    rows = [r for r in rows if r.in_job and r.player is not None and r.camera_ok]
    shown = shown.astype(np.int64)
    if len(rows) < 2 or len(shown) < 90:
        return none
    of, turns = np.array([r.f for r in rows]), np.stack([r.rotation for r in rows])
    cameras = []
    for delay in DELAYS:
        f = shown + delay
        k = np.searchsorted(of, f).clip(1, len(of) - 1)
        t = ((f - of[k - 1]) / (of[k] - of[k - 1])).clip(0, 1)[:, None, None]
        cameras.append(turns[k - 1] * (1 - t) + turns[k] * t)
    cameras = np.stack(cameras).astype(np.float32)  # [delays, pictures, 3, 3]
    same = np.einsum("dnij,dnij->dn", cameras[:, 1:], cameras[:, :-1])
    turned = np.degrees(np.arccos(((same - 1) / 2).clip(-1, 1)))
    known = (shown[1:] + DELAYS[0] > of[0]) & (shown[1:] + DELAYS[-1] < of[-1])
    tell = known & (np.ptp(turned, 0) > 1.2) & (turned.max(0) < 14)
    count = np.cumsum(np.concatenate([[0], tell]))
    most = min(450, len(tell))  # the quarter of a minute with the most of them
    first = int((count[most:] - count[:-most]).argmax()) if len(tell) > most else 0
    use = np.flatnonzero(tell[first : first + most]) + 1
    if len(use) < 5:
        return none
    use = use[np.linspace(0, len(use) - 1, min(len(use), 240)).astype(int)]
    height, width = 180, 320
    planes, got = pixels.decode(video, first / 30, most + 1, 1, (height, width))
    use = use[use < got]

    def picture(at):  # its details, the light evened out
        out = torch.from_numpy(planes[at, :1].astype(np.float32))
        return out - F.avg_pool2d(F.pad(out, (10,) * 4, mode="replicate"), 21, 1)

    y, x = torch.meshgrid(  # above the player, between the game's own signs
        torch.arange(30, 86, 2), torch.arange(76, 246, 2), indexing="ij"
    )
    half = rows[0].tan_half_fov * rows[0].aspect, rows[0].tan_half_fov
    right, up = (2 * x + 1) / width - 1, 1 - (2 * y + 1) / height
    ways = torch.stack([right * half[0], up * half[1], -torch.ones(x.shape)], -1)
    now, before, out = picture(use)[:, 0, y, x], picture(use - 1), []
    for turn in cameras[:, first : first + most + 1]:
        back = torch.from_numpy(np.einsum("nij,nkj->nik", turn[use - 1], turn[use]))
        was = torch.einsum("nij,yxj->nyxi", back, ways)
        far = (-was[..., 2:]).clamp(min=0.05)
        at = was[..., :2] / far / torch.tensor([half[0], -half[1]], dtype=torch.float32)
        a = F.grid_sample(before, at, align_corners=False)[:, 0]
        seen = (at.abs() < 0.97).all(-1)
        a, b = a * seen, now * seen
        size = (a.square().sum((1, 2)) * b.square().sum((1, 2))).sqrt()
        out.append(float(((a * b).sum((1, 2)) / size.clamp(min=1)).mean()))
    return np.array(out), len(use)


def waters(rows: list) -> np.ndarray:
    """How high the water stands at each of a game's state rows, NaN where that
    is not known. A row has its wave's tide from the start of the countdown to
    it, but the water moves during the countdown: a high tide floods a beach
    that people still walk on. How it comes in was fitted to where 280 of the
    harness's players went under before their first wave (their feet end 2.6
    below the surface): evenly over :data:`TIDE_TURNS`. No other change of the
    water was measured, so rows while it lasts are not known."""
    from agentzero.rl.rows import SPAWNING_GROUNDS, WATER_LINES

    f, wave, timer = (
        np.array([getattr(r, k) for r in rows], np.int64)
        for k in ("f", "wave", "timer_frames")
    )
    line = np.array([r.water_line for r in rows], float)
    stage = WATER_LINES.get(rows[0].stage, WATER_LINES[SPAWNING_GROUNDS])
    on = (timer > 0) & (timer < WAVE_FRAMES)
    out = np.where(on, line, np.nan)
    for w in np.unique(wave[timer == WAVE_FRAMES]):
        count = (timer == WAVE_FRAMES) & (wave == w)
        begun, last = f[on & (wave == w)], line[wave == w - 1]
        begins = begun[0] if len(begun) else f[count][0] + COUNTDOWN
        old = stage[1] if w == 0 else last[-1] if len(last) else np.nan
        first, done = TIDE_TURNS
        come = np.clip((f - begins + first) / (first - done), 0, 1)
        if (old, line[count][0]) == stage[1:]:
            level = old + come * (line - old)
        else:
            level = np.where(come == 0, old, np.where(come == 1, line, np.nan))
            level = np.where(line == old, line, level)
        landed = (w > 0) | (f >= begins - COUNTDOWN - 10)  # flown in until then
        out = np.where(count & landed, level, out)
    for w in np.unique(wave[on]):  # the end of a wave, its water still there
        over = (timer == 0) & (wave == w) & (f > f[on & (wave == w)][-1])
        out = np.where(over, line, out)
    return out


def to_come(rows: list, level: np.ndarray) -> np.ndarray:
    """The highest the water of a game's rows (:func:`waters`) stands from each of them
    to :data:`SOON` frames on."""
    f = np.array([r.f for r in rows])
    high = np.where(np.isfinite(level), level, -np.inf)
    last = np.searchsorted(f, f + SOON, "right")
    high = [high[i:j].max() for i, j in enumerate(last)]
    return np.where(np.isfinite(level), high, np.nan)


def _row(r, water: float, coming: float, terrain) -> dict[str, np.ndarray] | None:
    """A state row's truth, a row of :func:`truth_of`'s, the water standing at
    ``water`` and soon at ``coming`` (None: the player is dead or in the water)."""
    from agentzero.rl.drill import free
    from agentzero.rl.reward import is_dead
    from agentzero.rl.terrain import camera_yaw

    me = r.player.position
    if r.player.hp <= 0 or is_dead(r) or me[1] < water - 0.2:
        return None
    yaw = camera_yaw(r.rotation)
    half = np.array((r.tan_half_fov * r.aspect, r.tan_half_fov))

    def seen(p, up=0.0):
        p = p + np.array((0, up, 0))
        v = (p - r.camera_position) @ r.rotation.T
        ahead = -v[..., 2]
        xy = np.stack([v[..., 0], -v[..., 1]], -1)
        xy = xy / np.maximum(ahead, 0.3)[..., None] / half
        xy[ahead <= 0.3] = 9
        look = (np.abs(xy) < 1).all(-1)
        look[look] = terrain.hides(r.camera_position, p[look])
        xy[look] = 9  # behind the stage
        return xy.clip(-9, 9)

    def figures(found):
        """``[MOST_SPOTS, 6]``: the ellipses (:data:`FIGURES`) in the picture."""
        out = np.full((MOST_SPOTS, 6), np.nan)
        some = [
            (s.position, *e, s.kind, i)
            for i, s in enumerate(found)
            for e in FIGURES.get(s.kind, UNKNOWN)
        ]
        some += [
            (a.position, *EEL_BODY, 7, -1) for a in r.attacks or () if a.kind == EEL
        ]
        if not some:
            return out
        place, up, wide, high, sure, kind, whose = (
            np.array(v, float) for v in zip(*some)
        )
        p = place + up[:, None] * (0, 1, 0)
        v = (p - r.camera_position) @ r.rotation.T
        ahead = -v[:, 2]
        size = (
            1 / np.maximum(ahead, 0.3) / r.tan_half_fov
        )  # a unit's, of half the height
        x, y = v[:, 0] * size, -v[:, 1] * size
        inside = (np.abs(x) - 1.3 * wide * size < r.aspect) & (
            np.abs(y) - 1.3 * high * size < 1
        )
        k = np.flatnonzero((ahead > 0.3) & inside)[:MOST_SPOTS]
        off = np.hypot(*(place - me)[k][:, [0, 2]].T)
        shown = (sure[k] > 0) & (off < SPOT_FAR) & (p[k, 1] > water)
        shown[shown] = ~terrain.hides(r.camera_position, p[k][shown])
        side, top, bottom = FIGURE_BOX  # behind the player's own figure
        own = (np.abs(x[k] / r.aspect) < side) & (y[k] > top) & (y[k] < bottom)
        shown &= ~own | (ahead[k] < np.linalg.norm(me - r.camera_position))
        what = np.where(kind[k] < LESSERS, 2, 3)
        what = np.where(shown & (kind[k] != LESSERS), what, -2)
        out[: len(k)] = np.stack(
            [
                x[k] / r.aspect,
                y[k],
                wide[k] * size[k],
                high[k] * size[k],
                what,
                whose[k],
            ],
            1,
        )
        return out

    def way(p):
        d = p - me
        a = np.degrees(yaw - np.arctan2(d[..., 0], d[..., 2]))
        return (a + 180) % 360 - 180, np.hypot(d[..., 0], d[..., 2])

    def nearest(things, most):
        found = sorted(things, key=lambda s: np.linalg.norm(s.position - me))[:most]
        return found, np.array([s.position for s in found], float).reshape(-1, 3)

    ways = yaw - np.radians(np.arange(WAYS) * 360.0 / WAYS)[:, None]

    def ground_at(far):
        x, z = me[0] + np.sin(ways) * far, me[2] + np.cos(ways) * far
        return x, z, terrain.ground(x, z, me[1])

    steps = np.arange(SHORE_STEP, SHORE_FAR + SHORE_STEP / 2, SHORE_STEP)
    sea = ~(ground_at(steps)[2] >= coming)
    shore = np.where(sea.any(1), steps[sea.argmax(1)] - SHORE_STEP / 2, 2 * SHORE_FAR)
    each = np.concatenate([np.sin(ways), np.cos(ways)], 1)
    room = free(terrain, me[None], np.array([coming]), each, CLOSE_AT[-1] + 1)[0]
    x, z, ground = ground_at(np.array(WATER_AT))
    under = ~(ground >= water)
    y = np.where(under, water, ground)
    foes = np.full((MOST_FOES, 5), np.nan)
    alive = [s for s in r.salmonids or () if any(h > 0 for h in s.hp)]
    found, p = nearest(alive, len(alive))
    spots = figures(found)
    found, p = found[:MOST_FOES], p[:MOST_FOES]
    foes[: len(p)] = np.stack([*way(p), [s.kind for s in found], *seen(p, 0.8).T], 1)
    eggs = np.full((MOST_EGGS, 4), np.nan)
    _, p = nearest(r.eggs or (), MOST_EGGS)
    eggs[: len(p)] = np.stack([*way(p), *seen(p, 0.3).T], 1)
    basket = np.full(4, np.nan)
    if r.basket is not None:
        p = np.asarray(r.basket, float)
        basket[:] = (*way(p), *seen(p[None], 1.0)[0])
    turned = np.array((np.sin(yaw), np.cos(yaw)))
    off = np.asarray(r.camera_position, float) - me
    pitch = math.degrees(math.asin(np.clip(-r.rotation[2][1], -1, 1)))
    return {
        "pose": np.array((pitch, -off[[0, 2]] @ turned, off[1])),
        "stood": np.array((*me, yaw)),
        "wet": ~(ground >= coming),
        "under": under,
        "shore": shore,
        "room": room,
        "told": r.attacks is not None,
        "places": seen(np.stack([x, y, z], -1).astype(float)),
        "foes": foes,
        "spots": spots,
        "eggs": eggs,
        "basket": basket,
    }


def truth_of(rows: list, frames: np.ndarray, terrain) -> dict[str, np.ndarray] | None:
    """A game's truth, a row for every third frame of its film from the third
    on, from its state's rows (:func:`agentzero.rl.jobs.read_rows`), the present
    whose state each picture shows (``frames``) and the stage's height map: ``alive``
    (the player in the job, and the row known, its water too: :func:`waters`),
    what is water by now or soon (``wet``: :data:`WAYS` ways at :data:`WATER_AT`, packed
    bits; :func:`to_come`) and what is now (``under``), where those places are in the
    picture (``places``), how far off the water soon begins each way (``shore``; none:
    twice :data:`SHORE_FAR`), how far one can go each way (``room``:
    :func:`agentzero.rl.drill.free`), whether the recorder ``told`` what is in the air, the
    camera's ``pose``
    (:data:`~agentzero.policy.around.POSE`),
    where the player ``stood`` and the camera looked (their place and its yaw,
    radians), the nearest Salmonids (``foes``: way in degrees, distance,
    kind, place), what the picture shows of all of them (``spots``:
    :class:`Truth`'s), the eggs (``eggs``) and the basket (``basket``: way, distance,
    place). Places run from -1 to 1, to the right and down; past 1: not in the
    picture, or behind the stage. None: the game never began."""
    rows = [
        r
        for r in rows
        if r.in_job
        and r.player is not None
        and r.camera_ok
        and r.water_line is not None
    ]
    if not rows:
        return None
    of = np.array([r.f for r in rows])
    shown = frames[2::EVERY].astype(np.int64)
    n, back = len(shown), np.searchsorted(of, shown).clip(0, len(of) - 1)
    before = (back - 1).clip(0)
    at = np.where(np.abs(of[before] - shown) < np.abs(of[back] - shown), before, back)
    level = waters(rows)
    level, coming = level[at], to_come(rows, level)[at]
    alive = (np.abs(of[at] - shown) <= 2) & np.isfinite(level)
    wet = {k: np.zeros((n, WAYS, len(WATER_AT)), bool) for k in ("wet", "under")}
    out = {
        "shore": np.full((n, WAYS), 2 * SHORE_FAR, np.float16),
        "room": np.zeros((n, WAYS), np.float16),
        "told": np.zeros(n, bool),
        "places": np.full((n, WAYS, len(WATER_AT), 2), 9, np.float16),
        "foes": np.full((n, MOST_FOES, 5), np.nan, np.float16),
        "spots": np.full((n, MOST_SPOTS, 6), np.nan, np.float16),
        "eggs": np.full((n, MOST_EGGS, 4), np.nan, np.float16),
        "basket": np.full((n, 4), np.nan, np.float16),
        "pose": np.full((n, len(POSE)), np.nan, np.float16),
        "stood": np.full((n, 4), np.nan, np.float32),
    }
    for i in np.flatnonzero(alive):
        k = max(back[i], 1)
        row = _between(rows[k - 1], rows[k], shown[i]) if len(rows) > 1 else rows[0]
        row = _row(row, level[i], coming[i], terrain)
        alive[i] = row is not None
        for k, v in (row or {}).items():
            (wet if k in wet else out)[k][i] = v
    wet = {k: np.packbits(v.reshape(n, -1), 1) for k, v in wet.items()}
    return {"alive": alive} | wet | out


def hands_of(
    actions: list[dict], rows: list, frames: np.ndarray
) -> dict[str, np.ndarray]:
    """What a game's teacher did, as the recordings' labels say what a player
    did, for each frame of the film: the ``buttons`` held (packed bits), the
    left ``sticks`` (raw) and the ``turn`` since the frame before (the camera's
    own, in the labels' pixels; NaN: it jumped); ``played``: the inputs are the
    teacher's and its player is alive. From the harness's log of commands, the
    game's state and the game's frame each picture shows."""
    from agentzero.rl.reward import is_dead
    from agentzero.rl.terrain import camera_yaw

    shown = frames.astype(np.int64)
    at = np.array([a["f"] for a in actions])
    held = np.array([[n in a["buttons"] for n in BUTTON_NAMES] for a in actions], bool)
    theirs = np.array([a["mode"] == TEACHER for a in actions])
    first, last = (
        np.searchsorted(at, shown - INPUT_LAG - k, "right") for k in (EVERY - 1, 0)
    )
    now = (last - 1).clip(0)
    count = np.concatenate([np.zeros((1, held.shape[1]), int), np.cumsum(held, 0)])
    buttons = (count[last] - count[np.minimum(first, now)]) > 0
    sent = (last > 0) & (shown - INPUT_LAG - at[now] <= 2 * EVERY)
    rows = [r for r in rows if r.in_job and r.player is not None and r.camera_ok]
    of = np.array([r.f for r in rows])
    ahead = np.array([-r.rotation[2] for r in rows])
    yaw = np.degrees(np.unwrap([camera_yaw(r.rotation) for r in rows]))
    pitch = np.degrees(np.arcsin(ahead[:, 1].clip(-1, 1)))
    turned = np.stack([np.interp(shown, of, v) for v in (yaw, pitch)], 1)
    turned = np.diff(turned, axis=0, prepend=turned[:1])
    turned[np.abs(turned).max(1) > JUMP] = np.nan
    row = np.searchsorted(of, shown).clip(0, len(of) - 1)
    alive = np.array([r.player.hp > 0 and not is_dead(r) for r in rows])
    known = np.abs(of[row] - shown) <= 2
    return {
        "played": theirs[now] & sent & known & alive[row],
        "buttons": np.packbits(buttons, 1),
        "sticks": np.array([a["left_stick"] for a in actions], np.uint16)[now],
        "turn": (turned * PIXELS_A_DEGREE).astype(np.float16),
    }


@dataclass
class Truth:
    """Some rows of games' truth as the heads are graded by it, and where a
    teacher played, its inputs of the row's frame and the :data:`AHEAD` after it."""

    alive: torch.Tensor
    """bool ``[N]``."""
    said: torch.Tensor
    """float ``[N, WAYS, SAID]``: what is round the player (:data:`SAID`), a
    thing spread over the ways beside its own; NaN: not known."""
    shore: torch.Tensor
    """float ``[N, WAYS]``: how far off the water begins each way."""
    xy: torch.Tensor
    """float ``[N, P, 2]``: places of the picture."""
    kind: torch.Tensor
    """long ``[N, P]``: what is there (0 ground, then :data:`KINDS`), -1 for a
    place not in the picture."""
    played: torch.Tensor
    """bool ``[N, 1 + AHEAD]``: the frame's inputs are a teacher's."""
    buttons: torch.Tensor
    """bool ``[N, 1 + AHEAD, buttons]``."""
    run: torch.Tensor
    """uint8 ``[N, 1 + AHEAD, 8]``: how long each of the totals' has been held."""
    sticks: torch.Tensor
    """float ``[N, 1 + AHEAD, 2]``: the left stick, raw."""
    turn: torch.Tensor
    """float ``[N, 1 + AHEAD, 2]``: the camera's turn in the labels' pixels."""
    pose: torch.Tensor
    """float ``[N, 3]``: the camera's pose (:data:`~agentzero.policy.around.POSE`),
    NaN where it is not known."""
    moved: torch.Tensor
    """float ``[N, 3]``: the step since the row before
    (:data:`~agentzero.policy.around.MOVE_SCALE`), NaN where it is not known."""
    spots: torch.Tensor
    """float ``[N, MOST_SPOTS, 6]``: what the picture shows of the Salmonids, ellipses:
    the middle's place, half the width and half the height (of the picture's half
    height), what it is (2 a lesser, 3 a boss; -2: something may be there that need not
    be told, a Snatcher, what the stage hides or what is not always there; -1: nothing)
    and whose (the how-manieth nearest Salmonid's)."""
    mark: torch.Tensor
    """float ``[N, 4]``: the Salmonid in the picture to aim at (:func:`marked`)."""
    danger: torch.Tensor
    """float ``[N, WAYS + 1]``: how dangerous it is to go each way and, the last, to stay
    (:func:`agentzero.rl.drill.dangers`), NaN where it is not known."""
    faced: torch.Tensor
    """float ``[N, 4]``: the Salmonid the rules face (:func:`faced`)."""
    camera: torch.Tensor
    """float ``[N, 9]``: where in the stage the picture was taken (:func:`camera_at`), NaN
    where it is not known."""
    mirrored: torch.Tensor
    """bool ``[N]``: seen in a mirror, which shows no stage there is."""

    def take(self, rows) -> Truth:
        return Truth(*(getattr(self, k)[rows] for k in self.__dataclass_fields__))

    def to(self, device) -> Truth:
        parts = (getattr(self, k) for k in self.__dataclass_fields__)
        return Truth(*(v.to(device, non_blocking=True) for v in parts))

    def mirror_(self) -> None:
        """The same games seen in a mirror, in place."""
        back = (-torch.arange(WAYS, device=self.shore.device)) % WAYS
        self.said, self.shore = self.said[:, back], self.shore[:, back]
        other = self.xy.new_tensor([-1.0, 1.0])
        self.xy, self.turn = self.xy * other, self.turn * other
        self.spots = self.spots * self.spots.new_tensor([-1.0, 1.0, 1.0, 1.0, 1.0, 1.0])
        self.moved = self.moved * self.moved.new_tensor([-1.0, -1.0, 1.0])
        self.mark = self.mark * self.mark.new_tensor([-1.0, 1.0, 1.0, 1.0])
        self.faced = self.faced * self.faced.new_tensor([-1.0, 1.0, 1.0, 1.0])
        self.danger = torch.cat([self.danger[:, back], self.danger[:, WAYS:]], 1)
        self.camera = torch.full_like(self.camera, torch.nan)
        self.mirrored = ~self.mirrored
        middle = on_device("rest", self.sticks.device)[0]
        self.sticks = self.sticks.clone()
        self.sticks[..., 0] = 2 * middle - self.sticks[..., 0]

    def labels(self, frames: int = AHEAD) -> dict[str, torch.Tensor]:
        """The teacher's next ``frames`` as
        :func:`~agentzero.policy.totals.totals_loss` reads a player's, each row
        a window of its own."""
        one = torch.ones_like(self.played[:, :1])
        ahead = {
            "valid": self.played,
            "buttons": self.buttons,
            "held": self.buttons[..., TOTAL_INDEX],
            "run": self.run,
            "sticks": self.sticks,
            "turn": self.turn,
        }
        strips = {f"ahead_{k}": v[:, : 1 + frames] for k, v in ahead.items()}
        return {"mask": one, "ahead_from": one[0]} | strips

    @staticmethod
    def together(parts: list[Truth]) -> Truth:
        fields = Truth.__dataclass_fields__
        return Truth(*(torch.cat([getattr(p, k) for p in parts]) for k in fields))


def steps_of(truth: dict[str, np.ndarray], rows: np.ndarray) -> np.ndarray:
    """``[N, 3]``: what happened between the row before each of a game's and it: the
    camera's turn to the right (radians), the player's step to the right and ahead of
    where it now looks; NaN where either is not known."""
    stood = truth["stood"]
    now = stood[rows]
    before = np.where(rows[:, None] > 0, stood[rows - 1], np.nan)
    turn = (before[:, 3] - now[:, 3] + np.pi) % (2 * np.pi) - np.pi
    (x, _, z), sin, cos = (now - before)[:, :3].T, np.sin(now[:, 3]), np.cos(now[:, 3])
    return np.stack([turn, z * sin - x * cos, x * sin + z * cos], 1)


def shut_of(truth: dict[str, np.ndarray], rows: np.ndarray) -> np.ndarray:
    """float32 ``[N, WAYS, CLOSE_AT]``: whether each way is shut by then (1), at rows of a
    game's truth."""
    from agentzero.rl.drill import SHORE

    room = truth["room"][rows].astype(np.float32)[..., None]
    return (room + SHORE < np.float32(CLOSE_AT)).astype(np.float32)


def falls_of(truth: dict[str, np.ndarray], rows: np.ndarray) -> np.ndarray:
    """float32 ``[N, WAYS, CLOSE_AT]``: whether what is in the air comes down there (1),
    one who stands there being hurt by it (:class:`agentzero.rl.drill.Falls`), at rows of a
    game's truth; NaN where the recorder did not tell."""
    if DRILL + "falls" not in truth:
        return np.full((len(rows), WAYS, len(CLOSE_AT)), np.nan, np.float32)
    x, _, z, yaw = truth["stood"][rows].astype(np.float32).T
    falls = truth[DRILL + "falls"][2 + EVERY * rows].astype(np.float32)
    ways = yaw[:, None] - np.arange(WAYS) * np.float32(2 * np.pi / WAYS)
    far = np.float32(CLOSE_AT)
    x = x[:, None, None] + np.sin(ways)[..., None] * far
    z = z[:, None, None] + np.cos(ways)[..., None] * far
    fx, fz, reach = falls[:, :, None, None].transpose(4, 0, 1, 2, 3)
    with np.errstate(invalid="ignore"):
        there = (np.hypot(fx - x[:, None], fz - z[:, None]) < reach).any(1)
    return np.where(truth["told"][rows, None, None], there, np.nan).astype(np.float32)


def targets_of(truth: dict[str, np.ndarray], rows: np.ndarray, terrain=None) -> Truth:
    """The rows (past the game's end: not alive) of a game's truth
    (:func:`truth_of`) as :class:`Truth`."""
    n = len(truth["alive"])
    alive = truth["alive"][rows.clip(0, n - 1)] & (rows >= 0) & (rows < n)
    rows = rows.clip(0, n - 1)
    count = len(rows)
    wet, under = (np.unpackbits(truth[k][rows], 1) for k in ("wet", "under"))
    wet = wet.reshape(count, WAYS, len(WATER_AT)).astype(np.float32)
    foes, eggs, basket = (
        truth[k][rows].astype(np.float32) for k in ("foes", "eggs", "basket")
    )
    ways = np.arange(WAYS) * 360.0 / WAYS
    rings = len(NEAR) - 1
    things = np.zeros((count, WAYS, 3 * rings + 2), np.float32)

    def spread(way, there, half=0.0):  # [..., WAYS]
        off = np.abs((np.nan_to_num(way)[..., None] - ways + 180) % 360 - 180)
        off = (off - np.nan_to_num(half)[..., None]).clip(0)
        return np.exp(-0.5 * (off / SPREAD) ** 2) * there[..., None]

    def put(way, distance, there, first, half=0.0):
        near = spread(way, there, half)
        for k in range(rings):
            within = (distance >= NEAR[k]) & (distance < NEAR[k + 1])
            things[:, :, first + k] = (near * within[..., None]).max(1)

    kind = np.nan_to_num(foes[..., 2], nan=-1)
    lesser, boss = (kind >= 0) & (kind < LESSERS), kind > LESSERS
    egg = np.isfinite(eggs[..., 0])
    # one close by is not at one way only: its body takes up all that it takes up
    wide = WIDE[kind.astype(int).clip(0, len(WIDE) - 1)]
    half = np.degrees(np.arctan2(wide, foes[..., 1]))
    with np.errstate(invalid="ignore"):
        put(foes[..., 0], foes[..., 1], lesser, 0, half)
        put(foes[..., 0], foes[..., 1], boss, rings, half)
        put(eggs[..., 0], eggs[..., 1], egg, 2 * rings)
        near = basket[:, 1] < BASKET_NEAR
    where = spread(basket[:, 0], np.isfinite(basket[:, 0]))
    things[:, :, -2] = where * near[:, None]
    things[:, :, -1] = where * ~near[:, None]
    close = np.concatenate([shut_of(truth, rows), falls_of(truth, rows)], -1)
    ground = truth["places"][rows].astype(np.float32).reshape(count, -1, 2)
    xy = np.concatenate(
        [ground, foes[..., 3:5], eggs[..., 2:4], basket[:, None, 2:]], 1
    )
    what = [
        under.astype(np.int64),
        np.where(lesser, 2, np.where(boss, 3, -1)),
        np.where(egg, 4, -1),
        np.where(np.isfinite(basket[:, :1]), 5, -1),
    ]
    what = np.concatenate(what, 1).astype(np.int64)
    xy = np.nan_to_num(xy, nan=9.0)
    half, top, bottom = FIGURE_BOX
    hidden = (np.abs(xy[..., 0]) < half) & (xy[..., 1] > top) & (xy[..., 1] < bottom)
    what[~(np.abs(xy) < 0.97).all(-1) | (hidden & (what < 2)) | ~alive[:, None]] = -1
    pose = np.where(alive[:, None], truth["pose"][rows], np.nan).astype(np.float32)
    spots = truth["spots"][rows].astype(np.float32)
    spots[..., 4] = np.where(alive[:, None], np.nan_to_num(spots[..., 4], nan=-1), -1)
    return Truth(
        torch.from_numpy(alive),
        torch.from_numpy(np.concatenate([wet, things, close], -1)),
        torch.from_numpy(truth["shore"][rows].astype(np.float32)),
        torch.from_numpy(xy),
        torch.from_numpy(what),
        *(
            next_inputs(truth, rows, alive)
            if terrain is None
            else drilled(truth, rows, alive, terrain)
        ),
        torch.from_numpy(pose),
        torch.from_numpy(
            np.where(alive[:, None], steps_of(truth, rows), np.nan).astype(np.float32)
        ),
        torch.from_numpy(np.nan_to_num(spots)),
        torch.from_numpy(marked(truth, rows, alive)),
        torch.from_numpy(endangered(truth, rows, alive, terrain)),
        torch.from_numpy(faced(truth, rows, alive)),
        torch.from_numpy(camera_at(truth, rows, alive)),
        torch.zeros(count, dtype=torch.bool),
    )


TERRAIN, STAGE = "terrain.npz", "stage.npz"
"""The stage's height map in a folder of lessons, and what a camera sees of it with its
tides (:class:`~agentzero.policy.stage.Blocks`)."""


def next_inputs(truth: dict, rows: np.ndarray, alive: np.ndarray) -> list:
    """:class:`Truth`'s fields of what a teacher did at the rows' frames and
    after, from its game's (:func:`hands_of`; none in it: nothing played)."""
    strip = (len(rows), 1 + AHEAD)
    if "played" not in truth:
        shapes = ((), (len(BUTTON_NAMES),), (len(TOTAL_BUTTONS),), (2,), (2,))
        kinds = (torch.bool, torch.bool, torch.uint8, torch.float32, torch.float32)
        return [torch.zeros(*strip, *s, dtype=k) for s, k in zip(shapes, kinds)]
    count = len(truth["played"])
    at = 2 + EVERY * rows[:, None] + np.arange(1 + AHEAD)
    inside, at = at < count, at.clip(0, count - 1)
    played = truth["played"][at] & inside & alive[:, None]
    buttons = np.unpackbits(truth["buttons"][at], -1, count=len(BUTTON_NAMES)) > 0
    sticks, turn = (truth[k][at].astype(np.float32) for k in ("sticks", "turn"))
    parts = (played, buttons, truth["run"][at], sticks, turn)
    return [torch.from_numpy(v) for v in parts]


DRILLED = {"zr": "fires", "zl": "dives", "a": "puts", "r": "throws"}
"""The buttons the rules of :mod:`agentzero.rl.drill` speak of, and what they
call holding them."""

DRILL = "drill_"
"""What a game's file calls the arrays of :func:`agentzero.rl.drill.film_of`."""


def endangered(truth: dict, rows: np.ndarray, alive: np.ndarray, terrain) -> np.ndarray:
    """:attr:`Truth.danger` at a game's rows; without its ``terrain`` nothing is known."""
    from agentzero.rl.drill import dangers

    out = np.full((len(rows), WAYS + 1), np.nan, np.float32)
    film = {k[len(DRILL) :]: v for k, v in truth.items() if k.startswith(DRILL)}
    if terrain is not None and film:
        at = 2 + EVERY * rows
        known = alive & (rows >= 0) & (at < len(film["fit"]))
        out[known] = dangers(film, at[known], terrain)
    return out


def marked(truth: dict, rows: np.ndarray, alive: np.ndarray) -> np.ndarray:
    """float ``[N, 4]``: of the Salmonids in the rows' pictures the one that the rules of
    :mod:`agentzero.rl.drill` would face, the nearest worth a shot: where on the screen to
    aim at it (-1 to 1, right and down), how far off the player it stands and whether
    there is one (1; 0: none; -1: not known). Which of those behind the camera is nearer
    the picture cannot say: the map does."""
    from agentzero.rl.drill import SEES, WATCH

    out = np.tile(np.float32([0, 0, 1, -1]), (len(rows), 1))
    film = {k[len(DRILL) :]: v for k, v in truth.items() if k.startswith(DRILL)}
    if "aims" not in film:
        return out
    at = 2 + EVERY * rows
    known = alive & (rows >= 0) & (at < len(film["fit"]))
    at = at.clip(0, len(film["fit"]) - 1)
    known &= film["fit"][at]
    yaw, pitch = film["view"][at].astype(float).T
    sin, cos, up, flat = np.sin(yaw), np.cos(yaw), np.sin(pitch), np.cos(pitch)
    axes = np.array(  # the camera's: right, up, ahead
        [
            [-cos, 0 * yaw, sin],
            [-sin * up, flat, -cos * up],
            [sin * flat, up, cos * flat],
        ]
    )
    feet = film["feet"][at][:, None].astype(float)
    off = film["aims"][at] - feet
    x, y, z = np.einsum("akn,nmk->anm", axes, off)
    right, high, behind = film["back"][at].astype(float).T[..., None]
    z = z + behind
    there = film["open"][at] & (z > 0.5)
    z = np.where(there, z, 1.0)
    x = (x - right) / z / TAN_HALF_FOV / ASPECT
    y = -(y - high) / z / TAN_HALF_FOV
    far = np.linalg.norm(film["foes"][at] - feet, axis=-1)
    there &= (np.abs(x) < 1) & (np.abs(y) < 1) & (far < SEES)
    cost = np.where(there, far + np.where(film["shot"][at], 0.0, WATCH), np.inf)
    pick = cost.argmin(1)
    here = known & np.isfinite(cost.min(1))
    each = np.arange(len(rows))
    far = np.hypot(off[each, pick, 0], off[each, pick, 2])
    some = np.stack([x[each, pick], y[each, pick], far, np.ones(len(rows))], 1)
    out[known, 3] = 0
    out[here] = some[here]
    return out


def camera_at(truth: dict, rows: np.ndarray, alive: np.ndarray) -> np.ndarray:
    """float ``[N, 9]``: the player's feet, x, y and z, the camera's yaw and how far it looks
    up (radians), where it is from the feet, to its right, above and behind, and the water's
    level, at the rows; NaN where they are not known."""
    out = np.full((len(rows), 9), np.nan, np.float32)
    if DRILL + "back" in truth:
        fit, at = truth[DRILL + "fit"], 2 + EVERY * rows
        ok = alive & (rows >= 0) & (at < len(fit))
        at = at[ok]
        parts = [truth[DRILL + k][at] for k in ("feet", "view", "back")]
        parts.append(truth[DRILL + "level"][at, None])
        out[ok] = np.where(fit[at, None], np.concatenate(parts, 1), np.nan)
    return out


def faced(truth: dict, rows: np.ndarray, alive: np.ndarray) -> np.ndarray:
    """float ``[N, 4]``: of the Salmonids a player can know of at the rows, in the picture
    or not, the one that the rules of :mod:`agentzero.rl.drill` face: how far the camera has
    to turn to it, to the right and up (radians), how far off the player it stands and
    whether there is one (1; 0: none; -1: not known)."""
    from agentzero.rl.drill import Moment, towards, wrap

    out = np.tile(np.float32([0, 0, 1, -1]), (len(rows), 1))
    film = {k[len(DRILL) :]: v for k, v in truth.items() if k.startswith(DRILL)}
    if "aims" not in film:
        return out
    at = 2 + EVERY * rows
    ok = alive & (rows >= 0) & (at < len(film["fit"]))
    film = {k: v[at.clip(0, len(film["fit"]) - 1)] for k, v in film.items()}
    known = film["known"]
    m = Moment(
        film["feet"].astype(float),
        np.where(known[..., None], film["foes"].astype(float), np.nan),
        np.where(known, film["kinds"], -1),
        film["idle"],
        film["open"] & known,
        *(film[k] for k in ("shot", "level", "ink", "falls")),
    )
    pick, far = m.nearest()
    aims = np.nan_to_num(film["aims"][np.arange(len(rows)), pick].astype(float))
    yaw, pitch = film["view"].astype(float).T
    to_yaw, to_pitch = towards(film["back"].astype(float), m.feet, aims)
    some = np.stack([wrap(yaw - to_yaw), to_pitch - pitch, far, np.ones(len(rows))], 1)
    ok &= film["fit"]
    out[ok, 3] = 0
    here = ok & (pick >= 0)
    out[here] = some[here]
    return out


def drilled(truth: dict, rows: np.ndarray, alive: np.ndarray, terrain) -> list:
    """:class:`Truth`'s fields of what the rules would do from the rows' frames on
    (:func:`agentzero.rl.drill.ahead`), from the buttons held then."""
    from agentzero.idm.actions import STICK_RANGE, stick_rest
    from agentzero.rl.drill import ahead

    film = {k[len(DRILL) :]: v for k, v in truth.items() if k.startswith(DRILL)}
    count = len(film["fit"])
    at = 2 + EVERY * rows
    inside, at = (rows >= 0) & (at < count), at.clip(0, count - 1)
    held = np.zeros((len(rows), 1 + AHEAD, len(BUTTON_NAMES)), bool)
    run = np.zeros((len(rows), 1 + AHEAD, len(TOTAL_BUTTONS)), np.uint8)
    held[:, 0] = np.unpackbits(truth["buttons"][at], -1, count=len(BUTTON_NAMES)) > 0
    run[:, 0] = truth["run"][at]
    said = ahead(film, at, AHEAD, terrain, run[:, 0, TOTAL_BUTTONS.index("a")])
    says = np.repeat((said["says"] & inside & alive)[:, None], 1 + AHEAD, 1)
    for name, does in DRILLED.items():
        held[:, 1:, BUTTON_NAMES.index(name)] = said[does]
    for k in range(1, 1 + AHEAD):
        longer = np.minimum(run[:, k - 1].astype(int) + 1, RUN_CAP)
        run[:, k] = np.where(held[:, k, TOTAL_INDEX], longer, 0)
    rest = np.asarray(stick_rest(), np.float32)[:2]
    still = np.zeros((len(rows), 1, 2), np.float32)
    sticks = rest + STICK_RANGE * np.concatenate([still, said["stick"]], 1)
    turn = np.concatenate([still, said["turn"] * PIXELS_A_DEGREE], 1)
    parts = (says, held, run, sticks.astype(np.float32), turn.astype(np.float32))
    return [torch.from_numpy(v) for v in parts]


# The heads


class Told(nn.Module):
    """What a window's state makes of what the policy says is round the player and of
    whom it would aim at: read together, for what to do about the water ahead hangs on
    where one was going; added to the state, nothing at first."""

    MARKS = (MARKS + 1) * MARK
    """The newest pictures' marks, and the one held on to."""

    def __init__(self, width: int, hidden: int = 512):
        super().__init__()
        self.register_load_state_dict_pre_hook(unshown)
        self.norm = nn.LayerNorm(width)
        self.net = nn.Sequential(
            nn.Linear(width + WAYS * SAID + self.MARKS, hidden),
            nn.GELU(),
            nn.Linear(hidden, hidden),
            nn.GELU(),
            nn.Linear(hidden, width),
        )
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(
        self, states: torch.Tensor, said: torch.Tensor, marks: torch.Tensor
    ) -> torch.Tensor:
        """``[N, width]`` for the states ``[N, width]``,
        :class:`~agentzero.policy.around.RoundHead`'s logits, which learn nothing from
        it, and :func:`~agentzero.policy.around.marks_of` the newest pictures with the
        one that :class:`~agentzero.policy.around.Held` says after them."""
        chances = torch.sigmoid(said.detach()).flatten(1)
        x = [self.norm(states), chances.to(states.dtype), marks.to(states.dtype)]
        return self.net(torch.cat(x, -1)).to(states.dtype)


def unshown(told: nn.Module, state: dict, prefix: str, *_) -> None:
    """A policy from before :class:`~agentzero.policy.around.Mark`,
    :data:`~agentzero.policy.around.CLOSE_AT` or :class:`~agentzero.policy.around.Held`
    loads as it was: it reads none."""
    name, width = f"{prefix}net.0.weight", told.norm.normalized_shape[0]
    if name in state and state[name].shape[1] == width + WAYS * WAS:
        state[name] = F.pad(state[name], (0, MARKS * MARK))
    wider(state, name, 1, width, *[0] * WAYS, MARKS * MARK)
    if name in state and state[name].shape[1] == width + WAYS * SAID + MARKS * MARK:
        state[name] = F.pad(state[name], (0, MARK))


# What they are graded by


WATER_WEIGHT = 3.0
"""How much more water there counts than none: the map's odds of it are that many
times too long."""

RARE = np.full(SAID, 4.0, np.float32)
RARE[: len(WATER_AT)] = WATER_WEIGHT
RARE[SHUT] = 1.0
"""The same of each answer of a way; one in two of them is shut."""


def round_loss(
    said: torch.Tensor, truth: Truth, weight: torch.Tensor | None = None
) -> torch.Tensor:
    """The cross-entropy of a map's logits (:mod:`agentzero.policy.around`), a
    way's mean over what is said of it, summed over the ways, over the rows alive
    (as large a part of a step as what the player does next). What is off the
    screen counts as much as what is on it: of the Salmonids within 10 of the
    player that are not on the screen nine in ten were within the last 8
    seconds, a window's length, and they are what the policy died of. ``weight``
    ``[N, WAYS, SAID]``: how much each answer counts; one not known: not at all."""
    known = torch.isfinite(truth.said)
    each = F.binary_cross_entropy_with_logits(
        said,
        truth.said.nan_to_num(),
        pos_weight=torch.from_numpy(RARE).to(said),
        reduction="none",
    )
    each = each * (known if weight is None else known * weight)
    each = each.sum(-1) / known.sum(-1)
    alive = truth.alive.float()
    return (each.sum(-1) * alive).sum() / alive.sum().clamp(min=1)


UNSEEN = 0.1
"""How much a picture's own map counts for what is not in the picture: enough to
guess what is likely there."""

STAYS = 0.3
"""The same of what stays where it is, the water and what is shut: one who knows the place
can say it. Of the basket it is 1, for that is on every stage and to say which way it is
takes nothing but knowing where one stands. At :data:`UNSEEN` a picture told of the far one
at an average precision of 0.20 out of the picture (0.05 by chance), and by its own map the
policy went where the rules go in 0.61 of all moments, with the true basket on it in 0.68."""


def on_screen(pose: torch.Tensor) -> torch.Tensor:
    """float ``[N, WAYS, SAID]``: which answers a picture from a camera in ``pose``
    can give (1), by whether the ground there is in it, or any of a ring's; the
    others :data:`UNSEEN` or :data:`STAYS`."""
    right, ahead = places_round(ASKED, pose.device)
    seen = in_picture(pose, right[None], ahead[None])[1].float()
    far = torch.tensor(ASKED, device=pose.device)
    rings = [
        seen[..., (far >= a) & (far <= b)].amax(-1, keepdim=True)
        for a, b in pairwise(NEAR)
    ]
    basket = [
        seen[..., within].amax(-1, keepdim=True)
        for within in (far < BASKET_NEAR, far >= BASKET_NEAR)
    ]
    water, close = seen[..., : len(WATER_AT)], seen[..., : len(CLOSE_AT)]
    seen = torch.cat([water, *rings * 3, *basket, close, close], -1)
    least = seen.new_full((SAID,), UNSEEN)
    least[: len(WATER_AT)] = least[SHUT] = STAYS
    least[BASKET] = 1.0
    return torch.maximum(seen, least)


def near_loss(said: torch.Tensor, truth: torch.Tensor, scale) -> torch.Tensor:
    """How far the numbers ``[N, k]`` are from the truth (NaN: not known), each in
    its ``scale``, summed over them."""
    known = torch.isfinite(truth).all(-1)
    off = (said.float() - truth.nan_to_num()) / said.new_tensor(scale).float()
    each = F.smooth_l1_loss(off, torch.zeros_like(off), beta=0.1, reduction="none")
    return (each.sum(-1) * known).sum() / known.sum().clamp(min=1)


def nowhere(truth: Truth, count: int) -> Truth:
    """The rows with ``count`` random places of the picture more."""
    n, device = len(truth.xy), truth.xy.device
    places = (torch.rand(n, count, 2, device=device) * 2 - 1) * 0.95
    kind = torch.full((n, count), -1, device=device)
    xy, kinds = torch.cat([truth.xy, places], 1), torch.cat([truth.kind, kind], 1)
    return replace(truth, xy=xy, kind=kinds)


def places_loss(logits: torch.Tensor, truth: Truth, count: int) -> torch.Tensor:
    """The cross-entropy of what is said of the places ``truth.xy``
    (:class:`~agentzero.policy.around.PlacesHead`'s logits), the last ``count`` of
    which are random ones (:func:`nowhere`): water against ground where the ground
    is, each thing against the others and against the random places that have none
    near."""
    kind, xy = truth.kind, truth.xy
    things = len(WATER_AT) * WAYS
    known = kind[:, things:-count] >= 2
    off = (xy[:, -count:, None] - xy[:, None, things:-count]).abs()
    clear = (off > off.new_tensor([0.12, 0.2])).any(-1) | ~known[:, None]
    _, may, _ = shows(truth, *xy[:, -count:].unbind(-1), 0.05)
    empty = clear.all(-1) & ~may.any(-1) & truth.alive[:, None]
    kind = torch.cat([kind[:, :-count], torch.where(empty, len(KINDS) + 1, -1)], 1)

    def graded(k, where, there, rare):
        each = F.binary_cross_entropy_with_logits(
            logits[..., k],
            there.float(),
            pos_weight=logits.new_tensor(rare),
            reduction="none",
        )
        return (each * where).sum() / where.sum().clamp(min=1)

    loss = graded(0, (kind == 0) | (kind == 1), kind == 1, 4.0)
    for k in range(1, len(KINDS)):
        loss = loss + 0.5 * graded(k, kind >= 2, kind == k + 1, 3.0)
    return loss


CORE, REACH = 0.7, 1.15
"""How much of a Salmonid's ellipse every cell must tell, and how far beyond it (of its
own size, and a cell and a half) a cell may say either."""


def shows(
    truth: Truth, x: torch.Tensor, y: torch.Tensor, cell: float
) -> tuple[torch.Tensor, ...]:
    """bool ``[N, P, 2]`` twice: whether the places ``x`` and ``y`` (``[N, P]`` or ``[1,
    P]``, -1 to 1) of the pictures lie on a lesser and on a boss, and whether they may,
    or on something that need not be told; and what each counts, one over the root of how
    many cells the smallest it lies on takes up (0: on none). ``cell``: half a cell of the
    trunk's map."""
    u, v, wide, high, kind, _ = (k[:, None] for k in truth.spots.unbind(-1))
    right, down = (x[..., None] - u) * ASPECT, y[..., None] - v  # [N, P, spots]

    def within(share, least, more):
        a = (share * wide).clamp(min=least) + more
        b = (share * high).clamp(min=least) + more
        return (right / a).square() + (down / b).square() < 1, a * b

    core, area = within(CORE, 1.45 * cell, 0.0)
    near, _ = within(REACH, 0.0, 1.5 * cell)
    small = core * 2 * cell / (math.pi * area).sqrt()
    counts = torch.stack([(small * (kind == k)).amax(-1) for k in (2, 3)], -1)
    may = [(near & ((kind == k) | (kind == -2))).any(-1) for k in (2, 3)]
    return counts > 0, torch.stack(may, -1), counts


def spots_loss(
    logits: torch.Tensor, truth: Truth, grid: tuple[int, int]
) -> torch.Tensor:
    """The focal loss (Lin et al. 2017) of what
    :class:`~agentzero.policy.around.PlacesHead` says of the lessers and the bosses
    at every cell of the trunk's map (``[N, cells, kinds]``, ``grid`` its rows and
    columns), over the cells that show one. Twenty random places without one had
    taught it to tell a Salmonid from nothing at 0.93, and it still pointed to the
    right one of 24 ways no more often than to the one straight ahead: of a picture's
    920 cells nearly all show nothing, and one that says otherwise is enough. Asked of
    all, the cells that show nothing say less, but the surest one lies on a Salmonid
    in 0.71 of the pictures with one in sight, before it in 0.69. What was asked was
    wrong: a circle round the middle of each, 1.3 units for a lesser and 2.2 for a boss,
    called the face of a Cohock, the rim of a Slammin' Lid and all of a Stinger but its
    foot nothing, and what leaves the picture too.

    A Salmonid counts by the root of its cells, not by their number: a Chum five units off
    has twenty times those of a Smallfry, which in play was on the map in 0.4 of the
    pictures that showed one (a Chum 0.7), and bit in a fourth of the policy's hits."""
    rows, columns = grid
    device = logits.device
    y = (torch.arange(rows, device=device) + 0.5) * 2 / rows - 1
    x = (torch.arange(columns, device=device) + 0.5) * 2 / columns - 1
    x, y = (v.flatten()[None] for v in torch.meshgrid(x, y, indexing="xy"))
    on, may, counts = shows(truth, x, y, 1 / rows)
    alive = truth.alive[:, None, None]
    said = logits[..., 1:3]
    wrong = torch.sigmoid(torch.where(on, -said, said))
    share = torch.where(on, 0.25, 0.75)
    each = F.binary_cross_entropy_with_logits(said, on.float(), reduction="none")
    each = share * wrong.square() * each
    counts = counts * alive
    found = (each * counts).sum() / counts.sum().clamp(min=1e-6)
    return found + (each * (~may & ~on & alive)).sum() / (on & alive).sum().clamp(min=1)


def mark_loss(
    logits: torch.Tensor, about: torch.Tensor, mark: torch.Tensor, grid: tuple[int, int]
) -> torch.Tensor:
    """How well :class:`~agentzero.policy.around.Mark` says whom to aim at (``mark``
    ``[N, 4]``: :func:`marked`), over the pictures it is known of: the cross-entropy of
    where (of the cells about that place, or of nowhere), and by those cells how far off
    they put the place, in cells, and how far away the Salmonid, a fifth being one."""
    rows, columns = grid
    x, y, far, there = mark.unbind(-1)
    known, there = there >= 0, there.clamp(min=0)
    at = torch.arange(rows * columns, device=mark.device)
    right = at % columns + 0.5 - (x[:, None] + 1) * columns / 2
    down = at // columns + 0.5 - (y[:, None] + 1) * rows / 2
    share = torch.exp(-(right.square() + down.square()) / (2 * 0.8**2))
    share = share * there[:, None] / share.sum(-1, keepdim=True).clamp(min=1e-6)
    want = torch.cat([share, 1 - there[:, None]], 1)
    each = -(want * F.log_softmax(logits, -1)).sum(-1)
    true = torch.stack([x, y, far.clamp(min=0.3).log()], -1)[:, None]
    off = (about - true) / about.new_tensor([2 / columns, 2 / rows, 0.2])
    off = F.smooth_l1_loss(off, torch.zeros_like(off), beta=0.5, reduction="none")
    each = each + (off.sum(-1) * share).sum(-1)
    return (each * known).sum() / known.sum().clamp(min=1)


def held_loss(said: torch.Tensor, faced: torch.Tensor) -> torch.Tensor:
    """How well :class:`~agentzero.policy.around.Held` (its ``said`` ``[N, 5]``) knows whom
    to face (``[N, 4]``: :func:`faced`), over the moments it is known of: whether there is
    one, and of those there are where (five degrees out cost 0.4) and how far off."""
    way, rise, far, there = faced.unbind(-1)
    known, there = there >= 0, there.clamp(min=0)
    each = F.binary_cross_entropy_with_logits(said[:, 0], there, reduction="none")
    true = torch.stack([way.sin(), way.cos(), 2 * rise], -1)
    off = F.smooth_l1_loss(said[:, 1:4], true, beta=0.03, reduction="none").sum(-1)
    away = far.clamp(min=0.3).log()
    off = 6 * off + F.smooth_l1_loss(said[:, 4], away, beta=0.1, reduction="none")
    found = (off * there * known).sum() / (there * known).sum().clamp(min=1)
    return (each * known).sum() / known.sum().clamp(min=1) + found


PIXELS_A_DEGREE = 7.237 / 3.0
"""The labels' pixels of a degree the camera turns to the left (negative: to the
right)."""

SWUNG, ASIDE = 0.8, (10.0, 5.0)
"""The share of the moments that turn to the one marked taught with the camera swung aside,
and how far (the spread, in degrees to the left and up). Whatever else the picture tells, the
mark alone says then how far there is still to turn; without it the hands went by the rest as
well, and close to their target came no closer (:data:`~agentzero.policy.totals.AIM_FINE`)."""


def swung(truth: Truth, by: torch.Tensor) -> Truth:
    """What the rules would do had the camera been turned ``by`` ``[N, 2]`` degrees more to
    the left and up, at rows whose turn is to the one marked (``by`` 0: as it was). Read from
    what they do as it is: they turn by the same share of what is left each frame."""
    from agentzero.idm.actions import STICK_RANGE
    from agentzero.rl.drill import AT_LEAST, BODY, FASTEST, SPRAY, TURN

    share, most = TURN / 30, FASTEST / 30
    turn = truth.turn[:, 1:].float() / PIXELS_A_DEGREE
    gone = torch.cumsum(turn, 1) - turn
    whole = torch.where(turn.abs() > most - 0.05, turn.sign() * most, turn)
    target = gone + whole / share  # from where the camera looks at first
    now, turns, places = torch.zeros_like(by), [], []
    for to in (target - by[:, None]).unbind(1):
        places.append(now)
        turns.append(((to - now) * share).clamp(-most, most))
        now = now + turns[-1]
    turns, places = torch.stack(turns, 1), torch.stack(places, 1) + by[:, None]
    was, off = (target - gone).norm(dim=-1), (target - places).norm(dim=-1)
    far = truth.mark[:, 2].clamp(min=0.5)
    on = torch.rad2deg(torch.atan2(torch.full_like(far, BODY), far)).clamp(min=AT_LEAST)
    on = SPRAY * on[:, None]
    zr, total = BUTTON_NAMES.index("zr"), TOTAL_BUTTONS.index("zr")
    fired = truth.buttons[:, 1:, zr].bool()
    first = (torch.cumsum(fired, 1) == 0) & fired.any(1)[:, None]
    amiss = was >= 0.7 * on  # by the mark's distance, which changes as they walk
    fires = (fired | (first & amiss)) & (off < on)  # until then only the aim was amiss
    rest = on_device("rest", truth.sticks.device)
    x, y = ((truth.sticks[:, 1:].float() - rest) / STICK_RANGE).unbind(-1)
    a = torch.deg2rad(places[..., 0] - gone[..., 0])
    stick = torch.stack([x * a.cos() + y * a.sin(), y * a.cos() - x * a.sin()], -1)

    danger = torch.cat([aside(truth.danger[:, :WAYS], by), truth.danger[:, WAYS:]], 1)
    new = replace(
        truth,
        said=aside(truth.said, by),
        shore=aside(truth.shore, by),
        danger=danger,
    )
    for name in ("turn", "sticks", "buttons", "run"):
        setattr(new, name, getattr(truth, name).clone())
    some = (by != 0).any(-1)
    new.turn[some, 1:] = (turns * PIXELS_A_DEGREE)[some].to(new.turn.dtype)
    new.sticks[some, 1:] = (rest + STICK_RANGE * stick)[some].to(new.sticks.dtype)
    new.buttons[some, 1:, zr] = fires[some].to(new.buttons.dtype)
    held = new.run[some, 0, total].long()
    for k, fire in enumerate(fires[some].unbind(1), 1):
        held = torch.where(fire, (held + 1).clamp(max=RUN_CAP), 0)
        new.run[some, k, total] = held.to(new.run.dtype)
    return new


def asides(truth: Truth, marks: torch.Tensor, gen: torch.Generator) -> torch.Tensor:
    """``[N, 2]``: how far aside (:data:`ASIDE`) the camera of each row is taken to look: 0,
    but for :data:`SWUNG` of those whose teacher turns to the one marked within a second and
    whose policy has it there, by the mark ``[N, MARK]`` it holds on to."""
    x, y, far, there = truth.mark.T
    way = torch.rad2deg(facing(x, y, far, truth.pose.nan_to_num())[0])
    seen, at = marks.float()[:, :2].T
    at = torch.rad2deg(at / 2)
    turn = truth.turn[:, 1:31].float().sum(1) / PIXELS_A_DEGREE
    aims = (there > 0) & (seen > 0.5) & truth.played.all(1) & (turn.abs() < 60).all(1)
    aims = aims & ((turn[:, 0] + way).abs() < 6) & ((at - way).abs() < 6)
    some = torch.rand(len(aims), generator=gen) < SWUNG
    by = torch.randn(len(aims), 2, generator=gen) * torch.tensor(ASIDE)
    return by.to(way.device) * (aims & some.to(way.device))[:, None]


SEA_FRAMES = 30
"""The frames of a plan that must not go into the water: a second."""

PACE = 0.2
"""How far the stick, pushed all the way, takes the player a frame (6 units a
second: between a walk and a swim)."""

FAINT = 0.2
"""A plan's stick shorter than this points nowhere for sure and goes less far."""

SHUN = 32.0
"""How much the chance that a plan leads into the water counts against its score.
In the last 4 to 1 seconds before a drowning (6 of 20 games) one of the eight plans
nearly always kept clear of the water for 1.4 seconds; one that did not would have
been taken at 0.36 of those moments by the scores alone, 0.16 at a weight of 16, 0.07
at 32 and 0.05 at 48, and the plans' own chances are much alike (0.24 on average for
the likeliest, 0.22 for the one so taken)."""


RISK_PACE = 0.27
RISK = {0.0: 1.0, 0.5: 1.0, 0.7: 0.5, 0.9: 0.2, 1.1: 0.0}
"""How much it counts by how soon (in seconds) the path of a plan meets the water, at
:data:`RISK_PACE` units a frame (8 a second, between a walk and a swim). A swim is turned
round within 3.4 units, half a second of it. It had looked 1.9 seconds ahead (0.36 at
1.1), by how often a policy drowned after such plans; but on a stage with water all round
that is most ways out, and of the moments in danger a tenth more then took a wrong one
(0.56 to 0.47 went where the rules would, the map true)."""


def paths(
    plans: torch.Tensor, frames: int = SEA_FRAMES, pace: float = PACE
) -> tuple[torch.Tensor, torch.Tensor]:
    """Where the plans ``[..., frames, 4]`` take the player over their first
    ``frames`` as live play takes them, the stick pushed all the way along them
    (:func:`~agentzero.policy.actions.pushed_along`), ``pace`` units a frame, and
    the camera turning as they say: ``x`` to the right of where it looks now and
    ``y`` ahead, ``[..., frames]``."""
    stick, turn = plans[..., :frames, :2].float(), plans[..., :frames, 2]
    left = torch.deg2rad((torch.cumsum(turn.float(), -1) - turn) / PIXELS_A_DEGREE)
    stick = stick / stick.norm(dim=-1, keepdim=True).clamp(min=FAINT)
    x = stick[..., 0] * left.cos() - stick[..., 1] * left.sin()
    y = stick[..., 0] * left.sin() + stick[..., 1] * left.cos()
    return torch.cumsum(x, -1) * pace, torch.cumsum(y, -1) * pace


GOING = (2, 12)
"""The frames of a plan that say which way it goes: those that are played, or nearly,
before another takes its place."""


def heading(plans: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Which way the plans ``[..., frames, 4]`` go now (:data:`GOING`), ``[...]`` radians
    to the right of where the camera looks, and how far, as a share of all it could."""
    first, last = GOING
    x, y = (v[..., -1] - v[..., first - 1] for v in paths(plans, last))
    return torch.atan2(x, y), (x.square() + y.square()).sqrt() / PACE / (last - first)


MOST_DANGER, IN_DANGER = 8.0, 3.0
"""What a way costs at most in :func:`danger_loss`, and how many times more a moment counts in
which it is dangerous to stay."""


def danger_loss(said: torch.Tensor, truth: Truth) -> torch.Tensor:
    """How far off :class:`~agentzero.policy.around.DangerHead` is (``[N, WAYS + 1]``), nearly
    the mean square: what it learns for a map is the mean of what there was about all who had
    the like."""
    from agentzero.rl.drill import CALM

    known = torch.isfinite(truth.danger).all(-1)
    want = truth.danger.nan_to_num().clamp(max=MOST_DANGER)
    each = F.smooth_l1_loss(said.float(), want, beta=MOST_DANGER / 2, reduction="none")
    weight = known * (1.0 + IN_DANGER * (want[:, WAYS] > CALM))
    return (each.mean(-1) * weight).sum() / weight.sum().clamp(min=1)


def into_water(
    plans: torch.Tensor, scores: torch.Tensor, pushed: torch.Tensor, truth: Truth
) -> torch.Tensor:
    """How far what the plans may do next goes into the water, by the truth: the
    farthest each one's path (:func:`paths`) gets past where the water begins
    that way (of the farthest it could: 0 to 1), by the plan's chance and the
    chance that the stick is ``pushed`` ``[N]``, over the rows alive with water
    in reach. A measure, not a loss (see the module docs)."""
    x, y = paths(plans)
    past = (x.square() + y.square()).sqrt() - shore_at(truth.shore, x, y)
    each = past.amax(-1).clamp(min=0) / (SEA_FRAMES * PACE)
    each = (torch.softmax(scores.float(), -1) * each).sum(-1) * pushed
    near = (truth.shore.amin(1) < SEA_FRAMES * PACE) & truth.alive
    return (each * near).sum() / near.sum().clamp(min=1)


def wet_ahead(plans: torch.Tensor, said: torch.Tensor) -> torch.Tensor:
    """The chance ``[N, plans]`` that each plan leads into the water by what the
    policy says is round the player (its map's logits, ``said``): the highest
    it gives any place of the plan's path (:func:`paths`), between its ways and
    its distances, the later ones for less (:data:`RISK`)."""
    x, y = paths(plans, plans.shape[-2], RISK_PACE)
    water = len(WATER_AT)
    chance = torch.sigmoid(said[..., :water].float() - math.log(WATER_WEIGHT))
    chance = F.pad(chance, (1, 0)).flatten(1)  # none where the player stands
    rings = chance.new_tensor((0.0, *WATER_AT))
    far = (x.square() + y.square()).sqrt()
    ring = (torch.bucketize(far, rings, right=True) - 1).clamp(0, water - 1)
    out = ((far - rings[ring]) / (rings[ring + 1] - rings[ring])).clamp(0, 1)
    way = torch.atan2(x, y) * WAYS / (2 * math.pi)
    side, k = way - way.floor(), way.floor().long()

    def at(i: int, j: int) -> torch.Tensor:
        place = (k + i) % WAYS * (water + 1) + ring + j
        return chance.gather(1, place.flatten(1)).view(x.shape)

    near, next_ = (torch.lerp(at(i, 0), at(i, 1), out) for i in (0, 1))
    seconds = np.arange(1, x.shape[-1] + 1) / 30
    risk = np.interp(seconds, list(RISK), list(RISK.values()))
    return (torch.lerp(near, next_, side) * chance.new_tensor(risk)).amax(-1)


def shore_at(shore: torch.Tensor, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    """How far off the water begins the way of the places ``x`` to the right of
    where the camera looks and ``y`` ahead (``[N, ...]``), between the ways of
    ``shore`` ``[N, WAYS]``."""
    way = torch.atan2(x, y + 1e-6).flatten(1) * WAYS / (2 * math.pi)
    k = way.detach().floor()
    side, k = way - k, k.long()
    here, there = (shore.gather(1, (k + i) % WAYS) for i in (0, 1))
    return (here * (1 - side) + there * side).view(x.shape)


# The films


class Lessons:
    """The filmed games of a folder that :func:`make` wrote, read piece after
    piece for ever (``length`` positions each, ten a second, with the
    ``frames - 1`` frames before each), in another order each time round. Their
    hands are the ``coach``'s who played some of them, or with ``drill`` the
    rules' at every moment."""

    def __init__(
        self,
        folder: Path,
        length: int,
        frames: int,
        size,
        seed: int,
        drill: bool = False,
    ):
        from agentzero.rl.terrain import Terrain

        self.folder, self.stage = Path(folder), None
        self.terrain = Terrain.load(self.folder / TERRAIN) if drill else None
        if (self.folder / STAGE).exists():
            from agentzero.policy.stage import Blocks

            self.stage = Blocks.load(self.folder / STAGE)
        self.games = json.loads((self.folder / "games.json").read_text())
        self.names = [g["name"] for g in self.games]
        self.length, self.frames, self.size = length, frames, size
        self.rng = np.random.default_rng(seed)
        self.truth: dict[int, dict] = {}
        self.clips = self.endless()

    def endless(self):
        while True:
            clips = []
            for k, game in enumerate(self.games):
                first, last = game["alive"]  # the rows between which it is played
                start = first - int(self.rng.integers(0, self.length // 2 + 1))
                clips += [
                    Clip(k, 2 + EVERY * max(row, 0), self.length)
                    for row in range(start, last - self.length // 4, self.length)
                ]
            for k in self.rng.permutation(len(clips)):
                yield clips[k]

    def pieces(self, workers: int = 2, ahead: int = 2):
        """``(frames, truth)`` of piece after piece: the film's frames as a
        reader of clips hands them over and :class:`Truth` of each position."""

        def source(clip):
            return Path(self.games[clip.track]["video"]), clip.first / 30.0

        reader = ClipReader(self.clips, source, workers, ahead, self.size, self.frames)
        for clip, frames, got in reader:
            rows = (clip.first - 2) // EVERY + np.arange(self.length)
            rows[got:] = -1
            yield frames, targets_of(self.of(clip.track), rows, self.terrain)

    def tell(self, model) -> None:
        """Gives the policy the stage's plan, if it has none."""
        heart = model.round_head.heart
        if self.stage is not None and not heart.plan.known:
            from agentzero.rl.terrain import Terrain

            terrain = Terrain.load(self.folder / TERRAIN)
            heart.plan.learn(terrain, self.stage.levels, self.stage.baskets)

    def of(self, game: int) -> dict:
        """A game's truth, the last few kept."""
        if game not in self.truth:
            if len(self.truth) >= 32:
                self.truth.pop(next(iter(self.truth)))
            self.truth[game] = load(self.folder / f"{self.names[game]}.npz")
        return self.truth[game]


def load(path: Path) -> dict[str, np.ndarray]:
    """A game's truth as :func:`targets_of` reads it, from its file."""
    with np.load(path) as z:
        truth = {k: z[k] for k in z.files}
    if "buttons" in truth:
        held = np.unpackbits(truth["buttons"], 1, count=len(BUTTON_NAMES))
        truth["run"] = held_runs(held[:, TOTAL_INDEX] > 0)
    return truth


class Lesson:
    """A step's lesson: the newest piece read as the policy reads a game, its
    windows of ``context`` positions; and ``moments`` single pictures out of the
    last few pieces, each a window that shows nothing else (half of them the
    reader's tokens alone), from which the trunk learns."""

    KEPT = 8
    """Pieces the moments are taken from."""

    def __init__(
        self,
        lessons: Lessons,
        moments: int,
        seed: int,
        tint: bool = True,
        hands: tuple | None = None,
        short: float = 0.0,
    ):
        self.moments, self.lessons, self.stage = moments, lessons, lessons.stage
        self.short = short  # the share of short windows (pixels.cut_context)
        self.tint = tint
        self.hands = hands  # totals_loss's settings; None: only the eye's
        self.graded = None  # the buttons the hands speak of, where not of all
        if lessons.terrain is not None:
            names = [n in DRILLED for n in TOTAL_BUTTONS]
            self.graded = torch.tensor(names, dtype=torch.float32)
        self.gen = torch.Generator().manual_seed(seed)
        self.pieces = lessons.pieces()
        self.kept: deque = deque(maxlen=self.KEPT)

    def next(self, model, device) -> dict[str, torch.Tensor]:
        """The losses of the next one: what is ``round`` the player, at ``places``
        of the picture, which of its cells show an enemy (``spots``), whom to aim at
        (``mark``), what is on each picture's own map (``now``), how its camera stood
        (``pose``) and what happened since the one before (``moved``); with
        ``hands`` that of what the teacher did next (``hands``, and its parts
        without gradient), and how far into the water its plans would go
        (:func:`into_water`) by their scores alone (``sea``) and weighed by what
        it says of them (``shunned``); how dangerous each way is (``danger``); whom to
        hold on to (``held``); and where in the stage a picture was taken (``stage``) and
        the player stands (``heart``), with how many units each is out (``_off``)."""
        c = model.config
        self.lessons.tell(model)
        if self.stage is not None:
            self.stage.to(device)
        planes, truth = next(self.pieces)
        self.kept.append((torch.from_numpy(planes), truth))
        rgb, mine = self.shown([(planes, truth, None)], c, device)
        with torch.no_grad(), torch.autocast(device.type, torch.bfloat16):
            seen, newest, rays = model.eye(rgb)
            rays = unplaced(rays, mine.mirrored)
            route = weapon_route(model, seen)
            tokens = model.fuse(seen[None], {})
        context = cut_context(c.context, self.short, self.gen)
        windows = clip_windows(tokens, context, 2)[0]
        maps = clip_windows(rays[None], context, 2)[0]
        ends = torch.arange(len(windows), device=device) * 2 + context - 1
        if context < c.context:  # there are more of them: as many as ever
            most = (len(rays) - c.context) // 2 + 1
            some = torch.randperm(len(ends), generator=self.gen)[:most].to(device)
            windows, maps, ends = windows[some], maps[some], ends[some]
        n = max(1, self.moments // len(self.kept))
        some = []
        for frames, t in self.kept:
            alive = torch.nonzero(t.alive)[:, 0]
            if len(alive):
                pick = torch.randint(len(alive), (n,), generator=self.gen)
                some.append((frames.numpy(), t, alive[pick]))
        none = torch.zeros((), device=device)
        eyes = ("places", "spots", "mark", "now", "pose", "moved", "danger", "held")
        out = {k: none for k in (*eyes, "stage", "heart", "stage_off", "heart_off")}
        with torch.autocast(device.type, torch.bfloat16):
            views, looks = windows, None if newest is None else newest[ends]
            truths = [mine.take(ends)]
            routes = [None if route is None else route[ends]]
            if some:
                rgb, theirs = self.shown(some, c, device)
                asked = nowhere(theirs, NOWHERE)
                got = self.seen(model, rgb, asked.xy)
                token, look, rays, places, every, cells, *mark = got
                rays = unplaced(rays, theirs.mirrored)
                if self.stage is not None:
                    placed, levels = model.frame_encoder.rays.placed, self.stage.levels
                    camera = theirs.camera
                    loss, off = stage_loss(placed, cells, camera, self.stage, levels)
                    out["stage"] = STAGE_SHARE * loss
                    out["stage_off"] = off.median() if len(off) else none
                out["places"] = places_loss(places, asked, NOWHERE)
                grid = model.frame_encoder.grid
                out["spots"] = spots_loss(every, theirs, grid)
                out["mark"] = mark_loss(*mark, theirs.mark, grid)
                now, _, moved, pose = parts_of(rays.float())
                out["pose"] = near_loss(pose, theirs.pose, POSE_SCALE)
                out["moved"] = near_loss(moved, theirs.moved, MOVE_SCALE)
                shown = on_screen(theirs.pose.nan_to_num())
                out["now"] = round_loss(now, theirs, shown)
                maps = torch.cat([maps, standing(rays, context).to(maps.dtype)])
                routes.append(weapon_route(model, token, alone=True))
                token = model.fuse(token[None], {})[0]
                view = token[:, None].expand(-1, context, -1).to(views.dtype)
                if look is not None and model.blank is not None:
                    dark = torch.arange(len(rgb), device=device) % 2 == 1
                    blank = model.blank.to(view.dtype)
                    view = torch.where(dark[:, None, None], blank, view)
                views = torch.cat([views, view])
                if look is not None:
                    looks = torch.cat([looks, look.to(looks.dtype)])
                truths.append(theirs)
            from agentzero.policy.events import split_direct

            truth, by = Truth.together(truths), None
            if self.graded is not None:  # the rules teach the hands
                by = asides(truth, model.held(maps), self.gen)
            states, said = model.window_states(
                views,
                looks,
                weapon=torch.cat(routes) if route is not None else None,
                rays=maps,
                by=by,
            )
            out["round"] = round_loss(said, truth)
            own = len(windows)  # the others are single pictures: what they show is all
            out["held"] = held_loss(model.held.said(maps[:own]), truth.faced[:own])
            if self.stage is not None:
                heart, camera = model.round_head.heart, truth.camera[:own]
                out["heart"], off = heart_loss(heart, maps[:own], camera)
                out["heart_off"] = off.median() if len(off) else none
            if by is not None:
                said, truth = aside(said, by), swung(truth, by)
            outputs = model.direct_outputs(states[:, None], said)
        if "dangers" in outputs:
            out["danger"] = danger_loss(outputs["dangers"][:, 0], truth)
        if self.hands is not None:
            labels = truth.labels(c.direct)
            if self.graded is not None:
                labels["ahead_graded"] = self.graded.to(device)
                labels["ahead_aimed"] = True
            losses = totals_loss(outputs, labels, *self.hands)
            out["hands"] = losses["totals"]
            for part in ("buttons", "stick", "camera", "scores"):
                out[f"hands_{part}"] = losses[f"totals_{part}"].detach()
        if "plans" in outputs:
            mine = {k: v[:, 0].detach().float() for k, v in outputs.items()}
            parts = split_direct(mine["direct"], totals=True, plans=True)
            pushed = torch.sigmoid(parts["pushed"][..., :SEA_FRAMES, 0]).mean(-1)
            plans, scores = mine["plans"], mine["scores"]
            out["sea"] = into_water(plans, scores, pushed, truth)
            scores = scores - SHUN * wet_ahead(plans, said.detach())
            out["shunned"] = into_water(plans, scores, pushed, truth)
        return out

    def shown(self, parts: list, c, device) -> tuple[torch.Tensor, Truth]:
        """Pictures of pieces (``frames, truth, rows``; None: every position) as
        the policy reads them, each piece in a light of its own and half of them
        mirrored, and their truth."""
        pictures, truths = [], []
        for frames, truth, rows in parts:
            rows = torch.arange(len(truth.alive)) if rows is None else rows
            at = rows[:, None] * EVERY + torch.arange(c.pixel_frames)
            some = torch.from_numpy(frames)[at.flatten()].to(device, non_blocking=True)
            rgb = rgb_frames(some, inplace=True)
            truth = truth.take(rows).to(device)
            if torch.rand((), generator=self.gen) < 0.5:
                mirror_(rgb)
                truth.mirror_()
            if self.tint:
                tint_(rgb, self.gen)
            shape = (len(rows), c.pixel_frames, *rgb.shape[1:])
            pictures.append(rgb.view(shape) if c.pixel_frames > 1 else rgb)
            truths.append(truth)
        return torch.cat(pictures), Truth.together(truths)

    def seen(self, model, rgb: torch.Tensor, xy: torch.Tensor):
        """The policy's tokens of single pictures and their own maps, with
        gradients, what is at the places ``xy`` of each and at every cell, the cells asked
        where in the stage it was taken and whom to aim at, a few pictures at a time
        (:data:`~agentzero.policy.pixels.CHECKPOINT_FRAMES`), each recomputed in the
        backward pass."""
        eye = model.frame_encoder

        def look(frames, xy):
            cells = eye.cells_of(frames)
            places = model.places_head
            seen = eye.read(cells, frames)
            pose = split(model.rays_of(seen))[2]
            mark = eye.rays.mark(cells, pose)
            some = cells.flatten(2)[:, :, eye.rays.placed.cells].transpose(1, 2)
            return seen, places(cells, xy), places(cells), some, *mark

        parts = [
            checkpoint(look, *part, use_reentrant=False)
            for part in zip(
                rgb.split(pixels.CHECKPOINT_FRAMES), xy.split(pixels.CHECKPOINT_FRAMES)
            )
        ]
        out, *said = (torch.cat(v) for v in zip(*parts))
        return *model.eye_parts(out, see=False), model.rays_of(out), *said


NOWHERE = 24
"""Random places a picture is asked about beside those that hold something."""

STAGE_SHARE = 0.3
"""How much where a picture was taken counts in what it teaches the trunk."""


def weapon_route(model, tokens: torch.Tensor, alone: bool = False):
    """long ``[N]``: the expert of each of a game's positions, by the class its
    weapon head is surest of over all of them, or with ``alone`` over each
    position's own (None: no experts)."""
    if model.experts is None:
        return None
    with torch.no_grad():
        probs = torch.softmax(model.weapon_head(tokens.float()).float(), -1)
        if not alone:
            probs = probs.mean(0, keepdim=True).expand(len(tokens), -1)
        return probs.argmax(-1)


# Making them


def _told(job: tuple) -> tuple[np.ndarray, int]:
    """:func:`agreement` of a game's film."""
    from agentzero.rl.jobs import read_rows

    folder = Path(job[1])
    shown = np.fromfile(folder / "video-01.frames.bin", "<u4")
    return agreement(folder / "video-01.mkv", shown, read_rows(folder))


def delays_of(jobs: list[tuple], told: list[tuple[list[float], int]]) -> list[int]:
    """Each game's delay by :func:`agreement`: its own where enough of its pictures
    tell, else its run's (the games under one name), else all games'."""
    runs = [job[0].rpartition("+")[0] for job in jobs]
    told = [(np.asarray(fits, float), count) for fits, count in told]
    whole = {run: np.zeros(len(DELAYS)) for run in runs}
    for run, (fits, count) in zip(runs, told):
        whole[run] += fits * count
    every, out = sum(whole.values()), []
    for run, (fits, count) in zip(runs, told):
        best = fits if count >= TELLING else whole[run]
        out.append(DELAYS[int((best if best.any() else every).argmax())])
    return out


def _one(job: tuple) -> dict | None:
    name, folder, out, stage, delay = job
    from agentzero.rl.drill import film_of
    from agentzero.rl.jobs import read_rows
    from agentzero.rl.terrain import Terrain

    shown = np.fromfile(Path(folder) / "video-01.frames.bin", "<u4")
    if len(shown) < 30:
        return None  # a game broken off before its film began
    shown = shown.astype(np.int64) + delay
    rows, terrain = read_rows(Path(folder)), Terrain.load(stage)
    truth = truth_of(rows, shown, terrain)
    if truth is None or truth["alive"].sum() < 30:
        return None
    log = Path(folder) / "actions.jsonl"
    actions = [json.loads(line) for line in log.read_text().splitlines()]
    truth |= hands_of(actions, rows, shown)
    use = [
        r
        for r in rows
        if r.in_job and r.player and r.camera_ok and r.water_line is not None
    ]
    level = waters(use)
    film = film_of(use, shown, level, to_come(use, level), terrain)
    truth |= {DRILL + k: v for k, v in film.items()}
    np.savez_compressed(Path(out) / f"{name}.npz", **truth)
    alive = np.flatnonzero(truth["alive"])
    ends = [int(alive[0]), int(alive[-1]) + 1]
    video = str((Path(folder) / "video-01.mkv").resolve())
    found = {"name": name, "video": video, "alive": ends, "rows": len(alive)}
    return found | {"taught": int(truth["played"].sum()), "delay": delay}


def tides_of(truths: Iterable[dict]) -> tuple[np.ndarray, np.ndarray]:
    """The levels at which a stage's water stands, those seen the longest
    (``[TIDES]``, the lowest first; fewer: the last again), and where the basket is at each
    (``[TIDES, 3]``), by its games' truths."""
    seen: dict[float, list] = {}
    for truth in truths:
        if DRILL + "basket" not in truth:
            continue
        level, basket = truth[DRILL + "level"], truth[DRILL + "basket"]
        ok = truth[DRILL + "fit"] & np.isfinite(basket).all(1) & np.isfinite(level)
        for at in np.unique(level[ok].round(1)):
            here = ok & (level.round(1) == at)
            seen.setdefault(float(at), []).append(basket[here][:: EVERY * 10])
    most = sorted(seen, key=lambda at: -sum(map(len, seen[at])))[:TIDES]
    most = sorted(most) + [max(most)] * (TIDES - len(most))
    baskets = [np.median(np.concatenate(seen[at]), 0) for at in most]
    return np.float32(most), np.float32(baskets)


def make(
    runs: list[Path],
    out: Path,
    terrain: Path,
    workers: int,
    hold: int,
    triangles: Path | None = None,
) -> dict:
    """The truth of every filmed game of the harness's runs (their ``jobs``
    folders, which may be anywhere under ``runs``) into ``out``, and
    ``games.json`` beside it; one game in ``hold``, by its name, so that the same ones
    stay out when there are more, is left out of that and named in ``held.json``
    instead, to be asked about. With the stage's ``triangles`` (``GBTS``) also what a camera
    sees of it (:class:`~agentzero.policy.stage.Blocks`)."""
    out.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(terrain, out / TERRAIN)
    jobs, seen = [], set()
    for root in runs:
        for link in sorted(root.glob("**/jobs")):
            real = link.resolve()
            if real in seen or not real.is_dir():
                continue
            seen.add(real)
            run = str(link.parent.relative_to(root)).replace("/", "+")
            for folder in sorted(real.iterdir()):
                parts = ("video-01.mkv", "video-01.frames.bin", "state.bin")
                if all((folder / p).exists() for p in parts):
                    name = f"{run}+{folder.name}" if run != "." else folder.name
                    jobs.append((name, str(folder), str(out), str(terrain)))
    measured = out / "delays.json"  # once: they take longer than all the rest
    told = json.loads(measured.read_text()) if measured.exists() else {}
    with ProcessPoolExecutor(
        workers, initializer=torch.set_num_threads, initargs=(1,)
    ) as pool:
        ask = [job for job in jobs if job[0] not in told]
        for job, (fits, count) in zip(ask, pool.map(_told, ask, chunksize=4)):
            told[job[0]] = [fits.round(4).tolist(), count]
        measured.write_text(json.dumps(told))
        delays = delays_of(jobs, [told[job[0]] for job in jobs])
        jobs = [(*job, delay) for job, delay in zip(jobs, delays)]
        games = [g for g in pool.map(_one, jobs, chunksize=4) if g]
    held = [g for g in games if hold and crc32(g["name"].encode()) % hold == 0]
    kept = [g for g in games if g not in held]
    (out / "games.json").write_text(json.dumps(kept, indent=1))
    (out / "held.json").write_text(json.dumps(held, indent=1))
    if triangles is not None and games:
        from agentzero.policy.stage import Blocks
        from agentzero.rl.terrain import Terrain

        tides = tides_of(np.load(out / f"{g['name']}.npz") for g in games)
        Blocks.make(Terrain.load(terrain), triangles, *tides).save(out / STAGE)
    hours = [sum(g["rows"] for g in part) / 36000 for part in (kept, held)]
    return {
        "games": len(kept),
        "hours": hours[0],
        "taught_h": sum(g["taught"] for g in kept) / 108000,
        "held": len(held),
        "held_h": hours[1],
        "delays": {d: delays.count(d) for d in sorted(set(delays))},
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=(__doc__ or "").split("\n")[0])
    commands = parser.add_subparsers(dest="command", required=True)
    making = commands.add_parser("make", help="the truth of the harness's films")
    making.add_argument("--runs", type=Path, nargs="+", required=True)
    making.add_argument("--terrain", type=Path, required=True, help="the stage's .npz")
    making.add_argument("--triangles", type=Path, help="those that stop shots (GBTS)")
    making.add_argument("--out", type=Path, required=True)
    making.add_argument("--workers", type=int, default=8)
    making.add_argument("--hold", type=int, default=30, help="1 of so many kept back")
    args = parser.parse_args()
    who = (args.runs, args.out, args.terrain, args.workers, args.hold)
    print(make(*who, args.triangles))


if __name__ == "__main__":
    main()
