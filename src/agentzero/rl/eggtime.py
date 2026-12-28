"""Golden egg distance: the fewest seconds one free player needs to bring a set of golden eggs home.

"Near the basket" says little about an egg: what counts is how soon it can be banked, by carrying it,
by throwing it into the basket, or by throwing it short of the basket and scooping it up again there (a
relay), with the ink that takes. This module answers that for Spawning Grounds at normal and high tide::

    home = Home.load(tide=2, grid=..., rooms=..., cache=...)
    home.seconds((-25.5, 17, 6), n=3)            # n eggs that fall at a place, the player beside them
    home.haul(eggs, me, tank, held, left)        # what a page, a bot or a reward asks for, about 1 ms
    home.plan(eggs, me, tank, held)              # the same by a wider search, with its steps

**What is measured and what is assumed.** Every constant below was measured on the state rows of recorded
games (a person's and bots'), and says on how many; the launch and flight of an egg are the game's own law
as we measured it. Assumed: the ground is our ink everywhere (``bare``: nobody's anywhere, so a kid's pace
and a tank that fills slowly), no danger, nobody else, and a player who loses no time. It is a lower bound a
good player comes near, not a forecast.

**How time is counted.** From one egg's take to the next one's: from the take on the feet are free, and the
egg is in the hands :data:`SCOOP` ticks later; then A banks it anywhere within :data:`BANK_REACH` of the
basket, or throws it. Lengths are the stage's units, times are ticks of 1/60 s unless a name says seconds.

The tables behind it (ticks between any two places, each place's throws) are built once from two local
files that come from the game and are never kept in a repository: the stage's ``.grid`` and the places and
ways ``grizzco-bot rooms <out> [tide]`` writes. ``python -m agentzero.rl.eggtime`` builds them and writes the
seconds home over the whole stage, which the bot's offline world reads (``GB_HOME_TIME``).
"""

import argparse
import heapq
import math
import os
import struct
from dataclasses import dataclass
from pathlib import Path

import numpy as np

# The feet
SWIM = 0.192
"""A squid's pace on our own ink, with an egg in hand or without (top quarter of 34,560 rows)."""
WALK = 0.096
"""A kid's on bare ground, on ink and on grates (95th percentile of 129,000 rows)."""
CLIMB = 0.139
"""Up a painted wall with B in pulses."""
STEP = 8.0
"""What a jump up a step costs a swim (the best tenth of 19 rises: 4.3 and 7.3)."""
STEP_UP = 1.55
"""The highest step one jump gets up."""
STEP_FREE = 0.5
"""What the feet go over without a jump."""
TURN = 10.0
"""A full turn back on the swim with its inertia cancelled, shared out by the angle (49 turns); about 20
without cancelling it (61)."""
START = 9.0
"""Lost from standing to the swim's pace (the best quarter of 381)."""

# The scoop and the deposit
TAKE = 1.1
"""An egg flies to the hands from this far."""
SCOOP = 30.0
"""From the take to the egg in hand."""
BANK = 3.0
"""From there to A's deposit and the next take."""
BANK_REACH = 5.0
"""How far from the basket's middle, flat, A banks (930 deposits, none past 5.2)."""
BANK_BELOW, BANK_ABOVE = 3.5, 3.2
"""And how far the feet may be under and over it."""

# The throw
COST = 0.6983
"""Of the tank (1,276 throws)."""
NEED = 0.70
"""What the tank has to hold."""
SPEED, LIFT = 1.12, 0.24
"""The launch along the aim and square to it (453 standing throws)."""
ALONG, RISING, RISING_MOST = 2.0, 4.0, 0.32
"""What the feet's speed just before the launch adds: times their speed along the aim, and up, at most so
much."""
DRAG, FALL = 0.05866, 0.016
"""A tick in the air: ``v <- (1 - DRAG) v - FALL``."""
HAND = (0.175, 1.137)
"""The hands from the feet at the launch, along and up."""
ELEVATION = (0.0, 22.1, 34.8, 50.0)
"""Degrees over the horizon by ``aim_pitch`` from 0 to 1: a cubic Bezier's points (within 0.1 degree)."""
LAG = 14.0
"""From A to the launch."""
THROW_LOSES = 4.0
"""What those cost the swim, which goes on in them."""
THROW_AFTER = 6.0
"""From a throw to the swim's pace again, going on (28 throws); turning back it is the turn's own."""
JUMP_AFTER = 26.0
"""The same after a throw from a full jump."""
EGG = 0.55
"""An egg's middle over the ground it lies on."""
CATCH, CATCH_HIGH = 2.7, 4.9
"""The basket takes an egg whose middle is this near its own, flat, from its foot to this over it (right
for 2,381 of 2,444 throws)."""


@dataclass(frozen=True)
class Throw:
    """The feet at the launch: their speed along the aim, their speed up, how far they rose since A."""

    along: float
    up: float
    rose: float


THROWS = {
    "stand": Throw(0.0, 0.0, 0.0),
    "swim": Throw(0.110, 0.0, 0.0),
    "jump": Throw(0.120, 0.060, 1.17),
}
KINDS = tuple(THROWS)
PITCHES = np.round(np.arange(-0.3, 0.96, 0.05), 2)
"""The ``aim_pitch`` values a throw is tried at."""
HEADINGS = 16
"""The ways a relay is tried in."""
RELAY_GAIN = 6.0
"""A relay is one only if it brings the egg nearer home by so many ticks."""

# The tank, a tick
FILL_SWIM = 1 / 180
"""A squid in our ink, moving or still, carrying or not; there is no wait after a throw."""
FILL_FOOT = 1 / 600
"""A kid, or a squid in the air or on bare ground."""

BASKETS = {1: (-25.5, 18.1, 2.5), 2: (-25.5, 18.1, 2.5)}
"""The basket's middle by tide (1 normal, 2 high); low tide has another one, and no tables yet."""
WATER = {1: 9.0, 2: 15.0}

CARRY, FROM_SWIM, FROM_JUMP, RELAY = range(4)
"""What can be done with an egg in the hands: bank it, throw it in from a swim (or standing) or from a
jump, or throw it nearer home and take it again there."""
FAR = 1e9


def elevation(pitch) -> np.ndarray:
    """The throw's angle over the horizon, radians, at an ``aim_pitch``."""
    u = np.abs(np.asarray(pitch, float))
    a, b, c, d = ELEVATION
    curve = (
        (1 - u) ** 3 * a + 3 * (1 - u) ** 2 * u * b + 3 * (1 - u) * u * u * c + u**3 * d
    )
    return np.sign(pitch) * np.radians(curve)


def flight(pitch, throw: Throw, ticks: int = 80) -> np.ndarray:
    """An egg's way, ``[..., ticks + 1, 2]``: along the aim and up, from the feet at the launch, for every
    ``pitch``."""
    angle = elevation(pitch)
    flat = SPEED * np.cos(angle) - LIFT * np.sin(angle) + ALONG * throw.along
    up = (
        SPEED * np.sin(angle)
        + LIFT * np.cos(angle)
        + min(RISING_MOST, RISING * throw.up)
    )
    x, y = np.full_like(flat, HAND[0]), np.full_like(flat, HAND[1])
    way = [np.stack([x, y], -1)]
    for _ in range(ticks):
        x, y = x + flat, y + up
        flat, up = flat * (1 - DRAG), up * (1 - DRAG) - FALL
        way.append(np.stack([x, y], -1))
    return np.stack(way, -2)


class Stage:
    """The stage's shape: ``heights[z, x, layer]``, highest first, NaN for none; ``walls[z, x]``, a bit for
    each height a steep face passes through; ``grate[z, x]``, where the top surface takes no ink."""

    def __init__(self, heights, walls, grate, origin, cell, slice, y_min, water):
        self.heights, self.walls, self.grate = heights, walls, grate
        self.x0, self.z0 = origin
        self.cell, self.slice, self.y_min, self.water = cell, slice, y_min, water
        self.rows, self.cols = walls.shape

    @classmethod
    def load(cls, path: str | Path, tide: int) -> Stage:
        """From the bot's ``.grid`` file (its layout is in ``grizzco-bot``'s ``terrain.rs``)."""
        data = Path(path).read_bytes()
        nx, nz, layers = struct.unpack_from("<3I", data, 4)
        x0, z0, cell, slice, y_min = struct.unpack_from("<5f", data, 16)
        n = nx * nz
        heights = np.frombuffer(data, "<f4", n * layers, 40).reshape(nz, nx, layers)
        walls = np.frombuffer(data, "<u8", n, 40 + 4 * n * layers).reshape(nz, nx)
        grate = np.frombuffer(data, np.uint8, n, len(data) - n).reshape(nz, nx) > 0
        return cls(heights, walls, grate, (x0, z0), cell, slice, y_min, WATER[tide])

    def cells(self, x, z) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Row and column of each point, clipped to the map, and whether it lies on it."""
        col = np.floor((x - self.x0) / self.cell).astype(int)
        row = np.floor((z - self.z0) / self.cell).astype(int)
        inside = (row >= 0) & (col >= 0) & (row < self.rows) & (col < self.cols)
        return row.clip(0, self.rows - 1), col.clip(0, self.cols - 1), inside

    def under(self, x, y, z) -> np.ndarray:
        """The highest surface at most at ``y``, NaN for none."""
        row, col, inside = self.cells(x, z)
        heights = self.heights[row, col]
        below = heights <= y[..., None]
        first = below.argmax(-1)
        found = np.take_along_axis(heights, first[..., None], -1)[..., 0]
        return np.where(inside & below.any(-1), found, np.nan)

    def face(self, x, z, low, high) -> np.ndarray:
        """Whether a steep face is there between two heights."""
        row, col, inside = self.cells(x, z)
        slices = [
            np.floor((y - self.y_min) / self.slice).clip(0, 63)
            for y in (low + 0.05, high)
        ]
        first, last = (s.astype(np.uint64) for s in slices)
        last = np.maximum(first, last)
        ones = np.uint64(0xFFFFFFFFFFFFFFFF)
        between = (ones << first) & (ones >> (np.uint64(63) - last))
        return ((self.walls[row, col] & between) != 0) & inside

    def on_grate(self, x, y, z) -> np.ndarray:
        """Whether feet at ``y`` stand on a grate there."""
        row, col, _ = self.cells(x, z)
        return self.grate[row, col] & (np.abs(self.heights[row, col, 0] - y) < 0.7)


def read_rooms(
    path: str | Path,
) -> tuple[np.ndarray, list[list[tuple[int, float, float]]]]:
    """What ``grizzco-bot rooms`` wrote: the stage's places ``[n, 3]``, and from each its neighbours, how far
    the feet go there and how high they climb."""
    data = Path(path).read_bytes()
    n = struct.unpack_from("<I", data, 4)[0]
    places = np.frombuffer(data, "<f4", 3 * n, 8).reshape(n, 3).astype(float)
    ways, at = [], 8 + 12 * n
    for _ in range(n):
        count = data[at]
        ways.append(
            [struct.unpack_from("<Hff", data, at + 1 + 10 * k) for k in range(count)]
        )
        at += 1 + 10 * count
    return places, ways


def _straight_ways(stage: Stage, places, ticks, pace, basket) -> None:
    """Shortens ``ticks`` by straight ways over open ground, up to 9 units: the neighbours' go by eight
    directions only."""
    samples = 40
    share = (np.arange(1, samples + 1) / samples)[None]
    for start in range(0, len(places), 64):
        flat = (
            places[start : start + 64, None][:, :, [0, 2]] - places[None][:, :, [0, 2]]
        )
        a, b = np.nonzero(np.hypot(flat[..., 0], flat[..., 1]) < 9)
        a += start
        level = np.abs(places[a, 1] - places[b, 1]) < 5
        a, b = a[level], b[level]
        far = np.hypot(places[a, 0] - places[b, 0], places[a, 2] - places[b, 2])
        x, z = (
            places[a, k][:, None] * (1 - share) + places[b, k][:, None] * share
            for k in (0, 2)
        )
        y = places[a, 1].copy()
        free, on_grate = np.ones(len(a), bool), np.zeros(len(a))
        for k in range(samples):
            ground = stage.under(x[:, k], y + STEP_FREE, z[:, k])
            free &= (ground > stage.water + 0.1) & (ground > y - 1.0)
            free &= ~stage.face(x[:, k], z[:, k], y + 0.6, y + 1.8)
            at_basket = np.hypot(x[:, k] - basket[0], z[:, k] - basket[2]) < 2.1
            free &= ~(at_basket & (np.abs(y - basket[1] + 1.05) < 0.6))
            y = np.where(free, ground, y)
            on_grate += stage.on_grate(x[:, k], y, z[:, k])
        free &= np.abs(y - places[b, 1]) < 0.3
        a, b, slow = a[free], b[free], on_grate[free] / samples
        ticks[a, b] = np.minimum(
            ticks[a, b], far[free] * ((1 - slow) * pace + slow / WALK)
        )


def _ticks_between(stage: Stage, places, ways, pace, bare, basket) -> np.ndarray:
    """The fewest ticks from every place to every other, ``[n, n]``, inf for no way."""
    n = len(places)
    grate = stage.on_grate(places[:, 0], places[:, 1], places[:, 2])
    ticks = np.full((n, n), np.inf, np.float32)
    np.fill_diagonal(ticks, 0)
    for a, neighbours in enumerate(ways):
        for b, far, up in neighbours:
            rise = places[b, 1] - places[a, 1]
            slow = (int(grate[a]) + int(grate[b])) / 2
            t = far * ((1 - slow) * pace + slow / WALK)
            if up > 0 and rise <= STEP_UP:
                t += STEP
            elif up > 0:  # a wall, which on bare ground has to be painted first
                t += max(rise, 1.0) / CLIMB + (25 + 5.5 * rise if bare else 4.0)
            ticks[a, b] = min(ticks[a, b], t)
    _straight_ways(stage, places, ticks, pace, basket)
    for k in range(n):
        np.minimum(ticks, ticks[:, k : k + 1] + ticks[k], out=ticks)
    return ticks


def _nearest_places(stage: Stage, places) -> np.ndarray:
    """The place each surface of each cell belongs to, ``[z, x, layer]``, -1 for none."""
    out = np.full(stage.heights.shape, -1, np.int32)
    x = stage.x0 + (np.arange(stage.cols) + 0.5) * stage.cell
    z = stage.z0 + (np.arange(stage.rows) + 0.5) * stage.cell
    for layer in range(stage.heights.shape[2]):
        for row in range(stage.rows):
            y = stage.heights[row, :, layer]
            far = np.hypot(x[:, None] - places[None, :, 0], z[row] - places[None, :, 2])
            far = far + 4 * np.abs(y[:, None] - places[None, :, 1])
            far = np.where(np.isfinite(far), far, 99)
            nearest = far.argmin(1)
            near = far[np.arange(stage.cols), nearest] < 1.6
            out[row, :, layer] = np.where(near, nearest, -1)
    return out


class _Thrower:
    """Follows throws over the stage."""

    def __init__(self, stage: Stage, places, basket):
        self.stage, self.places, self.basket = stage, places, basket
        self.place_of = _nearest_places(stage, places)
        self.ways = {kind: flight(PITCHES, throw) for kind, throw in THROWS.items()}

    def follow(
        self, kind: str, start, heading
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Throws from places ``start`` along the flat ways ``heading`` ``[len(start), 2]``, each ``[m,
        pitches]``: the tick it is in the basket (inf), the place it lies at (-1) and the tick it does."""
        stage, basket, way = self.stage, self.basket, self.ways[kind]
        shape = len(start), len(PITCHES)
        x0, y0, z0 = (self.places[start, k][:, None] for k in range(3))
        y0 = y0 + THROWS[kind].rose
        flying = np.ones(shape, bool)
        caught, lies, lands = (
            np.full(shape, np.inf),
            np.full(shape, -1),
            np.zeros(shape),
        )
        for t in range(1, way.shape[1]):
            sinking = way[:, t, 1] < way[:, t - 1, 1]
            for part in (0.5, 1.0):  # half ticks, so that no thin floor is stepped over
                at = way[:, t - 1] * (1 - part) + way[:, t] * part
                x, z, y = (
                    x0 + heading[:, :1] * at[:, 0],
                    z0 + heading[:, 1:] * at[:, 0],
                    y0 + at[:, 1],
                )
                over = (y > basket[1]) & (y < basket[1] + CATCH_HIGH)
                got = flying & over & (np.hypot(x - basket[0], z - basket[2]) < CATCH)
                caught[got] = t
                flying &= ~got
                ground = stage.under(x, y, z)
                down = flying & sinking & (y - EGG <= ground)
                row, col, inside = stage.cells(x, z)
                heights = stage.heights[row, col]
                off = np.where(
                    np.isfinite(heights), np.abs(heights - ground[..., None]), 99
                )
                place = self.place_of[row, col, off.argmin(-1)]
                good = down & (ground > stage.water + 0.3) & inside & (place >= 0)
                lies[good], lands[good] = place[good], t
                flying &= ~down
                buried = np.isnan(ground) & np.isfinite(heights[..., 0])
                flying &= ~buried & ~stage.face(x, z, y - 0.3, y) & (y > stage.water)
            if not flying.any():
                break
        return caught, lies, lands


def build(
    stage: Stage, places, ways, basket, bare: bool = False
) -> dict[str, np.ndarray]:
    """The tables :class:`Home` searches on: the places one gets to from the basket and back, the ticks
    between them, home from each, and each one's throws."""
    basket = np.asarray(basket, float)
    pace = 1 / (WALK if bare else SWIM)
    ticks = _ticks_between(stage, places, ways, pace, bare, basket)
    from_basket = np.hypot(places[:, 0] - basket[0], places[:, 2] - basket[2])
    middle = int(np.argmin(from_basket + np.abs(places[:, 1] - basket[1] + 1.1)))
    keep = np.isfinite(ticks[middle]) & np.isfinite(ticks[:, middle])
    places, ticks, from_basket = (
        places[keep],
        ticks[np.ix_(keep, keep)],
        from_basket[keep],
    )
    n = len(places)

    # Home: the nearest place in the basket's reach
    over = places[:, 1] - basket[1]
    in_reach = (
        (from_basket <= BANK_REACH + 0.8) & (over > -BANK_BELOW) & (over < BANK_ABOVE)
    )
    ring = np.flatnonzero(in_reach)
    to_ring = ticks[:, ring] + (np.maximum(from_basket - BANK_REACH, 0) * pace)[ring]
    nearest, home = ring[to_ring.argmin(1)], to_ring.min(1)

    # Throws into the basket
    thrower = _Thrower(stage, places, basket)
    kinds = ("stand",) if bare else KINDS
    toward = basket[[0, 2]] - places[:, [0, 2]]
    toward /= np.maximum(from_basket, 1e-6)[:, None]
    into = {kind: np.full(n, np.inf, np.float32) for kind in KINDS}
    for kind in kinds:
        for a in range(0, n, 128):
            some = np.arange(a, min(n, a + 128))
            some = some[from_basket[some] < 34]
            if len(some):
                into[kind][some] = thrower.follow(kind, some, toward[some])[0].min(1)
    tables = {}
    for name, fly in (
        ("swim", np.minimum(into["swim"], into["stand"])),
        ("jump", into["jump"]),
    ):
        # From each place the nearest one such a throw goes in from
        sites = np.flatnonzero(np.isfinite(fly))
        if len(sites):
            launch = sites[(ticks[:, sites] + 0.3 * fly[sites]).argmin(1)]
            to_launch = ticks[np.arange(n), launch] + (
                THROW_LOSES if len(sites) > 1 else np.inf
            )
        else:
            launch, to_launch = np.zeros(n, int), np.full(n, np.inf)
        tables |= {
            f"fly_{name}": fly,
            f"to_launch_{name}": to_launch,
            f"launch_{name}": launch,
        }

    # Relays: the throw that leaves an egg nearest home
    turns = np.arange(HEADINGS) * (2 * math.pi / HEADINGS)
    headings = np.stack([np.sin(turns), np.cos(turns)], 1)
    best, relay = np.full(n, np.inf), np.full(n, -1)
    relay_ticks, relay_kind = np.zeros(n), np.zeros(n, int)
    for kind in kinds:
        for a in range(0, n, 32):
            some = np.arange(a, min(n, a + 32))
            some = some[(home[some] > 0) & np.isfinite(home[some])]
            if not len(some):
                continue
            tiled = np.tile(headings, (len(some), 1))
            _, lies, lands = thrower.follow(kind, np.repeat(some, HEADINGS), tiled)
            after = JUMP_AFTER * 0.7 if kind == "jump" else 0
            worth = np.where(lies >= 0, home[lies] + 0.3 * lands + after, np.inf)
            worth, lies, lands = (
                v.reshape(len(some), -1) for v in (worth, lies, lands)
            )
            pick = worth.argmin(1)
            rows = np.arange(len(some))
            better = worth[rows, pick] < best[some]
            rows, pick, some = rows[better], pick[better], some[better]
            best[some], relay[some] = worth[rows, pick], lies[rows, pick]
            relay_ticks[some], relay_kind[some] = lands[rows, pick], KINDS.index(kind)
    relay = np.where((relay >= 0) & (home[relay] < home - RELAY_GAIN), relay, -1)
    return dict(
        places=places.astype(np.float32),
        ticks=ticks,
        home=home,
        ring=nearest,
        relay=relay,
        relay_ticks=relay_ticks,
        relay_kind=relay_kind,
        stand=into["stand"],
        **tables,
    )


def _unit(v: np.ndarray, least: float = 0.5) -> np.ndarray:
    """Flat directions, zero where the way is shorter than ``least``."""
    far = np.hypot(v[:, 0], v[:, 1])[:, None]
    return np.where(far > least, v / np.maximum(far, 1e-6), 0)


@dataclass
class _Problem:
    """A set of eggs with every way between them, as plain lists for the search. An egg ``i < n`` lies
    where it fell (or is in the hands), ``n + i`` is the same one after a relay. A source is where the feet
    are when they turn to the next egg: 0 the player, then each egg's bank, its launch from a swim and from
    a jump (``2 n`` each), then the ``n`` relays' launches."""

    n: int
    to_egg: list
    """Ticks from a source to an egg."""
    turn_home: list
    """What turning for home costs at an egg, by the source one came from."""
    to_bank: list
    """Ticks from an egg to the basket's reach."""
    to_launch: list
    """By option: ticks from an egg to where such a throw goes in from."""
    fly: list
    """By option: that throw's ticks in the air."""
    can_relay: list
    relay_ticks: list
    eggs: np.ndarray
    """``[2 n, 3]``: where they lie."""
    banks: np.ndarray
    launches: list
    places: np.ndarray


class Home:
    """The golden egg distance on a stage and tide's tables."""

    def __init__(self, tables: dict[str, np.ndarray], basket, bare: bool = False):
        self.tables, self.basket, self.bare = tables, np.asarray(basket, float), bare
        self.places, self.ticks, self.home = (
            tables["places"],
            tables["ticks"],
            tables["home"],
        )
        self.pace = 1 / (WALK if bare else SWIM)
        self.fill = FILL_FOOT if bare else FILL_SWIM
        self._flat = self.places[:, [0, 2]].astype(float)

    @classmethod
    def load(cls, tide: int, grid, rooms, cache=None, bare: bool = False) -> Home:
        """The tables from ``cache`` (an ``.npz``), else built from the stage's ``grid`` and the places in
        ``rooms`` (some 15 s at high tide, 2 minutes at normal) and kept there. Delete it after changing a
        constant."""
        if tide not in BASKETS:
            raise ValueError("no tables for low tide, which has another basket")
        if cache is not None and Path(cache).exists():
            with np.load(cache) as data:
                tables = {name: data[name] for name in data.files}
        else:
            tables = build(
                Stage.load(grid, tide), *read_rooms(rooms), BASKETS[tide], bare
            )
            if cache is not None:
                np.savez(cache, **tables)
        return cls(tables, BASKETS[tide], bare)

    def place(self, points) -> np.ndarray:
        """The nearest place to each point ``[m, 3]``; for one off the map, the shore's nearest."""
        p = np.asarray(points, np.float32)[:, None]
        a = self.places[None]
        far = np.hypot(p[..., 0] - a[..., 0], p[..., 2] - a[..., 2])
        return (far + 1.5 * np.abs(p[..., 1] - a[..., 1])).argmin(1)

    def _ways(self, here, a, there, b) -> tuple[np.ndarray, np.ndarray]:
        """Ticks from points ``here`` (of places ``a``) to points ``there`` (of ``b``), and the flat
        directions. The table goes from place to place; what the points are off theirs counts along the
        way."""
        way = there[None, :, [0, 2]] - here[:, None, [0, 2]]
        far = np.hypot(way[..., 0], way[..., 1])
        unit = way / np.maximum(far, 1e-6)[..., None]
        off = ((self._flat[a] - here[:, [0, 2]])[:, None] * unit).sum(-1)
        off = off + ((there[:, [0, 2]] - self._flat[b])[None] * unit).sum(-1)
        t = np.maximum(far * self.pace, self.ticks[a[:, None], b] + off * self.pace)
        beside = (far < 2.5) & (np.abs(there[None, :, 1] - here[:, None, 1]) < 0.8)
        return np.where(beside, far * self.pace, t), unit

    def _problem(self, eggs, me, held) -> _Problem:
        table = self.tables
        me = np.asarray(me, float).reshape(1, 3)
        eggs = np.asarray(eggs, float).reshape(-1, 3) - [0, EGG, 0]
        if held:
            eggs = np.concatenate([me, eggs])
        n = len(eggs)
        lying = self.place(eggs)
        relay = table["relay"][lying]
        relayed = np.maximum(relay, 0)
        at = np.concatenate([eggs, self.places[relayed]])
        place = np.concatenate([lying, relayed])
        near = TAKE * self.pace

        # Where each is banked: where it lies when that is in reach
        away = np.hypot(at[:, 0] - self.basket[0], at[:, 2] - self.basket[2])
        over = at[:, 1] - self.basket[1]
        in_reach = (away <= BANK_REACH) & (over > -BANK_BELOW) & (over < BANK_ABOVE)
        in_reach |= self.home[place] <= 0
        bank_place = np.where(in_reach, place, table["ring"][place])
        banks = np.where(in_reach[:, None], at, self.places[bank_place])
        launches = []
        for kind in ("swim", "jump"):
            launch = table[f"launch_{kind}"][place]
            where = np.where((launch == place)[:, None], at, self.places[launch])
            launches.append((where, launch))

        (swim_at, swim_place), (jump_at, jump_place) = launches
        sources = np.concatenate([me, banks, swim_at, jump_at, eggs])
        source_places = [self.place(me), bank_place, swim_place, jump_place, lying]
        to_egg, unit = self._ways(sources, np.concatenate(source_places), at, place)
        to_egg = np.maximum(to_egg - near, 0)

        # Turns: how the feet came to each source against where they go next
        came = [np.zeros((1, 2))]
        came += [(to - at)[:, [0, 2]] for to in (banks, swim_at, jump_at)]
        came = _unit(np.concatenate([*came, (at[n:] - eggs)[:, [0, 2]]]))
        ahead = (came[:, None] * unit).sum(-1)
        moved = to_egg > 0
        turn = TURN / 2 * (np.hypot(came[:, 0], came[:, 1])[:, None] - ahead)
        after_throw = np.where(moved, THROW_AFTER / 2 * (1 + ahead), 0)
        to_egg = to_egg + np.where(moved, turn, 0)
        swims, jumps = slice(1 + 2 * n, 1 + 4 * n), slice(1 + 4 * n, 1 + 6 * n)
        relays = slice(1 + 6 * n, None)
        to_egg[0] += np.where(to_egg[0] > 0, START, 0)
        to_egg[swims] += after_throw[swims]
        to_egg[jumps] += JUMP_AFTER
        jumped = table["relay_kind"][lying] == KINDS.index("jump")
        after_relay = np.where(jumped, JUMP_AFTER, THROW_AFTER / 2)[:, None]
        to_egg[relays] += after_relay * (to_egg[relays] > 0)

        homeward = _unit((banks - at)[:, [0, 2]])
        turn_home = np.hypot(homeward[:, 0], homeward[:, 1])[None] - (
            unit * homeward[None]
        ).sum(-1)
        to_bank = np.maximum(self.home[place], (away - BANK_REACH) * self.pace) - near
        to_launch = [table[f"to_launch_{k}"][place] - near for k in ("swim", "jump")]
        fly = [table["fly_swim"][swim_place], table["fly_jump"][jump_place]]
        return _Problem(
            n=n,
            to_egg=to_egg.tolist(),
            turn_home=(TURN / 2 * turn_home).tolist(),
            to_bank=np.where(in_reach, 0, np.maximum(to_bank, 0)).tolist(),
            to_launch=[None, *(np.maximum(t, 0).tolist() for t in to_launch)],
            fly=[None, *(t.tolist() for t in fly)],
            can_relay=[bool(x >= 0) for x in relay],
            relay_ticks=table["relay_ticks"][lying].tolist(),
            eggs=at,
            banks=banks,
            launches=launches,
            places=place,
        )

    def _search(
        self, p: _Problem, tank, held, width, order=None, options=range(4), most=5
    ) -> tuple[float, tuple, tuple]:
        """The quickest way found by a beam of ``width``: its ticks, its ``(option, egg, wait)`` one by one
        and the tick each egg is in at. ``order``: the eggs in this order only; ``most``: how many of the
        nearest are tried next.

        A state is one that has just taken an egg: ``(rank, t, egg, left, tank, turn, how, homes, scoop)``,
        with ``left`` the eggs still out as bits, ``turn`` what turning for home costs there and ``scoop``
        the ticks until the egg is in hand."""
        n, to_bank, to_launch, fill = p.n, p.to_bank, p.to_launch, self.fill
        everything = (1 << n) - 1
        done = (FAR, (), ())

        def nearest(source, left):
            row = p.to_egg[source]
            return sorted(
                (j for j in range(2 * n) if left >> j & 1), key=row.__getitem__
            )[:most]

        beam = []
        for j in [0] if held else [order[0]] if order else nearest(0, everything):
            t = 0.0 if held else p.to_egg[0][j]
            turn, scoop = (0.0, 0.0) if held else (p.turn_home[0][j], SCOOP)
            ink = min(1.0, tank + t * fill)
            beam.append((t, t, j, everything & ~(1 << j), ink, turn, (), (), scoop))
        while beam:
            found = {}
            for _, t, i, left, ink, turn, how, homes, scoop in beam:
                for option in options:
                    wait, still = 0.0, left
                    if option == CARRY:
                        go = to_bank[i] + (turn if to_bank[i] else 0)
                        at = in_at = t + max(scoop, go) + BANK
                        free = t + scoop + BANK
                        source = 1 + i
                        ink_left = min(1.0, ink + (at - t) * fill)
                    else:
                        if option == RELAY:
                            # Nor one that a throw from here at once would bank
                            if (
                                i >= n
                                or not p.can_relay[i]
                                or to_launch[FROM_JUMP][i] <= SCOOP + LAG
                            ):
                                continue
                            go, source = 0.0, 1 + 6 * n + i
                            still = left | 1 << (n + i)
                        else:
                            go = to_launch[option][i]
                            if go == math.inf:
                                continue
                            if (
                                option == FROM_JUMP
                                and to_launch[FROM_SWIM][i] <= go + 1.0
                            ):
                                continue  # a swim's throw does, and costs less after it
                            go += turn if go > THROW_LOSES else 0
                            source = 1 + 2 * n * option + i
                        at = t + max(scoop + LAG, go)
                        ink_then = (
                            min(1.0, ink + (at - LAG - t) * fill) + LAG * FILL_FOOT
                        )
                        if ink_then < NEED:
                            wait = (NEED - ink_then) / fill
                            at += wait
                            ink_then = NEED
                        in_air = 30 if option == FROM_JUMP else 12
                        ink_left = ink_then - COST - in_air * (fill - FILL_FOOT)
                        free = at
                        in_at = at + (
                            p.relay_ticks[i] if option == RELAY else p.fly[option][i]
                        )
                    homes_now = homes if option == RELAY else (*homes, in_at)
                    how_now = (*how, (option, i, wait))
                    if not still:
                        end = max(homes_now)
                        if end < done[0]:
                            done = (end, how_now, homes_now)
                        continue
                    if order:
                        following = [next(x for x in order if still >> x & 1)]
                    else:
                        following = nearest(source, still)
                    for j in following:
                        # An egg leaves the hands only in reach of the basket (or of the launch),
                        # and the next one is that far from there, however early the feet turned
                        soonest = free
                        if option == CARRY:
                            soonest += max(0.0, to_bank[j])
                        elif option != RELAY:
                            soonest += max(0.0, to_launch[option][j] - THROW_LOSES)
                        then = max(at + p.to_egg[source][j], soonest)
                        if option != CARRY:
                            then += 2
                        if option == RELAY and j == n + i:
                            then = max(then, in_at)
                        if then >= done[0]:
                            continue
                        out = still & ~(1 << j)
                        key = (j, out, int(ink_left * 4))
                        if key in found and then >= found[key][1]:
                            continue
                        to_come = sum(
                            max(33.0, 1.6 * to_bank[y])
                            for y in range(2 * n)
                            if out >> y & 1
                        )
                        found[key] = (
                            then + to_come + max(scoop, to_bank[j]),
                            then,
                            j,
                            out,
                            min(1.0, ink_left + (then - at) * fill),
                            p.turn_home[source][j],
                            how_now,
                            homes_now,
                            SCOOP,
                        )
            beam = list(found.values())
            if len(beam) > width:
                beam = heapq.nsmallest(width, beam, key=lambda state: state[0])
        return done

    def seconds(self, place, n: int = 3, tank: float = 1.0) -> float:
        """The fewest seconds until ``n`` eggs that fall at a place are in the basket, the player beside
        them."""
        place = np.asarray(place, float)
        problem = self._problem([place] * n, place - [0, EGG, 0], 0)
        return self._search(problem, tank, 0, 60)[0] / 60

    def plan(
        self, eggs, me, tank=1.0, held=0, width=300, options=range(4)
    ) -> tuple[float, list]:
        """The seconds and the steps, by a wide search: ``("swim", to)``, ``("scoop", egg)``, ``("throw",
        kind, "basket" or where it lies)``, ``("bank",)``, ``("refill", seconds)``."""
        problem = self._problem(eggs, me, held)
        ticks, how, _ = self._search(problem, tank, held, width, options=options)
        return ticks / 60, self._steps(problem, how, held)

    def _steps(self, p: _Problem, how, held) -> list[tuple]:
        def spot(point):
            return tuple(round(float(x), 1) for x in point)

        def swim(to, start):
            way = to - start
            return [("swim", spot(to))] if np.hypot(way[0], way[2]) > 0.5 else []

        steps = []
        for k, (option, i, wait) in enumerate(how):
            egg = p.eggs[i]
            if not (held and k == 0):
                name = i - held if i < p.n else ("relayed", i - p.n - held)
                steps += [("swim", spot(egg)), ("scoop", name)]
            if wait > 3:
                steps.append(("refill", round(wait / 60, 2)))
            if option == CARRY:
                steps += [*swim(p.banks[i], egg), ("bank",)]
            elif option == RELAY:
                kind = KINDS[self.tables["relay_kind"][p.places[i]]]
                steps.append(("throw", kind, spot(p.eggs[p.n + i])))
            else:
                where, launch = p.launches[option - 1]
                standing = np.isfinite(self.tables["stand"][launch[i]])
                kind = (
                    "jump" if option == FROM_JUMP else "stand" if standing else "swim"
                )
                steps += [*swim(where[i], egg), ("throw", kind, "basket")]
        return steps

    def haul(self, eggs, me, tank=1.0, held=0, left=None) -> dict:
        """``all``: seconds until every egg is home; ``each``: that an egg; ``near`` and ``far``: how many are
        home before ``left`` seconds are gone, the nearest or the farthest first; ``next``: the first
        step."""
        m = len(eggs) + bool(held)
        if not m:
            return {"all": 0.0, "each": 0.0, "near": 0, "far": 0, "next": None}
        p = self._problem(eggs, me, held)
        width = max(8, 26 - 3 * p.n)
        ticks, how, _ = self._search(p, tank, held, width, most=4 if m < 5 else 3)
        out = {"all": ticks / 60, "each": ticks / 60 / m, "near": m, "far": m}
        if left is not None and ticks > left * 60:
            by = sorted(range(1 if held else 0, p.n), key=p.to_bank.__getitem__)
            for name, eggs_first in (("near", by), ("far", by[::-1])):
                order = ([0] if held else []) + eggs_first
                homes = self._search(
                    p, tank, held, 3, order, (CARRY, FROM_SWIM, FROM_JUMP)
                )[2]
                out[name] = sum(t <= left * 60 for t in homes)
        out["next"] = self._steps(p, how[:1], held)[0]
        return out


FLOORS = 3
"""The most floors a cell of the map of :func:`home_map` holds."""


def home_map(home: Home, stage: Stage, step: float = 1.0, n: int = 3):
    """Seconds home for ``n`` eggs that lie at each place of the stage: the grid's x and z, and ``[x, z,
    floor, 2]``, each floor's height, the highest first, and the seconds there, NaN for none."""
    low, high = home.places.min(0) - 2, home.places.max(0) + 2
    x, z = (np.arange(math.floor(low[k]), high[k], step) for k in (0, 2))
    out = np.full((len(x), len(z), FLOORS, 2), np.nan, np.float32)
    for i, j in np.ndindex(len(x), len(z)):
        row, col, inside = stage.cells(x[i], z[j])
        floors = stage.heights[row, col]
        floors = floors[floors > stage.water - 0.6] if inside else ()
        for k, y in enumerate(floors[:FLOORS]):
            out[i, j, k] = y, home.seconds((x[i], y, z[j]), n)
    return x, z, out


def write_home_map(path: str | Path, x, z, floors) -> None:
    """As the bot's offline world reads it: u32 ``nx, nz, floors``, f32 ``x0, z0, step``, then
    ``floors``."""
    head = struct.pack("<3I3f", *floors.shape[:3], x[0], z[0], x[1] - x[0])
    Path(path).write_bytes(head + floors.astype("<f4").tobytes())


def data_folder() -> Path:
    """Where the files that come from the game are (``$GRIZZCO_DATA``)."""
    return Path(
        os.environ.get("GRIZZCO_DATA") or Path.home() / ".local/share/grizzco-lab"
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="The seconds home for eggs all over the stage."
    )
    parser.add_argument(
        "rooms", type=Path, help="what `grizzco-bot rooms <out> [tide]` wrote"
    )
    parser.add_argument("out", type=Path, help="the map the bot reads as GB_HOME_TIME")
    parser.add_argument(
        "--grid", type=Path, default=data_folder() / "terrain/Cop_Shakeup.grid"
    )
    parser.add_argument("--tide", type=int, choices=sorted(BASKETS), default=2)
    parser.add_argument(
        "--cache", type=Path, help="the tables' .npz, built when missing"
    )
    parser.add_argument(
        "--step", type=float, default=1.0, help="units between two places asked about"
    )
    parser.add_argument("--eggs", type=int, default=3)
    args = parser.parse_args()
    home = Home.load(args.tide, args.grid, args.rooms, args.cache)
    x, z, floors = home_map(
        home, Stage.load(args.grid, args.tide), args.step, args.eggs
    )
    write_home_map(args.out, x, z, floors)
    quarters = np.nanpercentile(floors[:, :, 0, 1], [25, 50, 75]).round(1)
    print(
        f"{len(home.places)} places; seconds home, quarter, middle, three quarters: {quarters}"
    )


if __name__ == "__main__":
    main()
