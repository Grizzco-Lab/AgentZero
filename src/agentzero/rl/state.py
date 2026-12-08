"""What the game's state gives the policy besides the picture: tokens' raw numbers.

Players, Salmonids and eggs carry a track, their positions some time ago, relative to
the player's position now and the camera now, each point with a mask; everything else
is current only. An object is followed by (``record``, ``activation``). Attacks are
current only: no records means no tokens.
"""

from bisect import bisect_left, bisect_right
from dataclasses import dataclass

import numpy as np

from agentzero.rl import obs as O
from agentzero.rl.reward import FRAMES_PER_S, reticle_angle
from agentzero.rl.rows import UNKNOWN_I16, UNKNOWN_I32, Row
from agentzero.rl.terrain import DIRECTIONS, DISTANCES, camera_yaw

TRACK_S = (0.1, 0.2, 0.4, 0.8, 1.6, 3.2, 6.4)
TRACK_FRAMES = tuple(int(s * FRAMES_PER_S) for s in TRACK_S)
TRACK_DIM = 4 * len(TRACK_S)
"""Each point: three numbers and its mask."""
TRACK_TOLERANCE = 6
"""Frames a point may be off the time it stands for."""
KEEP_FRAMES = TRACK_FRAMES[-1] + 2 * TRACK_TOLERANCE

PLAYERS = 4
SALMONIDS = 16
EGGS = 32
ATTACKS = 32
PLAYER_DIM = 47 + TRACK_DIM
SALMONID_DIM = 16 + TRACK_DIM
EGG_DIM = 16 + TRACK_DIM
ATTACK_DIM = 15
ATTACK_KINDS = 16
ATTACK_STATES = 40
SALMONID_EXTRA = 13
PLAYER_INK = 24
"""The tank among a player's numbers."""
TERRAIN_DIM = 4
TERRAIN_SHAPE = (DIRECTIONS, len(DISTANCES), TERRAIN_DIM)
TERRAIN_HEIGHT = 8.0
"""Units of the ground's height over the feet in the token."""
BEHAVIOURS = 64
"""A Salmonid's later fields; a behaviour's id in one shared table, 0 for none known."""
POINT_A = frozenset({2, 3, 10, 11})
POINT_B = frozenset({1, 2, 3, 8, 10})
"""The attack kinds whose ``a`` or ``b`` is a place in the world (rotated and moved to
the player); the others' are directions or velocities (rotated only)."""
VELOCITY_SCALE = {5: 1 / 30.0, 8: 2.0}
"""A Steelhead's bomb's velocity is in units a second, a Big Shot's shot's a frame."""
KIND_NONE = O.KINDS - 1
EGG_STATES = 8


class History:
    """Where things have been, by key, in row order."""

    def __init__(self):
        self.seen: dict = {}

    def add(self, key, f: int, position: np.ndarray) -> None:
        kept = self.seen.setdefault(key, ([], []))
        kept[0].append(f)
        kept[1].append(position)

    def trim(self, f: int) -> None:
        old = f - KEEP_FRAMES
        for key in [k for k, kept in self.seen.items() if kept[0][-1] < old]:
            del self.seen[key]
        for kept in self.seen.values():
            if kept[0][0] < old - 60:
                cut = bisect_left(kept[0], old)
                del kept[0][:cut], kept[1][:cut]

    def track(self, key, f: int, origin: np.ndarray, rotation: np.ndarray) -> list[float]:
        """The key's points, each relative to ``origin`` in the view's axes, and masks."""
        out = [0.0] * TRACK_DIM
        kept = self.seen.get(key)
        if kept is None:
            return out
        frames, places = kept
        for i, ago in enumerate(TRACK_FRAMES):
            at = bisect_right(frames, f - ago) - 1
            if at >= 0 and f - ago - frames[at] <= TRACK_TOLERANCE:
                v = rotation @ (places[at] - origin) / O.UNITS
                out[4 * i : 4 * i + 4] = float(v[0]), float(v[1]), float(v[2]), 1.0
        return out


class Tracks:
    """Fed every row; the tokens' raw numbers at a decision (:func:`encode`)."""

    def __init__(self):
        self.players = History()
        self.salmonids = History()
        self.eggs = History()

    def update(self, row: Row) -> None:
        for p in row.players or ():
            self.players.add(p.slot, row.f, np.nan_to_num(p.position))
        for s in row.salmonids or ():
            self.salmonids.add((s.record, s.activation), row.f, s.position)
        for e in row.eggs or ():
            self.eggs.add((e.record, e.activation), row.f, e.position)
        self.players.trim(row.f)
        self.salmonids.trim(row.f)
        self.eggs.trim(row.f)


@dataclass
class Tokens:
    """One decision's raw numbers."""

    players: np.ndarray  # [PLAYERS, PLAYER_DIM]
    motions: np.ndarray  # [PLAYERS], O.MOTIONS - 1 empty
    player_mask: np.ndarray  # [PLAYERS]
    salmonids: np.ndarray  # [SALMONIDS, SALMONID_DIM]
    kinds: np.ndarray  # [SALMONIDS], KIND_NONE empty
    eggs: np.ndarray  # [EGGS, EGG_DIM]
    egg_mask: np.ndarray  # [EGGS]
    attacks: np.ndarray  # [ATTACKS, ATTACK_DIM]
    attack_mask: np.ndarray  # [ATTACKS]
    weapon: int = 0
    attack_kinds: np.ndarray | None = None  # [ATTACKS]
    attack_states: np.ndarray | None = None  # [ATTACKS], 0 none
    salmonid_extra: np.ndarray | None = None  # [SALMONIDS, SALMONID_EXTRA]
    behaviours: np.ndarray | None = None  # [SALMONIDS], 0 none
    terrain: np.ndarray | None = None  # [DIRECTIONS, DISTANCES, TERRAIN_DIM]


def empty() -> Tokens:
    return Tokens(
        np.zeros((PLAYERS, PLAYER_DIM), np.float32),
        np.full(PLAYERS, O.MOTIONS - 1, np.int64),
        np.zeros(PLAYERS, np.float32),
        np.zeros((SALMONIDS, SALMONID_DIM), np.float32),
        np.full(SALMONIDS, KIND_NONE, np.int64),
        np.zeros((EGGS, EGG_DIM), np.float32),
        np.zeros(EGGS, np.float32),
        np.zeros((ATTACKS, ATTACK_DIM), np.float32),
        np.zeros(ATTACKS, np.float32),
        0,
        np.zeros(ATTACKS, np.int64),
        np.zeros(ATTACKS, np.int64),
        np.zeros((SALMONIDS, SALMONID_EXTRA), np.float32),
        np.zeros(SALMONIDS, np.int64),
        np.zeros(TERRAIN_SHAPE, np.float32),
    )


def _player(row: Row, p, rotation, camera, origin, threat: np.ndarray, tracks: Tracks) -> list[float]:
    basket = row.basket
    to_basket = rotation @ (basket - origin) / O.UNITS
    forward = -rotation[2]
    held, banked = row.egg_counts[0][0], row.egg_counts[0][1]
    line = row.water_line
    pos = np.nan_to_num(p.position)
    relative = rotation @ (pos - origin) / O.UNITS
    water = ((float(pos[1]) - line) / O.WATER_SCALE, 1.0) if line is not None else (0.0, 0.0)
    values = [
        *to_basket,
        float(np.linalg.norm(basket - origin)) / O.UNITS,
        *relative,
        *np.nan_to_num(p.velocity),
        *np.nan_to_num(p.normal),
        *np.nan_to_num(p.aim),
        0.0 if p.aim_pitch != p.aim_pitch else float(p.aim_pitch),
        *forward,
        *rotation[0],
        (p.hp / 1000.0) if p.hp != UNKNOWN_I32 else 1.0,
        1.0 if p.ink != p.ink else float(p.ink),
        *[float(p.under_feet == v) for v in O.UNDER_FEET],
        float(p.in_enemy_ink == 1),
        float(p.surge_charge == 1),
        (p.missile_lock / 2.0) if p.missile_lock != 0xFF else 0.0,
        float(held > 0 and held != UNKNOWN_I16),
        float(p.motion in O.SQUID),
        (p.splatling_held / O.HOLD_FULL) if p.splatling_held != UNKNOWN_I32 else 0.0,
        (p.splatling_firing / O.FIRING_FULL) if p.splatling_firing != UNKNOWN_I32 else 0.0,
        max(row.timer_frames, 0) / O.TIMER_FULL,
        max(row.wave, 0) / 3.0,
        max(row.quota, 0) / 10.0,
        max(banked, 0) / 10.0,
        *water,
        *threat,
    ]
    return values + tracks.players.track(p.slot, row.f, origin, rotation)


def terrain_numbers(around) -> np.ndarray:
    """:meth:`Terrain.around`'s as a token's numbers: per direction and distance the ground's height
    over the feet, whether there is ground (none is sea), whether it is below the water, and
    whether a wall stands between."""
    known = np.isfinite(around.height)
    height = np.clip(np.nan_to_num(around.height) / TERRAIN_HEIGHT, -2.0, 2.0)
    return np.stack([height, known, around.below_water, around.wall], -1).astype(np.float32)


def encode(row: Row, tracks: Tracks, threat: np.ndarray | None = None, world=None) -> Tokens:
    """``row`` as the tokens' raw numbers. The player's track is in, ``last_action``
    is not: the user's decisions. ``world``: the stage's :class:`Terrain`, none without a map."""
    O._clean_rotation(row)
    out = empty()
    threat = np.zeros(O.THREAT, np.float32) if threat is None else threat
    me = row.player
    origin = np.nan_to_num(me.position) if me is not None else np.zeros(3, np.float32)
    rotation, camera = row.rotation, row.camera_position
    if world is not None and me is not None:
        line = row.water_line
        around = world.around(origin, camera_yaw(rotation), -np.inf if line is None else line)
        out.terrain = terrain_numbers(around)
    for i, p in enumerate((row.players or ())[:PLAYERS]):
        out.players[i] = _player(row, p, rotation, camera, origin, threat, tracks)
        out.player_mask[i] = 1.0
        out.motions[i] = p.motion if p.motion < O.MOTIONS - 1 else O.MOTIONS - 1
    if me is not None and me.main != 0xFFFF:
        out.weapon = (me.main // 10) % O.WEAPONS

    alive = [s for s in row.salmonids or () if any(h > 0 for h in s.hp)]
    alive.sort(key=lambda s: float(np.linalg.norm(s.position - origin)))
    tan_v = row.tan_half_fov if row.tan_half_fov == row.tan_half_fov else 1.0
    aspect = row.aspect if row.aspect == row.aspect else 16 / 9
    for i, s in enumerate(alive[:SALMONIDS]):
        view = rotation @ (s.position - camera)
        d = float(np.linalg.norm(s.position - origin))
        bearing = np.arctan2(view[0], -view[2])
        hp = [max(h, 0) for h in s.hp]
        full = [max(h, 1) for h in s.hp_max]
        on_screen = (
            view[2] < 0
            and abs(view[1] / -view[2]) <= tan_v
            and abs(view[0] / -view[2]) <= tan_v * aspect
        )
        out.salmonids[i] = (
            *(view / O.UNITS),
            d / O.UNITS,
            np.sin(bearing),
            np.cos(bearing),
            (s.position[1] - origin[1]) / 20.0,
            reticle_angle(row, s.position) / np.pi,
            *[h / f for h, f in zip(hp, full)],
            *[h / 5000.0 for h in hp],
            float(on_screen),
            float(d <= 10.0),
            *tracks.salmonids.track((s.record, s.activation), row.f, origin, rotation),
        )
        out.kinds[i] = min(s.kind, O.KINDS - 2)
        if s.forward is not None:
            time_known = s.state_time == s.state_time
            slot = me.slot if me is not None else 0
            # A place: where a Flipper-Flopper or a Drizzler lands, and so on
            aim = (0.0, 0.0, 0.0)
            if s.aim is not None and np.isfinite(s.aim).all():
                aim = rotation @ (s.aim - origin) / O.UNITS
            out.salmonid_extra[i] = (
                *(rotation @ np.nan_to_num(s.forward)),
                (s.state_time / 300.0) if time_known else 0.0,
                float(s.target == slot),
                float(s.target != -128),
                float(s.flags != 0xFF and bool(s.flags & 1)),
                *aim,
                (s.shots[0] / 10.0) if s.shots[0] != 0xFF else 0.0,
                (s.shots[1] / 10.0) if s.shots[1] != 0xFF else 0.0,
                1.0,
            )
            if s.behaviour != 0xFF:
                out.behaviours[i] = min(s.behaviour + 1, BEHAVIOURS - 1)

    near = sorted(row.eggs or (), key=lambda e: float(np.linalg.norm(e.position - origin)))
    for i, e in enumerate(near[:EGGS]):
        view = rotation @ (e.position - camera)
        d = float(np.linalg.norm(e.position - origin))
        bearing = np.arctan2(view[0], -view[2])
        state = [float(e.state == k) for k in range(EGG_STATES)]
        out.eggs[i] = (
            *(view / O.UNITS),
            d / O.UNITS,
            np.sin(bearing),
            np.cos(bearing),
            (e.position[1] - origin[1]) / 20.0,
            reticle_angle(row, e.position) / np.pi,
            *state,
            *tracks.eggs.track((e.record, e.activation), row.f, origin, rotation),
        )
        out.egg_mask[i] = 1.0

    near_attacks = sorted(row.attacks or (), key=lambda a: _away(a.position, origin))
    for i, a in enumerate(near_attacks[:ATTACKS]):
        out.attacks[i] = _attack(a, origin, rotation)
        out.attack_kinds[i] = min(a.kind, ATTACK_KINDS - 1)
        out.attack_states[i] = min(a.state + 1, ATTACK_STATES - 1) if a.state != 0xFF else 0
        out.attack_mask[i] = 1.0
    return out


def _away(position: np.ndarray, origin: np.ndarray) -> float:
    d = float(np.linalg.norm(position - origin))
    return d if d == d else float("inf")


def _vector(value: np.ndarray, is_point: bool, scale: float, origin, rotation) -> tuple:
    """A or b of an attack, relative as the rest, and whether it is known."""
    if not np.isfinite(value).all():
        return 0.0, 0.0, 0.0, 0.0
    v = rotation @ (value - origin) / O.UNITS if is_point else rotation @ value * scale
    return float(v[0]), float(v[1]), float(v[2]), 1.0


def _attack(a, origin: np.ndarray, rotation: np.ndarray) -> list[float]:
    position = np.nan_to_num(a.position)
    view = rotation @ (position - origin) / O.UNITS
    scale = VELOCITY_SCALE.get(a.kind, 1.0)
    return [
        *view,
        float(np.linalg.norm(position - origin)) / O.UNITS,
        *_vector(a.a, a.kind in POINT_A, scale, origin, rotation),
        *_vector(a.b, a.kind in POINT_B, scale, origin, rotation),
        (a.r / 10.0) if a.r == a.r else 0.0,
        float(a.r == a.r),
        (a.state_time / 300.0) if a.state_time == a.state_time else 0.0,
    ]
