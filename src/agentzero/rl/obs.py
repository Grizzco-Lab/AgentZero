"""What the policy reads besides the picture: a row as fixed-size arrays.

Everything about other things is relative to the player and the camera, since
aiming is the known hard part: a Salmonid's position in the view's frame, its
bearing and its angle off the reticle from the camera's matrix.
"""

from dataclasses import dataclass

import numpy as np

from agentzero.rl.reward import reticle_angle
from agentzero.rl.rows import UNKNOWN_I16, UNKNOWN_I32, Row

SALMONIDS = 16
EGGS = 8
PLAYER_DIM = 41
ACTION_DIM = 9  # 4 buttons, then 5 continuous numbers
SALMONID_DIM = 16
EGG_DIM = 16
MOTIONS = 390  # the game's 389, then the unknown
KINDS = 33  # the game's 32, then padding
THREAT = 4
WATER = 2
"""The player's height above this wave's water line (:data:`WATER_SCALE`), and
whether the tide was read: 0 in steps from before it was, or with it unknown."""
WATER_SCALE = 10.0
POSITION_SCALE = 100.0
WEAPONS = 128
"""Places of the weapon's embedding: ids go by tens, ``id // 10 % WEAPONS`` (the Salmon
Run pool has 52, with no two on one place). With varied seeds the weapon varies."""
UNDER_FEET = (0, 1, 2, 4, 5)
UNITS = 50.0
"""World units to about 1: a stage is about 100 across."""
HOLD_FULL = 90.0
FIRING_FULL = 50.0
TIMER_FULL = 6000.0
SQUID = (
    set(range(0x91, 0xa5))
    | set(range(0xbf, 0xc2))
    | set(range(0xd1, 0xd4))
    | {0x10f, 0x110, 0x140, 0x149, 0x159, 0x15a}
)
"""The game's own rule, ``gameplay_data::state::motion_is_squid``."""


@dataclass
class Obs:
    """One observation, numpy arrays of fixed size."""

    player: np.ndarray  # [PLAYER_DIM + ACTION_DIM]
    motion: int
    salmonids: np.ndarray  # [SALMONIDS, SALMONID_DIM]
    salmonid_kinds: np.ndarray  # [SALMONIDS], KINDS - 1 for an empty place
    eggs: np.ndarray  # [EGGS, EGG_DIM], all zero for an empty place
    egg_mask: np.ndarray  # [EGGS]
    weapon: int = 0
    threat: np.ndarray | None = None  # [THREAT], reward.Volley's
    water: np.ndarray | None = None  # [WATER]


def _clean(x: float, fallback: float = 0.0) -> float:
    return fallback if x != x else float(x)


def _view(row: Row, world: np.ndarray) -> np.ndarray:
    return row.rotation @ (world - row.camera_position)


def _clean_rotation(row: Row) -> None:
    """A row whose camera did not read has NaNs: a still identity is better."""
    if not np.isfinite(row.rotation).all() or not np.isfinite(row.camera_position).all():
        row.rotation = np.eye(3, dtype=np.float32)
        row.camera_position = (
            row.player.position if row.player is not None else np.zeros(3, np.float32)
        )


def encode(row: Row, last_action: np.ndarray, threat: np.ndarray | None = None) -> Obs:
    """``row``, the first player's, the action held until now and the missiles' clock."""
    _clean_rotation(row)
    p = row.player
    player = np.zeros(PLAYER_DIM + ACTION_DIM, np.float32)
    motion = MOTIONS - 1
    pos = np.zeros(3, np.float32)
    if p is not None:
        pos = np.nan_to_num(p.position)
        basket = row.basket
        to_basket = _view(row, basket) / UNITS
        forward = -row.rotation[2]
        held = row.egg_counts[0][0]
        banked = row.egg_counts[0][1]
        values = [
            *to_basket,
            float(np.linalg.norm(basket - pos)) / UNITS,
            *(pos / POSITION_SCALE),
            *np.nan_to_num(p.velocity),
            *np.nan_to_num(p.normal),
            *np.nan_to_num(p.aim),
            _clean(p.aim_pitch),
            *forward,
            *row.rotation[0],
            (p.hp / 1000.0) if p.hp != UNKNOWN_I32 else 1.0,
            _clean(p.ink, 1.0),
            *[float(p.under_feet == v) for v in UNDER_FEET],
            float(p.in_enemy_ink == 1),
            float(p.surge_charge == 1),
            (p.missile_lock / 2.0) if p.missile_lock != 0xFF else 0.0,
            float(held > 0 and held != UNKNOWN_I16),
            float(p.motion in SQUID),
            (p.splatling_held / HOLD_FULL) if p.splatling_held != UNKNOWN_I32 else 0.0,
            (p.splatling_firing / FIRING_FULL) if p.splatling_firing != UNKNOWN_I32 else 0.0,
            max(row.timer_frames, 0) / TIMER_FULL,
        ]
        # The rest of the first PLAYER_DIM: wave, quota, banked this wave
        values += [
            max(row.wave, 0) / 3.0,
            (max(row.quota, 0)) / 10.0,
            (max(banked, 0)) / 10.0,
        ]
        player[: len(values)] = values
        motion = p.motion if p.motion < MOTIONS - 1 else MOTIONS - 1
    player[PLAYER_DIM:] = last_action

    salmonids = np.zeros((SALMONIDS, SALMONID_DIM), np.float32)
    kinds = np.full(SALMONIDS, KINDS - 1, np.int64)
    alive = [s for s in row.salmonids or () if any(h > 0 for h in s.hp)]
    alive.sort(key=lambda s: float(np.linalg.norm(s.position - pos)))
    tan_v = row.tan_half_fov if row.tan_half_fov == row.tan_half_fov else 1.0
    aspect = row.aspect if row.aspect == row.aspect else 16 / 9
    for i, s in enumerate(alive[:SALMONIDS]):
        v = _view(row, s.position)
        d = float(np.linalg.norm(s.position - pos))
        bearing = np.arctan2(v[0], -v[2])
        hp = [max(h, 0) for h in s.hp]
        full = [max(h, 1) for h in s.hp_max]
        behind = v[2] >= 0
        on_screen = (
            not behind
            and abs(v[1] / -v[2]) <= tan_v
            and abs(v[0] / -v[2]) <= tan_v * aspect
        )
        salmonids[i] = (
            *(v / UNITS),
            d / UNITS,
            np.sin(bearing),
            np.cos(bearing),
            (s.position[1] - pos[1]) / 20.0,
            reticle_angle(row, s.position) / np.pi,
            *[h / f for h, f in zip(hp, full)],
            *[h / 5000.0 for h in hp],
            float(on_screen),
            float(d <= 10.0),
        )
        kinds[i] = min(s.kind, KINDS - 2)

    eggs = np.zeros((EGGS, EGG_DIM), np.float32)
    egg_mask = np.zeros(EGGS, np.float32)
    near = sorted(row.eggs or (), key=lambda e: float(np.linalg.norm(e.position - pos)))
    for i, e in enumerate(near[:EGGS]):
        v = _view(row, e.position)
        d = float(np.linalg.norm(e.position - pos))
        bearing = np.arctan2(v[0], -v[2])
        state = np.zeros(8, np.float32)
        if e.state < 8:
            state[e.state] = 1.0
        eggs[i] = (
            *(v / UNITS),
            d / UNITS,
            np.sin(bearing),
            np.cos(bearing),
            (e.position[1] - pos[1]) / 20.0,
            reticle_angle(row, e.position) / np.pi,
            *state,
        )
        egg_mask[i] = 1.0
    weapon = (p.main // 10) % WEAPONS if p is not None and p.main != 0xFFFF else 0
    threat = np.zeros(THREAT, np.float32) if threat is None else threat
    water = np.zeros(WATER, np.float32)
    line = row.water_line
    if line is not None and p is not None:
        water[:] = (_clean(p.position[1]) - line) / WATER_SCALE, 1.0
    return Obs(player, motion, salmonids, kinds, eggs, egg_mask, weapon, threat, water)


def encode_empty() -> Obs:
    """An observation of nothing, for a first pass through the networks."""
    return Obs(
        np.zeros(PLAYER_DIM + ACTION_DIM, np.float32),
        MOTIONS - 1,
        np.zeros((SALMONIDS, SALMONID_DIM), np.float32),
        np.full(SALMONIDS, KINDS - 1, np.int64),
        np.zeros((EGGS, EGG_DIM), np.float32),
        np.zeros(EGGS, np.float32),
        0,
        np.zeros(THREAT, np.float32),
        np.zeros(WATER, np.float32),
    )
