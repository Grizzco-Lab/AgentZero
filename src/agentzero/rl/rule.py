"""A rule for the camera and ZR from the game's state: data for the critics, marked as such, which
shows them what aiming pays. Nothing of it goes into the policy, and no evaluation runs with it. Its
target is the nearest alive lesser Salmonid within 15 units, else the nearest boss within 15."""

import numpy as np

from agentzero.rl import reward as W
from agentzero.rl.rows import Row
from agentzero.rl.terrain import DIRECTIONS, Terrain, camera_yaw

GAIN = 5.0
"""Per second: the share of the angle closed."""
YAW_ACTUAL = 2.5
"""The camera's deg/s per gyro deg/s (measured; a positive yaw turns left)."""
PITCH_ACTUAL = -1.0
"""Likewise for pitch (a positive one looks down)."""
CAMERA_CAP = 400.0
"""The camera's deg/s."""
RANGE = 15.0
ZR_WITHIN = 10.0
"""Degrees off the reticle ZR is held at."""
PUSHED = 0.1
"""Of the stick's full push: under this the player does not move."""
AHEAD = 3
"""Of the terrain's distances (1, 2, 4 units), those a push must find dry."""
WATCHED = 1
"""Directions to each side of the push also looked at."""
BACK_ON_LAND = 0.9
"""The stick's push when it steers back."""


def aim(row: Row) -> tuple[float, float, bool] | None:
    """Gyro deg/s of yaw and pitch and ZR at this row, ``None`` with no target."""
    p = row.player
    if p is None or not row.camera_ok:
        return None
    near = [
        (float(np.linalg.norm(s.position - p.position)), s) for s in row.salmonids or () if any(h > 0 for h in s.hp) and s.kind != W.KIND_EEL
    ]
    near = [x for x in near if x[0] <= RANGE]
    pool = [x for x in near if not W.is_boss(x[1].kind)] or near
    if not pool:
        return None
    target = min(pool, key=lambda x: x[0])[1]
    v = row.rotation @ (target.position - row.camera_position)
    bearing = np.degrees(np.arctan2(v[0], -v[2]))
    elevation = np.degrees(np.arctan2(v[1], np.hypot(v[0], v[2])))
    yaw = float(np.clip(-GAIN * bearing, -CAMERA_CAP, CAMERA_CAP)) / YAW_ACTUAL
    pitch = float(np.clip(GAIN * elevation, -CAMERA_CAP, CAMERA_CAP)) / PITCH_ACTUAL
    return yaw, pitch, bool(np.degrees(W.reticle_angle(row, target.position)) <= ZR_WITHIN)


def on_land(row: Row, world: Terrain, lx: float, ly: float) -> tuple[float, float]:
    """The stick as given, unless the terrain has water or sea ahead within a few units: then the
    push nearest it that stays dry, else toward the highest ground. The stick's up is where the
    camera looks, and the terrain's directions go clockwise from there."""
    p, line = row.player, row.water_line
    if p is None or line is None or np.hypot(lx, ly) < PUSHED or not row.camera_ok:
        return lx, ly
    around = world.around(np.nan_to_num(p.position), camera_yaw(row.rotation), line)
    wet = around.below_water[:, :AHEAD].any(1)
    step = 2 * np.pi / DIRECTIONS
    want = int(round(np.arctan2(lx, ly) / step)) % DIRECTIONS
    if not wet[[(want + i) % DIRECTIONS for i in range(-WATCHED, WATCHED + 1)]].any():
        return lx, ly
    dry = np.flatnonzero(~wet)
    if len(dry):
        off = (dry - want + DIRECTIONS // 2) % DIRECTIONS - DIRECTIONS // 2
        go = dry[np.abs(off).argmin()]
    else:
        go = int(np.nan_to_num(around.height[:, AHEAD - 1], nan=-1e9).argmax())
    return BACK_ON_LAND * float(np.sin(go * step)), BACK_ON_LAND * float(np.cos(go * step))
