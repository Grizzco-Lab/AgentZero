"""The ground around the player, from a stage's offline height map.

The map (``<stage>.npz``, from the game's collision mesh, made outside this repository
and never kept in it) is a grid over x and z: ``heights[z, x, layer]``, the surfaces one
can stand on in a cell, highest first, NaN for none; and ``walls[z, x]``, 64 bits, bit
``i`` set when a face too steep to stand on passes through the cell at heights
``y_min + i * slice`` to the next. It holds the stage's own shape only, not what is placed
on it (the basket, for one), nor what moves.

:meth:`Terrain.around` answers for :data:`DIRECTIONS` directions around the camera and
:data:`DISTANCES` distances. Direction 0 is where the camera looks; they go clockwise
seen from above, so 4 is the camera's right.
"""

from dataclasses import dataclass
from pathlib import Path

import numpy as np

DIRECTIONS = 16
DISTANCES = (1.0, 2.0, 4.0, 8.0, 16.0)
RAY_STEP = 0.25
"""Between a ray's samples of the walls; half a cell, so that no cell is stepped over."""
STEP_UP = 1.0
"""The ground at a place is the highest surface at most this above the feet: what one
would stand on arriving there. With none so low, the lowest one above."""
WALL_FROM = 0.6
WALL_TO = 1.8
"""A wall stands between when a steep face passes through this height above the feet at
any point of the straight, level line there, so that a kerb to step on is no wall and
a drop's face below the feet neither."""

SIGHT_STEPS = 48
"""Samples along a line of sight (:meth:`Terrain.hides`): a cell apart at the
farthest places asked about."""
SIGHT_ENDS = (0.5, 0.75)
"""What of it is left out next to the eye and to the place."""

_ANGLES = np.arange(DIRECTIONS) * (2.0 * np.pi / DIRECTIONS)
_SAMPLES = np.arange(1, int(DISTANCES[-1] / RAY_STEP) + 1) * RAY_STEP
_AT_DISTANCE = np.array([int(d / RAY_STEP) - 1 for d in DISTANCES])


def camera_yaw(rotation: np.ndarray) -> float:
    """The camera's yaw from a row's ``rotation`` (world to view, rows): radians, with its
    forward at ``(sin yaw, cos yaw)`` in (x, z)."""
    forward = -rotation[2]
    return float(np.arctan2(forward[0], forward[2]))


@dataclass
class Around:
    """Per direction and distance, all shaped ``(DIRECTIONS, len(DISTANCES))``."""

    height: np.ndarray
    """The ground there relative to the feet; NaN where the map has none, which is sea."""
    below_water: np.ndarray
    """The ground there is below the water line, or there is none."""
    wall: np.ndarray
    """A wall stands between the player and there."""


class Terrain:
    """A stage's height map."""

    def __init__(self, heights, walls, origin, cell, slice, y_min):
        self.heights = np.asarray(heights, np.float32)
        self.walls = np.asarray(walls, np.uint64)
        self.x0, self.z0 = float(origin[0]), float(origin[1])
        self.cell = float(cell)
        self.slice = float(slice)
        self.y_min = float(y_min)
        self.rows, self.cols = self.walls.shape

    @classmethod
    def load(cls, path: str | Path) -> Terrain:
        """The map in an ``.npz``."""
        with np.load(path) as data:
            return cls(*(data[k] for k in ("heights", "walls", "origin", "cell", "slice", "y_min")))

    def _cells(self, x: np.ndarray, z: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Row and column of each point, clipped to the map, and whether it lies on it."""
        col = np.floor((x - self.x0) / self.cell).astype(np.int64)
        row = np.floor((z - self.z0) / self.cell).astype(np.int64)
        inside = (col >= 0) & (col < self.cols) & (row >= 0) & (row < self.rows)
        return row.clip(0, self.rows - 1), col.clip(0, self.cols - 1), inside

    def ground(self, x: np.ndarray, z: np.ndarray, feet: float) -> np.ndarray:
        """The ground at each point for someone with their feet at ``feet`` (see
        :data:`STEP_UP`), in world units; NaN where the map has none."""
        row, col, inside = self._cells(np.asarray(x), np.asarray(z))
        surfaces = self.heights[row, col]
        reachable = surfaces <= feet + STEP_UP  # highest first, NaN compares false
        first = reachable.argmax(-1)
        lowest = np.isfinite(surfaces).sum(-1) - 1  # -1 for none: its NaN at the end
        pick = np.where(reachable.any(-1), first, lowest)
        out = np.take_along_axis(surfaces, pick[..., None], -1)[..., 0]
        return np.where(inside, out, np.nan)

    def hides(self, eye: np.ndarray, places: np.ndarray) -> np.ndarray:
        """bool ``[N]``: whether the stage may stand between an eye and each of the
        ``places`` ``[N, 3]``: somewhere on the line there the highest surface lies
        above it, or a steep face passes through it. A roof one looks under counts as
        well: what this calls hidden may be seen, what it does not is."""
        way = places - eye
        far = np.linalg.norm(way, axis=-1, keepdims=True).clip(1e-6)
        first, last = SIGHT_ENDS[0] / far, 1 - SIGHT_ENDS[1] / far
        line = first + (last - first) * np.linspace(0, 1, SIGHT_STEPS)
        x, y, z = (eye[i] + way[:, i, None] * line for i in range(3))
        row, col, inside = self._cells(x, z)
        slices = np.floor((y - self.y_min) / self.slice).astype(np.int64)
        faces = (self.walls[row, col] >> slices.clip(0, 63).astype(np.uint64)) & np.uint64(1)
        steep = (faces > 0) & (slices >= 0) & (slices < 64)
        return (((self.heights[row, col, 0] > y) | steep) & inside).any(1)

    def steep(self, x: np.ndarray, z: np.ndarray, feet: np.ndarray) -> np.ndarray:
        """bool: whether a wall stands at each point in the way of a body with its feet
        at ``feet``, one for each."""
        row, col, inside = self._cells(x, z)
        low, high = (
            np.floor((feet + h - self.y_min) / self.slice).astype(np.int64).clip(0, 63)
            for h in (WALL_FROM, WALL_TO)
        )
        ones = np.uint64(0xFFFFFFFFFFFFFFFF)
        body = (ones >> (63 - high).astype(np.uint64)) & (ones << low.astype(np.uint64))
        return ((self.walls[row, col] & body) != 0) & inside

    def _body(self, feet: float) -> np.uint64:
        """The bits of the wall mask that a body with its feet at ``feet`` fills."""
        low = int(np.floor((feet + WALL_FROM - self.y_min) / self.slice))
        high = int(np.floor((feet + WALL_TO - self.y_min) / self.slice))
        low, high = max(low, 0), min(high, 63)
        if high < low:
            return np.uint64(0)
        return np.uint64(((1 << (high - low + 1)) - 1) << low)

    def around(self, position, yaw: float, water_line: float) -> Around:
        """The ground around ``position`` (x, y, z, y at the feet), with the camera's
        ``yaw`` (:func:`camera_yaw`) and the wave's water line."""
        px, feet, pz = float(position[0]), float(position[1]), float(position[2])
        angle = yaw - _ANGLES
        dx, dz = np.sin(angle)[:, None], np.cos(angle)[:, None]
        distances = _SAMPLES[_AT_DISTANCE]
        ground = self.ground(px + dx * distances, pz + dz * distances, feet)
        row, col, inside = self._cells(px + dx * _SAMPLES, pz + dz * _SAMPLES)
        hit = ((self.walls[row, col] & self._body(feet)) != 0) & inside
        return Around(
            height=ground - feet,
            below_water=~(ground >= water_line),
            wall=np.logical_or.accumulate(hit, axis=1)[:, _AT_DISTANCE],
        )
