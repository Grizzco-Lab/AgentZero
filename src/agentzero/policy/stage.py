"""The stage known by heart (ev13 from the evening of 26 December).

A policy that backs away from a Salmonid does not see where to. Of the water within five
units of it in ten games, 75% (84% in ten others) had not been in the picture for eight
seconds, or never, and its map could only guess: 0.51 there for 0.72 of what it saw. Three
of the four times it drowned the map had not said so. Who has played a stage a hundred
times need not look round for that: the picture tells them where they stand, and they know
what is behind them.

So does this. Each cell of the trunk's map says which point of the stage it shows, and from
all of them together follows where the camera stands and where it looks (:class:`Placed`).
What the last eight seconds' pictures say of it is joined, and the stage's :class:`Plan`
read from there: where the water begins every way round the player, what is shut and where
the basket is (:class:`Heart`), as sure of it as of the place.
"""

import math
import struct
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from agentzero.policy.around import (
    ASPECT,
    BASKET,
    BASKET_NEAR,
    CLOSE_AT,
    SAID,
    SHUT,
    SPREAD,
    STAND,
    STEP,
    TAN_HALF_FOV,
    TIDES,
    WATER_AT,
    WAYS,
    anew,
    split,
    trail,
)
from agentzero.rl.drill import SHORE, STRIDE
from agentzero.rl.terrain import STEP_UP, WALL_FROM, WALL_TO, Terrain

SIDE = 0.25
"""A block's side (:class:`Blocks`), in the game's units."""

LOOKS = (1.5, 70.0, 0.2)
"""Where a ray begins to look for the stage, how far it goes and its steps."""

NEAR_EYE = 0.05
"""How much of its distance a point that a cell shows may be off for the camera's sake."""

DRIFT = 2.0
"""How many units a second the player's own steps may lead astray where a picture of a
while ago showed them to stand. From the true place a second ago they lead 0.9 astray, of
2.4 gone, and the yaw by 5 degrees; joined with this the place was out by 0.9 to 1.1 in the
middle, with 0.4 by 1.8 to 2.2, and by the newest picture alone by 1.4 to 1.6."""

NOWHERE = 5.0
"""The log of how many units a place may be out that is not known at all."""

FAR_OF_A_TURN = 8.0
"""How many units a radian of the camera's yaw is worth beside a place."""

TURN_OF_FAR = 0.05
"""How many radians the yaw is out for a unit the place is."""

ROUND = ((0.0, 1), (0.6, 6), (1.5, 6))
"""Where the plan is read about the place that is said, in how many units it may be out:
rings and how many places on each."""


def asked(rows: int, columns: int) -> tuple[torch.Tensor, torch.Tensor]:
    """The cells of a picture asked where it was taken, every other one of those that show
    neither the player nor what is written over the picture, and where their middles look:
    right, up and ahead of the camera, one unit long (``[K, 3]``)."""
    side = 2 * ASPECT / columns  # of the picture's half height; the rows are as high
    down = (torch.arange(rows) + 0.5) * side - 1
    right = (torch.arange(columns) + 0.5) * 2 / columns - 1
    down, right = torch.meshgrid(down, right, indexing="ij")
    player = (right.abs() < 0.25) & (down > -0.11) & (down < 0.87)
    written = (down < -0.47) & ((right < -0.5) | (right > 0.65))
    written |= (down > 0.69) & (right < -0.7)
    other = (torch.arange(rows)[:, None] + torch.arange(columns)) % 2 == 0
    cells = torch.nonzero((other & ~player & ~written).flatten())[:, 0]
    rays = [right * TAN_HALF_FOV * ASPECT, -down * TAN_HALF_FOV, torch.ones_like(down)]
    rays = torch.stack(rays, -1).flatten(0, 1)[cells]
    return cells, rays / rays.norm(dim=-1, keepdim=True)


def axes_of(yaw: torch.Tensor, pitch: torch.Tensor) -> torch.Tensor:
    """``[N, 3, 3]``: a camera's right, up and ahead in the world."""
    s, c, up, flat = yaw.sin(), yaw.cos(), pitch.sin(), pitch.cos()
    none = torch.zeros_like(s)
    right = torch.stack([-c, none, s], -1)
    over = torch.stack([-s * up, flat, -c * up], -1)
    ahead = torch.stack([s * flat, up, c * flat], -1)
    return torch.stack([right, over, ahead], 1)


def stand(points: torch.Tensor, rays: torch.Tensor, pitch: torch.Tensor, use=None):
    """Where a camera that looks ``pitch`` ``[N]`` (radians) up stands if its cells, along
    ``rays`` ``[(N,) cells, 3]`` (:func:`asked`), show ``points`` ``[N, cells, 5]``
    (:class:`Placed`): its place ``[N, 3]``, its yaw, the share of the cells that agree and
    how far out the rest leave them ``[N]``. The two clouds of points are laid over one
    another, in sums alone; a cell that then lies far out counts less, round after round.
    With four cells in ten wrong and the rest two units off it is found to 0.4 units."""
    x, y, z, far, out = points.unbind(-1)
    far, sin, cos = far.exp(), pitch.sin()[:, None], pitch.cos()[:, None]
    right = rays[..., 0] * far
    up = (rays[..., 1] * cos + rays[..., 2] * sin) * far
    ahead = (rays[..., 2] * cos - rays[..., 1] * sin) * far
    own = out.exp().square() + (NEAR_EYE * far).square()
    base = (torch.ones_like(own) if use is None else use) / own
    weight = base

    def mean(v):
        return (weight * v).sum(1, True) / weight.sum(1, True).clamp(min=1e-9)

    for k in range(12):
        mx, my, mz, mr, mu, ma = (mean(v) for v in (x, y, z, right, up, ahead))
        dx, dz, dr, da = x - mx, z - mz, right - mr, ahead - ma
        yaw = torch.atan2(
            (weight * (dx * da + dz * dr)).sum(1), (weight * (dz * da - dx * dr)).sum(1)
        )
        s, c = yaw.sin()[:, None], yaw.cos()[:, None]
        ex, ey, ez = mx + mr * c - ma * s, my - mu, mz - mr * s - ma * c
        off = (x - ex + right * c - ahead * s).square() + (y - ey - up).square()
        off = off + (z - ez - right * s - ahead * c).square()
        wide = 4 * max(1.0, 64 * 0.6**k)
        weight = base / (1 + off / own / wide).square()
    agree = (base * own / (1 + off / own / 4).square()).sum(1)
    agree = agree / (base * own).sum(1).clamp(min=1e-9)
    left = (weight * off).sum(1) / weight.sum(1).clamp(min=1e-9)
    return torch.cat([ex, ey, ez], 1), yaw, agree, left.sqrt()


class Blocks(nn.Module):
    """A stage as blocks of :data:`SIDE`, for what a camera's rays meet in it, with its
    tides: the water's ``levels`` and where the ``baskets`` are at each."""

    def __init__(self, blocks: np.ndarray, low, levels, baskets):
        super().__init__()  # [up, z, x]
        self.register_buffer("blocks", torch.from_numpy(blocks), persistent=False)
        for name, value in (("low", low), ("levels", levels), ("baskets", baskets)):
            value = torch.as_tensor(value, dtype=torch.float32)
            self.register_buffer(name, value, persistent=False)

    @classmethod
    def make(cls, terrain: Terrain, triangles: Path, levels, baskets) -> Blocks:
        """From the ground one can stand on and the triangles that stop shots (``GBTS``, a
        u32 count, nine f32 each: the bot's, derived from the game)."""
        raw = Path(triangles).read_bytes()
        (count,) = struct.unpack_from("<I", raw, 4)
        corners = np.frombuffer(raw[8:], "<f4").reshape(count, 3, 3).astype(float)
        low = np.array([terrain.x0, -2.0, terrain.z0])
        size = np.array(
            [terrain.cols * terrain.cell, 42.0, terrain.rows * terrain.cell]
        )
        many = np.ceil(size / SIDE).astype(int)
        out = np.zeros(many[[1, 2, 0]], bool)

        def fill(p):
            i = np.floor((p - low) / SIDE).astype(int)
            x, y, z = i[((i >= 0) & (i < many)).all(1)].T
            out[y, z, x] = True

        for a, b, c in corners:
            u, v = b - a, c - a
            longest = max(np.linalg.norm(w) for w in (u, v, u - v))
            r, s = np.meshgrid(*[np.linspace(0, 1, int(longest / SIDE / 0.6) + 3)] * 2)
            inside = r + s <= 1 + 1e-9
            fill(a + r[inside][:, None] * u + s[inside][:, None] * v)
        row, column, layer = np.nonzero(np.isfinite(terrain.heights))
        high = terrain.heights[row, column, layer]
        for dx in (0.25, 0.75):
            for dz in (0.25, 0.75):
                x = terrain.x0 + (column + dx) * terrain.cell
                z = terrain.z0 + (row + dz) * terrain.cell
                fill(np.stack([x, high, z], 1))
        return cls(out, low, levels, baskets)

    def save(self, path: Path) -> None:
        blocks = self.blocks.cpu().numpy()
        more = {k: getattr(self, k).cpu().numpy() for k in ("low", "levels", "baskets")}
        packed = np.packbits(blocks, axis=2)
        np.savez_compressed(path, blocks=packed, wide=blocks.shape[2], **more)

    @classmethod
    def load(cls, path: Path) -> Blocks:
        with np.load(path) as z:
            blocks = np.unpackbits(z["blocks"], axis=2, count=int(z["wide"])) > 0
            return cls(blocks, z["low"], z["levels"], z["baskets"])

    def full(self, places: torch.Tensor) -> torch.Tensor:
        """bool: whether each of the places ``[..., 3]`` (x, y, z) is in a block."""
        i = ((places - self.low) / SIDE).floor().long()
        many = torch.tensor(self.blocks.shape, device=i.device)[[2, 0, 1]]
        inside = ((i >= 0) & (i < many)).all(-1)
        x, y, z = torch.minimum(i.clamp(min=0), many - 1).unbind(-1)
        return self.blocks[y, z, x] & inside

    def meets(self, eye: torch.Tensor, rays: torch.Tensor, level: torch.Tensor):
        """How far along each of the ``rays`` ``[N, R, 3]`` from the ``eye`` ``[N, 3]`` of
        a camera the stage is met or the water that stands at ``level`` ``[N]`` (inf:
        neither), and whether it is the water."""
        first, last, step = LOOKS
        steps = torch.arange(first, last, step, device=rays.device)
        down = rays[..., 1]
        water = (level - eye[:, 1])[:, None] / down.clamp(max=-1e-4)
        water = torch.where((down < -1e-4) & (water > 0), water, math.inf)
        far = torch.full_like(water, math.inf)
        for some in steps.split(32):
            hit = self.full(eye[:, None, None] + rays[:, :, None] * some[:, None])
            new = hit.any(-1) & torch.isinf(far)
            far = torch.where(new, some[hit.float().argmax(-1)], far)
        return torch.minimum(far, water), water < far


class Placed(nn.Module):
    """Where a picture shows the player to stand (:data:`~agentzero.policy.around.STAND`),
    on the stage its policy knows. Each of the cells :func:`asked` says which point of the
    stage it shows and how far off that is, and :func:`stand` lays the two clouds of points
    over one another: a Salmonid, the water or a stage of which nothing is known fits
    nowhere, and it says so."""

    def __init__(
        self, channels: int, grid: tuple[int, int], hidden: int = 512, deep: int = 3
    ):
        super().__init__()
        self.register_load_state_dict_pre_hook(anew)
        cells, rays = asked(*grid)
        self.register_buffer("cells", cells, persistent=False)
        self.register_buffer("rays", rays, persistent=False)
        self.norm = nn.LayerNorm(channels)
        self.first = nn.Linear(2 * channels, hidden)  # the cell, and the picture's mean
        self.body = nn.ModuleList(
            nn.Sequential(
                nn.LayerNorm(hidden),
                nn.Linear(hidden, hidden),
                nn.GELU(),
                nn.Linear(hidden, hidden),
            )
            for _ in range(deep)
        )
        self.out = nn.Sequential(nn.LayerNorm(hidden), nn.GELU(), nn.Linear(hidden, 5))
        self.tide = nn.Linear(channels, TIDES)
        self.sure = Sure(3)
        start = torch.tensor([0.0, 10.0, 0.0, math.log(12.0), 1.0])
        self.register_buffer("start", start, persistent=False)
        scale = torch.tensor([20.0, 5.0, 20.0, 1.0, 1.0])
        self.register_buffer("scale", scale, persistent=False)

    def points(self, cells: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Which point of the stage each of the cells ``[N, K, C]`` of a picture shows,
        ``[N, K, 5]``: x, y and z, the log of how far off, and the log of how many units it
        may be out; and which tide it is, ``[N, TIDES]`` logits."""
        x = self.norm(cells)
        mean = x.mean(1)
        x = self.first(torch.cat([x, mean[:, None].expand_as(x)], -1))
        for layer in self.body:
            x = x + layer(x)
        said = self.start + self.scale * self.out(x).float()
        said = torch.cat([said[..., :4], said[..., 4:].clamp(-3, 4)], -1)
        return said, self.tide(mean).float()

    def camera(self, points: torch.Tensor, pitch: torch.Tensor, rays=None):
        """The camera's place ``[N, 3]`` and yaw ``[N]`` by what the cells show, and the
        log of how many units that may be out."""
        eye, yaw, agree, left = stand(
            points, self.rays if rays is None else rays, pitch
        )
        own = points[..., 4].median(1)[0]
        return eye, yaw, self.sure(torch.stack([own, agree, (left + 0.1).log()], -1))

    def forward(self, cells: torch.Tensor, pose: torch.Tensor) -> torch.Tensor:
        """``[N, STAND]`` for the trunk's maps ``[N, C, rows, columns]`` and the camera's
        pose. What reads it does not teach it."""
        with torch.no_grad():
            some = cells.flatten(2)[:, :, self.cells].transpose(1, 2).float()
            points, tide = self.points(some)
            eye, yaw, out = self.camera(points, torch.deg2rad(pose[:, 0]))
            return standing_at(eye, yaw, out, tide, pose)


def standing_at(eye, yaw, out, tide, pose) -> torch.Tensor:
    """:data:`~agentzero.policy.around.STAND` of who stands before a camera at ``eye``."""
    sin, cos = yaw.sin(), yaw.cos()
    behind, high = pose[:, 1], pose[:, 2]
    feet = [eye[:, 0] + behind * sin, eye[:, 1] - high, eye[:, 2] + behind * cos]
    return torch.cat([torch.stack([*feet, sin, cos, out], -1), tide], -1)


class Sure(nn.Module):
    """The log of how many units a place may be out, of some numbers that tell."""

    def __init__(self, count: int):
        super().__init__()
        self.of = nn.Linear(count, 1)
        nn.init.zeros_(self.of.weight)
        nn.init.ones_(self.of.bias)

    def forward(self, tells: torch.Tensor) -> torch.Tensor:
        with torch.autocast(tells.device.type, enabled=False):
            return self.of(tells.float())[..., 0].clamp(-2, NOWHERE - 1)

    @staticmethod
    def loss(said: torch.Tensor, off: torch.Tensor) -> torch.Tensor:
        """Least where it says the mean of how far out it is."""
        return (off * (-said).exp() + said).mean()


def shown(camera: torch.Tensor, rays: torch.Tensor, blocks: Blocks):
    """What a ``camera`` ``[N, 9]`` (:class:`~agentzero.policy.lessons.Truth`) sees along
    ``rays`` ``[(N,) K, 3]``: where it is itself ``[N, 3]``, the points of the stage ``[N, K,
    3]``, how far off they are, and which of them are (bool; water and sky are none)."""
    with torch.autocast(camera.device.type, enabled=False):
        axes = axes_of(camera[:, 3], camera[:, 4])
        right, up, behind = camera[:, 5:8, None].unbind(1)
        eye = camera[:, :3] + right * axes[:, 0] + up * axes[:, 1] - behind * axes[:, 2]
        looks = torch.matmul(rays, axes)
        far, water = blocks.meets(eye, looks, camera[:, 8])
        there = far.isfinite() & ~water
        far = far.clamp(max=99)
        return eye, eye[:, None] + looks * far[..., None], far, there


def stage_loss(
    placed: Placed,
    cells: torch.Tensor,
    camera: torch.Tensor,
    blocks: Blocks,
    levels: torch.Tensor,
    rays: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """What the cells ``[N, K, C]`` (:func:`asked`; others: with their ``rays`` ``[N, K,
    3]``) ought to have said: which point of the stage each shows by the ``camera``'s true
    place ``[N, 9]`` (:class:`~agentzero.policy.lessons.Truth`), how far out that is and
    which of the tides' ``levels`` it is. And how far out the place itself is ``[M]``, for
    the pictures it is known of."""
    known = torch.nonzero(camera.isfinite().all(1))[:, 0]
    if not len(known):
        return cells.new_zeros(()), cells.new_zeros(0)
    camera, cells = camera[known].float(), cells[known]
    rays = placed.rays[None] if rays is None else rays[known]
    eye, true, far, there = shown(camera, rays, blocks)
    points, tide = placed.points(cells)
    out = points[..., 4]
    off = (points[..., :3] - true).norm(dim=-1)
    # what shows no point of the stage may say so
    each = out + torch.where(there, off, off.detach().clamp(min=20)) * (-out).exp()
    each = each + there * (points[..., 3] - far.log()).abs()
    level = (levels[None] - camera[:, 8:]).abs()
    near = level.min(1)
    which = torch.where(near.values < 0.5, near.indices, -100)
    loss = each.mean() + F.cross_entropy(tide, which, reduction="sum") / len(tide)
    found, _, sure = placed.camera(points.detach(), camera[:, 4], rays)
    out = (found - eye)[:, [0, 2]].norm(dim=-1)
    return loss + Sure.loss(sure, out.clamp(max=60)), out


class Plan(nn.Module):
    """A stage's ground and walls (:class:`~agentzero.rl.terrain.Terrain`), the tides'
    ``levels`` and where the basket is at each (``baskets``), read for many places at once.
    They are kept with the policy's weights; none before it is taught a stage."""

    KEEPS = ("ground", "walls", "frame", "levels", "baskets")

    def __init__(self):
        super().__init__()
        for name in self.KEEPS:
            kind = torch.int64 if name == "walls" else torch.float32
            self.register_buffer(name, torch.zeros(0, dtype=kind))
        self.register_load_state_dict_pre_hook(as_large)

    @property
    def known(self) -> bool:
        return self.ground.numel() > 0

    def learn(self, terrain: Terrain, levels, baskets) -> None:
        """Takes a stage in."""
        at = (terrain.x0, terrain.z0, terrain.cell, terrain.slice, terrain.y_min)
        for name, value in (
            ("ground", np.nan_to_num(terrain.heights, nan=-99.0)),
            ("walls", terrain.walls.astype(np.int64)),
            ("frame", np.array(at)),
            ("levels", levels),
            ("baskets", baskets),
        ):
            old = getattr(self, name)
            new = torch.as_tensor(np.asarray(value), device=old.device).to(old.dtype)
            setattr(self, name, new)

    def at(self, x: torch.Tensor, z: torch.Tensor, feet: torch.Tensor):
        """The ground at places for someone with their feet at ``feet`` (-99: none), and
        whether a wall stands there in the way of their body; all of one shape."""
        rows, columns = self.walls.shape
        x0, z0, cell, slice_, y_min = self.frame
        column = ((x - x0) / cell).floor().long()
        row = ((z - z0) / cell).floor().long()
        inside = (column >= 0) & (column < columns) & (row >= 0) & (row < rows)
        place = row.clamp(0, rows - 1) * columns + column.clamp(0, columns - 1)
        layers = self.ground.view(-1, self.ground.shape[-1])[place]  # highest first
        there = layers > -99
        near = there & (layers <= feet[..., None] + STEP_UP)
        lowest = there.sum(-1).clamp(min=1) - 1
        pick = torch.where(near.any(-1), near.float().argmax(-1), lowest)
        ground = layers.gather(-1, pick[..., None])[..., 0]
        low, high = (
            ((feet + h - y_min) / slice_).floor().long().clamp(0, 62)
            for h in (WALL_FROM, WALL_TO)
        )
        body = (torch.ones_like(low) << (high + 1)) - (torch.ones_like(low) << low)
        wall = (self.walls.view(-1)[place] & body) != 0
        return torch.where(inside, ground, -99.0), wall & inside

    def round(
        self,
        x: torch.Tensor,
        y: torch.Tensor,
        z: torch.Tensor,
        yaw: torch.Tensor,
        level,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """bool ``[N, WAYS, 6]`` and ``[N, WAYS, 4]``: whether there is water at each of
        :data:`~agentzero.policy.around.WATER_AT` each way round those who stand at ``x, y,
        z`` with the camera's ``yaw`` (``[N]`` each) while the water stands at ``level``,
        and whether the way is shut by each of :data:`~agentzero.policy.around.CLOSE_AT`
        (:func:`agentzero.rl.drill.free`)."""
        way = yaw[:, None] - torch.arange(WAYS, device=x.device) * 2 * math.pi / WAYS
        steps = torch.arange(1, int((CLOSE_AT[-1] + 1) / STRIDE) + 1, device=x.device)
        far = torch.cat([x.new_tensor(WATER_AT), steps * STRIDE])
        px = x[:, None, None] + way.sin()[..., None] * far
        pz = z[:, None, None] + way.cos()[..., None] * far
        feet, level = y[:, None, None].expand_as(px), level[:, None, None]
        ground, wall = self.at(px, pz, feet)
        count = len(WATER_AT)
        water = ground[..., :count] < level
        ground, wall = ground[..., count:], wall[..., count:]
        before = torch.cat([feet[..., :1], ground[..., :-1]], -1)
        bad = (ground <= level + 0.1) | (ground - before > STEP_UP) | wall
        first = bad.float().cumsum(-1).eq(0).sum(-1)  # steps one can take
        room = (first * STRIDE - SHORE).clamp(min=0)
        return water, room[..., None] + SHORE < x.new_tensor(CLOSE_AT)

    def basket(self, x, z, yaw, tide) -> torch.Tensor:
        """``[N, WAYS, 2]``: whether each way is the basket's, near and far, as the lessons
        say it (:func:`~agentzero.policy.lessons.targets_of`), at the ``tide`` ``[N]``."""
        place = self.baskets[tide]
        dx, dz = place[:, 0] - x, place[:, 2] - z
        way = torch.rad2deg(yaw - torch.atan2(dx, dz))
        ways = torch.arange(WAYS, device=x.device) * 360.0 / WAYS
        off = (way[:, None] - ways + 180) % 360 - 180
        there = torch.exp(-0.5 * (off / SPREAD).square())
        near = (torch.hypot(dx, dz) < BASKET_NEAR)[:, None]
        return torch.stack([there * near, there * ~near], -1)


def as_large(plan: Plan, state: dict, prefix: str, *_) -> None:
    """A plan loads whatever stage was kept, however large."""
    for name in plan.KEEPS:
        if (kept := state.get(prefix + name)) is not None:
            setattr(plan, name, torch.zeros_like(kept, device=plan.ground.device))


class Heart(nn.Module):
    """What one who knows the stage knows is round them, whether they see it or not: the
    places where a window's pictures show the player to stand, carried to now by their own
    steps and joined, and the :class:`Plan` read there and about there, as far about as the
    place may be out. What it adds to the memory's map, and to what the memory reads, is
    nothing at first."""

    SAYS = (*range(len(WATER_AT)), *range(SAID)[SHUT], *range(SAID)[BASKET])
    """Which of a way's answers it gives."""

    SOME = 256
    """Windows read at a time."""

    def __init__(self, hidden: int):
        super().__init__()
        self.register_load_state_dict_pre_hook(anew)
        self.plan = Plan()
        self.sure = Sure(4)
        self.enter = nn.Linear(len(self.SAYS) + 1, hidden)
        self.share = nn.Parameter(torch.zeros(len(self.SAYS)))
        nn.init.zeros_(self.enter.weight)
        nn.init.zeros_(self.enter.bias)
        places = [
            (far, (k + far) * 2 * math.pi / count, (-1) ** k * (far > 0))
            for far, count in ROUND
            for k in range(count)
        ]
        self.register_buffer("places", torch.tensor(places), persistent=False)

    def where(self, rays: torch.Tensor):
        """Where a window's pictures (``[N, T, RAYS]``, the newest last) say the player
        stands now, ``[N, 3]``, the camera's yaw, the log of how many units that may be
        out, both ``[N]``, and the tide, ``[N, TIDES]``."""
        _, moved, _, _, stood = split(rays.float().flip(1))
        x, y, z, sin, cos, out = stood[..., : STAND - TIDES].unbind(-1)
        out = torch.where(sin.square() + cos.square() > 0.5, out, NOWHERE)
        way, right, ahead = trail(moved)
        age = torch.arange(rays.shape[1], device=rays.device) * STEP
        look = torch.atan2(sin, cos) + way
        each = (2 * out).exp() + (DRIFT * age).square()
        own = each + 1  # none is taken alone for sure to a unit
        base = weight = own**-2  # the surest first: what is wrong is so for a while
        for k in range(10):
            sin = (weight * look.sin()).sum(1, True)
            yaw = torch.atan2(sin, (weight * look.cos()).sum(1, True))
            px = x + right * yaw.cos() - ahead * yaw.sin()
            pz = z - right * yaw.sin() - ahead * yaw.cos()
            total = weight.sum(1, True)
            mx = (weight * px).sum(1, True) / total
            mz = (weight * pz).sum(1, True) / total
            turn = torch.remainder(look - yaw + math.pi, 2 * math.pi) - math.pi
            off = (px - mx).square() + (pz - mz).square()
            off = off + (FAR_OF_A_TURN * turn).square()
            weight = base / (1 + off / own / (4 * max(1.0, 64 * 0.6**k))).square()
        agree = (base / (1 + off / own / 4).square()).sum(1) / base.sum(1)
        left = ((weight * off).sum(1) / weight.sum(1)).sqrt()
        lately = weight * torch.exp(-age / 0.3)
        height = (lately * y).sum(1) / lately.sum(1)
        tide = (weight[..., None] * stood[..., STAND - TIDES :]).sum(1)
        best = each.min(1)[0].log() / 2
        tells = [best, agree, (left + 0.1).log(), out[:, 0]]
        sure = self.sure(torch.stack(tells, -1))
        sure = torch.where(best > NOWHERE - 1, NOWHERE, sure)
        place = torch.stack([mx[:, 0], height, mz[:, 0]], -1)
        return place, yaw[:, 0], sure, tide / weight.sum(1, True)

    def known(self, rays: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """``[N, WAYS, len(SAYS)]``, logits of what is round the player by the plan, and
        the log of how many units it may be out: nothing where that is not known. The tide
        counts for as much as it is likely: of the windows held back 13% took it for another,
        and with one tide alone the water within 5 units was told no better than by chance
        there."""
        place, yaw, out, tide = self.where(rays)
        far, turn, aside = self.places.unbind(-1)
        wide = out.clamp(max=3).exp()[:, None]
        x = place[:, :1] + wide * far * turn.sin()
        z = place[:, 2:] + wide * far * turn.cos()
        yaws = yaw[:, None] + (wide * TURN_OF_FAR).clamp(max=0.5) * aside
        count = len(far)
        x, z, yaws = x.flatten(), z.flatten(), yaws.flatten()
        y = place[:, 1].repeat_interleave(count)
        said = 0.0
        for k, chance in enumerate(tide.softmax(1).unbind(1)):
            each = torch.full_like(x, k, dtype=torch.long)
            water, shut = self.plan.round(x, y, z, yaws, self.plan.levels[each])
            there = [water.float(), shut.float(), self.plan.basket(x, z, yaws, each)]
            there = torch.cat(there, -1).unflatten(0, (-1, count)).mean(1)
            said = said + chance[:, None, None] * there
        said = torch.logit(said.clamp(0.02, 0.98))
        return said * (out < NOWHERE - 1)[:, None, None], out

    def forward(self, rays: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """What the memory reads of it, ``[N, WAYS, hidden]``, and what its map gains,
        ``[N, WAYS, SAID]``, of windows' maps ``[N, T, RAYS]``."""
        with torch.no_grad():
            said, out = (
                torch.cat(v) for v in zip(*map(self.known, rays.split(self.SOME)))
            )
        out = (out.clamp(max=3) / 2)[:, None, None].expand(-1, WAYS, 1)
        more = said.new_zeros(*said.shape[:2], SAID)
        more[..., self.SAYS] = self.share * said
        return self.enter(torch.cat([said / 4, out], -1)), more


def heart_loss(heart: Heart, rays: torch.Tensor, camera: torch.Tensor):
    """How well a policy knows how far out the place is that it knows, over the windows
    whose newest picture's ``camera`` ``[N, 9]`` is known; and how far that is ``[M]``."""
    known = torch.nonzero(camera.isfinite().all(1))[:, 0]
    if not len(known):
        return rays.new_zeros((), dtype=torch.float32), rays.new_zeros(0)
    place, _, sure, _ = heart.where(rays[known].detach())
    off = (place - camera[known, :3])[:, [0, 2]].norm(dim=-1)
    return Sure.loss(sure, off.detach().clamp(max=60)), off
