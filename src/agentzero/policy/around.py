"""A map of what is round the player, drawn from the picture and remembered (ev13
from 26 December).

The lessons (:mod:`agentzero.policy.lessons`) first asked the window's transformer
what is round the player. After 2,000 steps it knew which ways lead into the water
at 0.72 (the area under the curve, 0.5 a guess), and in play it said the same of
every place, while the trunk could tell water from ground at a place of the picture
at 0.98: what the eye saw did not reach the map. Between the two lies geometry,
which a network that reads a few summed-up tokens has to learn from nothing.

So the geometry is given:

- **Each picture draws its own map** (:class:`Rays`). The game's camera stands
  behind the player, and how far it looks up or down says where the ground at any
  way and distance is in the picture (:func:`in_picture`; the median error against
  the game's own camera 10 pixels of 640, on uneven ground). The head reads that
  pose off the trunk's map, looks at the trunk's cells there, and says what is on
  each of :data:`WAYS` ways.
- **The maps of a window are laid over one another** (:class:`RoundHead`). Each
  picture also tells how the player moved and the camera turned since the one
  before. Summed up, that says where each place round the player now lies on every
  earlier map (:func:`remembered`): water behind the player stays on the map after
  it has left the screen. Of 65 games in which ev13 walked into the sea that water
  was on the screen a second before in 66%, and within the last four in 91%.
"""

import math
from itertools import pairwise

import torch
from torch import nn
from torch.nn import functional as F

WAYS = 24
"""The ways round the player, 15 degrees apart: the first is where the camera
looks, the next ones to its right."""

WATER_AT = (1.5, 3.0, 5.0, 8.0, 12.0, 18.0)
"""The distances from the player at which each way is asked about water (the
game's units; the player walks 4.6 a second and swims 8 to 11)."""

NEAR = (0.0, 5.0, 10.0, 20.0)
"""The rings an enemy or an egg is in."""

BASKET_NEAR = 12.0
"""Where the basket stops being near."""

SAID = len(WATER_AT) + 3 * (len(NEAR) - 1) + 2
"""What is said of a way: water at each distance, a lesser, a boss and an egg in
each ring, the basket near and far."""

KINDS = ("water", "lesser", "boss", "egg", "basket")
"""What :class:`PlacesHead` says of a place."""

ASKED = (*WATER_AT, 2.2, 4.0, 6.5, 10.0, 15.0)
"""The distances at which a way looks at the picture: the water's, then those
between, where an enemy may stand."""

BODY = 0.8
"""How high above the ground a way looks for what stands on it."""

TAN_HALF_FOV, ASPECT = 0.522, 16 / 9
"""The camera's field of view: the tangent of half its height."""

POSE = (-10.0, 6.2, 3.3)
POSE_SCALE = (10.0, 1.0, 1.0)
"""A camera's pose: how far it looks up (degrees; negative: down), how far behind
the player it stands and how high above their feet; what the head starts from, and
the size of its steps."""

MOVE_SCALE = (0.1, 0.5, 0.5)
"""A step's: the camera's turn to the right (radians), and the player's to the right
and ahead of where it now looks."""

LOOKED = WAYS * (SAID + len(WATER_AT))
RAYS = LOOKED + len(MOVE_SCALE) + len(POSE)
"""The numbers of a picture's map: what it says of each way and whether the ground
at each of the water's distances is in the picture, the step since the picture
before, the pose."""

FADES = (0.5, 2.0, 8.0)
"""Seconds over which a remembered picture fades, three memories side by side."""

STEP = 0.1
"""Seconds between a window's pictures."""

CLOSER = 6.0
"""From how far off a place seen counts half."""

DRY = -6.0
"""What is said of the water where the player stands or stood: none."""

GUESS = 0.05
"""How much a picture's own guess about a place counts that no picture showed."""


class PlacesHead(nn.Module):
    """What is at places of the picture (:data:`KINDS`, logits), off the
    trunk's map there."""

    def __init__(self, channels: int, hidden: int = 128):
        super().__init__()
        self.net = nn.Sequential(
            nn.LayerNorm(channels),
            nn.Linear(channels, hidden),
            nn.GELU(),
            nn.Linear(hidden, len(KINDS)),
        )

    def forward(
        self, cells: torch.Tensor, xy: torch.Tensor | None = None
    ) -> torch.Tensor:
        """``[N, P, len(KINDS)]`` for the map ``cells`` ``[N, C, rows, cols]``
        at ``xy`` ``[N, P, 2]`` (-1 to 1); without, at every cell, row after row."""
        with torch.autocast(cells.device.type, enabled=False):
            cells = cells.float()
            if xy is None:
                return self.net(cells.flatten(2).transpose(1, 2))
            return self.net(cells_at(cells, xy.float()))


def cells_at(cells: torch.Tensor, xy: torch.Tensor) -> torch.Tensor:
    """The map ``[N, C, rows, cols]`` at places of the picture ``[N, P, 2]``, as
    ``[N, P, C]``."""
    at = F.grid_sample(cells, xy[:, None], align_corners=False)
    return at[:, :, 0].transpose(1, 2)


def places_round(distances, device=None) -> tuple[torch.Tensor, torch.Tensor]:
    """How far to the right and ahead the places at ``distances`` on every way are,
    ``[WAYS, len(distances)]``."""
    way = torch.arange(WAYS, device=device) * (2 * math.pi / WAYS)
    far = torch.tensor(distances, device=device)
    return way.sin()[:, None] * far, way.cos()[:, None] * far


def in_picture(
    pose: torch.Tensor, right: torch.Tensor, ahead: torch.Tensor, up: float = 0.0
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Where places ``right`` and ``ahead`` of the player (``[N, ...]``, or ``[1,
    ...]`` for the same ones), ``up`` above their feet, are in the pictures of cameras
    in ``pose`` ``[N, 3]``: ``[N, ..., 2]`` from -1 to 1, right and down; whether they
    lie in it; and how far off the camera they are."""
    pitch, behind, high = (
        v.view(-1, *(1,) * (right.dim() - 1)) for v in pose.float().unbind(-1)
    )
    pitch = torch.deg2rad(pitch)
    y, z = up - high, ahead + behind
    depth = y * pitch.sin() + z * pitch.cos()
    rise = y * pitch.cos() - z * pitch.sin()
    there = depth > 0.3
    depth = depth.clamp(min=0.3)
    far = depth * TAN_HALF_FOV
    xy = torch.stack([right / far / ASPECT, -rise / far], -1)
    return xy, there & (xy.abs() < 1).all(-1), depth


class Rays(nn.Module):
    """A picture's own map of what is round the player (see the module docs), from
    the trunk's cells and the picture's token: a query a way, which knows what the
    cells show at that way's places and may look at all the others."""

    def __init__(
        self,
        channels: int,
        width: int,
        grid: tuple[int, int],
        hidden: int = 256,
        seen: int = 64,
    ):
        super().__init__()
        rows, columns = grid
        self.places = PlacesHead(channels)
        self.pose = nn.Sequential(
            nn.LayerNorm(channels),
            nn.Linear(channels, 48),
            nn.Flatten(),
            nn.LayerNorm(48 * rows),
            nn.Linear(48 * rows, len(POSE)),
        )
        flat = 32 * math.ceil(rows / 2) * math.ceil(columns / 2)
        self.moved = nn.Sequential(
            nn.GroupNorm(1, channels),
            nn.Conv2d(channels, 32, 1),
            nn.GELU(),
            nn.AvgPool2d(2, ceil_mode=True),
            nn.Flatten(),
            nn.LayerNorm(flat),
            nn.Linear(flat, 128),
            nn.GELU(),
            nn.Linear(128, len(MOVE_SCALE)),
        )
        self.cell = nn.Sequential(nn.LayerNorm(channels), nn.Linear(channels, seen))
        each = 2 * (seen + len(KINDS)) + 3
        self.ray = nn.Sequential(
            nn.Linear(len(ASKED) * each, 2 * hidden),
            nn.GELU(),
            nn.Linear(2 * hidden, hidden),
        )
        self.ways = nn.Parameter(torch.randn(1, WAYS, hidden) * 0.02)
        self.token = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, hidden))
        self.look = nn.Sequential(nn.LayerNorm(channels), nn.Linear(channels, hidden))
        self.where = nn.Parameter(torch.randn(1, rows * columns, hidden) * 0.02)
        layer = nn.TransformerDecoderLayer(
            hidden, 8, 2 * hidden, 0.1, "gelu", batch_first=True, norm_first=True
        )
        self.body = nn.TransformerDecoder(layer, 2)
        self.out = nn.Sequential(nn.LayerNorm(hidden), nn.Linear(hidden, SAID))
        right, ahead = places_round(ASKED)
        self.register_buffer("right", right[None], persistent=False)
        self.register_buffer("ahead", ahead[None], persistent=False)
        for name, start, scale in (
            ("pose", POSE, POSE_SCALE),
            ("move", (0.0,) * 3, MOVE_SCALE),
        ):
            self.register_buffer(f"{name}_start", torch.tensor(start), persistent=False)
            self.register_buffer(f"{name}_scale", torch.tensor(scale), persistent=False)

    def pose_of(self, cells: torch.Tensor) -> torch.Tensor:
        """``[N, 3]`` (:data:`POSE`): the camera's, off the rows of the map."""
        with torch.autocast(cells.device.type, enabled=False):
            rows = cells.float().mean(3).transpose(1, 2)
            return self.pose_start + self.pose_scale * self.pose(rows)

    def moved_of(self, cells: torch.Tensor) -> torch.Tensor:
        """``[N, 3]`` (:data:`MOVE_SCALE`): the step since the picture before, off
        the trunk's map, which saw the last three frames. The trunk learns nothing
        from it: what its own hands just did is what a policy copies instead of
        looking (a head that taught it so was taken away in October)."""
        with torch.autocast(cells.device.type, enabled=False):
            return self.move_scale * self.moved(cells.detach().float())

    def forward(self, cells: torch.Tensor, token: torch.Tensor) -> torch.Tensor:
        """``[N, RAYS]`` for the trunk's maps ``[N, C, rows, cols]`` and the tokens
        ``[N, width]``."""
        pose = self.pose_of(cells)
        with torch.autocast(cells.device.type, enabled=False):
            cells = cells.float()
            parts = []
            for up in (0.0, BODY):
                xy, there, _ = in_picture(pose, self.right, self.ahead, up)
                xy = xy.detach().clamp(-1, 1)
                at = cells_at(cells, xy.flatten(1, 2))
                look = torch.cat([self.cell(at), self.places.net(at)], -1)
                parts.append(look.unflatten(1, (WAYS, -1)) * there[..., None])
                if up == 0.0:
                    seen = there[:, :, : len(WATER_AT)].float()
            parts += [xy, there[..., None].float()]
            ways = self.ways + self.ray(torch.cat(parts, -1).flatten(2))
            every = self.look(cells.flatten(2).transpose(1, 2)) + self.where
            every = torch.cat([self.token(token.float())[:, None], every], 1)
        now = self.out(self.body(ways, every)).float()
        looked = torch.cat([now, seen], -1).flatten(1)
        return torch.cat([looked, self.moved_of(cells), pose], -1)


def parts_of(rays: torch.Tensor) -> tuple[torch.Tensor, ...]:
    """The parts of maps ``[..., RAYS]``: what each picture says of the ways
    (``[..., WAYS, SAID]``, logits), whether the ground there is in it (``[..., WAYS,
    len(WATER_AT)]``), the step before it and its camera's pose (``[..., 3]``)."""
    looked, moved, pose = rays.split([LOOKED, len(MOVE_SCALE), len(POSE)], -1)
    looked = looked.unflatten(-1, (WAYS, SAID + len(WATER_AT)))
    return *looked.split([SAID, len(WATER_AT)], -1), moved, pose


def standing(rays: torch.Tensor, count: int) -> torch.Tensor:
    """Pictures' maps ``[N, RAYS]`` as windows of ``count`` of each, the player and
    the camera at rest."""
    looked, moved, pose = rays.split([LOOKED, len(MOVE_SCALE), len(POSE)], -1)
    rays = torch.cat([looked, torch.zeros_like(moved), pose], -1)
    return rays[:, None].expand(-1, count, -1)


def between(
    grid: torch.Tensor, side: torch.Tensor, marks: torch.Tensor, far: torch.Tensor
) -> torch.Tensor:
    """What ``grid`` ``[N, T, WAYS, marks]`` says of places ``side`` ways to the right
    (whole and part) and ``far`` off (``[N, T, ...]``), between its ways and between
    the distances ``marks``; nearer or farther than those, as at the last of them."""
    low = torch.bucketize(far.contiguous(), marks, right=True) - 1
    low = low.clamp(0, len(marks) - 2)
    along = ((far - marks[low]) / (marks[low + 1] - marks[low])).clamp(0, 1)
    way = side.floor()
    across, way = side - way, way.long()
    flat = grid.flatten(2)

    def corner(right: int, on: int) -> torch.Tensor:
        place = (way + right) % WAYS * len(marks) + low + on
        return flat.gather(2, place.flatten(2)).view(place.shape)

    near = torch.lerp(corner(0, 0), corner(0, 1), along)
    return torch.lerp(near, torch.lerp(corner(1, 0), corner(1, 1), along), across)


def remembered(rays: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """What a window's pictures ``[N, T, RAYS]`` (the newest last) say together of the
    places round the player now, for each of :data:`FADES`: the mean of what they say
    of each place ``[N, fades, WAYS, SAID]`` (logits), weighed by whether it was in
    the picture, how near it was and how long ago, and that weight."""
    now, seen, moved, _ = parts_of(rays.flip(1))  # the newest first
    water, rings = len(WATER_AT), len(NEAR) - 1
    turn, right, ahead = moved.unbind(-1)
    way = turn - turn.cumsum(1)  # where each camera looked, from the newest's
    sin, cos = way.sin(), way.cos()
    x, y = right * cos + ahead * sin, ahead * cos - right * sin
    x, y = x - x.cumsum(1), y - y.cumsum(1)  # where the player stood

    middles = [(a + b) / 2 for a, b in pairwise(NEAR)]
    basket = (BASKET_NEAR / 2, 1.5 * BASKET_NEAR)
    px, py = places_round((*WATER_AT, *middles, *basket), rays.device)
    dx, dy = px - x[..., None, None], py - y[..., None, None]  # [N, T, WAYS, places]
    sin, cos = sin[..., None, None], cos[..., None, None]
    dx, dy = dx * cos - dy * sin, dx * sin + dy * cos  # as that camera had it
    far = (dx.square() + dy.square()).sqrt()
    side = torch.atan2(dx, dy) * WAYS / (2 * math.pi)

    marks = rays.new_tensor((0.0, *WATER_AT))
    ring, other = slice(water, water + rings), slice(water + rings, None)
    weight = between(F.pad(seen, (1, 0), value=1.0), side, marks, far)
    weight = weight * (far < 1.1 * WATER_AT[-1]) / (1 + (far / CLOSER).square())
    weight = [weight[..., :water], *[weight[..., ring]] * 3, weight[..., other]]
    weight = torch.cat(weight, -1)

    sea = F.pad(now[..., :water], (1, 0), value=DRY)
    said = [between(sea, side[..., :water], marks, far[..., :water])]
    marks = rays.new_tensor(middles)
    for kind in now[..., water:-2].split(rings, -1):
        said.append(between(kind, side[..., ring], marks, far[..., ring]))
    marks = rays.new_tensor(basket)
    said.append(between(now[..., -2:], side[..., other], marks, far[..., other]))
    said = torch.cat(said, -1)

    age = torch.arange(rays.shape[1], device=rays.device) * STEP
    fades = torch.exp(-age / rays.new_tensor(FADES)[:, None])  # [fades, T]
    total = torch.einsum("ntws,ft->nfws", weight, fades)
    mean = torch.einsum("ntws,ft->nfws", weight * said, fades)
    return mean / total.clamp(min=1e-4), total


class RoundHead(nn.Module):
    """What is round the player now (logits ``[N, WAYS, SAID]``) from the maps of a
    window's pictures ``[N, T, RAYS]``: what they say together (:func:`remembered`),
    and what a small network over the ways makes of it, nothing at first."""

    def __init__(self, hidden: int = 128, layers: int = 2):
        super().__init__()
        each = 2 * len(FADES) * SAID + SAID + len(WATER_AT)
        self.project = nn.Linear(each, hidden)
        self.about = nn.Linear(len(MOVE_SCALE) + len(POSE), hidden)
        self.ways = nn.Parameter(torch.randn(1, WAYS, hidden) * 0.02)
        layer = nn.TransformerEncoderLayer(
            hidden, 4, 2 * hidden, 0.0, "gelu", batch_first=True, norm_first=True
        )
        self.body = nn.TransformerEncoder(layer, layers, enable_nested_tensor=False)
        self.out = nn.Sequential(nn.LayerNorm(hidden), nn.Linear(hidden, SAID))
        nn.init.zeros_(self.out[-1].weight)
        nn.init.zeros_(self.out[-1].bias)
        scale = (*MOVE_SCALE, *POSE_SCALE)
        self.register_buffer("scale", torch.tensor(scale), persistent=False)

    def forward(self, rays: torch.Tensor) -> torch.Tensor:
        with torch.autocast(rays.device.type, enabled=False):
            rays = rays.float()
            mean, weight = remembered(rays)
            now, seen, moved, pose = parts_of(rays[:, -1])
            fade = torch.ones(SAID, dtype=torch.long, device=rays.device)
            fade[len(WATER_AT) : -2] = 0  # what walks about is soon elsewhere
            pick = fade.expand(len(rays), 1, WAYS, SAID)
            m, w = (v.gather(1, pick)[:, 0] for v in (mean, weight))
            known = (m * w + now * GUESS) / (w + GUESS)
            parts = [mean / 4, weight / (1 + weight)]
            parts = [p.transpose(1, 2).flatten(2) for p in parts]
            x = self.project(torch.cat([*parts, now / 4, seen], -1).clamp(-4, 4))
            about = torch.cat([moved, pose], -1) / self.scale
            x = x + self.ways + self.about(about.clamp(-4, 4))[:, None]
            return known + self.out(self.body(x))
