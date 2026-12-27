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
- **How far the camera turned is measured** (:class:`Turned`). The trunk's cells, 16
  pixels wide, told turns of 20 to 40 degrees in a tenth of a second 12 degrees off,
  and every map from before such a turn then lay askew: of the water behind the
  player the memory knew 0.73 (average precision), with the true turns 0.87. Laying a
  position's frames over one another on the ground halves the error (0.80).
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

CLOSE_AT = WATER_AT[:4]
"""The distances at which each way is asked whether it is shut by then (by a wall, a step
too high, an edge or the water: how far one can go) and whether what is in the air comes
down there (a missile, a bomb). Told the true water, Salmonids and basket alone a policy
went, in danger, where the rules of :mod:`agentzero.rl.drill` would in 0.71 of the moments,
told these too in 0.82; and in its games it had pushed against a wall or an edge for 0.29 of
the time, the rules never."""

WAS = len(WATER_AT) + 3 * (len(NEAR) - 1) + 2
SAID = WAS + 2 * len(CLOSE_AT)
"""What is said of a way: water at each distance, a lesser, a boss and an egg in
each ring, the basket near and far (:data:`WAS`: all there was until 26 December),
whether it is shut by each of :data:`CLOSE_AT` and what comes down there."""

THINGS = slice(len(WATER_AT), WAS - 2)
BASKET = slice(WAS - 2, WAS)
SHUT = slice(WAS, WAS + len(CLOSE_AT))
FALLS = slice(WAS + len(CLOSE_AT), SAID)
"""Where these are among the answers, after the water."""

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

TURN_STEP, TURN_REACH = 1.5, 44
"""The turns between two frames that :func:`turns` tries: degrees from one to the
next, and how many to either side."""

TURN_FAR = tuple(2.0 * 1.112**k for k in range(25))
TURN_HIGH = (21.0, 3.0, 14)
TURN_BANDS = ((0, 10), (8, 18), (16, 25), (25, 39))
"""The rows of the picture unrolled round the player: the ground at these distances
(2 to 25), then what stands these degrees above the camera (the first, the last and
how many), and which rows are laid over one another together."""

LOOKED = WAYS * (SAID + len(WATER_AT))
MARK = 5
TIDES = 3
STAND = 6 + TIDES
"""Where a picture shows the player to stand (:class:`~agentzero.policy.stage.Placed`): the
feet's x, y and z in the stage, the sine and the cosine of the camera's yaw, the log of how
many units that may be out, and which of the stage's tides it is (logits). All zero: none."""

RAYS = LOOKED + len(MOVE_SCALE) + len(POSE) + MARK + STAND
"""The numbers of a picture's map: what it says of each way and whether the ground
at each of the water's distances is in the picture, the step since the picture
before, the pose, and the :class:`Mark` in it."""

MARKS = 3
"""The newest pictures whose marks the hands are told: where it goes shows too."""

HELD = 16
"""The newest pictures :class:`Held` goes by."""

FADES = (0.5, 2.0, 8.0)
"""Seconds over which a remembered picture fades, three memories side by side."""

STEP = 0.1
"""Seconds between a window's pictures."""

EVERY = 3
"""Frames from one of a window's pictures to the next."""

SPREAD = 9.0
"""Degrees to either side of a thing at which the ways beside its own are told of it still."""

CLOSER = 6.0
"""From how far off a place seen counts half."""

DRY = -6.0
"""What is said of the water where the player stands or stood: none."""

GUESS = 0.05
"""How much a picture's own guess about a place counts that no picture showed."""


def anew(part: nn.Module, state: dict, prefix: str, *_) -> None:
    """The weights of a policy from before one of its parts hold none of it: it starts as
    it does, and the policy says what it said."""
    if not any(k.startswith(prefix) for k in state):
        state.update(part.state_dict(prefix=prefix))


def unasked(_, state: dict, prefix: str, *__) -> None:
    """A policy that said which way the rules go (its ``way_head``, 25 and 26 December) loads
    without: :class:`DangerHead` has taken its place."""
    for name in [k for k in state if k.startswith(f"{prefix}way_head.")]:
        del state[name]


def wider(state: dict, name: str, dim: int, *parts: int) -> None:
    """The weights ``name`` of a policy whose map gave :data:`WAS` answers a way, for one
    whose map gives :data:`SAID`, the new ones nothing at first: along ``dim`` it holds
    ``parts``, a 0 for each time all the answers of a way."""
    old = [p or WAS for p in parts]
    if name in state and state[name].shape[dim] == sum(old):
        pieces = list(state[name].split(old, dim))
        for i, part in enumerate(parts):
            if part == 0:
                shape = list(pieces[i].shape)
                shape[dim] = SAID - WAS
                pieces[i] = torch.cat([pieces[i], pieces[i].new_zeros(shape)], dim)
        state[name] = torch.cat(pieces, dim)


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


def unrolled(
    grey: torch.Tensor, pose: torch.Tensor, columns: int = 129
) -> tuple[torch.Tensor, torch.Tensor]:
    """Frames ``[N, F, H, W]`` of cameras in ``pose`` ``[N, 3]`` as ``[N, F, rows,
    columns]``: a column a way (:data:`TURN_STEP` apart, the middle one ahead), the
    ground's rows and then those above the horizon (:data:`TURN_FAR`,
    :data:`TURN_HIGH`); and what of it (``[N, 1, rows, columns]``) is in the picture
    and neither the player's own figure nor the top line of the display."""
    count, frames = grey.shape[:2]
    device = grey.device
    small = F.avg_pool2d(grey.flatten(0, 1)[:, None].float(), 4)
    small = small.view(count, frames, *small.shape[-2:])
    way = torch.arange(columns, device=device) - (columns - 1) / 2
    way = torch.deg2rad(way * TURN_STEP)
    pitch, behind, high = (v.view(-1, 1, 1) for v in pose.float().unbind(-1))
    far = torch.tensor(TURN_FAR, device=device)[:, None]
    top, low, rows = TURN_HIGH
    rise = torch.deg2rad(torch.linspace(top, low, rows, device=device))[:, None]
    flat = torch.ones(count, 1, columns, device=device)
    x = torch.cat([far * way.sin(), rise.cos() * way.sin()]).expand(count, -1, -1)
    z = torch.cat([far * way.cos() + behind, rise.cos() * way.cos() * flat], 1)
    y = torch.cat([-high * flat.expand(-1, len(far), -1), rise.sin() * flat], 1)
    pitch = torch.deg2rad(pitch)
    depth = y * pitch.sin() + z * pitch.cos()
    down = z * pitch.sin() - y * pitch.cos()
    scale = depth.clamp(min=0.2) * TAN_HALF_FOV
    x, down = x / scale / ASPECT, down / scale
    there = (depth > 0.2) & (x.abs() < 0.98) & (down > -0.8) & (down < 0.97)
    there &= ~((x.abs() < 0.13) & (down > -0.12) & (down < 0.74))
    seen = F.grid_sample(small, torch.stack([x, down], -1), align_corners=False)
    return seen, there[:, None].float()


@torch.no_grad()
def turns(grey: torch.Tensor, pose: torch.Tensor) -> torch.Tensor:
    """How well each of a position's frames ``[N, F, H, W]`` lies on the one before
    after every turn of the camera between them (:data:`TURN_STEP`, right positive):
    ``[N, F - 1, bands, 2 * TURN_REACH + 1]``, their correlation where both show
    something, at the best of a few shifts of the rows; -1 where too little is left.
    The camera swings round the player, so on the ground round the player a turn is
    one shift of all ways, near or far; on the picture near things move less."""
    seen, there = unrolled(grey, pose)
    there = there.expand_as(seen)
    out = []
    for first, last in TURN_BANDS:
        size = (2 * (last - first), 2 * seen.shape[-1])
        x, m = seen[:, :, first:last] / 64.0, there[:, :, first:last]
        total = m.sum((-1, -2), keepdim=True)
        x = (x - (x * m).sum((-1, -2), keepdim=True) / total.clamp(min=1)) * m
        m, x, square = (torch.fft.rfft2(v, s=size) for v in (m, x, x * x))

        def over(new, old, size=size):
            return torch.fft.irfft2(new[:, 1:] * old[:, :-1].conj(), s=size)

        count = over(m, m).clamp(min=1e-3)
        new, old = over(x, m), over(m, x)
        floor = count * (1.5 / 64) ** 2
        spread = torch.maximum(over(square, m) - new * new / count, floor)
        spread = spread * torch.maximum(over(m, square) - old * old / count, floor)
        r = (over(x, x) - new * old / count) / spread.sqrt()
        enough = (0.15 * total[:, 1:]).clamp(min=40)
        r = torch.where(count > enough, r, torch.full_like(r, -1.0)).clamp(-1, 1)
        r = torch.cat([r[..., -2:, :], r[..., :3, :]], -2).amax(-2)
        r = torch.cat([r[..., -TURN_REACH:], r[..., : TURN_REACH + 1]], -1)
        out.append(r.flip(-1))  # a turn to the right moves the ways to the left
    return torch.stack(out, 2)


class Turned(nn.Module):
    """A step as the cells told it (``own`` ``[N, 3]``, :data:`MOVE_SCALE`), set right
    by how a position's frames lie over one another (:func:`turns`): the turn of each
    of their pairs is where its bands agree best, weighed by a small network that
    knows how they look when they mislead. It changes nothing at first."""

    def __init__(self, pairs: int, hidden: int = 48, width: int = 192):
        super().__init__()
        self.register_load_state_dict_pre_hook(anew)
        bands = len(TURN_BANDS)
        self.pairs = pairs
        self.bands = nn.Parameter(torch.tensor([1.0, 2.0, 2.0, 0.5]))
        self.sharp = nn.Parameter(torch.tensor(2.5))
        self.net = nn.Sequential(
            nn.Conv1d(bands, hidden, 7, padding=3),
            nn.GELU(),
            nn.Conv1d(hidden, hidden, 7, padding=3),
            nn.GELU(),
            nn.Conv1d(hidden, 1, 7, padding=3),
        )
        self.out = nn.Sequential(
            nn.Linear(pairs * (2 + 2 * bands) + len(MOVE_SCALE), width),
            nn.GELU(),
            nn.Linear(width, width),
            nn.GELU(),
            nn.Linear(width, 1 + len(MOVE_SCALE)),
        )
        for last in (self.net[-1], self.out[-1]):
            nn.init.zeros_(last.weight)
            nn.init.zeros_(last.bias)
        self.register_buffer("scale", torch.tensor(MOVE_SCALE), persistent=False)

    def forward(self, lies: torch.Tensor, own: torch.Tensor) -> torch.Tensor:
        """``[N, 3]`` from :func:`turns`' ``lies`` and the cells' ``own``."""
        count = len(lies)
        x = lies.float().flatten(0, 1)
        at = torch.arange(x.shape[-1], device=x.device) - (x.shape[-1] - 1) / 2
        whole = (x.clamp(min=0) * self.bands[:, None]).sum(1) / self.bands.sum()
        p = (whole * self.sharp.exp() + self.net(x)[:, 0]).softmax(-1)
        near = p * ((at - at[p.argmax(-1, keepdim=True)]).abs() <= 2)
        sure = near.sum(-1)
        turn = (near * at).sum(-1) / sure
        best = x.max(-1)
        said = [turn[:, None], at[best.indices]]
        said = [v * TURN_STEP / 20 for v in said]
        said = torch.cat([*said, sure[:, None], best.values], -1).view(count, -1)
        out = self.out(torch.cat([said, own / self.scale], -1))
        turn = torch.deg2rad(turn.view(count, -1).mean(-1) * EVERY * TURN_STEP)
        turn = out[:, 0] * (turn - own[:, 0])
        return own + out[:, 1:] * self.scale + F.pad(turn[:, None], (0, 2))


class Mark(nn.Module):
    """The Salmonid to face, in the picture: which of the trunk's cells show it, where
    on the screen to aim at it and how far off the player it stands. The one the rules of
    :mod:`agentzero.rl.drill` would, the nearest worth a shot. A way of the map is 15
    degrees wide and the likeliest cells for an enemy lay 3 to 6 degrees off where to aim
    at one; hands told nothing better were 6 degrees off half a second later, where not to
    turn at all was as good. From the true place on the screen and how far off it is, a
    small network tells the turn to 0.3 degrees (:func:`facing` does it by geometry)."""

    def __init__(self, channels: int, grid: tuple[int, int], hidden: int = 128):
        super().__init__()
        self.register_load_state_dict_pre_hook(anew)
        self.grid = grid
        rows, columns = grid
        self.look = nn.Sequential(nn.LayerNorm(channels), nn.Linear(channels, hidden))
        self.where = nn.Parameter(torch.zeros(1, rows * columns, hidden))
        self.pose = nn.Linear(len(POSE), hidden)
        self.net = nn.Sequential(nn.GELU(), nn.Linear(hidden, hidden), nn.GELU())
        self.said = nn.Linear(hidden, 4)
        self.none = nn.Linear(hidden, 1)
        y = (torch.arange(rows) + 0.5) * 2 / rows - 1
        x = (torch.arange(columns) + 0.5) * 2 / columns - 1
        middle = torch.stack(torch.meshgrid(x, y, indexing="xy"), -1).flatten(0, 1)
        self.register_buffer("middle", middle, persistent=False)  # each cell's
        reach = torch.tensor([6 / columns, 6 / rows])  # three cells
        self.register_buffer("reach", reach, persistent=False)
        for name, value in (("start", POSE), ("scale", POSE_SCALE)):
            self.register_buffer(name, torch.tensor(value), persistent=False)

    def forward(
        self, cells: torch.Tensor, pose: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """For the maps ``[N, C, rows, columns]`` of cameras in ``pose`` ``[N, 3]``: ``[N,
        cells + 1]``, the logits of its being at each cell, row after row, or nowhere in
        the picture; and ``[N, cells, 3]``: by each cell, where to aim (-1 to 1, right and
        down) and the logarithm of how far off it stands."""
        with torch.autocast(cells.device.type, enabled=False):
            x = self.look(cells.float().flatten(2).transpose(1, 2)) + self.where
            pose = (pose.detach().float() - self.start) / self.scale
            x = self.net(x + self.pose(pose.clamp(-4, 4))[:, None])
            chance, off, far = self.said(x).split([1, 2, 1], -1)
            where = self.middle + self.reach * off
            logits = torch.cat([chance[..., 0], self.none(x.mean(1))], 1)
            return logits, torch.cat([where, far + math.log(8.0)], -1)

    def taken(
        self, logits: torch.Tensor, about: torch.Tensor, pose: torch.Tensor
    ) -> torch.Tensor:
        """``[N, 4]`` of what :meth:`forward` says: the chance of the likeliest place, by
        the cells within two of its surest, and by these together the turn that puts the
        reticle on it (:func:`facing`, from the camera's ``pose``) and how far off it
        is."""
        rows, columns = self.grid
        chance = torch.softmax(logits, -1)[:, :-1]
        best = chance.argmax(-1, keepdim=True)
        at = torch.arange(rows * columns, device=logits.device)[None]
        near = (at // columns - best // columns).abs() <= 2
        near = near & ((at % columns - best % columns).abs() <= 2)
        weight = chance * near
        whole = weight.sum(-1, keepdim=True)
        x, y, far = ((weight[..., None] * about).sum(1) / whole.clamp(min=1e-6)).T
        far = far.clamp(-1, 4).exp()
        return torch.stack([whole[:, 0], *facing(x, y, far, pose), far], -1)


def facing(
    x: torch.Tensor, y: torch.Tensor, far: torch.Tensor, pose: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """How far the camera has to turn to the right and up (radians) for its axis to meet
    what a picture shows at ``x`` and ``y`` (-1 to 1, right and down) and what stands
    ``far`` off the player (all ``[N]``), being in ``pose`` ``[N, 3]``: it swings round
    the player as it turns (as :func:`agentzero.rl.drill.towards`)."""
    pitch, behind, high = pose.float().unbind(-1)
    pitch = torch.deg2rad(pitch)
    right, up = x * TAN_HALF_FOV * ASPECT, -y * TAN_HALF_FOV
    ahead, rise = (
        pitch.cos() - up * pitch.sin(),
        up * pitch.cos() + pitch.sin(),
    )
    # the ray from the camera leaves the circle of what is that far off here
    square = (right.square() + ahead.square()).clamp(min=1e-4)
    half = behind * ahead
    root = (half.square() - square * (behind.square() - far.square())).clamp(min=0)
    along = ((half + root.sqrt()) / square).clamp(min=0)
    way = torch.atan2(along * right, along * ahead - behind)
    height = high + along * rise
    over = behind * pitch.sin() + high * pitch.cos()
    back = behind * pitch.cos() - high * pitch.sin()
    look = torch.zeros_like(pitch)
    for _ in range(4):
        cos, sin = look.cos(), look.sin()
        flat = far + back * cos + over * sin
        look = torch.atan2(height - over * cos + back * sin, flat)
    return way, look - pitch


def says_more(_, state: dict, prefix: str, *__) -> None:
    """A map's head from before :data:`CLOSE_AT` loads as it was (:func:`wider`)."""
    for part in ("weight", "bias"):
        wider(state, f"{prefix}out.1.{part}", 0, 0)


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
        frames: int = 1,
    ):
        super().__init__()
        from agentzero.policy.stage import Placed

        self.register_load_state_dict_pre_hook(says_more)
        rows, columns = grid
        self.places = PlacesHead(channels)
        self.mark = Mark(channels, grid)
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
        self.turned = Turned(frames - 1) if frames > 1 else None
        self.placed = Placed(channels, grid)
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

    def moved_of(
        self, cells: torch.Tensor, pose: torch.Tensor, frames: torch.Tensor | None
    ) -> torch.Tensor:
        """``[N, 3]`` (:data:`MOVE_SCALE`): the step since the picture before, off
        the trunk's map, which saw the last three frames, and off those ``frames``
        themselves (uint8 ``[N, F, 3, H, W]``). The trunk learns nothing
        from it: what its own hands just did is what a policy copies instead of
        looking (a head that taught it so was taken away in October)."""
        with torch.autocast(cells.device.type, enabled=False):
            own = self.move_scale * self.moved(cells.detach().float())
            if self.turned is None or frames is None:
                return own
            return self.turned(turns(grey_of(frames), pose.detach()), own)

    def forward(
        self,
        cells: torch.Tensor,
        token: torch.Tensor,
        frames: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """``[N, RAYS]`` for the trunk's maps ``[N, C, rows, cols]``, the tokens
        ``[N, width]`` and the frames they are of (``[N, F, 3, H, W]``)."""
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
            with torch.no_grad():  # the hands learn from it, not it from the hands
                found = self.mark(cells, pose)
                chance, way, rise, far = self.mark.taken(*found, pose).unbind(-1)
                near = chance / (1 + far / CLOSER)
                mark = [chance, chance * way * 2, chance * rise * 4, near, far / 10]
        now = self.out(self.body(ways, every)).float()
        looked = torch.cat([now, seen], -1).flatten(1)
        moved = self.moved_of(cells, pose, frames)
        with torch.autocast(cells.device.type, enabled=False):
            stood = self.placed(cells, pose.detach())
        return torch.cat([looked, moved, pose, torch.stack(mark, -1), stood], -1)


def grey_of(frames: torch.Tensor) -> torch.Tensor:
    """Frames uint8 ``[..., 3, H, W]`` in grey, ``[..., H, W]``."""
    red, green, blue = frames.float().unbind(-3)
    return 0.299 * red + 0.587 * green + 0.114 * blue


def parts_of(rays: torch.Tensor) -> tuple[torch.Tensor, ...]:
    """The parts of maps ``[..., RAYS]``: what each picture says of the ways
    (``[..., WAYS, SAID]``, logits), whether the ground there is in it (``[..., WAYS,
    len(WATER_AT)]``), the step before it and its camera's pose (``[..., 3]``)."""
    looked, moved, pose = split(rays)[:3]
    looked = looked.unflatten(-1, (WAYS, SAID + len(WATER_AT)))
    return *looked.split([SAID, len(WATER_AT)], -1), moved, pose


def split(rays: torch.Tensor) -> tuple[torch.Tensor, ...]:
    """Maps ``[..., RAYS]`` in their pieces, the last two the :class:`Mark`'s and the place
    on the stage (:data:`STAND`)."""
    return rays.split([LOOKED, len(MOVE_SCALE), len(POSE), MARK, STAND], -1)


def unplaced(rays: torch.Tensor, where: torch.Tensor) -> torch.Tensor:
    """The maps ``[N, ..., RAYS]``, those of ``where`` (bool ``[N]``) without a place on the
    stage: a picture seen in a mirror shows another."""
    where = where.view(-1, *[1] * (rays.dim() - 1))
    stood = rays[..., -STAND:].masked_fill(where, 0.0)
    return torch.cat([rays[..., :-STAND], stood], -1)


def marks_of(rays: torch.Tensor) -> torch.Tensor:
    """``[N, MARKS * MARK]``: the marks of the newest pictures of windows of maps ``[N,
    T, RAYS]``, the oldest of them first (fewer pictures: the first again)."""
    marks = split(rays[:, -MARKS:])[3]
    if marks.shape[1] < MARKS:
        first = marks[:, :1].expand(-1, MARKS - marks.shape[1], -1)
        marks = torch.cat([first, marks], 1)
    return marks.flatten(1)


def aside(said: torch.Tensor, by: torch.Tensor) -> torch.Tensor:
    """What is round the player, ``[N, WAYS, ...]``, had the camera been turned ``by`` ``[N,
    2]`` degrees more to the left and up: to the nearest way."""
    ways = torch.arange(WAYS, device=by.device)[None]
    ways = (ways - torch.round(by[:, :1] * WAYS / 360).long()) % WAYS
    ways = ways.view(*ways.shape, *[1] * (said.dim() - 2))
    return said.gather(1, ways.expand_as(said))


def marks_aside(marks: torch.Tensor, by: torch.Tensor) -> torch.Tensor:
    """The same of the marks ``[N, (MARKS + 1) * MARK]``: the pictures' own
    (:func:`marks_of`), whose places count by their chance, and :class:`Held`'s."""
    left, up = torch.deg2rad(by.to(marks.dtype)).split(1, -1)
    there, way, rise, *rest = marks.unflatten(1, (-1, MARK)).unbind(-1)
    whole = torch.cat([there[:, :MARKS], torch.ones_like(there[:, MARKS:])], 1)
    way, rise = way + 2 * left * whole, rise - 4 * up * whole
    return torch.stack([there, way, rise, *rest], -1).flatten(1)


def standing(rays: torch.Tensor, count: int) -> torch.Tensor:
    """Pictures' maps ``[N, RAYS]`` as windows of ``count`` of each, the player and
    the camera at rest."""
    looked, moved, *rest = split(rays)
    rays = torch.cat([looked, torch.zeros_like(moved), *rest], -1)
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
    water, rings, close = len(WATER_AT), len(NEAR) - 1, slice(len(CLOSE_AT))
    way, x, y = trail(moved)
    sin, cos = way.sin(), way.cos()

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
    weight = torch.cat([*weight, *[weight[0][..., close]] * 2], -1)

    def open_(part):  # the player stands there
        return F.pad(now[..., part], (1, 0), value=DRY)

    said = [between(open_(slice(water)), side[..., :water], marks, far[..., :water])]
    marks = rays.new_tensor(middles)
    for kind in now[..., THINGS].split(rings, -1):
        said.append(between(kind, side[..., ring], marks, far[..., ring]))
    marks = rays.new_tensor(basket)
    said.append(between(now[..., BASKET], side[..., other], marks, far[..., other]))
    marks = rays.new_tensor((0.0, *CLOSE_AT))
    said.append(between(open_(SHUT), side[..., close], marks, far[..., close]))
    falls = now[..., FALLS]
    said.append(between(falls, side[..., close], marks[1:], far[..., close]))
    said = torch.cat(said, -1)

    age = torch.arange(rays.shape[1], device=rays.device) * STEP
    fades = torch.exp(-age / rays.new_tensor(FADES)[:, None])  # [fades, T]
    total = torch.einsum("ntws,ft->nfws", weight, fades)
    mean = torch.einsum("ntws,ft->nfws", weight * said, fades)
    return mean / total.clamp(min=1e-4), total


def trail(moved: torch.Tensor) -> tuple[torch.Tensor, ...]:
    """Where the camera looked at each of a window's pictures, the newest first, and where
    the player stood, to the right and ahead: all from where they do at the newest, of the
    steps ``[N, T, 3]`` before each."""
    turn, right, ahead = moved.unbind(-1)
    way = turn - turn.cumsum(1)
    sin, cos = way.sin(), way.cos()
    x, y = right * cos + ahead * sin, ahead * cos - right * sin
    return way, x - x.cumsum(1), y - y.cumsum(1)


class Held(nn.Module):
    """The Salmonid to face, held on to. A picture's own :class:`Mark` comes and goes: in
    ten games, one to aim at being in the picture, it said so in 0.68 of the moments, for a
    third of a second at a time. The likeliest place was right in 0.83 of them, whatever its
    chance; yet with no mark the hands stood still or turned the wrong way (0.33), were it
    gone for a tenth of a second. So the marks of the last :data:`HELD` pictures are carried
    to where they are now by the player's own steps, and read together: whether there is one,
    in the picture or just out of it, and where, a mean of those places set right."""

    def __init__(self, hidden: int = 96, layers: int = 2):
        super().__init__()
        self.register_load_state_dict_pre_hook(anew)
        self.enter = nn.Linear(9, hidden)
        self.age = nn.Parameter(torch.randn(1, HELD, hidden) * 0.02)
        layer = nn.TransformerEncoderLayer(
            hidden, 4, 2 * hidden, 0.0, "gelu", batch_first=True, norm_first=True
        )
        self.body = nn.TransformerEncoder(layer, layers, enable_nested_tensor=False)
        self.pick = nn.Sequential(nn.LayerNorm(hidden), nn.Linear(hidden, 1))
        self.out = nn.Sequential(nn.LayerNorm(hidden), nn.Linear(hidden, 5))
        nn.init.zeros_(self.out[-1].weight)
        nn.init.zeros_(self.out[-1].bias)

    @staticmethod
    def carried(rays: torch.Tensor) -> torch.Tensor:
        """``[N, T, 9]`` of the maps ``[N, T, RAYS]`` of windows, the newest first: the
        logit of each mark's chance; where it is now, to the right and ahead of one unit,
        its rise and the log of how far off; how old it is, and what the player did since."""
        _, moved, pose, mark, _ = split(rays.float().flip(1))
        chance = mark[..., 0].clamp(1e-3, 0.999)
        way, rise = mark[..., 1] / chance / 2, mark[..., 2] / chance / 4
        far = (mark[..., 4] * 10).clamp(0.3, 30)
        look, x, y = trail(moved)
        x, y = x + far * (look + way).sin(), y + far * (look + way).cos()
        far = (x.square() + y.square()).sqrt().clamp(min=0.3)
        rise = rise + torch.deg2rad(pose[..., 0] - pose[:, :1, 0])
        age = torch.arange(rays.shape[1], device=rays.device) * STEP
        parts = [torch.logit(chance) / 3, x / far, y / far, 2 * rise, far.log()]
        parts += [age.expand_as(far), look, 3 * moved[..., 1], 3 * moved[..., 2]]
        return torch.stack(parts, -1)

    def said(self, rays: torch.Tensor) -> torch.Tensor:
        """``[N, 5]``: the logit of there being one, where it is, to the right and ahead,
        its rise (twice, in radians) and the log of how far off."""
        with torch.autocast(rays.device.type, enabled=False):
            marks = self.carried(rays[:, -HELD:].detach())
            x = self.body(self.enter(marks) + self.age[:, : marks.shape[1]])
            share = self.pick(x)[..., 0] + 1.5 * marks[..., 0]
            place = (torch.softmax(share, 1)[..., None] * marks[..., 1:5]).sum(1)
            more = self.out(x[:, 0])
            step = more.new_tensor([0.1, 0.1, 0.1, 0.2])
            return torch.cat([more[:, :1], place + step * more[:, 1:]], 1)

    def forward(self, rays: torch.Tensor) -> torch.Tensor:
        """``[N, MARK]``, a mark as :func:`marks_of` has them, but that its place counts
        whole, whatever its chance; the hands learn from it, not it from the hands."""
        there, right, ahead, rise, far = self.said(rays).detach().unbind(-1)
        chance, far = there.sigmoid(), far.clamp(-1, 3.5).exp()
        way = torch.atan2(right, ahead)
        near = chance / (1 + far / CLOSER)
        return torch.stack([chance, 2 * way, 2 * rise, near, far / 10], -1)


def hears_more(_, state: dict, prefix: str, *__) -> None:
    """A memory's from before :data:`CLOSE_AT` loads as it was (:func:`wider`)."""
    all_ = [0] * (2 * len(FADES) + 1)
    wider(state, f"{prefix}project.weight", 1, *all_, len(WATER_AT))


class RoundHead(nn.Module):
    """What is round the player now (logits ``[N, WAYS, SAID]``) from the maps of a
    window's pictures ``[N, T, RAYS]``: what they say together (:func:`remembered`), what
    one who knows the stage knows (:class:`~agentzero.policy.stage.Heart`), and what a small
    network over the ways makes of both, nothing at first."""

    def __init__(self, hidden: int = 128, layers: int = 2):
        super().__init__()
        from agentzero.policy.stage import Heart

        self.register_load_state_dict_pre_hook(hears_more)
        self.register_load_state_dict_pre_hook(says_more)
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
        self.heart = Heart(hidden)
        scale = (*MOVE_SCALE, *POSE_SCALE)
        self.register_buffer("scale", torch.tensor(scale), persistent=False)

    def forward(self, rays: torch.Tensor) -> torch.Tensor:
        with torch.autocast(rays.device.type, enabled=False):
            rays = rays.float()
            mean, weight = remembered(rays)
            now, seen, moved, pose = parts_of(rays[:, -1])
            fade = torch.ones(SAID, dtype=torch.long, device=rays.device)
            fade[THINGS] = fade[FALLS] = 0  # what walks or falls is soon elsewhere
            pick = fade.expand(len(rays), 1, WAYS, SAID)
            m, w = (v.gather(1, pick)[:, 0] for v in (mean, weight))
            known = (m * w + now * GUESS) / (w + GUESS)
            parts = [mean / 4, weight / (1 + weight)]
            parts = [p.transpose(1, 2).flatten(2) for p in parts]
            x = self.project(torch.cat([*parts, now / 4, seen], -1).clamp(-4, 4))
            about = torch.cat([moved, pose], -1) / self.scale
            x = x + self.ways + self.about(about.clamp(-4, 4))[:, None]
            if self.heart.plan.known:
                heard, more = self.heart(rays)
                x, known = x + heard, known + more
            return known + self.out(self.body(x))


class DangerHead(nn.Module):
    """How dangerous it is to go each of the :data:`WAYS` now and, the last, to stay
    (``[N, WAYS + 1]``, as the rules of :mod:`agentzero.rl.drill` weigh it: 1 is a chum five
    units off), read off what the policy says is round the player.

    The plans are a fan: where the rules had someone in danger go, one of the eight went in
    0.99 of the moments (within 45 degrees), the one with the best score in 0.46, though the
    policy was told the true map: which plan is nearest to a player's next two seconds says
    little of which way is safe now. A head asked which way the rules go found it in 0.82 by
    the true map; but the policy's own leaves much open, and then it learnt how often one goes
    each way who knows more, which is not how safe the way is. Asked what each way costs it
    learns the mean of the costs, and the way with the least is the best there is to do with
    what the map says: with an enemy within 5 units the way it says is of danger 2.0 where that
    of the other was 2.8 (any way 3.5, the least 0.8), with one that has left the picture 1.1
    for 2.5 (any 2.5, the least 0.5).

    It is the same whichever way the map is turned, and in a mirror: convolutions round the
    ways, asked of the map and of its mirror image."""

    def __init__(self, hidden: int = 96, layers: int = 3):
        super().__init__()
        self.register_load_state_dict_pre_hook(anew)

        def round_(channels, reach):
            return nn.Conv1d(
                channels, hidden, reach, padding=reach // 2, padding_mode="circular"
            )

        self.first = round_(SAID, 5)
        self.body = nn.ModuleList([round_(hidden, 7) for _ in range(layers)])
        self.whole = nn.ModuleList([nn.Linear(hidden, hidden) for _ in range(layers)])
        self.go, self.stay = nn.Conv1d(hidden, 1, 1), nn.Linear(hidden, 1)
        for part in (self.go, self.stay):
            nn.init.zeros_(part.weight)
            nn.init.zeros_(part.bias)

    def forward(self, said: torch.Tensor) -> torch.Tensor:
        """For the logits ``[N, WAYS, SAID]`` of :class:`RoundHead`, which learn nothing
        from it."""
        with torch.autocast(said.device.type, enabled=False):
            x = torch.sigmoid(said.detach().float()).transpose(1, 2)
            mirror = -torch.arange(WAYS + 1, device=x.device) % WAYS
            mirror[WAYS] = WAYS
            return (self.read(x) + self.read(x[..., mirror[:WAYS]])[:, mirror]) / 2

    def read(self, x: torch.Tensor) -> torch.Tensor:
        """The same for the chances ``[N, SAID, WAYS]`` of a map."""
        x = F.gelu(self.first(x))
        for body, whole in zip(self.body, self.whole):
            x = x + F.gelu(body(x) + whole(x.mean(-1))[..., None])
        return torch.cat([self.go(x)[:, 0], self.stay(x.mean(-1))], 1)


def danger_of(
    dangers: torch.Tensor, way: torch.Tensor, far: torch.Tensor
) -> torch.Tensor:
    """What :class:`DangerHead` says (``[N, WAYS + 1]``) of going the ways ``way`` ``[N, K]``
    (to the right of where the camera looks, radians), between their two, as ``far`` ``[N,
    K]`` as one can (1; 0: staying)."""
    way = way * WAYS / (2 * math.pi)
    k = way.floor()
    side, k = way - k, k.long()
    near, next_ = (dangers.gather(1, (k + i) % WAYS) for i in (0, 1))
    return torch.lerp(
        dangers[:, WAYS:], torch.lerp(near, next_, side), far.clamp(max=1)
    )
