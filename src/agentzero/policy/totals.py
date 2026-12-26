"""Running totals: the 60-frame window policy graded by what has happened so
far at each frame of the chunk, not frame by frame (the user's design of
10-08: the loss need not be a sum of per-frame terms).

A per-frame loss punishes a shot two frames late twice (a frame wrongly held,
a frame wrongly released) and a shot left out once, so a heavy weapon learns
not to shoot. Here every key is compared through its running totals over the
chunk, a 1-D earth mover's distance along time: a press ``k`` frames off
costs about ``k``, a press left out costs the frames it is missing for. From
the model's per-frame probabilities, differentiably:

- **Buttons** (:data:`TOTAL_BUTTONS`), three totals each (:func:`button_totals`):
  the time held so far (the sum of the chance held); the presses so far (the
  chance of a start, held now and not the frame before); and the length of
  the presses released so far (at each release the expected length of the
  hold it ends, :func:`release_lengths`). The labels' totals are counted on
  their latched state (:attr:`agentzero.policy.event_train.Track.held`: the
  IDM's probabilities through its thresholds' latch, which flickers less;
  the player's own buttons), from the state before the chunk (teacher
  forced: the frame before is the agent's own past).
- **The left stick's path** and **the camera's**: the stick's vector (its
  offset over the range, at most 1 long) and the camera's motion (pixels a
  frame, the IDM's turn) summed over the chunk, compared as places a frame
  (Huber's, :data:`PATH_UNITS`).
- **Time weights** (:data:`VARIANTS`): ``forward``, the totals from the
  chunk's start (an early mistake carries into every later frame, so it
  costs more: the earlier the frame, the more exact it must be); ``both``,
  the forward and the backward totals (from the chunk's end), so that an
  event missed costs the same wherever it falls; ``early``, the forward
  totals weighed ``exp(-t / EARLY_TAU)`` (1 s), which puts most of the
  weight on the first second, the frames a late model's step sends before
  the next one comes.

The other buttons keep a plain loss a frame. Each part is over its scale at
the prior (:data:`TOTAL_SCALES`), so that each weighs about 1 there.
"""

import numpy as np
import torch
from torch.nn import functional as F

from agentzero.data.controller import BUTTON_NAMES
from agentzero.idm.actions import STICK_RANGE, stick_rest

TOTAL_BUTTONS = ("zr", "zl", "r", "b", "a", "r_stick", "up", "down")
"""The buttons graded by their running totals: shooting, swimming, the sub
weapon, jumping, A, the special (the right stick's click), the d-pad's up
and down (the signals)."""

TOTAL_INDEX = [BUTTON_NAMES.index(n) for n in TOTAL_BUTTONS]
OTHER_INDEX = [k for k in range(len(BUTTON_NAMES)) if k not in TOTAL_INDEX]
"""The buttons graded frame by frame (cross-entropy) rather than by totals."""

_ON_DEVICE: dict = {}


def on_device(name: str, device) -> torch.Tensor:
    """The loss's constants (``total_index``, ``other_index``, the stick's
    ``rest``) on ``device``, copied there once: a copy from the host waits
    for the GPU's queue, so one inside a step keeps the host from running
    ahead of the GPU (and on win11 costs more than the copy)."""
    key = (name, str(device))
    if key not in _ON_DEVICE:
        if name == "rest":
            value = torch.as_tensor(stick_rest(), dtype=torch.float32)
        else:
            value = torch.tensor(TOTAL_INDEX if name == "total_index" else OTHER_INDEX)
        _ON_DEVICE[key] = value.to(device)
    return _ON_DEVICE[key]


TOTALS = ("held", "presses", "released")
"""A button's three running totals: frames held, presses started, the
length of the presses released."""

VARIANTS = ("forward", "both", "early")

EARLY_TAU = 30.0
"""Frames (1 s) over which the ``early`` variant's weight falls by e: the
first second weighs most (0.37 at 1 s, 0.14 at 2 s), as live play sends the
first frames of each chunk."""

RUN_CAP = 255
"""Frames a hold's running length is kept to (uint8; 8.5 s)."""

TOTAL_SCALES = {"held": 5.0, "presses": 0.3, "released": 5.0}
"""Each button total's distance at which its loss is 1 (a frame's mean
absolute difference of the running totals): the prior's (each button held at
its own rate, read as a soft hold) on 1,598 random chunks of 40 training
jobs, forward totals: 4.8, 0.29 and 5.2 (ZR 10.3, 0.40, 12.4; the d-pad's up
0.03, 0, 0.02). (With independent frames the prior's presses were 3.2: a
steady chance implied a press every few frames, and after 300 steps a policy
pressed nothing; see :func:`presses`.)"""

TECHNIQUE_SCALES = {
    "squid_roll": 0.1,
    "inertia_cancel": 0.36,
    "squid_jump": 0.38,
    "small_hop": 0.22,
    "big_jump": 0.16,
    "strafe": 0.57,
}
"""Each technique's distance at which its loss is 1: that of never doing it
on 1,598 random chunks of 40 training jobs (forward totals; 0.10, 0.61,
0.67, 0.37, 0.41 and 1.12 events a chunk), the squid roll's (0.044, 0.10 a
chunk as it is read since 10-09; 0.025 and 0.06 before) raised to 0.1 so that
a rare move's false alarm does not outweigh the rest."""

PATH_UNITS = {"stick": 3.0, "camera": 20.0}
"""Where Huber's loss turns linear for each path: three frames of a full push
of the left stick, 20 pixels of the camera."""

AIM_UNIT = 5.0
"""Where it turns linear for a camera that has something to aim at (two degrees), at the
slope the other paths' have there: under 20 pixels an error hardly counted, and a shot has
to be within 12."""

AIM_FRAMES, AIM_FINE = 10, 1.0
"""Its first frames, those that are played before the next plan takes its place, are graded
once more, to a pixel, at this weight. Two degrees of a second's turn had counted for little:
asked 30 times a second about a Salmonid that stood still, with a picture two frames old,
hands so taught came within 5 degrees of it in 0.18 of the moments a second and a half
later; with this and the camera swung aside (:func:`~agentzero.policy.lessons.swung`) in
0.78."""

GROUP_WEIGHTS = {"buttons": 4.0, "others": 4.0, "stick": 0.5, "camera": 1.0}
"""Each group's weight: the totals' buttons (their mean, about 1 at the prior)
and the other buttons (a frame's cross-entropy, as the IDM's), the stick's
and the camera's paths (6.2 and 3.0 at the prior, holding still): about 4,
0.2, 3 and 3 there."""


PLAN_WEIGHTS = {"scores": 1.0, "pushed": 4.0}
"""With plans (``EventConfig.plans``): the weight of the scores' cross-entropy
(``log 8``, 2.1, at the start) and of the stick's push a frame (a frame's
cross-entropy, as the other buttons')."""


def time_weights(frames: int, variant: str, device=None) -> torch.Tensor:
    """float ``[frames]``: each frame's weight in the forward totals' distance,
    a mean of 1 (``early``: ``exp(-t / EARLY_TAU)`` normalised)."""
    if variant not in VARIANTS:
        raise ValueError(f"no variant {variant!r}: {VARIANTS}")
    t = torch.arange(frames, dtype=torch.float32, device=device)
    w = torch.exp(-t / EARLY_TAU) if variant == "early" else torch.ones_like(t)
    return w / w.mean()


def distance(
    got: torch.Tensor, want: torch.Tensor, weights: torch.Tensor, both: bool
) -> torch.Tensor:
    """``[...]``: the 1-D earth mover's distance of two per-frame series ``[...,
    H]`` through their running totals, ``mean_t w_t |F_t - G_t|``; with
    ``both`` the mean of the forward and the backward totals' (unweighted
    backward)."""
    forward = (torch.cumsum(got, -1) - torch.cumsum(want, -1)).abs()
    out = (forward * weights).mean(-1)
    if both:
        back = (torch.cumsum(got.flip(-1), -1) - torch.cumsum(want.flip(-1), -1)).abs()
        out = 0.5 * (out + back.mean(-1))
    return out


def path_distance(
    got: torch.Tensor, want: torch.Tensor, unit: float, weights, both: bool
) -> torch.Tensor:
    """``[...]``: two paths' (per-frame steps ``[..., H, 2]``) places a frame,
    Huber's in ``unit``, weighed as :func:`distance`."""

    def gap(a, b):
        return F.smooth_l1_loss(a / unit, b / unit, reduction="none").sum(-1)

    out = (gap(torch.cumsum(got, -2), torch.cumsum(want, -2)) * weights).mean(-1)
    if both:
        back = gap(torch.cumsum(got.flip(-2), -2), torch.cumsum(want.flip(-2), -2))
        out = 0.5 * (out + back.mean(-1))
    return out


def presses(q: torch.Tensor, before: torch.Tensor) -> torch.Tensor:
    """The presses starting at each frame, ``[..., H]``, from the chance held
    ``q`` and the state of the frame before the chunk ``before`` (0 or 1,
    ``[...]``): the rises of the chance held. The chance is read as a soft
    hold (a hold under way with that chance, the frames together), so that a
    steady 0.3 is a hold that may be under way throughout, not one that
    starts and stops at random every few frames (which independent frames
    would make it, and which would teach a policy unsure what comes to press
    nothing); on 0 and 1 these are the press starts exactly."""
    prev = torch.cat([before[..., None].to(q.dtype), q[..., :-1]], -1)
    return F.relu(q - prev)


def release_lengths(
    q: torch.Tensor, before: torch.Tensor, run: torch.Tensor, table: bool | None = None
):
    """The lengths of the presses released at each frame, ``[..., H]``: the
    falls of the chance held (a soft hold, as :func:`presses` reads it),
    each times the length of the hold under way, which grows by one a frame
    for the part held the frame before and starts at one for a part just
    risen, from the hold under way before the chunk (``before``, ``run``
    frames long); on 0 and 1 these are the released holds' lengths
    exactly.

    The length's recurrence ``L_s = 1 + k_s L_{s-1}`` (``k_s`` the part of
    frame ``s``'s hold held the frame before) is solved at once rather than
    frame by frame, ``L_s = sum_j prod_{j < i <= s} k_i + prod_{i <= s} k_i
    L_{-1}``, through an ``[..., H, H]`` table of the products, ``exp(C_s -
    C_j)`` with ``C`` the running sum of ``log k``: a few kernels for the
    chunk instead of a few a frame, which on the GPU took most of a step's
    time (and not ``cumprod``, whose backward asks the GPU whether a factor
    is 0 and so waits for it); on the host (``table`` False, the default
    there: the scorer's chains), frame by frame, which saves the table's
    work."""
    prev = torch.cat([before[..., None].to(q.dtype), q[..., :-1]], -1)
    kept = torch.minimum(prev, q) / q.clamp(min=1e-6)  # [..., H]: k_s
    if not (q.is_cuda if table is None else table):  # the recurrence itself
        length = run.to(q.dtype) * before.to(q.dtype)  # L_{-1}
        lengths = []
        for s in range(q.shape[-1]):
            lengths.append(length)  # L_{s-1}, frame s's
            length = 1 + kept[..., s] * length
        return F.relu(prev - q) * torch.stack(lengths, -1)
    logs = torch.cumsum(kept.clamp(min=1e-20).log(), -1)  # C_s
    frames = q.shape[-1]
    i = torch.arange(frames, device=q.device)
    counted = i[:, None] <= i[None, :]  # [j, s]: j <= s
    gap = torch.where(counted, logs[..., None, :] - logs[..., :, None], -torch.inf)
    first = run.to(q.dtype) * before.to(q.dtype)  # L_{-1}
    length = gap.exp().sum(-2) + logs.exp() * first[..., None]
    length = torch.cat([first[..., None], length[..., :-1]], -1)  # L_{s-1}
    return F.relu(prev - q) * length


def label_series(held: torch.Tensor, run: torch.Tensor) -> dict[str, torch.Tensor]:
    """A button's labels as per-frame series of its totals from the chunk's
    frames' latched state ``held`` (bool ``[..., H + 1]``, the frame before
    first) and the hold's running length ``run`` (``[..., H + 1]``): held
    (0/1), press starts, the lengths released."""
    x = held.float()
    now, prev = x[..., 1:], x[..., :-1]
    return {
        "held": now,
        "presses": now * (1 - prev),
        "released": prev * (1 - now) * run[..., :-1].float(),
    }


def button_series(q: torch.Tensor, before: torch.Tensor, run: torch.Tensor) -> dict:
    """The model's per-frame series of a button's totals (see
    :func:`label_series`) from its chance held ``q`` ``[..., H]``."""
    return {
        "held": q,
        "presses": presses(q, before),
        "released": release_lengths(q, before, run),
    }


def stick_vectors(sticks: torch.Tensor) -> torch.Tensor:
    """The left stick's vector ``[..., 2]`` from raw sticks ``[..., >= 2]``:
    its offset from rest over the range, at most 1 long."""
    rest = on_device("rest", sticks.device)
    v = (sticks[..., :2].float() - rest) / STICK_RANGE
    n = v.norm(dim=-1, keepdim=True)
    return v * (n.clamp(max=1.0) / n.clamp(min=1e-6))


def hits(got: torch.Tensor, want: torch.Tensor, tolerance: int = 3) -> tuple:
    """Press starts (bool ``[N, H]``) matched within ``tolerance`` frames: the
    label's starts with a predicted one that near, the predicted with a
    label's, and their counts (a reading aid; the loss has no tolerance)."""
    kernel = torch.ones(1, 1, 2 * tolerance + 1, device=got.device)

    def near(x):
        return F.conv1d(x.float()[:, None], kernel, padding=tolerance)[:, 0] > 0

    return (
        float((want & near(got)).sum()),
        float(want.sum()),
        float((got & near(want)).sum()),
        float(got.sum()),
    )


# ------------------------------------------------------------- techniques


def onsets(x: torch.Tensor) -> torch.Tensor:
    """bool ``[..., H]``: the frames a held state ``x`` (bool) starts."""
    prev = torch.cat([torch.zeros_like(x[..., :1]), x[..., :-1]], -1)
    return x & ~prev


def shifted(x: torch.Tensor, k: int, fill=0) -> torch.Tensor:
    """``x`` ``[..., H, ...]`` along its frames (dim 1) ``k`` frames later
    (frame ``t`` holds ``x[t - k]``), the first ``k`` filled."""
    if k <= 0:
        return x
    pad = torch.full_like(x[:, :k], fill)
    return torch.cat([pad, x[:, :-k]], 1)


def ahead(x: torch.Tensor, k: int) -> torch.Tensor:
    """``x`` ``[N, H, ...]`` along its frames ``k`` frames earlier (frame
    ``t`` holds ``x[t + k]``), the last ``k`` 0; ``k`` below 0,
    :func:`shifted`."""
    if k <= 0:
        return shifted(x, -k)
    pad = torch.zeros_like(x[:, :k])
    return torch.cat([x[:, k:], pad], 1)


ROLL_WAY = (5, 12)
"""The frames before a jump whose stick gives the swim's way (5 to 12
before), and whose swim must hold, for :func:`techniques`' squid roll."""

ROLL_FLICK = (-4, 3)
"""The frames around a jump (4 before to 3 after) in which the stick turned
against the swim makes it a squid roll: the player's flicks come 3 frames
before the jump to 3 after it (on his sessions' 1,956 jumps while swimming,
the first frame against the swim: 112 at -3..-1, 79 at the jump, 33 at
+1..+3)."""


def window_sum(x: torch.Tensor, near: int, far: int) -> torch.Tensor:
    """``sum(shifted(x, k) for k in range(near, far + 1))``: each frame's sum
    of ``x`` (``[N, H, ...]``) ``near`` to ``far`` frames before it (0 before
    the chunk), through one running sum."""
    pad = x.new_zeros((x.shape[0], far + 1, *x.shape[2:]))
    c = torch.cumsum(torch.cat([pad, x], 1), 1)
    h = x.shape[1]
    return c[:, far + 1 - near : far + 1 - near + h] - c[:, :h]


def window_min(x: torch.Tensor, near: int, far: int) -> torch.Tensor:
    """The least of ``shifted(x, k)`` for ``k`` from ``near`` to ``far`` a
    frame (``x`` ``[N, H]``; 0 before the chunk)."""
    padded = torch.cat([x.new_zeros((x.shape[0], far)), x], 1)
    return padded.unfold(1, far - near + 1, 1)[:, : x.shape[1]].amin(-1)


TECHNIQUES = (
    "squid_roll",
    "inertia_cancel",
    "squid_jump",
    "small_hop",
    "big_jump",
    "strafe",
)
"""The multi-key techniques counted from the keys (:func:`techniques`), each
checked on the user's marked practice sessions (events a second inside each
marked span, from his true input; 10-08):

- ``squid_roll``: a jump (B) while swimming (squid form, the stick pushed,
  in most of the 8 frames from 12 to 5 before) with the stick pointing
  against the swim's way (by 90 degrees or more: the game's "the opposite
  way") at some frame from 4 before the jump to 3 after
  (:data:`ROLL_FLICK`; the reading of 10-09, widened since the roll is in
  constant use; it was a flick within the 2 frames before the jump and
  against by 97 degrees). On the validation waves 3.5 a minute in Azu's
  videos, 4.1 in the other top players', 1.3 in the user's own (the reading
  before: 1.8, 2.2, 1.2), of 15, 17 and 10 jumps a minute while swimming;
- ``inertia_cancel``: R pressed in squid form while swimming (the user's
  way: ZL held at the press, the stick pushed; R held about 10 frames): 0.52
  and 0.31 in its two spans, 0.62 in the jumps' (where he used it too), at
  most 0.14 elsewhere;
- ``squid_jump``: a jump started in squid form (common: 0.35 to 0.83 in
  every span with movement);
- ``small_hop`` and ``big_jump``: B released after a short press (at most
  :data:`HOP_FRAMES`) or a long one (:data:`BIG_JUMP_FRAMES` or more): the
  jumps' practice holds B 4, 5 and 16 frames at its quartiles, every other
  span 3 to 7 (the egg grabs' 5 to 18). Big jumps 0.22 a second in the jumps'
  span and 0.23 in the egg grabs', at most 0.04 elsewhere; small hops in
  every span with jumps (0.2 to 0.6);
- ``strafe``: shooting started while moving sideways (the main weapon's
  strafe): 0.94 in its span, at most 0.04 in the others.

Not told apart by the keys alone: the egg toss and the bomb throw (R
pressed out of squid form: 6 of the 7 presses in the egg toss's span, but as
often in the squid roll's, the inertia cancel's and the jumps'), the fast
wall climb and egg runs (they need what is on screen)."""

HOP_FRAMES = 6
"""Frames of B held at most for a small hop."""

BIG_JUMP_FRAMES = 12
"""Frames of B held at least for a big jump."""


def hold_lengths(x: torch.Tensor) -> torch.Tensor:
    """long ``[N, H]``: each frame's running length of the hold of bool ``x``
    ``[N, H]`` (0 released)."""
    run = torch.zeros_like(x, dtype=torch.long)
    for t in range(x.shape[1]):
        run[:, t] = torch.where(x[:, t], (run[:, t - 1] if t else 0) + 1, 0)
    return run


def techniques(
    held: dict[str, torch.Tensor],
    stick: torch.Tensor,
    b_run: torch.Tensor | None = None,
) -> dict[str, torch.Tensor]:
    """Each technique's events (bool ``[N, H]``, :data:`TECHNIQUES`) from the
    held buttons (bool ``[N, H]`` by name) and the left stick's vectors ``[N,
    H, 2]``; ``b_run`` (``[N, H + 1]``, from the frame before the chunk), B's
    holds' running lengths when they are known (training's strips), which
    saves counting them."""
    pushed = stick.norm(dim=-1) > 0.5
    zl, b, r, zr = held["zl"], held["b"], held["r"], held["zr"]
    jump = onsets(b)
    swim = (zl & pushed).float()
    near, far = ROLL_WAY
    swim_before = window_sum(swim, near, far) / (far - near + 1)
    way = window_sum(stick, near, far) / (far - near + 1)  # the swim's way
    flick = torch.zeros_like(jump)
    for k in range(ROLL_FLICK[0], ROLL_FLICK[1] + 1):  # the stick k frames on
        there = ahead(stick, k)
        flick = flick | (((there * way).sum(-1) <= 0) & (there.norm(dim=-1) > 0.3))
    flick = flick & (way.norm(dim=-1) > 0.3)
    sideways = (stick[..., 0].abs() > 0.6) & (stick[..., 1].abs() < 0.4)
    if b_run is None:
        released = shifted(b, 1, False) & ~b
        length = shifted(hold_lengths(b), 1)
    else:  # the frame before each frame, the chunk's first's from the strip
        length = b_run[:, :-1].long()
        released = (length > 0) & ~b
    return {
        "squid_roll": jump & (swim_before >= 0.6) & flick,
        "inertia_cancel": onsets(r) & zl & pushed,
        "squid_jump": jump & zl,
        "small_hop": released & (length <= HOP_FRAMES),
        "big_jump": released & (length >= BIG_JUMP_FRAMES),
        "strafe": onsets(zr & sideways),
    }


def soft_techniques(
    q: dict[str, torch.Tensor],
    stick: torch.Tensor,
    before: dict,
    push: torch.Tensor | None = None,
) -> dict[str, torch.Tensor]:
    """The chance of each technique's event a frame from the model's chances
    held (``q`` by name, ``[N, H]``) and its stick ``[N, H, 2]``, as products
    of the conditions (independent frames; ``before``: each button's state
    the frame before the chunk), for the techniques' running totals; ``push``
    ``[N, H]``, the chance the stick is pushed when the model gives it (with
    plans), else read off the stick's length."""
    if push is None:
        push = torch.sigmoid((stick.norm(dim=-1) - 0.5) * 10)
    jump = presses(q["b"], before["b"])
    swim = q["zl"] * push
    near, far = ROLL_WAY
    swim_before = window_sum(swim, near, far) / (far - near + 1)
    way = window_sum(stick, near, far) / (far - near + 1)
    length = way.norm(dim=-1, keepdim=True)
    unit = way / length.clamp(min=1e-6)
    still = torch.ones_like(swim)  # the chance the stick never turns against it
    for k in range(ROLL_FLICK[0], ROLL_FLICK[1] + 1):
        there = ahead(stick, k)
        back = torch.sigmoid(-(there * unit).sum(-1) * 10)
        back = back * torch.sigmoid((there.norm(dim=-1) - 0.3) * 10)
        still = still * (1 - back)
    flick = (1 - still) * torch.sigmoid((length[..., 0] - 0.3) * 10)
    side = torch.sigmoid((stick[..., 0].abs() - 0.6) * 10) * torch.sigmoid(
        (0.4 - stick[..., 1].abs()) * 10
    )
    shoot = q["zr"] * side
    shoot_prev = torch.cat([torch.zeros_like(shoot[:, :1]), shoot[:, :-1]], 1)
    b_prev = torch.cat([before["b"][:, None].float(), q["b"][:, :-1]], 1)
    released = F.relu(b_prev - q["b"])

    return {
        "squid_roll": jump * torch.sigmoid((swim_before - 0.55) * 10) * flick,
        "inertia_cancel": presses(q["r"], before["r"]) * q["zl"] * push,
        "squid_jump": jump * q["zl"],
        "small_hop": F.relu(released - window_min(q["b"], 1, HOP_FRAMES + 1)),
        "big_jump": torch.minimum(released, window_min(q["b"], 1, BIG_JUMP_FRAMES)),
        "strafe": F.relu(shoot - shoot_prev),
    }


# ------------------------------------------------------------------- loss


def totals_loss(
    outputs: dict,
    batch: dict,
    frames: int,
    first: int,
    variant: str,
    techniques_weight: float = 0.0,
    anchor: float = 0.0,
) -> dict[str, torch.Tensor]:
    """The running totals' loss of a window policy's chunks (see the module
    docs): over the counted positions from ``first`` on (``outputs["direct"]``
    holds those positions' chunks, :data:`~agentzero.policy.events.TOTAL_PARTS`),
    each position's ``frames`` frames counted while every frame up to them
    does; ``totals`` and each part (``totals_<button>_<total>``, the paths,
    the other buttons), and with ``techniques_weight`` the techniques'
    running totals of presses too. ``anchor`` weighs a plain cross-entropy a
    frame of the totals' buttons too (``totals_anchor``): the totals'
    distances are least at the median of what may come (a button pressed in
    55% of the chunks, the sub weapon's, held a median 5% of a chunk against
    a mean 16%), the cross-entropy at the mean, which live play draws
    from.

    With ``batch["ahead_delay"]`` (long ``[B, T']``, ev13's prefix: each
    chunk's first frames given as done), only the frames from each delay on
    are graded: the frames before it are the player's own in every series
    (the buttons held, each plan's stick and camera), so that the running
    totals, the nearest plan and its score count from the delay, from the
    state the given frames leave, and the per-frame losses leave them out.

    A teacher's labels (:mod:`agentzero.policy.lessons`) may say less than a
    player's: a chunk with a stick (or a camera) unknown at any frame, NaN, is
    not graded for it, and ``batch["ahead_graded"]`` (float ``[8]``) is 1 at the
    totals' buttons the labels speak of (then the others are not graded). With
    ``batch["ahead_aimed"]`` its camera goes where there is something to aim at,
    whichever way it walks: every plan is graded for it, and the nearest is the one
    whose stick is. Taught as a player's, the eight had shared out the aims among them:
    the best was 2 degrees off half a second later and the one taken 7, where not to turn
    at all was 6 off; and a plan taken for its way, off the water, aimed elsewhere."""
    from agentzero.idm.actions import STICK_RANGE
    from agentzero.policy.chunks import strip_windows
    from agentzero.policy.events import MOVE_FROM, split_direct

    plans = outputs.get("plans")
    parts = split_direct(
        outputs["direct"].float(), totals=True, plans=plans is not None
    )
    t = batch["mask"].shape[1] - first

    def take(x):  # frames u - 1 ... u + frames - 1
        return strip_windows(x[:, first:], frames, t)

    ok = take(batch["ahead_valid"])[:, :, 1:] & batch["ahead_from"][None, first:, None]
    run_ok = torch.cumprod(ok.float(), -1)  # counted while every frame up to it is
    whole = run_ok[..., -1]
    m = whole > 0  # chunks wholly counted: every total over the whole chunk
    weights = time_weights(frames, variant, ok.device)
    both = variant == "both"
    losses = {}
    q = torch.sigmoid(parts["buttons"])
    held = take(batch["ahead_held"])  # [B, T', H + 1, 8]
    run = take(batch["ahead_run"]).long()
    total_index = on_device("total_index", q.device)
    graded, aimed = batch.get("ahead_graded"), bool(batch.get("ahead_aimed", False))
    delay = batch.get("ahead_delay")
    after = None  # [B, T', H]: the frames graded (from each chunk's delay on)
    q_total = q[..., total_index]
    if delay is not None:
        after = torch.arange(frames, device=q.device) >= delay[:, first:, None]
        q_total = torch.where(after[..., None], q_total, held[..., 1:, :].float())
        ok = ok & after
    group = []
    # Every button at once, the frames last: [B, T', 8, H (+1)]
    want = label_series(held.movedim(-1, -2), run.movedim(-1, -2))
    got = button_series(q_total.movedim(-1, -2), held[..., 0, :], run[..., 0, :])
    for total in TOTALS:
        d = distance(got[total], want[total], weights, both) / TOTAL_SCALES[total]
        each = (d * m[..., None]).sum((0, 1)) / m.sum().clamp(min=1)  # [8]
        for j, name in enumerate(TOTAL_BUTTONS):
            losses[f"totals_{name}_{total}"] = each[j]
        group.append(each)
    group = torch.stack(group)
    if graded is not None:
        group = group * graded * (len(graded) / graded.sum())
    losses["totals_buttons"] = group.mean()
    others = on_device("other_index", q.device)
    labels = take(batch["ahead_buttons"])[:, :, 1:].float()
    if anchor:  # the totals' buttons' chance held at the mean too
        bce = F.binary_cross_entropy_with_logits(
            parts["buttons"][..., total_index],
            held[..., 1:, :].float(),
            reduction="none",
        )
        if graded is not None:
            bce = bce * graded * (len(graded) / graded.sum())
        bce = bce.mean(-1)
        losses["totals_anchor"] = (bce * ok).sum() / ok.sum().clamp(min=1)
    bce = F.binary_cross_entropy_with_logits(
        parts["buttons"][..., others], labels[..., others], reduction="none"
    ).mean(-1)
    losses["totals_others"] = (bce * ok).sum() / ok.sum().clamp(min=1)
    if graded is not None:
        losses["totals_others"] = losses["totals_others"] * 0.0
    stick = stick_vectors(take(batch["ahead_sticks"])[:, :, 1:])
    told = torch.isfinite(stick).all(-1)  # the frames whose stick is known
    steered = told.all(-1) & m
    stick = torch.where(told[..., None], stick, 0.0)
    camera = take(batch["ahead_turn"])[:, :, 1:].float()
    known = torch.isfinite(camera).all(-1).all(-1) & m
    camera = torch.where(torch.isfinite(camera), camera, 0.0)
    push = None
    if plans is None:
        own, own_camera = parts["stick"], parts["camera"]
        if after is not None:  # the given frames the player's
            own = torch.where(after[..., None], own, stick)
            own_camera = torch.where(after[..., None], own_camera, camera)
        d = path_distance(own, stick, PATH_UNITS["stick"], weights, both)
        losses["totals_stick"] = (d * steered).sum() / steered.sum().clamp(min=1)
        d = path_distance(own_camera, camera, PATH_UNITS["camera"], weights, both)
        losses["totals_camera"] = (d * known).sum() / known.sum().clamp(min=1)
    else:  # the plan nearest the player's paths alone (winner takes all)
        plans = plans.float()  # [B, T', K, H, 4]
        if after is not None:  # every plan's given frames the player's
            truth = torch.cat([stick, camera], -1)[:, :, None]
            plans = torch.where(after[:, :, None, :, None], plans, truth)
        each = plans[..., :2].shape  # the targets beside every plan
        d_stick = path_distance(
            plans[..., :2],
            stick[:, :, None].expand(each),
            PATH_UNITS["stick"],
            weights,
            both,
        )
        d_camera = path_distance(
            plans[..., 2:],
            camera[:, :, None].expand(each),
            AIM_UNIT if aimed else PATH_UNITS["camera"],
            weights,
            both,
        )
        d_camera = d_camera * known[..., None]
        if aimed:
            d_camera = d_camera * (AIM_UNIT / PATH_UNITS["camera"])
            near = path_distance(
                plans[..., :AIM_FRAMES, 2:],
                camera[:, :, None, :AIM_FRAMES].expand(*each[:3], -1, -1),
                1.0,
                1.0,
                False,
            ).mean(-1)
            losses["totals_aim"] = (near * known).sum() / known.sum().clamp(min=1)
        d_stick = d_stick * steered[..., None]
        joint = GROUP_WEIGHTS["stick"] * d_stick
        if not aimed:
            joint = joint + GROUP_WEIGHTS["camera"] * d_camera
        best = joint.detach().argmin(-1)  # [B, T']

        def picked(x):  # the best plan's of [B, T', K, ...]
            index = best.view(*best.shape, 1, *([1] * (x.dim() - 3)))
            return x.gather(2, index.expand(*best.shape, 1, *x.shape[3:]))[:, :, 0]

        losses["totals_stick"] = (
            picked(d_stick) * steered
        ).sum() / steered.sum().clamp(min=1)
        d_camera = d_camera.mean(-1) if aimed else picked(d_camera)
        losses["totals_camera"] = (d_camera * known).sum() / known.sum().clamp(min=1)
        ce = F.cross_entropy(
            outputs["scores"].float().flatten(0, 1), best.flatten(), reduction="none"
        ).view_as(best)
        shown = steered if aimed else known | steered  # a plan is nearest to something
        losses["totals_scores"] = (ce * shown).sum() / shown.sum().clamp(min=1)
        pushed = (stick.norm(dim=-1) >= MOVE_FROM / STICK_RANGE).float()
        bce = F.binary_cross_entropy_with_logits(
            parts["pushed"][..., 0], pushed, reduction="none"
        )
        losses["totals_pushed"] = (bce * (ok & told)).sum() / (ok & told).sum().clamp(
            min=1
        )
        own = picked(plans[..., :2])
        push = torch.sigmoid(parts["pushed"][..., 0])
        with torch.no_grad():  # how often the most chosen plan is the best
            won = best[..., None] == torch.arange(plans.shape[2], device=best.device)
            share = (won.float() * m[..., None]).sum((0, 1)) / m.sum().clamp(min=1)
            losses["totals_plan_top"] = share.max()
    losses["totals"] = sum(
        GROUP_WEIGHTS[g] * losses[f"totals_{g}"]
        for g in ("buttons", "others", "stick", "camera")
    )
    if plans is not None:
        losses["totals"] = losses["totals"] + sum(
            PLAN_WEIGHTS[g] * losses[f"totals_{g}"] for g in ("scores", "pushed")
        )
    if plans is not None and aimed:
        losses["totals"] = losses["totals"] + AIM_FINE * losses["totals_aim"]
    if anchor:
        losses["totals"] = (
            losses["totals"]
            + anchor * GROUP_WEIGHTS["others"] * losses["totals_anchor"]
        )
    if techniques_weight:  # each chunk a row: [B * T', H]

        def flat(x):
            return x.reshape(-1, *x.shape[2:])

        before = {n: flat(held[..., 0, j]) for j, n in enumerate(TOTAL_BUTTONS)}
        soft = soft_techniques(
            {n: flat(q_total[..., j]) for j, n in enumerate(TOTAL_BUTTONS)},
            flat(own),
            before,
            None if push is None else flat(push),
        )
        mine = {n: flat(held[..., 1:, j]) for j, n in enumerate(TOTAL_BUTTONS)}
        b_run = flat(run[..., TOTAL_BUTTONS.index("b")])
        events = techniques(mine, flat(stick), b_run)
        group = []
        mf = flat(m)
        for name in TECHNIQUES:
            if after is not None:  # the given frames' events the player's
                soft[name] = torch.where(flat(after), soft[name], events[name].float())
            d = distance(soft[name], events[name].float(), weights, both)
            value = (d * mf).sum() / mf.sum().clamp(min=1) / TECHNIQUE_SCALES[name]
            losses[f"totals_tech_{name}"] = value
            group.append(value)
        losses["totals_techniques"] = torch.stack(group).mean()
        losses["totals"] = (
            losses["totals"] + techniques_weight * losses["totals_techniques"]
        )
    with torch.no_grad():  # the frames' agreement, for the logs
        losses["totals_acc_buttons"] = (
            ((q > 0.5) == (labels > 0.5)).float().mean(-1) * ok
        ).sum() / ok.sum().clamp(min=1)
    return losses


LOSS_BATCH = (
    "mask",
    "ahead_valid",
    "ahead_from",
    "ahead_held",
    "ahead_run",
    "ahead_buttons",
    "ahead_sticks",
    "ahead_turn",
)
"""The batch's tensors :func:`totals_loss` reads (and ``ahead_delay`` when
it has one)."""

OPTIONAL_BATCH = ("ahead_delay",)
"""The batch's tensors :func:`totals_loss` reads when they are there."""


class GraphedTotals:
    """:func:`totals_loss` as two CUDA graphs, its forward and its backward
    (``torch.cuda.make_graphed_callables``): each step's hundreds of small
    kernels are then two launches, which on win11 cost more than the kernels
    themselves. Made at the first call from that step's tensors; every
    training step's batch has the same shapes. Call it as
    :func:`totals_loss` with the training's ``outputs`` and ``batch``: the
    losses come back as views of one vector, ``totals`` the one that takes
    gradients."""

    OUTPUTS = ("direct", "plans", "scores")
    """The model's outputs the loss reads, those it has, in this order."""

    def __init__(self, *args) -> None:
        self.args = args  # totals_loss's after outputs and batch
        self.names: list[str] | None = None
        self.outputs: tuple[str, ...] = ()
        self.inputs: tuple[str, ...] = LOSS_BATCH
        self.graphed = None

    def plain(self, *tensors: torch.Tensor):
        k = len(self.outputs)
        losses = totals_loss(
            dict(zip(self.outputs, tensors[:k])),
            dict(zip(self.inputs, tensors[k:])),
            *self.args,
        )
        if self.names is None:
            self.names = [k for k in losses if k != "totals"]
        parts = torch.stack([losses[k].detach().float() for k in self.names])
        return losses["totals"], parts

    def __call__(self, outputs: dict, batch: dict) -> dict[str, torch.Tensor]:
        if self.graphed is None:
            self.outputs = tuple(k for k in self.OUTPUTS if k in outputs)
            self.inputs = LOSS_BATCH + tuple(k for k in OPTIONAL_BATCH if k in batch)
        given = tuple(outputs[k] for k in self.outputs)
        tensors = tuple(batch[k] for k in self.inputs)
        if self.graphed is None:  # the graphs' own inputs, copied into each step
            sample = tuple(x.detach().clone().requires_grad_() for x in given)
            sample += tuple(t.detach().clone() for t in tensors)
            self.graphed = torch.cuda.make_graphed_callables(self.plain, sample)
        total, parts = self.graphed(*given, *tensors)
        return {"totals": total} | dict(zip(self.names, parts.unbind()))


def plan_anchors(
    stick: torch.Tensor,
    camera: torch.Tensor,
    k: int,
    iters: int = 40,
    seed: int = 0,
) -> torch.Tensor:
    """``[k, H, 4]``: the k-means centres of chunks' paths, each a plan's
    anchor (``EventConfig.plans``), from the chunks' left stick vectors
    ``stick`` and camera motions ``camera`` (``[N, H, 2]`` each, every
    frame counted and the camera known), compared as the loss compares
    plans: their running positions over each path's unit
    (:data:`PATH_UNITS`), the stick's and the camera's weighed as
    :data:`GROUP_WEIGHTS` (squared, not Huber's); k-means++ seeding, a frame's
    steps out (stick vectors and motions, :data:`~agentzero.policy.events.PLAN_PARTS`)."""
    g = torch.Generator().manual_seed(seed)
    scale = torch.tensor(
        [GROUP_WEIGHTS["stick"] ** 0.5 / PATH_UNITS["stick"]] * 2
        + [GROUP_WEIGHTS["camera"] ** 0.5 / PATH_UNITS["camera"]] * 2
    )
    steps = torch.cat([stick, camera], -1).float().cpu()
    n, h = steps.shape[:2]
    points = (torch.cumsum(steps, 1) * scale).flatten(1)
    centres = points[torch.randint(n, (1,), generator=g)]
    for _ in range(1, k):  # k-means++: each next centre far from the others
        far = torch.cdist(points, centres).min(1).values ** 2
        pick = torch.multinomial(far / far.sum().clamp(min=1e-12), 1, generator=g)
        centres = torch.cat([centres, points[pick]])
    for _ in range(iters):
        nearest = torch.cdist(points, centres).argmin(1)
        for j in range(k):
            if (nearest == j).any():
                centres[j] = points[nearest == j].mean(0)
    places = centres.view(k, h, 4) / scale
    return torch.diff(places, dim=1, prepend=torch.zeros(k, 1, 4))


def held_runs(held: np.ndarray, cap: int = RUN_CAP) -> np.ndarray:
    """uint8 ``[F, k]``: each frame's running length of the hold under way
    (0 released), capped at ``cap``, of bool ``held`` ``[F, k]``."""
    out = np.zeros(held.shape, np.uint8)
    run = np.zeros(held.shape[1], np.int64)
    for f in range(len(held)):
        run = np.where(held[f], np.minimum(run + 1, cap), 0)
        out[f] = run
    return out
