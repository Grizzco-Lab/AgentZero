"""Chunks: the event policy predicting every frame of the next one or two
seconds, not the next frame alone (the user's proposal of 2026-10-08).

The event policy (:mod:`agentzero.policy.events`) learns the action of one
frame, ``lead`` frames after the newest one seen. Whatever the frames show
carries on into that frame, so its loss rewards carrying on ("the step
before gives the next"), and nothing in it grades the steps that lead to a
kill: turning toward the target, walking up to it. Here the same policy,
from the same 8 s of past, also predicts each frame of the ``H`` frames
from the target (30: one second, 60: two), with the loss over all of them
against the player's labels. Two kinds:

- **Per frame** (``EventConfig.ahead`` = ``H``): every frame's heads as the
  target's are (:data:`~agentzero.policy.events.AHEAD_PARTS`: ZR's and the
  movement's hazards, the push's direction, the other buttons, the camera
  turn), the target's from the policy's own heads and the ``H - 1`` later
  ones from ``ahead_head``. Each later frame is trained as the target is
  (:func:`ahead_loss`): its hazards on the frames of their state, the state
  of the frame before it the label's (teacher forced, as at the target), so
  a chunk is a chain of held states the decoder draws through. The loss is
  the mean over the ``H`` frames (:func:`chunk_total`): every frame weighs
  as much as the next one.
- **Maneuvers** (``EventConfig.maneuvers`` = ``K``): independent per-frame
  losses average the alternatives (turning left or right becomes not
  turning). The players' chunks are clustered into ``K`` prototypes
  (:func:`fit_maneuvers`: k-means over :data:`MANEUVER_FEATURES` averaged
  over ``bin`` frames, on the training jobs; ``K`` chosen by how well the
  prototypes rebuild held-out chunks) and the policy gives a categorical
  over them (:func:`maneuver_loss`: the cross-entropy of the prototype
  nearest the player's chunk from the target, weighing as the per-frame
  kind's later frames do, :data:`MANEUVER_WEIGHT`), beside its own heads
  for the target.

Training gathers each window's labels from the frame before its first
target to ``H - 1`` frames past its last (``EventData.batch`` with
``ahead``, the ``ahead_*`` strips), a frame counting only inside its
window's range; :func:`strip_windows` reads them as ``[B, T, H + 1]``
(entry ``k`` is frame ``u - 1 + k`` of the position whose target is ``u``).

Live, the policy still predicts at every frame and sends the next frame's
action alone (its own heads; ``agentzero-play``); when a step takes longer
than a frame, the frames until the next step take the newest chunk's later
frames in turn (:class:`ChunkPlan`, the receding horizon), so the latency's
frames are filled by the prediction rather than the last action held.

Usage::

    uv run python -m agentzero.policy.chunks maneuvers --control
        runs/policy/ev6-still8-s1/args.json --frames 60 --bin 3
        --k 16 32 64 128 256 512 --out runs/chunks/maneuvers-60.npz
"""

import argparse
import functools
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from agentzero.data.controller import BUTTON_NAMES
from agentzero.idm.actions import (
    STICK,
    STICK_LENGTHS,
    STICK_RANGE,
    TURN,
    stick_class_vectors,
    stick_rest,
    turn,
)
from agentzero.idm.model import LOSS_WEIGHTS
from agentzero.policy.events import (
    DIRECTION_WEIGHT,
    HAZARD_WEIGHT,
    HAZARDS,
    MOVE_FROM,
    START_WEIGHT,
    ZR,
    split_ahead,
)

MANEUVER_FEATURES = (
    "zr",
    "move",
    "stick_x",
    "stick_y",
    "zl",
    "r",
    "b",
    "a",
    "turn_x",
    "turn_y",
)
"""A frame of a maneuver: ZR held and moving (the event states), the left
stick's push (its offset from rest over
:data:`~agentzero.idm.actions.STICK_RANGE`, at most 1 long; 0 at rest), the
other main buttons (swimming, the sub weapon, jumping, A: the labels'
probabilities for the corpus), and the camera turn over
:data:`TURN_UNIT` (at most :data:`TURN_CLIP`)."""

MANEUVER_BUTTONS = tuple(BUTTON_NAMES.index(n) for n in ("zl", "r", "b", "a"))

TURN_UNIT = 8.0
"""Pixels a frame (at 640 x 360) a maneuver's turn counts as 1: a fast
turn, about a degree of yaw a frame."""

TURN_CLIP = 4.0

MANEUVER_WEIGHT = 1.5
"""Weight of the maneuver's cross-entropy against the per-frame kind's
later frames' loss: about their loss at the prior (7) over the
cross-entropy of the prototypes' frequencies (4 to 5 for 64 to 256)."""


# ------------------------------------------------------------------ strips


def strip_windows(x: torch.Tensor, frames: int, positions: int) -> torch.Tensor:
    """A strip ``[B, >= positions + frames, ...]`` (frame ``u_0 - 1 + i`` at
    ``i``, ``u_0`` the first target) as ``[B, positions, frames + 1, ...]``:
    entry ``[b, p, k]`` is frame ``u_p - 1 + k`` of position ``p`` (a
    view)."""
    w = x[:, : positions + frames].unfold(1, frames + 1, 1)
    return w if x.dim() == 2 else w.movedim(-1, 2)


def strip_turn(batch: dict) -> tuple[torch.Tensor, torch.Tensor]:
    """The strip's camera turn (float ``[B, T + H, 2]``, pixels a frame) and
    whether each window's is known (bool ``[B]``)."""
    coef = batch["turn_coef"].float()
    known = ~coef.isnan().any(-1)
    coef = torch.where(known[:, None], coef, 0.0)
    value = turn(
        batch["ahead_gyro"].float(), batch["ahead_sticks"].float(), coef[:, None]
    )
    return value, known


def counted(batch: dict, frames: int) -> torch.Tensor:
    """bool ``[B, T, frames + 1]``: each position's strip frames that count
    (counted, inside the window's range, and the position past
    ``min_context``)."""
    t = batch["mask"].shape[1]
    valid = strip_windows(batch["ahead_valid"], frames, t)
    return valid & batch["ahead_from"][None, :t, None]


def chunk_frames(config) -> int:
    """Frames of an event policy's chunk past its targets (0: no chunk): the
    strips ``EventData.batch`` gathers for its losses."""
    ahead = getattr(config, "ahead", 0)
    frames = max(ahead if ahead > 1 else 0, getattr(config, "maneuver_frames", 0))
    return max(frames, getattr(config, "direct", 0))


# ------------------------------------------------------------- the raw keys


DIRECT_WEIGHTS = {"buttons": 4.0, "sticks": 1.0, "camera": 0.25}
"""Each part's weight in the direct chunk's loss: the buttons' and the left
stick's as the IDM's (:data:`~agentzero.idm.model.LOSS_WEIGHTS`, about 1 at
the prior each), the camera's about as much at the prior (holding still)."""

CAMERA_UNIT = 20.0
"""Pixels (at 640 x 360) of the camera's place within which its loss is
quadratic, linear beyond (Huber's)."""


def direct_targets(batch: dict, frames: int, first: int = 0) -> dict:
    """The labels of each counted position's ``frames`` frames from its
    target, the positions from ``first`` on: ``buttons`` (the labels'
    probabilities, ``[B, T', frames, 22]``), ``sticks`` (the left stick's
    axes' bins, ``[..., 2]``), ``camera`` (its motion in each frame, pixels,
    the IDM's turn, ``[..., 2]``), ``ok`` (bool ``[B, T', frames]``, the frames
    that count) and ``camera_ok`` (those whose camera motion is known)."""
    t = batch["mask"].shape[1] - first

    def take(x: torch.Tensor) -> torch.Tensor:  # frames u ... u + frames - 1
        return strip_windows(x[:, first:], frames, t)[:, :, 1:]

    ok = strip_windows(batch["ahead_valid"][:, first:], frames, t)[:, :, 1:]
    ok = ok & batch["ahead_from"][None, first : first + t, None]
    camera = take(batch["ahead_turn"]).float()
    known = torch.isfinite(camera).all(-1)
    return {
        "buttons": take(batch["ahead_buttons"]).float(),
        "sticks": STICK.encode(take(batch["ahead_sticks"])[..., :2].float()),
        "camera": torch.where(known[..., None], camera, 0.0),
        "ok": ok,
        "camera_ok": ok & known,
    }


def camera_loss(
    motion: torch.Tensor, target: torch.Tensor, ok: torch.Tensor, weight=None
) -> tuple[torch.Tensor, torch.Tensor]:
    """Where the camera is along the chunk against the player's: the motions
    ``[..., H, 2]`` (pixels a frame) summed from the target on, each frame's
    place while every frame up to it counts (``ok`` ``[..., H]``), Huber's
    loss in :data:`CAMERA_UNIT`; the path's mean plus the end's (the whole
    chunk counted), so that where it ends up weighs as much as the way
    there. Returns the loss and the end's mean distance in pixels."""
    run = torch.cumprod(ok.float(), -1)
    if weight is not None:
        run = run * weight[..., None]
    got = torch.cumsum(motion * run[..., None], -2)
    want = torch.cumsum(target * run[..., None], -2)
    each = F.smooth_l1_loss(got / CAMERA_UNIT, want / CAMERA_UNIT, reduction="none")
    each = each.sum(-1)  # x and y
    path = (each * run).sum() / run.sum().clamp(min=1.0)
    end = run[..., -1]
    loss = path + (each[..., -1] * end).sum() / end.sum().clamp(min=1.0)
    gap = (got[..., -1, :] - want[..., -1, :]).norm(dim=-1)
    return loss, (gap * end).sum() / end.sum().clamp(min=1.0)


def direct_loss(
    outputs: dict, batch: dict, frames: int, first: int = 0
) -> dict[str, torch.Tensor]:
    """The direct chunk's loss (the user's design): over every counted
    position from ``first`` on (``outputs["direct"]`` holds those positions
    only) and its ``frames`` frames, each button's binary cross-entropy
    against the labels' probability and the left stick's axes' cross-entropy
    over their bins, a plain loss a frame; the camera by where it is along
    the chunk (:func:`camera_loss`); weighed by :data:`DIRECT_WEIGHTS`:
    ``direct`` and each part, the camera's distance at the end in pixels
    (``direct_camera_px``) and the frames' agreement (``direct_acc_*``: the
    buttons at 0.5, the bins' most likely)."""
    from agentzero.policy.events import split_direct

    parts = split_direct(outputs["direct"].float())
    want = direct_targets(batch, frames, first)
    m = want["ok"].float()
    weight = batch["weight"][:, first:].float() if "weight" in batch else None
    if weight is not None:  # the target's weight for its whole chunk
        m = m * weight[..., None]
    total = m.sum().clamp(min=1.0)
    losses = {}
    bce = F.binary_cross_entropy_with_logits(
        parts["buttons"], want["buttons"], reduction="none"
    )
    losses["direct_buttons"] = (bce.mean(-1) * m).sum() / total
    ce = F.cross_entropy(
        parts["sticks"].flatten(0, -2), want["sticks"].flatten(), reduction="none"
    ).view(want["sticks"].shape)
    losses["direct_sticks"] = (ce.mean(-1) * m).sum() / total
    losses["direct_camera"], losses["direct_camera_px"] = camera_loss(
        parts["camera"], want["camera"], want["camera_ok"], weight
    )
    losses["direct"] = sum(
        w * losses[f"direct_{name}"] for name, w in DIRECT_WEIGHTS.items()
    )
    with torch.no_grad():  # the frames' agreement, for the logs
        held = (parts["buttons"] > 0) == (want["buttons"] > 0.5)
        losses["direct_acc_buttons"] = (held.float().mean(-1) * m).sum() / total
        bins = parts["sticks"].argmax(-1) == want["sticks"]
        losses["direct_acc_sticks"] = (bins.float().mean(-1) * m).sum() / total
    return losses


# -------------------------------------------------------------- per frame


def ahead_loss(
    outputs: dict,
    batch: dict,
    pos_weight: torch.Tensor | None,
    hazard_entropy: torch.Tensor,
    frames: int,
) -> dict[str, torch.Tensor]:
    """The per-frame chunk's loss over the frames 1 to ``frames - 1`` after
    each target, each part as the target's in
    :func:`~agentzero.policy.events.event_loss` (the buttons less ZR, the
    camera turn where the fit is known, each hazard over the frames of its
    state, the direction over the pushed frames), pooled over the frames and
    offsets that count: ``ahead`` (their weighted sum) and each part."""
    logits = split_ahead(outputs["ahead"].float())
    n = frames
    t = batch["mask"].shape[1]
    ok = counted(batch, n)  # [B, T, n + 1]
    if "weight" in batch:  # the target's weight for its whole chunk
        ok = ok & (batch["weight"][..., None] > 0)
    now = ok[..., 2:]  # frames u + 1 ... u + n - 1
    both = now & ok[..., 1:-1]
    m = now.float()
    if "weight" in batch:
        m = m * batch["weight"][..., None].float()
    total = m.sum().clamp(min=1.0)
    losses = {}
    buttons = strip_windows(batch["ahead_buttons"], n, t)[..., 2:, :].float()
    bce = F.binary_cross_entropy_with_logits(
        logits["buttons"], buttons, reduction="none", pos_weight=pos_weight
    )
    keep = torch.ones(bce.shape[-1], device=bce.device)
    keep[ZR] = 0
    losses["ahead_buttons"] = ((bce * keep).sum(-1) / keep.sum() * m).sum() / total
    value, known = strip_turn(batch)
    bins = strip_windows(TURN.encode(value), n, t)[..., 2:, :]
    ce = F.cross_entropy(
        logits["turn"].flatten(0, -2), bins.flatten(), reduction="none"
    ).view(bins.shape)
    k = m * known[:, None, None].float()
    losses["ahead_turn"] = (ce.mean(-1) * k).sum() / k.sum().clamp(min=1.0)
    hazard, weight = [], []
    for name in ("zr", "move"):
        state = strip_windows(batch[f"ahead_{name}"], n, t)
        before, after = state[..., 1:-1], state[..., 2:]
        hazard += [after, ~after]
        weight += [both & ~before, both & before]
    hazard = torch.stack(hazard, -1).float()
    weight = torch.stack(weight, -1).float()
    if "weight" in batch:
        weight = weight * batch["weight"][..., None, None].float()
    each = F.binary_cross_entropy_with_logits(
        logits["hazards"], hazard, reduction="none"
    )
    per = (each * weight).sum((0, 1, 2)) / weight.sum((0, 1, 2)).clamp(min=1.0)
    for j, name in enumerate(HAZARDS):
        losses[f"ahead_{name}"] = per[j]
    losses["ahead_hazards"] = (per / hazard_entropy).mean()
    push = strip_windows(batch["ahead_push"], n, t)[..., 2:].long()
    start = strip_windows(batch["ahead_start"], n, t)[..., 2:]
    pushed = (push >= 0).float() * m * (1 + (START_WEIGHT - 1) * start.float())
    ce = F.cross_entropy(
        logits["direction"].flatten(0, -2),
        push.clamp(min=0).flatten(),
        reduction="none",
    ).view(push.shape)
    losses["ahead_direction"] = (ce * pushed).sum() / pushed.sum().clamp(min=1.0)
    losses["ahead"] = (
        LOSS_WEIGHTS["buttons"] * losses["ahead_buttons"]
        + LOSS_WEIGHTS["turn"] * losses["ahead_turn"]
        + HAZARD_WEIGHT * losses["ahead_hazards"]
        + DIRECTION_WEIGHT * losses["ahead_direction"]
    )
    return losses


def chunk_total(
    target_total: torch.Tensor, later: torch.Tensor, frames: int, weight: float = 1.0
):
    """The loss of a chunk of ``frames`` frames: the target's (the policy's
    own heads, :func:`~agentzero.policy.events.event_loss`'s total) and the
    ``frames - 1`` later ones' (``later``, a frame's mean), each later frame
    weighing ``weight`` against the target (1: every frame alike, their mean;
    ``1 / (frames - 1)``: the later frames together as much as the target,
    an auxiliary loss), normalised to a frame's."""
    w = weight * (frames - 1)
    return (target_total + w * later) / (1 + w)


# -------------------------------------------------------------- maneuvers


def maneuver_frames(
    zr: torch.Tensor,
    move: torch.Tensor,
    sticks: torch.Tensor,
    buttons: torch.Tensor,
    turn_px: torch.Tensor,
) -> torch.Tensor:
    """float ``[..., len(MANEUVER_FEATURES)]``: frames as maneuvers read them
    (:data:`MANEUVER_FEATURES`) from the states ``[...]``, raw ``sticks``
    ``[..., >= 2]``, ``buttons`` ``[..., 22]`` and the turn ``[..., 2]``
    (pixels a frame)."""
    rest = torch.as_tensor(stick_rest(), dtype=torch.float32, device=sticks.device)
    offset = (sticks[..., :2].float() - rest) / STICK_RANGE
    length = offset.norm(dim=-1, keepdim=True)
    stick = offset * (length.clamp(max=1.0) / length.clamp(min=1e-6))
    stick = stick * move[..., None].float()
    picked = buttons[..., list(MANEUVER_BUTTONS)].float()
    camera = (turn_px.float() / TURN_UNIT).clamp(-TURN_CLIP, TURN_CLIP)
    return torch.cat(
        [zr[..., None].float(), move[..., None].float(), stick, picked, camera], -1
    )


def binned(x: torch.Tensor, size: int) -> torch.Tensor:
    """``[..., H, F]`` -> ``[..., H // size, F]``: each ``size`` frames'
    mean."""
    h = x.shape[-2] // size * size
    return x[..., :h, :].unflatten(-2, (h // size, size)).mean(-2)


def nearest(x: torch.Tensor, centers: torch.Tensor, rows: int = 65536) -> torch.Tensor:
    """long ``[N]``: the nearest of ``centers`` ``[K, D]`` to each row of
    ``x`` ``[N, D]`` (squared distance)."""
    c2 = (centers * centers).sum(-1)
    out = []
    for a in range(0, len(x), rows):
        part = x[a : a + rows]
        d = c2[None] - 2 * part @ centers.T
        out.append(d.argmin(-1))
    return torch.cat(out) if out else torch.zeros(0, dtype=torch.long)


def strip_maneuvers(batch: dict, frames: int, size: int) -> torch.Tensor:
    """float ``[B, T, frames // size, F]``: each position's chunk from its
    target, as the maneuvers read it (:func:`maneuver_frames`, binned)."""
    value, _ = strip_turn(batch)
    t = batch["mask"].shape[1]
    take = lambda x: strip_windows(x, frames, t)[:, :, 1:]  # u ... u + H - 1
    x = maneuver_frames(
        take(batch["ahead_zr"]),
        take(batch["ahead_move"]),
        take(batch["ahead_sticks"]),
        take(batch["ahead_buttons"]),
        take(value),
    )
    return binned(x, size)


def maneuver_loss(
    outputs: dict, batch: dict, prototypes: torch.Tensor, frames: int, size: int
) -> dict[str, torch.Tensor]:
    """The maneuver's cross-entropy (``maneuver``) against the prototype
    nearest each position's chunk from its target, where every frame of it
    counts and the camera fit is known; ``maneuver_acc``, the share the
    policy's most likely one is."""
    x = strip_maneuvers(batch, frames, size)
    b, t = x.shape[:2]
    target = nearest(x.flatten(2).flatten(0, 1), prototypes.flatten(1).to(x.dtype))
    target = target.view(b, t)
    ok = counted(batch, frames)[..., 1:].all(-1)
    _, known = strip_turn(batch)
    ok = ok & known[:, None]
    m = ok.float()
    if "weight" in batch:
        m = m * batch["weight"].float()
    logits = outputs["maneuver"].float()
    ce = F.cross_entropy(logits.flatten(0, 1), target.flatten(), reduction="none")
    total = m.sum().clamp(min=1.0)
    hit = (logits.argmax(-1) == target).float()
    return {
        "maneuver": (ce.view(b, t) * m).sum() / total,
        "maneuver_acc": (hit * m).sum() / total,
    }


def kmeans(
    x: torch.Tensor, k: int, iters: int = 40, seed: int = 0
) -> tuple[torch.Tensor, torch.Tensor]:
    """``k`` centres of the rows of ``x`` ``[N, D]`` (k-means++ seeding on
    at most 50,000 rows, then Lloyd's steps; an emptied cluster takes the
    row farthest from its centre) and each row's cluster."""
    g = torch.Generator(device="cpu").manual_seed(seed)
    seeding = x[torch.randperm(len(x), generator=g)[:50000].to(x.device)]
    first = int(torch.randint(len(seeding), (1,), generator=g))
    centers = [seeding[first]]
    gap = ((seeding - centers[0]) ** 2).sum(-1)
    for _ in range(1, k):
        p = (gap / gap.sum().clamp(min=1e-12)).cpu().double()
        pick = int(torch.multinomial(p, 1, generator=g))
        centers.append(seeding[pick])
        gap = torch.minimum(gap, ((seeding - seeding[pick]) ** 2).sum(-1))
    centers = torch.stack(centers)
    for _ in range(iters):
        assign = nearest(x, centers)
        sums = torch.zeros_like(centers).index_add_(0, assign, x)
        counts = torch.bincount(assign, minlength=k).to(x.dtype)
        empty = counts == 0
        centers = torch.where(
            empty[:, None], centers, sums / counts.clamp(min=1)[:, None]
        )
        if empty.any():  # reseed from the worst-fitted rows
            far = ((x - centers[assign]) ** 2).sum(-1)
            centers[empty] = x[far.topk(int(empty.sum())).indices]
    return centers, nearest(x, centers)


# ------------------------------------------------------------------ live


FILL_AFTER_S = 0.010
"""How late (past a frame's interval since the last action) the next step
may be before the newest chunk's next frame is sent (:class:`ChunkPlan`): a
model that keeps up never fills, whatever its jitter."""


@functools.cache
def class_vectors() -> torch.Tensor:
    """float ``[PUSH_CLASSES, 2]``: each direction class's push as
    :func:`maneuver_frames` measures it (the pair of bins it decodes into,
    its offset from rest over the range, at most 1 long)."""
    from agentzero.idm.actions import STICK
    from agentzero.policy.events import PUSH_GRID

    centers = torch.as_tensor(STICK.centers(), dtype=torch.float32)
    grid = torch.as_tensor(PUSH_GRID, dtype=torch.float32)  # [C, x, y]
    rest = torch.as_tensor(stick_rest(), dtype=torch.float32)
    x = (grid.sum(2) * centers).sum(-1) / grid.sum((1, 2))
    y = (grid.sum(1) * centers).sum(-1) / grid.sum((1, 2))
    v = (torch.stack([x, y], -1) - rest) / STICK_RANGE
    n = v.norm(dim=-1, keepdim=True)
    return v * (n.clamp(max=1) / n.clamp(min=1e-6))


SURE = 0.98
"""The hazards a prototype's frame is drawn with: its state kept or changed
almost surely (the decoder's minimum holds still apply)."""


def direct_probs(outputs: dict, frame: int, totals: bool = False) -> dict:
    """A direct policy's frame ``frame`` of one step's chunk (``outputs`` of
    one step, ``[1, 1, ...]``) as a frame policy's probabilities, which play
    decodes as such: ``buttons`` ``[22]`` (sigmoids), ``sticks`` ``[4,
    STICK_BINS]`` (the left stick's softmax, the right stick at rest),
    ``gyro`` at rest, and ``turn_px``, the camera's motion (pixels), which
    play sends as gyro alone. A running totals policy's (``totals``) left
    stick is a vector from rest, the mean of where the stick may go (on a
    session's 40 s, half the frames' under 250 raw, none 900, where the
    player pushes 900 and more): a full push (:data:`STICK_LENGTHS`) along
    it where it is at least :data:`MOVE_FROM` long, as the scores count a
    push (:func:`~agentzero.policy.chunk_eval.direct_keys`), else at rest;
    one-hot in its axes' bins. A policy with plans (``plans`` and ``scores``
    in ``outputs``) plays its best scored plan, never a mean of plans: the
    plan's camera motion, and its stick as ``stick_joint``, the joint stick's
    classes, at rest with the policy's own chance that the stick rests and
    else pushed along the plan's vector (a partial or a full push, whichever
    its length is nearer), which play's draws push and let go by; the
    ``sticks`` bins, that joint's most likely class."""
    from agentzero.idm.actions import GYRO, GYRO_NAMES
    from agentzero.policy.events import split_direct

    plans = outputs.get("plans")
    parts = split_direct(
        outputs["direct"][0, 0, frame].float(), totals=totals, plans=plans is not None
    )
    bins = len(STICK.centers())
    sticks = np.zeros((4, bins), np.float32)
    joint = None
    if plans is not None:
        k = int(outputs["scores"][0, 0].float().argmax())
        step = plans[0, 0, k, frame].float().cpu().numpy().astype(np.float64)
        joint = plan_stick(step[:2], float(torch.sigmoid(parts["pushed"][0])))
        likely = stick_class_vectors()[int(joint.argmax())] + stick_rest()
        sticks[[0, 1], STICK.encode(likely)] = 1.0
        parts["camera"] = torch.from_numpy(step[2:].astype(np.float32))
    elif totals:
        v = parts["stick"].clamp(-1, 1).cpu().numpy().astype(np.float64)
        v, length = v * STICK_RANGE, float(np.linalg.norm(v)) * STICK_RANGE
        push = v / length * STICK_LENGTHS[-1] if length >= MOVE_FROM else 0 * v
        sticks[[0, 1], STICK.encode(stick_rest() + push)] = 1.0
    else:
        sticks[:2] = torch.softmax(parts["sticks"], -1).cpu().numpy()
    sticks[2:, int(np.argmin(np.abs(STICK.centers() - STICK.center)))] = 1.0
    gyro = np.zeros((len(GYRO_NAMES), len(GYRO.centers())), np.float32)
    gyro[:, int(np.argmin(np.abs(GYRO.centers())))] = 1.0
    out = {
        "buttons": torch.sigmoid(parts["buttons"]).cpu().numpy(),
        "sticks": sticks,
        "gyro": gyro,
        "turn_px": parts["camera"].cpu().numpy(),
    }
    if joint is not None:
        out["stick_joint"] = joint
    return out


def plan_stick(vector: np.ndarray, pushed: float) -> np.ndarray:
    """float ``[STICK_CLASSES]``: a plan's stick a frame as the joint stick's
    classes (:func:`~agentzero.idm.actions.stick_class_vectors`): rest with
    ``1 - pushed``, else the push along ``vector`` (the plan's, from rest
    over the range) of the direction nearest it, partial or full as
    :func:`~agentzero.idm.actions.stick_class` counts it; a plan that rests
    there, rest."""
    from agentzero.idm.actions import STICK_DIRECTIONS, STICK_FULL_FROM

    joint = np.zeros(1 + 2 * STICK_DIRECTIONS)
    raw = np.clip(vector, -1, 1) * STICK_RANGE
    length = float(np.hypot(*raw))
    if length < 1e-6:
        joint[0] = 1.0
        return joint
    sector = int(np.rint(np.arctan2(raw[1], raw[0]) / (2 * np.pi / STICK_DIRECTIONS)))
    full = length >= STICK_FULL_FROM
    joint[0] = 1 - pushed
    joint[1 + sector % STICK_DIRECTIONS + full * STICK_DIRECTIONS] = pushed
    return joint


def chunk_later(model, outputs: dict) -> list[dict]:
    """The later frames of a chunked policy's newest chunk (``outputs`` of
    one step, ``[1, 1, ...]``), each as play decodes a frame: ``hazards``
    ``[4]`` and ``buttons`` ``[22]`` (probabilities), ``direction``
    ``[PUSH_CLASSES]`` and ``turn`` ``[2, TURN_BINS]`` (softmax); a maneuver
    policy's from its most likely prototype (its states almost sure, the
    push's nearest direction, the turn as ``turn_px``, the other buttons the
    target's). Empty without a chunk."""
    c = model.config
    if "direct" in outputs:  # the raw keys, as frame 0's
        return [
            {"probs": direct_probs(outputs, j, bool(c.totals))}
            for j in range(1, c.direct)
        ]
    if "ahead" in outputs:
        parts = split_ahead(outputs["ahead"][0, 0].float())
        hazards = torch.sigmoid(parts["hazards"]).cpu().numpy()
        direction = torch.softmax(parts["direction"], -1).cpu().numpy()
        buttons = torch.sigmoid(parts["buttons"]).cpu().numpy()
        turn_bins = torch.softmax(parts["turn"], -1).cpu().numpy()
        return [
            {
                "hazards": hazards[j],
                "direction": direction[j],
                "buttons": buttons[j],
                "turn": turn_bins[j],
            }
            for j in range(len(hazards))
        ]
    if "maneuver" in outputs:
        k = int(outputs["maneuver"][0, 0].float().argmax())
        frames = (
            model.maneuver_prototypes[k].float().repeat_interleave(c.maneuver_bin, 0)
        )
        vectors = class_vectors().to(frames.device)
        buttons = torch.sigmoid(outputs["buttons"][0, 0].float()).cpu().numpy()
        out = []
        for j in range(1, len(frames)):
            f = frames[j]
            zr, move = bool(f[0] > 0.5), bool(f[1] > 0.5)
            push = int((vectors - f[2:4]).norm(dim=-1).argmin())
            direction = np.zeros(len(vectors), np.float32)
            direction[push] = 1.0
            hazards = np.array(
                [
                    SURE if zr else 1 - SURE,
                    1 - SURE if zr else SURE,
                    SURE if move else 1 - SURE,
                    1 - SURE if move else SURE,
                ],
                np.float32,
            )
            out.append(
                {
                    "hazards": hazards,
                    "direction": direction,
                    "buttons": buttons,
                    "turn_px": (f[8:10] * TURN_UNIT).cpu().numpy(),
                }
            )
        return out
    return []


# ------------------------------------------------------- the vocabulary


def job_labels(cache: list[Path], name: str, pos_weight: np.ndarray, coef):
    """A corpus job's labels as the event policy trains on them
    (:func:`~agentzero.policy.event_train.corpus_track`'s), without tokens:
    ``zr``, ``move``, ``sticks``, ``buttons`` and ``turn`` (pixels a frame)
    of every frame and ``count``, or None when no cache holds it."""
    from agentzero.policy.event_train import holder
    from agentzero.policy.events import event_arrays
    from agentzero.policy.tokens import calibrated

    root = holder(cache, f"{name}.npz")
    if root is None:
        return None
    data = np.load(root / f"{name}.npz")
    probs = data["button_probs"].astype(np.float32)
    sticks = data["sticks"].astype(np.float32)
    gyro = data["gyro"].astype(np.float32)
    events = event_arrays(probs, sticks)
    count = data["in_wave"] & data["valid"]
    count[: int(np.argmax(data["valid"]))] = False
    return {
        "zr": events.zr,
        "move": events.move,
        "sticks": sticks,
        "buttons": calibrated(probs, pos_weight),
        "turn": turn(gyro.astype(np.float64), sticks.astype(np.float64), coef).astype(
            np.float32
        ),
        "count": count,
    }


def chunk_starts(count: np.ndarray, frames: int, stride: int, offset: int = 0):
    """Frames ``u`` (every ``stride``-th from ``offset``) whose ``frames``
    frames from ``u`` all count, and ``u - 1`` too."""
    ok = np.r_[False, count[:-1]] & count
    run = np.convolve(count.astype(np.int32), np.ones(frames, np.int32))[
        frames - 1 :
    ]  # [F]: counted frames in [u, u + frames)
    starts = np.arange(offset, len(count) - frames + 1, stride)
    return starts[(run[starts] == frames) & ok[starts]]


def job_chunks(labels: dict, frames: int, stride: int, offset: int = 0) -> dict:
    """A job's chunks of ``frames`` frames every ``stride`` frames: their
    maneuver frames (float32 ``[n, frames, F]``), and the frame before
    each's states, buttons and turn (persistence's)."""
    starts = chunk_starts(labels["count"], frames, stride, offset)
    take = starts[:, None] + np.arange(frames)
    tensor = lambda key, at: torch.from_numpy(np.asarray(labels[key][at]))
    x = maneuver_frames(
        tensor("zr", take),
        tensor("move", take),
        tensor("sticks", take),
        tensor("buttons", take),
        tensor("turn", take),
    )
    before = maneuver_frames(
        tensor("zr", starts - 1),
        tensor("move", starts - 1),
        tensor("sticks", starts - 1),
        tensor("buttons", starts - 1),
        tensor("turn", starts - 1),
    )
    return {"frames": x.numpy(), "before": before.numpy()}


def reconstruction(frames: np.ndarray, rebuilt: np.ndarray) -> dict[str, float]:
    """How well chunks ``rebuilt`` ``[n, H, F]`` (per frame) match the true
    ``frames``: per frame, ZR's and the movement's agreement at 0.5, the
    main buttons' (each held above 0.5 in either), the push's error (raw
    units of the range) and the turn's; where the camera ends up after 0.5,
    1 and 2 s (the summed turn, Pearson's r per axis and the mean error in
    pixels)."""
    out = {}
    for j, name in enumerate(MANEUVER_FEATURES[:2]):
        out[f"{name}_acc"] = float(
            ((rebuilt[..., j] > 0.5) == (frames[..., j] > 0.5)).mean()
        )
    picked = slice(4, 8)
    out["buttons_acc"] = float(
        ((rebuilt[..., picked] > 0.5) == (frames[..., picked] > 0.5)).mean()
    )
    out["stick_err"] = float(
        np.abs(rebuilt[..., 2:4] - frames[..., 2:4]).sum(-1).mean()
    )
    out["turn_err_px"] = float(
        np.abs(rebuilt[..., 8:10] - frames[..., 8:10]).sum(-1).mean() * TURN_UNIT
    )
    for at in (15, 30, 60):
        if at > frames.shape[1]:
            continue
        end = frames[:, :at, 8:10].sum(1) * TURN_UNIT
        got = rebuilt[:, :at, 8:10].sum(1) * TURN_UNIT
        for k, axis in enumerate("xy"):
            r = np.corrcoef(end[:, k], got[:, k])[0, 1] if got[:, k].std() > 0 else 0.0
            out[f"turn_end_r_{axis}_{at}"] = float(r)
        out[f"turn_end_err_{at}"] = float(np.abs(end - got).sum(-1).mean())
    return out


def describe(prototype: np.ndarray, size: int) -> str:
    """A prototype ``[steps, F]`` in players' words: how long ZR and the
    movement are held, where the push points, the camera's turn and the
    main buttons."""
    steps = len(prototype)
    seconds = steps * size / 30
    zr, move = prototype[:, 0], prototype[:, 1]
    parts = []

    def held(x, what):
        share = float(x.mean())
        if share > 0.8:
            return f"{what} throughout"
        if share < 0.15:
            return None
        first, last = x[: steps // 2].mean(), x[steps // 2 :].mean()
        if first > last + 0.3:
            return f"{what} then let go"
        if last > first + 0.3:
            return f"{what} from the middle on"
        return f"{what} {share:.0%} of the time"

    for x, what in ((zr, "shooting"), (move, "moving")):
        text = held(x, what)
        if text:
            parts.append(text)
    push = prototype[:, 2:4][move > 0.5]
    if len(push):
        angle = math.degrees(math.atan2(push[:, 1].mean(), push[:, 0].mean()))
        words = ("right", "forward-right", "forward", "forward-left", "left")
        words += ("back-left", "back", "back-right")
        parts.append(f"walking {words[round(angle / 45) % 8]}")
    total = prototype[:, 8:10].sum(0) * TURN_UNIT * size
    if abs(total[0]) > 30:
        parts.append(
            f"turning {'right' if total[0] > 0 else 'left'} {abs(total[0]):.0f} px"
        )
    if abs(total[1]) > 30:
        parts.append(
            f"looking {'down' if total[1] > 0 else 'up'} {abs(total[1]):.0f} px"
        )
    for j, name in enumerate(("swim (ZL)", "sub (R)", "jump (B)", "A")):
        text = held(prototype[:, 4 + j], name)
        if text:
            parts.append(text)
    return f"{seconds:.0f} s: " + (", ".join(parts) if parts else "standing still")


def fit_maneuvers(args) -> None:
    """The ``maneuvers`` command: the training jobs' chunks clustered for
    each ``--k``, each rebuilding the held-out jobs' chunks, kept in one npz
    (``k<K>``: the prototypes ``[K, frames // bin, F]``; ``share<K>``: how
    often each is nearest a training chunk) with a report beside it."""
    from agentzero.corpus.store import read_segments
    from agentzero.idm.model import load_checkpoint
    from agentzero.policy.corpus import CORPUS
    from agentzero.policy.event_train import IDM
    from agentzero.policy.tokens import idm_pos_weight

    control = json.loads(args.control.read_text())
    cache = [Path(str(p).replace("\\", "/")) for p in control["cache"]]
    checkpoint = args.control.parent / "step18000.pt"
    if not checkpoint.exists():
        checkpoint = args.control.parent / "best.pt"
    coef = load_checkpoint(checkpoint)["model"]["turn_coef"].numpy().astype(np.float64)
    pos_weight = idm_pos_weight(IDM.parent)
    held = set(Path(str(control["hold_out"]).replace("\\", "/")).read_text().split())
    test = set(control.get("test_videos", []))
    train_jobs = control["train_jobs"]
    held_jobs = [
        f"{j['id']}/job-{j['job']:02d}"
        for j in read_segments(CORPUS / "segments.jsonl")
        if j["id"] in held | test
    ]
    began = time.time()
    parts = []
    for name in train_jobs:
        labels = job_labels(cache, name, pos_weight, coef)
        if labels is None:
            continue
        c = job_chunks(labels, args.frames, args.stride, args.seed % args.stride)
        parts.append(binned(torch.from_numpy(c["frames"]), args.bin).numpy())
    binned_train = np.concatenate(parts)  # [n, frames // bin, F]
    parts = {"azu_val": [], "azu_test": []}
    befores = {"azu_val": [], "azu_test": []}
    for name in held_jobs:
        labels = job_labels(cache, name, pos_weight, coef)
        if labels is None:
            continue
        c = job_chunks(labels, args.frames, args.held_stride)
        which = "azu_test" if name.split("/")[0] in test else "azu_val"
        parts[which].append(c["frames"])
        befores[which].append(c["before"])
    held_sets = {
        k: (np.concatenate(v), np.concatenate(befores[k]))
        for k, v in parts.items()
        if v
    }
    print(
        f"{len(binned_train)} training chunks of {args.frames} frames from "
        f"{len(train_jobs)} jobs; "
        + ", ".join(f"{k} {len(v[0])}" for k, v in held_sets.items())
        + f" held-out chunks ({time.time() - began:.0f} s)",
        flush=True,
    )
    device = torch.device(
        "cuda" if torch.cuda.is_available() and not args.cpu else "cpu"
    )
    rng = np.random.default_rng(args.seed)
    fit = binned_train
    if len(fit) > args.sample:
        fit = fit[np.sort(rng.choice(len(fit), args.sample, replace=False))]
    x = torch.from_numpy(fit).flatten(1).to(device)
    report = {"frames": args.frames, "bin": args.bin, "features": MANEUVER_FEATURES}
    report["training_chunks"] = len(binned_train)
    report["fitted_on"] = len(fit)
    report["baselines"] = {}
    for set_name, (truth, prev) in held_sets.items():  # persistence and the mean chunk
        held_frames = np.repeat(prev[:, None], args.frames, 1)
        mean = np.repeat(binned_train.mean(0), args.bin, 0)[None]
        mean = np.broadcast_to(mean, (len(truth), *mean.shape[1:]))
        truth = truth[:, : mean.shape[1]]
        held_frames = held_frames[:, : mean.shape[1]]
        report["baselines"][set_name] = {
            "persistence": reconstruction(truth, held_frames),
            "mean": reconstruction(truth, mean),
        }
    saved = {}
    rows = {}
    for k in args.k:
        began = time.time()
        centers, assign = kmeans(x, k, args.iters, args.seed)
        steps = centers.view(k, -1, len(MANEUVER_FEATURES)).cpu().numpy()
        share = np.bincount(assign.cpu().numpy(), minlength=k) / len(assign)
        order = np.argsort(-share)  # the most frequent first
        steps, share = steps[order], share[order]
        saved[f"k{k}"] = steps.astype(np.float32)
        saved[f"share{k}"] = share.astype(np.float32)
        row = {"entropy": float(-(share * np.log(np.maximum(share, 1e-12))).sum())}
        flat = torch.from_numpy(steps.reshape(k, -1)).to(device)
        for set_name, (truth, _) in held_sets.items():
            got = binned(torch.from_numpy(truth), args.bin).flatten(1).to(device)
            pick = nearest(got, flat).cpu().numpy()
            rebuilt = np.repeat(steps[pick], args.bin, 1)
            t = truth[:, : rebuilt.shape[1]]
            sse = float(((got - flat[torch.from_numpy(pick).to(device)]) ** 2).sum())
            sst = float(((got - got.mean(0)) ** 2).sum())
            row[set_name] = reconstruction(t, rebuilt) | {"r2": 1 - sse / sst}
        rows[str(k)] = row
        main = row.get("azu_val", {})
        print(
            f"K {k} ({time.time() - began:.0f} s): entropy {row['entropy']:.2f}; azu_val "
            f"R2 {main.get('r2', float('nan')):.3f}, ZR {main.get('zr_acc', 0):.3f}, "
            f"move {main.get('move_acc', 0):.3f}, turn end r x 1/2 s "
            f"{main.get('turn_end_r_x_30', 0):.2f}/{main.get('turn_end_r_x_60', float('nan')):.2f}",
            flush=True,
        )
    report["k"] = rows
    report["top"] = {
        str(k): [
            {"share": float(s), "says": describe(p, args.bin)}
            for p, s in zip(saved[f"k{k}"][:12], saved[f"share{k}"][:12])
        ]
        for k in args.k
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        args.out,
        frames=args.frames,
        bin=args.bin,
        features=np.array(MANEUVER_FEATURES),
        **saved,
    )
    args.out.with_suffix(".json").write_text(json.dumps(report, indent=1) + "\n")
    print(f"done; {args.out}", flush=True)


MIN_WAVE = 900
"""Frames (30 s) a wave needs to be drawn for validation: room for windows
of 240 frames in and 60 out wholly inside it."""

SOURCES = ("azu", "top", "own")
"""The validation waves' sources: Azu's jobs, the other top players' and the
player's own (his archive and his sessions)."""


def session_waves(entries: dict | None = None) -> list[dict]:
    """The player's usable sessions' waves (not the bot's, the idle
    controller's or practice; every split part): the controllable runs of
    each segment (the ignored ranges are the time between waves) at least
    :data:`MIN_WAVE` long, as ``{"track", "source", "wave", "frames"}``."""
    from agentzero.data.controllable import ranges, read_controllable
    from agentzero.data.session import skipped_sessions
    from agentzero.idm.split import read_splits

    splits = read_splits(Path("splits.json"))
    skip = skipped_sessions()
    entries = read_controllable() if entries is None else entries
    out = []
    for part in ("train", "val", "test"):
        for r in splits.get(part, []):
            if r.session in skip:
                continue
            seg = entries.get(r.session, {}).get(r.segment)
            if seg is None:
                continue
            mask = np.ones(seg["frames"], bool)
            for a, b in seg.get("ignored", []):
                mask[a:b] = False
            mask[: r.start] = False
            mask[r.stop :] = False
            runs = [(a, b) for a, b in ranges(mask) if b - a >= MIN_WAVE]
            for k, (a, b) in enumerate(runs, 1):
                out.append(
                    {
                        "track": f"{r.session}/{r.segment}",
                        "source": "own",
                        "wave": k,
                        "frames": [int(a), int(b)],
                    }
                )
    return out


def corpus_waves(corpus: Path, own: bool) -> list[dict]:
    """A corpus's jobs' waves (dives left out) in each job's frames (frame 0
    at its ``start_s``, 30 a second), at least :data:`MIN_WAVE` long."""
    from agentzero.corpus.store import read_segments

    out = []
    for job in read_segments(corpus / "segments.jsonl"):
        name = f"{job['id']}/job-{job['job']:02d}"
        source = "own" if own else ("azu" if job.get("channel") == "Azu" else "top")
        for w in job.get("waves", []):
            a = round((w["start_s"] - job["start_s"]) * 30)
            b = round((w["end_s"] - job["start_s"]) * 30)
            if b - a >= MIN_WAVE:
                out.append(
                    {
                        "track": name,
                        "source": source,
                        "wave": w.get("wave"),
                        "frames": [max(0, a), b],
                    }
                )
    return out


def draw_val_waves(args) -> None:
    """The ``val-waves`` command: ``--per-source`` random waves of each
    source (:data:`SOURCES`) of every corpus and the player's sessions,
    seeded, into a file that ``event_train --val-waves`` and ``chunk_eval
    --val-waves`` read: training never touches them, validation is wholly
    inside them."""
    from agentzero.policy.corpus import CORPUS, OWN_ARCHIVE

    pool = corpus_waves(CORPUS, False) + corpus_waves(OWN_ARCHIVE, True)
    pool += session_waves()
    rng = np.random.default_rng(args.seed)
    drawn, counts = [], {}
    for source in SOURCES:
        mine = [w for w in pool if w["source"] == source]
        counts[source] = len(mine)
        pick = rng.choice(len(mine), min(args.per_source, len(mine)), replace=False)
        drawn += [mine[i] for i in sorted(pick)]
    out = {
        "seed": args.seed,
        "per_source": args.per_source,
        "min_frames": MIN_WAVE,
        "drawn_from": counts,
        "note": "random waves of every training source, the validation set of the "
        "60-frame policies (the user's rule of 10-08): training windows (their "
        "frames in and out) never touch them; validation windows lie wholly "
        "inside them. Frames are each track's (a job's from its start_s at 30 a "
        "second; a session segment's own).",
        "waves": drawn,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(out, indent=1) + "\n")
    print(
        f"{len(drawn)} waves of {counts} into {args.out}; "
        + ", ".join(
            f"{src} {sum(w['source'] == src for w in drawn)}" for src in SOURCES
        ),
        flush=True,
    )


def read_val_waves(path: Path) -> dict[str, list[tuple[int, int]]]:
    """A validation waves file (:func:`draw_val_waves`) as each track's
    waves' frame ranges."""
    out: dict[str, list[tuple[int, int]]] = {}
    for w in json.loads(Path(path).read_text())["waves"]:
        out.setdefault(w["track"], []).append(tuple(w["frames"]))
    return out


def track_sources(path: Path) -> dict[str, str]:
    """Each track of a validation waves file and its source."""
    return {
        w["track"]: w["source"] for w in json.loads(Path(path).read_text())["waves"]
    }


def load_maneuvers(path: Path, k: int) -> tuple[np.ndarray, int, int]:
    """The ``k`` prototypes ``[k, steps, F]`` of a vocabulary file
    (:func:`fit_maneuvers`), its chunk's frames and its bin."""
    data = np.load(path)
    if tuple(data["features"]) != MANEUVER_FEATURES:
        raise ValueError(f"{path}: other maneuver features")
    return data[f"k{k}"], int(data["frames"]), int(data["bin"])


def main() -> None:
    """Command line entry point."""
    parser = argparse.ArgumentParser(description="Chunks of the next seconds.")
    sub = parser.add_subparsers(dest="command", required=True)
    fit = sub.add_parser("maneuvers", help="cluster the players' chunks")
    fit.add_argument(
        "--control",
        type=Path,
        required=True,
        help="a run's args.json: its training jobs, caches and held-out videos",
    )
    fit.add_argument("--frames", type=int, default=60)
    fit.add_argument("--bin", type=int, default=3)
    fit.add_argument("--k", type=int, nargs="+", default=[16, 32, 64, 128, 256, 512])
    fit.add_argument("--stride", type=int, default=10, help="training chunks' spacing")
    fit.add_argument("--held-stride", type=int, default=15)
    fit.add_argument("--sample", type=int, default=400000, help="chunks clustered")
    fit.add_argument("--iters", type=int, default=40)
    fit.add_argument("--seed", type=int, default=0)
    fit.add_argument("--cpu", action="store_true")
    fit.add_argument("--out", type=Path, required=True)
    waves = sub.add_parser("val-waves", help="draw the validation waves")
    waves.add_argument("--per-source", type=int, default=100)
    waves.add_argument("--seed", type=int, default=0)
    waves.add_argument("--out", type=Path, default=Path("runs/chunks/val-waves.json"))
    args = parser.parse_args()
    torch.set_num_threads(4)
    if args.command == "maneuvers":
        fit_maneuvers(args)
    elif args.command == "val-waves":
        draw_val_waves(args)


if __name__ == "__main__":
    main()
