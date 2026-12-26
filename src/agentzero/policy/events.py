"""The event policy: shooting and moving as held states that start and stop.

The policies before this one predict each frame's action, which a
persistent action makes easy: carrying on whatever the frames show scores
well, so they continue a shot they see but never start one, and in a scene
they do not know they keep still (live, the push mass averaged 0.29 where
the player's held-out play gives 0.89). Here ZR and the left stick's
movement are **held states** whose changes are the events to learn:

- **The states** (:func:`zr_state`, :func:`move_state`). ZR held: the
  player's own button, or for the corpus the IDM's probability through a
  latch (pressed above :data:`ZR_LATCH`'s first value, let go below its
  second): the IDM's raw threshold flickers (43% of its labelled presses
  last 1 or 2 frames, 16% of the player's own). Moving: the left stick
  :data:`MOVE_FROM` raw or more from its rest, rests of at most
  :data:`MOVE_MERGE` frames (a stick swung through the middle) merged into
  the push around them and pushes of at most :data:`MOVE_DROP` frames
  dropped; on Azu's labels that takes 65 starts a minute (56% of the rests
  1 or 2 frames long) to 19, the player's own play 20 to 14.
- **The hazards** (:data:`HAZARDS`): for the target frame ``u`` (``lead``
  frames after the newest frame seen), given each state at ``u - 1``, the
  probability that it changes at ``u``: ``zr_on`` (ZR released at ``u -
  1``, pressed at ``u``), ``zr_off``, ``move_on`` and ``move_off``, each a
  binary cross-entropy over the frames of its own state only, so carrying
  on a state earns nothing. The state at ``u - 1`` is the agent's own
  (live, what it sent), an input (:func:`action_features`: both states,
  the stick's direction and length, and how long each state has lasted).
- **The direction** (``direction``): over the joint stick's
  :data:`PUSH_CLASSES` (16 directions, partial or full,
  :func:`~agentzero.idm.actions.stick_class`), trained on the pushed
  frames, a push's first frames weighted up (:data:`START_WEIGHT`).

Everything else is the policy's as before (:mod:`agentzero.policy.model`):
the IDM's frozen tokens at 30 fps through a causal rotary transformer of
``context`` frames, the other buttons' heads and the camera's (gyro, right
stick, turn), trained as before (the ZR and left stick axes' per-frame
losses left out). Each token gets, through linear maps that start at zero:
the state encoder's 10 Hz state (:mod:`agentzero.policy.objects`, each
frame the newest at or before it), the **object slots** (each slot's group
embedded beside its numbers through a shared MLP, pooled by mean and max:
which things are where, :func:`~agentzero.policy.objects.frame_slots`) and
each group's share of the screen, and the own actions above.

**Decoding** goes through the play loop's held-state draws unchanged
(:class:`EventDecoder`): a state's hazard is given to
:class:`~agentzero.policy.actions.ButtonSampler` (ZR) or
:class:`~agentzero.policy.actions.StickSampler` (movement) as a
probability that depends on the state, the hazard of starting while
released and one less the hazard of stopping while held, at threshold 0.5
with odds 1, so the draws' odds are the hazards' own (times a scale per
hazard, :data:`HAZARD_SCALES`, fitted to the validation rates): the
minimum holds, the skipped frames and the stick's direction kept while the
policy backs it all work as before, the direction drawn from the direction
head. The other buttons are drawn as a frame policy's
(:func:`~agentzero.policy.model.button_sampler`), with odds fitted to the
validation rates too (``button_odds``): the frame policies' own
(:data:`~agentzero.policy.actions.SAMPLE_ODDS`) were fitted to f12-yes's
probabilities. :func:`save_calibration` keeps both in the checkpoint, so
``agentzero-play`` draws with them.
"""

import math
import os
import pathlib
import pickle
import types
from collections import deque
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from agentzero.data.controller import BUTTON_NAMES
from agentzero.idm.actions import (
    STICK,
    STICK_BINS,
    STICK_CLASSES,
    STICK_REST_BINS,
    TRAINED_GYRO,
    TURN,
    TURN_BINS,
    TURN_NAMES,
    stick_class,
    stick_class_grid,
    stick_rest,
)
from agentzero.idm.model import COMPONENT_WEIGHT, LOSS_WEIGHTS, TURN_NORM, implied_turn
from agentzero.policy.actions import (
    SAMPLE_MIN_HOLD,
    STICK_MIN_HOLD,
    ButtonSampler,
    StickSampler,
    StickSmoother,
)
from agentzero.policy.model import HISTORY, KeyValues, Policy, PolicyConfig
from agentzero.policy.objects import SLOT_FEATURES
from agentzero.policy.spatial import AIM_FRAMES, GRID, AimHead, SpatialNet

ZR = BUTTON_NAMES.index("zr")

ZR_LATCH = (0.7, 0.3)
"""The IDM's ZR probability above which a released ZR is pressed and below
which a held one is let go (its threshold, 0.7, tuned on the player's
frames, pressing; 0.3 letting go): Azu's labelled presses then last 1 or 2
frames 5% of the time instead of 43%, 17 starts a minute instead of 41."""

MOVE_FROM = 300.0
"""Raw distance of the left stick from its rest (:func:`stick_rest`) from
which it is pushed: the IDM's labels are either at rest or 900 and more
from it, the player's 13% of the frames under 200 (the stick resting off
centre) and 74% at 1300 and more."""

MOVE_MERGE = 3
"""Rests of at most this many frames between two pushes are part of the
push (the stick swung through its middle)."""

MOVE_DROP = 2
"""Pushes of at most this many frames are rests."""

DURATION_CAP = 300
"""Frames (10 s) past which how long a state has lasted is not told
apart."""

HAZARDS = ("zr_on", "zr_off", "move_on", "move_off")
"""The hazard heads' logits, in order (see the module docs)."""

PUSH_CLASSES = STICK_CLASSES - 1
"""The direction head's classes: a joint stick class less rest (16
directions, partial then full)."""

START_FRAMES = 6
"""A push's first frames, whose direction weighs :data:`START_WEIGHT`."""

START_WEIGHT = 3.0

ACTION_FEATURES = (
    "zr",
    "move",
    "direction_x",
    "direction_y",
    "length",
    "zr_time",
    "move_time",
)
"""The own actions an event policy reads at a position (those of the frame
before its target): ZR held, moving, the stick's unit direction and its
length in units of :data:`~agentzero.idm.actions.STICK_RANGE` (0 at rest),
and how long ZR's and the movement's state have lasted (``log1p(frames) /
log1p(DURATION_CAP)``)."""

ADVERSARY_TARGETS = ("zr", "move", "zr_time", "move_time")
"""What the state adversary (``EventConfig.state_adversary``) reads back of
the agent's own actions at the frame before the target (of
:data:`ACTION_FEATURES`): both states, as logits, and how long each has
lasted, as values."""

HAZARD_WEIGHT = 4.0
"""Weight of the hazards' loss (each hazard's binary cross-entropy over the
cross-entropy of its training rate, averaged over the four)."""

DIRECTION_WEIGHT = 0.5
"""Weight of the direction's cross-entropy."""

WEAPON_HIDDEN = 128
"""Width of the weapon head's hidden layer (``EventConfig.weapon_head``)."""

WEAPON_CLASSES = (
    "Shooter", "Blaster", "Roller", "Brush", "Charger", "Slosher", "Spinner",
    "Maneuver", "Shelter", "Stringer", "Saber",
)  # fmt: skip
"""The weapon classes the experts are routed by (``experts``): the first
word of Lean's weapon keys (``Shooter_Normal_Coop``; Grizzco's weapons are
of their class, ``Blaster_Bear_Coop``): shooters, blasters, rollers,
brushes, chargers, sloshers, splatlings, dualies, brellas, stringers and
splatanas."""

SLOT_WIDTH = 64
"""Width of a slot's embedding and of the MLP that reads it."""

MOTION_LAGS = (3, 2)
"""The frames before a position's newest whose keys its motion head reads
(``EventConfig.motion_head``): the camera's shift between two frames follows
the turn labelled about two frames before the later one (ev13's check of
10-12 on the validation waves: the IDM's labels against the shift's phase
correlation, strongest at that lag), so that the frames t-2..t a position's
stem sees show the keys of t-3 and t-2, not those of t."""

MOTION_PARTS = ("turn_x", "turn_y", "stick_x", "stick_y")
"""The motion head's outputs of each lag: the camera's turn (pixels a frame
at 640 x 360, the labels' ``turn``) and the left stick's vector
(:func:`~agentzero.policy.totals.stick_vectors`)."""

MOTION_HIDDEN = 256
"""Width of the motion head's hidden layer."""

WEAPON_SMOOTH = 30
"""Positions (3 s at 10 a second) over which the weapon head's
probabilities are averaged to route a window's expert where no class is
given (the scorer, live play): the class read most surely over them."""


def expert_route(experts: tuple, probs: torch.Tensor) -> torch.Tensor:
    """long ``[N]``: each window's expert (an index into ``experts``, the
    config's class names; -1 none) from the weapon head's probabilities over
    its last positions, ``probs`` ``[N, S, len(WEAPON_CLASSES)]``: the class
    of the highest mean."""
    index = torch.tensor(
        [experts.index(n) if n in experts else -1 for n in WEAPON_CLASSES],
        device=probs.device,
    )
    return index[probs.float().mean(1).argmax(-1)]


# ------------------------------------------------------------------ states


def runs_of(x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Starts and stops (exclusive) of the True runs of bool ``[F]``."""
    edges = np.diff(np.r_[0, x.astype(np.int8), 0])
    return np.flatnonzero(edges == 1), np.flatnonzero(edges == -1)


def latch(p: np.ndarray, on: float, off: float) -> np.ndarray:
    """bool ``[F]``: held from a frame whose ``p`` passes ``on`` until one
    under ``off`` (a hysteresis; released at first)."""
    decided = (p > on) | (p < off)
    last = np.where(decided, np.arange(len(p)), -1)
    np.maximum.accumulate(last, out=last)
    return np.where(last >= 0, p[np.maximum(last, 0)] > on, False)


def merge_gaps(x: np.ndarray, gap: int) -> np.ndarray:
    """bool ``[F]`` with the False runs of at most ``gap`` frames between
    two True runs filled."""
    out = x.copy()
    starts, stops = runs_of(x)
    for a, b in zip(stops[:-1], starts[1:]):
        if b - a <= gap:
            out[a:b] = True
    return out


def drop_short(x: np.ndarray, length: int) -> np.ndarray:
    """bool ``[F]`` without its True runs of at most ``length`` frames."""
    out = x.copy()
    for a, b in zip(*runs_of(x)):
        if b - a <= length:
            out[a:b] = False
    return out


def zr_state(buttons: np.ndarray) -> np.ndarray:
    """bool ``[F]``: ZR held, from the buttons ``[F, 22]``: bool as they
    are (the player's), float the IDM's probabilities through
    :data:`ZR_LATCH`."""
    zr = buttons[:, ZR]
    if zr.dtype == bool:
        return zr.copy()
    return latch(zr.astype(np.float32), *ZR_LATCH)


def stick_offset(sticks: np.ndarray) -> np.ndarray:
    """float ``[F, 2]``: the left stick from its rest, raw."""
    return sticks[:, :2].astype(np.float64) - stick_rest()


def move_state(sticks: np.ndarray) -> np.ndarray:
    """bool ``[F]``: moving, from raw sticks ``[F, >= 2]`` (see the module
    docs)."""
    pushed = np.hypot(*stick_offset(sticks).T) >= MOVE_FROM
    return drop_short(merge_gaps(pushed, MOVE_MERGE), MOVE_DROP)


def since_change(state: np.ndarray) -> np.ndarray:
    """int ``[F]``: frames each frame's state has lasted, itself included
    (1 where it changed; the first frame's from 1)."""
    n = len(state)
    change = np.r_[True, state[1:] != state[:-1]]
    first = np.where(change, np.arange(n), 0)
    np.maximum.accumulate(first, out=first)
    return np.arange(n) - first + 1


def duration_feature(frames) -> np.ndarray:
    """How long a state has lasted as an input: ``log1p(frames)`` over
    ``log1p(DURATION_CAP)``, capped at 1."""
    return np.minimum(np.log1p(frames) / math.log1p(DURATION_CAP), 1.0)


def action_features(zr: np.ndarray, move: np.ndarray, sticks: np.ndarray) -> np.ndarray:
    """float32 ``[F, len(ACTION_FEATURES)]``: each frame's own actions as an
    event policy reads them (:data:`ACTION_FEATURES`); the stick's
    direction and length only while moving."""
    offset = stick_offset(sticks)
    length = np.hypot(*offset.T)
    unit = offset / np.maximum(length, 1e-6)[:, None]
    moving = move & (length > 0)
    return np.stack(
        [
            zr,
            move,
            np.where(moving, unit[:, 0], 0),
            np.where(moving, unit[:, 1], 0),
            np.where(moving, length / STICK.scale, 0),
            duration_feature(since_change(zr)),
            duration_feature(since_change(move)),
        ],
        1,
    ).astype(np.float32)


def push_class(sticks: np.ndarray, move: np.ndarray) -> np.ndarray:
    """int8 ``[F]``: each moving frame's direction class (a joint stick
    class less one, :data:`PUSH_CLASSES`), -1 where it rests or its stick
    reads rest (a gap :func:`move_state` merged)."""
    joint = stick_class(sticks[:, :2].astype(np.float64))
    return np.where(move & (joint > 0), joint - 1, -1).astype(np.int8)


def push_starts(move: np.ndarray, frames: int = START_FRAMES) -> np.ndarray:
    """bool ``[F]``: the first ``frames`` frames of each push."""
    out = np.zeros(len(move), bool)
    for a, b in zip(*runs_of(move)):
        out[a : min(b, a + frames)] = True
    return out


NULL_RUN = 3
"""Null frames in a run at least this long are what VPT's filter takes out
of training (Baker et al. 2022, appendix E.2: runs of 3 or more null
actions, which its policy otherwise took over 95% of the time)."""


def latched_buttons(probs: np.ndarray, thresholds: np.ndarray) -> np.ndarray:
    """bool ``[F, 22]``: each button held as the IDM's probabilities
    ``[F, 22]`` read through :data:`ZR_LATCH` scaled to each button's own
    threshold (pressed above it, let go below 3/7 of it), as the evaluation
    reads Azu's presses."""
    off = thresholds * ZR_LATCH[1] / ZR_LATCH[0]
    return np.stack(
        [latch(probs[:, i], thresholds[i], off[i]) for i in range(probs.shape[1])], 1
    )


def null_frames(held: np.ndarray, sticks: np.ndarray, turn: np.ndarray) -> np.ndarray:
    """bool ``[F]``: the frames whose action is null, as VPT counts it: no
    button held (``held`` bool ``[F, 22]``), the left stick not moving
    (:func:`move_state`), the right stick in its axes' centre bins and the
    camera's turn (``turn`` ``[F, 2]``, pixels a frame) in
    :data:`~agentzero.idm.actions.TURN`'s centre bin on both axes (under
    0.25 pixels)."""
    rest = STICK.encode(np.asarray(sticks[:, 2:4], np.float64)) == STICK.n // 2
    still = TURN.encode(np.asarray(turn, np.float64)) == TURN.n // 2
    return ~held.any(1) & ~move_state(sticks) & rest.all(1) & still.all(1)


def null_runs(null: np.ndarray, length: int = NULL_RUN) -> np.ndarray:
    """bool ``[F]``: the frames inside runs of at least ``length`` null
    frames (``null`` bool ``[F]``)."""
    out = np.zeros(len(null), bool)
    for a, b in zip(*runs_of(null)):
        if b - a >= length:
            out[a:b] = True
    return out


JOINT_WEIGHT = 1.0
"""Weight of the joint buttons' cross-entropy (``EventConfig.joint``)."""

AIM_WEIGHT = 0.5
"""Weight of the aim head's cross-entropy (``EventConfig.aim``)."""


def combo_of(held: np.ndarray, buttons: list[int]) -> np.ndarray:
    """int64 ``[F]``: each frame's combination of the ``buttons`` (indices
    into the 22) as held (bool ``[F, 22]``), button ``k`` of the list the
    bit ``2 ** k``."""
    bits = 1 << np.arange(len(buttons))
    return (held[:, buttons].astype(np.int64) * bits).sum(1)


class ComboSampler:
    """The joint buttons' combinations drawn from the joint head's
    probabilities as held states, for ``streams`` streams: past
    :data:`~agentzero.policy.actions.SAMPLE_MIN_HOLD` frames a combination
    is kept with probability ``hold``, else drawn anew from the frame's
    probabilities (which may draw it again); ``hold`` is fitted on
    validation so that the draws change combination as often as the truth
    (VPT's joint action head, drawn as the event policy draws its states)."""

    def __init__(
        self,
        streams: int,
        hold: float,
        min_hold: int = SAMPLE_MIN_HOLD,
        rng: np.random.Generator | None = None,
    ):
        self.hold, self.min_hold = float(hold), int(min_hold)
        self.rng = np.random.default_rng() if rng is None else rng
        self.combo = np.zeros(streams, np.int64)
        self.held = np.zeros(streams, np.int64)

    def step(self, probs: np.ndarray) -> np.ndarray:
        """int64 ``[streams]``: each stream's combination at this frame,
        given the probabilities ``[streams, combos]``."""
        redraw = (self.held >= self.min_hold) & (
            self.rng.random(len(self.combo)) >= self.hold
        )
        if redraw.any():
            p = np.asarray(probs[redraw], np.float64)
            cdf = np.cumsum(p / p.sum(1, keepdims=True), 1)
            u = self.rng.random(len(cdf))[:, None]
            drawn = np.minimum((cdf < u).sum(1), cdf.shape[1] - 1)
            changed = np.zeros(len(self.combo), bool)
            changed[redraw] = drawn != self.combo[redraw]
            self.combo[redraw] = drawn
        else:
            changed = np.zeros(len(self.combo), bool)
        self.held = np.where(changed, 1, self.held + 1)
        return self.combo.copy()


@dataclass
class EventTrack:
    """A video's events beside its tokens (see
    :func:`event_arrays`)."""

    zr: np.ndarray
    move: np.ndarray
    actions: np.ndarray
    push: np.ndarray
    start: np.ndarray


def event_arrays(buttons: np.ndarray, sticks: np.ndarray) -> EventTrack:
    """A video's states, own-action features, direction classes and push
    starts from its labels (``buttons`` ``[F, 22]`` bool or probabilities,
    raw ``sticks`` ``[F, 4]``)."""
    zr = zr_state(buttons)
    move = move_state(sticks)
    return EventTrack(
        zr=zr,
        move=move,
        actions=action_features(zr, move, sticks),
        push=push_class(sticks, move),
        start=push_starts(move),
    )


# ------------------------------------------------------------------- model


GOAL_FEATURES = ("return", "known")
"""The goal's features: the own return to come over its scale
(:data:`GOAL_SCALE`), and 1 where it is given (0: unknown, the goal left
out: the unconditioned policy)."""

GOAL_SCALE = 2.0
"""Golden eggs of the own return to come a goal's first feature counts as
1 (the return of ``own_value``, about 10 s ahead: mean 1.9, spread 1.6 on
Azu's jobs)."""


def goal_features(value: float | None) -> np.ndarray:
    """float32 ``[2]``: a goal of the own return ``value`` (None: unknown)."""
    if value is None:
        return np.zeros(len(GOAL_FEATURES), np.float32)
    return np.array([value / GOAL_SCALE, 1.0], np.float32)


@dataclass
class EventConfig(PolicyConfig):
    """A :class:`~agentzero.policy.model.PolicyConfig` with the event
    policy's inputs."""

    state: int = 0
    """Width of the state encoder's state (0: not read)."""
    groups: int = 0
    """Object groups (the slots' classes and the shares)."""
    slots: int = 0
    """Object slots a frame (0: no objects read)."""
    actions: bool = True
    """Whether the own actions are read (:data:`ACTION_FEATURES`)."""
    group_names: list = field(default_factory=list)
    """The groups' names (the feature cache's ``groups.json``)."""
    group_table: list = field(default_factory=list)
    """The encoder's classes as the groups (the cache's table, ``[classes +
    1, groups + 1]``), which live play reads the encoder's class map with."""
    encoder: str = ""
    """The state encoder checkpoint the features came from."""
    signals: int = 0
    """The state encoder's heads read beside its state
    (:data:`~agentzero.policy.objects.SIGNALS`; 0: none)."""
    goal: int = 0
    """Features of the hindsight goal read beside the tokens (0: none;
    :data:`GOAL_FEATURES`): in training the player's own return to come at
    each target (``event_train --goal``), live and in the scorings the
    checkpoint's ``goal_default`` (return-conditioned imitation)."""
    signal_names: list = field(default_factory=list)
    """Their names, in the order read."""
    joint: tuple = ()
    """Buttons modelled jointly besides their own heads (names; VPT's joint
    action head): one categorical over their ``2 ** len(joint)``
    combinations (:func:`combo_of`), the ``joint`` head."""
    spatial: int = 0
    """Channels of the spatial grid read beside the tokens (0: none;
    :mod:`agentzero.policy.spatial`)."""
    spatial_grid: tuple = GRID
    """The grid's cells (rows, columns)."""
    spatial_pool: tuple = ()
    """Cells the grid is averaged into before the token's convolution (none:
    as it is)."""
    aim: bool = False
    """The aim head (:class:`~agentzero.policy.spatial.AimHead`): where the
    crosshair will be :data:`AIM_FRAMES` frames on, over the grid's cells,
    feeding the camera turn's head."""
    aim_pool: tuple = ()
    """Cells the aim head reads the grid at (none: the grid's own)."""
    aim_frames: int = AIM_FRAMES
    noflow: bool = False
    """Tokens without the IDM's cell motion (its flow part as for no
    motion): the picture's own motion is not handed to the policy directly
    (:meth:`EventPolicy.input_tokens`; live, :meth:`Policy.tokens` makes
    them so)."""
    experts: tuple = ()
    """Weapon classes with an expert each (names of :data:`WEAPON_CLASSES`;
    none: one policy for every weapon): hard routed by the wave's weapon
    (the input ``weapon``, the class's index, -1 for none or unknown), a
    frame's expert, a feed-forward block that starts at zero, adds to the
    transformer's states before the heads read them (:meth:`EventPolicy.route`);
    a frame of no known class is read by the shared trunk alone."""
    state_adversary: bool = False
    """An adversary head (``state_adversary_head``) that reads the agent's
    own state at the frame before the target and how long it has lasted
    (:data:`ADVERSARY_TARGETS`) off the transformer's states through a
    reversed gradient, so that they carry less of it (``event_train
    --adversary-weight``; Wen et al. 2020's copycat remedy: the hazard
    heads are chosen by that state, so the states need not hold it); never
    used live."""
    ahead: int = 0
    """Frames of the per-frame chunk (:mod:`agentzero.policy.chunks`; 0 or 1:
    none): the heads of :data:`AHEAD_PARTS` for every frame from the target
    to ``ahead - 1`` frames after it, the target's being the policy's own
    heads and the later ones the ``ahead_head``'s (``ahead`` logits,
    :func:`split_ahead`), trained on all of them (``event_train --ahead``)."""
    maneuvers: int = 0
    """Prototypes of the maneuver vocabulary (``event_train --maneuvers``; 0:
    none): a categorical (``maneuver`` logits) over the players' chunks of
    ``maneuver_frames`` frames from the target, clustered by
    :func:`~agentzero.policy.chunks.fit_maneuvers`; the prototypes ride in
    the checkpoint (``maneuver_prototypes``)."""
    maneuver_frames: int = 0
    """Frames a maneuver covers, from the target on."""
    maneuver_bin: int = 1
    """Frames each step of a prototype averages."""
    direct: int = 0
    """Frames of the direct chunk, the user's design of 10-08 (0: none): the
    raw keys of every frame from the target on (:data:`DIRECT_PARTS`: each
    button held and the left stick's bins, with a plain loss a frame against
    the labels; the camera's motion, graded by where the camera is along the
    chunk), the ``direct`` outputs (:func:`~agentzero.policy.chunks.direct_loss`)
    and nothing else: no hazards, no head for the next frame apart; live,
    frame 0 is decoded as a frame policy's action, the camera by the gyro
    alone."""
    banded: bool = False
    """Attention over the last ``context`` frames only, however long the
    window: training's windows longer than the context give every position
    counted a whole context, as live play's kept keys and values do."""
    totals: str = ""
    """A running totals policy (with ``direct``; :mod:`agentzero.policy.totals`):
    its chunk graded by each key's running totals with this time weighting
    (``forward``, ``both`` or ``early``), its outputs :data:`TOTAL_PARTS`;
    "": graded frame by frame (:data:`DIRECT_PARTS`)."""
    weapon_input: bool = False
    """The weapon class in hand read beside each token (an embedding of the
    input ``weapon``, :data:`WEAPON_CLASSES` and unknown, that starts at
    zero), so that a policy can learn each weapon's way."""
    window: bool = False
    """A window policy, the user's scheme of 10-08 (with ``direct``): one
    prediction a window of ``context`` frames, from its newest position
    after attention over the whole window both ways (all of it is past),
    of the ``direct`` frames right after it (``lead`` 1); live, the newest
    ``context`` frames are read again at every step
    (:class:`EventStream` keeps them, not keys and values)."""
    plans: int = 0
    """A running totals policy's ways ahead (with ``totals``; 0: none, the
    stick's and the camera's paths regressed): ``plans`` candidate plans of
    the chunk, each a left stick vector and a camera motion a frame
    (:data:`PLAN_PARTS`, from fixed anchors, :attr:`plan_anchors`), and a
    score each (the ``plans`` and ``scores`` outputs). Graded by the plan
    nearest the player's paths alone (winner takes all) and the scores by
    which plan that is, so that where the policy cannot tell left from
    right it keeps both ways rather than their mean, which costs as much as
    either wrong guess and shrinks the stick and the turn; the per-frame
    outputs are then :data:`PLAN_TOTAL_PARTS`, the buttons and whether the
    stick is pushed (its own calibrated chance, which live play draws)."""
    weapon_head: bool = False
    """The weapon class in hand read from each frame's features (a small
    head, :meth:`EventPolicy.weapon_logits`, trained against the class the
    wave's banner shows) and its distribution added to the tokens, in place
    of a class given (``weapon_input``): live it needs none given."""
    pixels: str = ""
    """A pixel policy (ev12, :mod:`agentzero.policy.pixels`; with ``window``):
    its frames read by an image encoder of its own (``frame_encoder``, a
    trunk of :data:`~agentzero.policy.pixels.TRUNKS`) trained end to end,
    a position a frame every ``pixel_every`` of the 30 a second, ``context``
    positions a window (80: 8 s), the newest the window's last frame; "":
    the frozen IDM's tokens and the state encoder's features."""
    pixel_every: int = 3
    """A pixel policy's frames: one every this many of the 30 a second."""
    pixel_size: tuple = (360, 640)
    """The height and width a pixel policy reads its frames at."""
    imagenet: bool = False
    """A pixel policy's trunk built as ImageNet's (batch norms whose
    statistics stay as they are) and started from its weights when made
    for training; False: group norms, from nothing."""
    idm_input: bool = False
    """A pixel policy: beside each position's own token, the IDM's tokens of
    the ``pixel_every`` frames up to it (their motion, which one frame cannot
    show), through a linear map that starts at zero (``idm_proj``); False:
    the frames alone, and no IDM kept."""
    pixel_frames: int = 1
    """A pixel policy's frames a position into its encoder's first
    convolution (ev13: 3, the frame and its two differences at 30 a second,
    :class:`~agentzero.policy.pixels.FrameEncoder`)."""
    pixel_reader: int = 0
    """A pixel policy's newest-frame tokens (ev13: 32): learned queries over
    the cells of a window's newest frame
    (:class:`~agentzero.policy.pixels.CellReader`), which join the window at
    its newest position; 0: none."""
    pixel_reader_normed: bool = False
    """The reader with its queries, keys and tokens normed, the tokens over
    the pictures too (:class:`~agentzero.policy.pixels.RunningNorm`), its
    gates open from the start (:data:`READER_GATE`), and a token for the
    windows that have nothing else to go by (``blank``); False: ev13's own,
    which says the same of every picture
    (:class:`~agentzero.policy.pixels.CellReader`)."""
    pixel_position: bool = False
    """A learned 2D position embedding on the pixel encoder's cells (ev13)."""
    pixel_motion_scale: float = 1.0
    """The factor on the frame differences into a pixel encoder's first
    convolution (``pixel_frames`` above 1): their weights start at zero and
    move about a learning rate a step under Adam, so a larger factor lets
    the motion channels open sooner (ev13's epoch 1 left them at 5% of the
    frame's scale)."""
    prefix: int = 0
    """Frames of the chunk's start a window may be given as done (ev13: 8;
    training-time real-time chunking, Black, Ren, Equi and Levine 2025):
    one token at the newest position from those frames' keys
    (:func:`prefix_features`, zero past the delay) and an embedding of how
    many (``delay``, 0 to ``prefix``); trained on the player's own keys of
    each window's first ``delay`` frames with the loss on the frames after
    them; live, the committed plan's frames that run before the new one
    takes over; 0: none."""
    motion_head: bool = False
    """A pixel policy's motion head (ev13 from 10-12, an auxiliary loss):
    each position's token read for the keys its frames show, the camera's
    turn and the left stick's vector of the frames :data:`MOTION_LAGS`
    before its newest (:data:`MOTION_PARTS`; no buttons, which a policy
    would learn to copy), trained beside the totals so that the encoder's
    tokens carry the motion its stem sees; the policy's outputs do not read
    it."""
    truth: bool = False
    """The heads that say what a pixel policy's eye sees
    (:mod:`agentzero.policy.lessons`), taught by the game's own memory: what is
    at a place of the picture, and what is round the player, which its states
    are told (:class:`~agentzero.policy.lessons.Told`, nothing at first)."""


READER_GATE = 0.5
"""Where the gates of a normed reader's tokens start (``EventConfig.pixel_reader_normed``)."""

AHEAD_PARTS = (
    ("hazards", (len(HAZARDS),)),
    ("direction", (PUSH_CLASSES,)),
    ("buttons", (len(BUTTON_NAMES),)),
    ("turn", (len(TURN_NAMES), TURN_BINS)),
)
"""The logits of each later frame of the per-frame chunk (``EventConfig.ahead``),
in order: what play decodes a frame from (the hazards and direction for ZR
and the movement, the other buttons, the camera turn it sends as gyro;
``turn`` only with turn heads)."""


def ahead_width(turn: bool = True) -> int:
    """Logits a later frame of the per-frame chunk holds."""
    return sum(
        math.prod(shape) for name, shape in AHEAD_PARTS if turn or name != "turn"
    )


def split_ahead(logits: torch.Tensor, turn: bool = True) -> dict[str, torch.Tensor]:
    """``[..., ahead - 1, ahead_width]`` logits -> each part's, ``hazards``
    ``[..., ahead - 1, 4]``, ``direction``, ``buttons`` and ``turn``
    ``[..., ahead - 1, 2, TURN_BINS]`` (:data:`AHEAD_PARTS`)."""
    out, first = {}, 0
    for name, shape in AHEAD_PARTS:
        if name == "turn" and not turn:
            continue
        size = math.prod(shape)
        out[name] = logits[..., first : first + size].unflatten(-1, shape)
        first += size
    return out


DIRECT_PARTS = (
    ("buttons", (len(BUTTON_NAMES),)),
    ("sticks", (2, STICK_BINS)),
    ("camera", (len(TURN_NAMES),)),
)
"""The outputs of each frame of the direct chunk (``EventConfig.direct``), in
order: each button's logit, the left stick's axes' bins (lx, ly; no right
stick: live it rests and the gyro alone turns the camera) and the camera's
motion in the frame (x, y, pixels at 640 x 360: the IDM's turn), whose sum
over the chunk is where the camera is."""


TOTAL_PARTS = (
    ("buttons", (len(BUTTON_NAMES),)),
    ("stick", (2,)),
    ("camera", (len(TURN_NAMES),)),
)
"""The outputs of each frame of a running totals policy's chunk
(``EventConfig.totals``, :mod:`agentzero.policy.totals`): each button's
logit, the left stick's vector (its offset from rest over the range) and the
camera's motion (pixels a frame)."""


PLAN_TOTAL_PARTS = (
    ("buttons", (len(BUTTON_NAMES),)),
    ("pushed", (1,)),
)
"""The outputs of each frame of a running totals policy with plans
(``EventConfig.plans``): each button's logit and the logit of the left
stick being pushed (from :data:`MOVE_FROM`); the stick's vector and the
camera's motion are the plans'."""

PLAN_PARTS = (
    ("stick", (2,)),
    ("camera", (len(TURN_NAMES),)),
)
"""Each frame of a plan (``EventConfig.plans``): the left stick's vector
(its offset from rest over the range) and the camera's motion (pixels)."""

PLAN_WIDTH = 4
"""Outputs a frame of a plan holds (:data:`PLAN_PARTS`)."""

PREFIX_CAMERA = 10.0
"""Pixels a frame of camera motion that a prefix's feature counts as 1."""


def prefix_features(
    held: torch.Tensor, stick: torch.Tensor, camera: torch.Tensor
) -> torch.Tensor:
    """float ``[..., frames, 12]``: the keys of a chunk's first frames as a
    prefix reads them (``EventConfig.prefix``): the running totals'
    buttons held (``held`` ``[..., frames, 8]``, 0 or 1, in the order of
    :data:`~agentzero.policy.totals.TOTAL_BUTTONS`), the left stick's vector
    (``stick`` ``[..., frames, 2]``, from rest over the range) and the
    camera's motion (``camera`` ``[..., frames, 2]``, pixels a frame, over
    :data:`PREFIX_CAMERA`; not finite: 0)."""
    camera = torch.where(torch.isfinite(camera), camera, 0.0) / PREFIX_CAMERA
    return torch.cat([held.float(), stick.float(), camera.float()], -1)


def prefix_input(features: torch.Tensor, delay: torch.Tensor) -> torch.Tensor:
    """``features`` ``[N, frames, 12]`` with each row's frames from its
    ``delay`` (long ``[N]``) on zeroed: what the prefix token reads."""
    frames = torch.arange(features.shape[1], device=features.device)
    return features * (frames < delay[:, None]).to(features.dtype)[..., None]


PREFIX_WIDTH = 12
"""Numbers a frame of a prefix holds (:func:`prefix_features`)."""


def parts_of(totals: bool = False, plans: bool = False) -> tuple:
    """The parts of a frame of the direct chunk (:data:`DIRECT_PARTS`,
    :data:`TOTAL_PARTS` or :data:`PLAN_TOTAL_PARTS`)."""
    if plans:
        return PLAN_TOTAL_PARTS
    return TOTAL_PARTS if totals else DIRECT_PARTS


def direct_width(turn: bool = True, totals: bool = False, plans: bool = False) -> int:
    """Outputs a frame of the direct chunk holds."""
    return sum(math.prod(shape) for _, shape in parts_of(totals, plans))


def split_direct(
    logits: torch.Tensor, turn: bool = True, totals: bool = False, plans: bool = False
) -> dict[str, torch.Tensor]:
    """``[..., direct, direct_width]`` outputs -> each part's: ``buttons``
    ``[..., direct, 22]`` and ``sticks`` ``[..., direct, 2, STICK_BINS]``
    (logits), ``camera`` ``[..., direct, 2]`` (pixels a frame)
    (:data:`DIRECT_PARTS`); a running totals policy's (``totals``):
    ``buttons``, ``stick`` ``[..., direct, 2]`` and ``camera``
    (:data:`TOTAL_PARTS`); with plans (``plans``), ``buttons`` and
    ``pushed`` ``[..., direct, 1]`` (:data:`PLAN_TOTAL_PARTS`)."""
    out, first = {}, 0
    for name, shape in parts_of(totals, plans):
        size = math.prod(shape)
        out[name] = logits[..., first : first + size].unflatten(-1, shape)
        first += size
    return out


def zero_linear(inputs: int, outputs: int) -> nn.Linear:
    """A linear map that starts at zero."""
    layer = nn.Linear(inputs, outputs)
    nn.init.zeros_(layer.weight)
    nn.init.zeros_(layer.bias)
    return layer


class EventPolicy(Policy):
    """The event policy (see the module docs): a rotary
    :class:`~agentzero.policy.model.Policy` with the encoder's state, the
    object slots and the own actions in its tokens, and the hazard and
    direction heads."""

    def __init__(self, config: EventConfig, pretrained: bool = False):
        if not config.rope:
            raise ValueError(
                "the event policy is rotary (live it keeps keys and values)"
            )
        super().__init__(config, pretrained)
        c = config
        d = c.d_model
        width = c.hidden or d
        self.state_proj = None
        if c.state:
            self.state_proj = nn.Sequential(
                nn.LayerNorm(c.state), zero_linear(c.state, d)
            )
        self.slot_embed = self.slot_mlp = self.slot_out = self.share_proj = None
        if c.slots:
            self.slot_embed = nn.Embedding(c.groups + 1, SLOT_WIDTH)
            self.slot_mlp = nn.Sequential(
                nn.Linear(SLOT_WIDTH + len(SLOT_FEATURES), SLOT_WIDTH),
                nn.GELU(),
                nn.Linear(SLOT_WIDTH, SLOT_WIDTH),
            )
            self.slot_out = zero_linear(2 * SLOT_WIDTH, d)
            self.share_proj = zero_linear(c.groups, d)
        self.action_proj = zero_linear(len(ACTION_FEATURES), d) if c.actions else None
        self.signal_proj = zero_linear(c.signals, d) if c.signals else None
        self.goal_proj = zero_linear(c.goal, d) if c.goal else None
        if c.goal:  # the goal live play and the scorings ask for (unknown: none)
            self.register_buffer("goal_default", torch.zeros(c.goal))
        self.spatial_net = (
            SpatialNet(
                c.spatial, tuple(c.spatial_grid), d, pool=tuple(c.spatial_pool) or None
            )
            if c.spatial
            else None
        )
        self.aim_head = None
        if c.aim:
            if not c.spatial or not c.turn:
                raise ValueError("the aim head reads the grid and feeds the turn")
            self.aim_head = AimHead(
                c.spatial,
                tuple(c.spatial_grid),
                width,
                TURN_BINS,
                pool=tuple(c.aim_pool) or None,
            )
        self.experts = None
        if c.experts:
            self.experts = nn.ModuleList(
                nn.Sequential(
                    nn.LayerNorm(width),
                    nn.Linear(width, 2 * width),
                    nn.GELU(),
                    zero_linear(2 * width, width),
                )
                for _ in c.experts
            )
        self.state_adversary_head = (
            nn.Linear(width, len(ADVERSARY_TARGETS)) if c.state_adversary else None
        )
        self.hazard_head = self.direction_head = self.joint_head = None
        if not c.direct:  # a direct policy has none of the events' heads
            self.hazard_head = nn.Linear(width, len(HAZARDS))
            self.direction_head = nn.Linear(width, PUSH_CLASSES)
            self.joint_head = nn.Linear(width, 2 ** len(c.joint)) if c.joint else None
        self.hazard_scales: dict[str, float] | None = None
        """Each hazard's odds multiplier in the draws (None:
        :data:`HAZARD_SCALES`), a checkpoint's own when fitted."""
        self.button_odds: tuple[np.ndarray, np.ndarray] | None = None
        """The other buttons' press and release odds when fitted (None: the
        frame policies' own, :data:`~agentzero.policy.actions.SAMPLE_ODDS`)."""
        self.joint_hold: float | None = None
        """The joint head's :class:`ComboSampler` hold when fitted."""
        # The chunk's heads come last: the parts before start as a policy's
        # without them (the same draws of the initialisation)
        self.ahead_head = None
        if c.ahead > 1:
            self.ahead_head = nn.Linear(width, (c.ahead - 1) * ahead_width(c.turn))
        self.maneuver_head = None
        if c.maneuvers:
            from agentzero.policy.chunks import MANEUVER_FEATURES

            self.maneuver_head = nn.Linear(width, c.maneuvers)
            steps = c.maneuver_frames // c.maneuver_bin
            self.register_buffer(
                "maneuver_prototypes",
                torch.zeros(c.maneuvers, steps, len(MANEUVER_FEATURES)),
            )
        self.direct_head = None
        if c.direct:
            self.direct_head = nn.Linear(
                width, c.direct * direct_width(c.turn, bool(c.totals), bool(c.plans))
            )
        self.plan_head = None
        if c.plans:  # residuals from the anchors, and the scores: all 0 at first
            self.plan_head = zero_linear(width, c.plans * (c.direct * PLAN_WIDTH + 1))
            self.register_buffer(
                "plan_anchors", torch.zeros(c.plans, c.direct, PLAN_WIDTH)
            )
        self.weapon_head = None
        if c.weapon_head:  # the frame's features -> the weapon class in hand
            self.weapon_head = nn.Sequential(
                nn.LayerNorm(d),
                nn.Linear(d, WEAPON_HIDDEN),
                nn.GELU(),
                nn.Linear(WEAPON_HIDDEN, len(WEAPON_CLASSES)),
            )
            self.weapon_belief = zero_linear(len(WEAPON_CLASSES), d)
        self.frame_encoder = self.idm_proj = None
        if c.pixels:  # its own image encoder, trained end to end
            from agentzero.policy.pixels import FrameEncoder

            if not c.window:
                raise ValueError("a pixel policy is a window policy")
            self.frame_encoder = FrameEncoder(
                c.d_model,
                tuple(c.pixel_size),
                c.pixels,
                c.imagenet,
                pretrained,
                frames=c.pixel_frames,
                reader=c.pixel_reader,
                position=c.pixel_position,
                motion_scale=c.pixel_motion_scale,
                reader_normed=c.pixel_reader_normed,
            )
            if c.idm_input:  # the IDM's tokens of the frames each position stands for
                width = c.pixel_every * c.d_model
                self.idm_proj = nn.Sequential(
                    nn.LayerNorm(width), zero_linear(width, c.d_model)
                )
            else:  # no IDM read: its frame encoder and cell motion are not kept
                self.encoder = self.flow = None
        self.weapon_embed = None
        if c.weapon_input:  # starts at zero: a policy as without it
            self.weapon_embed = nn.Embedding(len(WEAPON_CLASSES) + 1, c.d_model)
            nn.init.zeros_(self.weapon_embed.weight)
        self.prefix_mlp = self.prefix_embed = None
        if c.prefix:  # the chunk's frames given as done (ev13)
            if not c.window:
                raise ValueError("a prefix is a window policy's")
            self.prefix_mlp = nn.Sequential(
                nn.Linear(c.prefix * PREFIX_WIDTH, c.d_model),
                nn.GELU(),
                nn.Linear(c.d_model, c.d_model),
            )
            self.prefix_embed = nn.Embedding(c.prefix + 1, c.d_model)
        self.extra_gates = self.reader_norm = self.blank = None
        if c.pixel_reader or c.prefix:  # their attention gated
            start = READER_GATE if c.pixel_reader_normed else 0.0
            self.extra_gates = nn.Parameter(torch.full((c.layers, c.heads), start))
            """Each layer's and head's gate on the window's attention to its
            extra tokens (the newest frame's reader tokens and the prefix
            token), learnt: zero at first in ev13, so that a window read as
            without them; a normed reader's (:data:`READER_GATE`) open, for
            no gradient comes through a gate that is shut."""
        if c.pixel_reader and c.pixel_reader_normed:
            from agentzero.policy.pixels import RunningNorm

            self.reader_norm = RunningNorm(c.pixel_reader, c.d_model)
            self.blank = nn.Parameter(torch.zeros(c.d_model))
            """The token of a position that is not shown: a window of them has
            its newest frame's reader tokens alone to go by
            (:func:`agentzero.policy.pixel_train.still_windows`)."""
        if c.banded:  # each frame reads the last context frames, as live
            self.transformer.span = c.context
        if c.window:  # the window read at once, both ways
            self.transformer.causal = False
        self.motion_head = None
        if c.motion_head:  # the keys a position's frames show (last: the same draws)
            if not c.pixels:
                raise ValueError("a motion head reads a pixel policy's tokens")
            self.motion_head = nn.Sequential(
                nn.LayerNorm(c.d_model),
                nn.Linear(c.d_model, MOTION_HIDDEN),
                nn.GELU(),
                nn.Linear(MOTION_HIDDEN, len(MOTION_LAGS) * len(MOTION_PARTS)),
            )
        self.round_head = self.round_in = self.danger_head = self.held = None
        if c.truth:  # what its eye sees, by the game's own memory (after them all)
            from agentzero.policy.around import (
                DangerHead,
                Held,
                Rays,
                RoundHead,
                unasked,
            )
            from agentzero.policy.lessons import Told

            if not c.pixels:
                raise ValueError("the lessons are a pixel policy's")
            eye = self.frame_encoder
            eye.rays = Rays(eye.channels, d, eye.grid, frames=c.pixel_frames)
            self.round_head = RoundHead()
            self.round_in = Told(c.hidden or d)
            self.danger_head = DangerHead()
            self.held = Held()
            self.register_load_state_dict_pre_hook(unasked)

    def motion_outputs(self, tokens: torch.Tensor) -> torch.Tensor:
        """float ``[..., len(MOTION_LAGS), len(MOTION_PARTS)]``: the motion
        head's reading of a pixel policy's tokens ``[..., d_model]``
        (:meth:`pixel_parts`', before :meth:`fuse`)."""
        out = self.motion_head(tokens.float()).float()
        return out.unflatten(-1, (len(MOTION_LAGS), len(MOTION_PARTS)))

    def objects(self, slot_group: torch.Tensor, slot_box: torch.Tensor) -> torch.Tensor:
        """``[..., d_model]`` from the slots (``slot_group`` long ``[...,
        S]``, -1 empty; ``slot_box`` ``[..., S, 5]``)."""
        present = (slot_group >= 0)[..., None]
        embedded = self.slot_embed((slot_group + 1).clamp(min=0) * present[..., 0])
        h = self.slot_mlp(torch.cat([embedded, slot_box.to(embedded.dtype)], -1))
        h = h * present
        mean = h.sum(-2) / present.sum(-2).clamp(min=1)
        top = torch.where(present, h, torch.finfo(h.dtype).min).amax(-2)
        top = torch.where(present.any(-2), top, torch.zeros_like(top))
        return self.slot_out(torch.cat([mean, top], -1))

    def fuse(self, tokens: torch.Tensor, inputs: dict) -> torch.Tensor:
        """``[B, T, d_model]`` tokens with the inputs added (``state``,
        ``signals``, ``slot_group``, ``slot_box``, ``shares``, ``spatial``,
        ``actions`` and ``goal``, each ``[B, T, ...]``, as the config reads
        them; without a ``goal``, the checkpoint's ``goal_default``), and the
        weapon in hand: the class given (``weapon_input``) or the
        distribution the weapon head reads off the rest (``weapon_head``, not
        trained through it: a belief of the weapon, not another channel)."""
        x = self.frame_features(tokens, inputs)
        if self.weapon_head is not None:
            belief = torch.softmax(self.weapon_head(x).float(), -1).detach()
            x = x + self.weapon_belief(belief)
        if self.weapon_embed is not None:  # the class in hand, unknown at 0
            weapon = inputs.get("weapon")
            if weapon is None:
                weapon = torch.full(x.shape[:-1], -1, device=x.device)
            x = x + self.weapon_embed((weapon.long() + 1).clamp(min=0))
        return x

    def pixel_tokens(
        self,
        frames: torch.Tensor,
        idm: torch.Tensor | None = None,
        grad: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """A pixel policy's tokens ``[..., d_model]`` of its frames
        (:meth:`pixel_parts`' first part)."""
        return self.pixel_parts(frames, idm, grad)[0]

    def pixel_parts(
        self,
        frames: torch.Tensor,
        idm: torch.Tensor | None = None,
        grad: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """A pixel policy's tokens ``[..., d_model]`` of its positions'
        frames (uint8 RGB ``[..., 3, H, W]``, or ``[..., pixel_frames, 3, H,
        W]`` oldest first) from its own encoder (``grad``: the positions
        whose encodings take gradients, :class:`~agentzero.policy.pixels.FrameEncoder`),
        with ``idm_input`` the IDM's tokens of the frames each stands for
        (``idm`` ``[..., pixel_every * d_model]``, oldest first) through
        ``idm_proj``; and with a reader (``pixel_reader``) each position's
        newest-frame tokens ``[..., pixel_reader, d_model]`` (else None),
        normed over the pictures (``pixel_reader_normed``)."""
        return self.eye(frames, idm, grad)[:2]

    def eye(
        self,
        frames: torch.Tensor,
        idm: torch.Tensor | None = None,
        grad: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor | None]:
        """:meth:`pixel_parts`, and with ``truth`` each position's own map of what
        is round the player (``[..., RAYS]``, :mod:`agentzero.policy.around`;
        else None), which :meth:`window_states` reads."""
        out = self.frame_encoder(frames, grad)
        x, newest = self.eye_parts(out)
        if self.idm_proj is not None:
            if idm is None:
                raise ValueError("this pixel policy reads the IDM's tokens")
            x = x + self.idm_proj(idm.float()).to(x.dtype)
        return x, newest, self.rays_of(out)

    def rays_of(self, x: torch.Tensor) -> torch.Tensor | None:
        """The maps in the frame encoder's outputs (:meth:`eye`)."""
        from agentzero.policy.around import RAYS

        return None if self.frame_encoder.rays is None else x[..., -RAYS:]

    @property
    def places_head(self):
        """What is at a place of the picture
        (:class:`~agentzero.policy.around.PlacesHead`)."""
        rays = getattr(getattr(self, "frame_encoder", None), "rays", None)
        return None if rays is None else rays.places

    def eye_parts(
        self, x: torch.Tensor, see: bool = True
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """The frame encoder's outputs ``[..., outputs]`` as the policy reads
        them: the tokens ``[..., d_model]`` and with a reader its tokens
        ``[..., pixel_reader, d_model]``, normed over the pictures (``see``:
        these count among them)."""
        eye, d = self.frame_encoder, self.config.d_model
        if eye.reader is None:
            return x[..., :d], None
        x = x[..., : d * (1 + len(eye.reader.queries))].unflatten(-1, (-1, d))
        x, newest = x[..., 0, :], x[..., 1:, :]
        if self.reader_norm is not None:
            newest = self.reader_norm(newest, see).to(x.dtype)
        return x, newest

    def prefix_token(self, prefix: torch.Tensor, delay: torch.Tensor) -> torch.Tensor:
        """``[N, d_model]``: the prefix token of ``prefix`` ``[N, prefix,
        PREFIX_WIDTH]`` (:func:`prefix_input`, zero past each row's delay)
        and ``delay`` (long ``[N]``, 0 to ``prefix``)."""
        x = self.prefix_mlp(prefix.flatten(1).to(self.prefix_mlp[0].weight.dtype))
        return x + self.prefix_embed(delay.long())

    def window_read(
        self,
        windows: torch.Tensor,
        newest: torch.Tensor | None = None,
        prefix: torch.Tensor | None = None,
        delay: torch.Tensor | None = None,
        weapon: torch.Tensor | None = None,
        rays: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """A window policy's state of each window of fused tokens ``[N,
        context, d_model]`` (:meth:`fuse`): the transformer over the whole
        window both ways, its newest position's, ``[N, hidden]``. ev13's
        parts join the window at its newest position: ``newest`` (``[N,
        pixel_reader, d_model]``, the newest frame's reader tokens) and the
        prefix token (``prefix`` and ``delay``, :meth:`prefix_token`; none
        given: no frame done, ``delay`` 0); with experts, each window's
        expert by ``weapon`` (long ``[N]``, the index into ``experts``, -1
        none: the shared trunk alone; :meth:`route`) added to its state.
        The window's attention to the reader and prefix tokens goes through
        :attr:`extra_gates`. ``rays`` (``[N, T, RAYS]``, :meth:`eye`): its
        pictures' own maps."""
        return self.window_states(windows, newest, prefix, delay, weapon, rays)[0]

    def window_states(
        self,
        windows: torch.Tensor,
        newest: torch.Tensor | None = None,
        prefix: torch.Tensor | None = None,
        delay: torch.Tensor | None = None,
        weapon: torch.Tensor | None = None,
        rays: torch.Tensor | None = None,
        by: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """:meth:`window_read`'s states and, with ``truth`` and ``rays``, what the
        policy says is round the player (:class:`~agentzero.policy.around.RoundHead`,
        logits ``[N, WAYS, SAID]``; else None), which the states hold: as it is, or
        with ``by`` as it would be had the camera been turned
        (:func:`~agentzero.policy.around.aside`)."""
        from agentzero.policy.around import aside, marks_aside, marks_of

        context = windows.shape[1]
        parts = [windows]
        if newest is not None:
            parts.append(newest.to(windows.dtype))
        if self.prefix_mlp is not None:
            n = len(windows)
            if prefix is None:
                prefix = windows.new_zeros(n, self.config.prefix, PREFIX_WIDTH)
                delay = torch.zeros(n, dtype=torch.long, device=windows.device)
            token = self.prefix_token(prefix, delay)
            parts.append(token[:, None].to(windows.dtype))
        x = self.token_dropout(torch.cat(parts, 1) if len(parts) > 1 else windows)
        if self.in_proj is not None:
            x = self.in_proj(x)
        positions = torch.arange(x.shape[1], device=x.device).clamp(max=context - 1)
        extra = x.shape[1] - context
        states = self.transformer(x, positions, None, extra, self.extra_gates)
        said = None
        if self.round_head is not None and rays is not None:
            said = self.round_head(rays)
        states = states[:, context - 1]
        if said is not None:
            told = said
            marks = torch.cat([marks_of(rays), self.held(rays)], 1)
            if by is not None:
                told, marks = aside(told, by), marks_aside(marks, by)
            states = states + self.round_in(states, told, marks)
        if self.experts is not None and weapon is not None:
            states = self.route(states, weapon.long())
        return states, said

    def weapon_logits(self, tokens: torch.Tensor, inputs: dict) -> torch.Tensor:
        """``[B, T, len(WEAPON_CLASSES)]``: the weapon head's logits of each
        frame (``weapon_head``), from its features as :meth:`fuse` reads
        them."""
        return self.weapon_head(self.frame_features(tokens, inputs))

    def frame_features(self, tokens: torch.Tensor, inputs: dict) -> torch.Tensor:
        """``[B, T, d_model]``: :meth:`fuse`'s tokens and inputs but the
        weapon."""
        x = tokens.float()
        if self.state_proj is not None:
            x = x + self.state_proj(inputs["state"].float())
        if self.signal_proj is not None:
            x = x + self.signal_proj(inputs["signals"].float())
        if self.goal_proj is not None:
            goal = inputs.get("goal")
            if goal is None:
                goal = self.goal_default.expand(*x.shape[:-1], -1)
            x = x + self.goal_proj(goal.float())
        if self.spatial_net is not None:
            x = x + self.spatial_net(inputs["spatial"])
        if self.slot_out is not None:
            x = x + self.objects(
                inputs["slot_group"].long(), inputs["slot_box"].float()
            )
            x = x + self.share_proj(inputs["shares"].float())
        if self.action_proj is not None:
            x = x + self.action_proj(inputs["actions"].float())
        return x

    def event_states(self, tokens: torch.Tensor, inputs: dict) -> torch.Tensor:
        """The causal transformer over a window's fused tokens: ``[B, T,
        hidden]``, with the experts' parts (the input ``weapon``,
        :meth:`route`) when it has them (none without a ``weapon``: the
        shared trunk alone, as for a weapon unknown)."""
        x = self.token_dropout(self.fuse(tokens, inputs))
        if self.in_proj is not None:
            x = self.in_proj(x)
        x = self.transformer(x)
        if self.experts is not None and "weapon" in inputs:
            x = self.route(x, inputs["weapon"])
        return x

    def route(self, x: torch.Tensor, weapon: torch.Tensor) -> torch.Tensor:
        """The transformer's states ``x`` ``[..., hidden]`` with each frame's
        expert added, by its weapon class (``weapon`` long ``[...]``, the
        index into ``experts``; -1, or any other, none)."""
        delta = torch.zeros_like(x)
        for k, expert in enumerate(self.experts):
            where = weapon == k
            if where.any():
                delta = delta.index_put((where,), expert(x[where]).to(x.dtype))
        return x + delta

    def read(
        self,
        x: torch.Tensor,
        heads: nn.ModuleDict | None = None,
        grid: torch.Tensor | None = None,
    ) -> dict:
        """The heads' logits from the transformer's states ``x``; with the
        aim head, ``grid`` (the inputs' ``spatial``) gives ``aim`` and
        ``aim_offset`` and adds the aim's part to ``turn``."""
        if self.direct_head is not None and heads is None:  # the raw keys alone
            return self.direct_outputs(x)
        outputs = super().read(x, heads)
        if heads is None:
            outputs["hazards"] = self.hazard_head(x)
            outputs["direction"] = self.direction_head(x)
            if self.joint_head is not None:
                outputs["joint"] = self.joint_head(x)
            if self.ahead_head is not None:
                outputs["ahead"] = self.ahead_head(x).unflatten(
                    -1, (self.config.ahead - 1, -1)
                )
            if self.maneuver_head is not None:
                outputs["maneuver"] = self.maneuver_head(x)
            if self.aim_head is not None and grid is not None:
                aim = self.aim_head(grid, x)
                outputs["aim"] = aim["aim"]
                outputs["aim_offset"] = aim["offset"]
                outputs["turn"] = outputs["turn"] + aim["turn"].to(
                    outputs["turn"].dtype
                )
        return outputs

    def direct(self, x: torch.Tensor) -> torch.Tensor:
        """The direct chunk's logits ``[..., direct, direct_width]`` from the
        transformer's states ``x`` ``[..., hidden]``."""
        return self.direct_head(x).unflatten(-1, (self.config.direct, -1))

    def direct_outputs(
        self, x: torch.Tensor, said: torch.Tensor | None = None
    ) -> dict[str, torch.Tensor]:
        """A direct policy's outputs from the transformer's states ``x``
        ``[..., hidden]``: ``direct`` (:meth:`direct`) and with plans
        (``EventConfig.plans``) ``plans`` ``[..., plans, direct, 4]``
        (:data:`PLAN_PARTS`, the anchors plus the head's residuals) and
        ``scores`` ``[..., plans]`` (logits). With what the policy says is round the
        player (``said``, :meth:`window_states`), ``dangers`` ``[..., WAYS + 1]``, how
        dangerous it is to go each way now, and to stay
        (:class:`~agentzero.policy.around.DangerHead`), and ``risks`` ``[..., plans]``,
        what that says of where each plan goes. The scores say which plan is likest to
        the player's; what a plan runs into is weighed against that in play
        (:attr:`~agentzero.policy.pixels.PixelLive.heed`), for scores taught with it
        taken off learn to put it back."""
        out = {"direct": self.direct(x)}
        if self.plan_head is not None:
            c = self.config
            h = self.plan_head(x)
            size = c.plans * c.direct * PLAN_WIDTH
            plans = h[..., :size].unflatten(-1, (c.plans, c.direct, PLAN_WIDTH))
            out["plans"] = plans.float() + self.plan_anchors
            out["scores"] = h[..., size:]
            if said is not None and self.danger_head is not None:
                from agentzero.policy.around import danger_of
                from agentzero.policy.lessons import heading

                dangers = self.danger_head(said)
                way = (v.view(len(said), -1) for v in heading(out["plans"].detach()))
                risks = danger_of(dangers.detach(), *way)
                out["dangers"] = dangers.view(*x.shape[:-1], -1)
                out["risks"] = risks.view(out["scores"].shape)
        return out

    def input_tokens(
        self, tokens: torch.Tensor, motion: torch.Tensor | None
    ) -> torch.Tensor:
        """The token cache's tokens as this policy reads them: as they are,
        or with ``noflow`` their flow part (``flow.mlp(motion / 5)``, the
        cell ``motion`` ``[..., 32]`` the cache keeps beside them) swapped
        for the flow part of no motion, as live play makes them."""
        if not self.config.noflow:
            return tokens
        if motion is None:
            raise ValueError("a noflow policy needs the tokens' cell motion")
        mlp = self.flow.mlp
        fix = mlp(motion.float() / 5) - mlp(motion.new_zeros(motion.shape[-1]).float())
        return (tokens.float() - fix).to(tokens.dtype)

    def forward_events(self, tokens: torch.Tensor, inputs: dict) -> dict:
        """The heads' logits for a window (see :meth:`event_states`)."""
        states = self.event_states(tokens, inputs)
        return self.read(states, grid=inputs.get("spatial"))


def build_event_policy(
    config: EventConfig, idm: dict | None = None, pretrained: bool = False
) -> EventPolicy:
    """A new event policy; with an IDM checkpoint, its frame encoder and
    cell motion (the parts that make the tokens, frozen) copied in;
    ``pretrained``: a pixel policy's ImageNet trunk from its weights."""
    model = EventPolicy(config, pretrained)
    if idm is not None and model.encoder is not None:
        parts = ("encoder.", "flow.")
        state = {k: v for k, v in idm["model"].items() if k.startswith(parts)}
        model.load_state_dict(state, strict=False)
    for part in (model.encoder, model.flow):
        if part is not None:
            part.requires_grad_(False)
    return model


class _CheckpointUnpickler(pickle.Unpickler):
    """Reads checkpoints saved on the win11 runner on any system: their
    arguments hold ``WindowsPath`` objects, which pathlib refuses to build
    off Windows, so they come back as ``PureWindowsPath``"""

    def find_class(self, module, name):
        if name == "WindowsPath" and module.startswith("pathlib") and os.name != "nt":
            return pathlib.PureWindowsPath
        return super().find_class(module, name)


#: ``torch.load``'s pickle module for checkpoints: :class:`_CheckpointUnpickler`
CHECKPOINT_PICKLE = types.SimpleNamespace(
    __name__="pickle", Unpickler=_CheckpointUnpickler, load=pickle.load
)


def load_event_policy(path, device: str | torch.device = "cpu") -> EventPolicy:
    """An event policy from its checkpoint, in eval mode, with its fitted
    draws (:func:`save_calibration`) when it has them: ``hazard_scales``
    (else :data:`HAZARD_SCALES`) and ``button_odds``, the other buttons'
    press and release odds (else None: the frame policies' own)."""
    saved = torch.load(
        path, map_location="cpu", weights_only=False, pickle_module=CHECKPOINT_PICKLE
    )
    config = dict(saved["config"])
    config["horizons"] = tuple(config.get("horizons", ()))
    config["spatial_grid"] = tuple(config.get("spatial_grid", GRID))
    config["joint"] = tuple(config.get("joint", ()))
    config["spatial_pool"] = tuple(config.get("spatial_pool", ()))
    config["aim_pool"] = tuple(config.get("aim_pool", ()))
    config["experts"] = tuple(config.get("experts", ()))
    config["pixel_size"] = tuple(config.get("pixel_size", (360, 640)))
    model = EventPolicy(EventConfig(**config))
    model.load_state_dict(saved["model"])
    model.hazard_scales = saved.get("hazard_scales", dict(HAZARD_SCALES))
    model.joint_hold = saved.get("joint_hold")
    odds = saved.get("button_odds")
    model.button_odds = None
    if odds is not None:
        model.button_odds = (
            np.asarray(odds["press"], np.float64),
            np.asarray(odds["release"], np.float64),
        )
    return model.to(device).eval()


def save_calibration(
    path: Path,
    hazard_scales: dict[str, float],
    button_odds: tuple[np.ndarray, np.ndarray],
    fitted_on: str,
    joint_hold: float | None = None,
) -> None:
    """Keep an event policy's fitted draws in its checkpoint, which
    :func:`load_event_policy` (and so ``agentzero-play``) reads:
    ``hazard_scales``, ``button_odds`` (press and release odds per button,
    in the order of :data:`~agentzero.data.controller.BUTTON_NAMES`) and
    ``calibration`` (the set they were fitted on). Written to a new file
    first, then moved over the old one."""
    path = Path(path)
    saved = torch.load(
        path, map_location="cpu", weights_only=False, pickle_module=CHECKPOINT_PICKLE
    )
    press, release = button_odds
    saved["hazard_scales"] = {k: float(v) for k, v in hazard_scales.items()}
    saved["button_odds"] = {
        "press": [float(x) for x in press],
        "release": [float(x) for x in release],
    }
    saved["calibration"] = {"set": fitted_on}
    if joint_hold is not None:  # the joint head's draws (ComboSampler)
        saved["joint_hold"] = float(joint_hold)
    part = path.with_name(path.name + ".part")
    torch.save(saved, part)
    part.replace(path)


def is_event_policy(saved: dict) -> bool:
    """Whether a loaded checkpoint is an event policy's."""
    return "slots" in saved.get("config", {})


# -------------------------------------------------------------------- loss


def entropy(rate: float) -> float:
    """The binary cross-entropy of a constant guess at its own rate."""
    rate = min(max(rate, 1e-6), 1 - 1e-6)
    return -(rate * math.log(rate) + (1 - rate) * math.log(1 - rate))


def hazard_targets(batch: dict) -> tuple[torch.Tensor, torch.Tensor]:
    """float ``[B, T, 4]`` targets and weights of the hazards
    (:data:`HAZARDS`) of a batch's target frames: ``zr`` and ``move``
    ``[B, T + 1]`` hold each state at the frame before each target (index
    0) and at the targets (1 on), ``count`` ``[B, T + 1]`` whether each
    of those frames counts."""
    targets, weights = [], []
    count = batch["count"]
    both = count[:, 1:] & count[:, :-1]
    for name in ("zr", "move"):
        state = batch[name]
        before, now = state[:, :-1], state[:, 1:]
        targets += [now, ~now]
        weights += [both & ~before, both & before]
    return torch.stack(targets, -1).float(), torch.stack(weights, -1).float()


def event_loss(
    outputs: dict,
    target: dict,
    batch: dict,
    pos_weight: torch.Tensor | None,
    hazard_entropy: torch.Tensor,
    component_weight: float = COMPONENT_WEIGHT,
    aim_head: AimHead | None = None,
) -> dict[str, torch.Tensor]:
    """The event policy's loss (see the module docs).

    Args:
        outputs: :meth:`EventPolicy.read`'s logits.
        target: :func:`~agentzero.idm.actions.targets` of the batch's
            actions.
        batch: ``mask`` bool ``[B, T]`` (the targets that count), the
            states and ``count`` for :func:`hazard_targets`, ``push`` long
            ``[B, T]`` (-1 none) and ``start`` bool ``[B, T]``; optionally
            ``weight`` ``[B, T]``, each target's weight in every part (the
            null-action filter's, ``event_train --null-filter``), and
            ``combo`` long ``[B, T]``, the joint buttons' combination (the
            ``joint`` head's target), and ``aim`` ``[B, T, 2]``, where the
            crosshair will be (pixels; the ``aim`` head's target, made by
            ``aim_head``).
        pos_weight: the buttons' pressed frames' weights.
        hazard_entropy: float ``[4]``, each hazard's cross-entropy at its
            training rate.
        component_weight: weight of the yaw and right stick x.

    Returns:
        ``total`` and each part.
    """
    mask = batch["mask"].float()
    if "weight" in batch:
        mask = mask * batch["weight"].float()
    frames = mask.sum().clamp(min=1.0)
    losses = {}
    bce = F.binary_cross_entropy_with_logits(
        outputs["buttons"].float(),
        target["buttons"],
        reduction="none",
        pos_weight=pos_weight,
    )
    keep = torch.ones(bce.shape[-1], device=bce.device)
    keep[ZR] = 0
    losses["buttons"] = ((bce * keep).sum(-1) / keep.sum() * mask).sum() / frames
    right = outputs["sticks"][..., 2:, :].float()
    ce = F.cross_entropy(
        right.flatten(0, -2), target["sticks"][..., 2:].flatten(), reduction="none"
    ).view(target["sticks"][..., 2:].shape)
    w = ce.new_tensor([component_weight, 1.0])
    losses["sticks"] = ((ce * w).mean(-1) * mask).sum() / frames
    gyro = outputs["gyro"][..., list(TRAINED_GYRO), :].float()
    gyro_target = target["gyro"][..., list(TRAINED_GYRO)]
    ce = F.cross_entropy(
        gyro.flatten(0, -2), gyro_target.flatten(), reduction="none"
    ).view(gyro_target.shape)
    w = ce.new_tensor([component_weight if i == 2 else 1.0 for i in TRAINED_GYRO])
    losses["gyro"] = ((ce * w).mean(-1) * mask).sum() / frames
    known = mask * target["turn_known"][:, None].float()
    count = known.sum().clamp(min=1.0)
    ce = F.cross_entropy(
        outputs["turn"].float().flatten(0, -2),
        target["turn"].flatten(),
        reduction="none",
    ).view(target["turn"].shape)
    losses["turn"] = (ce.mean(-1) * known).sum() / count
    norm = target["turn_value"].new_tensor(TURN_NORM)
    implied = implied_turn(outputs, target["turn_coef"])
    gap = F.smooth_l1_loss(
        implied / norm, target["turn_value"] / norm, reduction="none"
    )
    losses["consistency"] = (gap.mean(-1) * known).sum() / count
    hazard, weight = hazard_targets(batch)
    weight = weight * mask[..., None]
    each = F.binary_cross_entropy_with_logits(
        outputs["hazards"].float(), hazard, reduction="none"
    )
    per = (each * weight).sum((0, 1)) / weight.sum((0, 1)).clamp(min=1.0)
    for k, name in enumerate(HAZARDS):
        losses[name] = per[k]
    losses["hazards"] = (per / hazard_entropy).mean()
    push = batch["push"].long()
    pushed = (push >= 0).float() * mask
    pushed = pushed * (1 + (START_WEIGHT - 1) * batch["start"].float())
    ce = F.cross_entropy(
        outputs["direction"].float().flatten(0, -2),
        push.clamp(min=0).flatten(),
        reduction="none",
    ).view(push.shape)
    losses["direction"] = (ce * pushed).sum() / pushed.sum().clamp(min=1.0)
    losses["total"] = (
        sum(LOSS_WEIGHTS[k] * losses[k] for k in LOSS_WEIGHTS)
        + HAZARD_WEIGHT * losses["hazards"]
        + DIRECTION_WEIGHT * losses["direction"]
    )
    if "aim" in outputs and "aim" in batch and aim_head is not None:
        target = aim_head.target(batch["aim"].float())
        known = mask * torch.isfinite(batch["aim"].float()).all(-1).float()
        ce = -(target * F.log_softmax(outputs["aim"].float(), -1)).sum(-1)
        losses["aim"] = (ce * known).sum() / known.sum().clamp(min=1.0)
        losses["total"] = losses["total"] + AIM_WEIGHT * losses["aim"]
    if "joint" in outputs and "combo" in batch:
        ce = F.cross_entropy(
            outputs["joint"].float().flatten(0, -2),
            batch["combo"].long().flatten(),
            reduction="none",
        ).view(mask.shape)
        losses["joint"] = (ce * mask).sum() / frames
        losses["total"] = losses["total"] + JOINT_WEIGHT * losses["joint"]
    return losses


class ReverseGrad(torch.autograd.Function):
    """Identity forward; the gradient backward times ``-weight``."""

    @staticmethod
    def forward(ctx, x, weight: float):
        ctx.weight = weight
        return x.view_as(x)

    @staticmethod
    def backward(ctx, grad):
        return -ctx.weight * grad, None


def adversary_loss(
    model: EventPolicy, states: torch.Tensor, batch: dict, weight: float
) -> tuple[torch.Tensor, torch.Tensor]:
    """The state adversary's loss and logits ``[B, T, 4]``: it reads
    :data:`ADVERSARY_TARGETS` (``batch["actions"]``, the frame before each
    target) off the transformer's ``states`` through :class:`ReverseGrad`,
    so the head learns to read them and the transformer to hide them; the
    states' binary cross-entropy and the durations' squared error, over the
    targets that count."""
    index = [ACTION_FEATURES.index(k) for k in ADVERSARY_TARGETS]
    logits = model.state_adversary_head(ReverseGrad.apply(states, weight)).float()
    target = batch["actions"][..., index].float()
    mask = (batch["mask"] & batch["count"][:, :-1]).float()[..., None]
    each = torch.cat(
        [
            F.binary_cross_entropy_with_logits(
                logits[..., :2], target[..., :2], reduction="none"
            ),
            F.mse_loss(logits[..., 2:], target[..., 2:], reduction="none"),
        ],
        -1,
    )
    loss = (each * mask).sum() / (mask.sum() * each.shape[-1]).clamp(min=1.0)
    return loss, logits


# ---------------------------------------------------------------- decoding


HAZARD_SCALES = {name: 1.0 for name in HAZARDS}
"""Each hazard's odds multiplier in the draws, 1: as predicted; a
checkpoint's own (``hazard_scales``, fitted on validation) replace them."""

PUSH_GRID = stick_class_grid()[1:]
"""float ``[PUSH_CLASSES, STICK_BINS, STICK_BINS]``: the pair of bins each
direction class decodes into."""


def state_probability(on: np.ndarray, off: np.ndarray, held: np.ndarray) -> np.ndarray:
    """The probability a held-state draw at threshold 0.5 and odds 1 turns
    into the given hazards: ``on`` while released, ``1 - off`` while held."""
    return np.where(held, 1 - off, on)


class EventDecoder:
    """An event policy's actions frame by frame, for ``streams`` parallel
    streams (seeds or videos), as live play decodes them: ZR and the
    movement from the hazards through the held-state draws (see the module
    docs), the stick's direction from the direction head, then its moving
    average (:class:`~agentzero.policy.actions.StickSmoother`)."""

    def __init__(
        self,
        streams: int,
        scales: dict[str, float] | None = None,
        temperature: float = 1.0,
        seed: int | None = None,
        smooth: bool = True,
        rng: np.random.Generator | None = None,
    ):
        scales = scales or HAZARD_SCALES
        rng = np.random.default_rng(seed) if rng is None else rng
        self.zr = ButtonSampler(
            np.full(streams, 0.5),
            np.full(streams, scales["zr_on"]),
            np.full(streams, scales["zr_off"]),
            temperature,
            SAMPLE_MIN_HOLD,
            rng,
        )
        self.sticks = [
            StickSampler(
                0.5,
                scales["move_on"],
                scales["move_off"],
                temperature,
                STICK_MIN_HOLD,
                rng=rng,
            )
            for _ in range(streams)
        ]
        self.smoothers = [
            StickSmoother() if smooth else StickSmoother(0) for _ in range(streams)
        ]
        self.streams = streams
        self.rest = stick_rest()
        self.reset()

    def reset(
        self, zr: np.ndarray | None = None, move: np.ndarray | None = None
    ) -> None:
        """Released and at rest (or the given states, bool ``[streams]``,
        as if just entered), as at the start of play."""
        self.zr.reset()
        for s in self.sticks:
            s.reset()
        for s in self.smoothers:
            s.reset()
        if zr is not None:
            self.zr.pressed[:] = zr
            self.zr.held[:] = np.where(zr, SAMPLE_MIN_HOLD, 0)
        self.stick = np.tile(self.rest, (self.streams, 1)).astype(np.float32)
        self.raw = self.stick.copy()
        if move is not None:
            for k in np.flatnonzero(move):
                self.sticks[k].held.pressed[0] = True
                self.sticks[k].held.held[0] = STICK_MIN_HOLD
        self.zr_time = np.ones(self.streams, np.int64)
        self.move_time = np.ones(self.streams, np.int64)

    @property
    def moving(self) -> np.ndarray:
        return np.array([s.held.pressed[0] for s in self.sticks])

    def features(self) -> np.ndarray:
        """float32 ``[streams, len(ACTION_FEATURES)]``: the own actions of
        the last decoded frame, as the policy reads them next (the stick as
        drawn, before its moving average, as the labels it learnt from)."""
        offset = self.raw.astype(np.float64) - self.rest
        length = np.hypot(*offset.T)
        moving = self.moving & (length > 0)
        unit = offset / np.maximum(length, 1e-6)[:, None]
        return np.stack(
            [
                self.zr.pressed,
                self.moving,
                np.where(moving, unit[:, 0], 0),
                np.where(moving, unit[:, 1], 0),
                np.where(moving, length / STICK.scale, 0),
                duration_feature(self.zr_time),
                duration_feature(self.move_time),
            ],
            1,
        ).astype(np.float32)

    def step(
        self, hazards: np.ndarray, direction: np.ndarray, frames: int = 1
    ) -> tuple[np.ndarray, np.ndarray]:
        """One frame of every stream from its heads' probabilities:
        ``hazards`` ``[streams, 4]`` (:data:`HAZARDS`, sigmoids),
        ``direction`` ``[streams, PUSH_CLASSES]`` (softmax). Returns ZR held
        (bool ``[streams]``) and the left stick (float32 ``[streams, 2]``,
        raw, smoothed)."""
        was_zr, was_move = self.zr.pressed.copy(), self.moving
        zr = self.zr.step(
            state_probability(hazards[:, 0], hazards[:, 1], self.zr.pressed), frames
        )
        sticks = np.empty((self.streams, 2), np.float32)
        pairs = np.einsum("bc,cxy->bxy", direction, PUSH_GRID)
        p = state_probability(hazards[:, 2], hazards[:, 3], self.moving)
        for k, sampler in enumerate(self.sticks):
            joint = p[k] * pairs[k]
            joint[STICK_REST_BINS] = 1 - p[k]
            raw = sampler.step(joint, frames)
            self.raw[k] = raw
            sticks[k] = self.smoothers[k].step(np.r_[raw, 0.0, 0.0])[:2]
        self.stick = sticks
        moving = self.moving
        self.zr_time = np.where(zr == was_zr, self.zr_time + frames, 1)
        self.move_time = np.where(moving == was_move, self.move_time + frames, 1)
        return zr, sticks


# ------------------------------------------------------------------ stream


class EventStream:
    """An event policy run frame by frame with each layer's kept keys and
    values (as :class:`~agentzero.policy.model.Stream` runs a rotary
    policy), for ``batch`` streams at once; the caller gives each frame's
    token and inputs (offline from the caches, live from the frames)."""

    def __init__(self, model: EventPolicy, batch: int = 1):
        self.model = model
        c = model.config
        self.caches = [KeyValues(c.context) for _ in range(c.layers)]
        self.position = 0
        self.batch = batch
        self.window: dict[str, torch.Tensor] | None = None
        """A window policy's newest ``context`` frames (``tokens`` and each
        input, ``[B, context, ...]``, the newest last), read again at every
        step."""
        self.seen = 0

    @torch.no_grad()
    def step(
        self, token: torch.Tensor, inputs: dict, every_head: bool = True
    ) -> dict[str, torch.Tensor]:
        """``token`` ``[B, d_model]`` and each input ``[B, ...]`` -> the
        heads' logits ``[B, ...]`` for the target ``lead`` frames later
        (``every_head`` False: the hazards and the direction alone)."""
        if self.model.config.window:  # the whole newest window, both ways
            newest = {"tokens": token} | inputs
            size = self.model.config.context
            if self.window is None:
                self.window = {
                    k: v.new_zeros(v.shape[0], size, *v.shape[1:])
                    for k, v in newest.items()
                }
            for k, v in newest.items():  # one frame along, the newest last
                kept = self.window[k]
                kept[:, :-1] = kept[:, 1:].clone()
                kept[:, -1] = v
            self.seen = min(self.seen + 1, size)
            part = {k: v[:, -self.seen :] for k, v in self.window.items()}
            states = self.model.event_states(part.pop("tokens"), part)[:, -1]
            return self.model.direct_outputs(states)
        x = self.model.fuse(token[:, None], {k: v[:, None] for k, v in inputs.items()})
        if self.model.in_proj is not None:
            x = self.model.in_proj(x)
        position = torch.tensor([self.position], device=x.device)
        self.position += 1
        states = self.model.transformer(x, position, self.caches)[:, 0]
        if self.model.experts is not None and "weapon" in inputs:
            states = self.model.route(states, inputs["weapon"])
        if not every_head and self.model.hazard_head is not None:
            return {
                "hazards": self.model.hazard_head(states),
                "direction": self.model.direction_head(states),
            }
        grid = inputs.get("spatial")
        outputs = self.model.read(
            states[:, None], grid=None if grid is None else grid[:, None]
        )
        return {k: v[:, 0] for k, v in outputs.items()}


class EventLive:
    """An event policy on live frames, as :class:`~agentzero.policy.model.Stream`
    runs a policy: each frame's token from the frozen per-frame parts (with
    the :data:`~agentzero.policy.model.HISTORY` frames before it), the state
    encoder on every :data:`~agentzero.policy.objects.EVERY`-th frame,
    counted from the stream's first (its state and slots read until the
    next, as training read the store's frames), and the own actions the
    decoder gives (:meth:`EventDecoder.features`)."""

    indexed = True
    """:meth:`step` takes each frame's number in its source (``index``)."""

    def __init__(self, model: EventPolicy):
        from agentzero.policy.commit import Committer
        from agentzero.policy.objects import EVERY, Encoder, GroupTable

        self.committer = Committer()
        """A window policy's committed plans (:mod:`agentzero.policy.commit`)."""
        self.model = model
        self.device = next(model.parameters()).device
        self.frames: deque[torch.Tensor] = deque(maxlen=HISTORY)
        self.stream = EventStream(model)
        self.every = EVERY
        self.seen = 0
        self.inputs: dict[str, torch.Tensor] = {}
        self.weapon = -1
        """The weapon class in hand (an index into the config's ``experts``,
        -1 unknown: the shared trunk alone), for a policy with experts."""
        self.encoder = None
        c = model.config
        if c.state or c.slots or c.signals or c.spatial:
            table = GroupTable(c.group_names, np.array(c.group_table, np.float32))
            names = tuple(c.signal_names) if c.signals else ()
            self.encoder = Encoder(Path(c.encoder), table, self.device, names)
            if c.spatial:  # the grid from the same patches, through its PCA
                self.encoder.spatial = model.spatial_net
                self.encoder.spatial_grid = tuple(c.spatial_grid)

    @property
    def mode(self):
        """How a window policy's plans are committed to
        (:class:`~agentzero.policy.commit.Mode`)."""
        return self.committer.mode

    @mode.setter
    def mode(self, mode) -> None:
        self.committer.mode = mode

    @torch.no_grad()
    def step(
        self,
        frame: torch.Tensor,
        actions: np.ndarray | None = None,
        index: int | None = None,
    ) -> dict[str, torch.Tensor]:
        """uint8 ``[3, H, W]`` on the model's device and the own actions of
        the last decoded frame (``[len(ACTION_FEATURES)]``) -> the heads'
        logits shaped ``[1, 1, ...]``, as :meth:`Stream.step`'s; a window
        policy's plans committed to (``index``: the frame's number in its
        source)."""
        history = len(self.frames)
        clip = torch.stack([*self.frames, frame])[None]
        token = self.model.tokens(clip, history)[:, 0]
        self.frames.append(frame)
        if self.encoder is not None and self.seen % self.every == 0:
            small = F.interpolate(
                frame[None].float(), ENCODER_INPUT, mode="bilinear", antialias=True
            )
            self.inputs = self.encoder.live(small[0].round().clamp(0, 255).byte())
        self.seen += 1
        inputs = dict(self.inputs)
        if self.model.action_proj is not None:
            if actions is None:
                actions = np.zeros(len(ACTION_FEATURES), np.float32)
            inputs["actions"] = torch.from_numpy(np.asarray(actions, np.float32)).to(
                self.device
            )[None]
        if self.model.experts is not None or self.model.weapon_embed is not None:
            inputs["weapon"] = torch.tensor([self.weapon], device=self.device)
        outputs = self.stream.step(token, inputs)
        if "plans" in outputs:
            outputs = self.committer(outputs, index)
        return {k: v[:, None] for k, v in outputs.items()}


ENCODER_INPUT = (252, 448)
"""The state encoder's frame size (:data:`agentzero.state.signals.FRAME`)."""


def to_config_dict(config: EventConfig) -> dict:
    """A config as a checkpoint keeps it."""
    return asdict(config)
