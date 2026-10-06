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
    STICK_CLASSES,
    STICK_REST_BINS,
    TRAINED_GYRO,
    TURN,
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
from agentzero.policy.spatial import GRID, SpatialNet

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

SLOT_WIDTH = 64
"""Width of a slot's embedding and of the MLP that reads it."""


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
    state_adversary: bool = False
    """An adversary head (``state_adversary_head``) that reads the agent's
    own state at the frame before the target and how long it has lasted
    (:data:`ADVERSARY_TARGETS`) off the transformer's states through a
    reversed gradient, so that they carry less of it (``event_train
    --adversary-weight``; Wen et al. 2020's copycat remedy: the hazard
    heads are chosen by that state, so the states need not hold it); never
    used live."""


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
        self.spatial_net = (
            SpatialNet(c.spatial, tuple(c.spatial_grid), d) if c.spatial else None
        )
        self.state_adversary_head = (
            nn.Linear(width, len(ADVERSARY_TARGETS)) if c.state_adversary else None
        )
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
        ``signals``, ``slot_group``, ``slot_box``, ``shares``, ``spatial``
        and ``actions``, each ``[B, T, ...]``, as the config reads them)."""
        x = tokens.float()
        if self.state_proj is not None:
            x = x + self.state_proj(inputs["state"].float())
        if self.signal_proj is not None:
            x = x + self.signal_proj(inputs["signals"].float())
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
        hidden]``."""
        x = self.token_dropout(self.fuse(tokens, inputs))
        if self.in_proj is not None:
            x = self.in_proj(x)
        return self.transformer(x)

    def read(self, x: torch.Tensor, heads: nn.ModuleDict | None = None) -> dict:
        outputs = super().read(x, heads)
        if heads is None:
            outputs["hazards"] = self.hazard_head(x)
            outputs["direction"] = self.direction_head(x)
            if self.joint_head is not None:
                outputs["joint"] = self.joint_head(x)
        return outputs

    def forward_events(self, tokens: torch.Tensor, inputs: dict) -> dict:
        """The heads' logits for a window (see :meth:`event_states`)."""
        return self.read(self.event_states(tokens, inputs))


def build_event_policy(config: EventConfig, idm: dict | None = None) -> EventPolicy:
    """A new event policy; with an IDM checkpoint, its frame encoder and
    cell motion (the parts that make the tokens, frozen) copied in."""
    model = EventPolicy(config)
    if idm is not None:
        parts = ("encoder.", "flow.")
        state = {k: v for k, v in idm["model"].items() if k.startswith(parts)}
        model.load_state_dict(state, strict=False)
    for part in (model.encoder, model.flow):
        if part is not None:
            part.requires_grad_(False)
    return model


def load_event_policy(path, device: str | torch.device = "cpu") -> EventPolicy:
    """An event policy from its checkpoint, in eval mode, with its fitted
    draws (:func:`save_calibration`) when it has them: ``hazard_scales``
    (else :data:`HAZARD_SCALES`) and ``button_odds``, the other buttons'
    press and release odds (else None: the frame policies' own)."""
    saved = torch.load(path, map_location="cpu", weights_only=False)
    config = dict(saved["config"])
    config["horizons"] = tuple(config.get("horizons", ()))
    config["spatial_grid"] = tuple(config.get("spatial_grid", GRID))
    config["joint"] = tuple(config.get("joint", ()))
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
    saved = torch.load(path, map_location="cpu", weights_only=False)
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
            ``joint`` head's target).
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

    @torch.no_grad()
    def step(
        self, token: torch.Tensor, inputs: dict, every_head: bool = True
    ) -> dict[str, torch.Tensor]:
        """``token`` ``[B, d_model]`` and each input ``[B, ...]`` -> the
        heads' logits ``[B, ...]`` for the target ``lead`` frames later
        (``every_head`` False: the hazards and the direction alone)."""
        x = self.model.fuse(token[:, None], {k: v[:, None] for k, v in inputs.items()})
        if self.model.in_proj is not None:
            x = self.model.in_proj(x)
        position = torch.tensor([self.position], device=x.device)
        self.position += 1
        states = self.model.transformer(x, position, self.caches)[:, 0]
        if not every_head:
            return {
                "hazards": self.model.hazard_head(states),
                "direction": self.model.direction_head(states),
            }
        return {k: v[:, 0] for k, v in self.model.read(states[:, None]).items()}


class EventLive:
    """An event policy on live frames, as :class:`~agentzero.policy.model.Stream`
    runs a policy: each frame's token from the frozen per-frame parts (with
    the :data:`~agentzero.policy.model.HISTORY` frames before it), the state
    encoder on every :data:`~agentzero.policy.objects.EVERY`-th frame,
    counted from the stream's first (its state and slots read until the
    next, as training read the store's frames), and the own actions the
    decoder gives (:meth:`EventDecoder.features`)."""

    def __init__(self, model: EventPolicy):
        from agentzero.policy.objects import EVERY, Encoder, GroupTable

        self.model = model
        self.device = next(model.parameters()).device
        self.frames: deque[torch.Tensor] = deque(maxlen=HISTORY)
        self.stream = EventStream(model)
        self.every = EVERY
        self.seen = 0
        self.inputs: dict[str, torch.Tensor] = {}
        self.encoder = None
        c = model.config
        if c.state or c.slots or c.signals or c.spatial:
            table = GroupTable(c.group_names, np.array(c.group_table, np.float32))
            names = tuple(c.signal_names) if c.signals else ()
            self.encoder = Encoder(Path(c.encoder), table, self.device, names)
            if c.spatial:  # the grid from the same patches, through its PCA
                self.encoder.spatial = model.spatial_net
                self.encoder.spatial_grid = tuple(c.spatial_grid)

    @torch.no_grad()
    def step(
        self, frame: torch.Tensor, actions: np.ndarray | None = None
    ) -> dict[str, torch.Tensor]:
        """uint8 ``[3, H, W]`` on the model's device and the own actions of
        the last decoded frame (``[len(ACTION_FEATURES)]``) -> the heads'
        logits shaped ``[1, 1, ...]``, as :meth:`Stream.step`'s."""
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
        outputs = self.stream.step(token, inputs)
        return {k: v[:, None] for k, v in outputs.items()}


ENCODER_INPUT = (252, 448)
"""The state encoder's frame size (:data:`agentzero.state.signals.FRAME`)."""


def to_config_dict(config: EventConfig) -> dict:
    """A config as a checkpoint keeps it."""
    return asdict(config)
