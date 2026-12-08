"""v2: predict what the next frames will look like, then read the action off
them with the IDM.

v0 to v1 map past frames straight to the action ``lead`` frames later.
v2 splits that in two:

1. **A future predictor** (:class:`FuturePredictor`): from the tokens of the
   frames seen so far (causal, the tokens a v1 policy sees, see
   :func:`agentzero.policy.corpus.policy_tokens`), the IDM's features of
   the frames to come. It needs no controller input, so it learns from any
   Salmon Run video the IDM has encoded.
2. **An action readout** (:class:`Readout`): the IDM's own time model and
   heads (non-causal) over a window of IDM tokens whose newest part is
   predicted, read at the frame whose action the policy sends. The IDM's
   evidence for an action lies in the frames after it, which live play
   has not seen yet; the predictor fills them in.

**The IDM's features.** The IDM's token of frame ``s`` is its frame vector
(the frame encoder over frames ``s - 2`` to ``s + 2``) plus the cell
motion's token (:class:`~agentzero.idm.model.FlowEncoder` of the shift
since frame ``s - 1``). At the newest frame seen, ``t``, the frame vectors
are known up to ``t - 2`` (:data:`LAG` frames behind) and the cell motion
up to ``t``. So the predictor gives, at each position ``t``:

- the frame vectors of frames ``t - 1`` to ``t + horizon``, as residuals
  from the newest known one (``t - 2``; the copy baseline at the start of
  training);
- the cell motion (pixels, as :class:`~agentzero.idm.model.CellMotion`
  measures it) of frames ``t + 1`` to ``t + horizon``, as residuals from
  frame ``t``'s;

and the IDM tokens of the frames to come are those frame vectors plus the
flow encoder's token of the motion, measured for ``t - 1`` and ``t``,
predicted after (:meth:`PredictThenAct.future_tokens`).

**The readout window** holds :data:`~agentzero.idm.model.CLIP_LEN` IDM
tokens, the newest ``ahead + LAG`` of them predicted::

    frames   t+ahead-63 ... t-2 | t-1 ... t+lead ... t+ahead
    tokens   measured           | predicted
    read                                 ^ position 63 - ahead + lead

``ahead`` (the frames predicted past the newest seen that the readout
uses) is at least ``lead``; the action read is the one ``lead`` frames
after the newest frame seen, as the other policies'
(:mod:`agentzero.policy.actions`).

**Live** (:class:`FutureStream`), each new frame goes through the frame
encoder and the cell motion once (the IDM's weights, frozen), the
predictor runs over the last ``context`` tokens, and the readout over the
window; every part is a fixed-size pass, so the time per frame is
constant.

Shapes for ``B`` windows of ``T`` positions (``K`` = ``horizon``)::

    tokens       [B, T, d_model]       policy tokens (frame vector t-2 + motion t)
    predictor    4 causal layers       -> [B, T, d_model]
    frame head   residuals             -> [B, T, LAG + K, d_model]
    motion head  residuals             -> [B, T, K, MOTION]
    readout      the IDM's time model  over [B, 64, d_model] -> logits
"""

from collections import deque
from dataclasses import asdict, dataclass
from pathlib import Path

import torch
from torch import nn

from agentzero.data.controller import BUTTON_NAMES, STICK_NAMES
from agentzero.data.dataset import HEIGHT, WIDTH
from agentzero.idm.actions import (
    BUTTON_THRESHOLD,
    GYRO_BINS,
    GYRO_NAMES,
    STICK_BINS,
    TURN_BINS,
    TURN_NAMES,
)
from agentzero.idm.model import (
    CLIP_LEN,
    FLOW_GRID,
    IDM,
    FlowEncoder,
    IDMConfig,
)
from agentzero.policy.actions import LEAD_FRAMES
from agentzero.policy.model import (
    HISTORY,
    CausalFrameEncoder,
    Policy,
    Stream,
    load_policy,
    pad_history,
)

LAG = 2
"""Frames between the newest frame seen and the newest IDM frame vector
known: the IDM's stem looks 2 frames ahead
(:data:`agentzero.policy.corpus.STEM_SHIFT`)."""

HORIZON = 12
"""Frames after the newest one seen whose features the predictor gives
(400 ms at 30 fps)."""

AHEAD = 8
"""Frames past the newest one seen that the readout's window reaches
(v2's choice, measured in ``doc/agentzero-whiteboard.html``)."""

MOTION = 2 * FLOW_GRID[0] * FLOW_GRID[1]
"""Numbers per frame of the cell motion (a shift per cell)."""

MOTION_SCALE = 5.0
"""The flow encoder's input scale (pixels are divided by it)."""

READ_WINDOW = CLIP_LEN
"""IDM tokens in the readout's window."""


@dataclass
class FutureConfig:
    """Sizes of a :class:`PredictThenAct`; saved in checkpoints to rebuild it."""

    context: int = 64
    """Tokens the predictor sees at once."""
    d_model: int = 512
    layers: int = 4
    heads: int = 8
    mlp_ratio: int = 4
    dropout: float = 0.2
    token_dropout: float = 0.1
    horizon: int = HORIZON
    ahead: int = AHEAD
    lead: int = LEAD_FRAMES
    height: int = HEIGHT
    width: int = WIDTH
    motion: bool = True
    """The IDM's frame differences into the stem."""
    pool: str = "grid"
    turn: bool = True
    """Camera turn heads (the IDM's)."""

    def to_dict(self) -> dict:
        return asdict(self)

    def idm_config(self) -> IDMConfig:
        """The IDM sizes the frame encoder and readout were made with."""
        return IDMConfig(
            d_model=self.d_model,
            layers=self.layers,
            heads=self.heads,
            mlp_ratio=self.mlp_ratio,
            height=self.height,
            width=self.width,
            motion=self.motion,
            pool=self.pool,
            turn=self.turn,
        )


def encoder_layers(d_model: int, layers: int, heads: int, mlp_ratio: int, dropout):
    """A pre-norm transformer as the IDM's and the policy's (same names, so
    their weights load)."""
    layer = nn.TransformerEncoderLayer(
        d_model,
        heads,
        mlp_ratio * d_model,
        dropout,
        activation="gelu",
        batch_first=True,
        norm_first=True,
    )
    return nn.TransformerEncoder(
        layer, layers, norm=nn.LayerNorm(d_model), enable_nested_tensor=False
    )


class FuturePredictor(nn.Module):
    """Causal transformer from policy tokens to the next frames' IDM
    features (see the module docs)."""

    def __init__(self, config: FutureConfig):
        super().__init__()
        c = self.config = config
        self.token_dropout = nn.Dropout(c.token_dropout)
        self.position = nn.Parameter(torch.randn(1, c.context, c.d_model) * 0.02)
        self.transformer = encoder_layers(
            c.d_model, c.layers, c.heads, c.mlp_ratio, c.dropout
        )
        self.frame_head = nn.Linear(c.d_model, (LAG + c.horizon) * c.d_model)
        self.motion_head = nn.Linear(c.d_model, c.horizon * MOTION)
        for head in (self.frame_head, self.motion_head):
            nn.init.zeros_(head.weight)
            nn.init.zeros_(head.bias)
        self.register_buffer("feature_mean", torch.zeros(c.d_model))
        """Mean IDM token of the training frames."""
        self.register_buffer("feature_std", torch.ones(c.d_model))
        """Spread of each dimension of the IDM tokens over the training
        frames: the loss's unit."""

    def forward(
        self, tokens: torch.Tensor, last_frame: torch.Tensor, last_motion: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Predict at every position.

        Args:
            tokens: ``[B, T, d_model]`` policy tokens, ``T`` at most
                ``context``; position ``i`` sees positions ``<= i``.
            last_frame: ``[B, T, d_model]`` each position's newest known
                frame vector (frame ``t - LAG``).
            last_motion: ``[B, T, MOTION]`` each position's own cell motion
                (frame ``t``).

        Returns:
            Frame vectors ``[B, T, LAG + horizon, d_model]`` of frames
            ``t - 1`` to ``t + horizon`` and cell motion ``[B, T, horizon,
            MOTION]`` of frames ``t + 1`` to ``t + horizon``.
        """
        b, t, d = tokens.shape
        mask = nn.Transformer.generate_square_subsequent_mask(
            t, device=tokens.device, dtype=tokens.dtype
        )
        x = self.token_dropout(tokens) + self.position[:, :t]
        x = self.transformer(x, mask=mask, is_causal=True)
        k = self.config.horizon
        frames = last_frame[:, :, None] + self.frame_head(x).view(b, t, LAG + k, d)
        motion = last_motion[:, :, None] + self.motion_head(x).view(b, t, k, MOTION)
        return frames, motion


class Readout(nn.Module):
    """The IDM's time model and heads (:meth:`agentzero.idm.model.IDM.temporal`,
    bidirectional) with the IDM's parameter names, so an IDM checkpoint
    loads into it."""

    def __init__(self, config: IDMConfig):
        super().__init__()
        c = self.config = config
        self.token_dropout = nn.Dropout(c.token_dropout)
        self.position = nn.Parameter(torch.randn(1, c.clip_len, c.d_model) * 0.02)
        self.transformer = encoder_layers(
            c.d_model, c.layers, c.heads, c.mlp_ratio, c.dropout
        )
        self.heads = nn.ModuleDict(
            {"buttons": nn.Linear(c.d_model, len(BUTTON_NAMES))}
            | {name: nn.Linear(c.d_model, STICK_BINS) for name in STICK_NAMES}
            | {name: nn.Linear(c.d_model, GYRO_BINS) for name in GYRO_NAMES}
            | (
                {name: nn.Linear(c.d_model, TURN_BINS) for name in TURN_NAMES}
                if c.turn
                else {}
            )
        )

    temporal = IDM.temporal


def read_position(ahead: int, lead: int, window: int = READ_WINDOW) -> int:
    """Position of the action read in a readout window of ``window`` tokens
    whose newest is ``ahead`` frames after the newest frame seen."""
    if ahead < lead:
        raise ValueError(f"the window must reach the action: ahead {ahead} < {lead}")
    return window - 1 - (ahead - lead)


class PredictThenAct(nn.Module):
    """The v2 policy: the IDM's per-frame parts (frozen), the
    :class:`FuturePredictor` and the :class:`Readout`, with the button latch,
    gyro bias and camera turn fit of the other policies
    (:class:`~agentzero.policy.model.Policy`), so
    :func:`~agentzero.policy.model.button_latch` and ``agentzero-play``
    treat it alike."""

    def __init__(self, config: FutureConfig | None = None, pretrained: bool = False):
        super().__init__()
        c = self.config = config or FutureConfig()
        self.encoder = CausalFrameEncoder(
            c.d_model, c.height, c.width, pretrained, c.motion, c.pool
        )
        self.flow = FlowEncoder(c.height, c.width, c.d_model)
        self.predictor = FuturePredictor(c)
        self.readout = Readout(c.idm_config())
        for part in (self.encoder, self.flow):
            part.requires_grad_(False)
        n = len(BUTTON_NAMES)
        self.register_buffer("button_thresholds", torch.full((n,), BUTTON_THRESHOLD))
        self.register_buffer("button_release", torch.full((n,), torch.nan))
        self.register_buffer("button_hold", torch.ones(n, dtype=torch.long))
        self.register_buffer("gyro_bias", torch.zeros(len(GYRO_NAMES)))
        self.register_buffer("turn_coef", torch.full((3,), torch.nan))

    def train(self, mode: bool = True):
        super().train(mode)
        # The IDM's parts stay as they were trained
        self.encoder.eval()
        self.flow.eval()
        return self

    def flow_tokens(self, motion: torch.Tensor) -> torch.Tensor:
        """Cell motion ``[..., MOTION]`` (pixels) -> the flow encoder's
        tokens ``[..., d_model]``."""
        return self.flow.mlp(motion / MOTION_SCALE)

    def future_tokens(
        self,
        frames: torch.Tensor,
        motion: torch.Tensor,
        known_motion: torch.Tensor,
        ahead: int | None = None,
    ) -> torch.Tensor:
        """IDM tokens of frames ``t - 1`` to ``t + ahead`` from the
        predictor's outputs at one position.

        Args:
            frames: ``[..., LAG + horizon, d_model]`` predicted frame vectors.
            motion: ``[..., horizon, MOTION]`` predicted cell motion.
            known_motion: ``[..., LAG, MOTION]``, the measured cell motion of
                frames ``t - 1`` and ``t``.
            ahead: frames after ``t`` to keep (default the config's).
        """
        ahead = self.config.ahead if ahead is None else ahead
        shift = torch.cat([known_motion, motion[..., :ahead, :]], -2)
        return frames[..., : LAG + ahead, :] + self.flow_tokens(shift)

    def act(
        self, measured: torch.Tensor, future: torch.Tensor, ahead: int | None = None
    ) -> dict[str, torch.Tensor]:
        """The readout over ``[B, n, d_model]`` measured IDM tokens (frames up
        to ``t - LAG``) followed by ``[B, LAG + ahead, d_model]`` predicted
        ones; returns the logits of the action ``lead`` frames after ``t``,
        shaped ``[B, 1, ...]``."""
        ahead = self.config.ahead if ahead is None else ahead
        window = torch.cat([measured, future], 1)
        read = read_position(ahead, self.config.lead, window.shape[1])
        outputs = self.readout.temporal(window)
        return {key: value[:, read : read + 1] for key, value in outputs.items()}


class FutureStream:
    """:class:`PredictThenAct` run live, one frame at a time, as
    :class:`~agentzero.policy.model.Stream` runs a v1 policy: keeps the last
    :data:`~agentzero.policy.model.HISTORY` frames, the last ``context``
    policy tokens and the frame vectors and cell motion the readout's
    window needs. :meth:`step` gives the logits of the action ``lead``
    frames after the newest frame, shaped ``[1, 1, ...]``; with
    ``keep_future`` it also keeps the predicted IDM tokens in
    :attr:`future` (for a preview)."""

    def __init__(self, model: PredictThenAct, keep_future: bool = False):
        self.model = model
        c = model.config
        self.frames: deque[torch.Tensor] = deque(maxlen=HISTORY)
        self.tokens: deque[torch.Tensor] = deque(maxlen=c.context)
        self.last_frame: deque[torch.Tensor] = deque(maxlen=c.context)
        self.motion: deque[torch.Tensor] = deque(maxlen=c.context)
        self.measured: deque[torch.Tensor] = deque(maxlen=READ_WINDOW - LAG - c.ahead)
        self.keep_future = keep_future
        self.future: torch.Tensor | None = None

    @torch.no_grad()
    def step(self, frame: torch.Tensor) -> dict[str, torch.Tensor]:
        """uint8 ``[3, H, W]`` on the model's device -> the action's logits."""
        m = self.model
        history = len(self.frames)
        clip = torch.stack([*self.frames, frame])[None]
        vector = m.encoder(clip, history)[:, 0]  # the IDM's frame vector at t - 2
        pair = pad_history(clip, history)[:, -2:]
        motion = m.flow.motion(pair)[:, 1]  # [1, MOTION], shift since t - 1
        self.frames.append(frame)
        self.tokens.append(vector + m.flow_tokens(motion))
        self.last_frame.append(vector)
        self.motion.append(motion)
        if len(self.motion) > LAG:
            # Frame t - 2's IDM token: its vector and its own motion
            self.measured.append(vector + m.flow_tokens(self.motion[-1 - LAG]))
        frames, predicted = m.predictor(
            torch.stack(list(self.tokens), 1),
            torch.stack(list(self.last_frame), 1),
            torch.stack(list(self.motion), 1),
        )
        frames, predicted = frames[:, -1], predicted[:, -1]  # the newest position
        known = torch.stack(
            [self.motion[-2] if len(self.motion) > 1 else motion, motion], 1
        )
        future = m.future_tokens(frames, predicted, known)
        if self.keep_future:
            self.future = future
        measured = (
            torch.stack(list(self.measured), 1)
            if self.measured
            else future.new_zeros(1, 0, future.shape[-1])
        )
        return m.act(measured, future)


def init_from_idm(model: PredictThenAct, idm: dict) -> dict[str, int]:
    """Start a v2 policy from a loaded IDM checkpoint: its frame encoder and
    flow encoder (the causal stem shifted as the policy's), its time model
    and heads as the readout and as the predictor's transformer, and its
    button thresholds and gyro bias. Returns how many tensors were
    ``copied``."""
    state = idm["model"]
    own = model.state_dict()
    matched = {}
    for key, value in state.items():
        for name in (key, f"readout.{key}", f"predictor.{key}"):
            if name in own and own[name].shape == value.shape:
                matched[name] = value
    model.load_state_dict(matched, strict=False)
    return {"copied": len(matched), "kept": len(own) - len(matched)}


def save_v2(path: Path, model: PredictThenAct, **extra) -> None:
    """Write a v2 checkpoint (:func:`load_v2` reads it); ``extra`` (step,
    args, scores) goes along."""
    torch.save(
        {
            "kind": "predict-then-act",
            "model": model.state_dict(),
            "config": model.config.to_dict(),
        }
        | extra,
        path,
    )


def is_v2(saved: dict) -> bool:
    """Whether a loaded checkpoint is a v2 policy's."""
    return saved.get("kind") == "predict-then-act"


def load_v2(path, device: str | torch.device = "cpu") -> PredictThenAct:
    """Rebuild a v2 policy from a checkpoint, in eval mode."""
    saved = torch.load(path, map_location="cpu", weights_only=False)
    model = PredictThenAct(FutureConfig(**saved["config"]))
    model.load_state_dict(saved["model"])
    return model.to(device).eval()


def load_any_policy(path, device: str | torch.device = "cpu"):
    """A v0 to v1 :class:`~agentzero.policy.model.Policy`, a v2
    :class:`PredictThenAct` or an event policy
    (:class:`~agentzero.policy.events.EventPolicy`), whichever the checkpoint
    holds, in eval mode."""
    from agentzero.policy.events import (
        CHECKPOINT_PICKLE,
        is_event_policy,
        load_event_policy,
    )

    saved = torch.load(  # win11's checkpoints too (their WindowsPath arguments)
        path,
        map_location="cpu",
        mmap=True,
        weights_only=False,
        pickle_module=CHECKPOINT_PICKLE,
    )
    if is_event_policy(saved):
        return load_event_policy(path, device)
    return load_v2(path, device) if is_v2(saved) else load_policy(path, device)


def stream_for(model: Policy | PredictThenAct):
    """The live stream that runs ``model`` one frame at a time."""
    from agentzero.policy.events import EventLive, EventPolicy

    if isinstance(model, EventPolicy) and model.frame_encoder is not None:
        from agentzero.policy.pixels import PixelLive

        return PixelLive(model)
    if isinstance(model, EventPolicy):
        return EventLive(model)
    return FutureStream(model) if isinstance(model, PredictThenAct) else Stream(model)
