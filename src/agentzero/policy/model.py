"""The policy: past frames in, the controller action ``lead`` frames later out.

Causal throughout: the output at frame ``t`` depends on frames ``<= t``
only, so the same network runs live, one frame at a time. It is the IDM's
network (:mod:`agentzero.idm.model`) with three changes:

- **a causal stem**: the IDM's first convolution looks at frames ``t - 2``
  to ``t + 2``; here the same 5 taps look at ``t - 4`` to ``t``
  (:class:`CausalFrameEncoder`). Each frame also takes its difference from
  the one before, so a frame's features need the 5 frames before it
  (:data:`HISTORY`). Loaded from an IDM checkpoint, the stem's weights are
  the same, only shifted: a frame's features are what the IDM computed
  two frames earlier.
- **a causal transformer**: every frame attends to itself and earlier
  frames of the window only (a triangular mask), so each position learns
  to predict with the context it has, from 1 frame to :data:`CONTEXT`.
- **the targets** are the actions ``lead`` frames after each frame (see
  :mod:`agentzero.policy.actions`), not the frame's own; the heads, the
  loss and the decoding are the IDM's.

The per-frame parts (ResNet trunk, grid pooling, cell motion) are unchanged,
so an IDM checkpoint initialises everything (:func:`init_from_idm`).

Shapes for a batch of ``B`` windows of ``T`` frames after ``h`` frames of
history::

    frames       [B, h + T, 3, 360, 640] uint8
    stem         causal Conv3d 5x7x7            -> [B*T, 64, 180, 320]
    ResNet-18    stages 1-4, grid pool, project -> [B, T, D_MODEL]
    (+ flow)     cell motion since the previous frame
    transformer  4 causal pre-norm layers       -> [B, T, D_MODEL]
    heads        the IDM's                      -> logits per frame

Live (:class:`Stream`), each new frame goes through the per-frame parts once
with the 5 frames before it, its token joins the last ``CONTEXT - 1``
tokens, and the transformer runs over those; the newest position's logits
are the action to send.
"""

from collections import deque
from dataclasses import asdict, dataclass

import numpy as np
import torch
from torch import nn
from torch.utils.checkpoint import checkpoint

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
    CHUNK_FRAMES,
    DIFF_SCALE,
    STEM_TIME,
    FlowEncoder,
    FrameEncoder,
)
from agentzero.policy.actions import LEAD_FRAMES, ButtonLatch

CONTEXT = 64
"""Frames the transformer sees at once (about 2.1 s at 30 fps), as the IDM."""

HISTORY = STEM_TIME
"""Frames before the first output frame that the per-frame parts need: 4
for the stem's taps and 1 for the first of those frames' difference."""

D_MODEL = 512
LAYERS = 4
HEADS = 8
MLP_RATIO = 4
DROPOUT = 0.2
"""Dropout in the transformer (the IDM's v2 recipe)."""

TOKEN_DROPOUT = 0.1
"""Dropout on each frame's token before the transformer (v2 recipe)."""


@dataclass
class PolicyConfig:
    """Sizes of a :class:`Policy`; saved in checkpoints to rebuild it."""

    context: int = CONTEXT
    d_model: int = D_MODEL
    layers: int = LAYERS
    heads: int = HEADS
    mlp_ratio: int = MLP_RATIO
    dropout: float = DROPOUT
    token_dropout: float = TOKEN_DROPOUT
    height: int = HEIGHT
    width: int = WIDTH
    motion: bool = True
    """Frame differences into the stem (as the IDM v1 on)."""
    pool: str = "grid"
    flow: bool = True
    """Each frame's cell motion since the previous frame."""
    turn: bool = True
    """Camera turn heads."""
    lead: int = LEAD_FRAMES
    """Frames between the last frame seen and the predicted action; fixed at
    training time and read back by ``agentzero-play``."""
    hidden: int = 0
    """The transformer's width, 0 for the tokens' (``d_model``, the IDM's);
    a wider transformer reads the tokens through a linear projection
    (``in_proj``)."""
    scene: int = 0
    """Numbers a frame of scene features (:mod:`agentzero.policy.scene`)
    added to each token through ``scene_proj``, 0 for none."""

    def to_dict(self) -> dict:
        return asdict(self)


class CausalFrameEncoder(FrameEncoder):
    """The IDM's :class:`~agentzero.idm.model.FrameEncoder` with a stem that
    only looks back: its ``STEM_TIME`` taps cover the frame and the 4
    before it (no padding in time; :meth:`forward` takes the history)."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.stem.padding = (0, *self.stem.padding[1:])

    def forward(self, frames: torch.Tensor, history: int = 0) -> torch.Tensor:
        """uint8 ``[B, history + T, 3, H, W]`` -> ``[B, T, out_dim]``, one
        vector per frame after the first ``history``.

        Fewer than :data:`HISTORY` history frames are made up by repeating
        the first frame (a still start, as the IDM treats a clip's first
        frame); more are dropped.
        """
        frames = pad_history(frames, history)
        b, t = frames.shape[0], frames.shape[1] - HISTORY
        x = frames.permute(0, 2, 1, 3, 4).float().div_(255)  # [B, 3, H+T, h, w]
        normed = (x - self.mean) / self.std
        if self.motion:  # each frame minus the previous one
            diff = torch.zeros_like(x)
            diff[:, :, 1:] = (x[:, :, 1:] - x[:, :, :-1]) * DIFF_SCALE
            normed = torch.cat([normed, diff], 1)
        # The first history frame only served the second one's difference
        x = normed[:, :, 1:].contiguous(memory_format=torch.channels_last_3d)
        x = self.stem(x)  # [B, 64, T, h/2, w/2]
        x = x.transpose(1, 2).flatten(0, 1)
        x = x.contiguous(memory_format=torch.channels_last)
        recompute = self.checkpointing and self.training
        pooled = [
            checkpoint(self.trunk, chunk, use_reentrant=False)
            if recompute
            else self.trunk(chunk)
            for chunk in x.split(CHUNK_FRAMES)
        ]
        return self.project(torch.cat(pooled)).view(b, t, -1)


def pad_history(frames: torch.Tensor, history: int) -> torch.Tensor:
    """``[B, history + T, ...]`` -> ``[B, HISTORY + T, ...]``: the first
    frame repeated in front when ``history`` is short, the oldest frames
    dropped when it is long."""
    if history < HISTORY:
        first = frames[:, :1].expand(-1, HISTORY - history, *frames.shape[2:])
        return torch.cat([first, frames], 1)
    return frames[:, history - HISTORY :]


class Policy(nn.Module):
    """The policy network (see the module docs)."""

    def __init__(self, config: PolicyConfig | None = None, pretrained: bool = True):
        """
        Args:
            config: sizes, default :class:`PolicyConfig`'s.
            pretrained: start the frame encoder from ImageNet weights (an
                IDM checkpoint, :func:`init_from_idm`, replaces them anyway).
        """
        super().__init__()
        config = config or PolicyConfig()
        self.config = c = config
        self.encoder = CausalFrameEncoder(
            c.d_model, c.height, c.width, pretrained, c.motion, c.pool
        )
        self.flow = FlowEncoder(c.height, c.width, c.d_model) if c.flow else None
        self.token_dropout = nn.Dropout(c.token_dropout)
        width = c.hidden or c.d_model
        self.in_proj = nn.Linear(c.d_model, width) if width != c.d_model else None
        self.scene_proj = None
        if c.scene:
            # Starts at zero: the policy as without the scene
            self.scene_proj = nn.Sequential(
                nn.LayerNorm(c.scene), nn.Linear(c.scene, c.d_model)
            )
            nn.init.zeros_(self.scene_proj[1].weight)
            nn.init.zeros_(self.scene_proj[1].bias)
        # Learned positions within the window: live, the newest frame always
        # sits at the last position once the window is full
        self.position = nn.Parameter(torch.randn(1, c.context, width) * 0.02)
        layer = nn.TransformerEncoderLayer(
            width,
            c.heads,
            c.mlp_ratio * width,
            c.dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.transformer = nn.TransformerEncoder(
            layer, c.layers, norm=nn.LayerNorm(width), enable_nested_tensor=False
        )
        self.heads = nn.ModuleDict(
            {"buttons": nn.Linear(width, len(BUTTON_NAMES))}
            | {name: nn.Linear(width, STICK_BINS) for name in STICK_NAMES}
            | {name: nn.Linear(width, GYRO_BINS) for name in GYRO_NAMES}
            | (
                {name: nn.Linear(width, TURN_BINS) for name in TURN_NAMES}
                if c.turn
                else {}
            )
        )
        self.register_buffer(
            "button_thresholds", torch.full((len(BUTTON_NAMES),), BUTTON_THRESHOLD)
        )
        """Probability above which each button is pressed (tuned after
        training, as the IDM's)."""
        self.register_buffer(
            "button_release", torch.full((len(BUTTON_NAMES),), torch.nan)
        )
        """Probability below which a pressed button is let go, NaN for its
        press threshold (no hysteresis); with :attr:`button_hold`, the latch
        of :class:`~agentzero.policy.actions.ButtonLatch`, tuned by
        ``agentzero-policy-eval --tune-latch``."""
        self.register_buffer(
            "button_hold", torch.ones(len(BUTTON_NAMES), dtype=torch.long)
        )
        """Fewest frames a press lasts."""
        self.register_buffer("gyro_bias", torch.zeros(len(GYRO_NAMES)))
        """The controller's gyro reading at rest, added back when decoding."""
        self.register_buffer("turn_coef", torch.full((3,), torch.nan))
        """The camera turn fit (``a``, ``b``, ``c``) of the training sessions'
        game settings, which turns the predicted camera turn into gyro when
        playing (:func:`agentzero.policy.actions.camera_as_gyro`); NaN when
        unknown."""

    def tokens(self, frames: torch.Tensor, history: int = 0) -> torch.Tensor:
        """The per-frame parts: uint8 ``[B, history + T, 3, H, W]`` ->
        ``[B, T, d_model]`` (video features plus cell motion)."""
        x = self.encoder(frames, history)
        if self.flow is not None:
            # Motion of each output frame since the frame before it
            t = x.shape[1]
            x = x + self.flow(pad_history(frames, history)[:, -t - 1 :])[:, 1:]
        return x

    def states(
        self, tokens: torch.Tensor, scene: torch.Tensor | None = None
    ) -> torch.Tensor:
        """The causal transformer over ``[B, T, d_model]`` tokens, ``T`` at
        most ``context``, and with ``scene_proj`` each frame's ``[B, T,
        scene]`` scene features: the ``[B, T, hidden]`` states the heads
        read."""
        t = tokens.shape[1]
        if self.scene_proj is not None:
            if scene is None:
                raise ValueError("this policy reads scene features")
            tokens = tokens + self.scene_proj(scene.to(tokens.dtype))
        mask = nn.Transformer.generate_square_subsequent_mask(
            t, device=tokens.device, dtype=tokens.dtype
        )
        x = self.token_dropout(tokens)
        if self.in_proj is not None:
            x = self.in_proj(x)
        x = x + self.position[:, :t]
        return self.transformer(x, mask=mask, is_causal=True)

    def temporal(
        self, tokens: torch.Tensor, scene: torch.Tensor | None = None
    ) -> dict[str, torch.Tensor]:
        """The causal transformer and the heads over ``[B, T, d_model]``
        tokens, ``T`` at most ``context`` (and scene features, see
        :meth:`states`)."""
        return self.read(self.states(tokens, scene))

    def read(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        """The heads' logits from the transformer's states ``x``."""
        heads = self.heads
        outputs = {
            "buttons": heads["buttons"](x),
            "sticks": torch.stack([heads[n](x) for n in STICK_NAMES], -2),
            "gyro": torch.stack([heads[n](x) for n in GYRO_NAMES], -2),
        }
        if self.config.turn:
            outputs["turn"] = torch.stack([heads[n](x) for n in TURN_NAMES], -2)
        return outputs

    def forward(
        self, frames: torch.Tensor, history: int = 0
    ) -> dict[str, torch.Tensor]:
        """Logits of the action ``lead`` frames after each frame.

        Args:
            frames: uint8 ``[B, history + T, 3, H, W]``, ``T`` at most
                ``context``.
            history: leading frames that only give context (see
                :meth:`CausalFrameEncoder.forward`).

        Returns:
            The IDM's outputs (``buttons`` ``[B, T, 22]``, ``sticks``
            ``[B, T, 4, STICK_BINS]``, ``gyro`` ``[B, T, 3, GYRO_BINS]``,
            ``turn`` ``[B, T, 2, TURN_BINS]``); position ``i`` has seen
            frames up to its own only.
        """
        return self.temporal(self.tokens(frames, history))


class Stream:
    """A policy run live, one frame at a time.

    Keeps the last :data:`HISTORY` frames (for the next frame's stem and
    motion) and the last ``context`` tokens; :meth:`step` gives the newest
    frame's logits, the same as :meth:`Policy.forward` on the whole stream
    gives for that frame while the stream is shorter than the context, and
    the same as on the last ``context`` frames after that.
    """

    def __init__(self, model: Policy):
        self.model = model
        self.frames: deque[torch.Tensor] = deque(maxlen=HISTORY)
        self.tokens: deque[torch.Tensor] = deque(maxlen=model.config.context)

    @torch.no_grad()
    def step(self, frame: torch.Tensor) -> dict[str, torch.Tensor]:
        """uint8 ``[3, H, W]`` on the model's device -> logits of the action
        ``lead`` frames later, shaped as :meth:`Policy.forward`'s for one
        window of one frame (``[1, 1, ...]``)."""
        if self.model.scene_proj is not None:
            raise NotImplementedError("live play with scene features")
        history = len(self.frames)
        clip = torch.stack([*self.frames, frame])[None]
        token = self.model.tokens(clip, history)
        self.frames.append(frame)
        self.tokens.append(token[:, 0])
        outputs = self.model.temporal(torch.stack(list(self.tokens), 1))
        return {key: value[:, -1:] for key, value in outputs.items()}


def init_from_idm(model: Policy, idm: dict) -> dict[str, int]:
    """Copy every IDM weight whose name and shape match into ``model``: the
    frame encoder (stem, ResNet, pooling, projection), the flow encoder, the
    transformer (its attention works under a mask as well), the positions
    and the heads (same action space), the button thresholds and the gyro
    bias.

    Args:
        idm: a loaded IDM checkpoint (``torch.load`` of its ``best.pt``).

    Returns:
        How many tensors were ``copied`` and how many of the policy's were
        ``kept`` as initialised.
    """
    state = idm["model"]
    own = model.state_dict()
    matched = {
        key: value
        for key, value in state.items()
        if key in own and own[key].shape == value.shape
    }
    model.load_state_dict(matched, strict=False)
    return {"copied": len(matched), "kept": len(own) - len(matched)}


def load_policy(path, device: str | torch.device = "cpu") -> Policy:
    """Rebuild a trained policy from a checkpoint, in eval mode (one saved
    before the button latch decides each frame alone)."""
    saved = torch.load(path, map_location="cpu", weights_only=False)
    model = Policy(PolicyConfig(**saved["config"]), pretrained=False)
    state = saved["model"]
    state.setdefault("button_release", model.button_release)
    state.setdefault("button_hold", model.button_hold)
    model.load_state_dict(state)
    return model.to(device).eval()


def button_latch(model: Policy) -> ButtonLatch:
    """The latch the policy's buttons go through (see
    :mod:`agentzero.policy.actions`)."""
    press = model.button_thresholds.cpu().numpy()
    release = model.button_release.cpu().numpy()
    release = np.where(np.isnan(release), press, release)
    return ButtonLatch(press, release, model.button_hold.cpu().numpy())
