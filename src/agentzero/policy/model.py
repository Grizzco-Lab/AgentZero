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

import copy
import math
from collections import deque
from dataclasses import asdict, dataclass

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

from agentzero.data.controller import BUTTON_NAMES, STICK_NAMES
from agentzero.data.dataset import HEIGHT, WIDTH
from agentzero.idm.actions import (
    BUTTON_THRESHOLD,
    GYRO_BINS,
    GYRO_NAMES,
    STICK_BINS,
    STICK_CLASSES,
    TURN_BINS,
    TURN_NAMES,
    probabilities,
    stick_class_grid,
)
from agentzero.idm.model import (
    CHUNK_FRAMES,
    DIFF_SCALE,
    STEM_TIME,
    FlowEncoder,
    FrameEncoder,
)
from agentzero.policy.actions import (
    LEAD_FRAMES,
    SAMPLE_TEMPERATURE,
    ButtonLatch,
    ButtonSampler,
    sample_odds,
)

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
    rope: bool = False
    """Rotary (relative) positions in attention instead of learned absolute
    ones (:class:`RotaryTransformer`): live, each layer keeps the keys and
    values of the frames seen (:class:`KeyValues`) instead of running over
    the whole window every frame."""
    edges: bool = False
    """An edge head: each button's press (onset) and release (offset) at the
    target frame, ``edges`` ``[..., 2, 22]`` logits, trained as an extra
    loss (``agentzero-policy-tokens --edge-weight``); play does not read it."""
    mask_token: bool = False
    """A learned token (``mask_token``) that stands in for the frames of
    training's masked spans (``agentzero-policy-tokens --present-dropout``);
    never used live."""
    adversary: bool = False
    """Adversary heads (``adversary``, as the action heads) that read the
    present action (the one the frame seen shows) off the transformer's
    state through a reversed gradient, so the state carries less of it
    (``agentzero-policy-tokens --adversary-weight``, Wen et al. 2020's
    copycat remedy); never used live."""
    horizons: tuple[int, ...] = ()
    """Planning heads: for each horizon ``H`` (frames), a summary of the
    ``H`` frames from the target on (:data:`HORIZON_WIDTH` numbers: each
    button pressed at least once and the share of frames it is held, as
    logits; the mean left stick; the total camera turn), trained beside the
    action (``agentzero-policy-tokens --horizons``); play does not read
    them."""
    cells: int = 0
    """Numbers of the IDM's grid cells read beside each token (its 3 x 5
    cells x 64 channels, 960, the vector its frame encoder projects to the
    frame's vector; :data:`HUD_CELLS`), 0 for none: added to the token
    through ``cell_proj``, which starts at zero, so a policy starts as one
    without them (``agentzero-policy-tokens --cells``)."""
    stick_joint: bool = False
    """The left stick as one categorical, rest or a partial or full push in
    one of 16 directions (:func:`~agentzero.idm.actions.stick_class`,
    :data:`~agentzero.idm.actions.STICK_CLASSES`: the ``stick_joint`` head
    and logits), instead of a head per axis: rest against a push the policy
    spreads over directions is one class against the others, not each
    axis's rest bin against its other bins (``agentzero-policy-tokens
    --stick-joint``); ``sticks``' lx and ly rows are then the log of the
    marginals of the pairs of bins the classes decode into. Not with
    ``chunk``."""
    chunk: int = 1
    """Target frames predicted at each position (action chunking, as ACT):
    the action ``lead`` frames later and the ``chunk - 1`` after it, the
    later ones as ``chunk`` ``[..., chunk - 1, chunk_width]`` logits
    (:func:`split_chunk`). Live, each frame's action averages what was
    predicted for it at the last ``chunk`` frames
    (:func:`~agentzero.policy.actions.temporal_ensemble`)."""

    def to_dict(self) -> dict:
        return asdict(self)


def encoder_layers(
    width: int, heads: int, mlp_ratio: int, dropout: float, layers: int
) -> nn.TransformerEncoder:
    """Pre-norm transformer layers as the IDM's (the same names, so its
    weights load)."""
    layer = nn.TransformerEncoderLayer(
        width,
        heads,
        mlp_ratio * width,
        dropout,
        activation="gelu",
        batch_first=True,
        norm_first=True,
    )
    return nn.TransformerEncoder(
        layer, layers, norm=nn.LayerNorm(width), enable_nested_tensor=False
    )


ROPE_BASE = 10000.0
"""The rotary positions' longest wavelength scale (the usual 10,000)."""


def rotate(x: torch.Tensor, positions: torch.Tensor) -> torch.Tensor:
    """Rotary positions: ``x`` ``[B, H, T, d]`` with each pair of dimensions
    (``i`` and ``i + d / 2``) turned by its frame's position ``positions``
    ``[T]`` times the pair's frequency, so that a query and a key meet by
    the difference of their positions only."""
    half = x.shape[-1] // 2
    freq = ROPE_BASE ** -(torch.arange(half, device=x.device) / half)
    angle = positions.float()[:, None] * freq  # [T, half]
    cos, sin = angle.cos(), angle.sin()
    x1, x2 = x[..., :half].float(), x[..., half:].float()
    return torch.cat([x1 * cos - x2 * sin, x1 * sin + x2 * cos], -1).to(x.dtype)


class KeyValues:
    """One layer's keys and values of the last ``size`` frames, for live
    play (:class:`Stream`): a ring, since attention does not care about
    their order once their positions are rotated in."""

    def __init__(self, size: int):
        self.size = size
        self.keys: torch.Tensor | None = None
        self.values: torch.Tensor | None = None
        self.count = 0

    def add(self, k: torch.Tensor, v: torch.Tensor):
        """Keep the newest frame's ``[B, H, 1, d]`` key and value; returns
        every kept one's."""
        if self.keys is None:
            shape = (*k.shape[:2], self.size, k.shape[-1])
            self.keys, self.values = k.new_zeros(shape), v.new_zeros(shape)
        slot = self.count % self.size
        self.keys[:, :, slot] = k[:, :, 0]
        self.values[:, :, slot] = v[:, :, 0]
        self.count += 1
        kept = min(self.count, self.size)
        return self.keys[:, :, :kept], self.values[:, :, :kept]


class RotaryLayer(nn.Module):
    """A pre-norm transformer layer as the IDM's (GELU, the same dropout)
    whose causal attention takes rotary positions (:func:`rotate`)."""

    def __init__(self, width: int, heads: int, mlp_ratio: int, dropout: float):
        super().__init__()
        self.heads = heads
        self.dropout_p = dropout
        self.norm1 = nn.LayerNorm(width)
        self.qkv = nn.Linear(width, 3 * width)
        self.out = nn.Linear(width, width)
        self.norm2 = nn.LayerNorm(width)
        self.mlp = nn.Sequential(
            nn.Linear(width, mlp_ratio * width),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(mlp_ratio * width, width),
        )
        self.dropout = nn.Dropout(dropout)

    def forward(
        self,
        x: torch.Tensor,
        positions: torch.Tensor,
        cache: KeyValues | None = None,
        span: int = 0,
        causal: bool = True,
        extra: int = 0,
        gate: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """``span`` > 0: each frame attends to the last ``span`` frames only
        (itself included), as live play's kept keys and values; ``causal``
        False: every frame of the window attends to every other (a window
        that is all past, read at once). With ``extra`` (a window's last
        ``extra`` tokens, ev13's reader and prefix tokens) and ``gate``
        (``[heads]``), each token's attention to them is added to its
        attention to the others, times the head's gate (which starts at
        zero: a window reads as without them, then learns to)."""
        b, t, width = x.shape
        qkv = self.qkv(self.norm1(x)).view(b, t, 3, self.heads, width // self.heads)
        q, k, v = qkv.permute(2, 0, 3, 1, 4)
        q, k = rotate(q, positions), rotate(k, positions)
        if cache is None and not causal and extra and gate is not None:
            p = self.dropout_p if self.training else 0.0
            h = t - extra  # the window's own tokens, then the extra ones
            a = F.scaled_dot_product_attention(q, k[:, :, :h], v[:, :, :h], dropout_p=p)
            e = F.scaled_dot_product_attention(q, k[:, :, h:], v[:, :, h:], dropout_p=p)
            a = a + gate.view(1, -1, 1, 1).to(a.dtype) * e
        elif cache is None and not causal:  # the whole window, both ways
            p = self.dropout_p if self.training else 0.0
            a = F.scaled_dot_product_attention(q, k, v, dropout_p=p)
        elif cache is None and span and t > span:  # a band: the last span frames
            p = self.dropout_p if self.training else 0.0
            i = torch.arange(t, device=x.device)
            gap = i[:, None] - i[None, :]
            band = (gap >= 0) & (gap < span)
            a = F.scaled_dot_product_attention(q, k, v, attn_mask=band, dropout_p=p)
        elif cache is None:
            p = self.dropout_p if self.training else 0.0
            a = F.scaled_dot_product_attention(q, k, v, dropout_p=p, is_causal=True)
        else:  # one new frame after the ones kept
            k, v = cache.add(k, v)
            a = F.scaled_dot_product_attention(q, k, v)
        x = x + self.dropout(self.out(a.transpose(1, 2).reshape(b, t, width)))
        return x + self.dropout(self.mlp(self.norm2(x)))


class RotaryTransformer(nn.Module):
    """Causal pre-norm layers with rotary positions (``PolicyConfig.rope``):
    over a window at positions ``0 .. T - 1``, or, with each layer's
    :class:`KeyValues`, one frame at its position in the stream."""

    def __init__(
        self, width: int, heads: int, mlp_ratio: int, dropout: float, layers: int
    ):
        super().__init__()
        self.layers = nn.ModuleList(
            RotaryLayer(width, heads, mlp_ratio, dropout) for _ in range(layers)
        )
        self.norm = nn.LayerNorm(width)
        self.span = 0
        """Frames each frame of a window attends to at most (0: every earlier
        one of the window): a banded policy's context, so that a window
        longer than it reads each frame as live play does."""
        self.causal = True
        """False: attention over the whole window both ways (a window policy,
        whose window is all past and read at once)."""
        self.recompute = False
        """Each layer's activations recomputed in the backward pass while
        training (``pixel_train --recompute-layers``): a layer's memory at a
        time, for about a third more of the transformer's work."""

    def forward(
        self,
        x: torch.Tensor,
        positions: torch.Tensor | None = None,
        caches: list[KeyValues] | None = None,
        extra: int = 0,
        gates: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """``extra`` and ``gates`` (``[layers, heads]``): the window's last
        ``extra`` tokens read through each layer's gates
        (:meth:`RotaryLayer.forward`)."""
        if positions is None:
            positions = torch.arange(x.shape[1], device=x.device)
        again = self.recompute and self.training and torch.is_grad_enabled()
        for i, layer in enumerate(self.layers):
            cache = None if caches is None else caches[i]
            gate = None if gates is None else gates[i]
            if again and cache is None:
                x = checkpoint(
                    layer,
                    x,
                    positions,
                    None,
                    self.span,
                    self.causal,
                    extra,
                    gate,
                    use_reentrant=False,
                )
            else:
                x = layer(x, positions, cache, self.span, self.causal, extra, gate)
        return self.norm(x)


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


HORIZON_WIDTH = 2 * len(BUTTON_NAMES) + 2 + 2
"""Numbers a planning head gives per horizon: 22 "pressed at least once"
logits, 22 "share held" logits, the mean left stick (x, y) and the total
turn (x, y), both scaled (see ``agentzero.policy.tokens.horizon_targets``)."""

CHUNK_PARTS = (
    ("buttons", (len(BUTTON_NAMES),)),
    ("sticks", (len(STICK_NAMES), STICK_BINS)),
    ("gyro", (len(GYRO_NAMES), GYRO_BINS)),
    ("turn", (len(TURN_NAMES), TURN_BINS)),
)
"""The heads' logits in a chunk offset's row, in order (``turn`` only with
turn heads)."""


GRID_CELLS = (3, 5)
"""The IDM's grid (rows, columns) whose cells ``PolicyConfig.cells`` reads."""

HUD_CELLS = {"top": ((0, 0), (0, 1), (0, 4)), "text": ((2, 1), (2, 2), (2, 3))}
"""The grid cells the HUD covers: the wave, timer and eggs (top left) and
the special's gauge (top right); Mr. Grizz's text box (bottom middle)."""


def hud_cell_dims(part: str, channels: int = 64) -> np.ndarray:
    """The numbers of a frame's cells (channel-major, as the IDM's
    ``GridPool`` flattens them) that the HUD part covers."""
    rows, cols = GRID_CELLS
    cells = [r * cols + c for r, c in HUD_CELLS[part]]
    return np.array([ch * rows * cols + k for ch in range(channels) for k in cells])


def chunk_width(turn: bool) -> int:
    """Logits a chunk offset's row holds."""
    return sum(
        math.prod(shape) for name, shape in CHUNK_PARTS if turn or name != "turn"
    )


def split_chunk(chunk: torch.Tensor, turn: bool) -> dict[str, torch.Tensor]:
    """``[..., chunk - 1, chunk_width]`` logits -> the heads' logits of each
    later offset: ``buttons`` ``[..., chunk - 1, 22]``, ``sticks`` ``[...,
    chunk - 1, 4, STICK_BINS]``, ``gyro`` and ``turn`` alike."""
    out, first = {}, 0
    for name, shape in CHUNK_PARTS:
        if name == "turn" and not turn:
            continue
        size = math.prod(shape)
        out[name] = chunk[..., first : first + size].unflatten(-1, shape)
        first += size
    return out


STICK_GRID = torch.from_numpy(stick_class_grid()).float()
"""The pair of bins each joint left stick class decodes into
(:func:`~agentzero.idm.actions.stick_class_grid`)."""


def stick_logits(heads: nn.ModuleDict, x: torch.Tensor) -> torch.Tensor:
    """``[..., 4, STICK_BINS]`` stick logits from the states ``x``: a head
    per axis, or, with a joint left stick (``stick_joint``), for lx and ly
    the log of the marginals of the pairs of bins its classes decode into
    (float32), beside the right stick's heads."""
    if "stick_joint" not in heads:
        return torch.stack([heads[n](x) for n in STICK_NAMES], -2)
    classes = torch.softmax(heads["stick_joint"](x).float(), -1)
    pairs = torch.einsum("...c,cxy->...xy", classes, STICK_GRID.to(classes.device))
    marginals = torch.stack([pairs.sum(-1), pairs.sum(-2)], -2)
    right = [heads[n](x).float() for n in STICK_NAMES[2:]]
    return torch.cat([marginals.clamp(min=1e-12).log(), torch.stack(right, -2)], -2)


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
        self.position = None
        if c.rope:
            self.transformer = RotaryTransformer(
                width, c.heads, c.mlp_ratio, c.dropout, c.layers
            )
        else:
            # Learned positions within the window: live, the newest frame
            # always sits at the last position once the window is full
            self.position = nn.Parameter(torch.randn(1, c.context, width) * 0.02)
            self.transformer = encoder_layers(
                width, c.heads, c.mlp_ratio, c.dropout, c.layers
            )
        if c.stick_joint and c.chunk > 1:
            raise ValueError("a joint left stick does not chunk")
        sticks = (
            {"stick_joint": nn.Linear(width, STICK_CLASSES)}
            | {name: nn.Linear(width, STICK_BINS) for name in STICK_NAMES[2:]}
            if c.stick_joint
            else {name: nn.Linear(width, STICK_BINS) for name in STICK_NAMES}
        )
        self.heads = nn.ModuleDict(
            {"buttons": nn.Linear(width, len(BUTTON_NAMES))}
            | sticks
            | {name: nn.Linear(width, GYRO_BINS) for name in GYRO_NAMES}
            | (
                {name: nn.Linear(width, TURN_BINS) for name in TURN_NAMES}
                if c.turn
                else {}
            )
        )
        self.edge_head = nn.Linear(width, 2 * len(BUTTON_NAMES)) if c.edges else None
        self.chunk_head = (
            nn.Linear(width, (c.chunk - 1) * chunk_width(c.turn))
            if c.chunk > 1
            else None
        )
        self.mask_token = nn.Parameter(torch.zeros(c.d_model)) if c.mask_token else None
        self.horizon_head = (
            nn.Linear(width, len(c.horizons) * HORIZON_WIDTH) if c.horizons else None
        )
        self.adversary = copy.deepcopy(self.heads) if c.adversary else None
        self.cell_proj = nn.Linear(c.cells, c.d_model) if c.cells else None
        if self.cell_proj is not None:
            nn.init.zeros_(self.cell_proj.weight)
            nn.init.zeros_(self.cell_proj.bias)
            self.register_buffer("cell_project", torch.zeros(c.d_model, c.cells))
            """The IDM's projection of the cells to its frame vector (its
            ``encoder.project`` weight), which takes a blanked cell's share
            out of a token (:meth:`fold_cells`)."""
        else:
            self.cell_project = None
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
        ``[B, T, d_model]`` (video features plus cell motion; with
        ``cell_proj``, the frames' grid cells folded in, :meth:`fold_cells`)."""
        captured = []
        hook = None
        if self.cell_proj is not None:  # the grid cells the frame vectors came from
            hook = self.encoder.pool.register_forward_hook(
                lambda m, i, o: captured.append(o)
            )
        try:
            x = self.encoder(frames, history)
        finally:
            if hook is not None:
                hook.remove()
        if self.flow is not None and getattr(self.config, "noflow", False):
            # A policy without the cell motion: the flow part of no motion
            x = x + self.flow.mlp(x.new_zeros(self.flow.motion.out_dim))
        elif self.flow is not None:
            # Motion of each output frame since the frame before it
            t = x.shape[1]
            x = x + self.flow(pad_history(frames, history)[:, -t - 1 :])[:, 1:]
        if captured:
            x = self.fold_cells(x, torch.cat(captured).view(x.shape[0], x.shape[1], -1))
        return x

    def fold_cells(
        self,
        tokens: torch.Tensor,
        cells: torch.Tensor,
        blank: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """``[B, T, d_model]`` tokens with the frames' ``[B, T, cells]`` grid
        cells added through ``cell_proj``; ``blank`` (bool ``[B, cells]`` or
        ``[B, T, cells]``) zeroes those numbers of the cells, and takes their
        share out of the tokens too (through the IDM's projection, as if the
        frame encoder had seen them zero)."""
        cells = cells.to(tokens.dtype)
        if blank is not None:
            if blank.dim() == 2:
                blank = blank[:, None].expand_as(cells)
            removed = torch.where(blank, cells, torch.zeros_like(cells))
            tokens = tokens - removed @ self.cell_project.to(tokens.dtype).T
            cells = cells - removed
        return tokens + self.cell_proj(cells)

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
        x = self.token_dropout(tokens)
        if self.in_proj is not None:
            x = self.in_proj(x)
        if self.position is None:  # rotary positions
            return self.transformer(x)
        mask = nn.Transformer.generate_square_subsequent_mask(
            t, device=tokens.device, dtype=tokens.dtype
        )
        x = x + self.position[:, :t]
        return self.transformer(x, mask=mask, is_causal=True)

    def temporal(
        self, tokens: torch.Tensor, scene: torch.Tensor | None = None
    ) -> dict[str, torch.Tensor]:
        """The causal transformer and the heads over ``[B, T, d_model]``
        tokens, ``T`` at most ``context`` (and scene features, see
        :meth:`states`)."""
        return self.read(self.states(tokens, scene))

    def read(self, x: torch.Tensor, heads: nn.ModuleDict | None = None) -> dict:
        """The heads' logits from the transformer's states ``x`` (``heads``:
        another set shaped as the action heads, e.g. ``adversary``)."""
        extra = heads is None
        heads = self.heads if heads is None else heads
        outputs = {
            "buttons": heads["buttons"](x),
            "sticks": stick_logits(heads, x),
            "gyro": torch.stack([heads[n](x) for n in GYRO_NAMES], -2),
        }
        if "stick_joint" in heads:
            outputs["stick_joint"] = heads["stick_joint"](x)
        if self.config.turn:
            outputs["turn"] = torch.stack([heads[n](x) for n in TURN_NAMES], -2)
        if not extra:
            return outputs
        if self.edge_head is not None:
            outputs["edges"] = self.edge_head(x).unflatten(-1, (2, len(BUTTON_NAMES)))
        if self.chunk_head is not None:
            outputs["chunk"] = self.chunk_head(x).unflatten(
                -1, (self.config.chunk - 1, -1)
            )
        if self.horizon_head is not None:
            outputs["horizon"] = self.horizon_head(x).unflatten(
                -1, (len(self.config.horizons), HORIZON_WIDTH)
            )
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
            ``turn`` ``[B, T, 2, TURN_BINS]``; with a joint left stick
            also ``stick_joint`` ``[B, T, STICK_CLASSES]``); position ``i``
            has seen frames up to its own only.
        """
        return self.temporal(self.tokens(frames, history))


CHUNK_DECAY = 0.1
"""Temporal ensembling's ``m``: a prediction made ``age`` frames before
weighs ``exp(-m * age)``, the newest (which saw the latest frame) most (ACT
weighs its oldest most; a game moves faster than a robot arm)."""


def chunk_probabilities(outputs: dict, turn: bool) -> dict[str, np.ndarray]:
    """A chunking policy's probabilities of every offset, ``[..., chunk,
    ...]`` per head (offset 0 from the heads, the later ones from
    ``chunk``)."""
    now = probabilities(outputs)
    later = probabilities(split_chunk(outputs["chunk"], turn))
    out = {}
    for name, shape in CHUNK_PARTS:
        if name in later:
            axis = now[name].ndim - len(shape)
            out[name] = np.concatenate(
                [np.expand_dims(now[name], axis), later[name]], axis
            )
    return out


def temporal_ensemble(probs: np.ndarray, decay: float = CHUNK_DECAY) -> np.ndarray:
    """``[n, chunk, ...]`` probabilities of each offset, predicted at ``n``
    consecutive frames -> ``[n, ...]``: each frame's target averaged over
    the predictions made for it (offset ``age`` of the frame ``age``
    before), weighted ``exp(-decay * age)``, those that exist."""
    n, chunk = probs.shape[:2]
    total = np.zeros((n, *probs.shape[2:]), np.float32)
    weight = np.zeros(n, np.float32)
    for age in range(min(chunk, n)):
        w = math.exp(-decay * age)
        total[age:] += w * probs[: n - age, age]
        weight[age:] += w
    return total / weight.reshape(n, *([1] * (total.ndim - 1)))


class ChunkEnsemble:
    """Live temporal ensembling of a chunking policy: each frame's
    probabilities of every offset in, the newest target frame's out."""

    def __init__(self, chunk: int, decay: float = CHUNK_DECAY):
        self.recent: deque[dict[str, np.ndarray]] = deque(maxlen=chunk)
        self.decay = decay

    def __call__(self, probs: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
        """``probs``: each head's ``[chunk, ...]`` predicted now."""
        self.recent.append(probs)
        return {
            key: temporal_ensemble(np.stack([p[key] for p in self.recent]), self.decay)[
                -1
            ]
            for key in probs
        }


class Stream:
    """A policy run live, one frame at a time.

    Keeps the last :data:`HISTORY` frames (for the next frame's stem and
    motion) and the last ``context`` tokens; :meth:`step` gives the newest
    frame's logits, the same as :meth:`Policy.forward` on the whole stream
    gives for that frame while the stream is shorter than the context, and
    the same as on the last ``context`` frames after that. A rotary policy
    (``PolicyConfig.rope``) keeps each layer's keys and values instead and
    runs one frame a step: the same as the whole stream while it is shorter
    than the context; after that each frame's deeper layers still carry
    what their own last ``context`` frames held, as in sliding-window
    attention.

    A policy that reads scene features (``PolicyConfig.scene``) gets them
    as in training (:mod:`agentzero.policy.scene`): the scene encoder runs
    on every :data:`~agentzero.policy.scene.EVERY`-th frame, counted from
    the stream's first, and each frame reads the newest sample at or
    before it.
    """

    def __init__(self, model: Policy, scene=None):
        """
        Args:
            model: the policy.
            scene: for a policy that reads scene features, what describes
                frames (uint8 ``[N, 3, H, W]`` on the model's device ->
                ``[N, scene]``); default SigLIP 2's
                (:class:`~agentzero.policy.scene.SceneEncoder`).
        """
        self.model = model
        self.frames: deque[torch.Tensor] = deque(maxlen=HISTORY)
        self.tokens: deque[torch.Tensor] = deque(maxlen=model.config.context)
        c = model.config
        self.caches = [KeyValues(c.context) for _ in range(c.layers)]
        self.position = 0
        self.scene = scene
        self.scenes: deque[torch.Tensor] = deque(maxlen=c.context)
        self.seen = 0
        self.sample: torch.Tensor | None = None
        if model.scene_proj is not None and scene is None:
            from agentzero.policy.scene import SceneEncoder

            device = next(model.parameters()).device
            self.scene = SceneEncoder(device).features
            # Once, so the first frame does not wait for the kernels' setup
            self.scene(torch.zeros(1, 3, c.height, c.width, device=device).byte())

    @torch.no_grad()
    def step(self, frame: torch.Tensor) -> dict[str, torch.Tensor]:
        """uint8 ``[3, H, W]`` on the model's device -> logits of the action
        ``lead`` frames later, shaped as :meth:`Policy.forward`'s for one
        window of one frame (``[1, 1, ...]``)."""
        history = len(self.frames)
        clip = torch.stack([*self.frames, frame])[None]
        token = self.model.tokens(clip, history)
        self.frames.append(frame)
        scene = self.scene_sample(frame)
        if self.model.config.rope:  # one frame through the kept keys and values
            return self.model.read(self.cached(token, scene))
        self.tokens.append(token[:, 0])
        scenes = None
        if scene is not None:
            self.scenes.append(scene[:, 0])
            scenes = torch.stack(list(self.scenes), 1)
        outputs = self.model.temporal(torch.stack(list(self.tokens), 1), scenes)
        return {key: value[:, -1:] for key, value in outputs.items()}

    def scene_sample(self, frame: torch.Tensor) -> torch.Tensor | None:
        """The ``[1, 1, scene]`` scene features the newest frame reads (None
        for a policy without them): a new sample every ``EVERY`` frames."""
        if self.model.scene_proj is None:
            return None
        from agentzero.policy.scene import EVERY

        if self.seen % EVERY == 0:
            # float16, as the cached features training read
            self.sample = self.scene(frame[None]).half()[None]
        self.seen += 1
        return self.sample

    def cached(
        self, token: torch.Tensor, scene: torch.Tensor | None = None
    ) -> torch.Tensor:
        """A rotary policy's state for the newest frame's ``[1, 1, d_model]``
        token (and ``[1, 1, scene]`` scene features, for a policy that reads
        them), from each layer's kept keys and values."""
        x = token
        if scene is not None:
            x = x + self.model.scene_proj(scene.float())
        if self.model.in_proj is not None:
            x = self.model.in_proj(x)
        position = torch.tensor([self.position], device=x.device)
        self.position += 1
        return self.model.transformer(x, position, self.caches)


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
    config = dict(saved["config"])
    config["horizons"] = tuple(config.get("horizons", ()))
    model = Policy(PolicyConfig(**config), pretrained=False)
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


def button_sampler(
    model: Policy,
    temperature: float = SAMPLE_TEMPERATURE,
    rng: np.random.Generator | None = None,
) -> ButtonSampler:
    """The draws the policy's buttons go through by default (see
    :mod:`agentzero.policy.actions`): its press thresholds with the
    calibrated odds (:data:`~agentzero.policy.actions.SAMPLE_ODDS`), or the
    checkpoint's own when it has them (``button_odds``, an event policy's,
    :func:`~agentzero.policy.events.save_calibration`)."""
    odds = getattr(model, "button_odds", None)
    press, release = sample_odds() if odds is None else odds
    thresholds = model.button_thresholds.cpu().numpy()
    return ButtonSampler(thresholds, press, release, temperature, rng=rng)
