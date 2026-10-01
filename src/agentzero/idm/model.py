"""The inverse dynamics model: frames (and optionally sound) in, the controller
action at every frame out.

Non-causal, in the style of VPT's IDM: the model sees a window of
:data:`CLIP_LEN` frames and predicts every frame's action from the whole
window, future frames included. The input's effect shows up on screen 200 to
400 ms (6 to 12 frames) later, plus animations, so the evidence for frame
``t`` lies mostly in frames ``t + 6`` to ``t + 20``.

Shapes for a batch of ``B`` clips of ``T`` frames at 640x360::

    frames      [B, T, 3, 360, 640]  uint8
    stem        Conv3d 5x7x7 over (time, height, width)  -> [B*T, 64, 180, 320]
    ResNet-18   max pool, stages 1-4, per frame          -> [B*T, 512, 12, 20]
    pooling     a learned query attends over 240 cells   -> [B*T, 512]
    projection  linear                                   -> [B, T, D_MODEL]
    (+ sound)   per-frame log-mel -> MLP, added          -> [B, T, D_MODEL]
    transformer 4 bidirectional pre-norm layers          -> [B, T, D_MODEL]
    heads       one linear layer per output group        -> logits per frame

(v1 onwards pools into a 3 x 5 grid instead of attending, and adds each
frame's :class:`CellMotion`; v2 adds the camera turn heads.)
"""

import pathlib
import pickle
import types
from dataclasses import asdict, dataclass

import torch
import torchvision
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

from agentzero.data.controller import BUTTON_NAMES, STICK_NAMES
from agentzero.data.dataset import HEIGHT, WIDTH
from agentzero.idm.actions import (
    BUTTON_THRESHOLD,
    CAMERA_RESET_BUTTON,
    GYRO,
    GYRO_BINS,
    GYRO_NAMES,
    STICK,
    STICK_BINS,
    TRAINED_GYRO,
    TURN,
    TURN_BINS,
    TURN_NAMES,
    turn,
)
from agentzero.idm.audio import COLUMNS_PER_FRAME, MEL_BANDS

CLIP_LEN = 64
"""Frames per window (about 2.1 s at 30 fps)."""


class _Unpickler(pickle.Unpickler):
    """Reads a checkpoint saved on another OS: its ``pathlib`` paths (the
    trainer's ``args``) as pure paths, which every OS can make."""

    def find_class(self, module: str, name: str):
        if module == "pathlib" and name in ("PosixPath", "WindowsPath"):
            return getattr(pathlib, f"Pure{name}")
        return super().find_class(module, name)


def load_checkpoint(path) -> dict:
    """A checkpoint's dict (``torch.load`` on the CPU), whether it was
    saved on Linux or Windows."""
    return torch.load(
        path, map_location="cpu", weights_only=False, pickle_module=_PICKLE
    )


_PICKLE = types.ModuleType("checkpoint_pickle")
"""What ``torch.load`` needs of a pickle module, with :class:`_Unpickler`."""
_PICKLE.Unpickler = _Unpickler
_PICKLE.load = pickle.load

D_MODEL = 512
"""Width of the per-frame tokens in the transformer."""

LAYERS = 4
"""Transformer layers."""

HEADS = 8
"""Attention heads per transformer layer."""

MLP_RATIO = 4
"""Width of each transformer layer's MLP, relative to :data:`D_MODEL`."""

DROPOUT = 0.1
"""Dropout in the transformer."""

TOKEN_DROPOUT = 0.0
"""Dropout on each frame's token before the transformer (video, sound and
motion summed)."""

STEM_TIME = 5
"""Frames the temporal stem sees at once (the frame and 2 on each side)."""

FEATURES = 512
"""Channels of ResNet-18's last stage."""

DIFF_SCALE = 4.0
"""Frame differences (in ``[−1, 1]`` pixel units) are multiplied by this
before entering the stem, so that typical motion edges reach a size like
the normalised colour channels'."""

MOTION_TAPS = 0.2
"""Strength of the stem's initial time-antisymmetric (temporal difference)
component, relative to the pretrained filter; see :func:`inflate_conv`."""

GRID = (3, 5)
"""Cells (rows, columns) each frame's feature map is averaged into when
``pool`` is ``"grid"``: 4 x 4 cells of the 12 x 20 map each."""

GRID_CHANNELS = 64
"""Channels kept per grid cell (a learned 1 x 1 projection of the 512)."""

FLOW_GRID = (4, 4)
"""Cells (rows, columns) in which :class:`CellMotion` measures the picture's
shift between consecutive frames (90 x 160 pixels each at 360p)."""

FLOW_CLIP_PX = 20.0
"""Shifts are clipped to this many pixels (larger ones are cuts or noise)."""

CHUNK_FRAMES = 32
"""Frames that go through the per-frame layers together (and are recomputed
together with gradient checkpointing)."""

AUDIO_DROPOUT = 0.2
"""Chance, per clip during training, of replacing the sound by the "no
sound" embedding, so the model does not come to rely on it."""

LOSS_WEIGHTS = {
    "buttons": 4.0,
    "sticks": 1.0,
    "gyro": 0.5,
    "turn": 0.5,
    "consistency": 3.0,
}
"""Weight of each group's loss (a per-button or per-axis mean) in the total.

Chosen so that each group adds about 1 to the total when the model knows
nothing but how often each class occurs (on the training split): 0.24 per
button (binary cross-entropy with :data:`POS_WEIGHT_CAP`), 1.25 per stick
axis (a resting right stick is easy, the left one is not), 2.6 per gyro
axis (21 bins, all in use) and 2.6 per turn axis (2.9 sideways, 2.4
vertical); the consistency loss (see :func:`idm_loss`) is 0.29 for a model
predicting no turn at all."""

COMPONENT_WEIGHT = 0.5
"""Weight of the gyro yaw and right stick x cross-entropies within their
groups (the other axes weigh 1).

The camera turns sideways by ``a * yaw + b * stick_x``, and many mixes give
the same turn. On the training split, even knowing each frame's exact
sideways turn leaves 0.75 of yaw's 2.80 nats (27%) and 0.26 of the stick
x's 0.56 (47%) undecided: that part of their loss no picture can remove,
and a prediction with another, equivalent mix pays it. Halved, each of
the two weighs 0.125 per nat in the total (0.25 at full weight), while the
sideways turn, which does not care about the mix, weighs 0.25 per nat of
its cross-entropy plus 1.5 per unit of the consistency loss. Pitch has no
stick alternative, so it keeps weight 1."""

TURN_NORM = (7.0, 2.5)
"""Pixels per frame the turn is divided by in the consistency loss: about
its standard deviation on the training split (6.8 sideways, 2.4
vertical), so both directions count alike."""

POS_WEIGHT_CAP = 10.0
"""Largest weight of a button's pressed frames in its loss. Each button's
weight is ``not pressed / pressed`` frames on the training split, so rare
buttons count as much as frequent ones, capped so that a handful of presses
cannot dominate; at least 1."""

TURN_WINDOW_WEIGHT = 3.0
"""Weight of the windowed turn loss (``turn_window`` in :func:`idm_loss`),
as the per-frame consistency loss's."""

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


@dataclass
class IDMConfig:
    """Sizes of an :class:`IDM`; saved in checkpoints to rebuild it."""

    clip_len: int = CLIP_LEN
    d_model: int = D_MODEL
    layers: int = LAYERS
    heads: int = HEADS
    mlp_ratio: int = MLP_RATIO
    dropout: float = DROPOUT
    height: int = HEIGHT
    """Frame height the model takes."""
    width: int = WIDTH
    """Frame width the model takes."""
    audio: bool = False
    """Whether the model takes per-frame sound features."""
    motion: bool = True
    """Frame differences into the stem, which starts with a temporal
    difference component (v0 had neither)."""
    pool: str = "grid"
    """Per-frame pooling: ``"grid"`` (v1) or ``"attention"`` (v0)."""
    flow: bool = True
    """Add each frame's :class:`CellMotion` (via :class:`FlowEncoder`) to
    its token (v1)."""
    turn: bool = True
    """Heads for the camera turn (v2)."""
    roll: bool = False
    """Whether gyro roll is trained and decoded from its head (v1); without,
    it decodes to the controller's rest reading."""
    token_dropout: float = TOKEN_DROPOUT
    """Dropout on each frame's token before the transformer."""

    def to_dict(self) -> dict:
        return asdict(self)


def inflate_conv(
    conv2d: nn.Conv2d,
    time: int = STEM_TIME,
    motion_taps: float = 0.0,
    diff_channels: int = 0,
) -> nn.Conv3d:
    """Turn a pretrained 2D convolution into a temporal 3D one, I3D style.

    The 2D kernel is repeated over ``time`` frames and divided by ``time``,
    so on a still video the 3D convolution gives exactly the 2D one's output.
    ``motion_taps`` adds ``motion_taps * c_k * w`` to tap ``k`` with ``c``
    running linearly from -1 to 1 over the taps: a temporal difference of
    the pretrained filter, which is 0 on a still video but tells which way
    things move, so training does not have to discover the sign of motion
    from a time-symmetric start.

    ``diff_channels`` extra input channels (frame differences) get the
    pretrained filter, halved, at the middle tap only (a meaningful
    response to where the picture changed), and 0 at the others.
    """
    kh, kw = conv2d.kernel_size
    conv3d = nn.Conv3d(
        conv2d.in_channels + diff_channels,
        conv2d.out_channels,
        kernel_size=(time, kh, kw),
        stride=(1, *conv2d.stride),
        padding=(time // 2, *conv2d.padding),
        bias=False,
    )
    with torch.no_grad():
        w = conv2d.weight.unsqueeze(2)  # [out, in, 1, kh, kw]
        c = torch.linspace(-1.0, 1.0, time).view(1, 1, time, 1, 1)
        weight = w.repeat(1, 1, time, 1, 1) / time + motion_taps * c * w
        conv3d.weight.zero_()
        conv3d.weight[:, : conv2d.in_channels] = weight
        if diff_channels:
            conv3d.weight[:, conv2d.in_channels :, time // 2] = 0.5 * w[:, :, 0]
    return conv3d


class AttentionPool(nn.Module):
    """Pool a feature map into one vector: a learned query attends over its
    cells, each tagged with a learned position embedding (so the pooling can
    weigh screen regions, e.g. the HUD, differently)."""

    def __init__(self, channels: int, cells: int, heads: int = 8):
        super().__init__()
        self.query = nn.Parameter(torch.randn(1, 1, channels) * 0.02)
        self.position = nn.Parameter(torch.randn(1, cells, channels) * 0.02)
        self.norm = nn.LayerNorm(channels)
        self.attention = nn.MultiheadAttention(channels, heads, batch_first=True)

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        """``[N, C, H, W]`` -> ``[N, C]``."""
        cells = self.norm(features.flatten(2).transpose(1, 2) + self.position)
        query = self.query.expand(len(cells), -1, -1)
        pooled, _ = self.attention(query, cells, cells, need_weights=False)
        return pooled[:, 0]


class GridPool(nn.Module):
    """Pool a feature map into a small grid of cells, each projected to a
    few channels, and flatten them into one vector per frame. Unlike a
    single attention-pooled vector, it keeps where things are, so the time
    model can compare neighbouring frames cell by cell (camera motion)."""

    def __init__(
        self,
        channels: int,
        grid: tuple[int, int] = GRID,
        cell_channels: int = GRID_CHANNELS,
    ):
        super().__init__()
        self.cells = nn.AdaptiveAvgPool2d(grid)
        self.reduce = nn.Conv2d(channels, cell_channels, 1)
        self.out_dim = grid[0] * grid[1] * cell_channels
        self.norm = nn.LayerNorm(self.out_dim)

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        """``[N, C, H, W]`` -> ``[N, rows * columns * cell_channels]``."""
        return self.norm(self.reduce(self.cells(features)).flatten(1))


class CellMotion(nn.Module):
    """How far the picture moved since the previous frame, in each cell of a
    :data:`FLOW_GRID` grid: phase correlation of consecutive grey frames
    (as :func:`agentzero.data.calibrate.frame_motion`, with sub-pixel
    refinement), in pixels. No parameters and no gradient: a fixed, cheap
    flow estimate that sees sub-pixel camera turns the ResNet features
    lose. The first frame of a clip gets 0."""

    def __init__(self, height: int, width: int, grid: tuple[int, int] = FLOW_GRID):
        super().__init__()
        self.grid = grid
        h, w = height // grid[0], width // grid[1]
        self.register_buffer(
            "window",
            torch.outer(torch.hann_window(h, False), torch.hann_window(w, False)),
            persistent=False,
        )
        self.out_dim = 2 * grid[0] * grid[1]

    @torch.no_grad()
    def forward(self, frames: torch.Tensor) -> torch.Tensor:
        """uint8 ``[B, T, 3, H, W]`` -> float ``[B, T, rows * columns * 2]``
        (dx, dy per cell, clipped to :data:`FLOW_CLIP_PX`)."""
        b, t = frames.shape[:2]
        (rows, cols), (h, w) = self.grid, self.window.shape
        with torch.autocast(frames.device.type, enabled=False):
            grey = frames[..., : rows * h, : cols * w].float().mean(2)
            cells = grey.view(b, t, rows, h, cols, w).transpose(3, 4) * self.window
            spectra = torch.fft.rfft2(cells)  # [B, T, rows, cols, h, w // 2 + 1]
            cross = spectra[:, 1:] * spectra[:, :-1].conj()
            corr = torch.fft.irfft2(cross / (cross.abs() + 1e-9), s=(h, w))
            flat = corr.flatten(-2).argmax(-1)
            y, x = flat // w, flat % w

            def at(dy, dx):
                index = ((y + dy) % h) * w + (x + dx) % w
                return corr.flatten(-2).gather(-1, index[..., None])[..., 0]

            def refine(before, peak, after):
                curvature = before - 2 * peak + after
                safe = torch.where(curvature < 0, curvature, -torch.ones_like(peak))
                return torch.where(curvature < 0, 0.5 * (before - after) / safe, 0.0)

            peak = at(0, 0)
            fx = refine(at(0, -1), peak, at(0, 1))
            fy = refine(at(-1, 0), peak, at(1, 0))
            dx = torch.where(x < w // 2, x, x - w) + fx
            dy = torch.where(y < h // 2, y, y - h) + fy
            shift = torch.stack([dx, dy], -1).flatten(2)  # [B, T - 1, cells * 2]
            shift = shift.clamp(-FLOW_CLIP_PX, FLOW_CLIP_PX)
            return torch.cat([shift.new_zeros(b, 1, self.out_dim), shift], 1)


class FlowEncoder(nn.Module):
    """:class:`CellMotion` of each frame (and its neighbours, through the
    transformer) -> one token per frame, added to the frame's video token,
    like the sound."""

    def __init__(self, height: int, width: int, out_dim: int = D_MODEL):
        super().__init__()
        self.motion = CellMotion(height, width)
        self.mlp = nn.Sequential(
            nn.Linear(self.motion.out_dim, out_dim),
            nn.GELU(),
            nn.Linear(out_dim, out_dim),
        )

    def forward(self, frames: torch.Tensor) -> torch.Tensor:
        """uint8 ``[B, T, 3, H, W]`` -> ``[B, T, out_dim]``."""
        return self.mlp(self.motion(frames) / 5)


class FrameEncoder(nn.Module):
    """ImageNet ResNet-18 on every frame, with a temporal stem.

    The first convolution is inflated into a ``STEM_TIME x 7 x 7`` 3D one
    (:func:`inflate_conv`), so each frame's features see its two neighbours
    on each side: that is where motion (camera turns, jumps) is first
    detected. With ``motion``, it also takes each frame's difference from
    the previous one as three more channels and starts with a temporal
    difference component, since a camera turn moves the picture by less
    than a pixel per frame at 640 wide. The rest runs per frame, then
    ``pool`` (``"grid"``: :class:`GridPool`, ``"attention"``:
    :class:`AttentionPool`) and a linear projection. BatchNorm layers keep ImageNet's
    statistics (they are always in eval mode; their scale and shift still
    train): the batches hold a few highly correlated clips, which would make
    poor batch statistics.
    """

    def __init__(
        self,
        out_dim: int = D_MODEL,
        height: int = HEIGHT,
        width: int = WIDTH,
        pretrained: bool = True,
        motion: bool = True,
        pool: str = "grid",
    ):
        """
        Args:
            out_dim: size of each frame's output vector.
            height: frame height, which fixes the feature map's size.
            width: frame width.
            pretrained: start from ImageNet weights (False for tests).
            motion: frame differences as extra stem input, and a temporal
                difference component in the stem's initial weights.
            pool: ``"grid"`` or ``"attention"``.
        """
        super().__init__()
        weights = torchvision.models.ResNet18_Weights.IMAGENET1K_V1
        resnet = torchvision.models.resnet18(weights=weights if pretrained else None)
        self.motion = motion
        self.stem = inflate_conv(
            resnet.conv1,
            motion_taps=MOTION_TAPS if motion else 0.0,
            diff_channels=3 if motion else 0,
        )
        self.stages = nn.ModuleList(
            [
                nn.Sequential(resnet.bn1, resnet.relu, resnet.maxpool, resnet.layer1),
                resnet.layer2,
                resnet.layer3,
                resnet.layer4,
            ]
        )
        # Convolutions run fastest on channels-last tensors with bf16
        self.stem.to(memory_format=torch.channels_last_3d)
        self.stages.to(memory_format=torch.channels_last)
        if pool == "grid":
            self.pool = GridPool(FEATURES)
            pooled = self.pool.out_dim
        else:
            cells = -(-height // 32) * -(-width // 32)  # 12 x 20 at 360p
            self.pool = AttentionPool(FEATURES, cells)
            pooled = FEATURES
        self.project = nn.Linear(pooled, out_dim)
        self.register_buffer("mean", torch.tensor(IMAGENET_MEAN).view(1, 3, 1, 1, 1))
        self.register_buffer("std", torch.tensor(IMAGENET_STD).view(1, 3, 1, 1, 1))
        self.checkpointing = False
        """Recompute the per-frame activations in the backward pass instead of
        keeping them (:data:`CHUNK_FRAMES` frames at a time), to fit
        larger batches in memory at the cost of about a sixth more time."""

    def train(self, mode: bool = True):
        super().train(mode)
        for module in self.modules():
            if isinstance(module, nn.BatchNorm2d):
                module.eval()
        return self

    def forward(self, frames: torch.Tensor, keep: slice | None = None) -> torch.Tensor:
        """uint8 ``[B, T, 3, H, W]`` -> ``[B, T, out_dim]``; with ``keep``,
        the vectors of those positions only (the stem still sees every
        frame, so a kept frame's vector is the same as without ``keep``)."""
        b = frames.shape[0]
        x = frames.permute(0, 2, 1, 3, 4).float().div_(255)  # [B, 3, T, H, W]
        normed = (x - self.mean) / self.std
        if self.motion:  # each frame minus the previous one (0 for the first)
            diff = torch.zeros_like(x)
            diff[:, :, 1:] = (x[:, :, 1:] - x[:, :, :-1]) * DIFF_SCALE
            normed = torch.cat([normed, diff], 1)  # [B, 6, T, H, W]
        x = normed.contiguous(memory_format=torch.channels_last_3d)
        x = self.stem(x)  # [B, 64, T, H/2, W/2]
        if keep is not None:
            x = x[:, :, keep]
        t = x.shape[2]
        x = x.transpose(1, 2).flatten(0, 1)  # [B*T, 64, H/2, W/2]
        x = x.contiguous(memory_format=torch.channels_last)
        # A few frames at a time: the first stage's activations are large
        recompute = self.checkpointing and self.training
        pooled = [
            checkpoint(self.trunk, chunk, use_reentrant=False)
            if recompute
            else self.trunk(chunk)
            for chunk in x.split(CHUNK_FRAMES)
        ]
        return self.project(torch.cat(pooled)).view(b, t, -1)

    def trunk(self, x: torch.Tensor) -> torch.Tensor:
        """The per-frame part: ResNet stages 1-4 and pooling, ``[N, 64, H/2,
        W/2]`` -> ``[N, FEATURES]``."""
        for stage in self.stages:
            x = stage(x)
        return self.pool(x)


class AudioEncoder(nn.Module):
    """Per-frame log-mel columns -> one token per frame, added to the frame's
    video token. Clips without sound get a learned "no sound" embedding."""

    def __init__(self, out_dim: int = D_MODEL):
        super().__init__()
        self.norm = nn.LayerNorm(COLUMNS_PER_FRAME * MEL_BANDS)
        self.mlp = nn.Sequential(
            nn.Linear(COLUMNS_PER_FRAME * MEL_BANDS, out_dim),
            nn.GELU(),
            nn.Linear(out_dim, out_dim),
        )
        self.no_sound = nn.Parameter(torch.zeros(out_dim))

    def forward(self, mel: torch.Tensor, has_audio: torch.Tensor) -> torch.Tensor:
        """``mel`` ``[B, T, COLUMNS_PER_FRAME, MEL_BANDS]`` and ``has_audio``
        bool ``[B]`` -> ``[B, T, out_dim]``."""
        tokens = self.mlp(self.norm(mel.flatten(2)))
        return torch.where(has_audio[:, None, None], tokens, self.no_sound)


class IDM(nn.Module):
    """The inverse dynamics model (see the module docs for the shapes)."""

    def __init__(self, config: IDMConfig | None = None, pretrained: bool = True):
        """
        Args:
            config: sizes, default :class:`IDMConfig`'s defaults.
            pretrained: start the frame encoder from ImageNet weights.
        """
        super().__init__()
        config = config or IDMConfig()
        self.config = config
        c = config
        self.encoder = FrameEncoder(
            c.d_model, c.height, c.width, pretrained, c.motion, c.pool
        )
        self.audio = AudioEncoder(c.d_model) if c.audio else None
        self.flow = FlowEncoder(c.height, c.width, c.d_model) if c.flow else None
        self.token_dropout = nn.Dropout(c.token_dropout)
        # Learned rather than rotary positions: windows always have the same
        # length, and a frame's absolute place in it matters (frames near the
        # edges lack context on one side).
        self.position = nn.Parameter(torch.randn(1, c.clip_len, c.d_model) * 0.02)
        layer = nn.TransformerEncoderLayer(
            c.d_model,
            c.heads,
            c.mlp_ratio * c.d_model,
            c.dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.transformer = nn.TransformerEncoder(
            layer, c.layers, norm=nn.LayerNorm(c.d_model), enable_nested_tensor=False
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
        self.register_buffer(
            "button_thresholds", torch.full((len(BUTTON_NAMES),), BUTTON_THRESHOLD)
        )
        """Probability above which each button counts as pressed:
        :data:`BUTTON_THRESHOLD` until tuned on the validation split after
        training (see :func:`agentzero.idm.train.tune_thresholds`)."""
        self.register_buffer("gyro_bias", torch.zeros(len(GYRO_NAMES)))
        """The controller's gyro reading at rest (degrees per frame), which
        the model predicts without and decoding adds back: the mean
        :func:`~agentzero.idm.actions.gyro_bias` of the training sessions."""

    def forward(
        self,
        frames: torch.Tensor,
        mel: torch.Tensor | None = None,
        has_audio: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        """Logits for every frame of a batch of clips.

        Args:
            frames: uint8 ``[B, T, 3, H, W]``, ``T`` at most ``clip_len``.
            mel: ``[B, T, COLUMNS_PER_FRAME, MEL_BANDS]`` log-mel columns
                (models built with ``audio`` only; None means no sound).
            has_audio: bool ``[B]``, which clips have sound.

        Returns:
            ``buttons`` ``[B, T, 22]``, ``sticks`` ``[B, T, 4, STICK_BINS]``,
            ``gyro`` ``[B, T, 3, GYRO_BINS]`` and, with ``turn``, ``turn``
            ``[B, T, 2, TURN_BINS]`` logits.
        """
        b, t = frames.shape[:2]
        x = self.encoder(frames)
        if self.audio is not None:
            if mel is None:
                mel = x.new_zeros(b, t, COLUMNS_PER_FRAME, MEL_BANDS)
                has_audio = torch.zeros(b, dtype=torch.bool, device=x.device)
            x = x + self.audio(mel, has_audio)
        if self.flow is not None:
            x = x + self.flow(frames)
        return self.temporal(x)

    def temporal(self, tokens: torch.Tensor) -> dict[str, torch.Tensor]:
        """The transformer and the heads over per-frame tokens ``[B, T,
        d_model]`` (``T`` at most ``clip_len``), the rest of
        :meth:`forward` once the frames are tokens; returns its logits.
        :func:`agentzero.idm.predict.predict_frames` computes each frame's
        token once and reuses it across the windows that overlap it."""
        t = tokens.shape[1]
        x = self.transformer(self.token_dropout(tokens) + self.position[:, :t])
        heads = self.heads
        outputs = {
            "buttons": heads["buttons"](x),
            "sticks": torch.stack([heads[n](x) for n in STICK_NAMES], -2),
            "gyro": torch.stack([heads[n](x) for n in GYRO_NAMES], -2),
        }
        if self.config.turn:
            outputs["turn"] = torch.stack([heads[n](x) for n in TURN_NAMES], -2)
        return outputs


GYRO_CENTERS = torch.from_numpy(GYRO.centers())
"""Value at the centre of each gyro bin."""

STICK_CENTERS = torch.from_numpy(STICK.centers())
"""Value at the centre of each stick bin."""

TURN_CENTERS = torch.from_numpy(TURN.centers())
"""Value at the centre of each turn bin."""


def implied_turn(outputs: dict[str, torch.Tensor], coef: torch.Tensor) -> torch.Tensor:
    """The camera turn ``[B, T, 2]`` that the predicted gyro and stick
    distributions imply: each axis's expected value (probability-weighted
    bin centres) through the clip's :func:`~agentzero.idm.actions.turn` fit
    ``coef`` ``[B, 3]``. Differentiable, so a mix of yaw and stick is
    judged by the turn it makes."""
    gyro = torch.softmax(outputs["gyro"].float(), -1) @ GYRO_CENTERS.to(coef)
    sticks = torch.softmax(outputs["sticks"].float(), -1) @ STICK_CENTERS.to(coef)
    return turn(gyro, sticks, coef[:, None])


def smooth_in_time(targets: torch.Tensor, sigma: float) -> torch.Tensor:
    """``[B, T, n]`` targets blurred along time by a Gaussian of ``sigma``
    frames (cut at 3 sigma, edges repeated): a press's first and last frames
    become about a half, its neighbours a little above 0, so a prediction a
    frame early or late costs less than one far off."""
    radius = max(1, round(3 * sigma))
    steps = torch.arange(-radius, radius + 1, device=targets.device)
    kernel = torch.exp(-0.5 * (steps / sigma) ** 2)
    kernel = (kernel / kernel.sum()).to(targets.dtype)
    b, t, n = targets.shape
    x = targets.permute(0, 2, 1).reshape(b * n, 1, t)
    x = F.conv1d(F.pad(x, (radius, radius), mode="replicate"), kernel[None, None])
    return x.reshape(b, n, t).permute(0, 2, 1)


def burst_gaps(pressed: torch.Tensor, gaps: torch.Tensor) -> torch.Tensor:
    """bool ``[B, T, n]``: released frames between two presses of the same
    button that lie fewer than ``gaps`` ``[n]`` frames apart (a burst:
    see :data:`agentzero.idm.evaluate.MERGE_GAPS`), given bool ``[B, T,
    n]`` presses."""
    t = pressed.shape[1]
    index = torch.arange(t, device=pressed.device)[None, :, None].expand_as(pressed)
    before = torch.where(pressed, index, -1).cummax(1).values
    after = torch.where(pressed, index, t).flip(1).cummin(1).values.flip(1)
    inside = (before >= 0) & (after < t) & (after - before - 1 < gaps.to(index))
    return ~pressed & inside


def camera_resets(pressed: torch.Tensor, frames: int) -> torch.Tensor:
    """bool ``[B, T]``: frames where the camera reset button (Y) is pressed
    or was released at most ``frames`` frames before (see
    :data:`~agentzero.idm.actions.CAMERA_RESET_FRAMES`), given bool ``[B,
    T, 22]`` presses."""
    y = pressed[..., CAMERA_RESET_BUTTON]
    index = torch.arange(y.shape[1], device=y.device).expand_as(y)
    last = torch.where(y, index, -frames - 1).cummax(1).values
    return index - last <= frames


def window_means(values: torch.Tensor, known: torch.Tensor, frames: int):
    """Means of ``values`` ``[B, T, k]`` over every run of ``frames``
    frames, ``[B, T - frames + 1, k]``, and bool ``[B, T - frames + 1]``:
    whether all frames of the run are ``known`` (``[B, T]``)."""
    x = (values * known[..., None]).permute(0, 2, 1)
    means = F.avg_pool1d(x, frames, 1).permute(0, 2, 1)
    whole = F.avg_pool1d(known[:, None].float(), frames, 1)[:, 0] > 1 - 1e-4
    return means, whole


def idm_loss(
    outputs: dict[str, torch.Tensor],
    targets: dict[str, torch.Tensor],
    mask: torch.Tensor,
    pos_weight: torch.Tensor | None = None,
    component_weight: float = COMPONENT_WEIGHT,
    roll: bool = False,
    effect_weight: float = 1.0,
    button_sigma: float = 0.0,
    merge_gaps: torch.Tensor | None = None,
    turn_window: int = 0,
    reset_frames: int = 0,
    consistency_weight: float = 1.0,
) -> dict[str, torch.Tensor]:
    """The training loss, averaged over frames with controller reports.

    Buttons: binary cross-entropy averaged over the 22 buttons. Sticks and
    gyro: cross-entropy over the bins, averaged over the axes (four sticks;
    pitch and yaw, and roll only if ``roll``), with yaw and the right stick
    x weighted ``component_weight`` (see :data:`COMPONENT_WEIGHT`). With a
    turn head and ``targets["turn"]``, also ``turn``, its cross-entropy
    averaged over x and y, and ``consistency``, a smooth L1 between the
    turn the gyro and stick predictions imply (:func:`implied_turn`) and the
    true one, per axis in units of :data:`TURN_NORM`; both over clips whose
    session has a turn fit. A policy's joint left stick
    (``outputs["stick_joint"]``, ``[..., STICK_CLASSES]`` logits, see
    :class:`~agentzero.policy.model.PolicyConfig`) takes the cross-entropy
    of its class (``targets["stick_class"]``) in lx's place and none in
    ly's. So each group's loss is per button or per axis,
    whatever the batch size and number of frames; the total is their sum
    weighted by :data:`LOSS_WEIGHTS`.

    The effect-aware options (all off by default, which gives the loss
    above; see :mod:`agentzero.idm.evaluate` for the scores they follow):
    ``button_sigma`` blurs the button targets in time
    (:func:`smooth_in_time`); ``merge_gaps`` leaves the releases inside a
    burst of presses out of their button's loss (:func:`burst_gaps`: B
    mashed in the air, a burst of Y), so holding through them costs
    nothing; ``turn_window`` adds ``turn_window``, a smooth L1 between the
    true turn and both the implied turn and the turn head's expected value,
    each averaged over every run of that many frames (weighted
    :data:`TURN_WINDOW_WEIGHT`), which rewards the right total turn however
    it is spread over the frames; ``reset_frames`` leaves the frames where Y
    resets the camera (:func:`camera_resets`), whose gyro and right stick
    do not move it, out of the gyro, right stick x, turn and consistency
    losses.

    Args:
        outputs: :meth:`IDM.forward`'s logits.
        targets: :func:`~agentzero.idm.actions.targets` of the same clips.
        mask: bool ``[B, T]``, frames with controller reports.
        pos_weight: float ``[22]``, weight of each button's pressed frames
            (:func:`button_pos_weight`); None weighs them as 1.
        component_weight: weight of the yaw and right stick x axes.
        roll: also train gyro roll (v1).
        effect_weight: multiplies the ``turn``, ``consistency`` and
            ``turn_window`` weights (0 leaves the turn out of the total).
        button_sigma: frames of the Gaussian the button targets are
            blurred with (0: not blurred).
        merge_gaps: long ``[22]``, each button's burst gap in frames (None:
            every release counts).
        turn_window: frames of the windowed turn loss (0 or 1: none).
        reset_frames: frames after Y whose aim is left out (0: none).
        consistency_weight: multiplies the ``consistency`` weight (0: the
            aim learnt by its bins' cross-entropy alone, with no loss on
            their expected value).

    Returns:
        ``total`` and each group's loss (scalars).
    """
    weight = mask.float()
    frames = weight.sum().clamp(min=1.0)
    pressed = targets["buttons"]
    button_weight = weight[..., None].expand_as(pressed)
    if merge_gaps is not None:
        button_weight = button_weight * ~burst_gaps(pressed > 0.5, merge_gaps)
    if button_sigma > 0:
        pressed = smooth_in_time(pressed, button_sigma)
    bce = F.binary_cross_entropy_with_logits(
        outputs["buttons"].float(),
        pressed,
        reduction="none",
        pos_weight=pos_weight,
    )
    losses = {"buttons": (bce * button_weight).mean(-1).sum() / frames}
    aim = weight
    if reset_frames > 0:
        aim = weight * ~camera_resets(targets["buttons"] > 0.5, reset_frames)
    gyro_axes = [0, *TRAINED_GYRO] if roll else list(TRAINED_GYRO)
    axis_weights = {
        "sticks": [1.0, 1.0, component_weight, 1.0],
        "gyro": [component_weight if i == 2 else 1.0 for i in gyro_axes],
    }
    frame_weights = {
        "sticks": torch.stack([weight, weight, aim, weight], -1),
        "gyro": aim[..., None],
    }
    for group in ("sticks", "gyro"):
        logits, target = outputs[group].float(), targets[group]
        if group == "gyro":
            logits, target = logits[..., gyro_axes, :], target[..., gyro_axes]
        ce = F.cross_entropy(
            logits.flatten(0, -2), target.flatten(), reduction="none"
        ).view(target.shape)
        if group == "sticks" and "stick_joint" in outputs:
            # A joint left stick: its class's cross-entropy in lx's place
            # (it holds both axes), none in ly's
            joint = F.cross_entropy(
                outputs["stick_joint"].float().flatten(0, -2),
                targets["stick_class"].flatten(),
                reduction="none",
            ).view(target.shape[:-1])
            ce = torch.stack([joint, torch.zeros_like(joint), *ce.unbind(-1)[2:]], -1)
        w = ce.new_tensor(axis_weights[group])
        losses[group] = (ce * w * frame_weights[group]).mean(-1).sum() / frames
    if "turn" in outputs and "turn" in targets:
        known = aim * targets["turn_known"][:, None].float()
        count = known.sum().clamp(min=1.0)
        ce = F.cross_entropy(
            outputs["turn"].float().flatten(0, -2),
            targets["turn"].flatten(),
            reduction="none",
        ).view(targets["turn"].shape)
        losses["turn"] = (ce.mean(-1) * known).sum() / count
        norm = targets["turn_value"].new_tensor(TURN_NORM)
        implied = implied_turn(outputs, targets["turn_coef"])
        gap = F.smooth_l1_loss(
            implied / norm, targets["turn_value"] / norm, reduction="none"
        )
        losses["consistency"] = (gap.mean(-1) * known).sum() / count
        if turn_window > 1:
            centers = TURN_CENTERS.to(implied)
            head = torch.softmax(outputs["turn"].float(), -1) @ centers
            true, whole = window_means(targets["turn_value"], known, turn_window)
            gaps = [
                F.smooth_l1_loss(
                    window_means(x, known, turn_window)[0] / norm,
                    true / norm,
                    reduction="none",
                ).mean(-1)
                for x in (implied, head)
            ]
            windows = whole.float()
            losses["turn_window"] = ((gaps[0] + gaps[1]) / 2 * windows).sum() / (
                windows.sum().clamp(min=1.0)
            )
    scale = {"turn": effect_weight, "consistency": effect_weight * consistency_weight}
    losses["total"] = sum(
        LOSS_WEIGHTS[k] * scale.get(k, 1.0) * losses[k]
        for k in LOSS_WEIGHTS
        if k in losses
    )
    if "turn_window" in losses:
        extra = TURN_WINDOW_WEIGHT * effect_weight * losses["turn_window"]
        losses["total"] = losses["total"] + extra
    return losses


def button_pos_weight(rate: torch.Tensor, cap: float = POS_WEIGHT_CAP) -> torch.Tensor:
    """Weight of each button's pressed frames in the loss: ``(1 - rate) /
    rate`` for a button pressed in a fraction ``rate`` of the frames,
    clipped to ``[1, cap]`` (never pressed buttons get ``cap``, which does
    not matter since they have no pressed frames)."""
    return ((1 - rate) / rate.clamp(min=1e-6)).clamp(1.0, cap)


def count_parameters(model: nn.Module) -> dict[str, int]:
    """Trainable parameters of the frame encoder, the rest and the total."""

    def count(module):
        return sum(p.numel() for p in module.parameters() if p.requires_grad)

    encoder = count(model.encoder)
    total = count(model)
    return {"encoder": encoder, "rest": total - encoder, "total": total}
