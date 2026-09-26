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
"""

from dataclasses import asdict, dataclass

import torch
import torchvision
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

from agentzero.data.controller import BUTTON_NAMES, STICK_NAMES
from agentzero.data.dataset import HEIGHT, WIDTH
from agentzero.idm.actions import BUTTON_THRESHOLD, GYRO_BINS, GYRO_NAMES, STICK_BINS
from agentzero.idm.audio import COLUMNS_PER_FRAME, MEL_BANDS

CLIP_LEN = 64
"""Frames per window (about 2.1 s at 30 fps)."""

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

LOSS_WEIGHTS = {"buttons": 4.0, "sticks": 1.0, "gyro": 0.5}
"""Weight of each group's loss (a per-button or per-axis mean) in the total.

Chosen so that each group adds about 1 to the total when the model knows
nothing but how often each class occurs (on the training split): 0.24 per
button (binary cross-entropy with :data:`POS_WEIGHT_CAP`), 1.25 per stick
axis (a resting right stick is easy, the left one is not) and 2.6 per gyro
axis (21 bins, all in use)."""

POS_WEIGHT_CAP = 10.0
"""Largest weight of a button's pressed frames in its loss. Each button's
weight is ``not pressed / pressed`` frames on the training split, so rare
buttons count as much as frequent ones, capped so that a handful of presses
cannot dominate; at least 1."""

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

    def forward(self, frames: torch.Tensor) -> torch.Tensor:
        """uint8 ``[B, T, 3, H, W]`` -> ``[B, T, out_dim]``."""
        b, t = frames.shape[:2]
        x = frames.permute(0, 2, 1, 3, 4).float().div_(255)  # [B, 3, T, H, W]
        normed = (x - self.mean) / self.std
        if self.motion:  # each frame minus the previous one (0 for the first)
            diff = torch.zeros_like(x)
            diff[:, :, 1:] = (x[:, :, 1:] - x[:, :, :-1]) * DIFF_SCALE
            normed = torch.cat([normed, diff], 1)  # [B, 6, T, H, W]
        x = normed.contiguous(memory_format=torch.channels_last_3d)
        x = self.stem(x)  # [B, 64, T, H/2, W/2]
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
            ``buttons`` ``[B, T, 22]``, ``sticks`` ``[B, T, 4, STICK_BINS]``
            and ``gyro`` ``[B, T, 3, GYRO_BINS]`` logits.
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
        x = self.transformer(x + self.position[:, :t])
        heads = self.heads
        return {
            "buttons": heads["buttons"](x),
            "sticks": torch.stack([heads[n](x) for n in STICK_NAMES], -2),
            "gyro": torch.stack([heads[n](x) for n in GYRO_NAMES], -2),
        }


def idm_loss(
    outputs: dict[str, torch.Tensor],
    targets: dict[str, torch.Tensor],
    mask: torch.Tensor,
    pos_weight: torch.Tensor | None = None,
) -> dict[str, torch.Tensor]:
    """The training loss, averaged over frames with controller reports.

    Buttons: binary cross-entropy averaged over the 22 buttons. Sticks and
    gyro: cross-entropy over the bins, averaged over the axes. So each
    group's loss is per button or per axis, whatever the batch size and
    number of frames; the total is their sum weighted by
    :data:`LOSS_WEIGHTS`.

    Args:
        outputs: :meth:`IDM.forward`'s logits.
        targets: :func:`~agentzero.idm.actions.targets` of the same clips.
        mask: bool ``[B, T]``, frames with controller reports.
        pos_weight: float ``[22]``, weight of each button's pressed frames
            (:func:`button_pos_weight`); None weighs them as 1.

    Returns:
        ``total`` and each group's loss (scalars).
    """
    weight = mask.float()
    frames = weight.sum().clamp(min=1.0)
    bce = F.binary_cross_entropy_with_logits(
        outputs["buttons"].float(),
        targets["buttons"],
        reduction="none",
        pos_weight=pos_weight,
    ).mean(-1)
    losses = {"buttons": (bce * weight).sum() / frames}
    for group in ("sticks", "gyro"):
        logits = outputs[group].float()
        ce = F.cross_entropy(
            logits.flatten(0, -2), targets[group].flatten(), reduction="none"
        ).view(targets[group].shape)
        losses[group] = (ce.mean(-1) * weight).sum() / frames
    losses["total"] = sum(LOSS_WEIGHTS[k] * losses[k] for k in LOSS_WEIGHTS)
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
