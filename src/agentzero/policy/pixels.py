"""The pixel policy's own image encoder and its frames (ev12, the user's call
of 10-09).

Every window policy through ev11 read the scene through parts trained apart
and frozen: the IDM's tokens (built to read actions from motion), the state
encoder's features and its object slots, computed once. The user: the policy
and the IDM read different things, and our frames hold far more than an
encoder pretrained elsewhere has learned. A pixel policy
(``EventConfig.pixels``) reads the frames themselves:

- **The frames**: 10 a second (every :data:`EVERY` of the labels' 30, each
  window's newest frame its last), at :data:`PIXEL_SIZE` (360p, the user's
  floor: at 448 x 252 the HUD's weapon icons blur, which a person could not
  read either), decoded on the fly from the corpus's own 720p30 files
  through the Dropbox mount, whose cache keeps them after the first epoch
  (no derived copies: no proxies, no larger frame store). An ffmpeg a clip
  (:func:`decode_command`) keeps every third frame, scales it with
  swscale's bilinear filter (as torchcodec's ``Resize``) to planar 4:4:4
  (a 720p source's chroma is 640 x 360 already), and :func:`rgb_frames`
  makes it RGB on the training's device with BT.601's limited range, the
  matrix of live play's frames (:func:`~agentzero.policy.play.yuyv_to_rgb`),
  so that a frame reads alike in training and live whatever its source's
  tag says.
- **The encoder** (:class:`FrameEncoder`): a ResNet-18 trunk
  (:data:`TRUNKS`), from ImageNet's weights (its batch norms' statistics
  kept, as the IDM's: a clip's frames are nearly alike, no batch to estimate
  them from) or from nothing (group norms), whose last map (12 x 20 cells)
  is read cell by cell (a 1 x 1 convolution to :data:`CELL_CHANNELS`, the
  cells in order, a linear map to the policy's width), since where things
  are on the screen matters for aiming, which a pooled vector would lose.
  Every layer trains, by the 60-frame loss.
- **Clips** (:class:`Clip`, :func:`epoch_clips`): a step reads a few clips
  of ``length`` frames (20 s by default) and encodes each frame once; every
  window of ``context`` frames inside a clip reads those encodings
  (:func:`clip_windows`). An epoch tiles each track with clips from a
  random offset and phase (which third of the frames), so that each frame is
  encoded once an epoch and the windows a clip's edges cut change from one
  epoch to the next. :class:`ClipReader` decodes the next clips meanwhile,
  an ffmpeg each on a core of its own.

**ev13** (the user's design of 10-11) reads denser, with position and
motion:

- **The trunk at stride 16** (``resnet18-s16``): ResNet-18's last stage
  dilated instead of strided (:func:`dilate_last_stage`, DeepLab's atrous
  trick; torchvision's ``replace_stride_with_dilation`` refuses its basic
  blocks), 23 x 40 cells of 512 channels at 360p, every second cell of which
  is the strided trunk's own map; or cut after its third stage
  (``resnet18-l3``, 256 channels at the same stride, as CS:GO's agent cut
  its EfficientNet early).
- **Motion from several frames** (``frames`` 3): the first convolution reads
  the frame and its two differences at 30 a second (``t - (t - 1)`` and
  ``(t - 1) - (t - 2)``), their weights at zero to start with, so the
  encoder starts as ev12's on one frame; the decoder hands over the two
  frames before every position (:class:`Clip`'s ``frames``).
- **Position**: a learned 2D embedding added to the cells
  (:attr:`FrameEncoder.position`); each position's token still flattens
  the whole grid (16 channels a cell, no pooling), and the newest frame of
  a window is also read by :class:`CellReader`'s learned queries
  (``reader``: 32 tokens, cross-attention over its cells, each projected to
  the policy's width), which join the window at its newest position
  (:meth:`~agentzero.policy.events.EventPolicy.window_read`).
"""

import math
import os
import subprocess
from collections import deque
from collections.abc import Callable, Iterable, Iterator
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

from agentzero.policy.around import RAYS, standing
from agentzero.state.store import EVERY

PIXEL_SIZE = (360, 640)
"""Height and width the frames are read at: 360p, the user's floor (10-09);
the trunks' last map is then 12 x 20 cells."""

FPS = 30.0
"""The labels' frames a second, and the sources'."""

CELL_CHANNELS = 16
"""Channels each cell of the last map is read with (12 x 20 cells: 3,840
numbers a frame into the token's linear map)."""

CHECKPOINT_FRAMES = 32
"""Frames encoded at once while training, their activations recomputed in
the backward pass (the encoder's memory then holds one such chunk), and
without gradients (inference: the first convolution's output alone is 7 MB
a frame)."""

MEAN = (0.485, 0.456, 0.406)
STD = (0.229, 0.224, 0.225)
"""The frames' normalisation (ImageNet's, which the trunks may start from)."""

TRUNKS = ("resnet18", "resnet18-half", "resnet18-s16", "resnet18-l3")
"""The encoders' trunks (``EventConfig.pixels``): torchvision's ResNet-18
(from ImageNet's weights, or from nothing with group norms), a ResNet-18
of half its width (from nothing only: a quarter of the work), and ev13's
ResNet-18 at stride 16: its last stage dilated (``resnet18-s16``) or cut
off (``resnet18-l3``)."""

TRUNK_STRIDES = {
    "resnet18": 32,
    "resnet18-half": 32,
    "resnet18-s16": 16,
    "resnet18-l3": 16,
}
"""Each trunk's stride: its last map has one cell a ``stride`` x ``stride``
square of the frame."""

READER_HEADS = 8
"""Heads of :class:`CellReader`'s attention."""

SEEK_SLACK_S = 0.005
"""Seconds before a frame's time a decoder is asked to start at: ffmpeg keeps
the frames from that time on, so the frame itself comes first (its time
rounded to microseconds may fall after it)."""


def group_norm(channels: int) -> nn.GroupNorm:
    """The norm of a trunk trained from nothing: a clip's frames are nearly
    alike, so batch statistics would be a few scenes'."""
    return nn.GroupNorm(min(32, channels // 4), channels)


def make_trunk(
    name: str, imagenet: bool = False, pretrained: bool = True
) -> tuple[nn.Module, int]:
    """A trunk to its last map (stride 32) and that map's channels: with
    ``imagenet`` ImageNet's (batch norms), its weights loaded when
    ``pretrained`` (not when a checkpoint's replace them), else with group
    norms from nothing."""
    from torchvision import models

    if name in ("resnet18", "resnet18-s16", "resnet18-l3"):
        if imagenet:
            weights = models.ResNet18_Weights.IMAGENET1K_V1 if pretrained else None
            net = models.resnet18(weights=weights)
        else:
            net = models.resnet18(weights=None, norm_layer=group_norm)
        if name == "resnet18-l3":  # cut after the third stage
            return nn.Sequential(*list(net.children())[:-3]), 256
        if name == "resnet18-s16":
            dilate_last_stage(net)
        return nn.Sequential(*list(net.children())[:-2]), 512
    if name == "resnet18-half":
        if imagenet:
            raise ValueError("a half-width ResNet-18 has no ImageNet weights")
        return _half_resnet18(), 256
    raise ValueError(f"no image encoder {name!r}: {TRUNKS}")


def dilate_last_stage(net: nn.Module) -> None:
    """A torchvision ResNet-18's last stage at its input's stride (16 for
    32): its first block's strided convolution and shortcut at stride 1 and
    every convolution after them dilated by 2, so that each sees the cells
    it saw before (DeepLab's atrous trick, as torchvision dilates its
    bottleneck blocks); with the same weights, every second cell of the map
    is the strided trunk's."""
    first, second = net.layer4
    first.conv1.stride = (1, 1)
    first.downsample[0].stride = (1, 1)
    for conv in (first.conv2, second.conv1, second.conv2):
        conv.dilation, conv.padding = (2, 2), (2, 2)


class EvenOddToken(nn.Module):
    """A dense map's token (ev13, stride 16): its cells' ``channels``
    numbers each read by a linear map to ``width`` (no pooling), the even
    cells (every second row and column: the strided trunk's own,
    :func:`dilate_last_stage`) through a layer norm and a linear map of
    their own, the others through another whose map starts at zero, summed:
    a stride-32 policy's token map (``LayerNorm`` and ``Linear`` over its
    cells) is the even cells' as it is, so that a warm start from it reads
    as it did (``pixel_train --init``), and the other cells' part learns."""

    def __init__(self, channels: int, grid: tuple[int, int], width: int):
        super().__init__()
        even = torch.zeros(channels, *grid, dtype=torch.bool)
        even[:, ::2, ::2] = True
        self.register_buffer(
            "even", torch.nonzero(even.flatten())[:, 0], persistent=False
        )
        self.register_buffer(
            "odd", torch.nonzero(~even.flatten())[:, 0], persistent=False
        )
        n, m = len(self.even), len(self.odd)
        self.even_out = nn.Sequential(nn.LayerNorm(n), nn.Linear(n, width))
        self.odd_out = nn.Sequential(nn.LayerNorm(m), nn.Linear(m, width))
        nn.init.zeros_(self.odd_out[1].weight)
        nn.init.zeros_(self.odd_out[1].bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """``[N, channels * rows * cols]`` (channel-major) -> ``[N, width]``."""
        return self.even_out(x[:, self.even]) + self.odd_out(x[:, self.odd])


def rms_normed(x: torch.Tensor) -> torch.Tensor:
    """``x`` with a root mean square of 1 over its last dimension."""
    return x / x.square().mean(-1, keepdim=True).clamp(min=1e-6).sqrt()


class CellReader(nn.Module):
    """``queries`` learned queries reading a frame's cells (``[N, channels,
    rows, cols]``, their position embedded) by cross-attention, each cell
    projected to ``width`` first (a layer norm and a linear map), then a
    feed-forward block: ``[N, queries, width]`` (ev13's newest-frame
    tokens).

    ``normed``: the queries and keys at unit root mean square, so that no
    logit is over the root of a head's width (8) and the attention cannot
    narrow until no gradient comes through it, a layer norm on the tokens,
    and all of it in single precision. ev13's own had none of it (kept for
    its checkpoints): by its first epoch each query was on one of the 920
    cells, the tokens 7,000 long and 99.9% the same for every picture, for
    good. That alone does not keep a reader alive: see :class:`RunningNorm`."""

    def __init__(
        self,
        channels: int,
        width: int,
        queries: int,
        heads: int = READER_HEADS,
        normed: bool = False,
    ):
        super().__init__()
        self.heads = heads
        self.normed = normed
        self.project = nn.Sequential(nn.LayerNorm(channels), nn.Linear(channels, width))
        self.queries = nn.Parameter(torch.randn(queries, width) * 0.02)
        self.norm = nn.LayerNorm(width)
        self.q = nn.Linear(width, width)
        self.kv = nn.Linear(width, 2 * width)
        self.out = nn.Linear(width, width)
        self.mlp = nn.Sequential(
            nn.LayerNorm(width),
            nn.Linear(width, 4 * width),
            nn.GELU(),
            nn.Linear(4 * width, width),
        )
        self.last = nn.LayerNorm(width) if normed else nn.Identity()

    def parts(self, cells: torch.Tensor) -> tuple[torch.Tensor, ...]:
        """The attention's queries ``[N, heads, queries, d]``, and its keys
        and values ``[N, heads, cells, d]``."""
        kv = self.kv(self.project(cells.flatten(2).transpose(1, 2)))
        k, v = kv.unflatten(-1, (2, self.heads, -1)).permute(2, 0, 3, 1, 4)
        q = self.q(self.norm(self.queries)).unflatten(-1, (self.heads, -1))
        q = q.transpose(0, 1)[None].expand(cells.shape[0], -1, -1, -1).to(k.dtype)
        if self.normed:
            q, k = rms_normed(q), rms_normed(k)
        return q, k, v

    def weights(self, cells: torch.Tensor) -> torch.Tensor:
        """float ``[N, heads, queries, cells]``: where each query looks."""
        q, k, _ = self.parts(cells)
        return torch.softmax((q @ k.mT).float() / k.shape[-1] ** 0.5, -1)

    def forward(self, cells: torch.Tensor) -> torch.Tensor:
        if not self.normed:
            return self.read(cells)
        with torch.autocast(cells.device.type, enabled=False):
            return self.read(cells.float())

    def read(self, cells: torch.Tensor) -> torch.Tensor:
        a = F.scaled_dot_product_attention(*self.parts(cells))
        x = self.queries + self.out(a.transpose(1, 2).flatten(2))
        return self.last(x + self.mlp(x))


class RunningNorm(nn.Module):
    """Codes ``[..., *shape]`` with the mean of all pictures taken off each of
    their numbers and at unit variance over the pictures, by running
    statistics (no gradient through them; the same in training and in play).

    A new reader's tokens are noise to a policy that has learnt the rest, and
    the shortest way down for its loss is to have them say the same of every
    picture: with its attention and its length held (:class:`CellReader`,
    ``normed``) ev13's was one vector again 200 steps after it was put in
    (common share 0.83, 0.95, 0.996; its gradient a seventh). What is taken
    off here cannot be got rid of so: the policy can only learn to use it or
    not to look."""

    KEEP = 0.98
    """What the statistics keep of themselves a step, once they have seen
    some."""

    def __init__(self, *shape: int):
        super().__init__()
        self.register_buffer("mean", torch.zeros(shape))
        self.register_buffer("var", torch.ones(shape))
        self.register_buffer("seen", torch.zeros(()))

    def forward(self, x: torch.Tensor, see: bool = True) -> torch.Tensor:
        """``x`` normed; ``see``: these pictures count in the statistics."""
        with torch.autocast(x.device.type, enabled=False):
            x = x.float()
            if see and self.training and torch.is_grad_enabled():
                self.see(x.detach().flatten(0, -1 - self.mean.dim()))
            return (x - self.mean) / (self.var + 1e-6).sqrt()

    @torch.no_grad()
    def see(self, x: torch.Tensor) -> None:
        """The statistics with another batch ``[N, *shape]``."""
        keep = torch.clamp(self.seen / (self.seen + 1), max=self.KEEP)
        mean = x.mean(0)
        self.mean.lerp_(mean, 1 - keep)
        self.var.lerp_((x - self.mean).square().mean(0), 1 - keep)
        self.seen += 1


def _half_resnet18() -> nn.Module:
    """ResNet-18's layers with half their channels (32 to 256), group norms."""
    from torchvision.models.resnet import BasicBlock

    def stage(inp: int, out: int, stride: int) -> nn.Sequential:
        down = None
        if stride != 1 or inp != out:
            down = nn.Sequential(
                nn.Conv2d(inp, out, 1, stride, bias=False), group_norm(out)
            )
        return nn.Sequential(
            BasicBlock(inp, out, stride, down, norm_layer=group_norm),
            BasicBlock(out, out, norm_layer=group_norm),
        )

    return nn.Sequential(
        nn.Conv2d(3, 32, 7, 2, 3, bias=False),
        group_norm(32),
        nn.ReLU(inplace=True),
        nn.MaxPool2d(3, 2, 1),
        stage(32, 32, 1),
        stage(32, 64, 2),
        stage(64, 128, 2),
        stage(128, 256, 2),
    )


class FrameEncoder(nn.Module):
    """A frame (uint8 RGB ``[N, 3, H, W]``, any size, read at the encoder's
    ``size``; with ``frames`` above 1, a position's frames ``[N, frames, 3,
    H, W]``, oldest first, the newest the frame it encodes) to the policy's
    token ``[N, width]``, and with a ``reader`` its newest-frame tokens too:
    ``[N, (1 + reader) * width]``, the token first (see the module docs).
    Batch norms (an ImageNet trunk's) always keep their statistics; their
    scale and shift still train."""

    def __init__(
        self,
        width: int,
        size: tuple[int, int] = PIXEL_SIZE,
        trunk: str = "resnet18",
        imagenet: bool = False,
        pretrained: bool = True,
        frames: int = 1,
        reader: int = 0,
        position: bool = False,
        motion_scale: float = 1.0,
        reader_normed: bool = False,
    ):
        super().__init__()
        self.size = tuple(size)
        self.frames = frames
        self.motion_scale = motion_scale
        self.width = width
        self.trunk, channels = make_trunk(trunk, imagenet, pretrained)
        self.channels = channels
        if frames > 1:  # the frame, then its differences: those weights at zero
            old = self.trunk[0]
            stem = nn.Conv2d(
                3 * frames,
                old.out_channels,
                old.kernel_size,
                old.stride,
                old.padding,
                bias=old.bias is not None,
            )
            with torch.no_grad():
                stem.weight.zero_()
                stem.weight[:, :3] = old.weight
            self.trunk[0] = stem
        self.trunk.to(memory_format=torch.channels_last)
        stride = TRUNK_STRIDES[trunk]
        self.grid = (-(-self.size[0] // stride), -(-self.size[1] // stride))
        cells = self.grid[0] * self.grid[1]
        self.position = None
        if position:  # a learned 2D position embedding on the cells, from zero
            self.position = nn.Parameter(torch.zeros(1, channels, *self.grid))
        self.cells = nn.Conv2d(channels, CELL_CHANNELS, 1)
        if stride < 32:  # the strided trunk's own cells apart from the others
            self.out = EvenOddToken(CELL_CHANNELS, self.grid, width)
        else:
            self.out = nn.Sequential(
                nn.LayerNorm(CELL_CHANNELS * cells),
                nn.Linear(CELL_CHANNELS * cells, width),
            )
        self.reader = None
        if reader:
            self.reader = CellReader(channels, width, reader, normed=reader_normed)
        self.rays = None  # its map of what is round the player (policy.around)
        self.register_buffer("mean", torch.tensor(MEAN).view(1, 3, 1, 1) * 255)
        self.register_buffer("std", torch.tensor(STD).view(1, 3, 1, 1) * 255)

    @property
    def outputs(self) -> int:
        """Numbers an encoding holds: the token, the reader's tokens and the
        picture's map (:class:`~agentzero.policy.around.Rays`)."""
        tokens = self.width * (1 + (len(self.reader.queries) if self.reader else 0))
        return tokens + (0 if self.rays is None else RAYS)

    def train(self, mode: bool = True):
        super().train(mode)
        for module in self.modules():
            if isinstance(module, nn.BatchNorm2d):
                module.eval()
        return self

    def normed(self, frames: torch.Tensor) -> torch.Tensor:
        """uint8 ``[N, 3, H, W]`` -> float at the encoder's size, ImageNet's
        normalisation."""
        x = frames.float()
        if tuple(x.shape[-2:]) != self.size:
            x = F.interpolate(x, size=self.size, mode="bilinear", antialias=True)
        return (x - self.mean) / self.std

    def stem_input(self, frames: torch.Tensor) -> torch.Tensor:
        """The first convolution's input: the frame normalised, and with
        ``frames`` above 1 its differences from the frame before each
        (newest first: ``t - (t - 1)``, ``(t - 1) - (t - 2)``)."""
        if self.frames == 1:
            return self.normed(frames)
        n = frames.shape[0]
        x = self.normed(frames.flatten(0, 1)).unflatten(0, (n, self.frames))
        diffs = [
            (x[:, k] - x[:, k - 1]) * self.motion_scale
            for k in range(self.frames - 1, 0, -1)
        ]
        return torch.cat([x[:, -1], *diffs], 1)

    def encode(self, frames: torch.Tensor) -> torch.Tensor:
        """``[N, 3, H, W]`` (or ``[N, frames, 3, H, W]``) uint8 -> ``[N,
        outputs]``."""
        return self.read(self.cells_of(frames), frames)

    def cells_of(self, frames: torch.Tensor) -> torch.Tensor:
        """The trunk's map ``[N, channels, rows, cols]`` of frames as
        :meth:`encode` takes them."""
        x = self.stem_input(frames).contiguous(memory_format=torch.channels_last)
        return self.trunk(x)

    def read(self, x: torch.Tensor, frames: torch.Tensor | None = None) -> torch.Tensor:
        """The encodings ``[N, outputs]`` of the trunk's maps, and of the frames
        they are of where its own map measures how the camera turned."""
        cells = x
        if self.position is not None:
            x = x + self.position.to(x.dtype)
        token = self.out(self.cells(x).flatten(1).float())
        newest = None if self.reader is None else self.reader(x).to(token.dtype)
        out = [token] if newest is None else [token, newest.flatten(1)]
        if self.rays is not None:
            if frames is not None and self.frames == 1:
                frames = None
            out.append(self.rays(cells, token, frames).to(token.dtype))
        return torch.cat(out, 1)

    @torch.no_grad()
    def looks(self, frames: torch.Tensor) -> torch.Tensor:
        """float ``[N, heads, queries, cells]``: where the reader's queries
        look on frames as :meth:`encode` takes them."""
        x = self.cells_of(frames)
        if self.position is not None:
            x = x + self.position.to(x.dtype)
        return self.reader.weights(x)

    def forward(
        self, frames: torch.Tensor, grad: torch.Tensor | None = None
    ) -> torch.Tensor:
        """``[..., 3, H, W]`` (``[..., frames, 3, H, W]``) uint8 -> ``[...,
        outputs]``, :data:`CHECKPOINT_FRAMES` positions at a time, recomputed
        in the backward pass while training; ``grad`` (bool ``[...]``) names
        the positions whose encodings take gradients, the others encoded
        without (a quarter of the work: the encoder learns from that share
        of the frames a step, the transformer still reads them all). Each
        chunk's positions are taken from ``frames`` as they are (a view whose
        positions share frames, :func:`position_frames`, is never copied
        whole)."""
        each = 3 if self.frames == 1 else 4
        lead = frames.shape[:-each]
        count = math.prod(lead)

        def take(index: torch.Tensor) -> torch.Tensor:
            if len(lead) == 1:
                return frames[index]
            return frames[torch.unravel_index(index, lead)]

        everything = torch.arange(count, device=frames.device)
        if not (self.training and torch.is_grad_enabled()):
            return self.chunked(take, everything).view(*lead, -1)
        if grad is None:
            return self.recomputed(take, everything).view(*lead, -1)
        grad = grad.reshape(-1).to(frames.device)
        taking = torch.nonzero(grad)[:, 0]
        others = torch.nonzero(~grad)[:, 0]
        with torch.no_grad():
            still = self.chunked(take, others)
        moving = self.recomputed(take, taking)
        out = moving.new_zeros(count, moving.shape[-1])
        out = out.index_copy(0, others, still.to(moving.dtype))
        return out.index_copy(0, taking, moving).view(*lead, -1)

    def taken(self, take, index: torch.Tensor) -> torch.Tensor:
        """The encodings of the positions ``index`` (``take`` gives their
        frames)."""
        return self.encode(take(index))

    def chunked(self, take, index: torch.Tensor) -> torch.Tensor:
        """The positions ``index`` -> ``[len(index), outputs]`` a chunk at a
        time (``take`` gives their frames)."""
        if not len(index):
            return self.cells.weight.new_zeros(0, self.outputs)
        return torch.cat(
            [
                self.taken(take, index[a : a + CHECKPOINT_FRAMES])
                for a in range(0, len(index), CHECKPOINT_FRAMES)
            ]
        )

    def recomputed(self, take, index: torch.Tensor) -> torch.Tensor:
        """The positions ``index`` -> ``[len(index), outputs]`` with
        gradients, each chunk's activations recomputed (and its frames taken
        again) in the backward pass."""
        if not len(index):
            return self.cells.weight.new_zeros(0, self.outputs)
        return torch.cat(
            [
                checkpoint(
                    self.taken,
                    take,
                    index[a : a + CHECKPOINT_FRAMES],
                    use_reentrant=False,
                )
                for a in range(0, len(index), CHECKPOINT_FRAMES)
            ]
        )


FIGURE = (0.5, 0.63, 0.1, 0.24)
"""Where the player's own figure is in a frame: its middle and its half
width and height, of the frame's (the camera keeps it there)."""


def without_figure(frames: torch.Tensor) -> torch.Tensor:
    """Frames (uint8 ``[..., 3, H, W]``) with the player's own figure gone
    (:data:`FIGURE`): the place filled from what is round it, blurred past
    telling, its edge soft. The figure's pose says what the player is doing,
    and what the player is doing says most of what comes next."""
    x = frames.flatten(0, -4).float()
    h, w = x.shape[-2:]
    ys = torch.linspace(0, 1, h, device=x.device)[:, None]
    xs = torch.linspace(0, 1, w, device=x.device)[None]
    cx, cy, rx, ry = FIGURE
    off = (((xs - cx) / rx) ** 2 + ((ys - cy) / ry) ** 2).sqrt()
    gone = ((1.15 - off) / 0.15).clamp(0, 1)[None, None]
    # the mean of what is round it within a fifth of the frame's height, the
    # figure left out, at a quarter of the size
    seen = F.interpolate((gone == 0).float(), size=(h // 4, w // 4), mode="area")
    small = F.interpolate(x * (gone == 0), size=(h // 4, w // 4), mode="area")
    k = h // 20 * 2 + 1
    mean = [F.avg_pool2d(v, k, 1, k // 2) for v in (small, seen)]
    mean = [F.avg_pool2d(v, k, 1, k // 2) for v in mean]
    fill = F.interpolate(mean[0] / mean[1].clamp(min=1e-3), (h, w), mode="bilinear")
    out = x * (1 - gone) + fill * gone
    return out.round().clamp(0, 255).to(torch.uint8).view(frames.shape)


HUD_CORNERS = (
    (0.0, 0.0, 0.27, 0.31),
    (0.8, 0.0, 1.0, 0.27),
    (0.0, 0.82, 0.12, 1.0),
)
"""The HUD's corners of a frame (left, top, right, bottom, of its width and
height): the clock, the eggs and the weapons; the special; the signals."""


def corner_boxes(h: int, w: int) -> list[tuple[slice, slice]]:
    """:data:`HUD_CORNERS` as rows and columns of a frame of ``h`` x ``w``."""
    return [
        (slice(round(t * h), round(b * h)), slice(round(a * w), round(c * w)))
        for a, t, c, b in HUD_CORNERS
    ]


def without_hud_(rgb: torch.Tensor) -> torch.Tensor:
    """Frames (uint8 ``[N, 3, H, W]``) without a HUD, in place: each of its
    corners (:data:`HUD_CORNERS`) covered by the scene beside it, the other
    way round, so that the picture goes on across the edge as if nothing had
    been there.

    The game's practice mode shows no clock, no eggs and no weapons, and in
    the top players' videos a picture without them is one in which nobody can
    move yet. ev13 stood still there and was taken for a copycat: on the six
    practice plays of 10-12 its chance of a push was 0.25, and 0.63 with a
    wave's corners pasted on the same pictures; on a player's wave, still,
    0.87 and with its corners wiped 0.31."""
    h, w = rgb.shape[-2:]
    soft = h // 15
    fade = torch.linspace(1, 0, soft + 2, device=rgb.device)[1:-1, None]
    for ys, xs in corner_boxes(h, w):
        n = xs.stop - xs.start
        beside = (
            slice(xs.stop, xs.stop + n) if xs.start == 0 else slice(w - 2 * n, w - n)
        )
        top = ys.start == 0  # its open edge fades into the scene: no seam to know it by
        edge = (
            slice(ys.stop, ys.stop + soft) if top else slice(ys.start - soft, ys.start)
        )
        share = fade if top else fade.flip(0)
        for part in rgb.split(256):
            part[..., ys, xs] = part[..., ys, beside].flip(-1)
            over = part[..., edge, beside].flip(-1) * share
            over += part[..., edge, xs] * (1 - share)
            part[..., edge, xs] = over.round().to(torch.uint8)
    return rgb


def mirror_(rgb: torch.Tensor, hud: bool = True) -> torch.Tensor:
    """Frames (uint8 ``[N, 3, H, W]``) mirrored left to right in place, the
    HUD (:data:`HUD_CORNERS`) as it was: its words and the weapons' icons
    read as ever, the stage and everybody on it the other way round; without
    ``hud``, none (:func:`without_hud_`). The keys that go with them have the
    stick's and the camera's x the other way
    (:func:`agentzero.policy.pixel_train.mirror_labels`)."""
    boxes = corner_boxes(*rgb.shape[-2:])
    for part in rgb.split(64):  # a piece at a time: a clip is 400 MB
        kept = [part[..., ys, xs].clone() for ys, xs in boxes] if hud else []
        without_hud_(part)  # else its mirror image shows beside the corners
        part.copy_(part.flip(-1))
        for (ys, xs), was in zip(boxes, kept):
            part[..., ys, xs] = was
    return rgb


def tint_(rgb: torch.Tensor, gen: torch.Generator) -> torch.Tensor:
    """Frames (uint8 ``[N, 3, H, W]``) in one light of their own, in place:
    all of them with the same hue turned by up to 25 degrees, 0.7 to 1.3 of
    their saturation and 0.8 to 1.2 of their contrast and brightness."""
    turn, satur, contrast, bright = (2 * torch.rand(4, generator=gen) - 1).tolist()
    angle = math.radians(25 * turn)
    one, grey = torch.eye(3), torch.tensor([0.299, 0.587, 0.114]).expand(3, 3)
    third, skew = torch.full((3, 3), 1 / 3), torch.zeros(3, 3)
    skew[0, 2] = skew[1, 0] = skew[2, 1] = 3**-0.5
    hue = math.cos(angle) * one + (1 - math.cos(angle)) * third
    hue = hue + math.sin(angle) * (skew - skew.T)
    satur = 1 + 0.3 * satur
    matrix = (satur * one + (1 - satur) * grey) @ hue
    gain = (1 + 0.2 * contrast) * (1 + 0.2 * bright)
    shift = 110 * (1 + 0.2 * bright) - 110 * gain
    matrix = (matrix * gain).to(rgb.device)
    for part in rgb.split(64):
        x = torch.einsum("ij,njhw->nihw", matrix, part.float()) + shift
        part.copy_(x.round().clamp(0, 255).to(torch.uint8))
    return rgb


def clip_windows(tokens: torch.Tensor, length: int, stride: int = 1) -> torch.Tensor:
    """A clip's tokens ``[B, L, width]`` as its windows ``[B, W, length,
    width]``, the ``W = (L - length) // stride + 1`` windows of ``length``
    frames every ``stride`` frames, the first from the clip's first frame
    (views: each frame encoded once for all the windows that read it)."""
    return tokens.unfold(1, length, stride).movedim(-1, 2)


SHORTEST = 3
"""The fewest positions a window is cut to (:func:`cut_context`)."""


def cut_context(context: int, share: float, gen: torch.Generator) -> int:
    """How many positions the windows of a training step have: all ``context`` or, in
    a ``share`` of the steps, as few as at some moment of a game's first seconds,
    when live play has seen no more (:data:`SHORTEST` and up). Always taught with
    eight seconds behind it, the memory of what is round the player said for the first
    six of every game that there was no water anywhere."""
    if share <= 0 or torch.rand((), generator=gen) >= share:
        return context
    return int(torch.randint(SHORTEST, context, (), generator=gen))


def position_frames(frames: torch.Tensor, every: int, count: int) -> torch.Tensor:
    """Consecutive frames ``[..., N, 3, H, W]`` (30 a second) as positions of
    ``count`` frames each, every ``every``-th: ``[..., P, count, 3, H, W]``
    (``P = (N - count) // every + 1``), position ``j`` the frames ``every * j``
    to ``every * j + count - 1``, oldest first (a view: no copy when
    ``every`` is ``count``)."""
    dim = frames.dim() - 4
    return frames.unfold(dim, count, every).movedim(-1, dim + 1)


def rgb_frames(
    planes: torch.Tensor, chunk: int = 16, inplace: bool = False
) -> torch.Tensor:
    """Planar YUV 4:4:4 frames (uint8 ``[..., 3, H, W]``, limited range, as
    :func:`decode_command` writes them) as RGB (uint8, the same shape) on
    their device, by BT.601's matrix to full range, as
    :func:`~agentzero.policy.play.yuyv_to_rgb` makes live play's frames;
    ``chunk`` frames at a time (a frame's float planes are 2.8 MB, and the
    conversion holds about four times that); with
    ``inplace``, into ``planes`` themselves (a contiguous tensor)."""
    lead = planes.shape[:-3]
    flat = planes.reshape(-1, *planes.shape[-3:])
    out = flat if inplace else torch.empty_like(flat)
    for a in range(0, len(flat), chunk):
        x = flat[a : a + chunk].float()
        y = (x[:, 0] - 16) * (255 / 219)
        u = (x[:, 1] - 128) * (255 / 224)
        v = (x[:, 2] - 128) * (255 / 224)
        rgb = torch.stack(
            [y + 1.402 * v, y - 0.344136 * u - 0.714136 * v, y + 1.772 * u], 1
        )
        out[a : a + chunk] = rgb.round_().clamp_(0, 255).to(torch.uint8)
    return out.view(*lead, *planes.shape[-3:])


def decode_command(
    path: str | Path,
    start_s: float,
    frames: int,
    every: int = EVERY,
    size: tuple[int, int] = PIXEL_SIZE,
) -> list[str]:
    """An ffmpeg that writes ``frames`` frames of ``path`` to its output, the
    frame at ``start_s`` (a frame's time) first, then every ``every``-th
    after it, each at ``size`` (swscale's bilinear filter) in planar YUV
    4:4:4 (uint8 ``[3, H, W]`` a frame), on one core."""
    height, width = size
    scale = f"scale={width}:{height}:flags=bilinear,format=yuv444p"
    chain = scale if every == 1 else f"select=not(mod(n\\,{every})),{scale}"
    return [
        "ffmpeg", "-hide_banner", "-loglevel", "error", "-nostdin",
        "-threads", "1", "-filter_threads", "1",
        "-ss", f"{max(0.0, start_s - SEEK_SLACK_S):.4f}", "-i", str(path),
        "-frames:v", str(frames), "-an", "-sn", "-dn", "-vf", chain,
        "-fps_mode", "passthrough", "-f", "rawvideo", "pipe:1",
    ]  # fmt: skip


DECODER_NICE = 19
"""The decoders' niceness (off Windows): the lowest, so that the desktop and
the studio's capture always come first (the trainer that reads them stays
at its own)."""

WINDOWS_PIPE = 64 << 20
"""Bytes of the pipe a decoder writes to on Windows: with the default one,
each read takes 4 KB under the interpreter's lock, and one decoder gave 23
frames a second against ffmpeg's own 300 (win11, 10-10); with this one, 292."""


def windows_pipe(command: list[str]):
    """``command`` started with its output on a pipe of :data:`WINDOWS_PIPE`
    bytes: the process and the pipe's reading end."""
    import _winapi
    import msvcrt

    read, write = _winapi.CreatePipe(None, WINDOWS_PIPE)
    write_fd = msvcrt.open_osfhandle(write, 0)
    try:
        proc = subprocess.Popen(command, stdout=write_fd, stderr=subprocess.PIPE)
    finally:
        os.close(write_fd)
    return proc, open(msvcrt.open_osfhandle(read, os.O_RDONLY), "rb", buffering=0)


def decode(
    path: str | Path,
    start_s: float,
    frames: int,
    every: int = EVERY,
    size: tuple[int, int] = PIXEL_SIZE,
) -> tuple[np.ndarray, int]:
    """:func:`decode_command`'s frames, uint8 ``[frames, 3, H, W]``, and how
    many the file gave: a source that ends sooner repeats its last frame
    (none: black), as a stream that stops would show it."""
    height, width = size
    each = 3 * height * width
    out = np.empty((frames, 3, height, width), np.uint8)
    view = memoryview(out.reshape(-1))
    command = decode_command(path, start_s, frames, every, size)
    if os.name == "nt":  # Windows: a pipe of its default size is read 4 KB a call
        proc, stdout = windows_pipe(command)
    else:
        command = ["nice", "-n", str(DECODER_NICE), *command]
        proc = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        stdout = proc.stdout
    got = 0
    try:
        while got < len(view):
            n = stdout.readinto(view[got:])
            if not n:
                break
            got += n
    finally:
        stdout.close()
        error = proc.stderr.read().decode(errors="replace").strip()
        proc.stderr.close()
        proc.wait()
    whole = got // each
    if whole == 0 and proc.returncode:
        raise RuntimeError(f"ffmpeg failed on {path} at {start_s:.2f} s: {error}")
    if whole == 0:  # black: Y at 16, U and V at 128
        out[:, 0], out[:, 1:] = 16, 128
    elif whole < frames:
        out[whole:] = out[whole - 1]
    return out, whole


@dataclass(frozen=True)
class Clip:
    """A clip of a track: ``length`` frames from its frame ``first`` (30 a
    second), every ``every``-th; frame ``first + every * j`` is the clip's
    ``j``-th."""

    track: int
    first: int
    length: int
    every: int = EVERY

    def frame(self, j: int | np.ndarray) -> int | np.ndarray:
        """The track's frame (30 a second) of the clip's ``j``-th."""
        return self.first + self.every * j

    def decoded(self, frames: int = 1) -> int:
        """Frames a reader of ``frames`` frames a position decodes, one after
        another, from ``frames - 1`` before the clip's first: every frame
        from there to its last position's."""
        return self.every * (self.length - 1) + frames


def epoch_clips(
    ranges: list[list[tuple[int, int]]],
    length: int,
    rng: np.random.Generator,
    every: int = EVERY,
    margin: int = 2,
) -> list[Clip]:
    """An epoch's clips (see the module docs): each range ``[a, b)`` of each
    track (``ranges[k]``) tiled by clips of ``length`` frames from a random
    phase and offset, the frames before the first clip and after the last
    left out (other ones the next epoch), every frame from ``a + margin`` on
    (the IDM's tokens of a frame take the two before it); the clips in
    order of track and place (shuffle them)."""
    out = []
    for k, track_ranges in enumerate(ranges):
        for a, b in track_ranges:
            phase = int(rng.integers(every))
            grid = (b - (a + margin + phase) + every - 1) // every  # frames on the grid
            offset = int(rng.integers(length))
            for j in range(offset, grid - length + 1, length):
                out.append(Clip(k, a + margin + phase + every * j, length, every))
    return out


class ClipReader:
    """Decodes ``clips`` in order, ``workers`` at a time (an ffmpeg each, on a
    core of its own), at most ``ahead`` more decoded and waiting: iterating
    gives each ``(clip, frames, got)`` (:func:`decode`; a clip whose decoding
    failed twice comes black with ``got`` 0, so a long run goes on past a
    read the mount refused). ``source(clip)`` names its video and the time
    of its first frame there. With ``frames`` above 1 (ev13's motion), each
    position's ``frames - 1`` frames before it too: every frame from there
    on, ``[clip.decoded(frames), 3, H, W]`` (:func:`position_frames` makes
    the positions), ``got`` still the positions whose frames all came (a
    track's first frames, which have none before them in the video, repeat
    its first)."""

    def __init__(
        self,
        clips: Iterable[Clip],
        source: Callable[[Clip], tuple[Path, float]],
        workers: int = 4,
        ahead: int = 4,
        size: tuple[int, int] = PIXEL_SIZE,
        frames: int = 1,
    ):
        self.clips = iter(clips)
        self.source = source
        self.workers = workers
        self.ahead = ahead
        self.size = size
        self.frames = frames

    def read(self, clip: Clip) -> tuple[Clip, np.ndarray, int]:
        path, start_s = self.source(clip)
        count = clip.length if self.frames == 1 else clip.decoded(self.frames)
        for attempt in range(2):
            try:
                if self.frames == 1:
                    frames, got = decode(
                        path, start_s, clip.length, clip.every, self.size
                    )
                    return clip, frames, got
                return (clip, *self.read_motion(path, start_s, clip, count))
            except (OSError, RuntimeError) as error:
                print(f"clip {clip} of {path}: {error}", flush=True)
        frames = np.empty((count, 3, *self.size), np.uint8)
        frames[:, 0], frames[:, 1:] = 16, 128
        return clip, frames, 0

    def read_motion(
        self, path, start_s: float, clip: Clip, count: int
    ) -> tuple[np.ndarray, int]:
        """Every frame from ``frames - 1`` before the clip's first, and the
        positions whose frames all came."""
        before = self.frames - 1
        missing = min(before, max(0, round(-(start_s - before / FPS) * FPS)))
        frames, got = decode(
            path, start_s - (before - missing) / FPS, count - missing, 1, self.size
        )
        if missing:  # nothing before the video's start: its first frame again
            frames = np.concatenate([np.repeat(frames[:1], missing, 0), frames])
            got = got + missing if got else 0
        if got < self.frames:
            return frames, 0
        return frames, min(clip.length, (got - self.frames) // clip.every + 1)

    def __iter__(self) -> Iterator[tuple[Clip, np.ndarray, int]]:
        with ThreadPoolExecutor(self.workers) as pool:
            pending = deque()
            for clip in self.clips:
                pending.append(pool.submit(self.read, clip))
                if len(pending) >= self.workers + self.ahead:
                    yield pending.popleft().result()
            while pending:
                yield pending.popleft().result()


def track_videos(
    names: list[str], corpus_dirs: list[Path], sessions: Path, url: str | None = None
) -> list[tuple[Path | str, float]]:
    """Each track's video and the time of its frame 0 there (frame ``i`` at
    ``start + i / 30``): a corpus job's (``<id>/job-NN``: its index's
    ``video`` in the corpus folder of the first of ``corpus_dirs`` whose
    ``segments.jsonl`` lists it, from its ``start_s``, as the labeller read
    it; with ``url``, ``<url>/<corpus folder's name>/<video>`` on an HTTP
    server instead, :func:`~agentzero.corpus.store.video_url`), a session
    segment's (``<session>/<file>``: the file in ``sessions``, from 0; its
    frames at a constant rate)."""
    from agentzero.corpus.store import read_segments, video_url

    jobs: dict[str, tuple[Path | str, float]] = {}
    for corpus in corpus_dirs:
        for row in read_segments(Path(corpus) / "segments.jsonl"):
            name = f"{row['id']}/job-{row['job']:02d}"
            where = Path(corpus) / row["video"]
            if url:
                where = video_url(url, corpus, row["video"])
            jobs.setdefault(name, (where, float(row["start_s"])))
    out = []
    for name in names:
        if name.endswith((".mkv", ".mp4")):
            out.append((Path(sessions) / name, 0.0))
        elif name in jobs:
            out.append(jobs[name])
        else:
            raise ValueError(f"{name}: in no corpus index of {corpus_dirs}")
    return out


def idm_tokens(data, track: int, frames: np.ndarray, count: int) -> torch.Tensor:
    """float16 ``[*frames.shape, count * d_model]``: the IDM's tokens of the
    ``count`` frames up to each of a track's ``frames`` (oldest first; zeros
    before the track's first frame), from the token cache of ``data`` (an
    :class:`~agentzero.policy.event_train.EventData`, its memory maps or its
    tokens), on the host."""
    rows = np.asarray(frames)[..., None] - np.arange(count - 1, -1, -1)
    before = rows < 0
    rows = np.clip(rows, 0, None)
    if data.token_maps is not None:
        found = torch.from_numpy(np.asarray(data.token_maps[track][rows.reshape(-1)]))
    else:
        base = int(data.offsets[track])
        index = torch.from_numpy(rows.reshape(-1) + base).to(data.tokens.device)
        found = data.tokens[index].cpu()
    found = found.view(*rows.shape, -1).to(torch.float16)
    found[torch.from_numpy(before)] = 0
    return found.flatten(-2)


class WaveTokens:
    """A pixel policy's fused tokens (:meth:`~agentzero.policy.events.EventPolicy.fuse`)
    of the frames of some stretches of a set's tracks, and its weapon head's
    guess at each (-1 without one), on the host (:func:`wave_tokens`): every
    ``every``-th frame (30 a second) of each stretch from its first; with a
    reader (ev13), each frame's newest-frame tokens too, and the weapon
    head's probabilities, which a window's experts are routed by; with a
    motion head, its outputs (the validation's motion loss); with
    ``still_every``, the still view of every so many rows' frames (the
    epoch's start-from-stillness test)."""

    def __init__(self, every: int = 1):
        self.every = every
        self.stretches: dict[int, list[tuple[int, int, int]]] = {}
        """Each track's stretches ``(first, stop, base)``: frame ``first +
        every * j`` at row ``base + j``."""
        self.tokens: torch.Tensor | None = None
        self.weapon: torch.Tensor | None = None
        self.newest: torch.Tensor | None = None
        """bfloat16 ``[rows, reader, d_model]``: each frame's reader tokens."""
        self.rays: torch.Tensor | None = None
        """bfloat16 ``[rows, RAYS]``: each frame's map (a policy with the lessons,
        :mod:`agentzero.policy.around`)."""
        self.weapon_probs: torch.Tensor | None = None
        """float16 ``[rows, classes]``: the weapon head's probabilities."""
        self.motion: torch.Tensor | None = None
        """float32 ``[rows, lags, parts]``: the motion head's outputs (a
        policy with one, :meth:`~agentzero.policy.events.EventPolicy.motion_outputs`)."""
        self.still_rows: np.ndarray | None = None
        """int64 ``[S]``: the rows whose frames have a still view (every
        ``still_every``-th), in order."""
        self.still_tokens: torch.Tensor | None = None
        """bfloat16 ``[S, d_model]``: each of those frames' fused token shown
        still (the frame repeated into the motion stem: no differences)."""
        self.still_newest: torch.Tensor | None = None
        """bfloat16 ``[S, reader, d_model]``: its reader tokens shown still."""
        self.still_rays: torch.Tensor | None = None
        """bfloat16 ``[S, RAYS]``: its map shown still."""

    def rows(self, tracks: np.ndarray, frames: np.ndarray) -> np.ndarray:
        """int64 ``[N, T]``: the rows of the tracks' (``[N]``) frames ``[N,
        T]``, each window's frames in one stretch and on its grid."""
        out = np.empty(frames.shape, np.int64)
        for k in np.unique(tracks):
            pick = tracks == k
            got = frames[pick]
            spans = self.stretches[int(k)]
            starts = np.array([a for a, _, _ in spans])
            j = np.searchsorted(starts, got[:, :1], side="right")[:, 0] - 1
            first = starts[j][:, None]
            stops = np.array([b for _, b, _ in spans])[j][:, None]
            bases = np.array([c for _, _, c in spans])[j][:, None]
            if (j < 0).any() or (got < first).any() or (got >= stops).any():
                raise ValueError(f"track {k}: frames outside its stretches")
            if ((got - first) % self.every).any():
                raise ValueError(
                    f"track {k}: frames off the grid of every {self.every}"
                )
            out[pick] = bases + (got - first) // self.every
        return out


@torch.no_grad()
def wave_tokens(
    model,
    data,
    source: Callable[[Clip], tuple[Path, float]],
    stretches: dict[int, list[tuple[int, int]]],
    every: int = 1,
    decoders: int = 4,
    piece: int = 300,
    still_every: int = 0,
) -> WaveTokens:
    """A pixel policy's :class:`WaveTokens` of ``stretches`` (``[first,
    stop)`` of each track of ``data``), every ``every``-th frame of each,
    decoded ``piece`` frames a clip by ``decoders`` ffmpegs, encoded on the
    model's device (no gradients, bf16 there); with ``still_every`` (a
    policy without the IDM's tokens), every so many rows' frames shown still
    too (:attr:`WaveTokens.still_tokens`)."""
    device = next(model.parameters()).device
    c = model.config
    out = WaveTokens(every)
    clips, base = [], 0
    for k in sorted(stretches):
        for a, b in sorted(stretches[k]):
            n = (b - a + every - 1) // every
            out.stretches.setdefault(k, []).append((a, a + every * n, base))
            for j in range(0, n, piece):
                clips.append(
                    (Clip(k, a + every * j, min(piece, n - j), every), base + j)
                )
            base += n
    width = c.d_model
    reading = getattr(c, "pixel_reader", 0)
    out.tokens = torch.zeros(base, width, dtype=torch.bfloat16)
    out.weapon = torch.full((base,), -1, dtype=torch.int8)
    if reading:
        out.newest = torch.zeros(base, reading, width, dtype=torch.bfloat16)
    moving = getattr(model, "motion_head", None) is not None
    if still_every and model.idm_proj is not None:
        raise ValueError("a still view needs a policy without the IDM's tokens")
    if model.config.truth:
        out.rays = torch.zeros(base, RAYS, dtype=torch.bfloat16)
    stills: list[tuple[np.ndarray, torch.Tensor, ...]] = []
    at = {clip: row for clip, row in clips}
    size = tuple(c.pixel_size)
    count = getattr(c, "pixel_frames", 1)
    reader = ClipReader(
        [clip for clip, _ in clips], source, decoders, size=size, frames=count
    )
    autocast = torch.autocast(device.type, torch.bfloat16)  # as training reads them
    was = model.training
    model.eval()
    probs, motion = [], []
    for clip, planes, _ in reader:
        rgb = rgb_frames(torch.from_numpy(planes).to(device), inplace=True)
        if count > 1:  # each frame with the ones before it
            rgb = position_frames(rgb, clip.every, count)
        idm = None
        if model.idm_proj is not None:
            frames = clip.frame(np.arange(clip.length))
            idm = idm_tokens(data, clip.track, frames, c.pixel_every).to(device)
        rows = slice(at[clip], at[clip] + clip.length)
        with autocast:
            tokens, newest, rays = model.eye(rgb, idm)
            fused = model.fuse(tokens[None], {})[0]
            if model.weapon_head is not None:
                logits = model.weapon_head(tokens.float()).float()
                out.weapon[rows] = logits.argmax(-1).to(torch.int8).cpu()
                if reading:
                    probs.append((rows, torch.softmax(logits, -1).half().cpu()))
            if moving:
                motion.append((rows, model.motion_outputs(tokens).cpu()))
            if still_every:  # every so many rows' frames shown still
                chosen = np.flatnonzero(
                    (at[clip] + np.arange(clip.length)) % still_every == 0
                )
                if len(chosen):
                    pick = torch.from_numpy(chosen).to(device)
                    frame = rgb[pick] if count == 1 else rgb[pick, -1]
                    if count > 1:
                        frame = frame[:, None].expand(-1, count, *frame.shape[1:])
                    token, reader_tokens, still_rays = model.eye(frame)
                    still = model.fuse(token[None], {})[0].to(torch.bfloat16).cpu()
                    if reader_tokens is not None:
                        reader_tokens = reader_tokens.to(torch.bfloat16).cpu()
                    if still_rays is not None:
                        still_rays = still_rays.to(torch.bfloat16).cpu()
                    stills.append((at[clip] + chosen, still, reader_tokens, still_rays))
        out.tokens[rows] = fused.to(torch.bfloat16).cpu()
        if newest is not None:
            out.newest[rows] = newest.to(torch.bfloat16).cpu()
        if rays is not None:
            out.rays[rows] = rays.to(torch.bfloat16).cpu()
    if probs:
        out.weapon_probs = torch.zeros(base, probs[0][1].shape[-1], dtype=torch.float16)
        for rows, p in probs:
            out.weapon_probs[rows] = p
    if motion:
        out.motion = torch.zeros(base, *motion[0][1].shape[1:])
        for rows, m in motion:
            out.motion[rows] = m
    if stills:
        stills.sort(key=lambda part: int(part[0][0]))
        still_rows, still_tokens, still_newest, still_rays = zip(*stills)
        out.still_rows = np.concatenate(still_rows)
        out.still_tokens = torch.cat(still_tokens)
        if still_newest[0] is not None:
            out.still_newest = torch.cat(still_newest)
        if still_rays[0] is not None:
            out.still_rays = torch.cat(still_rays)
    model.train(was)
    return out


def wave_window_read(
    model, tokens: WaveTokens, rows: torch.Tensor, device, **given
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """:meth:`~agentzero.policy.events.EventPolicy.window_states`, the states ``[N,
    hidden]`` and what is round the player, of windows of a set's wave tokens (``rows``
    ``[N, context]``, :meth:`WaveTokens.rows`, the newest last): their fused
    tokens, with a reader their newest frame's reader tokens, with experts
    the route of the weapon head's last :data:`~agentzero.policy.events.WEAPON_SMOOTH`
    positions (:func:`~agentzero.policy.events.expert_route`); ``given``,
    :meth:`~agentzero.policy.events.EventPolicy.window_read`'s prefix and
    delay."""
    from agentzero.policy.events import WEAPON_SMOOTH, expert_route

    x = tokens.tokens[rows].to(device)
    newest = None
    if tokens.newest is not None:
        newest = tokens.newest[rows[:, -1]].to(device)
    route = None
    if model.experts is not None and tokens.weapon_probs is not None:
        probs = tokens.weapon_probs[rows[:, -WEAPON_SMOOTH:]].to(device)
        route = expert_route(tuple(model.config.experts), probs)
    if tokens.rays is not None:
        given["rays"] = tokens.rays[rows].to(device)
    return model.window_states(x, newest, weapon=route, **given)


def stretch_groups(
    stretches: dict[int, list[tuple[int, int]]], frames: int
) -> list[dict[int, list[tuple[int, int]]]]:
    """``stretches`` (each track's) in groups of whole tracks of about
    ``frames`` frames at most each (a track longer alone), in track order:
    a reader policy's tokens of the validation waves are too many for the
    host at once (32 a frame), so they are encoded and scored a group at a
    time."""
    groups, size = [{}], 0
    for k in sorted(stretches):
        n = sum(b - a for a, b in stretches[k])
        if groups[-1] and size + n > frames:
            groups.append({})
            size = 0
        groups[-1][k] = stretches[k]
        size += n
    return [g for g in groups if g]


def val_stretches(data) -> dict[int, list[tuple[int, int]]]:
    """Each track's validation waves (the runs of ``data.val``) as ``[first,
    stop)`` of its frames."""
    val = data.val.cpu().numpy()
    out = {}
    for k, a in enumerate(data.offsets):
        n = len(data.tracks[k].count)
        flags = np.concatenate([[False], val[a : a + n], [False]])
        edges = np.flatnonzero(flags[1:] != flags[:-1])
        if len(edges):
            out[k] = [(int(s), int(e)) for s, e in zip(edges[0::2], edges[1::2])]
    return out


def clip_source(
    videos: list[tuple[Path, float]],
) -> Callable[[Clip], tuple[Path, float]]:
    """A :class:`ClipReader`'s ``source`` from each track's video and the time
    of its frame 0 (:func:`track_videos`)."""

    def source(clip: Clip) -> tuple[Path, float]:
        path, start = videos[clip.track]
        return path, start + clip.first / FPS

    return source


class PixelLive:
    """A pixel policy on live frames (``agentzero-play``, 30 a second), as
    :class:`~agentzero.policy.events.EventLive` runs the token policies: each
    frame encoded once as it comes (with ``idm_input``, the IDM's token of it
    from the frozen per-frame parts too, the newest
    :data:`~agentzero.policy.model.HISTORY` frames before it kept; with
    ``pixel_frames`` above 1, with the frames before it), the fused tokens of
    the newest ``pixel_every * (context - 1) + 1`` frames kept, each step's
    window the newest and those nearest to every ``pixel_every``-th frame of the
    source before it (:meth:`window`), as training's windows end on their newest
    frame (fewer at the start: those seen). A step takes longer than a frame: by
    count and not by number, in games where it saw every other frame, its 8
    seconds were 15 and all it saw moved twice as fast.

    ev13's parts: the newest frame's reader tokens; the experts routed by the
    weapon head's surest class over the window's last
    :data:`~agentzero.policy.events.WEAPON_SMOOTH` positions, or by
    ``weapon`` (an index into the config's ``experts``, ``agentzero-play
    --weapon``); and a plan policy's committed plans
    (:mod:`agentzero.policy.commit`, ``mode``): each step's plan chosen and
    blended into the last committed chunk (made ``elapsed`` frames before,
    from the frame numbers :meth:`step` is given), the frames of it that run
    before the new plan takes over given as a prefix policy's prefix, and the
    committed chunk handed on as the outputs' only plan (its buttons' and
    push's chances in ``direct``), so that play decodes and fills from it as
    from any plan policy's best scored plan."""

    indexed = True
    """:meth:`step` takes each frame's number in its source (``index``)."""

    view = "window"
    """What it reads: ``window``, the frames as they came; ``still``, the
    newest frame alone, at every position and without motion, as the still
    windows of training have it (what the player was just doing does not
    show); ``bare``, that without the player's own figure
    (:func:`without_figure`)."""

    shun = 0.0
    """How much the chance that a plan leads into the water, by what the policy
    says is round the player, counts against its score
    (:func:`~agentzero.policy.lessons.wet_ahead`; 0: not at all)."""

    heed = 0.0
    """How much the danger it says a plan goes into
    (:class:`~agentzero.policy.around.DangerHead`) counts against the plan's score. Of a
    policy's held-back moments with a Salmonid within 5 units, by its own maps, the plan with
    the best score goes into a danger of 4.0, at 1 of 2.9, at 3 of 2.6; and it goes after its
    errand in 0.69 of the calm ones, in 0.62 and in 0.54."""

    def __init__(self, model, mode=None):
        from agentzero.policy.commit import Committer
        from agentzero.policy.model import HISTORY

        c = model.config
        self.model = model
        self.keep = c.pixel_every * (c.context - 1) + 1
        self.tokens: torch.Tensor | None = None
        self.rays: torch.Tensor | None = None  # each frame's own map
        self.probs: torch.Tensor | None = None  # the weapon head's, a frame
        self.at = deque(maxlen=self.keep)  # the numbers of the frames kept
        self.frames = deque(maxlen=HISTORY)
        self.idm = deque(maxlen=c.pixel_every)
        self.before = deque(maxlen=max(getattr(c, "pixel_frames", 1) - 1, 1))
        self.committer = Committer(mode)
        self.weapon: int | None = None

    @property
    def mode(self):
        """How its plans are committed to (:class:`~agentzero.policy.commit.Mode`)."""
        return self.committer.mode

    @mode.setter
    def mode(self, mode) -> None:
        self.committer.mode = mode

    @property
    def chosen(self) -> int | None:
        """The plan the last step chose."""
        return self.committer.chosen

    def window(self) -> torch.Tensor:
        """The places among the frames kept (of :attr:`keep`, the newest last) of those the
        window's positions read, the oldest first."""
        at, every = np.array(self.at), self.model.config.pixel_every
        want = np.arange(at[-1], at[0] - 1, -every)[: self.model.config.context]
        after = np.searchsorted(at, want)
        before = np.maximum(after - 1, 0)
        near = np.where(want - at[before] < at[after] - want, before, after)
        return torch.from_numpy(self.keep - len(at) + near[::-1].copy())

    @torch.no_grad()
    def step(
        self,
        frame: torch.Tensor,
        actions=None,
        index: int | None = None,
        before: list[torch.Tensor] | None = None,
    ) -> dict[str, torch.Tensor]:
        """uint8 RGB ``[3, H, W]`` on the model's device (``index``: its
        number in the source; None: the next) -> the outputs shaped ``[1, 1, ...]``, as
        :meth:`EventLive.step`'s. ``before``: the ``pixel_frames - 1`` frames of the source
        just before it, the oldest first (None: those of the steps before)."""
        from agentzero.policy.events import WEAPON_SMOOTH, expert_route

        model, c = self.model, self.model.config
        idm = None
        if (
            model.idm_proj is not None
        ):  # the IDM's tokens of this frame and the two before
            history = len(self.frames)
            clip = torch.stack([*self.frames, frame])[None]
            self.idm.append(model.tokens(clip, history)[0, 0])
            self.frames.append(frame)
            kept = list(self.idm)
            kept = [torch.zeros_like(kept[0])] * (c.pixel_every - len(kept)) + kept
            idm = torch.cat(kept)[None]
        count = getattr(c, "pixel_frames", 1)
        frames = frame[None]
        if count > 1:  # with the frames before it (a start: its first again)
            if before is None:
                before = list(self.before)
                before = [before[0] if before else frame] * (
                    count - 1 - len(before)
                ) + before
            frames = torch.stack([*before, frame])[None]
            self.before.append(frame)
        if self.view != "window":
            one = without_figure(frame[None])[0] if self.view == "bare" else frame
            frames = one.expand(1, *((count,) if count > 1 else ()), *one.shape)
        token, newest, rays = model.eye(frames, idm)
        fused = model.fuse(token[None], {})[0]
        if self.tokens is None:
            self.tokens = fused.new_zeros(self.keep, fused.shape[-1])
        self.tokens = torch.cat([self.tokens[1:], fused.to(self.tokens.dtype)])
        self.at.append(
            index if index is not None else self.at[-1] + 1 if self.at else 0
        )
        read = self.window().to(frame.device)
        window = self.tokens[read]
        maps = None
        if rays is not None:
            if self.rays is None:
                self.rays = rays.new_zeros(self.keep, rays.shape[-1])
            self.rays = torch.cat([self.rays[1:], rays])
            maps = self.rays[read][None]
        if self.view != "window":
            window = fused.to(self.tokens.dtype).expand(c.context, -1)
            maps = None if rays is None else standing(rays, c.context)
        route = None
        if model.experts is not None:
            if self.weapon is not None:
                route = torch.tensor([self.weapon], device=frame.device)
            else:  # the weapon head's surest class over the last positions
                probs = torch.softmax(model.weapon_head(token.float()).float(), -1)
                if self.probs is None:
                    self.probs = probs.new_zeros(self.keep, probs.shape[-1])
                self.probs = torch.cat([self.probs[1:], probs])
                taken = self.probs[read][None, -WEAPON_SMOOTH:]
                route = expert_route(tuple(c.experts), taken)
        given = self.committer.given(index, c, frame.device)
        states, said = model.window_states(
            window[None], newest, weapon=route, rays=maps, **given
        )
        outputs = model.direct_outputs(states, said)
        if "plans" in outputs:
            if self.heed and "risks" in outputs:
                risks = self.heed * outputs["risks"]
                outputs["scores"] = outputs["scores"].float() - risks
            if self.shun and said is not None:
                from agentzero.policy.lessons import wet_ahead

                wet = wet_ahead(outputs["plans"], said)
                outputs["scores"] = outputs["scores"].float() - self.shun * wet
            outputs = self.committer(outputs, index)
        return {k: v[:, None] for k, v in outputs.items()}
