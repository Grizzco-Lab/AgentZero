"""The state encoder: a frame encoder, a temporal module and the heads.

**Frame encoder.** DINOv2 ViT-S/14 (:data:`BACKBONE`, 22M parameters,
fully fine-tuned) on each 448 x 252 frame: 18 x 32 patches of
:data:`WIDTH` numbers and a class token. From them, per frame, one state
vector (the class token) and :data:`CELLS` cells (the patch tokens
averaged over a 4 x 4 grid), and the dense heads on the patch tokens
themselves (the ink map).

**Temporal module.** A causal transformer (:data:`LAYERS` layers,
:data:`WIDTH` wide, :data:`HEADS` heads) over :data:`CONTEXT` frames at
10 Hz (1.6 s), each frame :data:`TOKENS_PER_FRAME` tokens: its state
vector and its cells, each with a learned time embedding (the frame's
place in the window) and a slot embedding (the state slot or the cell),
attending to every token of its own frame and the frames before. The
output at a frame's state slot is the game state the policy will read
(:meth:`StateEncoder.states`; the cells' outputs come along as its
spatial part).

**Heads.** From a frame's state output: the state heads (``timer``,
``eggs``, ``alive``, ``wave``, ``egg_in_hand``, ``near_basket``,
``own_down``, ``ink_level``) and the predictive heads (``pickup_2s``, ``delivery_5s``,
``death_3s``), one logit each but ``alive`` (5 classes) and ``wave`` (6:
0 unused and 1 to 5); from each patch token: the dense heads ``ink``, two
logits (team ink, enemy ink) whose sigmoids are the patch's shares, and
``objects``, one logit for the share of the patch under SAM 2's masks
(:mod:`agentzero.state.objectness`, on the frames that have a map).
:mod:`agentzero.state.targets` defines the targets; the loss
(:func:`state_loss`) is binary cross-entropy on the binary heads and the
ink shares, cross-entropy on ``alive`` and ``wave``, smooth L1 on
``timer``, ``eggs`` and ``ink_level``, each over the frames whose target
is known (``ink_level`` weighted per frame by how it was read, its
``_weight`` companion in the targets), weighted by :data:`LOSS_WEIGHTS`.

**Sound** (``StateConfig.audio``). Each frame's 0.1 s of the game's sound
(:mod:`agentzero.state.audio`: 10 columns of a log-mel spectrogram, both
channels, :data:`AUDIO_SHAPE`) becomes one more token of the frame
(:class:`AudioEncoder`), the last slot; a frame without sound (Azu's
streams, the early sessions, a window whose sound training drops) gets
a learned "no sound" token instead.

**Classes** (``StateConfig.classes``: ``G`` groups of things on screen,
:mod:`agentzero.state.classes`). From each patch token ``class_map``,
``G + 1`` logits (none and the groups; cross-entropy where the pass
looked, :data:`NONE_WEIGHT` on none); from the state ``present`` (``G``
logits) and ``nearest`` (``G x 3``: the offset of the group's thing
nearest the crosshair and its size, smooth L1 where it is present).

**The weapon** in hand (:data:`WEAPON_CLASSES`, per wave from Grizzco's
banner, :mod:`agentzero.state.weapons`): a class head ``weapon`` (in
``class_heads``) and, with ``StateConfig.weapon_input``, an input: its
embedding added to each frame's state token ("unknown" where it is not
known), since when a shot starts depends on the weapon (the gate scores
within each class).
"""

import math
from dataclasses import asdict, dataclass, field
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

BACKBONE = "facebook/dinov2-small"
"""The frame encoder's pretrained weights (Apache-2.0)."""

WIDTH = 384
"""The backbone's feature width, and the temporal module's."""

PATCH = 14
"""The backbone's patch size."""

INPUT = (252, 448)
"""Frame height and width: 18 x 32 patches."""

GRID = (INPUT[0] // PATCH, INPUT[1] // PATCH)

CELL_GRID = (4, 4)
"""The cells the patch tokens are pooled to."""

CELLS = CELL_GRID[0] * CELL_GRID[1]

TOKENS_PER_FRAME = 1 + CELLS

CONTEXT = 16
"""Frames per window (1.6 s at 10 Hz)."""

LAYERS = 4
HEADS = 6
MLP_RATIO = 4
DROPOUT = 0.1

MEAN = (0.485, 0.456, 0.406)
STD = (0.229, 0.224, 0.225)
"""ImageNet's, as DINOv2 was trained."""

BINARY_HEADS = (
    "egg_in_hand",
    "near_basket",
    "own_down",
    "pickup_2s",
    "delivery_5s",
    "death_3s",
    "crew_down_3s",
    "hit_2s",
)
REGRESSION_HEADS = ("timer", "eggs", "ink_level")
CLASS_HEADS = {"alive": 5, "wave": 6}

LOSS_WEIGHTS = {
    "ink": 1.0,
    "objects": 0.5,
    "timer": 1.0,
    "eggs": 1.0,
    "alive": 0.5,
    "wave": 0.5,
    "egg_in_hand": 1.0,
    "near_basket": 1.0,
    "own_down": 1.0,
    "ink_level": 1.0,
    "pickup_2s": 1.0,
    "delivery_5s": 1.0,
    "death_3s": 1.0,
    "crew_down_3s": 1.0,
    "hit_2s": 1.0,
    "class_map": 1.0,
    "present": 1.0,
    "nearest": 1.0,
}

AUDIO_SHAPE = (10, 2, 64)
"""A frame's sound: columns, channels and mel bands
(:func:`agentzero.state.audio.frame_windows`)."""

AUDIO_OFFSET = 40.0
AUDIO_SCALE = 20.0
"""Decibels to the audio encoder's input: ``(db + offset) / scale``."""

WEAPON_CLASSES = (
    "Shooter",
    "Blaster",
    "Roller",
    "Brush",
    "Charger",
    "Slosher",
    "Spinner",
    "Maneuver",
    "Shelter",
    "Stringer",
    "Saber",
)
"""The weapon classes of Salmon Run's pool (the first part of Lean's keys:
Spinner the splatlings, Maneuver the dualies, Shelter the brellas, Saber
the splatanas); Grizzco's weapons belong to theirs."""

NONE_WEIGHT = 0.3
"""Weight of the "none" class in ``class_map``'s loss (most patches hold
nothing)."""


@dataclass
class StateConfig:
    """What a checkpoint needs to rebuild the model."""

    backbone: str = BACKBONE
    width: int = WIDTH
    context: int = CONTEXT
    layers: int = LAYERS
    heads: int = HEADS
    dropout: float = DROPOUT
    cell_grid: tuple[int, int] = CELL_GRID
    binary_heads: tuple[str, ...] = BINARY_HEADS
    regression_heads: tuple[str, ...] = REGRESSION_HEADS
    class_heads: dict = field(default_factory=lambda: dict(CLASS_HEADS))
    audio: bool = False
    classes: int = 0
    weapon_input: bool = False


class FrameEncoder(nn.Module):
    """DINOv2 on a batch of frames: the class token and the patch tokens."""

    def __init__(
        self,
        backbone: str = BACKBONE,
        pretrained: bool = True,
        checkpointing: bool = False,
    ):
        super().__init__()
        from transformers import Dinov2Config, Dinov2Model

        if pretrained:
            self.vit = Dinov2Model.from_pretrained(backbone)
        else:
            self.vit = Dinov2Model(Dinov2Config.from_pretrained(backbone))
        if checkpointing:
            self.vit.gradient_checkpointing_enable()
        self.register_buffer("mean", torch.tensor(MEAN).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor(STD).view(1, 3, 1, 1))

    def forward(self, frames: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """uint8 ``[N, 3, H, W]`` -> the class tokens ``[N, WIDTH]`` and the
        patch tokens ``[N, rows, cols, WIDTH]``."""
        x = (frames.float() / 255 - self.mean) / self.std
        hidden = self.vit(pixel_values=x.to(self.vit.dtype)).last_hidden_state
        n, tokens, width = hidden.shape
        rows, cols = GRID
        if tokens != 1 + rows * cols:
            raise ValueError(
                f"{tokens} tokens for {frames.shape[-2:]}: expected {1 + rows * cols}"
            )
        return hidden[:, 0], hidden[:, 1:].reshape(n, rows, cols, width)


class AudioEncoder(nn.Module):
    """A frame's sound to one token: the spectrogram's columns flattened
    through a two-layer MLP."""

    def __init__(self, width: int):
        super().__init__()
        size = AUDIO_SHAPE[0] * AUDIO_SHAPE[1] * AUDIO_SHAPE[2]
        self.mlp = nn.Sequential(
            nn.Linear(size, width), nn.GELU(), nn.Linear(width, width)
        )
        self.norm = nn.LayerNorm(width)

    def forward(self, audio: torch.Tensor) -> torch.Tensor:
        """float ``[..., *AUDIO_SHAPE]`` decibels -> ``[..., width]``."""
        x = (audio.float() + AUDIO_OFFSET) / AUDIO_SCALE
        return self.norm(self.mlp(x.flatten(-3)))


class Temporal(nn.Module):
    """The causal transformer over a window's frame tokens."""

    def __init__(self, config: StateConfig):
        super().__init__()
        self.config = config
        cells = config.cell_grid[0] * config.cell_grid[1]
        self.per_frame = 1 + cells + int(config.audio)
        self.time = nn.Parameter(torch.zeros(config.context, 1, config.width))
        self.slot = nn.Parameter(torch.zeros(1, self.per_frame, config.width))
        nn.init.normal_(self.time, std=0.02)
        nn.init.normal_(self.slot, std=0.02)
        layer = nn.TransformerEncoderLayer(
            config.width,
            config.heads,
            config.width * MLP_RATIO,
            config.dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.blocks = nn.TransformerEncoder(
            layer, config.layers, enable_nested_tensor=False
        )
        self.norm = nn.LayerNorm(config.width)

    def mask(self, frames: int, device) -> torch.Tensor:
        """``[L, L]`` bool, True where attention is not allowed: tokens of
        later frames."""
        frame_of = torch.arange(frames, device=device).repeat_interleave(self.per_frame)
        return frame_of[None, :] > frame_of[:, None]

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        """``[B, T, per_frame, WIDTH]`` -> the same shape, each frame's
        tokens read with its past."""
        b, t, p, w = tokens.shape
        x = tokens + self.time[:t] + self.slot
        x = x.reshape(b, t * p, w)
        out = self.blocks(x, mask=self.mask(t, x.device))
        return self.norm(out).reshape(b, t, p, w)


class StateEncoder(nn.Module):
    """The whole model (see the module)."""

    def __init__(
        self,
        config: StateConfig | None = None,
        pretrained: bool = True,
        checkpointing: bool = False,
    ):
        super().__init__()
        self.config = config or StateConfig()
        self.frames = FrameEncoder(self.config.backbone, pretrained, checkpointing)
        self.temporal = Temporal(self.config)
        width = self.config.width
        self.ink_head = nn.Linear(width, 2)
        self.objects_head = nn.Linear(width, 1)
        if self.config.audio:
            self.audio = AudioEncoder(width)
            self.no_audio = nn.Parameter(torch.zeros(width))
            nn.init.normal_(self.no_audio, std=0.02)
        if self.config.weapon_input:  # the weapon in hand, or "unknown" (the last)
            self.weapon_embed = nn.Embedding(len(WEAPON_CLASSES) + 1, width)
            nn.init.normal_(self.weapon_embed.weight, std=0.02)
        if self.config.classes:
            classes = self.config.classes
            self.class_head = nn.Linear(width, classes + 1)
            self.present_head = nn.Linear(width, classes)
            self.nearest_head = nn.Linear(width, classes * 3)
        heads: dict[str, nn.Module] = {}
        for name in self.config.binary_heads:
            heads[name] = nn.Linear(width, 1)
        for name in self.config.regression_heads:
            heads[name] = nn.Linear(width, 1)
        for name, classes in self.config.class_heads.items():
            heads[name] = nn.Linear(width, classes)
        self.heads = nn.ModuleDict(heads)

    def audio_token(
        self, audio: torch.Tensor | None, audio_ok: torch.Tensor | None, b: int, t: int
    ) -> torch.Tensor:
        """``[B, T, 1, WIDTH]``: each frame's sound token, the "no sound"
        token where ``audio_ok`` (bool ``[B, T]``) is False or there is no
        ``audio`` (float ``[B, T, *AUDIO_SHAPE]``)."""
        none = self.no_audio.expand(b, t, -1)
        if audio is None:
            return none[:, :, None]
        token = self.audio(audio)
        if audio_ok is not None:
            token = torch.where(audio_ok[..., None], token, none.to(token.dtype))
        return token[:, :, None]

    def encode_frames(
        self,
        frames: torch.Tensor,
        audio: torch.Tensor | None = None,
        audio_ok: torch.Tensor | None = None,
        weapon: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """uint8 ``[B, T, 3, H, W]`` (and the frames' sound, see
        :meth:`audio_token`) -> the frame tokens ``[B, T, per_frame,
        WIDTH]`` (the state vector, the cells, then the sound) and the
        patch tokens ``[B, T, rows, cols, WIDTH]``."""
        b, t = frames.shape[:2]
        cls, patches = self.frames(frames.flatten(0, 1))
        grid = patches.permute(0, 3, 1, 2)
        cells = (
            F.adaptive_avg_pool2d(grid, self.config.cell_grid)
            .flatten(2)
            .transpose(1, 2)
        )
        tokens = torch.cat([cls[:, None], cells], 1)
        tokens = tokens.reshape(b, t, -1, tokens.shape[-1])
        if (
            self.config.weapon_input
        ):  # long [B, T]: a class of WEAPON_CLASSES or unknown
            if weapon is None:
                weapon = torch.full(
                    (b, t), len(WEAPON_CLASSES), dtype=torch.long, device=tokens.device
                )
            held = self.weapon_embed(weapon).to(tokens.dtype)[:, :, None]
            tokens = torch.cat([tokens[:, :, :1] + held, tokens[:, :, 1:]], 2)
        if self.config.audio:
            sound = self.audio_token(audio, audio_ok, b, t)
            tokens = torch.cat([tokens, sound.to(tokens.dtype)], 2)
        return tokens, patches.reshape(b, t, *patches.shape[1:])

    def states(
        self,
        frames: torch.Tensor,
        audio: torch.Tensor | None = None,
        audio_ok: torch.Tensor | None = None,
        weapon: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """uint8 ``[B, T, 3, H, W]`` -> the temporal outputs ``[B, T,
        per_frame, WIDTH]``: the state at each frame (slot 0), its cells
        (and its sound)."""
        tokens, _ = self.encode_frames(frames, audio, audio_ok, weapon)
        return self.temporal(tokens)

    def cells_of(self, out: torch.Tensor) -> torch.Tensor:
        """The cells' slots of temporal outputs ``[..., per_frame, WIDTH]``."""
        cells = self.config.cell_grid[0] * self.config.cell_grid[1]
        return out[..., 1 : 1 + cells, :]

    def forward(
        self,
        frames: torch.Tensor,
        audio: torch.Tensor | None = None,
        audio_ok: torch.Tensor | None = None,
        weapon: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        """uint8 ``[B, T, 3, H, W]`` (and the frames' sound, see
        :meth:`audio_token`) -> ``ink`` ``[B, T, rows, cols, 2]`` logits,
        each head's logits ``[B, T, ...]`` and ``state`` ``[B, T,
        WIDTH]``."""
        tokens, patches = self.encode_frames(frames, audio, audio_ok, weapon)
        out = self.temporal(tokens)
        state = out[:, :, 0]
        result = {
            "ink": self.ink_head(patches),
            "objects": self.objects_head(patches).squeeze(-1),
            "state": state,
            "cells": self.cells_of(out),
            "frame": tokens[:, :, 0],
            "patches": patches,
        }
        for name, head in self.heads.items():
            logits = head(state)
            result[name] = logits.squeeze(-1) if logits.shape[-1] == 1 else logits
        if self.config.classes:
            g = self.config.classes
            result["class_map"] = self.class_head(patches)
            result["present"] = self.present_head(state)
            result["nearest"] = self.nearest_head(state).unflatten(-1, (g, 3))
        return result


def distill_loss(
    output: dict[str, torch.Tensor], teacher: FrameEncoder, frames: torch.Tensor
) -> torch.Tensor:
    """How far the frame encoder's tokens drifted from a frozen copy of the
    pretrained backbone's on the same frames: one minus their cosine
    similarity, averaged over the class tokens and the patch tokens (what
    keeps the features that fine-tuning would otherwise lose, such as the
    camera's motion)."""
    with torch.no_grad():
        cls, patches = teacher(frames.flatten(0, 1))
    student_cls = output["frame"].flatten(0, 1).float()
    student = output["patches"].flatten(0, 1).float()
    far_cls = 1 - F.cosine_similarity(student_cls, cls.float(), dim=-1).mean()
    far = 1 - F.cosine_similarity(student, patches.float(), dim=-1).mean()
    return (far_cls + far) / 2


def masked_mean(values: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """The mean of ``values`` weighted by ``mask`` (0 or 1 for a plain mask,
    a weight per value otherwise), 0 when every weight is 0."""
    count = mask.sum()
    if count <= 0:
        return values.sum() * 0
    return (values * mask).sum() / count


CLASS_KEYS = ("class_map", "present", "nearest")
"""The class targets (:mod:`agentzero.state.classes`), which
:func:`state_loss` scores apart from the per-frame heads."""


def class_loss(
    output: dict[str, torch.Tensor], targets: dict[str, torch.Tensor]
) -> dict[str, torch.Tensor]:
    """The class heads' parts of the loss (see the module): ``class_map``
    uint8 ``[B, T, rows, cols]`` (255 unknown), ``present`` ``[B, T, G]``
    and ``nearest`` ``[B, T, G, 3]`` (NaN unknown)."""
    parts: dict[str, torch.Tensor] = {}
    if "class_map" in targets and "class_map" in output:
        logits = output["class_map"].float()
        g1 = logits.shape[-1]
        weight = torch.ones(g1, device=logits.device)
        weight[0] = NONE_WEIGHT
        target = targets["class_map"].long()
        known = target != 255
        if known.any():
            parts["class_map"] = F.cross_entropy(
                logits[known], target[known], weight=weight
            )
        else:
            parts["class_map"] = logits.sum() * 0
    if "present" in targets and "present" in output:
        target = targets["present"]
        known = ~torch.isnan(target)
        each = F.binary_cross_entropy_with_logits(
            output["present"].float(), torch.nan_to_num(target), reduction="none"
        )
        parts["present"] = masked_mean(each, known.float())
    if "nearest" in targets and "nearest" in output:
        target = targets["nearest"]
        known = ~torch.isnan(target)
        each = F.smooth_l1_loss(
            output["nearest"].float(),
            torch.nan_to_num(target),
            reduction="none",
            beta=0.1,
        )
        parts["nearest"] = masked_mean(each, known.float())
    return parts


def state_loss(
    output: dict[str, torch.Tensor],
    targets: dict[str, torch.Tensor],
    ink: torch.Tensor | None,
    objects: torch.Tensor | None = None,
    weights: dict[str, float] = LOSS_WEIGHTS,
) -> tuple[torch.Tensor, dict[str, float]]:
    """The weighted loss (see the module) and each part's value.

    Args:
        output: :meth:`StateEncoder.forward`'s.
        targets: float ``[B, T]`` per head, NaN where unknown.
        ink: uint8 ``[B, T, rows, cols, 2]`` ink shares, or None.
        objects: float ``[B, T, rows, cols]`` objectness shares, NaN on
            frames without a map, or None.
    """
    parts: dict[str, torch.Tensor] = {}
    if ink is not None and "ink" in output:
        shares = ink.float() / 255
        logits = output["ink"].float()
        parts["ink"] = F.binary_cross_entropy_with_logits(logits, shares)
    if objects is not None and "objects" in output:
        known = ~torch.isnan(objects)
        each = F.binary_cross_entropy_with_logits(
            output["objects"].float(), torch.nan_to_num(objects), reduction="none"
        )
        parts["objects"] = masked_mean(each, known.float())
    parts.update(class_loss(output, targets))
    for name, target in targets.items():
        if name not in output or name.endswith("_weight") or name in CLASS_KEYS:
            continue
        known = ~torch.isnan(target)
        logits = output[name].float()
        safe = torch.nan_to_num(target)
        if logits.dim() == target.dim():  # a binary or regression head
            if name in REGRESSION_HEADS:
                each = F.smooth_l1_loss(logits, safe, reduction="none", beta=0.1)
            else:
                each = F.binary_cross_entropy_with_logits(
                    logits, safe, reduction="none"
                )
        else:
            each = F.cross_entropy(
                logits.flatten(0, -2), safe.long().flatten(), reduction="none"
            ).reshape(target.shape)
        weight = targets.get(f"{name}_weight")
        if weight is not None:  # per frame, by how the target was read
            parts[name] = masked_mean(each, known.float() * torch.nan_to_num(weight))
        else:
            parts[name] = masked_mean(each, known.float())
    total = sum(weights.get(name, 1.0) * value for name, value in parts.items())
    return total, {name: float(value.detach()) for name, value in parts.items()}


def save_checkpoint(
    path: Path, model: StateEncoder, step: int, extra: dict | None = None
) -> None:
    """Write the model's weights with its config (under a temporary name)."""
    data = {
        "config": asdict(model.config),
        "state_dict": model.state_dict(),
        "step": step,
        **(extra or {}),
    }
    tmp = path.with_name(path.name + ".tmp")
    torch.save(data, tmp)
    tmp.replace(path)


def load_checkpoint(
    path: Path, device: torch.device | str = "cpu"
) -> tuple[StateEncoder, dict]:
    """A model from :func:`save_checkpoint` (no download: the weights are
    all in the file)."""
    data = torch.load(path, map_location="cpu", weights_only=False)
    config = StateConfig(**data["config"])
    model = StateEncoder(config, pretrained=False)
    model.load_state_dict(data["state_dict"])
    return model.to(device), data


def parameter_count(model: nn.Module) -> dict[str, int]:
    """Parameters per part, in millions times a thousand (exact counts)."""
    out = {}
    for name, child in model.named_children():
        out[name] = sum(p.numel() for p in child.parameters())
    out["total"] = sum(p.numel() for p in model.parameters())
    return out


def lr_factor(step: int, steps: int, warmup: int) -> float:
    """Linear warmup, then cosine decay to a tenth."""
    if step < warmup:
        return (step + 1) / warmup
    progress = (step - warmup) / max(1, steps - warmup)
    return 0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * min(1.0, progress)))
