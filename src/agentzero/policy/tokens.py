"""The policy trained on cached tokens: its per-frame layers frozen at an
IDM's weights.

A policy started from an IDM (:func:`~agentzero.policy.model.init_from_idm`)
whose frame encoder and cell motion stay frozen sees, for every frame, a
token no training changes: the IDM's frame vector two frames earlier plus
the cell motion (:func:`agentzero.policy.corpus.policy_tokens`).
``agentzero-label-corpus`` keeps them while it labels (its IDM pass
computes them anyway), for the top-player corpus's jobs and, with
``--sessions``, for the player's own job sessions. Training then runs the
causal transformer and the heads only (12.7M parameters) on windows of
those tokens: a pass over hours of video takes minutes instead of hours,
without decoding. The tokens are fixed, so there is no picture
augmentation; token dropout, dropout and weight decay remain, and the scene
features can be disturbed instead (``--scene-noise``, ``--scene-dropout``:
:func:`augment_scene`).

Two stages, the plan's stages 2 and 3:

- ``--corpus``: the IDM's labels of the corpus's jobs (those its index
  still lists: dives marked since the labelling are left out), inside
  waves only: button probabilities as soft targets (calibrated, see
  :func:`calibrated`), the decoded sticks, gyro and camera turn (the IDM's
  actions are in our controller's units at our settings, so the player's
  own camera turn fit applies to them);
- without it: the player's own job sessions (the train part of
  ``--splits``) with their true controller input, from ``--init-idm`` or,
  to fine-tune, from a first stage's checkpoint (``--init``). A few hours
  at most, learnt by heart within a few hundred steps, so the second stage
  has its own defaults (:data:`FINE_TUNE`: 3e-5 for 600 steps, validated
  every 20); ``--mix-corpus`` puts a share of the corpus's windows into
  each of its batches.

Both validate on the player's own held-out sessions (the val part, true
input), which is what the policy should play like, and stop early on that
loss; ``--hold-out`` keeps some of the corpus's videos or jobs out of
training and also reports the loss on them (``val_azu``): whether the
policy imitates the top player on play it never saw, or learns his jobs by
heart. The checkpoint is an ordinary policy's
(:func:`~agentzero.policy.model.load_policy`), frame encoder included, so
``agentzero-policy-eval`` and ``agentzero-play`` run it on video as any
other.

``--future-weight`` adds v2's ladder step B2 (``doc/agentzero-whiteboard.html``):
a head (:class:`FutureHead`) that predicts, from each position's
transformer state, the tokens of the next ``--future-horizon`` frames,
trained with the actions (an auxiliary loss, as GR-1's and FLARE's). It
shapes what the transformer keeps; the actions are read as before, so the
checkpoint plays as any v1 (the head rides along as ``future_head``). On
36.4 h of Azu it scored as the same recipe without it.

``--stick-joint`` (with ``--init-idm``) gives the policy a joint left stick
(:class:`~agentzero.policy.model.PolicyConfig` ``stick_joint``): one
categorical, rest or a partial or full push in one of 16 directions, instead
of a head per axis, trained with its class's cross-entropy; a checkpoint
with one keeps it in the second stage.

``--stream`` reads the corpus's windows from disk instead of keeping its
tokens (and scene features) on the GPU (:mod:`agentzero.policy.stream`:
packed once as int8, read a batch at a time by ``--workers`` DataLoader
workers, scaled back on the GPU): the scene features of all of Azu's jobs
fit neither the card nor the RAM.

Usage::

    uv run agentzero-policy-tokens --init-idm runs/v4/best.pt --corpus
        [--cache .cache/corpus/v4] --out runs/policy/v1-azu [--steps N]
        [--future-weight 1] [--stream [--workers 2]] [--scene .cache/corpus/scene]
        [--save-every N] [--consistency-weight 0] [--weight-decay 0.05]
        [--scene-noise 0.5] [--scene-dropout 0.3] [--stick-joint]
    uv run agentzero-policy-tokens --init runs/policy/v1-azu/best.pt
        --out runs/policy/v1 [--steps N] [--future-weight 1] [--mix-corpus 0.5]
"""

import argparse
import functools
import json
import math
import os
import random
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import BatchSampler, DataLoader, Dataset, RandomSampler

from agentzero.corpus.store import read_segments
from agentzero.data.controller import BUTTON_NAMES
from agentzero.data.dataset import exit_with
from agentzero.data.session import find_sessions, load_session, skipped_sessions
from agentzero.idm.actions import STICK, STICK_CENTER, TURN, targets, turn
from agentzero.idm.model import (
    COMPONENT_WEIGHT,
    GRID_CHANNELS,
    LOSS_WEIGHTS,
    TURN_NORM,
    button_pos_weight,
    idm_loss,
    load_checkpoint,
)
from agentzero.idm.split import read_splits
from agentzero.idm.train import (
    GIB,
    PATIENCE,
    lr_factor,
    to_device,
    tune_thresholds,
    yield_to_desktop,
)
from agentzero.policy.actions import LEAD_FRAMES
from agentzero.policy.corpus import CACHE, CORPUS
from agentzero.policy.data import session_tracks, window_starts
from agentzero.policy.model import (
    GRID_CELLS,
    Policy,
    PolicyConfig,
    hud_cell_dims,
    init_from_idm,
    load_policy,
    split_chunk,
)
from agentzero.policy.scene import SCENE_DIM, load_scene, scene_index
from agentzero.policy.train import (
    MIN_CONTEXT,
    WEIGHT_DECAY,
    forward,
    make_optimizer,
    save,
    validate,
)
from agentzero.refresh import ROOT, is_recording


@dataclass
class TokenTrack:
    """A video's tokens and the action at each frame."""

    name: str
    tokens: np.ndarray | torch.Tensor
    """float16 ``[F, d_model]``: each frame's token (the first frames have
    none; ``ranges`` start after them); a tensor when kept on the GPU, int8
    with ``scale`` when stored small."""
    mask: np.ndarray
    """bool ``[F]``: frames whose action counts."""
    buttons: np.ndarray
    """``[F, 22]``: bool, or float32, the IDM's probabilities."""
    sticks: np.ndarray
    """float32 ``[F, 4]`` raw."""
    gyro: np.ndarray
    """float32 ``[F, 3]`` degrees per frame, rest bias removed."""
    bias: np.ndarray
    """float32 ``[3]``: the removed bias."""
    turn_coef: np.ndarray
    """float32 ``[3]``: the camera turn fit, NaN without one."""
    ranges: list[tuple[int, int]]
    """Frame ranges windows (and their targets) stay inside."""
    scale: torch.Tensor | None = None
    """float ``[d_model]``: what an int8 token's step is worth, None for
    float16 tokens."""
    scene: np.ndarray | torch.Tensor | None = None
    """float16 ``[ceil(F / EVERY), SCENE_DIM]``: the scene features
    (:mod:`agentzero.policy.scene`), None without."""
    cells: np.ndarray | None = None
    """float16 ``[F, cells]``: the IDM's grid cells each token's frame
    vector came from (:func:`load_cells`), None without."""

    def read(self, index) -> torch.Tensor:
        """The tokens at ``index`` (a slice or frames) as a float tensor."""
        tokens = torch.as_tensor(self.tokens[index])
        return tokens if self.scale is None else tokens.float() * self.scale

    def read_scene(self, start: int, stop: int) -> torch.Tensor:
        """Frames ``[start, stop)``'s scene features, each the newest sample
        at or before it."""
        return torch.as_tensor(self.scene[scene_index(np.arange(start, stop))])


def idm_pos_weight(run: Path) -> np.ndarray:
    """float ``[22]``: the weight each button's pressed frames had in the
    loss of the IDM trained in ``run`` (its ``args.json``: the split's
    training frames, the cap), recomputed as its trainer did."""
    args = json.loads((run / "args.json").read_text())
    cap = args.get("pos_weight_cap", 10.0)
    if not cap:
        return np.ones(len(BUTTON_NAMES), np.float32)
    splits = read_splits(Path(args["splits"]))
    root = Path(args.get("root") or splits["root"])
    pressed, frames = np.zeros(len(BUTTON_NAMES)), 0
    loaded = {}
    for r in splits["train"]:
        if r.session not in loaded:
            loaded[r.session] = load_session(root / r.session)
        actions = loaded[r.session].segment(r.segment).actions
        mask = actions.mask[r.start : r.stop]
        pressed += actions.buttons[r.start : r.stop][mask].sum(0)
        frames += int(mask.sum())
    rates = torch.tensor(pressed / max(frames, 1), dtype=torch.float32)
    return button_pos_weight(rates, cap).numpy()


def calibrated(probs: np.ndarray, pos_weight: np.ndarray) -> np.ndarray:
    """An IDM's button probabilities as probabilities: trained with each
    button's pressed frames weighing ``pos_weight``, it overstates the odds
    of a press by that factor (the weighted loss is least at odds ``w p /
    (1 - p)``), so the odds are divided by it."""
    q = probs.astype(np.float32)
    return q / np.maximum(q + pos_weight * (1 - q), 1e-6)


def job_files(cache: Path) -> list[Path]:
    """The token cache's job files (``<video id>/job-NN.npz``) in the same
    order on every OS: by name, case-sensitive (``sorted(Path)`` folds case
    on Windows, which would give a pack another order and rebuild it)."""
    return sorted(cache.glob("*/job-*.npz"), key=lambda p: (p.parent.name, p.stem))


def corpus_tracks(
    cache: Path,
    turn_coef: np.ndarray,
    bias: np.ndarray,
    pos_weight: np.ndarray | None = None,
    jobs: set[str] | None = None,
    device: torch.device | None = None,
    int8: bool = False,
    scene: Path | None = None,
    cells: Path | None = None,
) -> list:
    """One track per labelled corpus job under ``cache`` (``<video
    id>/job-NN.npz``, see :func:`agentzero.policy.corpus.save_job`), only
    those named in ``jobs`` (``<video id>/job-NN``) when given: frames with a
    token inside a wave count; the button probabilities are the soft
    targets, :func:`calibrated` with the labelling IDM's ``pos_weight`` when
    given. With ``device``, the tokens are kept there (tens of hours take
    gigabytes); ``int8`` stores them in a quarter of float32's room (each
    dimension of each job to its largest value in 127 steps: under 1% of a
    dimension's spread); ``scene``, the cache of their scene features."""
    tracks = []
    for path in job_files(cache):
        if path.parent.name == "sessions":
            continue
        if jobs is not None and f"{path.parent.name}/{path.stem}" not in jobs:
            continue
        data = np.load(path)
        first = int(np.argmax(data["valid"]))
        tokens, scale, features = data["tokens"], None, None
        if device is not None:
            tokens = torch.from_numpy(tokens).to(device)
        if int8:
            tokens, scale = quantized(tokens, first)
        if scene is not None:
            name = f"{path.parent.name}/{path.stem}"
            features = load_scene(scene, name, len(tokens))
            if device is not None:
                features = torch.from_numpy(features).to(device)
        tracks.append(
            TokenTrack(
                name=f"{path.parent.name}/{path.stem}",
                tokens=tokens,
                mask=data["in_wave"],
                buttons=data["button_probs"].astype(np.float32)
                if pos_weight is None
                else calibrated(data["button_probs"], pos_weight),
                sticks=data["sticks"],
                gyro=data["gyro"],
                bias=bias,
                turn_coef=turn_coef,
                ranges=[(first, len(data["valid"]))],
                scale=scale,
                scene=features,
                cells=None
                if cells is None
                else load_cells(
                    cells, f"{path.parent.name}/{path.stem}", len(data["valid"])
                ),
            )
        )
    return tracks


def quantized(tokens, first: int) -> tuple[torch.Tensor, torch.Tensor]:
    """float16 tokens ``[F, d]`` (array or tensor) as int8 and the step of
    each dimension: its largest size from frame ``first`` on in 127 steps."""
    x = torch.as_tensor(tokens).float()
    scale = (x[first:].abs().amax(0) / 127).clamp(min=1e-6)
    return (x / scale).round().clamp(-127, 127).to(torch.int8), scale


CELL_SHIFT = 2
"""A token at frame ``t`` holds the IDM's vector of frame ``t - 2``
(:data:`agentzero.policy.corpus.STEM_SHIFT`), so its cells are that
frame's too."""


def load_cells(root: Path, name: str, frames: int) -> np.ndarray:
    """float16 ``[frames, cells]``: the IDM's grid cells of a job
    (``<root>/<video>/job-NN.npz``) or a session's segment
    (``<root>/sessions/<session>/<stem>.npz``) as the tokens' positions read
    them (frame ``t``'s row holds frame ``t - CELL_SHIFT``'s cells; zeros
    where it has none)."""
    data = np.load(root / f"{name}.npz")
    cells = data["cells"]
    out = np.zeros((frames, cells.shape[1]), np.float16)
    first, stop = int(data["first"]), int(data["stop"])
    rows = np.arange(frames) - CELL_SHIFT
    ok = (rows >= first) & (rows < min(stop, len(cells)))
    out[ok] = cells[rows[ok]]
    return out


def held_out(path: Path) -> set[str]:
    """The corpus videos (``<video id>``) and jobs (``<video id>/job-NN``)
    a file lists, one a line, kept out of training to score imitation on."""
    return {line.strip() for line in path.read_text().splitlines() if line.strip()}


def session_token_tracks(
    sessions, ranges, cache: Path, scene: Path | None = None, cells: Path | None = None
) -> list[TokenTrack]:
    """The job sessions' tracks (:func:`~agentzero.policy.data.session_tracks`)
    with their tokens from ``cache`` (``<session>/<segment stem>.npz``),
    their scene features from ``scene`` and their grid cells from ``cells``
    (:func:`load_cells`) when given."""
    tracks = []
    for track in session_tracks(sessions, ranges):
        session, video = track.name.split("/")
        data = np.load(cache / session / f"{Path(video).stem}.npz")
        first = int(np.argmax(data["valid"]))
        frames = min(len(track.mask), len(data["valid"]))
        tracks.append(
            TokenTrack(
                name=track.name,
                tokens=data["tokens"][:frames],
                mask=track.mask[:frames],
                buttons=track.buttons[:frames],
                sticks=track.sticks[:frames],
                gyro=track.gyro[:frames],
                bias=track.bias,
                turn_coef=track.turn_coef,
                ranges=[
                    (max(a, first), min(b, frames))
                    for a, b in track.ranges
                    if min(b, frames) > max(a, first)
                ],
                scene=None if scene is None else load_scene(scene, track.name, frames),
                cells=None
                if cells is None
                else load_cells(
                    cells, f"sessions/{session}/{Path(video).stem}", frames
                ),
            )
        )
    return tracks


class TokenWindows(Dataset):
    """Windows of tokens with the actions ``lead`` frames later, as
    :class:`~agentzero.policy.data.PolicyWindows` gives frames; with
    ``future``, also the tokens of the ``future`` frames after the window
    (``ahead``, zeros past the video's end; ``ahead_count`` of them are
    real), for :class:`FutureHead`; with ``extra``, the targets run
    ``extra`` frames past the window (``--chunk``)."""

    def __init__(
        self,
        tracks: list[TokenTrack],
        length: int,
        lead: int,
        stride: int = 1,
        min_context: int = 0,
        future: int = 0,
        extra: int = 0,
    ):
        if lead < 1:
            raise ValueError("lead must be at least 1: the frames would show it")
        self.tracks = tracks
        self.length = length
        self.lead = lead
        self.min_context = min_context
        self.future = future
        self.extra = extra
        self.windows = [
            (k, start)
            for k, track in enumerate(tracks)
            for start in window_starts(track.ranges, length, lead, stride)
        ]

    def __len__(self) -> int:
        return len(self.windows)

    def __getitem__(self, index: int) -> dict[str, torch.Tensor]:
        k, start = self.windows[index]
        track = self.tracks[k]
        target = np.arange(start, start + self.length + self.extra) + self.lead
        inside = target < len(track.mask)  # --chunk's targets past the end
        target = np.minimum(target, len(track.mask) - 1)
        mask = track.mask[target] & inside
        mask[: max(0, self.min_context - 1)] = False
        stop = start + self.length
        item = {}
        if self.future:
            ahead = track.read(slice(stop, stop + self.future))
            item["ahead_count"] = torch.tensor(len(ahead))
            missing = self.future - len(ahead)
            item["ahead"] = torch.cat([ahead, ahead.new_zeros(missing, ahead.shape[1])])
        if track.scene is not None:
            item["scene"] = track.read_scene(start, stop)
        if track.cells is not None:
            item["cells"] = torch.as_tensor(track.cells[start:stop])
        return item | {
            "tokens": track.read(slice(start, stop)),
            "mask": torch.from_numpy(mask),
            "buttons": torch.from_numpy(track.buttons[target]),
            "sticks": torch.from_numpy(track.sticks[target]),
            "gyro": torch.from_numpy(track.gyro[target]),
            "turn_coef": torch.from_numpy(track.turn_coef),
            "frame_index": torch.arange(start, start + self.length),
            "target_index": torch.from_numpy(target),
        }


class FutureHead(nn.Module):
    """B2's auxiliary head (``--future-weight``): from each position's
    transformer state (:meth:`~agentzero.policy.model.Policy.states`), the
    tokens of the next ``horizon`` frames, as residuals from the position's
    own token in units of each dimension's spread (``std``). Starts at
    zero: every future as the token now."""

    def __init__(self, d_model: int, horizon: int, width: int = 0):
        super().__init__()
        self.horizon = horizon
        self.linear = nn.Linear(width or d_model, horizon * d_model)
        nn.init.zeros_(self.linear.weight)
        nn.init.zeros_(self.linear.bias)
        self.register_buffer("std", torch.ones(d_model))

    def loss(self, states: torch.Tensor, batch: dict) -> torch.Tensor:
        """Squared error per dimension (in units of ``std``) of the
        predicted tokens, averaged over the frames ahead that exist and the
        positions of ``batch["mask"]``.

        Args:
            states: ``[B, T, width]`` the transformer's states.
            batch: :class:`TokenWindows`' ``tokens`` ``[B, T, d]``, ``ahead``
                ``[B, horizon, d]``, ``ahead_count`` ``[B]`` and ``mask``.
        """
        b, t, _ = states.shape
        k, d = self.horizon, batch["tokens"].shape[-1]
        sequence = torch.cat([batch["tokens"].float(), batch["ahead"].float()], 1)
        # Position i's future: tokens i + 1 to i + k
        future = sequence.unfold(1, k, 1)[:, 1 : t + 1].transpose(-1, -2)
        target = (future - sequence[:, :t, None]) / self.std
        guess = self.linear(states).view(b, t, k, d).float()
        error = ((guess - target) ** 2).mean(-1)  # [B, T, k]
        index = torch.arange(t, device=states.device)[:, None] + torch.arange(
            1, k + 1, device=states.device
        )
        exists = index < t + batch["ahead_count"][:, None, None]
        weight = (exists & batch["mask"][:, :, None]).float()
        return (error * weight).sum() / weight.sum().clamp(min=1.0)


def token_spread(
    tracks: list[TokenTrack], samples: int = 100_000, seed: int = 0
) -> torch.Tensor:
    """float ``[d_model]``: each dimension's spread over counted frames of
    the tracks' ranges (a random sample)."""
    rng = np.random.default_rng(seed)
    per = max(1, samples // max(len(tracks), 1))
    picked = []
    for track in tracks:
        frames = np.concatenate(
            [np.flatnonzero(track.mask[a:b]) + a for a, b in track.ranges]
        )
        if len(frames):
            chosen = rng.choice(frames, min(per, len(frames)), replace=False)
            picked.append(track.read(np.sort(chosen)).float().cpu())
    return torch.cat(picked).std(0).clamp(min=1e-3)


SCENE_TOP_LEFT = np.arange(768, SCENE_DIM, 4)
"""The scene features' numbers of its top-left cell (after the pooled 768:
the 2 x 2 cells, channel-major), where the wave, timer and eggs are."""


def hud_blank(
    windows: int, cells: int, chance: float, rng: np.random.Generator
) -> tuple[torch.Tensor, np.ndarray]:
    """Which grid-cell numbers each window blanks (``--blank-hud``): the top
    HUD's cells (wave, timer, eggs; the special's gauge) in a share
    ``chance`` of the windows, the text box's in another, independently.
    Returns bool ``[windows, cells]`` and the windows whose top HUD is
    blanked (their scene's top-left cell goes too)."""
    blank = np.zeros((windows, cells), bool)
    top = rng.random(windows) < chance
    text = rng.random(windows) < chance
    blank[np.ix_(top, hud_cell_dims("top"))] = True
    blank[np.ix_(text, hud_cell_dims("text"))] = True
    return torch.from_numpy(blank), top


def augment_scene(scene: torch.Tensor, dropout: float, noise: float) -> torch.Tensor:
    """Training's scene features ``[B, T, SCENE_DIM]``, disturbed so that
    they are harder to learn jobs by heart from: Gaussian noise of ``noise``
    times each frame's spread over its numbers, then dropout of a
    ``dropout`` share of the numbers (the tokens cannot be augmented as
    pictures are; this is the scene's counterpart of token dropout)."""
    scene = scene.float()
    if noise > 0:
        spread = scene.std(-1, keepdim=True)
        scene = scene + noise * spread * torch.randn_like(scene)
    if dropout > 0:
        scene = nn.functional.dropout(scene, dropout, training=True)
    return scene


FIRST_STAGE = {
    "steps": 4000,
    "lr": 3e-4,
    "warmup": 200,
    "val_every": 250,
    "patience": PATIENCE,
}
"""The defaults of a first stage (``--init-idm``)."""

FINE_TUNE = {"steps": 600, "lr": 3e-5, "warmup": 100, "val_every": 20, "patience": 0}
"""The defaults of a second stage (``--init``), on the player's own sessions.
Those hold about 1.2 hours (splits v2's twelve job sessions), and a batch of
32 windows of 240 frames covers 6% of them: the recipe of f12-yes and advbs
(1e-4 for up to 2000 steps, validated every 100) reached its best validation
loss at step 100, after about 6 passes, and learnt the sessions by heart
after (sj-base, in eval mode: the training sessions' loss 4.25 at step 100,
3.07 at 600; the held-out ones' 4.41 and 5.19). The last fifth of each
training session held out instead turned at the same step, so this is not
a mismatch between the sessions. Validated every 20 steps, 1e-4 bottoms at
4.387 (step 120) and rises again; 3e-5 reaches 4.384 (step 280) and stays
there to step 600 (4.39), so the best checkpoint no longer hangs on a sharp
minimum at the warmup's end."""


def mix_batches(own: dict, corpus: dict) -> dict:
    """One batch of the player's windows and the corpus's (``--mix-corpus``),
    as the training loop reads them: the keys both hold, the player's cast
    to the corpus's types (their buttons, pressed or not, as
    probabilities)."""
    keys = [k for k in own if k in corpus]
    return {k: torch.cat([own[k].to(corpus[k].dtype), corpus[k]]) for k in keys}


def mixed(own_loader, corpus_loader, device: torch.device):
    """The training batches of ``--mix-corpus``: each of the player's windows
    with as many of the corpus's as its share asks, on ``device``."""
    from agentzero.policy.stream import to_float

    for own, corpus in zip(own_loader, corpus_loader):
        corpus = to_float(to_device(corpus, device))
        yield mix_batches(to_device(own, device), corpus)


STICK_REST = int(STICK.encode(torch.tensor([STICK_CENTER]))[0])
TURN_REST = int(TURN.encode(torch.tensor([0.0]))[0])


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
    model: Policy,
    states: torch.Tensor,
    batch: dict,
    args: argparse.Namespace,
    pos_weight: torch.Tensor | None,
) -> torch.Tensor:
    """``--adversary-weight``: the adversary heads' loss on the present
    action (for the position whose target is frame ``t``, the target of the
    position ``lead`` before it, which the frames it sees already show),
    reading the states through :class:`ReverseGrad`: the heads learn to read
    it, the transformer to hide it."""
    lead = model.config.lead
    reversed_states = ReverseGrad.apply(states[:, lead:], args.adversary_weight)
    outputs = model.read(reversed_states, model.adversary)
    present = {key: batch[key][:, :-lead] for key in ("buttons", "sticks", "gyro")} | {
        "turn_coef": batch["turn_coef"]
    }
    mask = batch["mask"][:, lead:] & batch["mask"][:, :-lead]
    losses = idm_loss(
        outputs,
        targets(present),
        mask,
        pos_weight,
        args.component_weight,
        consistency_weight=args.consistency_weight,
    )
    parts = args.adversary_parts.split(",")
    if "all" in parts:
        return losses["total"]
    return sum(LOSS_WEIGHTS[k] * losses[k] for k in parts)


HORIZON_VALID = 0.8
"""Share of a horizon's frames that must count for its summary to be a
target."""


def horizon_targets(batch: dict, t: int, horizon: int):
    """The summary of the ``horizon`` frames from each of a window's ``t``
    targets on (``batch`` holds the window's targets and at least
    ``horizon - 1`` after them): ``any`` and ``held`` float ``[B, t, 22]``
    (a button pressed at least once, the share of the counted frames it is
    held), ``stick`` ``[B, t, 2]`` (the mean left stick, rest 0, full tilt
    about 1), ``turn`` ``[B, t, 2]`` (the total camera turn over the
    horizon, over ``horizon`` times :data:`~agentzero.idm.model.TURN_NORM`),
    and ``weight`` ``[B, t]`` (positions whose horizon counts at least
    :data:`HORIZON_VALID` of its frames)."""
    count = batch["mask"].float()
    pressed = (batch["buttons"] > 0.5).float() * count[..., None]
    stick = (batch["sticks"][..., :2].float() - STICK_CENTER) / 1700 * count[..., None]
    coef = batch["turn_coef"].float()
    coef = torch.where(coef.isnan(), 0.0, coef)
    moved = turn(batch["gyro"].float(), batch["sticks"].float(), coef[:, None])
    moved = moved * count[..., None]

    def window(x):  # sums over [p, p + horizon) for p < t
        c = torch.cat([torch.zeros_like(x[:, :1]), x.cumsum(1)], 1)
        return c[:, horizon : horizon + t] - c[:, :t]

    n = window(count[..., None])
    denom = n.clamp(min=1.0)
    norm = moved.new_tensor(TURN_NORM) * horizon
    return {
        "any": (window(pressed) > 0).float(),
        "held": window(pressed) / denom,
        "stick": window(stick) / denom,
        "turn": window(moved) / norm,
        "weight": (n[..., 0] >= HORIZON_VALID * horizon).float()
        * batch["mask"][:, :t].float(),
    }


def horizon_loss(logits: torch.Tensor, batch: dict, t: int, horizons) -> torch.Tensor:
    """The planning heads' loss (``--horizons``), mean over the horizons: the
    buttons' pressed-at-least-once and share-held by binary cross-entropy,
    the stick and the turn by a smooth L1."""
    losses = []
    for k, horizon in enumerate(horizons):
        target = horizon_targets(batch, t, horizon)
        out = logits[:, :, k].float()
        b = len(BUTTON_NAMES)
        per = (
            nn.functional.binary_cross_entropy_with_logits(
                out[..., :b], target["any"], reduction="none"
            ).mean(-1)
            + nn.functional.binary_cross_entropy_with_logits(
                out[..., b : 2 * b], target["held"], reduction="none"
            ).mean(-1)
            + nn.functional.smooth_l1_loss(
                out[..., 2 * b : 2 * b + 2], target["stick"], reduction="none"
            ).mean(-1)
            + nn.functional.smooth_l1_loss(
                out[..., 2 * b + 2 :], target["turn"], reduction="none"
            ).mean(-1)
        )
        w = target["weight"]
        losses.append((per * w).sum() / w.sum().clamp(min=1.0))
    return torch.stack(losses).mean()


SPAN = (4, 12)
"""Shortest and longest span of frames ``--present-dropout`` masks."""


def present_spans(
    b: int, t: int, share: float, rng: np.random.Generator, span=SPAN
) -> torch.Tensor:
    """bool ``[b, t]``: random runs of ``span`` frames in each window,
    about ``share`` of its positions (history dropout, as Wen et al. 2020):
    a position inside one sees neither its own frame's token (the motion of
    the action being done, which a policy copies) nor the span's before it,
    only older ones and the scene."""
    out = np.zeros((b, t), bool)
    for i in range(b):
        while out[i].mean() < share:
            length = int(rng.integers(span[0], span[1] + 1))
            first = int(rng.integers(0, max(1, t - length + 1)))
            out[i, first : first + length] = True
    return torch.from_numpy(out)


def settled_changes(states: torch.Tensor, hold: int) -> torch.Tensor:
    """bool ``[B, T, C]`` states -> bool ``[B, T]``: frames where one of
    them changes and both the old state and the new one last ``hold``
    frames (the labels' one-frame flicker is not a change); frames too near
    either end of the window to tell are not."""
    b, t = states.shape[:2]
    out = torch.zeros(b, t, dtype=torch.bool, device=states.device)
    if t <= 2 * hold:
        return out
    at = torch.arange(hold, t - hold + 1, device=states.device)
    new, old = states[:, at], states[:, at - 1]
    ok = new != old
    for j in range(1, hold):
        ok &= states[:, at + j] == new
    for j in range(2, hold + 1):
        ok &= states[:, at - j] == old
    out[:, at] = ok.any(-1)
    return out


def keyframes(
    target: dict[str, torch.Tensor], dilate: int = 1, hold: int = 3
) -> torch.Tensor:
    """bool ``[B, T]``: frames where the action changes and stays changed
    (:func:`settled_changes`: a button pressed or let go; the left stick,
    two bins or more off rest, or the camera, turning by two bins or more,
    starting or stopping), and the ``dilate`` frames each side: what
    repeating the last action misses (the "copycat" a policy with a history
    falls into). ``target`` is :func:`~agentzero.idm.actions.targets`'
    output. On Azu's labels about 14% of the frames change so (36% at any
    flicker), 36% with a frame each side."""
    pressed = target["buttons"] > 0.5
    moving = ((target["sticks"][..., :2] - STICK_REST).abs() >= 2).any(-1)
    parts = [pressed, moving[..., None]]
    if "turn" in target:
        parts.append(((target["turn"] - TURN_REST).abs() >= 2).any(-1)[..., None])
    change = settled_changes(torch.cat(parts, -1), hold)
    if dilate > 0:
        pooled = nn.functional.max_pool1d(
            change.float()[:, None], 2 * dilate + 1, 1, dilate
        )
        change = pooled[:, 0] > 0
    return change


def extra_targets(config: PolicyConfig) -> int:
    """Target frames a window needs past its own: the chunks' and the
    longest planning horizon's."""
    return max(config.chunk - 1, max(config.horizons, default=1) - 1)


def chunk_loss(
    model: Policy,
    logits: torch.Tensor,
    batch: dict,
    args: argparse.Namespace,
    pos_weight: torch.Tensor | None,
) -> torch.Tensor:
    """The later offsets' loss (``--chunk``): offset ``k``'s heads against
    the targets ``k`` frames after each position's own, the IDM's loss
    averaged over the offsets; ``batch`` holds the window's targets and the
    ``chunk - 1`` after it."""
    t = args.context
    later = split_chunk(logits, model.config.turn)
    losses = []
    for k in range(1, model.config.chunk):
        shifted = {
            key: batch[key][:, k : k + t] for key in ("buttons", "sticks", "gyro")
        } | {"turn_coef": batch["turn_coef"]}
        mask = batch["mask"][:, k : k + t].clone()
        mask[:, : max(0, args.min_context - 1)] = False
        if "weight" in batch:
            mask = mask * batch["weight"][:, k : k + t]
        outputs = {key: value[:, :, k - 1] for key, value in later.items()}
        losses.append(
            idm_loss(
                outputs,
                targets(shifted),
                mask,
                pos_weight,
                args.component_weight,
                consistency_weight=args.consistency_weight,
            )["total"]
        )
    return torch.stack(losses).mean()


EDGE_POS_WEIGHT = 10.0
"""Weight of a press's or release's frame in the edge loss (they are rare)."""


def edge_loss(logits: torch.Tensor, target: dict, mask: torch.Tensor) -> torch.Tensor:
    """The edge head's loss: binary cross-entropy of each button's onset
    (pressed, not the frame before) and offset (let go) at every counted
    frame after a window's first."""
    pressed = target["buttons"] > 0.5
    edges = torch.zeros_like(logits, dtype=torch.float32)
    edges[:, 1:, 0] = (pressed[:, 1:] & ~pressed[:, :-1]).float()
    edges[:, 1:, 1] = (~pressed[:, 1:] & pressed[:, :-1]).float()
    weight = mask.float().clone()
    weight[:, 0] = 0
    bce = nn.functional.binary_cross_entropy_with_logits(
        logits.float(),
        edges,
        reduction="none",
        pos_weight=logits.new_tensor(EDGE_POS_WEIGHT, dtype=torch.float32),
    )
    return (bce.mean((-2, -1)) * weight).sum() / weight.sum().clamp(min=1.0)


def token_rates(tracks: list[TokenTrack]) -> torch.Tensor:
    """float ``[22]``: each button's pressed share (mean probability) over
    the counted frames of the tracks' ranges."""
    pressed, frames = 0.0, 0
    for track in tracks:
        for start, stop in track.ranges:
            mask = track.mask[start:stop]
            pressed = pressed + track.buttons[start:stop][mask].sum(0)
            frames += int(mask.sum())
    return torch.as_tensor(pressed / max(frames, 1), dtype=torch.float32)


def main() -> None:
    """Command line entry point."""
    parser = argparse.ArgumentParser(
        description="Train the policy's transformer on cached tokens."
    )
    parser.add_argument("--splits", type=Path, default=Path("splits.json"))
    parser.add_argument("--cache", type=Path, help="default .cache/corpus/<idm run>")
    parser.add_argument("--out", type=Path, required=True)
    start = parser.add_mutually_exclusive_group(required=True)
    start.add_argument("--init-idm", type=Path, help="IDM checkpoint to start from")
    start.add_argument("--init", type=Path, help="policy checkpoint to continue")
    parser.add_argument(
        "--corpus", action="store_true", help="train on the corpus's IDM labels"
    )
    parser.add_argument(
        "--corpus-dir", type=Path, default=CORPUS, help="its segments.jsonl"
    )
    parser.add_argument("--steps", type=int, help="default 4000; 600 with --init")
    parser.add_argument("--batch", type=int, default=32, help="windows per step")
    parser.add_argument("--context", type=int, default=64)
    parser.add_argument("--lead", type=int, default=LEAD_FRAMES)
    parser.add_argument("--min-context", type=int, default=MIN_CONTEXT)
    parser.add_argument("--lr", type=float, help="default 3e-4; 3e-5 with --init")
    parser.add_argument("--warmup", type=int, help="default 200; 100 with --init")
    parser.add_argument("--dropout", type=float, default=0.2)
    parser.add_argument("--token-dropout", type=float, default=0.1)
    parser.add_argument("--weight-decay", type=float, default=WEIGHT_DECAY)
    parser.add_argument(
        "--keyframe-weight",
        type=float,
        default=0.0,
        help="extra weight of the frames where the action changes (keyframes)",
    )
    parser.add_argument("--keyframe-dilate", type=int, default=1)
    parser.add_argument(
        "--keyframe-hold",
        type=int,
        default=3,
        help="frames the old and the new action last for a change to count",
    )
    parser.add_argument(
        "--adversary-weight",
        type=float,
        default=0.0,
        help="adversary heads read the present action through a gradient "
        "reversed by this weight (against the copycat)",
    )
    parser.add_argument(
        "--adversary-parts",
        default="all",
        help="which of the present action the adversary reads: all, or some of "
        "buttons,sticks,gyro,turn (the camera's own continuity is no copy)",
    )
    parser.add_argument(
        "--present-dropout",
        type=float,
        default=0.0,
        help="share of positions whose tokens a learned mask token replaces, "
        "in spans of 4 to 12 frames (the scene kept)",
    )
    parser.add_argument(
        "--present-span",
        type=int,
        nargs=2,
        default=SPAN,
        metavar=("SHORTEST", "LONGEST"),
        help="frames a --present-dropout span lasts",
    )
    parser.add_argument(
        "--chunk",
        type=int,
        default=1,
        help="target frames predicted at once (action chunking; --init-idm)",
    )
    parser.add_argument(
        "--stick-joint",
        action="store_true",
        help="the left stick as one categorical: rest, or a partial or full "
        "push in one of 16 directions (--init-idm; a checkpoint with one keeps it)",
    )
    parser.add_argument(
        "--horizons",
        type=int,
        nargs="*",
        default=[],
        help="planning heads: summaries of the next H frames (e.g. 30 60 150)",
    )
    parser.add_argument("--horizon-weight", type=float, default=0.5)
    parser.add_argument(
        "--chunk-weight",
        type=float,
        default=1.0,
        help="weight of the later offsets' loss (their mean)",
    )
    parser.add_argument(
        "--edge-weight",
        type=float,
        default=0.0,
        help="an edge head (each button's press and release) and its loss's weight",
    )
    parser.add_argument(
        "--scene-dropout",
        type=float,
        default=0.0,
        help="dropout on the scene features' numbers while training",
    )
    parser.add_argument(
        "--scene-noise",
        type=float,
        default=0.0,
        help="Gaussian noise on the scene features while training, times each "
        "frame's spread over its numbers",
    )
    parser.add_argument(
        "--cells",
        type=Path,
        help="the IDM's grid cells (cells_encode: <video>/job-NN.npz and "
        "sessions/<session>/<stem>.npz): the policy reads them beside its tokens",
    )
    parser.add_argument(
        "--blank-hud",
        type=float,
        default=0.0,
        help="with --cells: the share of windows whose HUD cells (top; the text "
        "box, independently) are blanked while training",
    )
    parser.add_argument("--pos-weight-cap", type=float, default=10.0)
    parser.add_argument("--component-weight", type=float, default=COMPONENT_WEIGHT)
    parser.add_argument(
        "--consistency-weight",
        type=float,
        default=1.0,
        help="multiplies the loss on the aim's expected turn (0: the bins' "
        "cross-entropy alone)",
    )
    parser.add_argument("--val-every", type=int, help="default 250; 20 with --init")
    parser.add_argument(
        "--patience", type=int, help=f"default {PATIENCE}; 0 (none) with --init"
    )
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--future-weight",
        type=float,
        default=0.0,
        help="B2: also predict the next frames' tokens (an auxiliary loss)",
    )
    parser.add_argument("--future-horizon", type=int, default=8)
    parser.add_argument(
        "--hidden", type=int, default=0, help="the transformer's width (0: the IDM's)"
    )
    parser.add_argument("--layers", type=int, help="default: the IDM's")
    parser.add_argument("--heads", type=int, help="default: the IDM's")
    parser.add_argument(
        "--fresh",
        action="store_true",
        help="the transformer and heads from scratch, only the frame encoder "
        "from --init-idm",
    )
    parser.add_argument(
        "--hold-out",
        type=Path,
        help="a file of corpus videos (or <video>/job-NN) to leave out and "
        "validate on (and for agentzero-future-eval --azu)",
    )
    parser.add_argument(
        "--rope",
        action="store_true",
        help="rotary positions (live play keeps keys and values)",
    )
    parser.add_argument(
        "--scene",
        type=Path,
        help="scene features' cache (agentzero-scene): the policy reads them too",
    )
    parser.add_argument(
        "--subset", type=Path, help="a file of the corpus videos or jobs to train on"
    )
    parser.add_argument(
        "--int8-tokens",
        action="store_true",
        help="the corpus's tokens as int8 on the GPU (room for bigger models)",
    )
    parser.add_argument(
        "--stream",
        action="store_true",
        help="read the corpus's windows from disk (int8, packed once) rather "
        "than keep them on the GPU",
    )
    parser.add_argument(
        "--workers", type=int, default=2, help="processes reading --stream's windows"
    )
    parser.add_argument(
        "--frame-weights",
        type=Path,
        help="each corpus frame's weight in the loss (.npz of float [frames] "
        "per job, keys <video>__job-NN: agentzero-value weights); --stream",
    )
    parser.add_argument(
        "--save-every",
        type=int,
        default=0,
        help="also keep step-N.pt every this many steps (at validations; 0: none)",
    )
    parser.add_argument(
        "--mix-corpus",
        type=float,
        default=0.0,
        metavar="SHARE",
        help="with --init: this share of each batch from the corpus's streamed "
        "windows (IDM labels) beside the player's, against learning them by heart",
    )
    args = parser.parse_args()
    recipe = FINE_TUNE if args.init else FIRST_STAGE
    for key, value in recipe.items():
        if getattr(args, key) is None:
            setattr(args, key, value)
    if args.mix_corpus and (args.corpus or args.stream or args.future_weight > 0):
        raise SystemExit("--mix-corpus mixes the corpus into the player's sessions")
    if not 0 <= args.mix_corpus < 1:
        raise SystemExit("--mix-corpus takes a share from 0 to 1")
    if args.stream and not args.corpus:
        raise SystemExit("--stream reads the corpus: --corpus")
    if args.stream and args.future_weight > 0:
        raise SystemExit("--stream has no future tokens (--future-weight)")
    if args.frame_weights and not args.stream:
        raise SystemExit("--frame-weights weighs --stream's windows")
    yield_to_desktop()
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    splits = read_splits(args.splits)
    root = Path(splits["root"])
    if any(is_recording(p) for p in find_sessions(root)):
        raise SystemExit("the studio is recording; no GPU work")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if args.init_idm is not None:
        idm = load_checkpoint(args.init_idm)
        run = args.init_idm.resolve().parent.name
        # The IDM's sizes: its per-frame layers made the tokens
        sizes = ("d_model", "layers", "heads", "mlp_ratio", "height", "width")
        sizes += ("motion", "pool", "flow", "turn")
        chosen = {"layers": args.layers, "heads": args.heads}
        config = PolicyConfig(
            context=args.context,
            dropout=args.dropout,
            token_dropout=args.token_dropout,
            lead=args.lead,
            hidden=args.hidden,
            scene=SCENE_DIM if args.scene else 0,
            rope=args.rope,
            edges=args.edge_weight > 0,
            chunk=args.chunk,
            stick_joint=args.stick_joint,
            horizons=tuple(args.horizons),
            mask_token=args.present_dropout > 0,
            adversary=args.adversary_weight > 0,
            cells=GRID_CELLS[0] * GRID_CELLS[1] * GRID_CHANNELS if args.cells else 0,
            **{k: v for k, v in idm["config"].items() if k in sizes}
            | {k: v for k, v in chosen.items() if v},
        )
        model = Policy(config, pretrained=False)
        if args.fresh:  # the frame encoder and cell motion only
            parts = ("encoder.", "flow.")
            idm = {
                "model": {k: v for k, v in idm["model"].items() if k.startswith(parts)}
            }
        counts = init_from_idm(model, idm)
        print(f"from {args.init_idm}: {counts['copied']} tensors copied")
        if model.cell_project is not None:  # the IDM's projection of its cells
            model.cell_project.copy_(model.encoder.project.weight.detach())
    else:
        saved = load_checkpoint(args.init)
        run = Path(saved["args"]["cache"]).name if saved["args"].get("cache") else None
        run = run or Path(saved["args"]["init_idm"]).parent.name
        model = load_policy(args.init)
        if model.config.lead != args.lead:
            raise SystemExit(f"{args.init} predicts {model.config.lead} frames ahead")
        if args.edge_weight > 0 and not model.config.edges:
            raise SystemExit(f"{args.init} has no edge head (--edge-weight)")
        if args.present_dropout > 0 and not model.config.mask_token:
            raise SystemExit(f"{args.init} has no mask token (--present-dropout)")
        if args.adversary_weight > 0 and not model.config.adversary:
            raise SystemExit(f"{args.init} has no adversary (--adversary-weight)")
        if args.stick_joint and not model.config.stick_joint:
            raise SystemExit(f"{args.init} has a head per stick axis (--stick-joint)")
        if bool(model.config.cells) != bool(args.cells):
            raise SystemExit(
                f"{args.init} {'reads' if model.config.cells else 'does not read'} grid cells (--cells)"
            )
        print(f"from {args.init} (step {saved['step']})")
    args.cache = args.cache or CACHE / run
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "args.json").write_text(json.dumps(vars(args), indent=2, default=str))

    left_out = skipped_sessions()
    names = sorted({r.session for p in ("train", "val") for r in splits[p]} - left_out)
    sessions = [load_session(root / name) for name in names]
    if model.config.scene and not args.scene:
        raise SystemExit("the policy reads scene features: --scene")
    scene = args.scene if model.config.scene else None
    cells = args.cells if model.config.cells else None
    own_train = session_token_tracks(
        sessions, splits["train"], args.cache / "sessions", scene, cells
    )
    val_tracks = session_token_tracks(
        sessions, splits["val"], args.cache / "sessions", scene, cells
    )
    bias = np.mean([t.bias for t in own_train], 0).astype(np.float32)
    coefs = [t.turn_coef for t in own_train if not np.isnan(t.turn_coef).any()]
    coef = np.mean(coefs, 0).astype(np.float32)
    if args.corpus:
        # The labels' IDM: runs/<the cache's name>
        weight = idm_pos_weight(ROOT / "runs" / args.cache.name)
        print(
            "labels calibrated for the IDM's button weights: "
            + ", ".join(f"{n} {w:.1f}" for n, w in zip(BUTTON_NAMES, weight) if w != 1),
            flush=True,
        )
        # The corpus's index as it is now: dives marked since are left out
        jobs = {
            f"{job['id']}/job-{job['job']:02d}"
            for job in read_segments(args.corpus_dir / "segments.jsonl")
        }
        azu_tracks = []
        if args.hold_out:  # validated on, never trained on
            held = held_out(args.hold_out)
            kept = {j for j in jobs if j in held or j.split("/")[0] in held}
            jobs -= kept
            azu_tracks = corpus_tracks(
                args.cache, coef, bias, weight, kept, scene=scene, cells=cells
            )
        if args.subset:
            chosen = held_out(args.subset)
            jobs = {j for j in jobs if j in chosen or j.split("/")[0] in chosen}
        if args.stream:  # imported here: it imports this module
            from agentzero.policy.stream import (
                StreamWindows,
                ensure_cells,
                ensure_pack,
                to_float,
            )

            weights = None
            if args.frame_weights:
                saved = np.load(args.frame_weights)
                weights = {
                    k.replace("__", "/"): saved[k].astype(np.float32)
                    for k in saved.files
                }
            pack = ensure_pack(args.cache, args.corpus_dir, scene)
            if cells is not None:
                ensure_cells(pack, cells)
            train_set = StreamWindows(
                pack,
                jobs,
                args.context,
                args.lead,
                coef,
                args.min_context,
                scene is not None,
                weights,
                extra_targets(model.config),
                cells is not None,
            )
            train_tracks = train_set.names
        else:
            train_tracks = corpus_tracks(
                args.cache,
                coef,
                bias,
                weight,
                jobs,
                device,
                args.int8_tokens,
                scene,
                cells,
            )
        labelled = len(list(args.cache.glob("*/job-*.npz")))
        print(
            f"{len(train_tracks)} of {labelled} labelled jobs in the index "
            "(dives left out)",
            flush=True,
        )
    else:
        train_tracks, azu_tracks = own_train, []
        if args.mix_corpus:  # the corpus's windows beside the player's
            from agentzero.policy.stream import StreamWindows, ensure_pack

            jobs = {
                f"{job['id']}/job-{job['job']:02d}"
                for job in read_segments(args.corpus_dir / "segments.jsonl")
            }
            if args.hold_out:
                held = held_out(args.hold_out)
                jobs = {
                    j for j in jobs if j not in held and j.split("/")[0] not in held
                }
            corpus_set = StreamWindows(
                ensure_pack(args.cache, args.corpus_dir, scene),
                jobs,
                args.context,
                args.lead,
                coef,
                args.min_context,
                scene is not None,
                None,
                extra_targets(model.config),
            )
            print(
                f"mixed with {len(corpus_set.names)} corpus jobs "
                f"({corpus_set.counted / 30 / 3600:.2f} h counted), "
                f"{args.mix_corpus:.0%} of each batch",
                flush=True,
            )
    future = args.future_horizon if args.future_weight > 0 else 0
    if args.stream:
        counted, rates = train_set.counted, train_set.rates()
    else:
        train_set = TokenWindows(
            train_tracks,
            args.context,
            args.lead,
            1,
            args.min_context,
            future,
            extra_targets(model.config),
        )
        counted = sum(int(t.mask.sum()) for t in train_tracks)
        rates = token_rates(train_tracks)
    val_set = TokenWindows(
        val_tracks, args.context, args.lead, args.context, args.min_context
    )
    print(
        f"{len(train_tracks)} training tracks "
        f"({'corpus, IDM labels' if args.corpus else 'own job sessions'}), "
        f"{counted / 30 / 3600:.2f} h counted; {len(train_set)} training windows, "
        f"{len(val_set)} validation windows; lead {args.lead} frames",
        flush=True,
    )
    pos_weight = (
        button_pos_weight(rates, args.pos_weight_cap).to(device)
        if args.pos_weight_cap > 0
        else None
    )
    if args.init_idm is not None:
        model.gyro_bias.copy_(torch.from_numpy(bias))
        model.turn_coef.copy_(torch.from_numpy(coef))
    for part in (model.encoder, model.flow):
        if part is not None:
            part.requires_grad_(False)
    model.to(device)
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"trainable parameters: {trainable / 1e6:.1f}M (frame encoder frozen)")
    optimizer = make_optimizer(model, args.lr, args.lr, args.weight_decay)
    head, extra = None, {}
    if future:
        head = FutureHead(model.config.d_model, future, model.config.hidden)
        saved = (
            torch.load(args.init, map_location="cpu", weights_only=False)
            if args.init
            else {}
        )
        if "future_head" in saved:
            head.load_state_dict(saved["future_head"])
        else:
            head.std.copy_(token_spread(train_tracks))
        head.to(device)
        for decay, params in (
            (True, [head.linear.weight]),
            (False, [head.linear.bias]),
        ):
            optimizer.add_param_group(
                {
                    "params": params,
                    "lr": args.lr,
                    "base_lr": args.lr,
                    "weight_decay": args.weight_decay if decay else 0.0,
                }
            )
        print(
            f"future head: the next {future} frames' tokens, weight {args.future_weight}"
        )

    generator = torch.Generator().manual_seed(args.seed)
    own_batch = args.batch - round(args.batch * args.mix_corpus)
    sampler = RandomSampler(
        train_set, True, args.steps * own_batch, generator=generator
    )
    if args.stream:  # a batch an item, read and pinned beside the training
        train_loader = DataLoader(
            train_set,
            None,
            sampler=BatchSampler(sampler, args.batch, drop_last=True),
            num_workers=args.workers,
            pin_memory=device.type == "cuda",
            persistent_workers=args.workers > 0,
            prefetch_factor=4 if args.workers > 0 else None,
            worker_init_fn=functools.partial(exit_with, os.getpid()),
        )
    else:
        train_loader = DataLoader(train_set, own_batch, sampler=sampler, drop_last=True)
    if args.mix_corpus:
        corpus_batch = args.batch - own_batch
        corpus_sampler = RandomSampler(
            corpus_set, True, args.steps * corpus_batch, generator=generator
        )
        corpus_loader = DataLoader(
            corpus_set,
            None,
            sampler=BatchSampler(corpus_sampler, corpus_batch, drop_last=True),
            num_workers=args.workers,
            pin_memory=device.type == "cuda",
            persistent_workers=args.workers > 0,
            prefetch_factor=4 if args.workers > 0 else None,
            worker_init_fn=functools.partial(exit_with, os.getpid()),
        )
        train_loader = mixed(train_loader, corpus_loader, device)
    val_loader = DataLoader(val_set, 64)
    azu_loader = DataLoader(
        TokenWindows(
            azu_tracks, args.context, args.lead, args.context, args.min_context
        ),
        64,
    )
    log = (args.out / "metrics.jsonl").open("a")
    model.train()
    best, stale = math.inf, 0
    started = time.time()
    sums, timed = {}, 0
    keyed = [0, 0]  # keyframes among the counted frames (--keyframe-weight)
    span_rng = np.random.default_rng(args.seed)  # --present-dropout's spans
    print(f"training {args.steps} steps, output in {args.out}", flush=True)
    for step, batch in enumerate(train_loader, 1):
        batch = to_device(batch, device)
        if args.stream:
            batch = to_float(batch)
        if "cells" in batch:  # the grid cells into the tokens (--cells)
            blank = None
            if args.blank_hud > 0:
                blank, top = hud_blank(
                    len(batch["cells"]),
                    batch["cells"].shape[-1],
                    args.blank_hud,
                    span_rng,
                )
                blank = blank.to(device)
                if "scene" in batch and top.any():  # the scene's top-left cell too
                    gone = torch.zeros(
                        len(top), 1, batch["scene"].shape[-1], dtype=torch.bool
                    )
                    gone[np.ix_(np.flatnonzero(top), [0], SCENE_TOP_LEFT)] = True
                    batch["scene"] = batch["scene"].masked_fill(gone.to(device), 0)
            batch["tokens"] = model.fold_cells(
                batch["tokens"].float(), batch.pop("cells").float(), blank
            )
        if "scene" in batch and (args.scene_dropout or args.scene_noise):
            batch["scene"] = augment_scene(
                batch["scene"], args.scene_dropout, args.scene_noise
            )
        if args.present_dropout > 0:  # spans of tokens hidden, the scene kept
            tokens = batch["tokens"].float()
            spans = present_spans(
                *tokens.shape[:2], args.present_dropout, span_rng, args.present_span
            )
            batch["tokens"] = torch.where(
                spans.to(device)[..., None], model.mask_token.to(tokens.dtype), tokens
            )
        for group in optimizer.param_groups:
            group["lr"] = group["base_lr"] * lr_factor(
                step - 1, args.steps, args.warmup
            )
        optimizer.zero_grad(set_to_none=True)
        states = None
        if args.adversary_weight > 0:  # the states, for the adversary too
            with torch.autocast(device.type, torch.bfloat16):
                features = batch["scene"].float() if "scene" in batch else None
                states = model.states(batch["tokens"].float(), features)
                outputs = model.read(states)
        elif head is None:
            outputs = forward(model, batch)
        else:
            with torch.autocast(device.type, torch.bfloat16):
                features = batch["scene"].float() if "scene" in batch else None
                states = model.states(batch["tokens"].float(), features)
                outputs = model.read(states)
                future_loss = head.loss(states, batch)
        chunked = None
        if extra_targets(model.config):  # the window's targets, then those after
            t = args.context
            chunked = batch
            batch = batch | {
                k: batch[k][:, :t] for k in ("mask", "buttons", "sticks", "gyro")
            }
            if "weight" in chunked:
                batch["weight"] = chunked["weight"][:, :t]
        mask = batch["mask"]
        if "weight" in batch:  # --frame-weights
            mask = mask * batch["weight"]
        target = targets(batch)
        if args.keyframe_weight > 0:
            key = keyframes(target, args.keyframe_dilate, args.keyframe_hold)
            mask = mask * (1 + args.keyframe_weight * key)
            keyed[0] += (key & batch["mask"]).sum().item()
            keyed[1] += batch["mask"].sum().item()
        losses = idm_loss(
            outputs,
            target,
            mask,
            pos_weight,
            args.component_weight,
            consistency_weight=args.consistency_weight,
        )
        total = losses["total"]
        if model.config.chunk > 1:
            losses["chunk"] = chunk_loss(
                model, outputs["chunk"], chunked, args, pos_weight
            )
            total = total + args.chunk_weight * losses["chunk"]
        if model.config.horizons:
            losses["horizon"] = horizon_loss(
                outputs["horizon"], chunked, args.context, model.config.horizons
            )
            total = total + args.horizon_weight * losses["horizon"]
        if states is not None:
            with torch.autocast(device.type, torch.bfloat16):
                losses["adversary"] = adversary_loss(
                    model, states, batch, args, pos_weight
                )
            total = total + losses["adversary"]
        if args.edge_weight > 0:
            losses["edges"] = edge_loss(outputs["edges"], target, batch["mask"])
            total = total + args.edge_weight * losses["edges"]
        if head is not None:
            losses["future"] = future_loss
            total = total + args.future_weight * future_loss
        total.backward()
        trained = [*model.parameters(), *(head.parameters() if head else ())]
        torch.nn.utils.clip_grad_norm_(trained, 1.0)
        optimizer.step()
        timed += 1
        for key, value in losses.items():
            sums[key] = sums.get(key, 0.0) + value.item()
        if step % 50 == 0 or step == args.steps:
            gpu = device.type == "cuda"
            record = {
                "step": step,
                "split": "train",
                "lr": optimizer.param_groups[-1]["lr"],
                "s_per_step": (time.time() - started) / timed,
                "gpu_gib": torch.cuda.max_memory_reserved() / GIB if gpu else 0.0,
                "keyframes": keyed[0] / max(keyed[1], 1),
            } | {f"loss_{k}": v / timed for k, v in sums.items()}
            log.write(json.dumps(record) + "\n")
            log.flush()
            if step % 250 == 0 or step == args.steps:
                print(
                    f"step {step:5}/{args.steps}  loss {record['loss_total']:.3f} "
                    f"(buttons {record['loss_buttons']:.3f} sticks "
                    f"{record['loss_sticks']:.3f} gyro {record['loss_gyro']:.3f} "
                    f"turn {record.get('loss_turn', 0):.3f})  "
                    + (
                        f"future {record['loss_future']:.3f}  "
                        if "loss_future" in record
                        else ""
                    )
                    + f"{record['s_per_step'] * 1000:.0f} ms/step",
                    flush=True,
                )
            started, sums, timed = time.time(), {}, 0
        if step % args.val_every == 0 or step == args.steps:
            val, _ = validate(
                model,
                val_loader,
                device,
                pos_weight,
                args.component_weight,
                args.consistency_weight,
            )
            improved = val["frames"] > 0 and val["loss_total"] < best
            best = val["loss_total"] if improved else best
            stale = 0 if improved else stale + 1
            log.write(json.dumps({"step": step, "split": "val"} | val) + "\n")
            azu = ""
            if azu_tracks:  # the held-out Azu jobs: overfitting his play?
                azu_val, _ = validate(
                    model,
                    azu_loader,
                    device,
                    pos_weight,
                    args.component_weight,
                    args.consistency_weight,
                )
                log.write(
                    json.dumps({"step": step, "split": "val_azu"} | azu_val) + "\n"
                )
                azu = f"  held-out Azu loss {azu_val['loss_total']:.3f}"
            log.flush()
            print(
                f"  val {step:5}: loss {val['loss_total']:.3f}  button F1 "
                f"{val['button_f1']:.3f}  onset F1 {val['onset_f1']:.3f}  "
                f"turn r x/y {val.get('turn_corr_x', 0):.2f}/"
                f"{val.get('turn_corr_y', 0):.2f}"
                + azu
                + ("  (best)" if improved else ""),
                flush=True,
            )
            if head is not None:
                extra = {"future_head": head.state_dict()}
            save(args.out / "last.pt", model, optimizer, step, best, args, **extra)
            if args.save_every and step % args.save_every == 0:
                save(
                    args.out / f"step-{step}.pt",
                    model,
                    optimizer,
                    step,
                    best,
                    args,
                    **extra,
                )
            if improved:
                save(args.out / "best.pt", model, optimizer, step, best, args, **extra)
            if args.patience and stale >= args.patience:
                print(f"no better loss in {stale} validations; stopping", flush=True)
                break
            started = time.time()

    saved = torch.load(args.out / "best.pt", map_location="cpu", weights_only=False)
    model.load_state_dict(saved["model"])
    _, frames = validate(
        model,
        val_loader,
        device,
        pos_weight,
        args.component_weight,
        args.consistency_weight,
    )
    thresholds = tune_thresholds(
        frames["button_probs"], frames["buttons"] > 0.5, frames["mask"]
    )
    model.button_thresholds.copy_(torch.from_numpy(thresholds))
    saved["model"] = model.state_dict()
    torch.save(saved, args.out / "best.pt")
    tuned = {
        name: round(float(t), 2)
        for name, t in zip(BUTTON_NAMES, thresholds)
        if t != 0.5
    }
    log.write(json.dumps({"step": saved["step"], "split": "thresholds"} | tuned) + "\n")
    log.close()
    print(f"done; best validation loss {best:.3f} (step {saved['step']}); {args.out}")


if __name__ == "__main__":
    main()
