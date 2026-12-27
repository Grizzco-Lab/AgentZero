"""Training the pixel policy (ev12, :mod:`agentzero.policy.pixels`): ev11's
window policy with an image encoder of its own, trained end to end by the
same loss on frames decoded from the videos as it trains.

ev11 is :mod:`agentzero.policy.event_train` with ``--window --direct 60
--totals forward --plans 8 --weapon-head``: 240 frames in, the next 60
frames' keys out, graded by their running totals (the buttons, with a
per-frame anchor and the techniques; the stick and the camera as 8 plans,
the nearest one graded, and a score each), one prediction a window, on the
frozen IDM's tokens and the state encoder's features. Here the same heads
and loss read ``--context`` positions (80) a window, a frame of the 10 a
second each (the window's 8 s, its last frame the newest), encoded by the
policy's own trunk (``--trunk``; ImageNet's weights to start from with
``--imagenet``), and with ``--idm-input`` the IDM's tokens of the three
frames each position stands for.

**Data:** every job the token caches (``--cache``) label of the corpora's
indexes (``--corpus-dir``, whose folders hold the videos) and with
``--train-sessions`` the player's own job sessions (true input); their
validation waves (``--val-waves``) are masked as ev11's: no training window
touches them, in or out. The labels stay in host memory
(:class:`~agentzero.policy.event_train.EventData`), the frames come from
the videos as the steps need them, ``--decoders`` ffmpegs at once
(:class:`~agentzero.policy.pixels.ClipReader`).

**A step:** ``--clips`` clips of ``--clip-frames`` frames (10 a second),
each frame encoded once (``--grad-share`` of them with gradients); every
window inside a clip is a training example (``clip-frames - context + 1``
a clip), the windows that touch a validation wave or read frames the
decoder did not give left out. An epoch is each track's clips once
(:func:`~agentzero.policy.pixels.epoch_clips`: a random phase and offset
each epoch), in a random order.

**Each epoch's end:** ``epochK.pt``; the validation waves' frames decoded
and encoded (the tracks of ``--score-features``: with ev11's features, the
tracks ev11's scorer reads), the loss over ev11's validation windows (every
60 frames: ``val_waves`` and by source in ``metrics.jsonl``) and the 60-frame
scorer's rows (:func:`~agentzero.policy.chunk_eval.score_set`: every
target, as ev11's) as ``epochK`` in ``<--score>/out.json`` and
``val_waves.md``; then the user's stop rule: no new best of 4 x buttons +
0.5 x stick + camera (the chosen plan's forward running totals) in
``--patience`` epochs, at most ``--epochs``; ``best.pt`` is the best epoch's.
A file ``STOP`` in ``--out`` stops it within ten steps, its state saved first.
``--resume`` goes on from ``resume.pt``, saved by the user's checkpoint rule
(``--resume-minutes``: an hour since the run's start or the last save, and
each epoch's end before its scoring), what it holds in ``resume.json``.

**ev13** (the user's design of 10-11; ``--trunk resnet18-s16 --motion-frames
3 --reader 32 --position --experts --prefix 8``): the trunk at stride 16, a
position's frame with its two differences at 30 a second, the cells'
position embedded, the newest frame's 32 reader tokens in each window
(:mod:`agentzero.policy.pixels`), the 11 weapon classes' experts on each
window's state, routed by the class the wave's banner gives at its newest
frame (the weapon head's labels; -1, the shared trunk alone, where it is
unknown), and each window's first ``delay`` frames given as done
(:func:`sample_delays`: none in ``--prefix-zero`` of the windows, else 1 to
``--prefix`` frames alike; the player's own keys of those frames, the loss
on the frames after them). Its epochs are scored a group of tracks at a
time (:func:`~agentzero.policy.pixels.stretch_groups`, ``--score-group``
frames), the reader's tokens being 32 a frame, and with the committed
plans' rows (:mod:`agentzero.policy.commit`): its windows read one after
another (each frame), each given the frames its last chosen plan runs
before the next takes over (``--closed-delay``; ``:closed``) or nothing
(``:argmax``, the open loop), and how far each chosen plan strays from the
last one's rest (the switching rate).

**The copycat freeze** (10-12: live, the bot stands still, so its screen
does, and a policy that reads the player's current action off the screen
then does nothing): ``--freeze-whole`` makes that share of a step's windows
still windows (:func:`still_windows`, ev6-still8's recipe: every position
the newest frame shown still, the player's next frames the targets), and
each epoch's scoring runs the start-from-stillness test
(:func:`still_starts`: whether the policy starts moving and shooting within
1 s where the player did, on the real windows and on still ones).

Usage::

    uv run python -m agentzero.policy.pixel_train --cache .cache/corpus/v4
        .cache/corpus-others/v4 --corpus-dir TOP OWN --val-waves
        runs/chunks/val-waves.json --train-sessions --imagenet --out runs/policy/ev12

**The lessons** (``--lessons``, from 25 December): each step reads some of the
emulator's filmed games too, whose truth is known, and learns to say what is
there (:mod:`agentzero.policy.lessons`); a run resumed with them gains their
heads as they start.
"""

import argparse
import contextlib
import json
import random
import subprocess
import threading
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
import torch.nn.functional as F

from agentzero.data.session import find_sessions
from agentzero.idm.actions import BUTTON_NAMES, STICK_RANGE
from agentzero.idm.model import load_checkpoint
from agentzero.idm.split import read_splits
from agentzero.idm.train import GIB, lr_factor, yield_to_desktop
from agentzero.policy.around import standing
from agentzero.policy.codes import attended, common_share, effective_rank
from agentzero.policy.commit import SWITCH_FROM
from agentzero.policy.corpus import CACHE, CORPUS
from agentzero.policy.event_train import (
    IDM,
    RESUME_INFO,
    RESUME_MINUTES,
    WAVES,
    EventData,
    chunk_anchors,
    code_commit,
    jobs_digest,
    keep_rows_until,
    load_data,
    save_weights,
    weapon_loss,
    write_resume_info,
)
from agentzero.policy.events import (
    MOTION_LAGS,
    MOVE_FROM,
    WEAPON_CLASSES,
    WEAPON_SMOOTH,
    EventConfig,
    EventPolicy,
    build_event_policy,
    expert_route,
    prefix_features,
    prefix_input,
    split_direct,
)
from agentzero.policy.lessons import Lesson, Lessons
from agentzero.policy.pixels import (
    PIXEL_SIZE,
    TRUNKS,
    Clip,
    ClipReader,
    WaveTokens,
    clip_source,
    clip_windows,
    cut_context,
    epoch_clips,
    idm_tokens,
    mirror_,
    position_frames,
    rgb_frames,
    stretch_groups,
    tint_,
    track_videos,
    val_stretches,
    wave_tokens,
    wave_window_read,
    without_figure,
    without_hud_,
)
from agentzero.policy.totals import (
    TOTAL_BUTTONS,
    GraphedTotals,
    on_device,
    stick_vectors,
    totals_loss,
)
from agentzero.policy.train import WEIGHT_DECAY
from agentzero.refresh import is_recording

STOP_WEIGHTS = {
    "rt_forward_buttons": 4.0,
    "rt_forward_stick": 0.5,
    "rt_forward_camera": 1.0,
}
"""The stop rule's score of an epoch (the user's, 10-09): the scorer's
running totals of the chosen plan, weighed as the loss weighs them."""

RESUME = "resume.pt"
"""The run's state in ``--out`` for ``--resume``."""

STOP = "STOP"
"""A file in ``--out`` that stops the run within ten steps, its state saved
first (a GPU wanted back: win11 by day)."""

TILE_FRAMES = 60
"""Frames between ev11's validation windows (its ``val_waves`` loss)."""

PREFIX_ZERO = 1 / 3
"""The share of training windows given no frame as done (``--prefix-zero``),
as ev12 reads every window."""

FREEZE_WHOLE = 0.3
"""ev6-still8's share of still windows (``--freeze-whole``): from a still
screen it started moving 0.86 of the time within 1 s, against ev5's 0.28
(10-07), until it was dropped after ev6 and the live freeze came back."""

STILL_EVERY = 10
"""Frames between the moments of the epoch's start-from-stillness test (a
third of a second, :func:`still_starts`)."""

START_FRAMES = 30
"""Frames after a moment within which a start counts (1 s)."""

BUTTON_ZR = BUTTON_NAMES.index("zr")

STARTS_FROM = 0.5
"""The chance at which a policy's chunk counts as a start: its stick pushed,
or ZR held, at some frame of its first second."""

CODES_EVERY = 500
"""Steps between the training's rows on its codes (:func:`step_codes`)."""

CODES_FRAMES = 48
"""Frames of a step they are read on."""

CODES_APART = 900
"""Frames between those of the validation waves an epoch's codes are read on
(half a minute)."""

GRAD_PARTS = {
    "trunk": "frame_encoder.trunk.",
    "token_map": ("frame_encoder.cells.", "frame_encoder.out."),
    "reader": "frame_encoder.reader.",
    "transformer": "transformer.",
    "plans": "plan_head.",
}
"""The parts whose gradients a training's codes row gives the length of."""

LESSON_WINDOWS = 80
"""The positions of a lesson's piece of film past its first window's."""

MOTION_UNITS = (3.0, 3.0, 0.5, 0.5)
"""Where the motion head's Huber loss turns linear for each of its parts
(:data:`~agentzero.policy.events.MOTION_PARTS`): 3 pixels a frame of the
camera's turn (on the validation waves its median is 1.4, its 90th
percentile 9.2), half a push of the stick; each part's loss of predicting
no motion is about 1 there (0.9 and 1.1, summed over x and y)."""


def video_found(video) -> bool:
    """Whether a track's video is there: a file, or a URL its server answers."""
    text = str(video)
    if not text.startswith(("http://", "https://")):
        return Path(text).is_file()
    import urllib.request

    try:
        with urllib.request.urlopen(
            urllib.request.Request(text, method="HEAD"), timeout=20
        ):
            return True
    except OSError:
        return False


def train_jobs(corpus_dirs: list[Path], features: list[Path]) -> set[str]:
    """The corpora's jobs these feature caches hold (``--train-features``:
    the jobs a run with those features trained on)."""
    from agentzero.corpus.store import read_segments
    from agentzero.policy.event_train import holder

    names = (
        f"{j['id']}/job-{j['job']:02d}"
        for corpus in corpus_dirs
        for j in read_segments(Path(corpus) / "segments.jsonl")
    )
    return {n for n in names if holder(features, f"{n}.npz") is not None}


def unlisted_videos(caches: list[Path], corpus_dirs: list[Path]) -> list[str]:
    """The videos (cache folders with a job in them) that none of the
    corpora's indexes lists: their jobs are not trained on. ev12 and ev13
    were given the cache of the player's own archive without its corpus, and
    712 labelled jobs, a third of the data, were left out without a word."""
    from agentzero.corpus.store import read_segments

    listed = {
        row["id"]
        for corpus in corpus_dirs
        for row in read_segments(Path(corpus) / "segments.jsonl", dives=True)
    }
    return sorted(
        {
            folder.name
            for cache in caches
            for folder in Path(cache).iterdir()
            if folder.is_dir()
            and not folder.name.startswith(".")
            and folder.name not in listed
            and next(folder.glob("job-*.npz"), None) is not None
        }
    )


def stop_score(row: dict) -> float:
    """An epoch's stop rule score from its scorer row (:data:`STOP_WEIGHTS`)."""
    return sum(w * row[k] for k, w in STOP_WEIGHTS.items())


def window_span(config: EventConfig) -> int:
    """Frames a window reads, from its oldest frame to its newest position:
    its positions' and the frames before the oldest that it reads too (the
    IDM's two of ev12-motion, the motion stem's of ev13), 240 at 10 Hz;
    at 30 Hz (every frame a position) with ev13's stem, 242."""
    c = config
    return c.pixel_every * (c.context - 1) + max(c.pixel_every, c.pixel_frames)


def window_extent(config: EventConfig) -> int:
    """Frames a window reads and grades, from its first frame (the oldest
    IDM token's) to its chunk's last: ev11's 240 + 60 (lead 1)."""
    return window_span(config) + config.lead - 1 + config.direct


def useful_clips(data: EventData, clips: list[Clip], config: EventConfig) -> list[Clip]:
    """The clips with a window to learn from: one that touches no
    validation wave and whose first target counts."""
    if not clips:
        return []
    c = config
    p = np.arange(c.context - 1, clips[0].length)
    count = data.count.cpu().numpy()
    val = np.concatenate([[0], np.cumsum(data.val.cpu().numpy())])
    last = len(count) - 1
    keep = []
    for clip in clips:
        newest = data.offsets[clip.track] + clip.frame(p)
        first = newest - (window_span(c) - 1)
        stop = np.minimum(first + window_extent(c), last + 1)
        clean = val[stop] - val[first] == 0
        if (clean & count[np.minimum(newest + c.lead, last)]).any():
            keep.append(clip)
    return keep


def plan_epoch(data: EventData, config: EventConfig, args, epoch: int) -> list[Clip]:
    """Epoch ``epoch``'s clips (from 1), in their order: drawn from the seed
    and the epoch alone, so that a resumed run reads the same."""
    rng = np.random.default_rng([args.seed, epoch])
    ranges = [t.ranges for t in data.tracks]
    clips = useful_clips(
        data, epoch_clips(ranges, args.clip_frames, rng, config.pixel_every), config
    )
    return [clips[i] for i in rng.permutation(len(clips))]


def motion_targets(
    data: EventData, frames: np.ndarray, val: bool = False
) -> tuple[torch.Tensor, torch.Tensor]:
    """The motion head's targets of the positions whose newest frames are
    ``frames`` (global, int64 ``[...]``): the camera's turn and the left
    stick's vector of the frames :data:`~agentzero.policy.events.MOTION_LAGS`
    before each (float32 ``[..., lags, 4]``, as
    :data:`~agentzero.policy.events.MOTION_PARTS`; 0 where they do not count)
    and whether each counts (bool ``[..., lags]``): the frame counted, its
    turn known, in the newest frame's range, and none of the frames from it
    to the newest in a validation wave (``val``: all of them in one, the
    validation's), on the training's device."""
    lags = torch.tensor(MOTION_LAGS, device=data.storage)
    at = torch.from_numpy(np.asarray(frames, np.int64)).to(data.storage)
    seen = at[..., None] - lags
    ok = seen >= 0
    seen = seen.clamp(min=0)
    stop = data.stop[at][..., None]
    ok &= (data.stop[seen] == stop) & (stop > 0) & data.count[seen]
    turn = data.turn[seen]
    ok &= torch.isfinite(turn).all(-1)
    within = torch.stack(
        [data.val[(at - j).clamp(min=0)] for j in range(max(MOTION_LAGS) + 1)], -1
    )
    ok &= (within.all(-1) if val else ~within.any(-1))[..., None]
    want = torch.cat([turn, stick_vectors(data.sticks[seen])], -1)
    want = torch.where(ok[..., None], want, 0.0)
    return want.to(data.device), ok.to(data.device)


def motion_gaps(
    got: torch.Tensor, want: torch.Tensor, ok: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """The motion head's Huber losses in :data:`MOTION_UNITS` of each lag
    that counts (``ok``; 0 elsewhere), the turn's and the stick's (each
    summed over x and y, ``[..., lags]``), of its outputs ``got`` against
    :func:`motion_targets`' ``want``."""
    unit = torch.tensor(MOTION_UNITS, device=got.device)
    want = torch.where(ok[..., None], want, got.detach())
    gap = F.smooth_l1_loss(got.float() / unit, want.float() / unit, reduction="none")
    gap = gap * ok[..., None]
    return gap[..., :2].sum(-1), gap[..., 2:].sum(-1)


def motion_loss(
    got: torch.Tensor, want: torch.Tensor, ok: torch.Tensor
) -> dict[str, torch.Tensor]:
    """The motion head's loss (``motion``, the mean of the turn's and the
    stick's) over the lags that count, and each part's (``motion_turn``,
    ``motion_stick``): :func:`motion_gaps`' means."""
    turn, stick = motion_gaps(got, want, ok)
    n = ok.sum().clamp(min=1)
    turn, stick = turn.sum() / n, stick.sum() / n
    return {"motion": 0.5 * (turn + stick), "motion_turn": turn, "motion_stick": stick}


def clip_labels(
    data: EventData,
    clips: list[Clip],
    got: np.ndarray,
    config: EventConfig,
    stride: int = 1,
) -> dict[str, torch.Tensor]:
    """The labels of every ``stride``-th window of a step's clips, on the training's
    device: :meth:`EventData.batch`'s strips of each window's newest frame
    and the 60 after it (``[B * W, 61, ...]``), the windows left out
    (touching a validation wave, or reading frames past what the decoder
    gave, ``got``) marked not valid; ``clip_weapon`` ``[B, L]``, the
    banner's class at each frame (-1 unknown or in a validation wave), and
    ``window_weapon``, each window's newest frame's; with a motion head,
    each position's targets (``clip_motion`` ``[B, L, lags, 4]`` and
    ``clip_motion_ok``, :func:`motion_targets`; none past ``got``)."""
    c = config
    length = clips[0].length
    p = np.arange(c.context - 1, length, stride)
    tracks = np.repeat([clip.track for clip in clips], len(p))
    newest = np.concatenate([clip.frame(p) for clip in clips])
    windows = np.stack([tracks, newest], 1).astype(np.int64)
    batch = data.batch(windows, 1, c.lead, 0, c.direct)
    first = windows.copy()
    first[:, 1] -= window_span(c) - 1
    out = data.val_hits(first, window_extent(c)) > 0
    out |= np.concatenate([p >= g for g in got])
    batch["ahead_valid"][torch.from_numpy(out).to(batch["ahead_valid"].device)] = False
    frames = np.stack(
        [data.offsets[clip.track] + clip.frame(np.arange(length)) for clip in clips]
    )
    index = torch.from_numpy(frames).to(data.storage)
    weapon = torch.full(frames.shape, -1, dtype=torch.long)
    if data.weapon is not None:
        weapon = data.weapon[index].long().cpu()
    weapon[data.val[index].cpu()] = -1
    batch["clip_weapon"] = weapon.to(data.device)
    # each window's expert: the class at its newest frame
    batch["window_weapon"] = weapon[:, p].reshape(-1).to(data.device)
    if c.motion_head:  # the keys each position's frames show
        want, ok = motion_targets(data, frames)
        decoded = np.arange(length)[None] < np.asarray(got)[:, None]
        ok &= torch.from_numpy(decoded).to(ok.device)[..., None]
        batch["clip_motion"], batch["clip_motion_ok"] = want, ok
    return batch


def mirror_labels(labels: dict, mirrored: torch.Tensor) -> None:
    """A step's labels (:func:`clip_labels`, in place) of the clips
    ``mirrored`` (bool ``[B]``) as their mirrored frames have them: the left
    stick's and the camera's x the other way."""
    rows = len(labels["mask"])
    windows = mirrored.repeat_interleave(rows // len(mirrored))
    windows = windows.to(labels["ahead_sticks"].device)
    sticks, turn = labels["ahead_sticks"].clone(), labels["ahead_turn"].clone()
    middle = on_device("rest", sticks.device)[0]
    flipped = (2 * middle - sticks[windows][..., 0].float()).round()
    sticks[windows, :, 0] = flipped.to(sticks.dtype)
    turn[windows, :, 0] = -turn[windows, :, 0]
    labels["ahead_sticks"], labels["ahead_turn"] = sticks, turn


def sample_delays(
    count: int, most: int, zero: float, gen: torch.Generator
) -> torch.Tensor:
    """long ``[count]``: each training window's frames given as done (ev13's
    prefix): none with probability ``zero``, else 1 to ``most`` alike."""
    none = torch.rand(count, generator=gen) < zero
    some = torch.randint(1, most + 1, (count,), generator=gen)
    return torch.where(none, 0, some)


def label_prefix(labels: dict, delay: torch.Tensor, most: int) -> torch.Tensor:
    """``[N, most, PREFIX_WIDTH]``: the player's keys of each window's first
    ``delay`` frames (zero after), from its strips (the frame before the
    chunk first): the running totals' buttons held, the stick's vector and
    the camera's motion (:func:`~agentzero.policy.events.prefix_features`)."""
    held = labels["ahead_held"][:, 1 : 1 + most]
    stick = stick_vectors(labels["ahead_sticks"][:, 1 : 1 + most])
    camera = labels["ahead_turn"][:, 1 : 1 + most].float()
    features = prefix_features(held, stick, camera)
    return prefix_input(features, delay.to(features.device))


def clip_inputs(
    data: EventData,
    clips: list[Clip],
    frames: list[np.ndarray],
    model: EventPolicy,
    device: torch.device,
    mirrored: torch.Tensor | None = None,
    tints: torch.Generator | None = None,
    bare: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """A step's frames as RGB on ``device`` (``[B, L, 3, H, W]``; with
    ``pixel_frames`` above 1, each position's frames ``[B, L, pixel_frames,
    3, H, W]``, from every frame the reader decoded) and, for a policy that
    reads them, the IDM's tokens of the frames each position stands for
    (``[B, L, 3 * d_model]``). Each clip goes to the device on its own (no
    copy of the step's frames on the host), made RGB there in place, those
    ``mirrored`` (bool ``[B]``) mirrored
    (:func:`~agentzero.policy.pixels.mirror_`), those ``bare`` without their
    HUD (:func:`~agentzero.policy.pixels.without_hud_`), and with ``tints``
    each in a light of its own (:func:`~agentzero.policy.pixels.tint_`)."""
    planes = torch.empty(
        (len(frames), *frames[0].shape), dtype=torch.uint8, device=device
    )
    for k, f in enumerate(frames):
        planes[k].copy_(torch.from_numpy(f))
    rgb = rgb_frames(planes, inplace=True)
    for k in range(len(rgb)):
        plain = bare is not None and bool(bare[k])
        if mirrored is not None and mirrored[k]:
            mirror_(rgb[k], hud=not plain)
        elif plain:
            without_hud_(rgb[k])
        if tints is not None:
            tint_(rgb[k], tints)
    count = model.config.pixel_frames
    if count > 1:
        rgb = position_frames(rgb, clips[0].every, count)
    idm = None
    if model.idm_proj is not None:
        every = model.config.pixel_every
        rows = [
            idm_tokens(data, clip.track, clip.frame(np.arange(clip.length)), every)
            for clip in clips
        ]
        idm = torch.stack(rows).to(device, non_blocking=True)
    return rgb, idm


def forward_clips(
    model: EventPolicy,
    rgb: torch.Tensor,
    idm: torch.Tensor | None,
    grad: torch.Tensor | None = None,
    stride: int = 1,
    prefix: torch.Tensor | None = None,
    delay: torch.Tensor | None = None,
    route: torch.Tensor | None = None,
    still: torch.Tensor | None = None,
    still_grad: float = 0.0,
    still_hide: float = 0.0,
    still_blind: float = 0.0,
    context: int | None = None,
) -> tuple[dict, torch.Tensor | None]:
    """A step's forward pass: the clips' tokens, every ``stride``-th window's
    newest state and its outputs (``[B * W, 1, ...]`` each, as the running
    totals' loss reads them), and the weapon head's logits a frame (``[B,
    L, classes]``); ev13's windows with their newest frame's reader tokens,
    their ``prefix`` and ``delay`` (``[B * W, ...]``, none: no frame given)
    and their experts by ``route`` (long ``[B * W]``); the windows ``still``
    (bool ``[B * W]``) made still (:func:`still_windows`), the encodings of
    ``still_grad`` of them with gradients, ``still_hide`` of them without
    the player's figure and ``still_blind`` of them with the reader's tokens
    alone; the windows cut to their last ``context`` positions
    (:func:`~agentzero.policy.pixels.cut_context`); with a motion head, its outputs of each position among the outputs
    (``motion``, ``[B, L, lags, parts]``)."""
    c = model.config
    tokens, newest, rays = model.eye(rgb, idm, grad)
    weapon = (
        model.weapon_head(tokens.float()) if model.weapon_head is not None else None
    )
    motion = model.motion_outputs(tokens) if model.motion_head is not None else None
    fused = model.fuse(tokens, {})
    windows = clip_windows(fused, c.context, stride)
    count = windows.shape[1]
    windows = windows.flatten(0, 1)
    if newest is not None:  # each window's newest frame's
        newest = newest[:, c.context - 1 :: stride][:, :count].flatten(0, 1)
    if rays is not None:
        rays = clip_windows(rays, c.context, stride).flatten(0, 1)
    if still is not None:  # the bot's view once it has stood a while
        windows, newest, rays = still_windows(
            model,
            rgb,
            windows,
            newest,
            rays,
            still,
            count,
            stride,
            still_grad,
            still_hide,
            still_blind,
        )
    if context is not None:
        windows = windows[:, -context:]
        rays = None if rays is None else rays[:, -context:]
    states, said = model.window_states(windows, newest, prefix, delay, route, rays)
    outputs = model.direct_outputs(states[:, None], said)
    if motion is not None:
        outputs["motion"] = motion
    return outputs, weapon


def sample_stills(
    count: int, share: float, gen: torch.Generator
) -> torch.Tensor | None:
    """bool ``[count]``: the training windows made still this step
    (``--freeze-whole``), ``share`` of them exactly (a step's shapes stay the
    same), at random; None: none."""
    n = round(share * count)
    if n <= 0:
        return None
    out = torch.zeros(count, dtype=torch.bool)
    out[torch.randperm(count, generator=gen)[:n]] = True
    return out


def still_windows(
    model: EventPolicy,
    rgb: torch.Tensor,
    windows: torch.Tensor,
    newest: torch.Tensor | None,
    rays: torch.Tensor | None,
    still: torch.Tensor,
    count: int,
    stride: int,
    share: float = 0.0,
    hide: float = 0.0,
    blind: float = 0.0,
) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor | None]:
    """``windows`` (``[N, context, d]``, ``count`` a clip), their
    ``newest`` reader tokens (``[N, reader, d]``) and their pictures' own maps
    (``rays`` ``[N, context, RAYS]``) with the windows ``still``
    (bool ``[N]``) made still windows, ev6-still8's recipe for a pixel
    policy: each position the window's newest frame shown still (the frame
    repeated into the motion stem, so that its differences are zero, as on
    the bot's own screen when it stands), its reader tokens that view's; the
    targets stay the window's, the player's next frames.

    ``share`` of them, the first (they are drawn at random), are encoded with
    gradients. ev6's still tokens were its frozen parts' and ev13's took none,
    so that the windows with nothing but the scene to go by, no motion and no
    history of the player's own keys, never taught the encoder what to
    see in it. ``hide`` of them, every so many, are shown without the
    player's own figure (:func:`~agentzero.policy.pixels.without_figure`):
    its pose is the last thing in a still frame that tells what the player is
    at, and on the bot's screen it is at nothing. ``blind`` of them have
    nothing at their positions (the policy's ``blank``) and the newest
    frame's reader tokens alone: beside a frame's own token, which has had
    epochs to learn, a new reader is never needed, and what is not needed is
    not learnt."""
    c = model.config
    index = torch.nonzero(still.to(windows.device))[:, 0]

    def every(share: float, first: int = 0) -> torch.Tensor:
        """bool: ``share`` of them, spread evenly from the ``first``."""
        k = torch.arange(len(index), device=windows.device) + first
        return ((k + 1) * share).floor() > (k * share).floor()

    clip = index // count
    position = c.context - 1 + (index % count) * stride
    frame = rgb[clip, position] if c.pixel_frames == 1 else rgb[clip, position, -1]
    if hide > 0:
        hidden = every(hide).to(frame.device)
        frame = frame.clone()
        frame[hidden] = without_figure(frame[hidden])
    if c.pixel_frames > 1:
        frame = frame[:, None].expand(-1, c.pixel_frames, *frame.shape[1:])
    taking = torch.arange(len(index), device=frame.device) < round(share * len(index))
    with torch.set_grad_enabled(torch.is_grad_enabled() and bool(taking.any())):
        token, reader, own = model.eye(frame, grad=taking)
        token = model.fuse(token[None], {})[0]
    view = token[:, None].expand(-1, windows.shape[1], -1).to(windows.dtype)
    if blind > 0 and newest is not None:  # two of one kind, then two of the other
        k = torch.arange(len(index), device=windows.device) // 2
        dark = ((k + 1) * blind).floor() > (k * blind).floor()
        view = torch.where(dark[:, None, None], model.blank.to(view.dtype), view)
    windows = windows.index_put((index,), view)
    if newest is not None:
        newest = newest.index_put((index,), reader.to(newest.dtype))
    if rays is not None:
        own = standing(own, rays.shape[1]).to(rays.dtype)
        rays = rays.index_put((index,), own)
    return windows, newest, rays


def part_grads(model: EventPolicy) -> dict[str, torch.Tensor]:
    """The gradient of each of :data:`GRAD_PARTS` as it stands, in one row."""
    out = {}
    for part, names in GRAD_PARTS.items():
        grads = [
            p.grad.float().flatten()
            for n, p in model.named_parameters()
            if n.startswith(names) and p.grad is not None
        ]
        if grads:
            out[part] = torch.cat(grads)
    return out


@torch.no_grad()
def step_codes(model: EventPolicy, rgb: torch.Tensor) -> dict[str, float]:
    """What the codes of some of a step's frames have in common
    (:mod:`agentzero.policy.codes`; the token's and, with a reader, its
    tokens'), how many cells its queries spread over, and the length of the
    loss's gradient at each of :data:`GRAD_PARTS` (before it is clipped)."""
    b, length = rgb.shape[:2]
    pick = torch.linspace(0, b * length - 1, CODES_FRAMES, device=rgb.device).long()
    frames = rgb[pick // length, pick % length]
    with torch.autocast(rgb.device.type, torch.bfloat16):
        token, newest = model.pixel_parts(frames)
    out = {"common_token": common_share(token)}
    if newest is not None:
        out["rank_reader"] = effective_rank(newest.flatten(1))
        with torch.autocast(rgb.device.type, torch.bfloat16):  # as it comes out
            d = model.config.d_model
            raw = model.frame_encoder(frames)[:, d : d + newest.flatten(1).shape[1]]
        out["common_reader"] = common_share(raw)
        with torch.autocast(rgb.device.type, torch.bfloat16):
            out["reader_cells"] = attended(model.frame_encoder.looks(frames[:8]))
        out["reader_gates"] = float(model.extra_gates.abs().mean())
    lengths = {k: v.norm() for k, v in part_grads(model).items()}
    return out | {f"grad_{k}": float(v) for k, v in lengths.items()}


@torch.no_grad()
def reader_worth(
    model: EventPolicy, rgb: torch.Tensor, labels: dict, stride: int, loss
) -> dict[str, float]:
    """What the newest frames' reader tokens are worth to a step's windows:
    how much their loss (``loss(outputs, labels)``'s total) rises with other
    windows' tokens in their place (``worth_reader``), and in windows that
    have them alone, how much under other windows' (``worth_alone``) and
    what it is (``loss_alone``)."""
    c = model.config
    was = model.training
    model.eval()
    with torch.autocast(rgb.device.type, torch.bfloat16):
        tokens, newest, rays = model.eye(rgb)
        windows = clip_windows(model.fuse(tokens, {}), c.context, stride)
        count = windows.shape[1]
        windows = windows.flatten(0, 1)
        if rays is not None:
            rays = clip_windows(rays, c.context, stride).flatten(0, 1)
        newest = newest[:, c.context - 1 :: stride][:, :count].flatten(0, 1)
        others = newest.roll(len(newest) // 2 + 1, 0)  # another clip's
        blank = model.blank.to(windows.dtype).expand_as(windows)
        got = []
        for read, looks in (
            (windows, newest),
            (windows, others),
            (blank, newest),
            (blank, others),
        ):
            route = labels["window_weapon"] if c.experts else None
            states, said = model.window_states(read, looks, weapon=route, rays=rays)
            outputs = model.direct_outputs(states[:, None], said)
            got.append(float(loss(outputs, labels)))
    model.train(was)
    return {
        "worth_reader": got[1] - got[0],
        "worth_alone": got[3] - got[2],
        "loss_alone": got[2],
        "loss_real": got[0],
    }


def grad_frames(
    shape: tuple[int, int], share: float, gen: torch.Generator
) -> torch.Tensor | None:
    """bool ``[B, L]``: the frames whose encodings take gradients this step,
    ``share`` of them (exactly, so that the step's shapes stay the same),
    at random; None: all."""
    if share >= 1:
        return None
    n = shape[0] * shape[1]
    chosen = torch.randperm(n, generator=gen)[: max(1, round(share * n))]
    out = torch.zeros(n, dtype=torch.bool)
    out[chosen] = True
    return out.view(shape)


@torch.no_grad()
def tile_loss(
    model: EventPolicy,
    data: EventData,
    tokens: WaveTokens,
    sources: dict[str, str],
    args,
    into: dict | None = None,
) -> dict[str, dict]:
    """The loss over ev11's validation windows (every :data:`TILE_FRAMES`
    frames, wholly inside the validation waves) from the policy's tokens of
    the waves, over all of them (``val_waves``) and by source
    (``val_<source>``), as ``event_train``'s ``validate_direct`` gives ev11's;
    with a motion head, its loss over every frame of the waves too
    (``loss_motion``, not in ``loss_total``: :func:`motion_loss`); the
    tracks ``tokens`` holds alone, their sums added to ``into`` (the groups
    so far: :func:`~agentzero.policy.pixels.stretch_groups`)."""
    c = model.config
    device = next(model.parameters()).device
    span = window_span(c)
    tiles = data.windows(span, c.lead, TILE_FRAMES)
    tiles = tiles[data.val_hits(tiles, window_extent(c)) == window_extent(c)]
    tiles = tiles[np.isin(tiles[:, 0], list(tokens.stretches))]
    newest = tiles[:, 1] + span - 1
    of = np.array([sources.get(data.names[k], "") for k in tiles[:, 0]])
    model.eval()
    sums: dict[str, dict] = {} if into is None else into
    for a in range(0, len(tiles), 64):
        part = slice(a, a + 64)
        frames = newest[part, None] - c.pixel_every * np.arange(c.context - 1, -1, -1)
        rows = torch.from_numpy(tokens.rows(tiles[part, 0], frames))
        windows = np.stack([tiles[part, 0], newest[part]], 1)
        batch = data.batch(windows, 1, c.lead, 0, c.direct)
        with torch.autocast(device.type, torch.bfloat16):
            states, said = wave_window_read(model, tokens, rows, device)
            outputs = model.direct_outputs(states[:, None], said)
        for split, pick in [("val_waves", None)] + [
            (f"val_{s}", of[part] == s) for s in sorted(set(of)) if s
        ]:
            if pick is not None and not pick.any():
                continue
            chosen = slice(None) if pick is None else torch.from_numpy(pick).to(device)
            losses = totals_loss(
                {k: v[chosen] for k, v in outputs.items()},
                {k: (v if k == "ahead_from" else v[chosen]) for k, v in batch.items()},
                c.direct,
                0,
                c.totals,
                args.technique_weight,
                args.totals_anchor,
            )
            n = float(batch["mask"][chosen].sum())
            got = sums.setdefault(split, {"frames": 0.0})
            got["frames"] += n
            for k, v in losses.items():
                got[f"loss_{k}"] = got.get(f"loss_{k}", 0.0) + float(v) * n
    model.train()
    if tokens.motion is not None:  # every frame of the waves, each a position
        for k, spans in tokens.stretches.items():
            source = sources.get(data.names[k], "")
            for first, stop, base in spans:
                n = (stop - first) // tokens.every
                frames = data.offsets[k] + first + tokens.every * np.arange(n)
                want, ok = motion_targets(data, frames, val=True)
                got = tokens.motion[base : base + n].to(want.device)
                turn, stick = motion_gaps(got, want, ok)
                for split in (
                    ("val_waves", f"val_{source}") if source else ("val_waves",)
                ):
                    into_split = sums.setdefault(split, {"frames": 0.0})
                    for key, v in (
                        ("motion_frames", ok.sum()),
                        ("loss_motion_turn", turn.sum()),
                        ("loss_motion_stick", stick.sum()),
                    ):
                        into_split[key] = into_split.get(key, 0.0) + float(v)
    out = {}
    for split, got in sums.items():
        n = max(got["frames"], 1.0)
        m = max(got.get("motion_frames", 0.0), 1.0)
        out[split] = {
            k: v / (m if k.startswith("loss_motion") else n)
            for k, v in got.items()
            if k not in ("frames", "motion_frames")
        }
        out[split] |= {"frames": n, "loss_total": out[split].get("loss_totals")}
        if "motion_frames" in got:
            out[split]["loss_motion"] = 0.5 * (
                out[split]["loss_motion_turn"] + out[split]["loss_motion_stick"]
            )
            out[split]["motion_frames"] = got["motion_frames"]
    return out


START_KINDS = ("move", "stay", "zr")
"""The moments of the start-from-stillness test (:func:`still_starts`)."""


def start_moments(data: EventData, tokens: WaveTokens, span: int) -> dict:
    """The still rows of ``tokens`` (:attr:`WaveTokens.still_rows`) at which
    the start-from-stillness test reads: each moment's track, frame and still
    row, and its kind from the labels (``move``: the stick at rest at the
    frame, pushed within :data:`START_FRAMES` after it; ``stay``: at rest
    throughout; ``zr``: ZR released at the frame, held within them), each
    with its window of ``span`` frames before it and its second after it in
    one stretch, counted and in one range."""
    out = {"track": [], "frame": [], "still": [], "kind": []}
    if tokens.still_rows is None:
        return {
            key: np.array(v, np.int64 if key != "kind" else str)
            for key, v in out.items()
        }
    zr = TOTAL_BUTTONS.index("zr")
    ahead = np.arange(START_FRAMES + 1)
    for k, spans in tokens.stretches.items():
        for first, stop, base in spans:
            n = (stop - first) // tokens.every
            lo, hi = np.searchsorted(tokens.still_rows, [base, base + n])
            rows = np.arange(lo, hi)
            t = first + tokens.every * (tokens.still_rows[rows] - base)
            keep = (t - span >= first) & (t + START_FRAMES < stop)
            rows, t = rows[keep], t[keep]
            if not len(t):
                continue
            g = torch.from_numpy(data.offsets[k] + t[:, None] + ahead)
            counted = data.count[g].all(-1) & (
                data.stop[g[:, 0]] == data.stop[g[:, -1]]
            )
            vectors = stick_vectors(data.sticks[g].float())
            pushed = vectors.norm(dim=-1) * STICK_RANGE >= MOVE_FROM
            held = data.held[g][..., zr]
            kinds = {
                "move": ~pushed[:, 0] & pushed[:, 1:].any(-1),
                "stay": ~pushed.any(-1),
                "zr": ~held[:, 0] & held[:, 1:].any(-1),
            }
            for kind, where in kinds.items():
                chosen = (where & counted).numpy()
                out["track"].append(np.full(int(chosen.sum()), k))
                out["frame"].append(t[chosen])
                out["still"].append(rows[chosen])
                out["kind"].append(np.full(int(chosen.sum()), kind))
    if not out["frame"]:
        return {key: np.array([], np.int64 if key != "kind" else str) for key in out}
    return {key: np.concatenate(v) for key, v in out.items()}


@torch.no_grad()
def still_starts(
    model: EventPolicy, data: EventData, tokens: WaveTokens, into: dict
) -> dict:
    """The start-from-stillness test of an epoch (10-12: live, the bot
    stands still, so its screen does, and a copycat policy then does nothing):
    at the validation waves' moments (:func:`start_moments`), whether the
    policy starts too, its chance of the stick pushed (``move``, ``stay``) or
    of ZR held (``zr``) past :data:`STARTS_FROM` at some frame of its chunk's
    first :data:`START_FRAMES`, reading the window as it is (``real``) and as
    the bot sees it once it has stood (``still``: every position the
    moment's frame shown still, :attr:`WaveTokens.still_tokens`; the experts
    routed as the real window's); the counts added to ``into`` (the groups
    so far), and their shares (``start_<kind>_<real|still>``, ``starts_<kind>``)."""
    c = model.config
    device = next(model.parameters()).device
    moments = start_moments(data, tokens, c.pixel_every * (c.context - 1))
    for kind in START_KINDS:
        into.setdefault(kind, {"n": 0, "real": 0, "still": 0})
    model.eval()
    for a in range(0, len(moments["frame"]), 64):
        part = slice(a, a + 64)
        frames = moments["frame"][part, None] - c.pixel_every * np.arange(
            c.context - 1, -1, -1
        )
        rows = torch.from_numpy(tokens.rows(moments["track"][part], frames))
        still = torch.from_numpy(moments["still"][part])
        route = None
        if model.experts is not None and tokens.weapon_probs is not None:
            probs = tokens.weapon_probs[rows[:, -WEAPON_SMOOTH:]].to(device)
            route = expert_route(tuple(c.experts), probs)
        windows = (
            tokens.still_tokens[still].to(device)[:, None].expand(-1, c.context, -1)
        )
        newest = (
            None
            if tokens.still_newest is None
            else tokens.still_newest[still].to(device)
        )
        rays = None
        if tokens.still_rays is not None:
            rays = standing(tokens.still_rays[still].to(device), c.context)
        with torch.autocast(device.type, torch.bfloat16):
            reads = {
                "real": wave_window_read(model, tokens, rows, device)[0],
                "still": model.window_read(windows, newest, weapon=route, rays=rays),
            }
            for view, states in reads.items():
                direct = model.direct_outputs(states[:, None])["direct"][
                    :, 0, :START_FRAMES
                ]
                parts = split_direct(direct.float(), totals=True, plans=True)
                pushed = torch.sigmoid(parts["pushed"][..., 0]).amax(-1).cpu().numpy()
                zr = (
                    torch.sigmoid(parts["buttons"][..., BUTTON_ZR])
                    .amax(-1)
                    .cpu()
                    .numpy()
                )
                for kind, started in (("move", pushed), ("stay", pushed), ("zr", zr)):
                    mine = moments["kind"][part] == kind
                    got = into[kind]
                    if view == "real":
                        got["n"] += int(mine.sum())
                    got[view] += int((started[mine] > STARTS_FROM).sum())
    model.train()
    out = {}
    for kind, got in into.items():
        out[f"starts_{kind}"] = got["n"]
        for view in ("real", "still"):
            out[f"start_{kind}_{view}"] = got[view] / max(got["n"], 1)
    return out


BENCH_WARMUP = 5
"""Steps ``--bench`` leaves out first (cuDNN's timings, the loss's graphs)."""


class GpuSampler:
    """The training GPU's use and memory as ``nvidia-smi`` reads them, every
    second from :meth:`start` on, in a thread (``--bench``)."""

    def __init__(self):
        self.rows: list[tuple[float, float]] = []
        self.done = threading.Event()
        self.thread = threading.Thread(target=self.run, daemon=True)

    def start(self) -> None:
        self.thread.start()

    def run(self) -> None:
        query = ["nvidia-smi", "--query-gpu=utilization.gpu,memory.used"]
        query += ["--format=csv,noheader,nounits"]
        while not self.done.wait(1.0):
            out = subprocess.run(query, capture_output=True, text=True, check=False)
            out = out.stdout
            if out.strip():
                busy, used = out.splitlines()[0].split(",")
                self.rows.append((float(busy), float(used)))


class Average:
    """The weights' running average over the steps (``--average``), which each
    epoch is scored and kept as; the training goes on from its own weights.
    ev13's epochs, each the weights of one step at a high rate, moved more
    from one to the next on the bot's footage (moving 11%, 28%, 9% of the
    frames) than most changes to it did."""

    def __init__(self, model: EventPolicy, keep: float, saved: dict | None = None):
        self.keep = keep
        self.now = {n: p for n, p in model.named_parameters() if p.requires_grad}
        self.now |= {
            n: b
            for n, b in model.named_buffers()
            if n.startswith("reader_norm.") and b.dim()
        }
        self.mean = {n: p.detach().clone() for n, p in self.now.items()}
        self.steps = 0
        if saved is not None:
            self.steps = saved["steps"]
            for n, mean in self.mean.items():
                if n in saved["mean"]:  # a part the run gained: as it starts
                    mean.copy_(saved["mean"][n])

    @torch.no_grad()
    def see(self) -> None:
        """The average with the weights after another step."""
        self.steps += 1
        keep = min(self.keep, (1 + self.steps) / (10 + self.steps))
        torch._foreach_lerp_(
            list(self.mean.values()), list(self.now.values()), 1 - keep
        )

    @contextlib.contextmanager
    def shown(self):
        """The model with the averaged weights for a while."""
        with torch.no_grad():
            own = {n: p.detach().clone() for n, p in self.now.items()}
            for n, p in self.now.items():
                p.copy_(self.mean[n])
        try:
            yield
        finally:
            with torch.no_grad():
                for n, p in self.now.items():
                    p.copy_(own[n])

    def state(self) -> dict:
        """What :meth:`__init__` takes as ``saved``."""
        return {"steps": self.steps, "mean": self.mean}


class Thermometer:
    """The training GPU's temperature, read every two seconds in a thread
    (``--cool``: win11's card at full load is at its limit of 90 degrees and
    slows itself down there, its fan at its fastest)."""

    LONGEST = 60.0
    """The most seconds a step is waited after."""

    def __init__(self, limit: int):
        self.limit = limit
        self.degrees = 0.0
        self.waited = 0.0
        threading.Thread(target=self.run, daemon=True).start()

    def run(self) -> None:
        query = ["nvidia-smi", "--query-gpu=temperature.gpu"]
        query += ["--format=csv,noheader,nounits"]
        while True:
            out = subprocess.run(query, capture_output=True, text=True, check=False)
            found = out.stdout.split()
            self.degrees = float(found[0]) if found else 0.0
            time.sleep(2.0)

    def wait(self) -> None:
        """Until the GPU is no hotter than the limit."""
        began = time.time()
        while self.degrees > self.limit and time.time() - began < self.LONGEST:
            time.sleep(0.25)
        self.waited += time.time() - began


def report_bench(
    measured: list[tuple[float, float]], sampler, args, per_epoch: int, device
) -> None:
    """``--bench``'s line: the steps' median time and what they consume
    against the decoders' frames, the GPU's use and memory, an epoch's time."""
    steps = np.array([t for t, _ in measured])
    busy = np.array([t for _, t in measured])
    took = float(np.median(steps))
    frames = args.clips * args.clip_frames
    line = (
        f"bench: {len(measured)} steps of {args.clips} clips x {args.clip_frames} "
        f"frames (decoders {args.decoders}, gradients through {args.grad_share:.0%}): "
        f"{took * 1000:.0f} ms a step median ({np.median(busy) * 1000:.0f} ms of it "
        f"computing), {frames / took:.0f} frames/s consumed; waited for the "
        f"decoders {1 - busy.sum() / steps.sum():.0%} of the time"
    )
    if device.type == "cuda":
        line += (
            f"; torch peak {torch.cuda.max_memory_reserved() / GIB:.2f} GiB reserved"
        )
    if sampler is not None and sampler.rows:
        sampler.done.set()
        use = np.array(sampler.rows)
        line += (
            f"; nvidia-smi: busy {use[:, 0].mean():.0f}% mean, "
            f"{use[:, 1].max():.0f} MiB used at most"
        )
    line += f"; an epoch ({per_epoch} steps) {per_epoch * took / 3600:.1f} h"
    print(line, flush=True)


READER_PARTS = ("frame_encoder.reader.", "extra_gates", "blank")
"""The parameters ``--reader-lr`` sets apart: the newest frame's reader, the
gates its tokens come through and the token of the windows that have only
them."""


def make_optimizer(
    model: EventPolicy,
    lr: float,
    encoder_lr: float,
    weight_decay: float,
    reader_lr: float | None = None,
):
    """AdamW: the frame encoder's trunk at ``encoder_lr``, the rest at
    ``lr``, with ``reader_lr`` the reader's at that (:data:`READER_PARTS`: a
    new one in a run that has learnt the rest); weight decay on matrices
    only; frozen parameters left out. A
    motion head's parameters and the lessons' (:data:`LESSON_PARTS`, at the
    reader's rate) come last, groups of their own, so that a run that gains
    them goes on with the optimizer's state it had (:func:`load_optimizer`)."""
    trunk = {id(p) for p in model.frame_encoder.trunk.parameters()}
    head, reader = set(), set()
    if model.motion_head is not None:
        head = {id(p) for p in model.motion_head.parameters()}
    named = model.named_parameters()
    lessons = {id(p) for n, p in named if n.startswith(LESSON_PARTS)}
    if reader_lr is not None:
        named = model.named_parameters()
        reader = {id(p) for n, p in named if n.startswith(READER_PARTS)}
    groups = []
    rates = (
        ("trunk", encoder_lr),
        ("rest", lr),
        ("reader", reader_lr),
        ("motion", lr),
        ("lessons", reader_lr or lr),
    )
    for part, rate in rates:
        for decay in (True, False):
            params = [
                p
                for p in model.parameters()
                if p.requires_grad
                and (p.ndim >= 2) == decay
                and part
                == (
                    "motion"
                    if id(p) in head
                    else "lessons"
                    if id(p) in lessons
                    else "trunk"
                    if id(p) in trunk
                    else "reader"
                    if id(p) in reader
                    else "rest"
                )
            ]
            if params:
                groups.append(
                    {
                        "params": params,
                        "lr": rate,
                        "base_lr": rate,
                        "weight_decay": weight_decay if decay else 0.0,
                    }
                )
    return torch.optim.AdamW(groups, fused=torch.cuda.is_available())


LESSON_PARTS = (
    "round_head.",
    "round_in.",
    "danger_head.",
    "held.",
    "frame_encoder.rays.",
)
"""The parameters of ``--lessons`` (:mod:`agentzero.policy.lessons`)."""

LESSON_LOSSES = (
    "round",
    "places",
    "spots",
    "mark",
    "now",
    "pose",
    "moved",
    "danger",
    "held",
    "stage",
    "heart",
)
"""What a lesson teaches the eye (:meth:`~agentzero.policy.lessons.Lesson.next`)."""

NEW_PARTS = ("idm_proj.", "encoder.", "flow.", "motion_head.", *LESSON_PARTS)
"""The parameters a warm start (``--init``) may lack: the IDM's input map
(it starts at zero, so the policy reads as it did), the IDM's frozen frame
encoder and cell motion, which come from the IDM's checkpoint, and a motion
head (which the outputs do not read)."""


EV13_NEW = (
    "frame_encoder.position",
    "frame_encoder.out.odd_out.",
    "frame_encoder.reader.",
    "experts.",
    "prefix_mlp.",
    "prefix_embed.",
    "extra_gates",
    "reader_norm.",
    "blank",
    "motion_head.",
    *LESSON_PARTS,
)
"""The parts of ev13 a stride-32 pixel policy (ev12's) has nothing of: the
cells' position embedding (zero at first), the token map of the cells
between the strided trunk's (zero at first), the newest frame's reader, the
experts (zero at first), the prefix token, the gates of the window's
attention to the reader and prefix tokens (zero at first), the motion head
(which the outputs do not read) and the lessons' heads (what they tell the
states is zero at first): they start as they would, so that ev13 starts as
that policy without the IDM's input."""


def adapt_state(model: EventPolicy, saved: dict) -> tuple[dict, dict[str, list]]:
    """Another pixel policy's weights (``saved``, a state dict) as this one's
    (ev13 from ev12, ``--init``): every part of the same name and shape; the
    first convolution's frame channels (its difference channels kept at
    zero); a stride-32 token map onto a dense map's even cells
    (:class:`~agentzero.policy.pixels.EvenOddToken`, the cells its dilated
    trunk computes as the strided one did). Returns the state to load and
    what became of each part: ``loaded``, ``adapted``, ``dropped`` (the
    saved parts this policy has no place for) and ``new`` (this policy's
    parts left as they start)."""
    mine = model.state_dict()
    out: dict = {}
    report: dict[str, list] = {"loaded": [], "adapted": [], "dropped": []}
    even = "frame_encoder.out.even_out.0.weight"
    split = even in mine and even not in saved
    for name, value in saved.items():
        target = name
        if split and name.startswith("frame_encoder.out."):
            target = name.replace(
                "frame_encoder.out.", "frame_encoder.out.even_out.", 1
            )
        want = mine.get(target)
        if want is None:
            report["dropped"].append(name)
        elif want.shape == value.shape:
            out[target] = value
            report["loaded" if target == name else "adapted"].append(target)
        elif (
            target == "frame_encoder.trunk.0.weight"
            and value.shape[1] == 3
            and want.shape[:1] + want.shape[2:] == value.shape[:1] + value.shape[2:]
        ):  # the frame's channels; its differences' at zero
            weight = torch.zeros_like(want)
            weight[:, :3] = value
            out[target] = weight
            report["adapted"].append(target)
        else:
            report["dropped"].append(
                f"{name} {tuple(value.shape)} for {tuple(want.shape)}"
            )
    report["new"] = [k for k in mine if k not in out]
    return out, report


def warm_start(
    model: EventPolicy, optimizer, path: Path, fresh: tuple[str, ...] = ()
) -> str:
    """The weights of another pixel run's checkpoint (``--init``: a
    ``resume.pt`` or an ``epochK.pt``), the parts it lacks
    (:data:`NEW_PARTS`) as they start; with a ``resume.pt``, also its
    optimizer's state, matched parameter by parameter (by name, the same
    groups as :func:`make_optimizer`'s), the new parameters' left fresh.
    Into ev13 (a reader, a prefix or experts: :func:`adapt_state`), the
    weights alone, a fresh optimizer; of another ev13 the parts named by
    ``fresh`` (the beginnings of their names) start as new ones do. Returns
    what was taken."""
    from agentzero.policy.events import CHECKPOINT_PICKLE

    saved = torch.load(  # win11's checkpoints too (their WindowsPath arguments)
        path, map_location="cpu", weights_only=False, pickle_module=CHECKPOINT_PICKLE
    )
    c = model.config
    if c.pixel_reader or c.prefix or c.experts or c.pixel_frames > 1:
        weights = {
            k: v for k, v in saved["model"].items() if not k.startswith(tuple(fresh))
        }
        state, report = adapt_state(model, weights)
        model.load_state_dict(state, strict=False)
        unknown = [k for k in report["new"] if not k.startswith((*EV13_NEW, *fresh))]
        if unknown:  # a part ev13 shares with ev12 that did not load
            raise ValueError(f"--init {path}: no weights for {unknown}")
        dropped = sorted({k.split(".")[0] for k in report["dropped"]})
        new = sorted(
            {
                p.rstrip(".")
                for p in EV13_NEW
                if any(k.startswith(p) for k in report["new"])
            }
        )
        return (
            f"the weights of {path} (step {saved.get('step')}), a fresh optimizer: "
            f"{len(report['loaded'])} parts as they were, {len(report['adapted'])} "
            f"adapted ({', '.join(report['adapted'])}); new: {', '.join(new)}; "
            f"left out of it: {', '.join(dropped) or 'none'}"
        )
    missing, unexpected = model.load_state_dict(saved["model"], strict=False)
    lacking = [k for k in missing if not k.startswith(NEW_PARTS)]
    if lacking or unexpected:
        raise ValueError(f"--init {path}: missing {lacking}, unexpected {unexpected}")
    if "optimizer" not in saved:
        return f"the weights of {path} (step {saved.get('step')}), a fresh optimizer"
    names = {id(p): n for n, p in model.named_parameters()}
    new = {n for n in names.values() if n.startswith(NEW_PARTS)}
    old_order = [  # the saved run's parameters as its optimizer listed them
        p
        for g in optimizer.param_groups
        for p in g["params"]
        if names[id(p)] not in new
    ]
    old = saved["optimizer"]
    count = sum(len(g["params"]) for g in old["param_groups"])
    if count != len(old_order):
        raise ValueError(
            f"--init {path}: its optimizer has {count} parameters, not {len(old_order)}"
        )
    flat = [p for g in optimizer.param_groups for p in g["params"]]
    index = {id(p): j for j, p in enumerate(flat)}
    state = {}
    for i, p in enumerate(old_order):
        if i in old["state"]:
            moments = old["state"][i]
            if moments["exp_avg"].shape != p.shape:
                raise ValueError(f"--init {path}: {names[id(p)]} changed shape")
            state[index[id(p)]] = moments
    mine = optimizer.state_dict()
    optimizer.load_state_dict({"state": state, "param_groups": mine["param_groups"]})
    return (
        f"the weights and optimizer state of {path} (step {saved.get('step')}; "
        f"{len(state)} parameters' moments, {sum(names[id(p)] in new for p in flat)} new ones fresh)"
    )


def load_optimizer(optimizer, saved: dict) -> tuple[int, int]:
    """A resumed run's optimizer state (``saved``, its ``state_dict``) into
    ``optimizer`` (:func:`make_optimizer`'s), whose last groups (a motion
    head's) the saved run may have lacked, those starting fresh, or had
    while this one has none, those let go. Returns how many parameters
    started fresh and how many were let go."""
    mine = optimizer.state_dict()
    old, new = saved["param_groups"], mine["param_groups"]
    state, gone = saved["state"], 0
    if len(old) > len(new):  # the saved run's head, which this one lacks
        kept = sum(len(g["params"]) for g in old[: len(new)])
        gone = sum(len(g["params"]) for g in old[len(new) :])
        state = {i: v for i, v in state.items() if i < kept}
        old = old[: len(new)]
    sizes = [len(g["params"]) for g in old]
    if sizes != [len(g["params"]) for g in new[: len(old)]]:
        raise ValueError(
            f"the saved optimizer's groups ({sizes}) are not this run's first ones"
        )
    optimizer.load_state_dict({"state": state, "param_groups": old + new[len(old) :]})
    return sum(len(g["params"]) for g in new[len(old) :]), gone


def rescale_motion(model: EventPolicy, optimizer, was: float, now: float) -> None:
    """A resumed run's model and optimizer, loaded, for another frame
    differences' factor (``--motion-scale``): the first convolution's
    difference weights over ``now / was`` (the encoder's function unchanged)
    and, those weights' gradients being that many times larger now, Adam's
    moments of them times it (the first) and its square (the second), so that
    the run goes on as it would, its motion channels moving that many times
    faster."""
    k = now / was
    weight = model.frame_encoder.trunk[0].weight
    with torch.no_grad():
        weight[:, 3:] /= k
        moments = optimizer.state.get(weight, {})
        if "exp_avg" in moments:
            moments["exp_avg"][:, 3:] *= k
            moments["exp_avg_sq"][:, 3:] *= k * k


def save_resume(path: Path, model, optimizer, state: dict) -> None:
    """The run's state for ``--resume`` (``state``: the step, the epoch and
    the clips done in it, the epochs' scores, the generators), written
    beside and renamed over."""
    full = state | {
        "model": model.state_dict(),
        "optimizer": optimizer.state_dict(),
        "torch_rng": torch.get_rng_state(),
        "cuda_rng": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [],
    }
    part = path.with_name(path.name + ".part")
    torch.save(full, part)
    part.replace(path)


def score_epoch(
    model: EventPolicy,
    name: str,
    vdata: EventData,
    sources: dict[str, str],
    videos: list,
    args,
) -> tuple[dict, dict]:
    """An epoch's validation (see the module docs): the validation windows'
    loss by split and the scorer's rows, merged into ``<--score>/out.json``
    and its table; the waves' frames decoded and encoded once for both, a
    group of tracks at a time for a reader policy (``--score-group``), with
    the committed plans' rows of a policy with plans, and for a policy
    without the IDM's tokens the start-from-stillness test
    (:func:`still_starts`, the losses' ``starts``); what its codes have in
    common and in how many directions the rest goes (``codes``,
    :mod:`agentzero.policy.codes`)."""
    from agentzero.policy.chunk_eval import SetScore, commit_rows, score_set, table
    from agentzero.policy.commit import Mode

    began, encoded = time.time(), 0.0
    c = model.config
    stretches = val_stretches(vdata)
    groups = [stretches]
    if c.pixel_reader:
        groups = stretch_groups(stretches, args.score_group)
    modes = [Mode("argmax")]
    if c.prefix and args.closed_delay:  # the closed loop: its own last plan's frames
        modes.append(Mode("closed", delay=args.closed_delay, closed=True))
    scored = SimpleNamespace(frames=c.direct, span=0, batch=16)
    into, tiles, committed, rows, counts = SetScore(), {}, {}, {}, {}
    codes: dict[str, list] = {"token": [], "reader": []}
    frames, starts = 0, None
    still_every = STILL_EVERY if model.idm_proj is None and c.plans else 0
    for group in groups:
        start = time.time()
        tokens = wave_tokens(
            model,
            vdata,
            clip_source(videos),
            group,
            1,
            args.decoders,
            still_every=still_every,
        )
        encoded += time.time() - start
        frames += len(tokens.tokens)
        codes["token"].append(tokens.tokens[::CODES_APART].float())
        if tokens.newest is not None:
            codes["reader"].append(tokens.newest[::CODES_APART].flatten(1).float())
        losses = tile_loss(model, vdata, tokens, sources, args, tiles)
        if still_every:
            starts = still_starts(model, vdata, tokens, counts)
        model.eval()
        before = len(into.targets)
        rows = score_set(
            {name: model}, vdata, scored, sources, {name: tokens}, into, set(group)
        )
        if c.plans:
            targets = np.concatenate(into.targets[before:] or [np.zeros((0, 2), int)])
            rows |= commit_rows(
                name,
                model,
                vdata,
                targets,
                modes,
                c.direct,
                sources,
                tokens,
                into=committed,
            )
        model.train()
        del tokens
    out = args.score / "out.json"
    result = json.loads(out.read_text()) if out.is_file() else {}
    result.setdefault("val_waves", {}).update(rows)
    part = out.with_name(out.name + ".part")
    part.write_text(json.dumps(result, indent=1) + "\n")
    part.replace(out)
    (args.score / "val_waves.md").write_text(
        "\n".join(table(result["val_waves"], model.config.direct)) + "\n"
    )
    print(
        f"  {name}: {frames} validation frames decoded and encoded in "
        f"{encoded:.0f} s ({len(groups)} groups), scored in "
        f"{time.time() - began - encoded:.0f} s",
        flush=True,
    )
    if starts is not None:
        losses["starts"] = starts
    losses["codes"] = {}
    for part, found in codes.items():
        if found:
            code = torch.cat(found)
            losses["codes"][f"common_{part}"] = common_share(code)
            losses["codes"][f"rank_{part}"] = effective_rank(code)
    print(
        "  codes: " + ", ".join(f"{k} {v:.4g}" for k, v in losses["codes"].items()),
        flush=True,
    )
    return losses, rows


def main() -> None:
    """Command line entry point."""
    parser = argparse.ArgumentParser(description="Train the pixel policy (ev12).")
    parser.add_argument("--cache", type=Path, nargs="+", default=[CACHE / "v4"])
    parser.add_argument("--corpus-dir", type=Path, nargs="+", default=[CORPUS])
    parser.add_argument("--splits", type=Path, default=Path("splits.json"))
    parser.add_argument("--idm", type=Path, default=IDM)
    parser.add_argument("--waves", type=Path, default=WAVES)
    parser.add_argument("--val-waves", type=Path, required=True)
    parser.add_argument("--train-sessions", action="store_true")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument(
        "--score",
        type=Path,
        help="the per-epoch scorer's folder (out.json, val_waves.md; default "
        "runs/scores/chunks/<out's name>-epochs)",
    )
    parser.add_argument(
        "--score-features",
        type=Path,
        nargs="*",
        default=[],
        help="score the validation tracks these feature caches hold (ev11's: "
        "runs/events/features/v6 v6-others); none: every labelled one",
    )
    parser.add_argument(
        "--train-features",
        type=Path,
        nargs="*",
        default=[],
        help="train only on the jobs these feature caches hold (ev11's: "
        "runs/events/features/v6 v6-others), to set it beside ev11 on its data",
    )
    parser.add_argument("--trunk", choices=TRUNKS, default="resnet18")
    parser.add_argument(
        "--imagenet",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="the trunk from ImageNet's weights, its batch norms' statistics kept "
        "(--no-imagenet: group norms, from nothing)",
    )
    parser.add_argument(
        "--idm-input",
        action="store_true",
        help="the IDM's tokens of each position's three frames beside its own",
    )
    parser.add_argument(
        "--motion-frames",
        type=int,
        default=1,
        help="frames a position into the encoder's first convolution (ev13: 3, the "
        "frame and its two differences at 30 a second)",
    )
    parser.add_argument(
        "--motion-scale",
        type=float,
        default=1.0,
        help="the factor on the frame differences into the first convolution "
        "(their weights open about this many times sooner); a resumed run of "
        "another factor has its difference weights and their moments converted, "
        "so that it reads as it did",
    )
    parser.add_argument(
        "--reader",
        type=int,
        default=0,
        help="the newest frame's reader tokens a window (ev13: 32; 0 none)",
    )
    parser.add_argument(
        "--reader-normed",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="the reader's queries, keys and tokens normed and its gates open a "
        "little from the start (--no-reader-normed: ev13's own, which says the "
        "same of every picture)",
    )
    parser.add_argument(
        "--reader-lr",
        type=float,
        help="the reader's own learning rate (default: --lr)",
    )
    parser.add_argument(
        "--position",
        action="store_true",
        help="a learned 2D position embedding on the encoder's cells (ev13)",
    )
    parser.add_argument(
        "--experts",
        action="store_true",
        help="an expert per weapon class on each window's state (ev13), routed by "
        "the wave's class at its newest frame",
    )
    parser.add_argument(
        "--prefix",
        type=int,
        default=0,
        help="frames of a chunk's start a window may be given as done (ev13: 8; 0 "
        "none): training-time real-time chunking",
    )
    parser.add_argument(
        "--prefix-zero",
        type=float,
        default=PREFIX_ZERO,
        help="the share of training windows given no frame as done",
    )
    parser.add_argument(
        "--motion-aux",
        type=float,
        default=0.0,
        help="the motion head's weight beside the totals (ev13 from 10-12: 0.5): "
        "each position's token read for the camera's turn and the left stick of "
        "the frames its stem shows, 3 and 2 before its newest (0: no head); a "
        "resumed run without one gains it, fresh, and one with it drops it",
    )
    parser.add_argument(
        "--freeze-whole",
        type=float,
        default=0.0,
        help=f"the share of the training windows made still (ev6-still8's "
        f"{FREEZE_WHOLE:g}): every position the window's newest frame shown still, "
        "no differences in the motion stem, the player's next frames its targets",
    )
    parser.add_argument(
        "--short",
        type=float,
        default=0.0,
        help="the share of the steps whose windows are cut to some of their last "
        "positions, as a game's are in its first seconds (the lessons' too)",
    )
    parser.add_argument(
        "--still-grad",
        type=float,
        default=0.0,
        help="the share of the still windows whose frame's encoding takes "
        "gradients (ev13: none)",
    )
    parser.add_argument(
        "--still-hide",
        type=float,
        default=0.0,
        help="the share of the still windows shown without the player's own "
        "figure (ev13: none)",
    )
    parser.add_argument(
        "--still-blind",
        type=float,
        default=0.0,
        help="the share of the still windows with the newest frame's reader "
        "tokens alone, their positions blank (ev13: none)",
    )
    parser.add_argument(
        "--mirror",
        type=float,
        default=0.0,
        help="the share of the training clips mirrored left to right, their HUD "
        "as it was, the stick's and the camera's x with them",
    )
    parser.add_argument(
        "--hud-hide",
        type=float,
        default=0.0,
        help="the share of the training clips without their HUD (practice shows "
        "none; ev13, which never saw such play, stood still there)",
    )
    parser.add_argument(
        "--cool",
        type=int,
        default=0,
        help="wait after a step while the GPU is hotter than this many degrees "
        "(0: never)",
    )
    parser.add_argument(
        "--tint",
        action="store_true",
        help="each training clip in a light of its own (hue, saturation, "
        "contrast, brightness)",
    )
    parser.add_argument(
        "--lessons",
        type=Path,
        help="a folder of filmed emulator games and their truth "
        "(agentzero.policy.lessons make): each step reads some of them too and "
        "learns to say what is there",
    )
    parser.add_argument(
        "--lesson-weight",
        type=float,
        default=1.0,
        help="the weight of what is round the player and at places of the picture",
    )
    parser.add_argument(
        "--hands",
        choices=("drill", "coach"),
        default="drill",
        help="whose next two seconds the lessons teach: those of a few rules at "
        "every moment (agentzero.rl.drill), or those of the bot that played some of "
        "the games",
    )
    parser.add_argument(
        "--hands-weight",
        type=float,
        default=0.0,
        help="and how much (1: their windows' mean counts as the players' windows' "
        "does; 0: the lessons teach only what the pictures hold)",
    )
    parser.add_argument(
        "--lesson-moments",
        type=int,
        default=24,
        help="single pictures a lesson teaches the trunk with",
    )
    parser.add_argument(
        "--closed-delay",
        type=int,
        default=4,
        help="the scorer's closed loop: the frames of its last chosen plan each "
        "window is given (a policy with --prefix; 0: no closed loop's row)",
    )
    parser.add_argument(
        "--score-group",
        type=int,
        default=60000,
        help="frames of validation waves encoded and scored at once (a reader "
        "policy's tokens are 32 a frame: 2 GB of the host's memory)",
    )
    parser.add_argument("--context", type=int, default=80, help="positions a window")
    parser.add_argument("--every", type=int, default=3, help="frames a position")
    parser.add_argument("--clip-frames", type=int, default=200, help="10 a second")
    parser.add_argument("--clips", type=int, default=4, help="clips a step")
    parser.add_argument(
        "--window-stride",
        type=int,
        default=1,
        help="positions between the windows trained on inside a clip (1: every "
        "window; 30 a second, 3 keeps 10 Hz's ten windows a second)",
    )
    parser.add_argument(
        "--video-url",
        help="read the corpora's videos from this HTTP server (<URL>/<corpus "
        "folder's name>/<video>, e.g. this host's cache served to win11 through an "
        "ssh tunnel) instead of their folders",
    )
    parser.add_argument(
        "--grad-share",
        type=float,
        default=1.0,
        help="the share of a step's frames whose encodings take gradients",
    )
    parser.add_argument("--decoders", type=int, default=4, help="ffmpegs at once")
    parser.add_argument(
        "--encode-chunk",
        type=int,
        default=0,
        help="positions encoded at once, their activations recomputed in the "
        "backward pass (default pixels.CHECKPOINT_FRAMES, 32; fewer hold less of "
        "the GPU's memory)",
    )
    parser.add_argument("--ahead", type=int, default=4, help="decoded clips waiting")
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--encoder-lr", type=float, default=1e-4)
    parser.add_argument("--warmup", type=int, default=200)
    parser.add_argument("--weight-decay", type=float, default=WEIGHT_DECAY)
    parser.add_argument("--dropout", type=float, default=0.2)
    parser.add_argument("--token-dropout", type=float, default=0.1)
    parser.add_argument("--plans", type=int, default=8)
    parser.add_argument("--technique-weight", type=float, default=1.0)
    parser.add_argument("--totals-anchor", type=float, default=1.0)
    parser.add_argument("--weapon-weight", type=float, default=1.0)
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--patience", type=int, default=3)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument(
        "--init",
        type=Path,
        help="a warm start: another pixel run's resume.pt (its weights and its "
        "optimizer's state, by parameter) or epochK.pt (its weights), the parts it "
        "lacks (the IDM's input map, which starts at zero) as they start; ignored "
        "once the run has a resume.pt of its own",
    )
    parser.add_argument(
        "--fresh",
        nargs="*",
        default=[],
        help="with --init of another ev13: the parts to start anew, by the "
        "beginnings of their names (frame_encoder.reader. extra_gates)",
    )
    parser.add_argument(
        "--resume-minutes",
        type=float,
        default=RESUME_MINUTES,
        help="resume.pt (and resume.json beside it) when this many minutes have "
        "passed since the run's start or its last save, and at each epoch's end "
        "before its scoring",
    )
    parser.add_argument(
        "--resume-every", type=int, default=0, help="also every N steps (0: by time)"
    )
    parser.add_argument(
        "--graph-loss", action=argparse.BooleanOptionalAction, default=True
    )
    parser.add_argument("--limit-jobs", type=int, default=0, help="a smoke test")
    parser.add_argument(
        "--epoch-steps", type=int, default=0, help="a smoke test: steps an epoch"
    )
    parser.add_argument(
        "--recompute-layers",
        action="store_true",
        help="the transformer's layers recomputed in the backward pass (their "
        "activations a layer at a time: ev13-30hz's 364 windows a step)",
    )
    parser.add_argument(
        "--average",
        type=float,
        default=0.0,
        help="score and keep each epoch as the weights' running average, this much "
        "of it kept a step (0.9995: the last two thousand steps; 0: the weights)",
    )
    parser.add_argument(
        "--compile",
        action="store_true",
        help="the encoder's trunk compiled (torch.compile; a minute at the start)",
    )
    parser.add_argument(
        "--gpu-cap-gib",
        type=float,
        default=0.0,
        help="the most of the GPU's memory this run may hold (a bench beside "
        "another job; 0: no cap)",
    )
    parser.add_argument(
        "--bench",
        type=int,
        default=0,
        help="measure only: this many steps of epoch 1 (no checkpoints, no "
        "validation), then the step's time, the frames it consumes against what "
        "the decoders deliver, the GPU's memory, and an epoch's time",
    )
    args = parser.parse_args()
    if args.mirror and (args.idm_input or args.motion_aux or args.prefix_zero < 1):
        parser.error("--mirror: not with the IDM's tokens, a motion head or a prefix")
    if args.freeze_whole and args.idm_input:
        parser.error(
            "--freeze-whole: still windows of the IDM's tokens are not made here"
        )
    args.score = args.score or Path("runs/scores/chunks") / f"{args.out.name}-epochs"
    if args.encode_chunk:
        from agentzero.policy import pixels

        pixels.CHECKPOINT_FRAMES = args.encode_chunk
    yield_to_desktop()
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    splits = read_splits(args.splits)
    root = Path(splits["root"])
    if any(is_recording(p) for p in find_sessions(root)):
        raise SystemExit("the studio is recording; no GPU work")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.backends.cudnn.benchmark = True
    if args.gpu_cap_gib and device.type == "cuda":  # out of memory before more
        total = torch.cuda.get_device_properties(device).total_memory
        torch.cuda.set_per_process_memory_fraction(args.gpu_cap_gib * GIB / total)
    # ev11's tracks and labels without its features: every labelled job
    loading = SimpleNamespace(
        **vars(args),
        features=args.cache,  # where --limit-jobs looks; --all-jobs reads none
        all_jobs=True,
        null_filter=False,
        joint=(),
        only_weapon=None,
        weapon_input=False,
        weapon_head=True,
        frame_weights=None,
        goal=None,
        encoder_held=False,
        hold_out=None,
        test_videos=[],
        train_share=1.0,
        spatial=None,
        aim=False,
        aim_frames=0,
        only_jobs=train_jobs(args.corpus_dir, args.train_features)
        if args.train_features
        else None,
    )
    unlisted = unlisted_videos(args.cache, args.corpus_dir)
    if unlisted:
        raise SystemExit(
            f"{len(unlisted)} videos of --cache ({unlisted[0]}, ...) are in no "
            "--corpus-dir's index and would not be trained on: name their corpus "
            "too, or leave their cache out"
        )
    train, _, _, coef, bias, _ = load_data(loading, device)
    videos = track_videos(train.names, args.corpus_dir, root, args.video_url)
    missing = [
        str(p) for p, _ in videos[:: max(1, len(videos) // 20)] if not video_found(p)
    ]
    if missing:
        raise SystemExit(f"videos not found: {missing[:3]}")
    from agentzero.policy.chunk_eval import val_wave_set

    vargs = SimpleNamespace(
        val_waves=args.val_waves,
        splits=args.splits,
        cache=args.cache,
        features=args.score_features or None,
    )
    vdata, sources = val_wave_set(vargs, device, torch.device("cpu"), lean=True)
    vvideos = track_videos(vdata.names, args.corpus_dir, root, args.video_url)
    idm = load_checkpoint(args.idm)
    sizes = ("d_model", "layers", "heads", "mlp_ratio", "height", "width")
    sizes += ("motion", "pool", "flow", "turn")
    config = EventConfig(
        context=args.context,
        dropout=args.dropout,
        token_dropout=args.token_dropout,
        lead=1,
        rope=True,
        actions=False,
        direct=60,
        window=True,
        totals="forward",
        plans=args.plans,
        weapon_head=True,
        pixels=args.trunk,
        pixel_every=args.every,
        pixel_size=PIXEL_SIZE,
        imagenet=args.imagenet,
        idm_input=args.idm_input,
        pixel_frames=args.motion_frames,
        pixel_reader=args.reader,
        pixel_reader_normed=args.reader > 0 and args.reader_normed,
        pixel_position=args.position,
        pixel_motion_scale=args.motion_scale,
        prefix=args.prefix,
        experts=WEAPON_CLASSES if args.experts else (),
        motion_head=args.motion_aux > 0,
        truth=args.lessons is not None,
        **{k: v for k, v in idm["config"].items() if k in sizes},
    )
    model = build_event_policy(config, idm, pretrained=args.imagenet)
    model.transformer.recompute = args.recompute_layers
    if args.compile:  # in place: the weights keep their names
        model.frame_encoder.trunk.compile()
    model.gyro_bias.copy_(torch.from_numpy(bias))
    model.turn_coef.copy_(torch.from_numpy(coef))
    model.to(device)
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    encoder = sum(p.numel() for p in model.frame_encoder.parameters())
    first_plan = plan_epoch(train, config, args, 1)
    per_epoch = len(first_plan) // args.clips
    if args.epoch_steps:
        per_epoch = min(per_epoch, args.epoch_steps)
    steps = per_epoch * args.epochs
    windows = (args.clip_frames - args.context) // args.window_stride + 1
    print(
        f"{len(train.names)} tracks, {train.counted() / 30 / 3600:.1f} h counted; "
        f"epoch 1: {len(first_plan)} clips of {args.clip_frames} frames "
        f"({len(first_plan) * args.clip_frames / 1e6:.2f} M frames, {windows} windows a "
        f"clip), {per_epoch} steps of {args.clips} clips; {trainable / 1e6:.1f}M "
        f"trainable ({encoder / 1e6:.1f}M the {args.trunk} encoder"
        f"{', from ImageNet' if args.imagenet else ', from nothing'})"
        + ("; the IDM's tokens too" if args.idm_input else "; the frames alone")
        + (
            f"; {args.motion_frames} frames a position, {args.reader} reader tokens"
            f"{', positions embedded' if args.position else ''}"
            f"{', the weapon classes experts' if args.experts else ''}"
            f"{f', a prefix of up to {args.prefix} frames' if args.prefix else ''}"
            f"{f', the motion head at {args.motion_aux:g}' if args.motion_aux else ''}"
            f"{f', {args.freeze_whole:.0%} of the windows still' if args.freeze_whole else ''}"
            if args.motion_frames > 1 or args.reader or args.experts or args.prefix
            else ""
        )
        + f"; gradients through {args.grad_share:.0%} of the frames; validation: "
        f"{len(vdata.names)} tracks, {float(vdata.val.sum()) / 30 / 3600:.2f} h of waves",
        flush=True,
    )
    args.out.mkdir(parents=True, exist_ok=True)
    args.score.mkdir(parents=True, exist_ok=True)
    record = vars(args) | {
        "steps": steps,
        "per_epoch": per_epoch,
        "train_jobs": train.names,
    }
    (args.out / "args.json").write_text(json.dumps(record, indent=1, default=str))
    optimizer = make_optimizer(
        model, args.lr, args.encoder_lr, args.weight_decay, args.reader_lr
    )
    grads = torch.Generator().manual_seed(args.seed + 3)
    delays = torch.Generator().manual_seed(args.seed + 4)  # the prefixes' (ev13)
    stills = torch.Generator().manual_seed(args.seed + 5)  # the still windows'
    views = torch.Generator().manual_seed(args.seed + 6)  # the mirrors and tints
    state = {
        "step": 0,
        "epoch": 1,
        "done": 0,
        "scores": {},
        "best": None,
        "wall_s": 0.0,
        "motion_from": 0 if args.motion_aux else None,
        "still_from": 0 if args.freeze_whole else None,
        "lessons_from": 0 if args.lessons else None,
    }
    resume = args.out / RESUME
    averaged = None
    if args.resume and resume.exists():
        saved = torch.load(resume, map_location="cpu", weights_only=False)
        missing, unexpected = model.load_state_dict(saved["model"], strict=False)
        gained = [k for k in missing if k.startswith("motion_head.")]
        taught = [k for k in missing if k.startswith(LESSON_PARTS)]
        dropped = [k for k in unexpected if k.startswith("motion_head.")]
        if len(gained) + len(taught) != len(missing) or len(dropped) != len(unexpected):
            raise ValueError(
                f"{resume}: missing {sorted(set(missing) - {*gained, *taught})}, "
                f"unexpected {sorted(set(unexpected) - set(dropped))}"
            )
        fresh, gone = load_optimizer(optimizer, saved["optimizer"])
        was = float(saved.get("motion_scale", 1.0))
        if was != args.motion_scale:  # the same function, the new factor
            rescale_motion(model, optimizer, was, args.motion_scale)
            print(f"the frame differences' factor {was:g} -> {args.motion_scale:g}")
        torch.set_rng_state(saved["torch_rng"])
        if saved["cuda_rng"] and device.type == "cuda":
            torch.cuda.set_rng_state_all(saved["cuda_rng"])
        grads.set_state(saved["grads"])
        if "delays" in saved:
            delays.set_state(saved["delays"])
        if "stills" in saved:
            stills.set_state(saved["stills"])
        if "views" in saved:
            views.set_state(saved["views"])
        averaged = saved.get("average")
        state = {k: saved.get(k, state[k]) for k in state}
        if gained:  # the motion head from here (ev13 from 10-12)
            state["motion_from"] = state["step"]
            print(
                f"the motion head new from step {state['step']} ({len(gained)} "
                f"tensors; {fresh} parameters' optimizer state fresh)",
                flush=True,
            )
        if taught:  # the lessons from here
            state["lessons_from"] = state["step"]
            print(f"the lessons new from step {state['step']}", flush=True)
        if dropped:  # the motion head off from here (the copy channel, 10-12)
            state["motion_from"] = None
            print(
                f"the motion head dropped at step {state['step']} ({len(dropped)} "
                f"tensors, {gone} parameters' optimizer state)",
                flush=True,
            )
        if args.freeze_whole and saved.get("still_from") is None:  # from here
            state["still_from"] = state["step"]
            print(
                f"{args.freeze_whole:.0%} of the windows still from step {state['step']}",
                flush=True,
            )
        elif not args.freeze_whole:
            state["still_from"] = None
        keep_rows_until(args.out / "metrics.jsonl", state["step"])
        print(
            f"resumed from {resume}: step {state['step']}, epoch {state['epoch']} "
            f"after {state['done']} of its clips",
            flush=True,
        )
        del saved
    elif args.init:  # another run's weights, its anchors among them
        took = warm_start(model, optimizer, args.init, tuple(args.fresh))
        print(f"warm start from {took}", flush=True)
    else:  # each plan's anchor: a way the chunks go (as ev11's)
        sample = np.array(
            [
                (c.track, c.frame(j))
                for c in first_plan[:2000]
                for j in range(args.context - 1, c.length, 10)
            ],
            np.int64,
        )
        starts = sample - [0, window_span(config) - 1]
        sample = sample[train.val_hits(starts, window_extent(config)) == 0]
        anchors = chunk_anchors(
            train,
            sample,
            SimpleNamespace(seed=args.seed, span=1, lead=1, min_context=0),
            config,
        )
        model.plan_anchors.copy_(anchors.to(model.plan_anchors.device))
    loss_args = (
        config.direct,
        0,
        config.totals,
        args.technique_weight,
        args.totals_anchor,
    )
    if device.type == "cuda" and args.graph_loss:
        step_totals = GraphedTotals(*loss_args)
    else:

        def step_totals(outputs, batch):
            return totals_loss(outputs, batch, *loss_args)

    source = clip_source(videos)
    began_run, wall_before, last_saved = time.time(), state["wall_s"], time.time()
    jobs_sha1, counted_h = jobs_digest(train.names), train.counted() / 30 / 3600

    def checkpoint(why: str, clips: int) -> None:
        """resume.pt and resume.json beside it (the user's checkpoint rule)."""
        nonlocal last_saved
        state["wall_s"] = wall_before + time.time() - began_run
        save_resume(
            resume,
            model,
            optimizer,
            state
            | {
                "grads": grads.get_state(),
                "delays": delays.get_state(),
                "stills": stills.get_state(),
                "views": views.get_state(),
                "motion_scale": args.motion_scale,
            }
            | ({"average": average.state()} if average is not None else {}),
        )
        write_resume_info(
            args.out / RESUME_INFO,
            {
                "file": RESUME,
                "why": why,
                "step": state["step"],
                "epoch": state["epoch"],
                "clips_done": state["done"],
                "clips_in_epoch": clips,
                "wall_s": round(state["wall_s"]),
                "dataset": {
                    "tracks": len(train.names),
                    "hours_counted": round(counted_h, 2),
                    "jobs_sha1": jobs_sha1,
                    "caches": args.cache,
                    "corpus_dirs": args.corpus_dir,
                    "train_sessions": args.train_sessions,
                },
                "val_waves": args.val_waves,
                "code": code_commit(),
                "motion_head_from_step": state["motion_from"],
                "still_windows_from_step": state["still_from"],
                "lessons_from_step": state["lessons_from"],
                "args": vars(args),
            },
        )
        last_saved = time.time()

    average = Average(model, args.average, averaged) if args.average else None
    measured: list[tuple[float, float]] = []
    thermometer = Thermometer(args.cool) if args.cool else None
    lesson, since = None, 0
    if args.lessons:
        films = Lessons(
            args.lessons,
            config.context + LESSON_WINDOWS,
            config.pixel_frames,
            PIXEL_SIZE,
            args.seed + state["step"],
            drill=args.hands_weight > 0 and args.hands == "drill",
        )
        hands = None
        if args.hands_weight:  # a drill's hands know no techniques
            hands = loss_args if args.hands == "coach" else (*loss_args[:3], 0.0, 1.0)
        lesson = Lesson(
            films,
            args.lesson_moments,
            args.seed + state["step"],
            hands=hands,
            short=args.short,
        )
        since = state["lessons_from"]
        print(
            f"lessons from {len(films.games)} filmed games"
            + (f", the hands the {args.hands}'s" if hands else ""),
            flush=True,
        )
    sampler = GpuSampler() if args.bench and device.type == "cuda" else None
    log = (args.out / "metrics.jsonl").open("a")
    model.train()
    step = state["step"]
    while state["epoch"] <= args.epochs:
        epoch = state["epoch"]
        plan = first_plan if epoch == 1 else plan_epoch(train, config, args, epoch)
        plan = plan[: min(len(plan) // args.clips, per_epoch) * args.clips]
        reader = iter(
            ClipReader(
                plan[state["done"] :],
                source,
                args.decoders,
                args.ahead,
                PIXEL_SIZE,
                config.pixel_frames,
            )
        )
        began, waited, timed, sums = time.time(), 0.0, 0, None
        while state["done"] < len(plan):
            got_at = time.time()
            parts = [next(reader) for _ in range(args.clips)]
            waited_now = time.time() - got_at
            waited += waited_now
            clips = [clip for clip, _, _ in parts]
            step += 1
            for group in optimizer.param_groups:
                group["lr"] = group["base_lr"] * lr_factor(step - 1, steps, args.warmup)
            got = np.array([g for _, _, g in parts])
            labels = clip_labels(train, clips, got, config, args.window_stride)
            mirrored = None
            if args.mirror:
                mirrored = torch.rand(len(clips), generator=views) < args.mirror
                mirror_labels(labels, mirrored)
            bare = None
            if args.hud_hide:
                bare = torch.rand(len(clips), generator=views) < args.hud_hide
            rgb, idm_in = clip_inputs(
                train,
                clips,
                [f for _, f, _ in parts],
                model,
                device,
                mirrored,
                views if args.tint else None,
                bare,
            )
            grad = grad_frames(rgb.shape[:2], args.grad_share, grads)
            if grad is not None:
                grad = grad.to(device)
            prefix = delay = route = None
            if config.prefix:  # each window's first frames given as done
                delay = sample_delays(
                    len(labels["mask"]), config.prefix, args.prefix_zero, delays
                ).to(device)
                prefix = label_prefix(labels, delay, config.prefix)
                labels["ahead_delay"] = delay[:, None]
            if config.experts:
                route = labels["window_weapon"]
            still = None
            if args.freeze_whole:  # the bot's view once it has stood a while
                still = sample_stills(len(labels["mask"]), args.freeze_whole, stills)
            with torch.autocast(device.type, torch.bfloat16):
                outputs, weapon = forward_clips(
                    model,
                    rgb,
                    idm_in,
                    grad,
                    args.window_stride,
                    prefix,
                    delay,
                    route,
                    still,
                    args.still_grad,
                    args.still_hide,
                    args.still_blind,
                    cut_context(config.context, args.short, stills),
                )
            losses = step_totals(outputs, labels)
            losses["total"] = losses["totals"]
            if weapon is not None:
                losses |= weapon_loss(weapon, labels["clip_weapon"])
                losses["total"] = (
                    losses["total"] + args.weapon_weight * losses["weapon"]
                )
            if config.motion_head:  # the keys each position's frames show
                losses |= motion_loss(
                    outputs["motion"], labels["clip_motion"], labels["clip_motion_ok"]
                )
                losses["total"] = losses["total"] + args.motion_aux * losses["motion"]
            losses["total"].backward()
            row = {}
            if not args.bench and (
                step % CODES_EVERY == 0 or step - since in (1, 50, 200)
            ):
                row = step_codes(model, rgb)
                if model.blank is not None:
                    row |= reader_worth(
                        model,
                        rgb,
                        labels,
                        args.window_stride,
                        lambda o, b: totals_loss(o, b, *loss_args)["totals"],
                    )
            if lesson is not None:  # what the pictures hold, by the game's memory
                before = part_grads(model) if row else {}
                taught = lesson.next(model, device)
                total = args.lesson_weight * sum(taught[k] for k in LESSON_LOSSES)
                if args.hands_weight:
                    total = total + args.hands_weight * taught["hands"]
                total.backward()
                losses |= {f"lesson_{k}": v for k, v in taught.items()}
                now = part_grads(model) if row else {}
                row |= {
                    f"grad_{k}_lesson": float((now[k] - before[k]).norm())
                    for k in before
                }
                del before, now
            if row:
                about = {"step": step, "epoch": epoch, "split": "codes_train"}
                log.write(json.dumps(about | row) + "\n")
                print(
                    f"  codes at step {step}: "
                    + ", ".join(f"{k} {v:.3g}" for k, v in row.items()),
                    flush=True,
                )
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)  # freed before the next frames
            if average is not None:
                average.see()
            if thermometer is not None:
                thermometer.wait()
            state["done"] += args.clips
            state["step"] = step
            timed += 1
            if step % 10 == 0 and (args.out / STOP).exists():  # stop on request
                checkpoint("stopped on request", len(plan))
                (args.out / STOP).unlink(missing_ok=True)
                log.close()
                print(
                    f"stopped on request after step {step} (epoch {epoch}, "
                    f"{state['done']} of {len(plan)} clips); --resume goes on from here",
                    flush=True,
                )
                return
            if args.bench:  # measure only (see --bench)
                if device.type == "cuda":
                    torch.cuda.synchronize()
                spent = time.time() - got_at
                measured.append((spent, spent - waited_now))
                if len(measured) == BENCH_WARMUP and sampler is not None:
                    sampler.start()
                if len(measured) >= args.bench + BENCH_WARMUP:
                    report_bench(
                        measured[BENCH_WARMUP:], sampler, args, per_epoch, device
                    )
                    return
            values = torch.stack([v.detach().float() for v in losses.values()])
            sums = values if sums is None else sums + values
            if step % 50 == 0 or state["done"] >= len(plan):
                took = (time.time() - began) / timed
                row = {
                    "step": step,
                    "epoch": epoch,
                    "split": "train",
                    "lr": optimizer.param_groups[-1]["lr"],
                    "s_per_step": took,
                    "wait_share": waited / max(time.time() - began, 1e-9),
                    "frames_per_s": args.clips * args.clip_frames / took,
                    "gpu_gib": torch.cuda.max_memory_reserved() / GIB
                    if device.type == "cuda"
                    else 0.0,
                } | {f"loss_{k}": v / timed for k, v in zip(losses, sums.tolist())}
                log.write(json.dumps(row) + "\n")
                log.flush()
                print(
                    f"step {step} (epoch {epoch}, {state['done']}/{len(plan)} clips)  "
                    f"loss {row['loss_total']:.3f}  buttons' totals "
                    f"{row['loss_totals_buttons']:.3f}  stick {row['loss_totals_stick']:.3f}  "
                    f"camera {row['loss_totals_camera']:.3f}  scores "
                    f"{row['loss_totals_scores']:.3f}  weapon "
                    f"{row.get('loss_weapon_acc', float('nan')):.2f}  "
                    + (
                        f"motion {row['loss_motion']:.3f}  "
                        if "loss_motion" in row
                        else ""
                    )
                    + (
                        f"lessons {row['loss_lesson_round']:.3f} round, "
                        f"{row['loss_lesson_places']:.3f} places, "
                        f"{row['loss_lesson_spots']:.3f} spots, "
                        f"{row['loss_lesson_now']:.3f} each picture's, "
                        f"{row['loss_lesson_pose']:.3f} pose, "
                        f"{row['loss_lesson_moved']:.3f} steps, "
                        f"{row['loss_lesson_sea']:.3f} into the sea, "
                        f"{row['loss_lesson_shunned']:.3f} by its own map"
                        + (
                            f", {row['loss_lesson_hands']:.3f} the teacher's hands  "
                            if "loss_lesson_hands" in row
                            else "  "
                        )
                        if "loss_lesson_round" in row
                        else ""
                    )
                    + f"{took * 1000:.0f} ms/step ({row['frames_per_s']:.0f} frames/s, "
                    f"waited {row['wait_share']:.0%})  {row['gpu_gib']:.1f} GiB",
                    flush=True,
                )
                began, waited, timed, sums = time.time(), 0.0, 0, None
            hourly = time.time() - last_saved >= args.resume_minutes * 60
            if hourly or (args.resume_every and step % args.resume_every == 0):
                checkpoint("hourly" if hourly else "steps", len(plan))
                began = time.time()
        # the epoch's end: kept (its state first, so that a failed scoring costs
        # no training: a resumed run scores it again), validated and scored, the stop rule
        name = f"epoch{epoch}"
        shown = average.shown if average is not None else contextlib.nullcontext
        with shown():
            save_weights(args.out / f"{name}.pt", model, step, 0.0, args)
        checkpoint("epoch end, before its scoring", len(plan))
        with shown():
            losses, rows = score_epoch(model, name, vdata, sources, vvideos, args)
        for split, metrics in losses.items():
            log.write(
                json.dumps({"step": step, "epoch": epoch, "split": split} | metrics)
                + "\n"
            )
        score = stop_score(rows[name])
        committed = {}  # the committed plans' rows: the switching, the closed loop
        for mode in ("argmax", "closed"):
            row = rows.get(f"{name}:{mode}")
            if row is not None:
                committed[f"{mode}_stop_score"] = stop_score(row)
                for k in ("switch_mean", "switch_share", "switch_index"):
                    committed[f"{mode}_{k}"] = row[k]
        log.write(
            json.dumps(
                {"step": step, "epoch": epoch, "split": "score", "stop_score": score}
                | {k: rows[name][k] for k in STOP_WEIGHTS}
                | committed
                | losses.get("starts", {})
            )
            + "\n"
        )
        log.flush()
        state["scores"][str(epoch)] = score
        best = min(state["scores"], key=lambda k: (state["scores"][k], int(k)))
        improved = best == str(epoch)
        if improved:
            with shown():
                save_weights(
                    args.out / "best.pt", model, step, score, args, epoch=epoch
                )
        state["best"] = int(best)
        print(
            f"  {name}: stop score {score:.4f} (buttons {rows[name]['rt_forward_buttons']:.3f}, "
            f"stick {rows[name]['rt_forward_stick']:.2f}, camera {rows[name]['rt_forward_camera']:.2f}; "
            f"val loss {losses['val_waves']['loss_total']:.4f}"
            + (
                f", motion {losses['val_waves']['loss_motion']:.4f}"
                if "loss_motion" in losses["val_waves"]
                else ""
            )
            + ")"
            + ("  (best)" if improved else f"; best epoch {best}")
            + (
                f"; from a still screen it starts moving {losses['starts']['start_move_still']:.0%} "
                f"(real {losses['starts']['start_move_real']:.0%}) and shooting "
                f"{losses['starts']['start_zr_still']:.0%} (real {losses['starts']['start_zr_real']:.0%}) "
                f"where the player did, moving {losses['starts']['start_stay_still']:.0%} "
                f"(real {losses['starts']['start_stay_real']:.0%}) where he stayed"
                if "starts" in losses
                else ""
            )
            + "".join(
                f"; {mode} {committed[f'{mode}_stop_score']:.4f}, switching "
                f"{committed[f'{mode}_switch_mean']:.3f} ({committed[f'{mode}_switch_share']:.0%} "
                f"over {SWITCH_FROM:g})"
                for mode in ("argmax", "closed")
                if f"{mode}_stop_score" in committed
            ),
            flush=True,
        )
        state["epoch"], state["done"] = epoch + 1, 0
        if epoch - int(best) >= args.patience:
            print(
                f"no new best in {args.patience} epochs; stopping after epoch {epoch}"
            )
            break
        if state["epoch"] <= args.epochs:
            checkpoint("epoch scored", 0)
    log.close()
    resume.unlink(missing_ok=True)
    (args.out / RESUME_INFO).unlink(missing_ok=True)
    print(f"done; best epoch {state['best']} of {len(state['scores'])}; {args.out}")


if __name__ == "__main__":
    main()
