"""Windows of past frames and the actions that followed them.

A :class:`Track` is a video with an action per frame to learn from: today a
segment of one of the player's job sessions (true controller input), later
also videos of top players labelled by the IDM. Practice-area sessions are
left out (:func:`~agentzero.data.session.practice_sessions`): they tie
actions to the view, which is what the IDM needs, but they are not the game
the policy should play.

An item of :class:`PolicyWindows` starting at frame ``s`` holds

- ``frames``: frames ``s - HISTORY`` to ``s + T - 1`` (the first
  :data:`~agentzero.policy.model.HISTORY` only give the first frames their
  motion; before the segment's start the first frame repeats), and
- the targets of positions ``0 .. T - 1``: the actions of frames ``s +
  lead`` to ``s + lead + T - 1``, the action ``lead`` frames after each
  frame (:mod:`agentzero.policy.actions`).

Since the model is causal, position ``i`` sees frames ``<= s + i`` and is
scored on frame ``s + i + lead``'s action, which no frame it sees shows.
``mask`` is False where that action does not count: no controller report,
a frame the game ignores the controller in (``controllable.json``), or a
position with fewer than ``min_context`` frames of context. ``frame_index``
and ``target_index`` say which frame each position saw last and which
action it is scored on (for tests and evaluation).
"""

from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset
from torchcodec.decoders import VideoDecoder

from agentzero.data.controllable import controllable_mask, read_controllable
from agentzero.data.dataset import HEIGHT, WIDTH, decodable_frames, open_video_file
from agentzero.data.session import Session, read_sessions, skipped_sessions
from agentzero.idm.actions import gyro_bias
from agentzero.idm.split import FrameRange
from agentzero.idm.turn import turn_coef
from agentzero.policy.model import HISTORY


@dataclass
class Track:
    """A video and the action at each of its frames."""

    name: str
    """``<session>/<segment file>``, for logs."""
    video: Path
    """The file decoded (a 360p proxy when there is one)."""
    constant_rate: bool
    """Whether the video can be seeked without scanning it."""
    mask: np.ndarray
    """bool ``[F]``: frames whose action counts (reported and controllable)."""
    buttons: np.ndarray
    """bool ``[F, 22]``."""
    sticks: np.ndarray
    """float32 ``[F, 4]`` raw."""
    gyro: np.ndarray
    """float32 ``[F, 3]`` degrees per frame, the controller's rest bias
    removed."""
    bias: np.ndarray
    """float32 ``[3]``: the removed bias."""
    turn_coef: np.ndarray
    """float32 ``[3]``: the session's camera turn fit, NaN without one."""
    ranges: list[tuple[int, int]]
    """Frame ranges ``[start, stop)`` windows (frames and targets) must stay
    inside."""

    def __len__(self) -> int:
        return len(self.mask)


def session_tracks(
    sessions: Sequence[Session],
    ranges: Sequence[FrameRange] | None = None,
    include_practice: bool = False,
) -> list[Track]:
    """One track per segment of the sessions, practice sessions left out.

    Args:
        sessions: loaded sessions.
        ranges: frame ranges of a split part; segments without one are
            left out. None uses every segment whole.
        include_practice: keep practice-area sessions (not for a policy).
    """
    controllable = read_controllable()
    entries = read_sessions()
    # The bot's own runs never; practice sessions unless asked
    left_out = skipped_sessions(entries, include_practice)
    tracks = []
    for session in sessions:
        if session.name in left_out:
            continue
        coef = turn_coef(session.name, entries)
        for segment in session.segments:
            frames = decodable_frames(segment)
            actions = segment.actions
            if ranges is None:
                chosen = [(0, frames)]
            else:
                chosen = [
                    (r.start, min(r.stop, frames))
                    for r in ranges
                    if (r.session, r.segment) == (session.name, segment.video.name)
                ]
            if not chosen:
                continue
            mask = actions.mask[:frames] & controllable_mask(
                session.name, segment.video.name, frames, controllable
            )
            bias = gyro_bias(actions.gyro, actions.mask)
            tracks.append(
                Track(
                    name=f"{session.name}/{segment.video.name}",
                    video=segment.video,
                    constant_rate=segment.constant_rate,
                    mask=mask,
                    buttons=actions.buttons[:frames],
                    sticks=actions.sticks[:frames],
                    gyro=actions.gyro[:frames] - bias,
                    bias=bias,
                    turn_coef=np.full(3, np.nan, np.float32) if coef is None else coef,
                    ranges=chosen,
                )
            )
    return tracks


def window_starts(
    ranges: Sequence[tuple[int, int]], length: int, lead: int, stride: int
) -> list[int]:
    """First frames of windows of ``length`` frames whose targets, ``lead``
    frames later, also stay inside one of ``ranges``."""
    return [
        start
        for first, stop in ranges
        for start in range(first, stop - length - lead + 1, stride)
    ]


class PolicyWindows(Dataset):
    """Windows of past frames with the actions ``lead`` frames later (see
    the module docs for an item's keys)."""

    def __init__(
        self,
        tracks: Sequence[Track],
        length: int,
        lead: int,
        stride: int = 1,
        min_context: int = 0,
        height: int = HEIGHT,
        width: int = WIDTH,
    ):
        """
        Args:
            tracks: the videos and their actions.
            length: frames per window (the model's context at most).
            lead: frames between each frame and its target action (>= 1).
            stride: frames between consecutive windows' starts.
            min_context: positions that have seen fewer frames of the window
                than this are not scored (the live policy always has a full
                context).
            height: frame height (larger videos are scaled down).
            width: frame width.
        """
        if lead < 1:
            raise ValueError("lead must be at least 1: the frames would show it")
        self.tracks = list(tracks)
        self.length = length
        self.lead = lead
        self.min_context = min_context
        self.height = height
        self.width = width
        self.windows = [
            (k, start)
            for k, track in enumerate(self.tracks)
            for start in window_starts(track.ranges, length, lead, stride)
        ]
        self._decoders: dict[int, VideoDecoder] = {}

    def __len__(self) -> int:
        return len(self.windows)

    def track_indices(self) -> list[int]:
        """Indices of the tracks windows come from."""
        return sorted({k for k, _ in self.windows})

    def __getitem__(self, index: int) -> dict[str, torch.Tensor]:
        k, start = self.windows[index]
        track = self.tracks[k]
        if k not in self._decoders:
            self._decoders[k] = open_video_file(
                track.video, self.height, self.width, constant_rate=track.constant_rate
            )
        first = max(0, start - HISTORY)
        frames = self._decoders[k].get_frames_in_range(first, start + self.length).data
        if start - first < HISTORY:  # the segment's start: its first frame repeats
            pad = frames[:1].expand(HISTORY - (start - first), *frames.shape[1:])
            frames = torch.cat([pad, frames])
        target = np.arange(start, start + self.length) + self.lead
        mask = track.mask[target].copy()
        # Position i has seen i + 1 frames of the window
        mask[: max(0, self.min_context - 1)] = False
        return {
            "frames": frames,
            "mask": torch.from_numpy(mask),
            "buttons": torch.from_numpy(track.buttons[target]),
            "sticks": torch.from_numpy(track.sticks[target]),
            "gyro": torch.from_numpy(track.gyro[target]),
            "turn_coef": torch.from_numpy(track.turn_coef),
            "frame_index": torch.arange(start, start + self.length),
            "target_index": torch.from_numpy(target),
        }


def button_rates(tracks: Sequence[Track]) -> torch.Tensor:
    """float ``[22]``: the fraction of counted frames in the tracks' ranges
    where each button is pressed."""
    pressed, frames = 0.0, 0
    for track in tracks:
        for start, stop in track.ranges:
            mask = track.mask[start:stop]
            pressed = pressed + track.buttons[start:stop][mask].sum(0)
            frames += int(mask.sum())
    return torch.as_tensor(pressed / max(frames, 1), dtype=torch.float32)


def action_prior(tracks: Sequence[Track]) -> dict[str, np.ndarray]:
    """The tracks' typical action, for the evaluation's references: each
    button's pressed fraction ``rates`` ``[22]`` (:func:`button_rates`) and
    the median ``sticks`` ``[4]`` and ``gyro`` ``[3]`` over the counted
    frames of their ranges."""
    sticks, gyro = [], []
    for track in tracks:
        for start, stop in track.ranges:
            mask = track.mask[start:stop]
            sticks.append(track.sticks[start:stop][mask])
            gyro.append(track.gyro[start:stop][mask])
    return {
        "rates": button_rates(tracks).numpy(),
        "sticks": np.median(np.concatenate(sticks), 0).astype(np.float32),
        "gyro": np.median(np.concatenate(gyro), 0).astype(np.float32),
    }
