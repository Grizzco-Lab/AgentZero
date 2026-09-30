"""Decoding segments and clips of consecutive frames with their actions.

Every clip start in every segment is one item, so shuffling the
:class:`~torch.utils.data.DataLoader` samples clips uniformly across
sessions; a :class:`~torch.utils.data.RandomSampler` with ``num_samples``
gives shorter epochs.
"""

import os
import select
import threading
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset
from torchcodec.decoders import AudioDecoder, VideoDecoder
from torchcodec.transforms import Resize

from agentzero.data.session import Segment, Session

HEIGHT = 360
"""Default frame height: 360p keeps Splatoon's small, distant targets."""

WIDTH = 640
"""Default frame width (16:9 at :data:`HEIGHT`)."""


def decodable_frames(segment: Segment) -> int:
    """How many of ``segment``'s frames the decoder can deliver.

    Constant-rate videos are opened with approximate seeking, which reads only
    the header and estimates the frame count from the container's duration;
    that estimate can be one short of the real count, and the last frame is
    then out of reach (by index or by time). Losing it is harmless, as long as
    no clip asks for it.
    """
    if not segment.constant_rate:
        return len(segment)
    estimate = VideoDecoder(segment.video, seek_mode="approximate").metadata.num_frames
    return min(len(segment), estimate or len(segment))


def open_video(
    segment: Segment,
    height: int = HEIGHT,
    width: int = WIDTH,
    dimension_order: str = "NCHW",
    threads: int = 1,
) -> VideoDecoder:
    """Open a segment's video, decoding frames at ``height`` x ``width``
    (see :func:`open_video_file`)."""
    return open_video_file(
        segment.video, height, width, dimension_order, segment.constant_rate, threads
    )


def open_video_file(
    path: str | Path,
    height: int = HEIGHT,
    width: int = WIDTH,
    dimension_order: str = "NCHW",
    constant_rate: bool = False,
    threads: int = 1,
) -> VideoDecoder:
    """Open a video file, decoding frames at ``height`` x ``width``.

    A video of exactly that size is decoded as is; a larger one is scaled
    down while decoding.

    Args:
        path: the video file.
        height: frame height.
        width: frame width.
        dimension_order: ``NCHW`` or ``NHWC``.
        constant_rate: whether frame ``n`` is at ``n / fps``, so the file
            can be seeked without scanning it first.
        threads: FFmpeg's decoding threads: 1 where several decoders run
            side by side (training's workers), 0 for as many as FFmpeg
            likes, when one decoder feeds the model (prediction).

    Raises:
        ValueError: if the video is smaller than the requested size, since
            upscaling would only invent detail.
    """
    source = VideoDecoder(path, seek_mode="approximate").metadata
    if source.height < height or source.width < width:
        raise ValueError(
            f"{path} is {source.width}x{source.height}, smaller than "
            f"the requested {width}x{height}; refusing to upscale"
        )
    same = (source.height, source.width) == (height, width)
    return VideoDecoder(
        path,
        dimension_order=dimension_order,
        seek_mode="approximate" if constant_rate else "exact",
        transforms=None if same else [Resize((height, width))],
        num_ffmpeg_threads=threads,
    )


def load_audio(
    segment: Segment, start_s: float = 0.0, stop_s: float | None = None
) -> tuple[torch.Tensor, int] | None:
    """Decode a segment's sound between two file times in seconds.

    Returns:
        The float waveform ``[channels, samples]`` and its sample rate, or
        None when the segment has no sound.
    """
    if not segment.has_audio:
        return None
    samples = AudioDecoder(segment.video).get_samples_played_in_range(start_s, stop_s)
    return samples.data, samples.sample_rate


def exit_with(parent: int, worker_id: int) -> None:
    """``worker_init_fn`` for DataLoaders, given the training process's pid
    with :func:`functools.partial`: the worker ends as soon as ``parent``
    does, however it ends. From Python 3.14 workers are forked by a
    forkserver that outlives a killed trainer, so PyTorch's own check on a
    worker's parent never fires, and the workers would linger with their
    memory. (On Windows, without ``os.pidfd_open``, the workers are spawned
    children of the trainer, and PyTorch's check does fire.)"""
    if not hasattr(os, "pidfd_open"):
        return
    watched = os.pidfd_open(parent)

    def wait() -> None:
        select.select([watched], [], [])
        os._exit(0)

    threading.Thread(target=wait, daemon=True).start()


class ClipDataset(Dataset):
    """Clips of ``clip_len`` consecutive frames from the sessions' segments.

    Each item is a dict of tensors: ``frames`` uint8 ``[T, 3, H, W]`` plus
    every :class:`~agentzero.data.session.FrameActions` array for the same
    frames (``mask``, ``buttons``, ``sticks``, ``gyro``, ...), ``T`` first.
    With ``with_audio``, ``audio`` holds the float sound ``[channels,
    samples]`` over the clip's frames, zero-padded to ``T / fps`` seconds, or
    None when the segment has no sound (the default collate cannot batch
    None, so mix only sessions recorded with sound). ``sensitivity`` is the
    game's ``[motion, stick]`` sensitivity, NaN when the session predates
    ``game_settings``.
    """

    def __init__(
        self,
        sessions: Sequence[Session],
        clip_len: int = 64,
        height: int = HEIGHT,
        width: int = WIDTH,
        stride: int = 1,
        with_audio: bool = False,
    ):
        """
        Args:
            sessions: loaded sessions; their offsets set the alignment.
            clip_len: frames per clip.
            height: frame height; larger videos are scaled down and smaller
                ones rejected (see :func:`open_video`).
            width: frame width.
            stride: frames between the starts of consecutive clips.
            with_audio: also return the sound over each clip.
        """
        self.segments = [seg for session in sessions for seg in session.segments]
        self._sensitivity = [
            torch.tensor(
                [settings.motion_sensitivity, settings.stick_sensitivity]
                if (settings := session.game_settings) is not None
                else [torch.nan, torch.nan]
            )
            for session in sessions
            for _ in session.segments
        ]
        self.clip_len = clip_len
        self.height = height
        self.width = width
        self.stride = stride
        self.with_audio = with_audio
        # Clips stop at the last frame the decoder can deliver
        counts = [
            max(0, (decodable_frames(seg) - clip_len) // stride + 1)
            for seg in self.segments
        ]
        self._first_item = np.cumsum([0, *counts])
        # Opened lazily so each DataLoader worker has its own decoders
        self._decoders: dict[int, VideoDecoder] = {}
        self._audio_decoders: dict[int, AudioDecoder] = {}

    def __len__(self) -> int:
        return int(self._first_item[-1])

    def locate(self, index: int) -> tuple[int, int]:
        """Map an item index to its segment index and first frame."""
        k = int(np.searchsorted(self._first_item, index, "right")) - 1
        return k, (index - int(self._first_item[k])) * self.stride

    def item_index(self, segment: int, start: int) -> int:
        """The item index of the clip starting at frame ``start`` of segment
        ``segment`` (the inverse of :meth:`locate`); ``start`` must be a
        multiple of the stride."""
        if start % self.stride:
            raise ValueError(f"start {start} is not a multiple of {self.stride}")
        return int(self._first_item[segment]) + start // self.stride

    def __getitem__(self, index: int) -> dict[str, torch.Tensor]:
        if not 0 <= index < len(self):
            raise IndexError(index)
        k, start = self.locate(index)
        segment = self.segments[k]
        if k not in self._decoders:
            self._decoders[k] = open_video(segment, self.height, self.width)
        stop = start + self.clip_len
        frames = self._decoders[k].get_frames_in_range(start, stop).data
        actions = segment.actions.window(start, stop)
        item = {"frames": frames, "sensitivity": self._sensitivity[k]} | {
            name: torch.from_numpy(array) for name, array in actions.items()
        }
        if self.with_audio:
            item["audio"] = self._audio(k, start, stop)
        return item

    def _audio(self, k: int, start: int, stop: int) -> torch.Tensor | None:
        """Sound over frames ``[start, stop)`` of segment ``k``, zero-padded."""
        segment = self.segments[k]
        if not segment.has_audio:
            return None
        if k not in self._audio_decoders:
            self._audio_decoders[k] = AudioDecoder(segment.video)
        decoder = self._audio_decoders[k]
        samples = decoder.get_samples_played_in_range(
            start / segment.fps, stop / segment.fps
        )
        length = round((stop - start) / segment.fps * samples.sample_rate)
        audio = samples.data[:, :length]
        return torch.nn.functional.pad(audio, (0, length - audio.shape[1]))
