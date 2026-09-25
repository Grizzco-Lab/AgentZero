"""Decoding segments and clips of consecutive frames with their actions.

Every clip start in every segment is one item, so shuffling the
:class:`~torch.utils.data.DataLoader` samples clips uniformly across
sessions; a :class:`~torch.utils.data.RandomSampler` with ``num_samples``
gives shorter epochs.
"""

from collections.abc import Sequence

import numpy as np
import torch
from torch.utils.data import Dataset
from torchcodec.decoders import AudioDecoder, VideoDecoder
from torchcodec.transforms import Resize

from agentzero.data.session import Segment, Session


def open_video(
    segment: Segment,
    height: int,
    width: int | None = None,
    dimension_order: str = "NCHW",
) -> VideoDecoder:
    """Open a segment's video, decoding frames resized to ``height`` pixels.

    ``width`` defaults to keeping the video's aspect ratio (rounded to even).
    """
    if width is None:
        probe = VideoDecoder(segment.video, seek_mode="approximate").metadata
        width = 2 * round(height * probe.width / probe.height / 2)
    return VideoDecoder(
        segment.video,
        dimension_order=dimension_order,
        transforms=[Resize((height, width))],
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


class ClipDataset(Dataset):
    """Clips of ``clip_len`` consecutive frames from the sessions' segments.

    Each item is a dict of tensors: ``frames`` uint8 ``[T, 3, H, W]`` plus
    every :class:`~agentzero.data.session.FrameActions` array for the same
    frames (``mask``, ``buttons``, ``sticks``, ``gyro``, ...), ``T`` first.
    With ``with_audio``, ``audio`` holds the float sound ``[channels,
    samples]`` over the clip's frames, zero-padded to ``T / fps`` seconds, or
    None when the segment has no sound (the default collate cannot batch
    None, so mix only sessions recorded with sound).
    """

    def __init__(
        self,
        sessions: Sequence[Session],
        clip_len: int = 64,
        height: int = 144,
        width: int | None = None,
        stride: int = 1,
        with_audio: bool = False,
    ):
        """
        Args:
            sessions: loaded sessions; their offsets set the alignment.
            clip_len: frames per clip.
            height: frame height after resizing.
            width: frame width; defaults to the video's aspect ratio
                (16:9, so 256 for a height of 144).
            stride: frames between the starts of consecutive clips.
            with_audio: also return the sound over each clip.
        """
        self.segments = [seg for session in sessions for seg in session.segments]
        self.clip_len = clip_len
        self.height = height
        self.width = width
        self.stride = stride
        self.with_audio = with_audio
        counts = [max(0, (len(seg) - clip_len) // stride + 1) for seg in self.segments]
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
        item = {"frames": frames} | {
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
