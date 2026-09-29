"""Label a video with a trained IDM, writing predictions in the labels format.

The model sees windows of ``clip_len`` frames. They slide over the whole
video with an overlap (``--stride``, default half a window), and every
frame's probabilities are averaged over the windows covering it, weighted by
how central it sits in each (1 in the middle, about 0 at the edges, where the
model sees context on one side only). The output is one JSON line per
frame, as :mod:`agentzero.data.labels` describes, with each button's
probability under ``button_probs``; open it in the studio's Inkspector next
to the truth, or score it with ``agentzero-eval``.

The input is a recorded session (``--segment`` picks the video, default the
first) or any video file (``--video``, or a file in place of the session),
which needs no controller log, calibration or mask: its frames are taken at
the model's 30 fps from ``--start-s`` to ``--end-s`` (default the whole
file), whatever the file's own frame rate (a 60 fps video gives every other
frame, a 25 fps one repeats some), and frame 0 of the output is the frame
shown at ``--start-s``. Frames are decoded at the model's size (larger
videos are scaled down, smaller ones refused). Models with a turn head
also write the camera turn per frame (``camera_turn``, pixels per frame at
640 x 360). While it runs, ``progress <done>/<total>`` lines (frames) go to
stderr for a UI to follow.

Usage::

    uv run agentzero-predict <session_dir> --checkpoint runs/NAME/best.pt
        [--segment video-01.mkv] [-o FILE.pred.jsonl] [--aim mean|mode|sample]
    uv run agentzero-predict --video FILE [--start-s S] [--end-s E]
        --checkpoint runs/NAME/best.pt [-o FILE.pred.jsonl]

The output defaults to ``out/NAME/<session>.pred.jsonl`` (NAME being the
checkpoint's folder; ``<session>-<segment>`` for sessions with several
segments, the file's name for a video file).
"""

import argparse
import math
import queue
import sys
import threading
from collections.abc import Callable
from pathlib import Path

import numpy as np
import torch
from torchcodec.decoders import AudioDecoder

from agentzero.data.dataset import decodable_frames, open_video, open_video_file
from agentzero.data.labels import write_labels
from agentzero.data.session import load_session
from agentzero.idm.actions import (
    AIMS,
    decode_probabilities,
    prediction_labels,
    probabilities,
)
from agentzero.idm.audio import frame_log_mel
from agentzero.idm.model import IDM, STEM_TIME
from agentzero.idm.train import load_model, yield_to_desktop

BATCH = 4
"""Windows per forward pass."""

FPS = 30.0
"""Frame rate the models are trained at, and plain videos are sampled at."""


def window_starts(frames: int, clip_len: int, stride: int) -> list[int]:
    """First frames of windows of ``clip_len`` frames every ``stride`` frames,
    plus one ending at the last frame, so every frame is covered. A video
    shorter than a window gets a single, shorter window at 0."""
    if frames <= clip_len:
        return [0]
    starts = list(range(0, frames - clip_len + 1, stride))
    if starts[-1] != frames - clip_len:
        starts.append(frames - clip_len)
    return starts


TIME_SLACK_S = 0.001
"""Seconds added to each time a plain video is sampled at. Matroska keeps
timestamps in milliseconds, so frame ``n`` of a 30 fps recording is stamped
up to half a millisecond after ``n / 30`` and is not yet on screen at that
exact time: sampled there, every third frame came out as the one before it
and the next was skipped (a picture that stutters, which made v0's dry run
over a session's video press far more often than the live policy would). A
millisecond later every frame is on screen, and none is skipped for videos
of up to 500 fps; exact timestamps (MP4) give the same frames either way."""


def sample_times(
    begin: float, end: float, start_s: float, end_s: float | None, fps: float = FPS
) -> np.ndarray:
    """Display times (seconds in the file) of the frames a plain video is
    sampled at: every ``1 / fps`` from ``start_s`` after the stream's
    ``begin`` until ``end_s`` after it (default the stream's ``end``), each
    before the stream ends, :data:`TIME_SLACK_S` late."""
    first = begin + start_s
    stop = end if end_s is None else min(end, begin + end_s)
    count = max(0, math.ceil((stop - first - TIME_SLACK_S) * fps - 1e-6))
    return first + TIME_SLACK_S + np.arange(count) / fps


def centre_weights(length: int) -> np.ndarray:
    """float ``[length]``: how much each position of a window counts when
    windows overlap, 1 in the middle falling linearly to about 0 at the
    edges (never 0, so a frame covered by a single edge still gets a value),
    where the model sees the least context on one side."""
    return 1 - np.abs(np.arange(length) - (length - 1) / 2) / (length / 2)


BLOCK = 128
"""Frames whose own tokens go through the frame encoder together."""


def edge_positions(model: IDM) -> tuple[int, int]:
    """``(back, ahead)``: how many positions at the start and at the end of
    a window see past the window's edge. The stem looks
    :data:`~agentzero.idm.model.STEM_TIME` ``// 2`` frames to each side, zeros
    beyond the window, and with frame differences each tap also needs the
    frame before it (the window's first frame has no difference). Every
    other position's token depends on its own frames only, so it is the
    same in every window that holds it."""
    reach = STEM_TIME // 2
    return reach + int(model.config.motion), reach


CHUNK = 64
"""Frames :class:`ReadAhead` decodes at a time."""

READ_AHEAD = 4
"""Chunks :class:`ReadAhead` keeps decoded ahead of use."""


class ReadAhead:
    """``get_frames`` for consecutive ranges, decoded on a thread up to
    :data:`READ_AHEAD` chunks of :data:`CHUNK` frames ahead, so that
    decoding overlaps the model's work (the decoder releases the GIL)."""

    def __init__(
        self,
        get_frames: Callable[[int, int], torch.Tensor],
        frames: int,
        chunk: int = CHUNK,
        ahead: int = READ_AHEAD,
    ):
        self.queue: queue.Queue = queue.Queue(ahead)
        self.position = 0
        self.held: torch.Tensor | None = None

        def decode() -> None:
            try:
                for start in range(0, frames, chunk):
                    self.queue.put(get_frames(start, min(start + chunk, frames)))
            except Exception as error:  # noqa: BLE001 - raised again by the reader
                self.queue.put(error)

        threading.Thread(target=decode, daemon=True).start()

    def __call__(self, start: int, stop: int) -> torch.Tensor:
        if start != self.position:
            raise ValueError(f"asked for frame {start}, next is {self.position}")
        parts, missing = [], stop - start
        while missing > 0:
            if self.held is None or len(self.held) == 0:
                item = self.queue.get()
                if isinstance(item, Exception):
                    raise item
                self.held = item
            parts.append(self.held[:missing])
            self.held = self.held[missing:]
            missing -= len(parts[-1])
        self.position = stop
        return parts[0] if len(parts) == 1 else torch.cat(parts)


class FrameBuffer:
    """The frames of a video that the windows still need, on the model's
    device, each decoded once: ``get_frames`` is called with consecutive
    ranges only (:meth:`need`), and :meth:`drop` forgets the frames no later
    window uses."""

    def __init__(self, get_frames: Callable[[int, int], torch.Tensor], device):
        self.get_frames = get_frames
        self.device = device
        self.start = 0
        self.frames: torch.Tensor | None = None

    @property
    def stop(self) -> int:
        """One past the last frame held."""
        return self.start + (0 if self.frames is None else len(self.frames))

    def need(self, stop: int) -> None:
        """Decode up to frame ``stop`` (exclusive)."""
        if stop > self.stop:
            new = self.get_frames(self.stop, stop).to(self.device, non_blocking=True)
            self.frames = new if self.frames is None else torch.cat([self.frames, new])

    def get(self, start: int, stop: int) -> torch.Tensor:
        """Frames ``[start, stop)``, which must be held."""
        assert self.start <= start and stop <= self.stop
        return self.frames[start - self.start : stop - self.start]

    def drop(self, before: int) -> None:
        """Forget the frames before ``before``."""
        if self.frames is not None and before > self.start:
            self.frames = self.frames[before - self.start :]
            self.start = before


def window_outputs(
    model: IDM,
    get_frames: Callable[[int, int], torch.Tensor],
    starts: list[int],
    length: int,
    batch: int,
    get_mel: Callable[[int, int], torch.Tensor | None] | None = None,
):
    """Each batch of windows run on its own (every frame decoded and encoded
    once per window that holds it): yields ``(starts, probabilities)``."""
    device = next(model.parameters()).device
    for first in range(0, len(starts), batch):
        chosen = starts[first : first + batch]
        clips = torch.stack([get_frames(s, s + length) for s in chosen]).to(device)
        mel = has_audio = None
        if model.config.audio and get_mel is not None:
            mels = [get_mel(s, s + length) for s in chosen]
            if all(m is not None for m in mels):
                mel = torch.stack(mels).to(device)
                has_audio = torch.ones(len(chosen), dtype=torch.bool, device=device)
        with torch.autocast(device.type, torch.bfloat16):
            yield chosen, probabilities(model(clips, mel, has_audio))


def shared_token_outputs(
    model: IDM,
    get_frames: Callable[[int, int], torch.Tensor],
    frames: int,
    starts: list[int],
    length: int,
    batch: int,
    block: int = BLOCK,
    keep: dict | None = None,
):
    """The same windows as :func:`window_outputs`, with each frame decoded
    once and its token computed once.

    A token (the frame encoder's vector plus the cell motion's) depends on
    the frame and its stem's neighbours only, so where a window's edge does
    not reach it (:func:`edge_positions`) it is the same in every window,
    and the frame encoder runs on it once, :data:`BLOCK` frames at a time.
    The few positions at each end of a window that do see the edge (3 at
    the start, 2 at the end) are encoded from the window's own frames, and
    a window's first frame gets no motion, exactly as a window run alone;
    then each window goes through the transformer
    (:meth:`~agentzero.idm.model.IDM.temporal`). With half-window strides
    that is about 60% of the frame encoder's work and half the decoding.
    Yields ``(starts, probabilities)``; at the end, ``keep`` (if given) gets
    the frames' own tokens: ``frame`` ``[F, d_model]``, the frame encoder's
    (valid from frame ``back`` to ``F - ahead``, see :func:`edge_positions`),
    ``flow``, the cell motion's, and ``motion`` ``[F, cells * 2]``, the cell
    motion itself in pixels (both from frame 1), on the model's device.
    """
    device = next(model.parameters()).device
    back, ahead = edge_positions(model)
    reach = STEM_TIME // 2
    buffer = FrameBuffer(ReadAhead(get_frames, frames), device)
    tokens = flows = still = motions = None
    token_stop, flow_stop = back, 1  # tokens held for [back, token_stop)
    for first in range(0, len(starts), batch):
        chosen = starts[first : first + batch]
        stop = chosen[-1] + length
        buffer.need(stop)
        with torch.autocast(device.type, torch.bfloat16):
            while token_stop < stop - ahead:
                end = min(stop - ahead, token_stop + block)
                clip = buffer.get(token_stop - back, end + ahead)[None]
                out = model.encoder(clip, slice(back, back + end - token_stop))[0]
                if tokens is None:
                    tokens = out.new_empty(frames, out.shape[-1])
                tokens[token_stop:end] = out
                token_stop = end
            if model.flow is not None and flow_stop < stop:
                motion = model.flow.motion(buffer.get(flow_stop - 1, stop)[None])
                out = model.flow.mlp(motion[0, 1:] / 5)
                if flows is None:
                    flows = out.new_empty(frames, out.shape[-1])
                    motions = motion.new_zeros(frames, motion.shape[-1])
                    still = model.flow.mlp(motion.new_zeros(1, motion.shape[-1]))
                flows[flow_stop:stop] = out
                motions[flow_stop:stop] = motion[0, 1:]
                flow_stop = stop
            heads = model.encoder(
                torch.stack([buffer.get(s, s + back + reach) for s in chosen]),
                slice(0, back),
            )
            tails = model.encoder(
                torch.stack(
                    [buffer.get(s + length - back - ahead, s + length) for s in chosen]
                ),
                slice(back, back + ahead),
            )
            x = torch.stack(
                [
                    torch.cat(
                        [heads[i], tokens[s + back : s + length - ahead], tails[i]]
                    )
                    for i, s in enumerate(chosen)
                ]
            )
            if model.flow is not None:
                x = x + torch.stack(
                    [torch.cat([still, flows[s + 1 : s + length]]) for s in chosen]
                )
            outputs = model.temporal(x)
        yield chosen, probabilities(outputs)
        later = starts[first + batch] if first + batch < len(starts) else stop
        buffer.drop(min(later, token_stop - back, flow_stop - 1))
    if keep is not None:
        keep |= {"frame": tokens, "flow": flows, "motion": motions}


@torch.no_grad()
def predict_frames(
    model: IDM,
    get_frames: Callable[[int, int], torch.Tensor],
    frames: int,
    stride: int | None = None,
    get_mel: Callable[[int, int], torch.Tensor | None] | None = None,
    batch: int = BATCH,
    progress: Callable[[int, int], None] | None = None,
    reuse: bool = True,
    tokens: dict | None = None,
    aim: str = "mean",
) -> dict[str, np.ndarray]:
    """Predict every frame of a video with sliding windows.

    Each frame's probabilities are the average over the windows covering
    it, weighted by :func:`centre_weights`, then decoded with the model's
    ``button_thresholds`` and ``gyro_bias``. Frames are decoded and encoded
    once however many windows hold them (:func:`shared_token_outputs`),
    except for models with sound, videos shorter than a window and
    ``reuse=False``, which run every window on its own
    (:func:`window_outputs`); both give the same windows' outputs.

    Args:
        model: a trained IDM in eval mode.
        get_frames: ``(start, stop)`` -> uint8 ``[stop - start, 3, H, W]``;
            with ``reuse``, called with consecutive ranges.
        frames: number of frames in the video.
        stride: frames between window starts, default half a window.
        get_mel: ``(start, stop)`` -> the frames' log-mel columns, or None
            without sound; only used by models trained with audio.
        batch: windows per forward pass.
        progress: called after each forward pass with the frames done so
            far and the total.
        reuse: share each frame's token between the windows (see above).
        tokens: filled with the frames' own tokens when they are shared
            (``keep`` of :func:`shared_token_outputs`), left empty otherwise.
        aim: how the gyro and turn bins are read
            (:data:`~agentzero.idm.actions.AIMS`; draws seeded, so a video's
            labels repeat).

    Returns:
        :func:`~agentzero.idm.actions.decode`'s arrays, one row per frame.
    """
    clip_len = model.config.clip_len
    starts = window_starts(frames, clip_len, stride or clip_len // 2)
    length = min(clip_len, frames)
    weights = centre_weights(length)
    sound = model.config.audio and get_mel is not None
    if reuse and not sound and length > sum(edge_positions(model)):
        windows = shared_token_outputs(
            model, get_frames, frames, starts, length, batch, keep=tokens
        )
    else:
        windows = window_outputs(model, get_frames, starts, length, batch, get_mel)
    weight_sum = np.zeros(frames)
    sums = None
    for chosen, probs in windows:
        if sums is None:
            sums = {k: np.zeros((frames, *v.shape[2:])) for k, v in probs.items()}
        for i, start in enumerate(chosen):
            for key, value in probs.items():
                w = weights.reshape(-1, *[1] * (value.ndim - 2))
                sums[key][start : start + length] += w * value[i]
            weight_sum[start : start + length] += weights
        if progress is not None:
            progress(chosen[-1] + length, frames)
    return decode_probabilities(
        {
            k: (v / weight_sum.reshape(-1, *[1] * (v.ndim - 1))).astype(np.float32)
            for k, v in sums.items()
        },
        model.button_thresholds.cpu().numpy(),
        model.gyro_bias.cpu().numpy(),
        model.config.roll,
        aim,
        np.random.default_rng(0),
    )


def file_has_sound(path: Path) -> bool:
    """Whether a video file has a sound track."""
    try:
        AudioDecoder(path)
    except RuntimeError, ValueError:
        return False
    return True


def report_progress(done: int, total: int) -> None:
    """Print ``progress <done>/<total>`` to stderr."""
    print(f"progress {done}/{total}", file=sys.stderr, flush=True)


def main() -> None:
    """Command line entry point."""
    parser = argparse.ArgumentParser(description="Label a video with a trained IDM.")
    parser.add_argument("input", type=Path, nargs="?", help="session folder")
    parser.add_argument("--video", type=Path, help="any video file instead")
    parser.add_argument("--start-s", type=float, default=0.0, help="video file")
    parser.add_argument("--end-s", type=float, help="video file, default its end")
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--segment", help="video file of a session, default the first")
    parser.add_argument(
        "-o", "--output", type=Path, help="default out/<run>/<name>.pred.jsonl"
    )
    parser.add_argument("--stride", type=int, help="default half a window")
    parser.add_argument("--batch", type=int, default=BATCH)
    parser.add_argument(
        "--aim",
        choices=AIMS,
        default="mean",
        help="read the gyro and turn bins by their mean, most likely bin or a draw",
    )
    parser.add_argument(
        "--no-reuse",
        action="store_true",
        help="decode and encode every window on its own (the reference path)",
    )
    args = parser.parse_args()
    video = args.video
    if video is None and args.input is not None and not args.input.is_dir():
        video = args.input
    if video is None and args.input is None:
        parser.error("give a session folder or --video FILE")
    yield_to_desktop()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = load_model(args.checkpoint, device)
    height, width = model.config.height, model.config.width
    if video is None:
        session = load_session(args.input)
        segment = session.segment(args.segment)
        decoder = open_video(segment, height, width, threads=0)
        frames, fps, start_s = decodable_frames(segment), segment.fps, 0.0
        sound = segment.video if segment.has_audio else None
        name = session.name
        if len(session.segments) > 1:
            name += f"-{segment.video.stem}"

        def get_frames(start: int, stop: int) -> torch.Tensor:
            return decoder.get_frames_in_range(start, stop).data

    else:
        decoder = open_video_file(video, height, width, threads=0)
        meta = decoder.metadata
        times = sample_times(
            meta.begin_stream_seconds, meta.end_stream_seconds, args.start_s, args.end_s
        )
        if len(times) == 0:
            parser.error(f"no frames between {args.start_s} and {args.end_s} s")
        frames, fps, start_s = len(times), FPS, float(times[0])
        sound = video if file_has_sound(video) else None
        name = video.stem

        def get_frames(start: int, stop: int) -> torch.Tensor:
            return decoder.get_frames_played_at(times[start:stop].tolist()).data

    get_mel = None
    if model.config.audio and sound is not None:
        audio = AudioDecoder(sound)

        def get_mel(start: int, stop: int) -> torch.Tensor:
            samples = audio.get_samples_played_in_range(
                start_s + start / fps, start_s + stop / fps
            )
            return frame_log_mel(samples.data, samples.sample_rate, stop - start, fps)

    print(f"predicting {frames} frames of {name}", file=sys.stderr, flush=True)
    decoded = predict_frames(
        model,
        get_frames,
        frames,
        args.stride,
        get_mel,
        args.batch,
        report_progress,
        reuse=not args.no_reuse,
        aim=args.aim,
    )
    run = args.checkpoint.resolve().parent.name
    output = args.output or Path("out") / run / f"{name}.pred.jsonl"
    output.parent.mkdir(parents=True, exist_ok=True)
    write_labels(output, prediction_labels(decoded))
    print(output)


if __name__ == "__main__":
    main()
