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
        [--segment video-01.mkv] [-o FILE.pred.jsonl]
    uv run agentzero-predict --video FILE [--start-s S] [--end-s E]
        --checkpoint runs/NAME/best.pt [-o FILE.pred.jsonl]

The output defaults to ``out/NAME/<session>.pred.jsonl`` (NAME being the
checkpoint's folder; ``<session>-<segment>`` for sessions with several
segments, the file's name for a video file).
"""

import argparse
import math
import sys
from collections.abc import Callable
from pathlib import Path

import numpy as np
import torch
from torchcodec.decoders import AudioDecoder

from agentzero.data.dataset import decodable_frames, open_video, open_video_file
from agentzero.data.labels import write_labels
from agentzero.data.session import load_session
from agentzero.idm.actions import (
    decode_probabilities,
    prediction_labels,
    probabilities,
)
from agentzero.idm.audio import frame_log_mel
from agentzero.idm.model import IDM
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


def sample_times(
    begin: float, end: float, start_s: float, end_s: float | None, fps: float = FPS
) -> np.ndarray:
    """Display times (seconds in the file) of the frames a plain video is
    sampled at: every ``1 / fps`` from ``start_s`` after the stream's
    ``begin`` until ``end_s`` after it (default the stream's ``end``), each
    before the stream ends."""
    first = begin + start_s
    stop = end if end_s is None else min(end, begin + end_s)
    count = max(0, math.ceil((stop - first) * fps - 1e-6))
    return first + np.arange(count) / fps


def centre_weights(length: int) -> np.ndarray:
    """float ``[length]``: how much each position of a window counts when
    windows overlap, 1 in the middle falling linearly to about 0 at the
    edges (never 0, so a frame covered by a single edge still gets a value),
    where the model sees the least context on one side."""
    return 1 - np.abs(np.arange(length) - (length - 1) / 2) / (length / 2)


@torch.no_grad()
def predict_frames(
    model: IDM,
    get_frames: Callable[[int, int], torch.Tensor],
    frames: int,
    stride: int | None = None,
    get_mel: Callable[[int, int], torch.Tensor | None] | None = None,
    batch: int = BATCH,
    progress: Callable[[int, int], None] | None = None,
) -> dict[str, np.ndarray]:
    """Predict every frame of a video with sliding windows.

    Each frame's probabilities are the average over the windows covering
    it, weighted by :func:`centre_weights`, then decoded with the model's
    ``button_thresholds`` and ``gyro_bias``.

    Args:
        model: a trained IDM in eval mode.
        get_frames: ``(start, stop)`` -> uint8 ``[stop - start, 3, H, W]``.
        frames: number of frames in the video.
        stride: frames between window starts, default half a window.
        get_mel: ``(start, stop)`` -> the frames' log-mel columns, or None
            without sound; only used by models trained with audio.
        batch: windows per forward pass.
        progress: called after each forward pass with the frames done so
            far and the total.

    Returns:
        :func:`~agentzero.idm.actions.decode`'s arrays, one row per frame.
    """
    device = next(model.parameters()).device
    clip_len = model.config.clip_len
    starts = window_starts(frames, clip_len, stride or clip_len // 2)
    length = min(clip_len, frames)
    weights = centre_weights(length)
    weight_sum = np.zeros(frames)
    sums = None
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
            probs = probabilities(model(clips, mel, has_audio))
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
        decoder = open_video(segment, height, width)
        frames, fps, start_s = decodable_frames(segment), segment.fps, 0.0
        sound = segment.video if segment.has_audio else None
        name = session.name
        if len(session.segments) > 1:
            name += f"-{segment.video.stem}"

        def get_frames(start: int, stop: int) -> torch.Tensor:
            return decoder.get_frames_in_range(start, stop).data

    else:
        decoder = open_video_file(video, height, width)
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
        model, get_frames, frames, args.stride, get_mel, args.batch, report_progress
    )
    run = args.checkpoint.resolve().parent.name
    output = args.output or Path("out") / run / f"{name}.pred.jsonl"
    output.parent.mkdir(parents=True, exist_ok=True)
    write_labels(output, prediction_labels(decoded))
    print(output)


if __name__ == "__main__":
    main()
