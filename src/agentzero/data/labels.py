"""Per-frame controller labels as JSON lines.

The ground truth exported from a session and an IDM's predictions share this
format, so the two compare line by line. Each line is one video frame of a
segment::

    {"frame": 12, "valid": true, "buttons": ["zr", "y"],
     "left_stick": [2048.0, 2101.5], "right_stick": [1990.0, 2048.0],
     "gyro_deg": [0.01, -0.35, 0.2]}

``buttons`` are the buttons pressed during the frame (procon-rs names, see
:data:`~agentzero.data.controller.BUTTON_NAMES`), sticks are raw 12-bit
``[x, y]`` (center about 2048), ``gyro_deg`` is the rotation over the frame
in degrees and ``valid`` is False for frames without controller reports.
Other keys, such as confidences, may be added and are kept when read; only
``frame`` is required. The format is defined, written and read by the
``gameplay_data`` crate.

Export a segment's ground truth with::

    uv run agentzero-labels <session_dir> [--segment video-01.mkv] [-o out.jsonl]
"""

import argparse
import json
from pathlib import Path

import gameplay_data
import numpy as np

from agentzero.data.session import FrameActions, load_session


def frame_labels(
    actions: FrameActions, start: int = 0, stop: int | None = None
) -> list[dict]:
    """Turn a segment's per-frame table into one label per frame, for frames
    ``[start, stop)`` (default all)."""
    frames = slice(start, stop)
    return json.loads(
        gameplay_data.frame_labels(
            np.ascontiguousarray(actions.mask[frames]),
            np.ascontiguousarray(actions.buttons[frames]),
            np.ascontiguousarray(actions.sticks[frames]),
            np.ascontiguousarray(actions.gyro[frames]),
            start,
        )
    )


def write_labels(path: str | Path, labels: list[dict]) -> None:
    """Write labels to ``path``, one JSON object per line."""
    gameplay_data.write_labels(Path(path), json.dumps(labels))


def read_labels(path: str | Path) -> dict[int, dict]:
    """Read a labels file into a dict from frame number to label."""
    return {
        label["frame"]: label
        for label in json.loads(gameplay_data.read_labels(Path(path)))
    }


def main() -> None:
    """Command line entry point: export a segment's ground truth."""
    parser = argparse.ArgumentParser(description="Export a segment's true labels.")
    parser.add_argument("session", type=Path, help="session folder")
    parser.add_argument("--segment", help="video file, default the first one")
    parser.add_argument(
        "-o", "--output", type=Path, help="default out/<session>-<segment>.jsonl"
    )
    parser.add_argument("--controller-shift-ms", type=float, default=0.0)
    parser.add_argument(
        "--video-delay-ms", type=float, help="default: the calibrated delay, or 0"
    )
    args = parser.parse_args()

    session = load_session(args.session, args.controller_shift_ms, args.video_delay_ms)
    segment = session.segment(args.segment)
    output = args.output or Path("out") / f"{session.name}-{segment.video.stem}.jsonl"
    output.parent.mkdir(parents=True, exist_ok=True)
    write_labels(output, frame_labels(segment.actions))
    print(output)


if __name__ == "__main__":
    main()
