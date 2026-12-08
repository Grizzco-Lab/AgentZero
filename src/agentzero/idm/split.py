"""Partition the recorded sessions into train, validation and test ranges.

A split is a list of frame ranges ``(session, segment, start, stop)``;
``splits.json`` holds one list per part::

    {"mode": "time", "root": "/.../Dataset", "clip_len": 64,
     "train": [{"session": "2026-09-25_11-26-22", "segment": "video-01.mkv",
                "start": 0, "stop": 10841}, ...],
     "val": [...], "test": [...]}

Two modes:

- ``session`` (the principled one, once there are enough sessions): whole
  sessions go to one part. Validation then measures what matters, how well
  the model labels a recording it has never seen (another day, another
  weapon, another stage). With today's six sessions, two of which hold 85%
  of the frames, any choice leaves either too little to train on or too
  little to validate on.
- ``time`` (the practical default for today's small data): every segment is
  cut in time, its last :data:`VAL_FRACTION` goes to validation (and,
  optionally, a :data:`TEST_FRACTION` block after it to test). Validation
  then sees the same sessions (same stage, weapon, lighting) at another
  moment, so it is optimistic about new recordings.

**Leakage.** Training and prediction look at windows of ``clip_len`` frames.
A training window ending just before a validation block would overlap frames
right next to it, and neighbouring frames look almost the same; in the other
direction, a window predicting the block's first frames sees frames of the
training block. So the ``time`` mode leaves a gap of ``clip_len`` frames
between parts that nobody uses: no window of one part can touch another.

Usage::

    uv run agentzero-split ROOT [-o splits.json] [--mode time|session]
        [--val-fraction 0.15] [--test-fraction 0] [--val SESSION ...]
        [--test SESSION ...]
"""

import argparse
import json
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path

from agentzero.data.dataset import decodable_frames
from agentzero.data.session import (
    find_sessions,
    idle_controller_sessions,
    load_session,
)
from agentzero.idm.model import CLIP_LEN

VAL_FRACTION = 0.15
"""Share of each segment (``time`` mode) or of all frames (``session`` mode,
when no validation sessions are named) that goes to validation."""

TEST_FRACTION = 0.0
"""Share that goes to the test block; none by default, since with this little
data every frame is better spent on training or validation."""

PARTS = ("train", "val", "test")
"""The parts of a split, in time order within a segment."""


@dataclass(frozen=True)
class FrameRange:
    """Frames ``[start, stop)`` of one segment of a session."""

    session: str
    """Session folder name."""
    segment: str
    """Video file name of the segment."""
    start: int
    stop: int

    def __len__(self) -> int:
        return self.stop - self.start


def time_split(
    segments: list[tuple[str, str, int]],
    clip_len: int = CLIP_LEN,
    val_fraction: float = VAL_FRACTION,
    test_fraction: float = TEST_FRACTION,
) -> dict[str, list[FrameRange]]:
    """Cut every segment in time: train, gap, val, gap, test.

    The validation and test blocks come last, each of ``fraction`` of the
    segment's frames but at least ``clip_len`` (so that one window fits), and
    each is preceded by a gap of ``clip_len`` unused frames (see the module
    docs on leakage). A segment too short for that goes to training whole.

    Args:
        segments: ``(session, segment, frames)`` for each segment.
        clip_len: frames per window, also the gap between parts.
        val_fraction: share of each segment for validation.
        test_fraction: share of each segment for testing (0 for none).
    """
    split = {part: [] for part in PARTS}
    for session, segment, frames in segments:
        blocks = {}
        stop = frames
        for part, fraction in (("test", test_fraction), ("val", val_fraction)):
            if fraction > 0:
                size = max(clip_len, round(frames * fraction))
                blocks[part] = (stop - size, stop)
                stop -= size + clip_len
        if stop < clip_len:  # too short to split: all for training
            blocks, stop = {}, frames
        blocks["train"] = (0, stop)
        for part, (start, end) in blocks.items():
            split[part].append(FrameRange(session, segment, start, end))
    return split


def session_split(
    segments: list[tuple[str, str, int]],
    val: list[str] | None = None,
    test: list[str] | None = None,
    val_fraction: float = VAL_FRACTION,
) -> dict[str, list[FrameRange]]:
    """Give whole sessions to one part each.

    Args:
        segments: ``(session, segment, frames)`` for each segment.
        val: sessions for validation; by default the latest sessions (in
            name order, i.e. start time), until they hold at least
            ``val_fraction`` of all frames.
        test: sessions for testing (none by default).
        val_fraction: share of frames for validation when ``val`` is None.
    """
    test = list(test or [])
    names = sorted({session for session, _, _ in segments})
    if val is None:
        frames = {name: 0 for name in names}
        for session, _, count in segments:
            frames[session] += count
        total = sum(frames.values())
        val = []
        for name in reversed(names):
            if sum(frames[n] for n in val) >= val_fraction * total:
                break
            if name not in test:
                val.append(name)
    unknown = (set(val) | set(test)) - set(names)
    if unknown:
        raise ValueError(f"no such sessions: {sorted(unknown)}")
    split = {part: [] for part in PARTS}
    for session, segment, count in segments:
        part = "val" if session in val else "test" if session in test else "train"
        split[part].append(FrameRange(session, segment, 0, count))
    return split


def write_splits(
    path: str | Path,
    split: dict[str, list[FrameRange]],
    root: str | Path,
    mode: str,
    clip_len: int,
    version: int | None = None,
) -> None:
    """Write a split to ``splits.json``, with its ``version`` and the date
    when ``agentzero-refresh`` numbers it (see :mod:`agentzero.refresh`)."""
    data = {"mode": mode, "root": str(root), "clip_len": clip_len}
    if version is not None:
        data |= {
            "version": version,
            "updated": datetime.now().astimezone().date().isoformat(),
        }
    data |= {part: [asdict(r) for r in ranges] for part, ranges in split.items()}
    Path(path).write_text(json.dumps(data, indent=2) + "\n")


def read_splits(path: str | Path) -> dict:
    """Read ``splits.json``: its ``mode``, ``root`` and ``clip_len``, and each
    part as a list of :class:`FrameRange`."""
    data = json.loads(Path(path).read_text())
    for part in PARTS:
        data[part] = [FrameRange(**r) for r in data.get(part, [])]
    return data


def main() -> None:
    """Command line entry point."""
    parser = argparse.ArgumentParser(
        description="Partition sessions into train/val/test frame ranges."
    )
    parser.add_argument("root", type=Path, help="folder of session folders")
    parser.add_argument("-o", "--output", type=Path, default=Path("splits.json"))
    parser.add_argument("--mode", choices=("time", "session"), default="time")
    parser.add_argument("--clip-len", type=int, default=CLIP_LEN)
    parser.add_argument("--val-fraction", type=float, default=VAL_FRACTION)
    parser.add_argument(
        "--test-fraction", type=float, default=TEST_FRACTION, help="time mode"
    )
    parser.add_argument("--val", nargs="+", help="session mode: validation sessions")
    parser.add_argument("--test", nargs="+", help="session mode: test sessions")
    args = parser.parse_args()

    # The policy's own recorded runs are not the player's game (the studio's
    # ``bot`` record in session.json, read from the file: the session
    # gameplay_data reads has no ``bot``, and sessions.json tags only the
    # runs refresh has seen), and a controller that lay idle while the
    # player used another one has no actions for the video
    idle = idle_controller_sessions()
    segments = []
    for path in find_sessions(args.root):
        info = json.loads((path / "session.json").read_text())
        emulator = (info.get("video", {}).get("input") or "").startswith("frames:")
        if info.get("bot") or emulator or path.name in idle:
            continue
        session = load_session(path)
        for segment in session.segments:
            segments.append((path.name, segment.video.name, decodable_frames(segment)))
    if args.mode == "time":
        split = time_split(
            segments, args.clip_len, args.val_fraction, args.test_fraction
        )
    else:
        split = session_split(segments, args.val, args.test, args.val_fraction)
    write_splits(args.output, split, args.root.resolve(), args.mode, args.clip_len)
    for part in PARTS:
        frames = sum(len(r) for r in split[part])
        print(f"{part:5} {frames:6} frames ({frames / 30 / 60:4.1f} min at 30 fps)")
        for r in split[part]:
            print(f"      {r.session} {r.segment} [{r.start}, {r.stop})")
    print(args.output)


if __name__ == "__main__":
    main()
