"""Sessions recorded by the procon-rs studio, aligned into per-frame actions.

A session folder holds ``session.json``, ``controller.bin`` and one video
file per segment (pausing a recording starts a new segment). Frame ``n`` of
a segment is shown at ``start_unix_ms + pts_n`` on the host clock, where
``pts_n`` is its presentation time in the file. Current recordings have a
constant frame rate, so ``pts_n = n * 1000 / fps`` (up to the container's
1 ms rounding); older ones (no ``fps`` in ``session.json``) have gaps.
With "Record sound" on, a segment's file also has an Opus audio track that
starts with the first frame, so audio time ``t`` lines up with video time
``t``.

Two offsets, to be calibrated, map both streams onto the time the player saw
the frame and pressed the buttons:

- ``controller_shift_ms`` is added to the Pi's report timestamps. Both
  machines sync to the same NTP server, so it defaults to 0.
- ``video_delay_ms`` is the capture latency: the frame at video time ``t``
  was on screen at ``t - video_delay_ms``.
"""

import json
import subprocess
from dataclasses import dataclass, fields
from pathlib import Path

import numpy as np

from agentzero.data.controller import ControllerLog, load_controller


@dataclass
class FrameActions:
    """Controller actions over each video frame of a segment.

    Frame ``n`` covers ``[time_ms[n], time_ms[n] + 1000 / fps)``. Frames
    without any report in their interval have ``mask`` False and zeros
    elsewhere.
    """

    time_ms: np.ndarray
    """float64 ``[F]``: host Unix ms at which each frame was on screen."""
    mask: np.ndarray
    """bool ``[F]``: whether any input report falls in the frame."""
    buttons: np.ndarray
    """bool ``[F, 22]``: pressed in any report of the frame."""
    buttons_held: np.ndarray
    """bool ``[F, 22]``: pressed in every report of the frame."""
    sticks: np.ndarray
    """float32 ``[F, 4]``: mean raw 12-bit stick positions (lx, ly, rx, ry)."""
    gyro: np.ndarray
    """float32 ``[F, 3]``: rotation over the frame in degrees (x, y, z)."""
    accel: np.ndarray
    """float32 ``[F, 3]``: mean acceleration in g (x, y, z)."""

    def __len__(self) -> int:
        return len(self.time_ms)

    def window(self, start: int, stop: int) -> dict[str, np.ndarray]:
        """Return every per-frame array sliced to frames ``[start, stop)``."""
        return {f.name: getattr(self, f.name)[start:stop] for f in fields(self)}


def _interval_sums(
    times: np.ndarray, values: np.ndarray, starts: np.ndarray, stops: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Sum ``values`` over the samples whose time lies in ``[start, stop)``.

    ``times`` must be sorted. Returns the per-interval sums ``[F, ...]`` and
    sample counts ``[F]``.
    """
    lo = np.searchsorted(times, starts, "left")
    hi = np.searchsorted(times, stops, "left")
    prefix = np.concatenate([np.zeros((1, *values.shape[1:])), np.cumsum(values, 0)])
    return prefix[hi] - prefix[lo], hi - lo


def align(
    controller: ControllerLog,
    frame_time_ms: np.ndarray,
    frame_ms: float,
    controller_shift_ms: float = 0.0,
) -> FrameActions:
    """Aggregate controller reports over video frames.

    Args:
        controller: the session's controller log.
        frame_time_ms: sorted host Unix ms at which each frame was on screen.
        frame_ms: duration of a frame, ``1000 / fps``.
        controller_shift_ms: added to the report timestamps.

    Returns:
        The frames' actions: buttons pressed at any / every report, mean
        sticks, gyro integrated to degrees and mean accelerometer.
    """
    starts = frame_time_ms
    stops = frame_time_ms + frame_ms
    report_ms = controller.time_ms + controller_shift_ms
    pressed, count = _interval_sums(
        report_ms, controller.buttons.astype(np.int64), starts, stops
    )
    sticks, _ = _interval_sums(
        report_ms, controller.sticks.astype(np.float64), starts, stops
    )
    imu_ms = controller.imu_time_ms + controller_shift_ms
    rotation = controller.gyro * controller.imu_dt_ms[:, None] / 1000
    gyro, _ = _interval_sums(imu_ms, rotation.astype(np.float64), starts, stops)
    accel, imu_count = _interval_sums(
        imu_ms, controller.accel.astype(np.float64), starts, stops
    )
    mask = count > 0
    return FrameActions(
        time_ms=frame_time_ms,
        mask=mask,
        buttons=pressed > 0,
        buttons_held=mask[:, None] & (pressed == count[:, None]),
        sticks=(sticks / np.maximum(count, 1)[:, None]).astype(np.float32),
        gyro=gyro.astype(np.float32),
        accel=(accel / np.maximum(imu_count, 1)[:, None]).astype(np.float32),
    )


def probe_frames(path: str | Path) -> tuple[float, np.ndarray]:
    """Read a video's nominal frame rate and frame presentation times.

    Runs ``ffprobe`` over the packets only (no decoding).

    Returns:
        The stream's frame rate and the sorted presentation times in ms,
        one per frame in decoding index order.
    """
    result = subprocess.run(
        [
            "ffprobe",
            "-v",
            "error",
            "-select_streams",
            "v:0",
            "-show_entries",
            "stream=r_frame_rate:packet=pts_time",
            "-of",
            "json",
            str(path),
        ],
        capture_output=True,
        check=True,
        text=True,
    )
    info = json.loads(result.stdout)
    num, den = info["streams"][0]["r_frame_rate"].split("/")
    pts = np.sort([float(p["pts_time"]) for p in info["packets"]])
    return int(num) / int(den), pts * 1000


@dataclass
class Segment:
    """One video file of a session with its per-frame actions."""

    video: Path
    """Path to the video file."""
    start_unix_ms: int
    """Host Unix ms of the segment's first frame."""
    fps: float
    """Nominal frame rate."""
    has_audio: bool
    """Whether the file has a sound track."""
    actions: FrameActions
    """Actions aligned to every frame of the video."""

    def __len__(self) -> int:
        return len(self.actions)


@dataclass
class GameSettings:
    """Splatoon 3's controller settings during a session, which scale gyro
    and stick input into camera rotation."""

    motion_controls: bool
    """Whether the gyro aims."""
    motion_sensitivity: float
    """Gyro sensitivity, -5 to 5 in steps of 0.5."""
    stick_sensitivity: float
    """Right stick sensitivity, -5 to 5 in steps of 0.5."""
    invert_y: bool
    """Whether vertical aiming is inverted."""
    invert_x: bool
    """Whether horizontal aiming is inverted."""


@dataclass
class Session:
    """A recorded session: metadata, controller log and video segments."""

    path: Path
    """Session folder."""
    info: dict
    """Parsed ``session.json``."""
    controller: ControllerLog
    """All input reports of the session."""
    segments: list[Segment]
    """Video segments in recording order."""
    game_settings: GameSettings | None
    """The game's controller settings; None for older sessions."""

    @property
    def name(self) -> str:
        """Folder name, the session's start time ``YYYY-MM-DD_HH-MM-SS``."""
        return self.path.name


def load_session(
    path: str | Path, controller_shift_ms: float = 0.0, video_delay_ms: float = 0.0
) -> Session:
    """Load a session folder and align its controller log to every frame.

    Args:
        path: session folder containing ``session.json``.
        controller_shift_ms: added to the Pi's report timestamps.
        video_delay_ms: capture latency subtracted from frame times.
    """
    path = Path(path)
    info = json.loads((path / "session.json").read_text())
    controller = load_controller(path / info["controller"]["file"])
    segments = []
    for entry in info["video"]["segments"]:
        video = path / entry["file"]
        probed_fps, pts_ms = probe_frames(video)
        fps = float(info["video"].get("fps", probed_fps))
        frame_time_ms = entry["start_unix_ms"] + pts_ms - video_delay_ms
        actions = align(controller, frame_time_ms, 1000 / fps, controller_shift_ms)
        has_audio = "audio_start_unix_ms" in entry
        segments.append(Segment(video, entry["start_unix_ms"], fps, has_audio, actions))
    settings = info.get("game_settings")
    game_settings = GameSettings(**settings) if settings is not None else None
    return Session(path, info, controller, segments, game_settings)


def find_sessions(root: str | Path) -> list[Path]:
    """List the session folders (those with a ``session.json``) under ``root``."""
    return sorted(p.parent for p in Path(root).glob("*/session.json"))
