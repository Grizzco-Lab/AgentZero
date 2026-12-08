"""Sessions recorded by the procon-rs studio, aligned into per-frame actions.

The format (``session.json``, ``controller.bin``), the alignment and the
calibration rule live in the ``gameplay_data`` crate shared with the studio;
this module adds what needs the video files (frame counts and timestamps)
and the Python objects.

A session folder holds ``session.json``, ``controller.bin`` and one video
file per segment (pausing a recording starts a new segment). Frame ``n`` of
a segment is shown at ``start_unix_ms + pts_n`` on the host clock, where
``pts_n`` is its presentation time in the file. Current recordings (with
``fps`` in ``session.json``) have a constant frame rate, so
``pts_n = n * 1000 / fps`` and only the frame count is read, from the
container's header. Older ones have gaps, so their packets are probed once
and the result kept in :data:`PROBE_CACHE_FILE`.
With "Record sound" on, a segment's file also has an Opus audio track that
starts with the first frame, so audio time ``t`` lines up with video time
``t``.

Two offsets map both streams onto the time the player saw the frame and
pressed the buttons:

- ``controller_shift_ms`` is added to the Pi's report timestamps. Both
  machines sync to the same NTP server, so it defaults to 0.
- ``video_delay_ms`` is the latency from input to the recorded frame (game,
  display, capture card and, in older sessions, the studio's frame queue):
  the frame at video time ``t`` shows the input from ``t - video_delay_ms``.
  It differs per session; ``agentzero-calibrate`` measures it into
  :data:`CALIBRATION_FILE`, which :func:`load_session` uses by default.
"""

import json
import os
import subprocess
from dataclasses import dataclass, fields
from pathlib import Path

import gameplay_data
import numpy as np

from agentzero.data.controller import ControllerLog, load_controller

CALIBRATION_FILE = Path(
    os.environ.get(
        "AGENTZERO_CALIBRATION",
        Path(__file__).resolve().parents[3] / "calibration.json",
    )
)
"""Calibrated delays by session folder name, written by ``agentzero-calibrate``
(``calibration.json`` at the repository root; override with
``AGENTZERO_CALIBRATION``)."""

PROBE_CACHE_FILE = Path(
    os.environ.get(
        "AGENTZERO_PROBE_CACHE",
        Path(__file__).resolve().parents[3] / ".cache" / "probe.json",
    )
)
"""Packet timestamps of older, variable-rate videos, keyed by path, size and
modification time (override with ``AGENTZERO_PROBE_CACHE``)."""


SESSIONS_FILE = Path(
    os.environ.get(
        "AGENTZERO_SESSIONS",
        Path(__file__).resolve().parents[3] / "sessions.json",
    )
)
"""Facts about each session by folder name (``sessions.json`` at the
repository root; override with ``AGENTZERO_SESSIONS``)::

    {"2026-09-25_11-52-07": {"practice": true, "turn": {"a": 8.9, ...}}}

- ``practice``: recorded in the lobby's practice area, not in a job. Such
  footage ties actions to the view, so the IDM trains on it, but it is not
  the game a world model or a policy should learn; they skip these sessions
  (:func:`practice_sessions`). Set by hand, or by ``agentzero-refresh``
  from the HUD (then with ``practice_source: "hud"`` and the waves it found
  under ``hud``); absent means false.
- ``bot``: a run of AgentZero's policy recorded by the procon-rs studio
  (``bot`` in its ``session.json``: what the policy wanted is in its
  ``agentzero.jsonl``, what reached the Switch in ``controller.bin``, mixed
  with the player's corrections). Not the player's game: ``agentzero-refresh``
  tags it and leaves it out of every step, and neither the IDM nor the
  policy trains on it (:func:`bot_sessions`, :func:`skipped_sessions`).
  Absent means false.
- ``idle_controller``: the Pi's controller lay still the whole session
  while the player played with another one, so ``controller.bin`` does not
  match the video (the 2026-10-02 15:05, 10-05 and 10-07 18:48 sessions).
  ``agentzero-refresh`` tags it from the controller file and leaves it out
  of every step like a bot run (:func:`idle_controller_sessions`,
  :func:`skipped_sessions`); the video alone is still good for perception.
  Absent means false.
- ``turn``: the session's camera turn fit, written by
  :mod:`agentzero.idm.turn`.
- ``game_settings`` (a copy of the session's) and ``refreshed`` (when
  ``agentzero-refresh`` finished with the session), see
  :mod:`agentzero.refresh`.
"""


PROXY_DIR = Path(
    os.environ.get(
        "AGENTZERO_PROXY", Path(__file__).resolve().parents[3] / ".cache" / "proxy"
    )
)
"""Local 360p copies of recordings larger than 360p, ``<session>/<file>``
(override with ``AGENTZERO_PROXY``). Every model input is 640 x 360 and
decoding 720p to it costs three to four times a 360p decode, so
``agentzero-refresh`` makes a proxy of each larger segment
(:func:`make_proxy`) and :func:`load_session` decodes it when it exists;
``Segment.source`` keeps the recorded file. The Dataset folder itself is
never written to."""

PROXY_SIZE = (360, 640)
"""Height and width of a proxy: the model's input size."""


def proxy_path(session: str, file: str) -> Path:
    """Where a segment's proxy lives, whether or not it exists."""
    return PROXY_DIR / session / file


def make_proxy(source: Path, target: Path) -> None:
    """Transcode ``source`` to a 360p ``target`` (H.264 at high quality, a
    keyframe every second like the recordings, the sound track copied),
    written to a temporary name first so a half-made proxy is never used."""
    height, width = PROXY_SIZE
    target.parent.mkdir(parents=True, exist_ok=True)
    partial = target.with_name(target.name + ".part.mkv")
    subprocess.run(
        ["ffmpeg", "-v", "error", "-y", "-i", str(source)]
        + ["-vf", f"scale={width}:{height}:flags=lanczos"]
        + ["-c:v", "libx264", "-preset", "fast", "-crf", "18", "-g", "30"]
        + ["-pix_fmt", "yuv420p", "-c:a", "copy", str(partial)],
        check=True,
    )
    partial.replace(target)


def read_sessions(path: Path = SESSIONS_FILE) -> dict[str, dict]:
    """``sessions.json``, empty when there is none."""
    return json.loads(path.read_text()) if path.exists() else {}


def practice_sessions(entries: dict[str, dict] | None = None) -> set[str]:
    """Names of the sessions tagged ``practice`` in ``sessions.json``."""
    entries = read_sessions() if entries is None else entries
    return {name for name, entry in entries.items() if entry.get("practice")}


def bot_sessions(entries: dict[str, dict] | None = None) -> set[str]:
    """Names of the sessions tagged ``bot`` in ``sessions.json``: the
    policy's own recorded runs."""
    entries = read_sessions() if entries is None else entries
    return {name for name, entry in entries.items() if entry.get("bot")}


def idle_controller_sessions(entries: dict[str, dict] | None = None) -> set[str]:
    """Names of the sessions tagged ``idle_controller`` in ``sessions.json``:
    played with another controller, the Pi's lying still."""
    entries = read_sessions() if entries is None else entries
    return {name for name, entry in entries.items() if entry.get("idle_controller")}


def emulator_sessions(entries: dict[str, dict] | None = None) -> set[str]:
    """Names of the sessions tagged ``emulator`` in ``sessions.json``: recorded
    on the software console, whose game setup is not the Switch's."""
    entries = read_sessions() if entries is None else entries
    return {name for name, entry in entries.items() if entry.get("emulator")}


def skipped_sessions(
    entries: dict[str, dict] | None = None, include_practice: bool = False
) -> set[str]:
    """Names of the sessions a policy leaves out: the bot's own runs, the
    sessions whose controller lay idle and those of the software console,
    always, and the practice sessions unless ``include_practice``."""
    entries = read_sessions() if entries is None else entries
    skipped = (
        bot_sessions(entries)
        | idle_controller_sessions(entries)
        | emulator_sessions(entries)
    )
    if not include_practice:
        skipped |= practice_sessions(entries)
    return skipped


def read_calibration() -> dict[str, dict]:
    """The calibration cache, empty when there is none."""
    return json.loads(gameplay_data.read_calibration(CALIBRATION_FILE))


def calibrated_delay_ms(name: str) -> float | None:
    """The calibrated ``video_delay_ms`` of a session folder, if it was
    measured with ``high`` or ``medium`` confidence."""
    return gameplay_data.calibrated_delay_ms(CALIBRATION_FILE, name)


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


def align(
    controller: ControllerLog,
    frame_time_ms: np.ndarray,
    frame_ms: float,
    controller_shift_ms: float = 0.0,
) -> FrameActions:
    """Aggregate controller reports over video frames.

    Frame ``n`` covers ``[frame_time_ms[n], frame_time_ms[n] + frame_ms)``.

    Args:
        controller: the session's controller log.
        frame_time_ms: sorted host Unix ms at which each frame was on screen.
        frame_ms: duration of a frame, ``1000 / fps``.
        controller_shift_ms: added to the report timestamps.

    Returns:
        The frames' actions: buttons pressed at any / every report, mean
        sticks, gyro integrated to degrees and mean accelerometer.
    """

    def contiguous(array: np.ndarray, dtype) -> np.ndarray:
        return np.ascontiguousarray(array, dtype=dtype)

    return FrameActions(
        **gameplay_data.align(
            contiguous(controller.time_ms, np.int64),
            contiguous(controller.buttons, bool),
            contiguous(controller.sticks, np.uint16),
            contiguous(controller.imu_time_ms, np.float64),
            contiguous(controller.imu_dt_ms, np.float64),
            contiguous(controller.gyro, np.float32),
            contiguous(controller.accel, np.float32),
            contiguous(frame_time_ms, np.float64),
            float(frame_ms),
            float(controller_shift_ms),
        )
    )


def ffprobe(path: str | Path, entries: str) -> dict:
    """Run ``ffprobe`` on the first video stream and return its JSON output."""
    result = subprocess.run(
        ["ffprobe", "-v", "error", "-select_streams", "v:0"]
        + ["-show_entries", entries, "-of", "json", str(path)],
        capture_output=True,
        check=True,
        text=True,
    )
    return json.loads(result.stdout)


def probe_frames(path: str | Path) -> tuple[float, np.ndarray]:
    """Read a video's nominal frame rate and frame presentation times.

    Reads every packet (no decoding), so the whole file; results are cached
    in :data:`PROBE_CACHE_FILE` by path, size and modification time.

    Returns:
        The stream's frame rate and the sorted presentation times in ms,
        one per frame in decoding index order.
    """
    path = Path(path).resolve()
    stat = path.stat()
    key = f"{path}:{stat.st_size}:{stat.st_mtime_ns}"
    cache = (
        json.loads(PROBE_CACHE_FILE.read_text()) if PROBE_CACHE_FILE.is_file() else {}
    )
    if key not in cache:
        info = ffprobe(path, "stream=r_frame_rate:packet=pts_time")
        num, den = info["streams"][0]["r_frame_rate"].split("/")
        pts = sorted(float(p["pts_time"]) * 1000 for p in info["packets"])
        cache[key] = {"fps": int(num) / int(den), "pts_ms": pts}
        PROBE_CACHE_FILE.parent.mkdir(parents=True, exist_ok=True)
        PROBE_CACHE_FILE.write_text(json.dumps(cache))
    return cache[key]["fps"], np.array(cache[key]["pts_ms"])


def header_frame_count(path: str | Path, fps: float) -> int | None:
    """Frame count of a constant-rate video from the ``DURATION`` tag its
    muxer wrote for the video stream, or None if there is none.

    Only the header is read. The container's own duration would not do: it
    also covers a sound track that may run a little longer.
    """
    info = ffprobe(path, "stream_tags=DURATION")
    duration = info["streams"][0].get("tags", {}).get("DURATION")
    if duration is None:
        return None
    hours, minutes, seconds = duration.split(":")
    total = int(hours) * 3600 + int(minutes) * 60 + float(seconds)
    return round(total * fps)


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
    constant_rate: bool
    """Whether frame ``n`` is at ``n / fps`` (current recordings), so the
    video can be opened and seeked without scanning it."""
    actions: FrameActions
    """Actions aligned to every frame of the video."""
    source: Path | None = None
    """The recorded file; ``video`` is the file decoded, the same or its
    360p proxy (see :data:`PROXY_DIR`)."""

    def __post_init__(self) -> None:
        if self.source is None:
            self.source = self.video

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
    """``session.json`` as checked by ``gameplay_data`` (absent fields left
    out)."""
    controller: ControllerLog
    """All input reports of the session."""
    segments: list[Segment]
    """Video segments in recording order."""
    game_settings: GameSettings | None
    """The game's controller settings; None for older sessions."""
    controller_shift_ms: float
    """Shift the actions were aligned with."""
    video_delay_ms: float
    """Delay the actions were aligned with."""

    @property
    def name(self) -> str:
        """Folder name, the session's start time ``YYYY-MM-DD_HH-MM-SS``."""
        return self.path.name

    def segment(self, file: str | None = None) -> Segment:
        """The segment recorded to ``file`` (e.g. ``video-01.mkv``), or the
        first one when ``file`` is None."""
        for segment in self.segments:
            if file is None or segment.video.name == file:
                return segment
        raise ValueError(f"{self.name} has no segment {file}")


def load_session(
    path: str | Path,
    controller_shift_ms: float = 0.0,
    video_delay_ms: float | None = None,
    info: dict | None = None,
) -> Session:
    """Load a session folder and align its controller log to every frame.

    Args:
        path: session folder containing ``session.json``.
        controller_shift_ms: added to the Pi's report timestamps.
        video_delay_ms: input-to-video latency subtracted from frame times.
            None uses the session's calibrated delay from
            :data:`CALIBRATION_FILE` (see :func:`calibrated_delay_ms`), or 0
            when it has none.
        info: its ``session.json`` as ``gameplay_data`` reads it, when known
            (a fresh line of the lab's index, :attr:`IndexLine.info`); None
            reads it.
    """
    path = Path(path)
    if video_delay_ms is None:
        video_delay_ms = calibrated_delay_ms(path.name) or 0.0
    if info is None:
        info = json.loads(gameplay_data.read_session(path))
    controller = load_controller(path / info["controller"]["file"])
    segments = []
    for entry in info["video"]["segments"]:
        if "start_unix_ms" not in entry:
            continue  # no frame was recorded
        video = path / entry["file"]
        proxy = proxy_path(path.name, entry["file"])
        start = entry["start_unix_ms"]
        fps = info["video"].get("fps")
        count = header_frame_count(video, fps) if fps else None
        if count is not None:
            frame_time_ms = gameplay_data.constant_rate_times(
                start, count, float(fps), float(video_delay_ms)
            )
        else:
            probed_fps, pts_ms = probe_frames(video)
            fps = fps or probed_fps
            frame_time_ms = gameplay_data.variable_rate_times(
                start, pts_ms, float(video_delay_ms)
            )
        actions = align(controller, frame_time_ms, 1000 / fps, controller_shift_ms)
        segments.append(
            Segment(
                proxy if proxy.is_file() else video,
                entry["start_unix_ms"],
                float(fps),
                "audio_start_unix_ms" in entry,
                count is not None,
                actions,
                video,
            )
        )
    settings = info.get("game_settings")
    game_settings = GameSettings(**settings) if settings is not None else None
    return Session(
        path,
        info,
        controller,
        segments,
        game_settings,
        controller_shift_ms,
        video_delay_ms,
    )


def find_sessions(root: str | Path) -> list[Path]:
    """List the session folders (those with a ``session.json``) under ``root``."""
    return sorted(p.parent for p in Path(root).glob("*/session.json"))


INDEX_FILE = "all_sessions.jsonl"
"""The index of the sessions the procon-rs lab keeps at their root (its
``crates/grizzco-lab/src/inspect/sessions.rs`` has the format): JSON lines,
first ``{"version": 2}``, then a line per session (:class:`IndexLine`). Only
a running lab writes it, whenever it writes a ``session.json`` and when it
finds one changed; see :func:`read_index`."""

INDEX_VERSION = 2
"""The version of :data:`INDEX_FILE` read here; another is read as none."""


@dataclass
class IndexLine:
    """A session's line of the lab's index (:data:`INDEX_FILE`)."""

    size: int
    """Bytes of its ``session.json`` when the lab read it."""
    modified_ms: int
    """That file's modification time then, Unix ms."""
    bot: bool
    """Its ``session.json`` holds the studio's ``bot`` record: a run of the
    policy."""
    info: dict
    """Its ``session.json`` as ``gameplay_data`` reads it (the line's
    ``session``), as :func:`load_session` keeps it: without ``bot``."""

    def fresh(self, path: Path) -> bool:
        """Whether the session at ``path`` is as the lab read it: its
        ``session.json`` has the line's size and modification time."""
        try:
            stat = (path / "session.json").stat()
        except OSError:
            return False
        modified_ms = stat.st_mtime_ns // 1_000_000
        return (stat.st_size, modified_ms) == (self.size, self.modified_ms)


def read_index(root: str | Path) -> dict[str, IndexLine]:
    """The lab's index of the sessions under ``root``, each line by session
    name; empty when there is none, when it is of another version than
    :data:`INDEX_VERSION` or when a line does not read."""
    try:
        head, *lines = (Path(root) / INDEX_FILE).read_text().splitlines()
        if json.loads(head).get("version") != INDEX_VERSION:
            return {}
        index = {}
        for text in lines:
            line = json.loads(text)
            index[line["name"]] = IndexLine(
                line["size"],
                line["modified_ms"],
                bool(line.get("bot")),
                line["session"],
            )
        return index
    except OSError, ValueError, AttributeError, KeyError, TypeError:
        return {}
