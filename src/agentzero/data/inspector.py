"""Frame-by-frame inspector: check controller labels against the video.

Serves a local page that shows one frame at a time with the true actions
drawn on it (as ``agentzero-overlay`` does), a scrubber and playback, its
neighbours and a table of their labels, optionally next to an IDM's
predictions (a labels file, see :mod:`agentzero.data.labels`).
``video_delay_ms`` can be changed from the page to check the delay by eye.
Given a folder of sessions, the page starts with a session picker. Usage::

    uv run agentzero-inspect <session_dir or dataset_dir> [--segment video-01.mkv]
        [--predictions labels.jsonl] [--port 8765]

The page (``web/index.html``) uses the procon-rs studio's stylesheet
(``web/studio.css``, copied verbatim) plus ``web/inspector.css``, with the
studio's themes and phone layout.

Endpoints (all GET; ``s`` is a session folder name, ``seg`` a segment's video
file, default the first, and ``delay`` is ``video_delay_ms``):

- ``/``, ``/studio.css``, ``/inspector.css``: the page.
- ``/api/sessions``: :func:`session_summary` of every session.
- ``/api/info?s=&seg=``: the segment's frame count, offsets and calibration,
  and its session's summary.
- ``/api/frame?s=&seg=&n=&delay=&overlay=1``: frame ``n`` as JPEG, with the
  true actions drawn when ``overlay`` is 1.
- ``/api/labels?s=&seg=&start=&stop=&delay=``: true labels and predictions
  (or null) of frames ``[start, stop)``.
- ``/api/random?s=&seg=&delay=&active=1``: a random frame, with ``active``
  one where a button changes or the gyro turns.
"""

import argparse
import io
import json
import socket
import threading
from collections import OrderedDict
from dataclasses import replace
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from importlib.resources import files
from pathlib import Path
from urllib.parse import parse_qs, urlparse

import numpy as np
from PIL import Image
from torchcodec.decoders import VideoDecoder

from agentzero.data.dataset import open_video
from agentzero.data.labels import frame_labels, read_labels
from agentzero.data.overlay import draw_actions
from agentzero.data.session import (
    FrameActions,
    Segment,
    Session,
    align,
    find_sessions,
    load_session,
    read_calibration,
)

ACTIVE_GYRO_DPS = 60.0
"""Angular rate above which a frame counts as active for random picks."""

CACHED_FRAMES = 192
"""Decoded frames kept in memory."""

DECODE_BEFORE = 4
"""Frames decoded before a missed frame, for stepping back."""

DECODE_AFTER = 32
"""Frames decoded after a missed frame, for stepping forward and playback."""

OPEN_SEGMENTS = 3
"""Segments kept loaded, with their decoders and cached frames."""


class Inspector:
    """Frames and labels of one segment, realigned for any video delay."""

    def __init__(
        self,
        session: Session,
        segment: Segment,
        predictions: dict[int, dict] | None = None,
    ):
        """
        Args:
            session: the loaded session; its offsets are the page's defaults.
            segment: one of its segments.
            predictions: labels to compare against, by frame.
        """
        self.session = session
        self.segment = segment
        self.controller_shift_ms = session.controller_shift_ms
        self.video_delay_ms = video_delay_ms = session.video_delay_ms
        self.predictions = predictions
        # On-screen frame times without any delay
        self._base_time_ms = segment.actions.time_ms + video_delay_ms
        self._actions = {video_delay_ms: segment.actions}
        self._decoder = open_video(segment, dimension_order="NHWC")
        self._frames: OrderedDict[int, np.ndarray] = OrderedDict()
        self._lock = threading.Lock()

    def info(self) -> dict:
        """What the page needs to know about the segment."""
        return {
            "session": self.session.name,
            "segment": self.segment.video.name,
            "frames": len(self.segment),
            "fps": self.segment.fps,
            "controller_shift_ms": self.controller_shift_ms,
            "video_delay_ms": self.video_delay_ms,
            "predictions": self.predictions is not None,
            "calibration": {
                key: calibration[key]
                for key in ("video_delay_ms", "confidence", "spread_ms")
            }
            if (calibration := read_calibration().get(self.session.name))
            else None,
        }

    def actions(self, delay_ms: float) -> FrameActions:
        """The segment's actions aligned with a video delay of ``delay_ms``."""
        with self._lock:
            if delay_ms not in self._actions:
                if len(self._actions) > 8:
                    self._actions.clear()
                self._actions[delay_ms] = align(
                    self.session.controller,
                    self._base_time_ms - delay_ms,
                    1000 / self.segment.fps,
                    self.controller_shift_ms,
                )
            return self._actions[delay_ms]

    def frame(self, n: int) -> np.ndarray:
        """Decoded frame ``n``, ``[H, W, 3]`` uint8."""
        with self._lock:
            if n not in self._frames:
                start = max(0, n - DECODE_BEFORE)
                stop = min(len(self.segment), n + DECODE_AFTER + 1)
                batch = self._decoder.get_frames_in_range(start, stop).data.numpy()
                for i, frame in enumerate(batch, start):
                    self._frames[i] = frame
            self._frames.move_to_end(n)
            while len(self._frames) > CACHED_FRAMES:
                self._frames.popitem(last=False)
            return self._frames[n]

    def jpeg(self, n: int, delay_ms: float, overlay: bool) -> bytes:
        """Frame ``n`` as JPEG, with the true actions drawn if ``overlay``."""
        image = Image.fromarray(self.frame(n))
        if overlay:
            segment = replace(self.segment, actions=self.actions(delay_ms))
            draw_actions(image, segment, n, self.session.name)
        buffer = io.BytesIO()
        image.save(buffer, "JPEG", quality=90)
        return buffer.getvalue()

    def labels(self, start: int, stop: int, delay_ms: float) -> dict:
        """True labels and predictions (None where missing) of ``[start, stop)``."""
        start, stop = max(0, start), min(len(self.segment), stop)
        truth = frame_labels(self.actions(delay_ms), start, stop)
        predictions = None
        if self.predictions is not None:
            predictions = [self.predictions.get(n) for n in range(start, stop)]
        return {"truth": truth, "predictions": predictions}

    def random_frame(self, delay_ms: float, active: bool, rng=np.random) -> int:
        """A random frame; with ``active``, one where a button changes or the
        gyro turns faster than :data:`ACTIVE_GYRO_DPS` (if there is any)."""
        if active:
            actions = self.actions(delay_ms)
            changed = np.any(np.diff(actions.buttons, axis=0, prepend=False), 1)
            turning = np.linalg.norm(actions.gyro, axis=1) * self.segment.fps
            candidates = np.nonzero(changed | (turning > ACTIVE_GYRO_DPS))[0]
            if len(candidates):
                return int(rng.choice(candidates))
        return int(rng.randint(len(self.segment)))


def session_summary(path: Path, calibration: dict[str, dict]) -> dict:
    """What the session picker shows about a session, read without loading it:
    start and stop times, segments, video height and fps, sound, game
    settings and the calibrated delay (from ``calibration``, the cache read
    once per listing). Only older sessions, which do not record their height
    and fps, have a video header opened."""
    info = json.loads((path / "session.json").read_text())
    video = info["video"]
    segments = video["segments"]
    height, fps = video.get("height"), video.get("fps")
    if (height is None or fps is None) and segments:
        # Older sessions do not record these
        metadata = VideoDecoder(
            path / segments[0]["file"], seek_mode="approximate"
        ).metadata
        height = height or metadata.height
        fps = fps or metadata.average_fps_from_header
    calibration = calibration.get(path.name)
    return {
        "name": path.name,
        "started_at_unix_ms": info.get("started_at_unix_ms"),
        "stopped_at_unix_ms": info.get("stopped_at_unix_ms"),
        "segments": [
            {"file": s["file"], "sound": "audio_start_unix_ms" in s} for s in segments
        ],
        "height": height,
        "fps": fps,
        "sound": any("audio_start_unix_ms" in s for s in segments),
        "controller_reports": info["controller"].get("frames"),
        "game_settings": info.get("game_settings"),
        "calibration": {
            key: calibration.get(key)
            for key in ("video_delay_ms", "confidence", "spread_ms")
        }
        if calibration
        else None,
    }


class Library:
    """The sessions the inspector serves, loaded when first opened.

    A few recently opened sessions and segments stay loaded (see
    :data:`OPEN_SEGMENTS`).
    """

    def __init__(
        self,
        paths: list[Path],
        controller_shift_ms: float = 0.0,
        video_delay_ms: float | None = None,
        predictions: tuple[str, str, dict[int, dict]] | None = None,
    ):
        """
        Args:
            paths: session folders.
            controller_shift_ms: passed to :func:`load_session`.
            video_delay_ms: passed to :func:`load_session`; None for each
                session's calibrated delay.
            predictions: session name, segment file and labels by frame to
                compare against.
        """
        self.paths = {path.name: path for path in paths}
        self.controller_shift_ms = controller_shift_ms
        self.video_delay_ms = video_delay_ms
        self.predictions = predictions
        self._summaries: list[dict] | None = None
        self._open: OrderedDict[tuple[str, str], Inspector] = OrderedDict()
        self._lock = threading.Lock()

    def summaries(self) -> list[dict]:
        """:func:`session_summary` of every session, newest first."""
        with self._lock:
            if self._summaries is None:
                calibration = read_calibration()
                self._summaries = [
                    session_summary(self.paths[name], calibration)
                    for name in sorted(self.paths, reverse=True)
                ]
            return self._summaries

    def inspector(self, name: str, segment: str | None = None) -> Inspector:
        """The inspector of a session's segment (default the first one)."""
        if name not in self.paths:
            raise KeyError(f"no session {name}")
        with self._lock:
            for (open_name, file), inspector in self._open.items():
                if open_name == name and segment in (None, file):
                    self._open.move_to_end((open_name, file))
                    return inspector
            session = next(
                (i.session for (n, _), i in self._open.items() if n == name), None
            ) or load_session(
                self.paths[name], self.controller_shift_ms, self.video_delay_ms
            )
            chosen = session.segment(segment)
            predictions = None
            if self.predictions and self.predictions[:2] == (name, chosen.video.name):
                predictions = self.predictions[2]
            inspector = Inspector(session, chosen, predictions)
            self._open[(name, chosen.video.name)] = inspector
            while len(self._open) > OPEN_SEGMENTS:
                self._open.popitem(last=False)
            return inspector


def make_server(library: Library, host: str, port: int) -> ThreadingHTTPServer:
    """An HTTP server for ``library``; call ``serve_forever`` to run it."""
    web = files("agentzero.data").joinpath("web")
    static = {
        "/": ("index.html", "text/html; charset=utf-8"),
        "/studio.css": ("studio.css", "text/css"),
        "/inspector.css": ("inspector.css", "text/css"),
    }

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            url = urlparse(self.path)
            query = {k: v[0] for k, v in parse_qs(url.query).items()}
            try:
                if url.path in static:
                    name, content_type = static[url.path]
                    self.reply(web.joinpath(name).read_bytes(), content_type)
                elif url.path == "/api/sessions":
                    self.reply_json(
                        {
                            "sessions": library.summaries(),
                            "single": len(library.paths) == 1,
                        }
                    )
                elif url.path.startswith("/api/"):
                    self.api(url.path, query)
                else:
                    self.send_error(404)
            except (KeyError, ValueError) as e:
                self.send_error(400, str(e))

        def api(self, path: str, query: dict):
            """Endpoints of one segment, chosen by ``s`` and ``seg``."""
            inspector = library.inspector(query["s"], query.get("seg"))
            delay = float(query.get("delay", inspector.video_delay_ms))
            if path == "/api/info":
                summary = next(
                    s for s in library.summaries() if s["name"] == query["s"]
                )
                self.reply_json(inspector.info() | {"summary": summary})
            elif path == "/api/frame":
                n = int(query["n"])
                if not 0 <= n < len(inspector.segment):
                    raise KeyError(n)
                overlay = query.get("overlay", "1") == "1"
                self.reply(inspector.jpeg(n, delay, overlay), "image/jpeg")
            elif path == "/api/labels":
                start, stop = int(query["start"]), int(query["stop"])
                self.reply_json(inspector.labels(start, stop, delay))
            elif path == "/api/random":
                active = query.get("active", "1") == "1"
                self.reply_json({"frame": inspector.random_frame(delay, active)})
            else:
                self.send_error(404)

        def reply(self, body: bytes, content_type: str):
            self.send_response(200)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def reply_json(self, value):
            self.reply(json.dumps(value).encode(), "application/json")

        def log_message(self, format, *args):
            pass

    return ThreadingHTTPServer((host, port), Handler)


def main() -> None:
    """Command line entry point."""
    parser = argparse.ArgumentParser(description="Inspect labels frame by frame.")
    parser.add_argument(
        "path", type=Path, help="a session folder, or a folder of sessions"
    )
    parser.add_argument("--segment", help="video file, default the first one")
    parser.add_argument(
        "--predictions", type=Path, help="labels file to compare (one session)"
    )
    parser.add_argument("--controller-shift-ms", type=float, default=0.0)
    parser.add_argument(
        "--video-delay-ms", type=float, help="default: the calibrated delay, or 0"
    )
    parser.add_argument("--port", type=int, default=8765)
    args = parser.parse_args()

    single = (args.path / "session.json").is_file()
    paths = [args.path] if single else find_sessions(args.path)
    if not paths:
        parser.error(f"no sessions in {args.path}")
    predictions = None
    if args.predictions:
        if not single:
            parser.error("--predictions needs a session folder")
        segment = load_session(args.path).segment(args.segment).video.name
        predictions = (args.path.name, segment, read_labels(args.predictions))
    library = Library(paths, args.controller_shift_ms, args.video_delay_ms, predictions)
    server = make_server(library, "0.0.0.0", args.port)
    port = server.server_address[1]
    fragment = f"#s={args.path.name}" if single else ""
    if single and args.segment:
        fragment += f"&seg={args.segment}"
    print(
        f"http://localhost:{port}/{fragment}  "
        f"(also http://{socket.gethostname()}:{port}/{fragment})",
        flush=True,
    )
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
