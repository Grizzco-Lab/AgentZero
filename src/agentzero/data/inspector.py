"""Frame-by-frame inspector: check controller labels against the video.

Serves a local page that shows one frame at a time with the true actions
drawn on it (as ``agentzero-overlay`` does), its neighbours and a table of
their labels, optionally next to an IDM's predictions (a labels file, see
:mod:`agentzero.data.labels`). ``video_delay_ms`` can be changed from the
page to find the capture latency by eye. Usage::

    uv run agentzero-inspect <session_dir> [--segment video-01.mkv]
        [--predictions labels.jsonl] [--port 8765]

Endpoints (all GET; ``delay`` is ``video_delay_ms``):

- ``/``: the page.
- ``/api/info``: the session, segment, frame count, offsets and calibration.
- ``/api/frame?n=&delay=&overlay=1``: frame ``n`` as JPEG, with the true
  actions drawn when ``overlay`` is 1.
- ``/api/labels?start=&stop=&delay=``: true labels and predictions (or
  null) of frames ``[start, stop)``.
- ``/api/random?delay=&active=1``: a random frame, with ``active`` one where
  a button changes or the gyro turns.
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

from agentzero.data.dataset import open_video
from agentzero.data.labels import frame_labels, read_labels
from agentzero.data.overlay import draw_actions
from agentzero.data.session import (
    FrameActions,
    Segment,
    Session,
    align,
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


def make_server(inspector: Inspector, host: str, port: int) -> ThreadingHTTPServer:
    """An HTTP server for ``inspector``; call ``serve_forever`` to run it."""
    page = files("agentzero.data").joinpath("inspector.html").read_bytes()

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            url = urlparse(self.path)
            query = {k: v[0] for k, v in parse_qs(url.query).items()}
            delay = float(query.get("delay", inspector.video_delay_ms))
            try:
                if url.path == "/":
                    self.reply(page, "text/html; charset=utf-8")
                elif url.path == "/api/info":
                    self.reply_json(inspector.info())
                elif url.path == "/api/frame":
                    n = int(query["n"])
                    if not 0 <= n < len(inspector.segment):
                        raise KeyError(n)
                    overlay = query.get("overlay", "1") == "1"
                    self.reply(inspector.jpeg(n, delay, overlay), "image/jpeg")
                elif url.path == "/api/labels":
                    start, stop = int(query["start"]), int(query["stop"])
                    self.reply_json(inspector.labels(start, stop, delay))
                elif url.path == "/api/random":
                    active = query.get("active", "1") == "1"
                    self.reply_json({"frame": inspector.random_frame(delay, active)})
                else:
                    self.send_error(404)
            except (KeyError, ValueError) as e:
                self.send_error(400, str(e))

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
    parser.add_argument("session", type=Path, help="session folder")
    parser.add_argument("--segment", help="video file, default the first one")
    parser.add_argument("--predictions", type=Path, help="labels file to compare")
    parser.add_argument("--controller-shift-ms", type=float, default=0.0)
    parser.add_argument(
        "--video-delay-ms", type=float, help="default: the calibrated delay, or 0"
    )
    parser.add_argument("--port", type=int, default=8765)
    args = parser.parse_args()

    session = load_session(args.session, args.controller_shift_ms, args.video_delay_ms)
    predictions = read_labels(args.predictions) if args.predictions else None
    inspector = Inspector(session, session.segment(args.segment), predictions)
    server = make_server(inspector, "0.0.0.0", args.port)
    port = server.server_address[1]
    print(
        f"http://localhost:{port}/  (also http://{socket.gethostname()}:{port}/)",
        flush=True,
    )
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
