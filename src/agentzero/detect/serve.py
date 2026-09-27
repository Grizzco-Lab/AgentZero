"""Local HTTP service that runs the Salmon Run detector for the procon-rs
studio's Vision app, like ``agentzero-track-serve`` does for Follow. Usage::

    uv run agentzero-detect-serve [--port 7341] [--checkpoint runs/detect/best]
        [--preload auto]

Endpoints:

- ``GET /health``: ``{"ok", "model", "loaded", "device", "classes",
  "trained", "free_gpu_bytes", "busy"}``.
- ``POST /detect`` with ``{"video", "start", "count", "step": 1,
  "min_score": 0.3, "device": "auto" | "cuda" | "cpu"}``: detects on frame
  ``start``, then every ``step``-th, ``count`` of them, decoding the video
  itself. Answers with JSON lines as frames are done: ``{"type": "start",
  "device", "reason", "classes", "load_ms"}``, then per frame ``{"type":
  "frame", "frame", "boxes": [{"class", "x", "y", "w", "h", "by": "model",
  "score"}], "ms": {"decode", "network", "total"}}`` (boxes as fractions of
  the frame, top-left corner and size, the studio's label format), then
  ``{"type": "end", "frames", "ms_per_frame"}``, or ``{"type": "error",
  "error"}``. Closing the connection stops the request. One request runs
  at a time; another gets 409.
- ``POST /detect/image?min_score=0.3`` with a JPEG or PNG body: one
  picture, answered at once with ``{"boxes": [...], "ms"}``, for a live
  frame the studio already holds.

Errors before the first line are ``{"error": "..."}`` with status 400.
"""

import argparse
import json
import sys
import threading
import time
import traceback
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

import torch
from torchvision.io import decode_image

from agentzero.detect.model import Detector, choose_device
from agentzero.track.sam2 import free_gpu_bytes

PORT = 7341
MAX_BODY = 1 << 20
"""Largest ``/detect`` request body."""

MAX_IMAGE = 32 << 20
"""Largest picture for ``/detect/image``."""

MAX_COUNT = 20_000
"""Most frames in one request, as the studio's Vision app allows."""


def parse_request(body: dict) -> dict:
    """Arguments of :meth:`Detector.detect_video` from a ``/detect`` body."""
    video = body.get("video")
    if not isinstance(video, str) or not Path(video).is_file():
        raise ValueError(f"no video file {video!r}")
    start, count = body.get("start", 0), body.get("count", 1)
    if not isinstance(start, int) or start < 0:
        raise ValueError("start must be a frame number")
    if not isinstance(count, int) or not 1 <= count <= MAX_COUNT:
        raise ValueError(f"count must be 1 to {MAX_COUNT}")
    step = body.get("step", 1)
    if not isinstance(step, int) or step < 1:
        raise ValueError("step must be at least 1")
    device = body.get("device", "auto")
    if device not in ("auto", "cuda", "cpu"):
        raise ValueError("device must be auto, cuda or cpu")
    min_score = float(body.get("min_score", 0.3))
    if not 0 <= min_score <= 1:
        raise ValueError("min_score must be in 0..1")
    return {
        "video": video,
        "start": start,
        "count": count,
        "step": step,
        "min_score": min_score,
        "device": device,
    }


class Handler(BaseHTTPRequestHandler):
    """Answers ``/health``, ``/detect`` and ``/detect/image``."""

    server: Server

    def reply(self, status: int, value: dict) -> None:
        body = json.dumps(value).encode()
        self.send_response(status)
        self.send_header("content-type", "application/json")
        self.send_header("content-length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self) -> None:
        if self.path == "/health":
            self.reply(200, {"ok": True, **self.server.detector.status()})
        else:
            self.reply(404, {"error": f"no endpoint {self.path}"})

    def do_POST(self) -> None:
        url = urlsplit(self.path)
        if url.path == "/detect":
            self.detect_video()
        elif url.path == "/detect/image":
            self.detect_image(parse_qs(url.query))
        else:
            self.reply(404, {"error": f"no endpoint {self.path}"})

    def acquire(self) -> bool:
        detector = self.server.detector
        if not self.server.lock.acquire(blocking=False):
            self.reply(409, {"error": "already detecting; try again when it is done"})
            return False
        detector.busy = True
        return True

    def release(self) -> None:
        self.server.detector.busy = False
        self.server.lock.release()

    def detect_image(self, query: dict) -> None:
        length = int(self.headers.get("content-length") or 0)
        if not 0 < length <= MAX_IMAGE:
            return self.reply(400, {"error": "a JPEG or PNG body is needed"})
        raw = self.rfile.read(length)
        try:
            min_score = float(query.get("min_score", ["0.3"])[0])
            image = decode_image(
                torch.frombuffer(bytearray(raw), dtype=torch.uint8), mode="RGB"
            )
        except (ValueError, RuntimeError) as error:
            return self.reply(400, {"error": f"cannot decode the picture: {error}"})
        if not self.acquire():
            return
        try:
            detector = self.server.detector
            device, _ = choose_device(
                query.get("device", ["auto"])[0], free_gpu_bytes()
            )
            detector.load(device)
            started = time.perf_counter()
            boxes = detector.detect(image.unsqueeze(0), min_score)[0]
            ms = (time.perf_counter() - started) * 1000
            self.reply(200, {"boxes": boxes, "ms": {"network": round(ms, 1)}})
        except Exception as error:  # noqa: BLE001 - reported to the studio
            traceback.print_exc()
            self.reply(500, {"error": f"{type(error).__name__}: {error}"})
        finally:
            self.release()

    def detect_video(self) -> None:
        length = int(self.headers.get("content-length") or 0)
        if length > MAX_BODY:
            return self.reply(400, {"error": "request too large"})
        try:
            args = parse_request(json.loads(self.rfile.read(length)))
        except (ValueError, KeyError, TypeError) as error:
            return self.reply(400, {"error": str(error)})
        if not self.acquire():
            return
        try:
            self.stream(args)
        finally:
            self.release()

    def stream(self, args: dict) -> None:
        """Send the detector's messages as JSON lines while they come."""
        self.send_response(200)
        self.send_header("content-type", "application/x-ndjson")
        self.send_header("connection", "close")
        self.end_headers()
        self.close_connection = True
        messages = self.server.detector.detect_video(**args)
        try:
            for message in messages:
                self.wfile.write(json.dumps(message).encode() + b"\n")
                self.wfile.flush()
                if message["type"] == "start":
                    self.log_message(
                        "detecting %d frame(s) from %d step %d on %s (%s)",
                        args["count"],
                        args["start"],
                        args["step"],
                        message["device"],
                        message["reason"],
                    )
                elif message["type"] == "end":
                    self.log_message(
                        "%d frame(s), %s ms per frame",
                        message["frames"],
                        message["ms_per_frame"],
                    )
        except BrokenPipeError, ConnectionResetError:
            self.log_message("the studio stopped the request")
        except Exception as error:  # noqa: BLE001 - reported to the studio
            traceback.print_exc()
            try:
                line = {"type": "error", "error": f"{type(error).__name__}: {error}"}
                self.wfile.write(json.dumps(line).encode() + b"\n")
            except OSError:
                pass
        finally:
            messages.close()


class Server(ThreadingHTTPServer):
    """An HTTP server with a :class:`Detector`; one request at a time."""

    daemon_threads = True

    def __init__(self, address: tuple[str, int], detector: Detector):
        super().__init__(address, Handler)
        self.detector = detector
        self.lock = threading.Lock()


def main() -> None:
    """Command line entry point."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--host", default="127.0.0.1", help="address to listen on")
    parser.add_argument("--port", type=int, default=PORT)
    parser.add_argument(
        "--checkpoint", default="runs/detect/best", help="trained run folder"
    )
    parser.add_argument(
        "--preload",
        choices=["auto", "cuda", "cpu", "none"],
        default="auto",
        help="load the model at start on this device (auto: the GPU if it has room)",
    )
    args = parser.parse_args()
    if not Path(args.checkpoint).is_dir():
        sys.exit(
            f"no trained run at {args.checkpoint}; run agentzero-detect train first"
        )

    detector = Detector(args.checkpoint)
    if args.preload != "none":
        device, reason = choose_device(args.preload, free_gpu_bytes())
        ms = detector.load(device)
        print(
            f"{args.checkpoint} loaded on {device} ({reason}) in {ms:.0f} ms",
            file=sys.stderr,
        )
    server = Server((args.host, args.port), detector)
    print(f"Detecting on http://{args.host}:{args.port}", file=sys.stderr)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
