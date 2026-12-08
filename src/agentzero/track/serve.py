"""Local HTTP service that follows boxes through a video with SAM 2.

The procon-rs studio's Inkspector calls it for "Follow" in its labeling
mode (``[inspect] tracker``, http://127.0.0.1:7340 by default). Usage::

    uv run agentzero-track-serve [--port 7340] [--preload auto] [--model M] [--fit mask|prompt]

``--model`` picks the SAM 2.1 checkpoint (tiny by default: on the labelled
tracks no larger size kept a person's box better, ``agentzero.track.compare``)
and ``--fit prompt`` keeps the extent a person drew around each followed mask
(:func:`agentzero.track.sam2.fitted`); the studio passes them through
``[inspect] tracker_command``.

Endpoints:

- ``GET /health``: the model, loaded devices, free GPU memory, whether busy
- ``POST /track`` with ``{"video", "start", "count", "boxes": [{"id", "x",
  "y", "w", "h"}], "direction": "forward" | "backward", "min_score": 0.5,
  "device": "auto" | "cuda" | "cpu"}``: boxes as fractions of the frame on
  frame ``start``. Answers with JSON lines as frames are done (see
  :meth:`agentzero.track.sam2.Tracker.track`), or an ``{"type": "error"}``
  line. Closing the connection stops the request. One request runs at a
  time; another gets 409.

Errors before the first line are ``{"error": "..."}`` with status 400.
"""

import argparse
import json
import sys
import traceback
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from agentzero.track.sam2 import MODEL, Prompt, Tracker, choose_device, free_gpu_bytes

MAX_BODY = 1 << 20
"""Largest request body."""

MAX_COUNT = 1800
"""Most frames in one request (a minute at 30 fps)."""


def parse_request(body: dict) -> dict:
    """Arguments of :meth:`Tracker.track` from a ``/track`` body."""
    video = body.get("video")
    if not isinstance(video, str) or not Path(video).is_file():
        raise ValueError(f"no video file {video!r}")
    start, count = body.get("start"), body.get("count")
    if not isinstance(start, int) or start < 0:
        raise ValueError("start must be a frame number")
    if not isinstance(count, int) or not 1 <= count <= MAX_COUNT:
        raise ValueError(f"count must be 1 to {MAX_COUNT}")
    direction = body.get("direction", "forward")
    if direction not in ("forward", "backward"):
        raise ValueError("direction must be forward or backward")
    device = body.get("device", "auto")
    if device not in ("auto", "cuda", "cpu"):
        raise ValueError("device must be auto, cuda or cpu")
    min_score = float(body.get("min_score", 0.5))
    prompts = []
    for box in body.get("boxes") or []:
        prompt = Prompt(int(box["id"]), *(float(box[k]) for k in "xywh"))
        if prompt.w <= 0 or prompt.h <= 0:
            raise ValueError(f"box {prompt.id} is empty")
        prompts.append(prompt)
    if not prompts:
        raise ValueError("no boxes to follow")
    return {
        "video": video,
        "start": start,
        "count": count,
        "prompts": prompts,
        "direction": direction,
        "min_score": min_score,
        "device": device,
    }


class Handler(BaseHTTPRequestHandler):
    """Answers ``/health`` and ``/track`` for the server's :class:`Tracker`."""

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
            self.reply(200, {"ok": True, **self.server.tracker.status()})
        else:
            self.reply(404, {"error": f"no endpoint {self.path}"})

    def do_POST(self) -> None:
        if self.path != "/track":
            return self.reply(404, {"error": f"no endpoint {self.path}"})
        length = int(self.headers.get("content-length") or 0)
        if length > MAX_BODY:
            return self.reply(400, {"error": "request too large"})
        try:
            args = parse_request(json.loads(self.rfile.read(length)))
        except (ValueError, KeyError, TypeError) as error:
            return self.reply(400, {"error": str(error)})
        tracker = self.server.tracker
        if not tracker.lock.acquire(blocking=False):
            return self.reply(
                409, {"error": "already following; try again when it is done"}
            )
        try:
            tracker.busy = True
            self.stream(tracker, args)
        finally:
            tracker.busy = False
            tracker.lock.release()

    def stream(self, tracker: Tracker, args: dict) -> None:
        """Send the tracker's messages as JSON lines while they come."""
        self.send_response(200)
        self.send_header("content-type", "application/x-ndjson")
        self.send_header("connection", "close")
        self.end_headers()
        self.close_connection = True
        messages = tracker.track(**args)
        try:
            for message in messages:
                self.wfile.write(json.dumps(message).encode() + b"\n")
                self.wfile.flush()
                if message["type"] == "start":
                    self.log_message(
                        "following %d object(s) from frame %d %s on %s (%s)",
                        len(args["prompts"]),
                        args["start"],
                        args["direction"],
                        message["device"],
                        message["reason"],
                    )
                elif message["type"] == "end":
                    self.log_message(
                        "%d frame(s), %s ms per frame, %s",
                        message["frames"],
                        message["ms_per_frame"],
                        message["reason"],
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
    """An HTTP server with a :class:`Tracker`."""

    daemon_threads = True

    def __init__(self, address: tuple[str, int], tracker: Tracker):
        super().__init__(address, Handler)
        self.tracker = tracker


def main() -> None:
    """Command line entry point."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--host", default="127.0.0.1", help="address to listen on")
    parser.add_argument("--port", type=int, default=7340)
    parser.add_argument(
        "--model", default=MODEL, help="SAM 2 checkpoint (transformers format)"
    )
    parser.add_argument(
        "--fit",
        choices=["mask", "prompt"],
        default="mask",
        help="a followed box: its mask's box, or that grown by the margins the prompt drew",
    )
    parser.add_argument(
        "--preload",
        choices=["auto", "cuda", "cpu", "none"],
        default="auto",
        help="load the model at start on this device (auto: the GPU if it has room)",
    )
    args = parser.parse_args()

    tracker = Tracker(args.model, args.fit)
    if args.preload != "none":
        device, reason = choose_device(args.preload, free_gpu_bytes(), 1)
        _, ms = tracker.model(device)
        print(
            f"{args.model} loaded on {device} ({reason}) in {ms:.0f} ms",
            file=sys.stderr,
        )
    server = Server((args.host, args.port), tracker)
    print(f"Following boxes on http://{args.host}:{args.port}", file=sys.stderr)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
