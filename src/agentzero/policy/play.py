"""Run the policy on a video or a live picture and print the actions it would
send; send them to the Switch only when told twice.

**Sources** (one of):

- ``--video FILE``: any video, sampled at 30 fps from ``--start-s`` to
  ``--end-s`` (as ``agentzero-predict`` does), as fast as the model goes
  (``--realtime`` paces it at 30 fps).
- ``--capture "FFMPEG INPUT"``: anything ffmpeg can open, e.g. ``"-f v4l2
  -i /dev/video0"`` for the capture card (only while the studio does not
  hold it: choose no input there) or ``"-re -i game.mkv"`` to replay a file
  as if live. Frames are scaled to 640 x 360 by ffmpeg.
- ``--preview ws://HOST:PORT/ws``: the studio's live preview (the
  fragmented MP4 its dashboard plays), decoded by ffmpeg. Set the preview
  to 30 fps and at least 360p in the studio.

A live source keeps only the newest frame: when the model falls behind,
frames are skipped (and counted) rather than queued, so the action always
answers the latest picture.

**Each frame** goes through the policy's :class:`~agentzero.policy.model.Stream`
(the per-frame parts once, then the causal transformer over the last 64
tokens) and the newest position's prediction is decoded with the
checkpoint's button thresholds and gyro bias into a replay line
(:func:`agentzero.policy.actions.replay_action`), the camera turn as gyro
alone unless ``--camera components``. The action is the one to
apply ``lead`` frames after the frame (see :mod:`agentzero.policy.actions`).

**Output.** A summary line per second (``--print`` prints every action),
``--record FILE`` writes the actions as a ``.jsonl`` with ``t_ms`` that
the studio's Replay panel plays, and ``--timings FILE`` one JSON line per
frame with the time spent in the model and, for live sources, the frame's
age when its action was ready. At the end, the model's time per frame
(median, 95th percentile, max) and what it would have pressed
(:func:`press_summary`).

**Sending** (``--send HOST:PORT``, the proxy's replay port, 7332): the
policy's action replaces the controller's input while connected (``--mix``
combines them instead: a button pressed on either counts, the stick and gyro
that move more win). Only with ``--yes-control-the-switch`` as well, never
with ``--dry-run``, never from a video file, and for ``--max-seconds`` at
most (60 by default). On exit it sends a neutral action and closes the
connection, which gives the controller back.

Usage::

    uv run agentzero-play --checkpoint runs/policy/NAME/best.pt --video game.mp4
        [--start-s S] [--end-s E] [--dry-run] [--record actions.jsonl]
    uv run agentzero-play --checkpoint runs/policy/NAME/best.pt
        --preview ws://127.0.0.1:8090/ws --dry-run
    uv run agentzero-play --checkpoint runs/policy/NAME/best.pt --capture "-f v4l2
        -i /dev/video0" --send PI:7332 --yes-control-the-switch
"""

import argparse
import base64
import json
import os
import shlex
import socket
import struct
import subprocess
import sys
import threading
import time
from collections.abc import Iterator
from pathlib import Path
from urllib.parse import urlparse

import numpy as np
import torch

from agentzero.data.controller import BUTTON_NAMES
from agentzero.data.dataset import HEIGHT, WIDTH, open_video_file
from agentzero.idm.actions import STICK_CENTER, decode_probabilities, probabilities
from agentzero.idm.predict import FPS, sample_times
from agentzero.policy.actions import (
    GYRO_DPS_PER_LSB,
    camera_as_gyro,
    neutral_action,
    replay_action,
    replay_line,
)
from agentzero.policy.model import Policy, Stream, load_policy

MAX_SEND_S = 60.0
"""Longest the policy controls the Switch unless ``--max-seconds`` says
otherwise."""

CONFIRM_FLAG = "--yes-control-the-switch"
"""The flag ``--send`` needs, so no one sends by accident."""

STICK_PUSHED = 600
"""Raw distance from the centre past which a stick counts as pushed (about
30% of the way)."""


def send_refusal(args: argparse.Namespace) -> str | None:
    """Why ``args`` may not send to the proxy, or None when they may."""
    if args.send is None:
        return None
    if args.dry_run:
        return "--send and --dry-run exclude each other"
    if not args.yes_control_the_switch:
        return f"--send needs {CONFIRM_FLAG}: the policy takes over the controller"
    if args.video is not None:
        return "--send needs a live source (--capture or --preview), not a file"
    return None


# ---------------------------------------------------------------- sources


def video_frames(
    path: Path, start_s: float, end_s: float | None, realtime: bool
) -> Iterator[tuple[torch.Tensor, float]]:
    """Frames of a file at 30 fps as uint8 ``[3, H, W]``, each with the time
    it became available (``time.monotonic``)."""
    decoder = open_video_file(path, HEIGHT, WIDTH)
    meta = decoder.metadata
    times = sample_times(
        meta.begin_stream_seconds, meta.end_stream_seconds, start_s, end_s
    )
    began = time.monotonic()
    for first in range(0, len(times), 32):
        chunk = decoder.get_frames_played_at(times[first : first + 32].tolist()).data
        for i, frame in enumerate(chunk):
            if realtime:
                due = began + (first + i) / FPS
                time.sleep(max(0.0, due - time.monotonic()))
            yield frame, time.monotonic()


class LatestFrame:
    """Raw 640 x 360 RGB frames from an ffmpeg process's stdout, read on a
    thread that keeps only the newest (see the module docs)."""

    def __init__(self, process: subprocess.Popen):
        self.process = process
        self.condition = threading.Condition()
        self.frame: tuple[torch.Tensor, float] | None = None
        self.read = 0
        self.skipped = 0
        self.done = False
        threading.Thread(target=self._read, daemon=True).start()

    def _read(self) -> None:
        size = HEIGHT * WIDTH * 3
        stream = self.process.stdout
        while True:
            # An unbuffered pipe gives what it holds, often less than a frame
            data = read_exact(stream, size)
            if len(data) < size:
                break
            array = np.frombuffer(data, np.uint8).reshape(HEIGHT, WIDTH, 3)
            frame = torch.from_numpy(array.copy()).permute(2, 0, 1)
            with self.condition:
                if self.frame is not None:
                    self.skipped += 1
                self.frame = (frame, time.monotonic())
                self.read += 1
                self.condition.notify()
        with self.condition:
            self.done = True
            self.condition.notify()

    def __iter__(self) -> Iterator[tuple[torch.Tensor, float]]:
        while True:
            with self.condition:
                while self.frame is None and not self.done:
                    self.condition.wait()
                if self.frame is None:
                    return
                frame, self.frame = self.frame, None
            yield frame

    def close(self) -> None:
        self.process.kill()


def ffmpeg_decoder(input_args: list[str], stdin=None) -> subprocess.Popen:
    """An ffmpeg process turning ``input_args`` into raw 640 x 360 RGB
    frames on its stdout, with as little buffering as it allows."""
    command = (
        ["ffmpeg", "-v", "error", "-fflags", "nobuffer", "-flags", "low_delay"]
        + ["-probesize", "32768", "-analyzeduration", "0"]
        + input_args
        + ["-vf", f"scale={WIDTH}:{HEIGHT}", "-fps_mode", "passthrough"]
        + ["-pix_fmt", "rgb24", "-f", "rawvideo", "pipe:1"]
    )
    return subprocess.Popen(command, stdin=stdin, stdout=subprocess.PIPE, bufsize=0)


def read_exact(stream, count: int) -> bytes:
    """``count`` bytes from a socket file, or fewer at its end."""
    data = b""
    while len(data) < count:
        chunk = stream.read(count - len(data))
        if not chunk:
            break
        data += chunk
    return data


def read_ws_frame(stream) -> tuple[bool, int, bytes] | None:
    """One WebSocket frame from a server (RFC 6455, unmasked): ``(fin,
    opcode, payload)``, or None at the end of the stream."""
    head = read_exact(stream, 2)
    if len(head) < 2:
        return None
    fin, opcode = bool(head[0] & 0x80), head[0] & 0x0F
    masked, length = bool(head[1] & 0x80), head[1] & 0x7F
    if length == 126:
        (length,) = struct.unpack(">H", read_exact(stream, 2))
    elif length == 127:
        (length,) = struct.unpack(">Q", read_exact(stream, 8))
    key = read_exact(stream, 4) if masked else None
    payload = read_exact(stream, length)
    if key:
        payload = bytes(b ^ key[i % 4] for i, b in enumerate(payload))
    return fin, opcode, payload


def ws_frame(opcode: int, payload: bytes) -> bytes:
    """A masked client frame (every client frame must be masked)."""
    key = os.urandom(4)
    head = bytes([0x80 | opcode])
    n = len(payload)
    if n < 126:
        head += bytes([0x80 | n])
    elif n < 1 << 16:
        head += bytes([0x80 | 126]) + struct.pack(">H", n)
    else:
        head += bytes([0x80 | 127]) + struct.pack(">Q", n)
    return head + key + bytes(b ^ key[i % 4] for i, b in enumerate(payload))


def binary_messages(url: str) -> Iterator[bytes]:
    """The binary messages of a WebSocket (the studio's ``/ws`` sends the
    preview as binary fragmented MP4 and everything else as text, which is
    skipped); answers pings."""
    parts = urlparse(url)
    sock = socket.create_connection((parts.hostname, parts.port or 80))
    key = base64.b64encode(os.urandom(16)).decode()
    sock.sendall(
        (
            f"GET {parts.path or '/'} HTTP/1.1\r\nHost: {parts.netloc}\r\n"
            "Upgrade: websocket\r\nConnection: Upgrade\r\n"
            f"Sec-WebSocket-Key: {key}\r\nSec-WebSocket-Version: 13\r\n\r\n"
        ).encode()
    )
    stream = sock.makefile("rb")
    status = stream.readline()
    if b" 101 " not in status:
        raise ConnectionError(f"{url}: {status.decode(errors='replace').strip()}")
    while stream.readline() not in (b"\r\n", b""):
        pass
    message, kind = b"", None
    while (frame := read_ws_frame(stream)) is not None:
        fin, opcode, payload = frame
        if opcode == 0x8:  # close
            break
        if opcode == 0x9:  # ping
            sock.sendall(ws_frame(0xA, payload))
            continue
        if opcode in (0x1, 0x2):
            message, kind = payload, opcode
        elif opcode == 0x0:
            message += payload
        if fin and kind == 0x2:
            yield message
    sock.close()


def preview_process(url: str) -> subprocess.Popen:
    """ffmpeg decoding the studio's preview, fed from a thread that copies
    the WebSocket's binary messages into its stdin."""
    process = ffmpeg_decoder(["-f", "mp4", "-i", "pipe:0"], stdin=subprocess.PIPE)

    def feed():
        try:
            for message in binary_messages(url):
                process.stdin.write(message)
                process.stdin.flush()
        except (OSError, ConnectionError) as error:
            print(f"preview: {error}", file=sys.stderr, flush=True)
        finally:
            try:
                process.stdin.close()
            except OSError:
                pass

    threading.Thread(target=feed, daemon=True).start()
    return process


# ---------------------------------------------------------------- the loop


class Sender:
    """The connection to the proxy's replay port."""

    def __init__(self, address: str, mix: bool):
        host, port = address.rsplit(":", 1)
        self.socket = socket.create_connection((host, int(port)), timeout=2.0)
        self.socket.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        self.mix = mix

    def send(self, action: dict) -> None:
        self.socket.sendall((replay_line(action, mix=self.mix) + "\n").encode())

    def close(self) -> None:
        """A neutral action, then the controller is given back."""
        try:
            self.send(neutral_action())
        finally:
            self.socket.close()


def press_summary(actions: list[dict], fps: float = FPS) -> list[str]:
    """What a series of replay actions does, as lines to print: each button
    ever pressed with the share of frames it is held and its presses per
    minute, then how often the left stick is pushed and how fast the camera
    turns (mean absolute gyro pitch and yaw, degrees per second)."""
    if not actions:
        return []
    held, presses, before = {}, {}, set()
    for action in actions:
        now = set(action["buttons"])
        for name in now:
            held[name] = held.get(name, 0) + 1
        for name in now - before:
            presses[name] = presses.get(name, 0) + 1
        before = now
    minutes = len(actions) / fps / 60
    lines = [
        f"{name:8} held {held[name] / len(actions):6.1%} of frames, "
        f"{presses[name] / minutes:5.1f} presses a minute"
        for name in BUTTON_NAMES
        if name in held
    ]
    left = np.array([a["left_stick"] for a in actions], np.float64) - STICK_CENTER
    pushed = np.hypot(left[:, 0], left[:, 1]) > STICK_PUSHED
    rate = np.abs(np.array([a["gyro"] for a in actions], np.float64))
    rate *= GYRO_DPS_PER_LSB
    lines.append(
        f"left stick pushed {pushed.mean():.1%} of frames; camera pitch "
        f"{rate[:, 1].mean():.0f} deg/s, yaw {rate[:, 2].mean():.0f} deg/s on average"
    )
    return lines


def percentiles(values: list[float]) -> str:
    """``median / p95 / max`` of a list of milliseconds."""
    if not values:
        return "-"
    a = np.array(values)
    return (
        f"{np.median(a):.1f} / {np.percentile(a, 95):.1f} / {a.max():.1f} ms"
        " (median / p95 / max)"
    )


def run(
    model: Policy,
    frames: Iterator,
    sender: Sender | None = None,
    record=None,
    timings=None,
    print_actions: bool = False,
    max_seconds: float | None = None,
    live: bool = False,
    camera: str = "gyro",
) -> dict[str, list[float]]:
    """Feed frames through the policy and send, print or record each
    action. ``camera`` ``gyro`` sends the predicted camera turn as gyro
    alone (:func:`~agentzero.policy.actions.camera_as_gyro`; the
    predicted gyro and stick when the policy has no turn head or fit),
    ``components`` the predicted gyro and right stick as they are. Returns
    the model's time per frame and, for live sources, each frame's age when
    its action was ready (ms), and the ``actions``."""
    device = next(model.parameters()).device
    thresholds = model.button_thresholds.cpu().numpy()
    bias = model.gyro_bias.cpu().numpy()
    coef = model.turn_coef.cpu().numpy()
    as_gyro = camera == "gyro" and model.config.turn and not np.isnan(coef).any()
    stream = Stream(model)
    model_ms, age_ms, actions = [], [], []
    began = time.monotonic()
    last_report = began
    for count, (frame, arrived) in enumerate(frames):
        tick = time.monotonic()
        with torch.autocast(device.type, torch.bfloat16):
            outputs = stream.step(frame.to(device, non_blocking=True))
        probs = {k: v[0, 0] for k, v in probabilities(outputs).items()}
        decoded = decode_probabilities(probs, thresholds, bias)
        gyro, sticks = decoded["gyro"], decoded["sticks"]
        if as_gyro:
            gyro, sticks = camera_as_gyro(decoded["turn"], sticks, coef, bias)
        action = replay_action(decoded["buttons"], sticks, gyro)
        actions.append(action)
        ready = time.monotonic()
        model_ms.append((ready - tick) * 1000)
        if live:
            age_ms.append((ready - arrived) * 1000)
        if sender is not None:
            sender.send(action)
        # A file's frames are 1/30 s apart; a live source's when they came
        t_ms = round((arrived - began) * 1000 if live else count * 1000 / FPS)
        if record is not None:
            record.write(replay_line(action, t_ms) + "\n")
        if timings is not None:
            row = {"frame": count, "model_ms": round(model_ms[-1], 2)}
            if live:
                row["age_ms"] = round(age_ms[-1], 2)
            timings.write(json.dumps(row) + "\n")
        if print_actions:
            print(replay_line(action, t_ms), flush=True)
        if ready - last_report >= 1.0 and not print_actions:
            last_report = ready
            print(
                f"{count + 1} frames  model {model_ms[-1]:.1f} ms"
                + (f"  age {age_ms[-1]:.1f} ms" if live else "")
                + f"  {replay_line(action)}",
                flush=True,
            )
        if max_seconds is not None and ready - began > max_seconds:
            print(f"stopping after {max_seconds:.0f} s", flush=True)
            break
    return {"model_ms": model_ms, "age_ms": age_ms, "actions": actions}


def main() -> None:
    """Command line entry point."""
    parser = argparse.ArgumentParser(description="Run the policy on video.")
    parser.add_argument("--checkpoint", type=Path, required=True)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--video", type=Path, help="a video file")
    source.add_argument("--capture", help='ffmpeg input, e.g. "-f v4l2 -i /dev/video0"')
    source.add_argument("--preview", help="the studio's ws://HOST:PORT/ws")
    parser.add_argument("--start-s", type=float, default=0.0, help="video file")
    parser.add_argument("--end-s", type=float, help="video file")
    parser.add_argument("--realtime", action="store_true", help="pace a file at 30 fps")
    parser.add_argument("--dry-run", action="store_true", help="never send")
    parser.add_argument("--send", metavar="HOST:PORT", help="the proxy's replay port")
    parser.add_argument(
        CONFIRM_FLAG, action="store_true", help="really let the policy play"
    )
    parser.add_argument(
        "--mix", action="store_true", help="combine with the controller"
    )
    parser.add_argument(
        "--max-seconds", type=float, help=f"default {MAX_SEND_S:.0f} when sending"
    )
    parser.add_argument(
        "--camera",
        choices=("gyro", "components"),
        default="gyro",
        help="camera turn as gyro alone (default) or predicted gyro and stick",
    )
    parser.add_argument("--record", type=Path, help="actions as a replayable .jsonl")
    parser.add_argument("--timings", type=Path, help="per-frame timings (.jsonl)")
    parser.add_argument("--print", action="store_true", help="print every action")
    parser.add_argument("--cpu", action="store_true")
    args = parser.parse_args()
    if refusal := send_refusal(args):
        parser.error(refusal)

    device = torch.device(
        "cuda" if torch.cuda.is_available() and not args.cpu else "cpu"
    )
    model = load_policy(args.checkpoint, device)
    print(
        f"policy {args.checkpoint}: context {model.config.context} frames, "
        f"lead {model.config.lead} frames, on {device}",
        flush=True,
    )
    process = None
    if args.video is not None:
        frames = video_frames(args.video, args.start_s, args.end_s, args.realtime)
    else:
        if args.capture is not None:
            process = ffmpeg_decoder(shlex.split(args.capture))
        else:
            process = preview_process(args.preview)
        frames = LatestFrame(process)
    sender = None
    max_seconds = args.max_seconds
    if args.send is not None:
        max_seconds = max_seconds or MAX_SEND_S
        sender = Sender(args.send, args.mix)
        print(f"sending to {args.send} for at most {max_seconds:.0f} s", flush=True)
    record = args.record.open("w") if args.record else None
    timings = args.timings.open("w") if args.timings else None
    try:
        result = run(
            model,
            iter(frames),
            sender,
            record,
            timings,
            args.print,
            max_seconds,
            live=process is not None,
            camera=args.camera,
        )
    except KeyboardInterrupt:
        result = None
    finally:
        if sender is not None:
            sender.close()
        if process is not None:
            frames.close()
        for file in (record, timings):
            if file is not None:
                file.close()
    if result:
        print(f"model per frame: {percentiles(result['model_ms'][10:])}")
        if result["age_ms"]:
            print(f"frame age at action: {percentiles(result['age_ms'][10:])}")
        if process is not None:
            print(f"frames read {frames.read}, skipped {frames.skipped}")
        print(f"it would have pressed, over {len(result['actions'])} frames:")
        for line in press_summary(result["actions"]):
            print(f"  {line}")


if __name__ == "__main__":
    main()
