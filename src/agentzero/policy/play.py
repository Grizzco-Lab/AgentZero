"""Run the policy on a video or a live picture and print the actions it would
send; send them to the Switch only when told twice.

**Sources** (one of):

- ``--video FILE``: any video, sampled at 30 fps from ``--start-s`` to
  ``--end-s`` (as ``agentzero-predict`` does), as fast as the model goes;
  ``--realtime`` paces it at 30 fps as if it were live, skipping a frame
  when the next one is due already (as a live source does).
- ``--shared-frames``: the studio's live capture (procon-rs, its
  Predictor's online mode), which holds the capture card: 30 frames a second
  as the card delivers them (YUYV, 1080p or 720p), which the studio writes
  into shared memory (a memfd it passes as file descriptor 3: a header, then
  a ring of slots) with a notice on stdin (:class:`SharedFrames`). No
  ffmpeg, no pipe of pictures and no thread here: the newest notice names
  the frame to take, which goes onto the model's device as it is (through
  pinned memory on a GPU) and is scaled there to 640 x 360 RGB
  (:func:`yuyv_to_rgb`, as training's frames were).
  Where a ``player.json`` lies beside the checkpoint, ``{"command": [...]}``,
  this becomes that program (:func:`other_player`): the same arguments after
  its own, the shared memory and the notices as they are, so whatever speaks
  this command's ``--json`` can play from the studio like a policy.
- ``--capture "FFMPEG INPUT"``: anything ffmpeg can open, e.g. ``"-f v4l2
  -i /dev/video0"`` for the capture card (only while the studio does not
  hold it: choose no input there) or ``"-re -i game.mkv"`` to replay a file
  as if live. Frames are scaled to 640 x 360 by ffmpeg. ffmpeg shares this
  command's stdin, so ``"-f rawvideo ... -i pipe:0"`` reads raw frames
  piped in (the first is dropped: ``-fflags nobuffer`` discards what ffmpeg
  reads while probing its input, so ``seen`` counts from the second).
- ``--preview ws://HOST:PORT/ws``: the studio's live preview (the
  fragmented MP4 its dashboard plays), decoded by ffmpeg. Set the preview
  to 30 fps and at least 360p in the studio.

A live source keeps only the newest frame: when the model falls behind,
frames are skipped (and counted) rather than queued, so the action always
answers the latest picture. Every frame keeps its number in the source
(``seen`` below; the studio's own number for ``--shared-frames``), skipped
ones included.

**Each frame** goes through the policy's :class:`~agentzero.policy.model.Stream`
(the per-frame parts once, then the causal transformer over the last 64
tokens; a policy that reads scene features also runs SigLIP 2's vision
tower on every third frame, :mod:`agentzero.policy.scene`; for a v2 checkpoint :class:`~agentzero.policy.future.FutureStream`:
the predictor, then the IDM's readout) and the newest position's prediction is decoded
into a replay line (:func:`agentzero.policy.actions.replay_action`) with
the checkpoint's gyro bias. Each button is a held state drawn from its
probability (:class:`~agentzero.policy.actions.ButtonSampler`): released,
it is pressed with a per-frame probability that grows with the button's
probability against its press threshold, held, let go with one that grows
as it falls, as often and for as long as the player presses
(``--button-temperature``: lower is steadier, towards the latch; higher
presses more where the probability is low; ``--seed`` repeats the draws);
``--buttons latch`` uses the checkpoint's latch instead (press and release
thresholds, minimum hold; :class:`~agentzero.policy.actions.ButtonLatch`),
which never presses below its threshold. The camera turn goes as gyro
alone unless ``--camera components``, its bins read by their mean unless
``--aim mode`` (the most likely bin) or ``--aim sample`` (a draw; the
sticks drawn too). The left stick's pushes are drawn as well
(:class:`~agentzero.policy.actions.StickSampler`): whether it is pushed is a
held state like a button's, driven by the push mass (one less the
probability of its rest bins), as often and as long as the player pushes,
and its direction is drawn when a push starts and kept while the policy
backs it (``--stick mode`` takes each frame's most likely bin per axis
instead, which rests the stick wherever the policy spreads its push over
directions). Then it goes through a moving average of its vector
(:class:`~agentzero.policy.actions.StickSmoother`, ``--stick-smooth``, 0
for none), so a model torn between directions does not jitter between
them. The action is the one to
apply ``lead`` frames after the frame (see :mod:`agentzero.policy.actions`).

A **plan policy** (a window policy with plans: ev11 on, ev12 and ev13 from
the pixels) commits to its plans (:class:`~agentzero.policy.commit.Committer`):
each step's plan is the best scored (``--select argmax``) or Bidirectional
Decoding's (``--select bid``, ``--bid-rho``, ``--bid-lambda``: the default,
0.97 and 0.5), optionally blended into the last committed one by real-time
chunking's soft mask on its stick and camera (``--soft-mask FRAMES``, none
by default; ``--blend all`` blends the buttons' chances too, which scored
worse), with ``--commit-delay`` frames of the last plan frozen (a prefix
policy is given them as done). The commitment study
(``agentzero.policy.commit``) chose the defaults: BID wavers two thirds
less than the best scored plan at an as good or better 60-frame score;
the soft mask scored best but, with a decision every frame, lags the play
about 0.7 s; ``--select argmax`` plays the best scored plan afresh each
step, as before.

Its buttons and its stick are drawn fairly
(:class:`~agentzero.policy.actions.FairDraws`,
:class:`~agentzero.policy.actions.FairStick`): held as often as their
chances say. The frame policies' odds, which it was played with until 12-25,
turned a push's chance of 0.5 into 11% of the frames: in the emulator's real
waves ev13 moved 32% of the time by them and 59% fairly drawn.

An **event policy** (:mod:`agentzero.policy.events`) runs through its own
stream (:class:`~agentzero.policy.events.EventLive`: the state encoder on
every third frame, the object slots, its own last actions fed back), and
its ZR and left stick come from its hazards and direction head through the
same held-state draws (:class:`~agentzero.policy.events.EventDecoder`, at
``--stick-temperature``); its other buttons, camera and the rest are
decoded as above, with the draws its checkpoint keeps when fitted (the
hazard scales and the other buttons' odds,
:func:`~agentzero.policy.events.save_calibration`).

**Output.** A summary line per second (``--print`` prints every action),
``--record FILE`` writes the actions as a ``.jsonl`` with ``t_ms`` that
the studio's Replay panel plays, and ``--timings FILE`` one JSON line per
frame with the time spent in the model and, for live and paced sources, the
frame's age when its action was ready. At the end, the model's time per
frame (median, 95th percentile, max) and what it would have pressed
(:func:`press_summary`).

``--json`` makes stdout a stream of JSON lines for a program to follow
(the studio's Predictor; everything else goes to stderr), each with an
``event``:

- ``start``, once the model is loaded and the source open: ``checkpoint``,
  ``device``, ``lead`` and ``context`` (frames), ``fps``, ``camera``,
  ``buttons`` and ``button_temperature`` (how buttons are decoded),
  ``stick`` and ``stick_temperature`` (how the left stick is),
  ``live`` and ``target_ms``, how long after a frame's capture the input
  its action stands for is due (``lead`` frames less the setup's video
  delay, see :mod:`agentzero.policy.actions`).
- ``action``, per frame: the prediction as a label of the labels format
  (``frame``, ``valid``, ``buttons``, ``left_stick``, ``right_stick``,
  ``gyro_deg``, ``button_probs``, ``camera_turn``) for ``frame`` = ``seen``
  + ``lead``, the frame whose input it predicts; ``seen``, the number of
  the frame it saw in the source (for a file, frame ``n`` is ``n / 30`` s
  after ``--start-s``); ``send``, the replay line's fields it would send;
  ``model_ms``; ``arrived_ms`` and ``ready_ms``, Unix times (ms) when the
  frame was there (a paced file's frame: when it was due) and when its
  action was ready; ``taken_ns``, ``placed_ns`` and ``ready_ns``, the same
  moments on ``CLOCK_MONOTONIC`` (ns, the clock the studio times its loop
  on): the loop took the frame, the frame was on the model's device, the
  action was ready; ``skipped``, frames skipped so far.
- ``end``: ``frames`` predicted, ``read`` and ``skipped``, and the
  ``model_ms`` and ``age_ms`` percentiles.

**Sending** (``--send HOST:PORT``, the proxy's replay port, 7332): the
policy's action replaces the controller's input while connected (``--mix``
combines them instead, so a person can correct it live: a button pressed on
either counts, and each stick and the gyro are the controller's while it is
pushed past the proxy's deadzone or turned faster than 10 deg/s, else the
policy's; procon-rs ``src/replay.rs``). The studio's Predictor sends through
its own bot instead, which also holds back the d-pad, the special, Home and
Capture and caps each button's press rate. Only with
``--yes-control-the-switch`` as well, never with ``--dry-run``, never from a
video file, and for ``--max-seconds`` at most (60 by default). On exit it
sends a neutral action and closes the connection, which gives the
controller back.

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
import mmap
import os
import queue
import select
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
from torch.nn import functional as F

from agentzero.data.controllable import controllable_mask
from agentzero.data.controller import BUTTON_NAMES
from agentzero.data.dataset import HEIGHT, WIDTH, open_video_file
from agentzero.data.session import load_session
from agentzero.idm.actions import (
    AIMS,
    STICK_CENTER,
    decode_probabilities,
    prediction_labels,
    probabilities,
)
from agentzero.idm.predict import FPS, sample_times
from agentzero.policy.actions import (
    FRAME_MS,
    GYRO_DPS_PER_LSB,
    SAMPLE_TEMPERATURE,
    STICK_SMOOTH,
    VIDEO_DELAY_MS,
    FairDraws,
    FairStick,
    StickSampler,
    StickSmoother,
    camera_as_gyro,
    joint_stick,
    neutral_action,
    replay_action,
    replay_line,
)
from agentzero.policy.chunks import (
    FILL_AFTER_S,
    chunk_frames,
    chunk_later,
    direct_probs,
)
from agentzero.policy.events import WEAPON_CLASSES, ZR, EventDecoder, EventPolicy
from agentzero.policy.future import load_any_policy, stream_for
from agentzero.policy.model import (
    ChunkEnsemble,
    Policy,
    button_latch,
    button_sampler,
    chunk_probabilities,
)

BUTTON_MODES = ("fair", "sample", "latch")
"""How ``--buttons`` turns the buttons' probabilities into presses: held
states that hold as often as their chances say (a plan policy's default,
:class:`~agentzero.policy.actions.FairDraws`), held states drawn by the odds
calibrated on the frame policies (the others' default), or the checkpoint's
latch (live, a policy whose probabilities stay under the press thresholds
where nothing moves never presses there; the draws still do, now and
then)."""

STICK_MODES = ("fair", "sample", "mode")
"""How ``--stick`` reads the left stick's bins: pushed as often as its chance
says, all the way along the plan (a plan policy's default,
:class:`~agentzero.policy.actions.FairStick`), a held push drawn from the
push mass with a direction kept while the policy backs it (the others',
:class:`~agentzero.policy.actions.StickSampler`), or each frame's most
likely bin per axis (the joint head's most likely pair), which rests the
stick wherever the policy spreads its push over directions."""

MAX_SEND_S = 60.0
"""Longest the policy controls the Switch unless ``--max-seconds`` says
otherwise."""

CONFIRM_FLAG = "--yes-control-the-switch"
"""The flag ``--send`` needs, so no one sends by accident."""

STICK_PUSHED = 600
"""Raw distance from the centre past which a stick counts as pushed (about
30% of the way)."""

CPU_THREADS = 4
"""Threads the policy uses on the CPU at most. The CPU is shared when it
runs there (the GPU is busy training; the studio's ffmpeg scales the
frames): with a thread per core, a step took 1.3 s on a 16-thread machine
under such load, with 4 threads 45 ms."""


def send_refusal(args: argparse.Namespace) -> str | None:
    """Why ``args`` may not send to the proxy, or None when they may."""
    if args.send is None:
        return None
    if args.dry_run:
        return "--send and --dry-run exclude each other"
    if not args.yes_control_the_switch:
        return f"--send needs {CONFIRM_FLAG}: the policy takes over the controller"
    if args.video is not None:
        return "--send needs a live source, not a file"
    return None


# ---------------------------------------------------------------- sources


PREFETCH = 64
"""Frames of a video file decoded ahead of the model (about 2 s)."""


class VideoFrames:
    """Frames of a file at 30 fps as uint8 ``[3, H, W]``, each with the time
    it became available (``time.monotonic``) and its number, frame 0 being
    the one shown at ``start_s``. A thread decodes ahead, so decoding in
    chunks never holds the frames up; ``realtime`` hands each frame out at
    its time (1 / 30 s apart) and skips one whose next frame is due already,
    as a live source keeps only the newest (``read`` and ``skipped`` count
    them alike)."""

    def __init__(self, path: Path, start_s: float, end_s: float | None, realtime: bool):
        self.decoder = open_video_file(path, HEIGHT, WIDTH)
        meta = self.decoder.metadata
        self.times = sample_times(
            meta.begin_stream_seconds, meta.end_stream_seconds, start_s, end_s
        )
        self.realtime = realtime
        self.read = 0
        self.skipped = 0

    def _decode(self, frames: queue.Queue) -> None:
        for first in range(0, len(self.times), 32):
            chosen = self.times[first : first + 32].tolist()
            chunk = self.decoder.get_frames_played_at(chosen).data
            for i, frame in enumerate(chunk):
                frames.put((first + i, frame))
        frames.put(None)

    def __iter__(self) -> Iterator[tuple[torch.Tensor, float, int]]:
        frames: queue.Queue = queue.Queue(PREFETCH)
        threading.Thread(target=self._decode, args=(frames,), daemon=True).start()
        began = None
        while (item := frames.get()) is not None:
            index, frame = item
            self.read += 1
            if not self.realtime:
                yield frame, time.monotonic(), index
                continue
            # The clock starts with the first frame, once decoding has begun
            began = time.monotonic() - index / FPS if began is None else began
            due = began + index / FPS
            if time.monotonic() >= due + 1 / FPS:
                self.skipped += 1
                continue
            time.sleep(max(0.0, due - time.monotonic()))
            yield frame, due, index


class LatestFrame:
    """Raw 640 x 360 RGB frames from an ffmpeg process's stdout, read on a
    thread that keeps only the newest (see the module docs), each with the
    time it arrived and its number in the stream."""

    def __init__(self, process: subprocess.Popen):
        self.process = process
        self.condition = threading.Condition()
        self.frame: tuple[torch.Tensor, float, int] | None = None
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
                self.frame = (frame, time.monotonic(), self.read)
                self.read += 1
                self.condition.notify()
        with self.condition:
            self.done = True
            self.condition.notify()

    def __iter__(self) -> Iterator[tuple[torch.Tensor, float, int]]:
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


SHARED_MAGIC = b"PCFRAME1"
"""The first bytes of the studio's shared frames (procon-rs
``src/predictor/online.rs``, ``SharedFrames``), whose layout follows."""

SHARED_HEADER = struct.Struct("<8sIIIIQQ")
"""The shared memory's header: magic, version, slots, the frames' fourcc,
0, bytes from one slot to the next, where slot 0 starts."""

SHARED_VERSION = 2
"""The layout this reader knows."""

YUYV = int.from_bytes(b"YUYV", "little")
"""The frames' fourcc (``V4L2_PIX_FMT_YUYV``): 4:2:2, bytes Y0 U Y1 V."""

SLOT_SEQ_AT = 64
"""Where the slots' numbers start in the header: slot ``i``'s is the ``u64``
at ``64 + 8 * i``, the number of the frame it holds, all ones while the
studio writes it."""

NOTICE = struct.Struct("<QQQQII")
"""A frame's notice on stdin, as the studio writes it once the frame is in
its slot: the frame's number, its slot, when it was captured and when it
was published (``CLOCK_MONOTONIC``, ns), its width and height."""


def yuyv_to_rgb(
    frame: torch.Tensor, size: tuple[int, int] = (HEIGHT, WIDTH)
) -> torch.Tensor:
    """A YUYV frame (uint8 ``[H, 2W]``, on any device) as uint8 RGB ``[3,
    *size]`` on that device, made as training's frames were made from the
    recordings: chroma averaged down pairs of rows to 4:2:0 (the
    recordings' own), each plane scaled with the anti-aliased bilinear
    filter (swscale's ``bilinear``, which torchcodec's ``Resize`` uses; the
    scaled planes match swscale's within 0.04 levels on average), then
    BT.601 limited range to full-range RGB (swscale's choice for untagged
    video). On real frames it comes within 1.6 levels on average of
    torchcodec's own frame of a recording."""
    height, width = frame.shape[0], frame.shape[1] // 2
    yuyv = frame.view(height, width // 2, 4).float()
    y = yuyv[..., 0::2].reshape(1, 1, height, width)
    uv = yuyv[..., 1::2].permute(2, 0, 1)
    uv = ((uv[:, 0::2] + uv[:, 1::2]) / 2)[None]
    y = F.interpolate(y, size, mode="bilinear", antialias=True, align_corners=False)
    uv = F.interpolate(uv, size, mode="bilinear", antialias=True, align_corners=False)
    y = (y[0, 0] - 16) * (255 / 219)
    u = (uv[0, 0] - 128) * (255 / 224)
    v = (uv[0, 1] - 128) * (255 / 224)
    rgb = torch.stack([y + 1.402 * v, y - 0.344136 * u - 0.714136 * v, y + 1.772 * u])
    return rgb.round_().clamp_(0, 255).to(torch.uint8)


class SharedFrames:
    """The studio's frames from shared memory (see the module docs): the
    memfd at ``fd`` holds a header and a ring of slots of YUYV frames, and
    ``notices`` (stdin) gets a :data:`NOTICE` per frame written. Each time
    the model is free, the newest notice names the frame to take; the
    others are skipped (and counted). A frame is copied out of its slot
    (into pinned memory for a GPU ``device``) and checked against the
    slot's number afterwards, so one the studio began to overwrite
    meanwhile is skipped too; :meth:`place` puts it on the model's device
    as RGB. Frames are numbered as the studio numbers them, and ``arrived``
    is when the studio published each, on the same clock as
    ``time.monotonic``."""

    def __init__(self, fd: int = 3, notices: int = 0, device=None):
        self.memory = mmap.mmap(fd, os.fstat(fd).st_size, prot=mmap.PROT_READ)
        magic, version, slots, fourcc, _, slot_bytes, offset = (
            SHARED_HEADER.unpack_from(self.memory)
        )
        if (magic, version, fourcc) != (SHARED_MAGIC, SHARED_VERSION, YUYV):
            raise ValueError(
                f"fd {fd} holds no shared YUYV frames of version {SHARED_VERSION}"
            )
        self.slots, self.slot_bytes, self.offset = slots, slot_bytes, offset
        self.device = torch.device("cpu" if device is None else device)
        # A GPU takes a frame through pinned memory, one copy out of its slot
        self.pinned = (
            torch.empty(slot_bytes, dtype=torch.uint8, pin_memory=True)
            if self.device.type == "cuda"
            else None
        )
        self.notices = notices
        self.pending = b""
        self.read = 0
        self.skipped = 0

    def _newest(self) -> tuple[int, ...] | None:
        """Wait for a notice, then take every other one that came meanwhile:
        the newest, or None once the studio closed the notices."""
        while True:
            data = os.read(self.notices, NOTICE.size * 64)
            if not data:
                return None
            while select.select([self.notices], [], [], 0)[0]:
                more = os.read(self.notices, NOTICE.size * 64)
                if not more:
                    break
                data += more
            data = self.pending + data
            count = len(data) // NOTICE.size
            self.pending = data[count * NOTICE.size :]
            if count:
                self.read += count
                self.skipped += count - 1
                return NOTICE.unpack_from(data, (count - 1) * NOTICE.size)

    def _slot_number(self, slot: int) -> int:
        return struct.unpack_from("<Q", self.memory, SLOT_SEQ_AT + 8 * slot)[0]

    def take(
        self, number: int, slot: int, width: int, height: int
    ) -> torch.Tensor | None:
        """Frame ``number`` (``width`` x ``height`` YUYV) out of ``slot`` as
        uint8 ``[height, 2 * width]``, or None when the slot holds another
        frame by the end of the copy."""
        size = width * height * 2
        if (
            slot >= self.slots
            or size > self.slot_bytes
            or self._slot_number(slot) != number
        ):
            return None
        start = self.offset + slot * self.slot_bytes
        pixels = np.frombuffer(self.memory, np.uint8, size, start)
        if self.pinned is not None:
            frame = self.pinned[:size]
            np.copyto(frame.numpy(), pixels)
        else:
            frame = torch.from_numpy(pixels.copy())
        if self._slot_number(slot) != number:
            return None
        return frame.view(height, width * 2)

    def place(self, frame: torch.Tensor) -> torch.Tensor:
        """A frame of this source on the model's device, uint8 RGB ``[3,
        HEIGHT, WIDTH]``: onto a GPU as it is, then scaled there. Waits for
        the GPU, so that the time taken is the upload's and the scaling's
        (and the pinned memory is free for the next frame)."""
        frame = yuyv_to_rgb(frame.to(self.device, non_blocking=True))
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
        return frame

    def __iter__(self) -> Iterator[tuple[torch.Tensor, float, int]]:
        while (notice := self._newest()) is not None:
            number, slot, _, published_ns, width, height = notice
            frame = self.take(number, slot, width, height)
            if frame is None:
                self.skipped += 1
                continue
            yield frame, published_ns / 1e9, number

    def close(self) -> None:
        self.memory.close()


def ffmpeg_decoder(input_args: list[str], stdin=None) -> subprocess.Popen:
    """An ffmpeg process turning ``input_args`` into raw 640 x 360 RGB
    frames on its stdout, with as little buffering as it allows (``-threads
    1``: ffmpeg's rawvideo encoder is frame threaded, which holds a frame or
    two back)."""
    command = (
        ["ffmpeg", "-v", "error", "-fflags", "nobuffer", "-flags", "low_delay"]
        + ["-probesize", "32768", "-analyzeduration", "0"]
        + input_args
        + ["-vf", f"scale={WIDTH}:{HEIGHT}", "-fps_mode", "passthrough"]
        + ["-threads", "1", "-pix_fmt", "rgb24", "-f", "rawvideo", "pipe:1"]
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
            self.send(neutral_action(self.mix))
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
    shares = held_shares(actions)
    rate = np.abs(np.array([a["gyro"] for a in actions], np.float64))
    rate *= GYRO_DPS_PER_LSB
    lines.append(
        f"left stick pushed {shares['pushed']:.1%} of frames; camera pitch "
        f"{rate[:, 1].mean():.0f} deg/s, yaw {rate[:, 2].mean():.0f} deg/s on average"
    )
    lines.append(
        f"time shooting (ZR) {shares['shooting']:.1%}, in squid form (ZL) "
        f"{shares['squid']:.1%}, swimming (ZL, the stick pushed) {shares['swimming']:.1%}"
    )
    return lines


def held_shares(actions: list[dict]) -> dict[str, float]:
    """The shares of a series of replay actions' frames spent shooting (ZR
    held), in squid form (ZL held), swimming (ZL held with the left stick
    pushed) and with the left stick pushed."""
    if not actions:
        return {}
    left = np.array([a["left_stick"] for a in actions], np.float64) - STICK_CENTER
    pushed = np.hypot(left[:, 0], left[:, 1]) > STICK_PUSHED
    zl = np.array(["zl" in a["buttons"] for a in actions])
    zr = np.array(["zr" in a["buttons"] for a in actions])
    return {
        "shooting": float(zr.mean()),
        "squid": float(zl.mean()),
        "swimming": float((zl & pushed).mean()),
        "pushed": float(pushed.mean()),
    }


def truth_actions(session_dir: Path, video: Path) -> tuple[list[dict], np.ndarray]:
    """The player's actions over a recorded session's segment, as replay
    lines, and bool ``[F]``, the frames with reports where the game follows
    the controller: to compare what a policy run on that segment's video
    would press with what the player pressed."""
    session = load_session(session_dir)
    segment = next(
        s
        for s in session.segments
        if video.name in (s.video.name, s.source.name) or video.stem == s.video.stem
    )
    actions = segment.actions
    frames = len(actions.mask)
    mask = actions.mask & controllable_mask(session.name, segment.video.name, frames)
    lines = [
        replay_action(actions.buttons[n], actions.sticks[n], actions.gyro[n])
        for n in range(frames)
    ]
    return lines, mask


def percentiles(values: list[float]) -> str:
    """``median / p95 / max`` of a list of milliseconds."""
    if not values:
        return "-"
    a = np.array(values)
    return (
        f"{np.median(a):.1f} / {np.percentile(a, 95):.1f} / {a.max():.1f} ms"
        " (median / p95 / max)"
    )


def percentile_values(values: list[float]) -> dict[str, float] | None:
    """``median``, ``p95`` and ``max`` of a list of milliseconds, for
    ``--json``; None for an empty list."""
    if not values:
        return None
    a = np.array(values)
    return {
        "median": round(float(np.median(a)), 2),
        "p95": round(float(np.percentile(a, 95)), 2),
        "max": round(float(a.max()), 2),
    }


def action_event(
    decoded: dict[str, np.ndarray], action: dict, index: int, lead: int
) -> dict:
    """The ``action`` line of ``--json`` (see the module docs) without its
    timings, for the frame numbered ``index`` in its source: the decoded
    prediction as the label of frame ``index + lead``, the frame seen and
    what would be sent."""
    rows = {key: np.asarray(value)[None] for key, value in decoded.items()}
    label = prediction_labels(rows, first_frame=index + lead)[0]
    return {"event": "action", **label, "seen": index, "send": action}


class Filler:
    """A chunked policy's later frames, sent while the next step is late
    (:mod:`agentzero.policy.chunks`, the receding horizon): after each
    step's action, the ``j``-th later frame of its chunk goes out ``j``
    frames after it (and :data:`~agentzero.policy.chunks.FILL_AFTER_S`
    more) unless a newer step's action came first; a policy that keeps up
    with the frames sends its steps' own actions alone. ``send_later`` is
    called with ``lock`` held, which the loop holds while it decides."""

    def __init__(self, lock: threading.Lock, send_later, fps: float = FPS):
        self.wake = threading.Condition(lock)
        self.send_later = send_later
        self.every = 1 / fps
        self.plan = None
        self.closed = False
        self.sent = 0
        self.thread = threading.Thread(target=self._run, name="filler", daemon=True)
        self.thread.start()

    def set(self, later, count: int, ready: float, step: dict) -> None:
        """The newest step's chunk: ``later()`` gives its ``count`` later
        frames (read only once one is due, so a model that keeps up never
        reads them), and when its action went out; call with the lock
        held."""
        plan = {"later": later, "count": count, "ready": ready, "step": step}
        self.plan = plan | {"next": 1}
        self.wake.notify()

    def close(self) -> None:
        with self.wake:
            self.closed = True
            self.wake.notify()
        self.thread.join(timeout=1.0)

    def _run(self) -> None:
        with self.wake:
            while not self.closed:
                plan = self.plan
                if plan is None or plan["next"] > plan["count"]:
                    self.wake.wait()
                    continue
                j = plan["next"]
                due = plan["ready"] + j * self.every + FILL_AFTER_S
                wait = due - time.monotonic()
                if wait > 0:
                    self.wake.wait(wait)
                    continue
                plan["next"] = j + 1
                if callable(plan["later"]):  # the chunk's frames, read once
                    plan["later"] = plan["later"]()
                    plan["count"] = min(plan["count"], len(plan["later"]))
                    if j > plan["count"]:
                        continue
                self.send_later(plan["later"][j - 1], plan["step"], j)
                self.sent += 1


def run(
    model: Policy,
    frames,
    sender: Sender | None = None,
    record=None,
    timings=None,
    print_actions: bool = False,
    max_seconds: float | None = None,
    live: bool = False,
    camera: str = "gyro",
    paced: bool | None = None,
    events=None,
    log=None,
    aim: str = "mean",
    stream=None,
    button_mode: str | None = None,
    temperature: float = SAMPLE_TEMPERATURE,
    stick_smooth: float = STICK_SMOOTH,
    seed: int | None = None,
    stick_mode: str | None = None,
    stick_temperature: float = SAMPLE_TEMPERATURE,
) -> dict[str, list[float]]:
    """Feed frames through the policy and send, print or record each
    action. ``frames`` yields ``(frame, arrived, index)``: the frame, when
    it became available (``time.monotonic``) and its number in the source;
    it may count ``skipped`` frames. ``camera`` ``gyro`` sends the
    predicted camera turn as gyro alone
    (:func:`~agentzero.policy.actions.camera_as_gyro`; the predicted gyro
    and stick when the policy has no turn head or fit), ``components`` the
    predicted gyro and right stick as they are. ``events``, a text stream,
    gets each frame's ``action`` line (``--json``), ``log`` the lines for
    people (stdout by default). ``aim`` reads the camera turn and gyro bins
    by their mean, mode or a draw (:data:`~agentzero.idm.actions.AIMS`).
    ``button_mode`` ``fair`` (a plan policy's unless given) holds each button
    as often as its chance says (:class:`~agentzero.policy.actions.FairDraws`),
    ``sample`` (the others') draws each button's presses and releases at
    ``temperature`` (:class:`~agentzero.policy.actions.ButtonSampler`, over
    the frames since the last one seen), ``latch`` uses the checkpoint's
    latch (:data:`BUTTON_MODES`). ``stick_smooth``, the newest frame's
    weight in the left stick's moving average
    (:class:`~agentzero.policy.actions.StickSmoother`; 0 for none).
    ``stick_mode`` ``fair`` pushes it as often as its chance says
    (:class:`~agentzero.policy.actions.FairStick`), ``sample`` draws its pushes
    (:class:`~agentzero.policy.actions.StickSampler`, over the frames since
    the last one seen) at ``stick_temperature``, ``mode`` takes its most
    likely bins (:data:`STICK_MODES`). ``seed`` seeds the draws (buttons, the stick,
    and the bins with ``aim`` ``sample``).
    ``stream``: the policy's :func:`~agentzero.policy.future.stream_for`,
    made here unless given (``main`` makes it before announcing the start:
    a scene policy loads its image model then).
    Returns the model's time per frame and, for
    live and ``paced`` sources (live ones by default), each frame's age
    when its action was ready (ms), and the ``actions``."""
    paced = live if paced is None else paced
    log = sys.stdout if log is None else log
    device = next(model.parameters()).device
    thresholds = model.button_thresholds.cpu().numpy()
    bias = model.gyro_bias.cpu().numpy()
    coef = model.turn_coef.cpu().numpy()
    as_gyro = camera == "gyro" and model.config.turn and not np.isnan(coef).any()
    lead = model.config.lead
    rng = np.random.default_rng(seed)
    usual = "fair" if getattr(model.config, "plans", 0) else "sample"
    button_mode, stick_mode = button_mode or usual, stick_mode or usual
    sampled = button_mode != "latch"
    if button_mode == "fair":
        buttons = FairDraws(len(thresholds), rng)
    elif sampled:
        buttons = button_sampler(model, temperature, rng)
    else:
        buttons = button_latch(model)
    smoother = StickSmoother(stick_smooth, turns=stick_mode == "fair")
    pushes = None
    if stick_mode == "fair":
        pushes = FairStick(rng)
    elif stick_mode == "sample":
        pushes = StickSampler(temperature=stick_temperature, rng=rng)
    held = None
    direct = isinstance(model, EventPolicy) and bool(model.config.direct)
    if isinstance(model, EventPolicy) and not direct:  # ZR and moving: hazards
        held = EventDecoder(1, model.hazard_scales, stick_temperature, rng=rng)
    stream = stream_for(model) if stream is None else stream
    chunk = getattr(model.config, "chunk", 1)
    ensemble = ChunkEnsemble(chunk) if chunk > 1 else None
    # A source may put its frames on the device itself (converting them)
    place = getattr(frames, "place", None)
    model_ms, age_ms, actions = [], [], []
    last = {"target": None}
    began = time.monotonic()
    # Monotonic times as Unix ms, the clock the studio reads
    unix = time.time() - began
    last_report = began
    # The draws' state, shared with the filler of a chunked policy
    lock = threading.Lock()

    def decide(probs, hazards, direction, target, turn_px=None):
        """One frame's action from its probabilities, the draws carried on
        over the frames since the last action's (skipped ones too)."""
        gap = 1 if last["target"] is None else max(1, target - last["target"])
        last["target"] = target
        if "turn_px" in probs:  # a direct chunk's camera motion, as it is
            probs = dict(probs)
            turn_px = probs.pop("turn_px")
        decoded = decode_probabilities(probs, thresholds, bias, aim=aim, rng=rng)
        if turn_px is not None:  # a maneuver's frame: its turn as it is
            decoded["turn"] = np.asarray(turn_px, np.float32)
        if sampled:
            decoded["buttons"] = buttons.step(probs["buttons"], gap)
        else:
            decoded["buttons"] = buttons.step(probs["buttons"])
        if held is not None:
            zr, stick = held.step(hazards, direction, gap)
            decoded["buttons"][ZR] = zr[0]
            decoded["sticks"][:2] = stick[0]  # smoothed by the decoder
        elif pushes is not None:
            decoded["sticks"][:2] = pushes.step(joint_stick(probs), gap)
        if held is None:
            decoded["sticks"] = smoother.step(decoded["sticks"])
        gyro, sticks = decoded["gyro"], decoded["sticks"]
        if as_gyro:
            gyro, sticks = camera_as_gyro(decoded["turn"], sticks, coef, bias)
        return decoded, replay_action(decoded["buttons"], sticks, gyro)

    def emit(decoded, action, step: dict, offset: int = 0) -> None:
        """Send, write and record an action: the step's own (``offset`` 0)
        or a later frame of its chunk."""
        actions.append(action)
        ready = time.monotonic()
        if sender is not None:
            sender.send(action)
        if events is not None:
            row = action_event(decoded, action, step["index"], lead + offset) | {
                "model_ms": round(step["model_ms"], 2),
                "arrived_ms": round((step["arrived"] + unix) * 1000, 2),
                "ready_ms": round((ready + unix) * 1000, 2),
                "taken_ns": round(step["tick"] * 1e9),
                "placed_ns": round(step["placed"] * 1e9),
                "ready_ns": round(ready * 1e9),
                "skipped": getattr(frames, "skipped", 0),
            }
            if offset:
                row["offset"] = offset
            events.write(json.dumps(row, separators=(",", ":")) + "\n")
            events.flush()
        if record is not None:
            # A file's frames are 1/30 s apart; a live source's when they came
            if live:
                t_ms = round((ready - began) * 1000 if offset else step["t_ms"])
            else:
                t_ms = round((step["index"] + offset) * 1000 / FPS)
            record.write(replay_line(action, t_ms) + "\n")

    def send_later(frame: dict, step: dict, offset: int) -> None:
        """A later frame of the newest chunk, while the next step is late."""
        if "probs" in frame:  # a direct chunk's frame: a frame policy's
            decoded, action = decide(
                frame["probs"], None, None, step["index"] + lead + offset
            )
            emit(decoded, action, step, offset)
            return
        probs = step["probs"] | {"buttons": frame["buttons"]}
        if "turn" in frame:
            probs["turn"] = frame["turn"]
        decoded, action = decide(
            probs,
            frame["hazards"][None],
            frame["direction"][None],
            step["index"] + lead + offset,
            frame.get("turn_px"),
        )
        emit(decoded, action, step, offset)

    filler = None
    if paced and (held is not None or direct) and chunk_frames(model.config):
        filler = Filler(lock, send_later)
    try:
        for count, (frame, arrived, index) in enumerate(frames):
            tick = time.monotonic()
            frame = place(frame) if place else frame.to(device, non_blocking=True)
            placed = time.monotonic()
            with torch.autocast(device.type, torch.bfloat16):
                if held is None and getattr(stream, "indexed", False):
                    outputs = stream.step(frame, index=index)  # its frames' numbers
                elif held is None:
                    outputs = stream.step(frame)
                else:  # the own actions it decoded last
                    with lock:
                        own = held.features()[0]
                    outputs = stream.step(frame, own)
            if direct:  # its chunk's first frame, as a frame policy's
                probs = direct_probs(outputs, 0, bool(model.config.totals))
            elif ensemble is not None:  # a chunking policy: temporal ensembling
                chunked = chunk_probabilities(outputs, model.config.turn)
                probs = ensemble({k: v[0, 0] for k, v in chunked.items()})
            else:
                probs = {k: v[0, 0] for k, v in probabilities(outputs).items()}
            hazards = direction = None
            if held is not None:
                hazards = torch.sigmoid(outputs["hazards"][0].float()).cpu().numpy()
                direction = torch.softmax(outputs["direction"][0].float(), -1)
                direction = direction.cpu().numpy()
            with lock:
                decoded, action = decide(probs, hazards, direction, index + lead)
                ready = time.monotonic()
                model_ms.append((ready - tick) * 1000)
                if paced:
                    age_ms.append((ready - arrived) * 1000)
                t_ms = round((arrived - began) * 1000 if live else index * 1000 / FPS)
                step = {
                    "index": index,
                    "model_ms": model_ms[-1],
                    "arrived": arrived,
                    "tick": tick,
                    "placed": placed,
                    "t_ms": t_ms,
                    "probs": probs,
                }
                emit(decoded, action, step)
                if filler is not None:  # the frames until the next step
                    filler.set(
                        lambda outputs=outputs: chunk_later(model, outputs),
                        chunk_frames(model.config) - 1,
                        ready,
                        step,
                    )
            if timings is not None:
                row = {"frame": index, "model_ms": round(model_ms[-1], 2)}
                if paced:
                    row["age_ms"] = round(age_ms[-1], 2)
                timings.write(json.dumps(row) + "\n")
            if print_actions:
                print(replay_line(action, t_ms), file=log, flush=True)
            if ready - last_report >= 1.0 and not print_actions:
                last_report = ready
                print(
                    f"{count + 1} frames  model {model_ms[-1]:.1f} ms"
                    + (f"  age {age_ms[-1]:.1f} ms" if paced else "")
                    + f"  {replay_line(action)}",
                    file=log,
                    flush=True,
                )
            if max_seconds is not None and ready - began > max_seconds:
                print(f"stopping after {max_seconds:.0f} s", file=log, flush=True)
                break
    finally:
        if filler is not None:
            filler.close()
    return {"model_ms": model_ms, "age_ms": age_ms, "actions": actions}


def other_player(checkpoint: Path) -> list[str] | None:
    """The command of the program that plays in the policy's place, as the
    ``player.json`` beside the checkpoint names it; None without one."""
    named = checkpoint.with_name("player.json")
    if not named.is_file():
        return None
    return [str(part) for part in json.loads(named.read_text())["command"]]


def main() -> None:
    """Command line entry point."""
    parser = argparse.ArgumentParser(description="Run the policy on video.")
    parser.add_argument("--checkpoint", type=Path, required=True)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--video", type=Path, help="a video file")
    source.add_argument("--capture", help='ffmpeg input, e.g. "-f v4l2 -i /dev/video0"')
    source.add_argument("--preview", help="the studio's ws://HOST:PORT/ws")
    source.add_argument(
        "--shared-frames",
        action="store_true",
        help="the studio's frames: shared memory at fd 3, notices on stdin",
    )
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
    parser.add_argument(
        "--aim",
        choices=AIMS,
        default="mean",
        help="read the turn and gyro bins by their mean (default), most likely "
        "bin, or a draw",
    )
    parser.add_argument(
        "--buttons",
        choices=BUTTON_MODES,
        help="hold each button as often as its chance says (fair: a plan "
        "policy's default), draw its presses and releases by the frame "
        "policies' odds (sample: the others') or press through the "
        "checkpoint's latch",
    )
    parser.add_argument(
        "--button-temperature",
        type=float,
        default=SAMPLE_TEMPERATURE,
        metavar="T",
        help=f"the draws' temperature (default {SAMPLE_TEMPERATURE}): lower is "
        "steadier and closer to the latch, higher presses more where the "
        "probabilities are low",
    )
    parser.add_argument(
        "--stick",
        choices=STICK_MODES,
        help="push the left stick as often as its chance says (fair: a plan "
        "policy's default), draw its pushes, held, from the push mass by the "
        "frame policies' odds (sample: the others') or take each frame's most "
        "likely bins",
    )
    parser.add_argument(
        "--stick-temperature",
        type=float,
        default=SAMPLE_TEMPERATURE,
        metavar="T",
        help=f"the stick draws' temperature (default {SAMPLE_TEMPERATURE}): higher "
        "pushes more where the policy is unsure (3 follows the push mass as "
        "loosely as your own pushes do)",
    )
    parser.add_argument("--seed", type=int, help="repeat the same draws")
    parser.add_argument(
        "--stick-smooth",
        type=float,
        default=STICK_SMOOTH,
        metavar="WEIGHT",
        help="the newest frame's weight in the left stick's moving average "
        f"(default {STICK_SMOOTH}, about 60 ms; 0 turns it off)",
    )
    parser.add_argument("--record", type=Path, help="actions as a replayable .jsonl")
    parser.add_argument("--timings", type=Path, help="per-frame timings (.jsonl)")
    parser.add_argument("--print", action="store_true", help="print every action")
    parser.add_argument(
        "--json", action="store_true", help="JSON lines on stdout (see the docs)"
    )
    parser.add_argument(
        "--truth",
        type=Path,
        help="the session of --video: compare with the player's presses",
    )
    parser.add_argument(
        "--weapon",
        help="the weapon class in hand (an event policy with experts: its "
        "expert; none: the shared trunk alone; one reading the class: that "
        "class, else unknown)",
    )
    parser.add_argument(
        "--select",
        choices=("argmax", "bid"),
        default="bid",
        help="a plan policy's plan each step: Bidirectional Decoding's, the one "
        "that keeps on with the last committed plan best (default: two thirds "
        "less wavering, the 60-frame score as good or better), or the best "
        "scored (argmax, as before; agentzero.policy.commit)",
    )
    parser.add_argument(
        "--bid-rho",
        type=float,
        default=0.97,
        help="--select bid: the weight a frame further into the overlap",
    )
    parser.add_argument(
        "--bid-lambda",
        type=float,
        default=0.5,
        help="--select bid: the weight of a plan's -log softmax(score) (0.5: "
        "better than the best scored on ev11-top's and ev12-motion's 60-frame "
        "score, two thirds less wavering)",
    )
    parser.add_argument(
        "--soft-mask",
        type=int,
        metavar="FRAMES",
        default=0,
        help="blend the last committed plan into the new one over this many "
        "frames (real-time chunking's soft mask; 0, the default: none). With a "
        "decision every frame, 60 gives each new one about 5%% of the frame it "
        "sends (the best 60-frame score with the best scored plan, but a lag of "
        "about 0.7 s); 30 halves that",
    )
    parser.add_argument(
        "--blend",
        choices=("plan", "all"),
        default="plan",
        help="--soft-mask: blend the plan alone (stick and camera; default) or its "
        "buttons' chances too",
    )
    parser.add_argument(
        "--commit-delay",
        type=int,
        default=0,
        help="frames of the last committed plan that run before a new one takes "
        "over (a prefix policy is given them as done; 0 none)",
    )
    parser.add_argument("--cpu", action="store_true")
    args = parser.parse_args()
    if refusal := send_refusal(args):
        parser.error(refusal)
    if not 0 <= args.stick_smooth <= 1:
        parser.error("--stick-smooth takes a weight from 0 to 1")
    if args.button_temperature <= 0:
        parser.error("--button-temperature must be above 0")
    if args.stick_temperature <= 0:
        parser.error("--stick-temperature must be above 0")
    if args.shared_frames and (command := other_player(args.checkpoint)):
        os.execvp(command[0], [*command, *sys.argv[1:]])
    # With --json, stdout is for a program; people read stderr
    log = sys.stderr if args.json else sys.stdout

    device = torch.device(
        "cuda" if torch.cuda.is_available() and not args.cpu else "cpu"
    )
    if device.type == "cpu":
        torch.set_num_threads(min(torch.get_num_threads(), CPU_THREADS))
    model = load_any_policy(args.checkpoint, device)
    print(
        f"policy {args.checkpoint}: context {model.config.context} frames, "
        f"lead {model.config.lead} frames, on {device}; buttons "
        + (
            f"drawn at temperature {args.button_temperature:g}"
            if args.buttons == "sample"
            else "through the latch"
        ),
        file=log,
        flush=True,
    )
    process = None
    live = args.video is None
    if args.video is not None:
        frames = VideoFrames(args.video, args.start_s, args.end_s, args.realtime)
    elif args.shared_frames:
        frames = SharedFrames(device=device)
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
        print(
            f"sending to {args.send} for at most {max_seconds:.0f} s",
            file=log,
            flush=True,
        )
    record = args.record.open("w") if args.record else None
    timings = args.timings.open("w") if args.timings else None
    events = sys.stdout if args.json else None
    stream = stream_for(model)  # a scene policy loads SigLIP here, not mid-play
    if hasattr(stream, "mode"):  # a pixel policy's committed plans
        from agentzero.policy.commit import Mode

        stream.mode = Mode(
            args.select,
            args.select,
            args.bid_rho,
            args.bid_lambda,
            args.commit_delay,
            args.soft_mask > 0,
            args.soft_mask,
            blend=args.blend,
        )
    if args.weapon:  # the expert of the weapon in hand, or its class as an input
        experts = tuple(getattr(model.config, "experts", ()))
        if not experts and getattr(model.config, "weapon_input", False):
            experts = WEAPON_CLASSES
        if args.weapon not in experts:
            raise SystemExit(f"--weapon: the policy's classes are {experts or 'none'}")
        stream.weapon = experts.index(args.weapon)
    if events is not None:
        start = {
            "event": "start",
            "checkpoint": str(args.checkpoint),
            "device": device.type,
            "lead": model.config.lead,
            "context": model.config.context,
            "fps": FPS,
            "camera": args.camera,
            "buttons": args.buttons,
            "button_temperature": args.button_temperature,
            "stick": args.stick,
            "stick_temperature": args.stick_temperature,
            "live": live,
            "target_ms": round(model.config.lead * FRAME_MS - VIDEO_DELAY_MS, 2),
        }
        if hasattr(stream, "mode"):  # how a pixel policy commits to its plans
            start |= {
                "select": args.select,
                "commit_delay": args.commit_delay,
                "soft_mask": args.soft_mask,
                "blend": args.blend,
            }
        events.write(json.dumps(start) + "\n")
        events.flush()
    try:
        result = run(
            model,
            frames,
            sender,
            record,
            timings,
            args.print,
            max_seconds,
            live=live,
            camera=args.camera,
            aim=args.aim,
            stream=stream,
            button_mode=args.buttons,
            temperature=args.button_temperature,
            stick_smooth=args.stick_smooth,
            stick_mode=args.stick,
            stick_temperature=args.stick_temperature,
            seed=args.seed,
            paced=live or args.realtime,
            events=events,
            log=log,
        )
    except KeyboardInterrupt:
        result = None
    finally:
        if sender is not None:
            sender.close()
        if live:
            frames.close()
        for file in (record, timings):
            if file is not None:
                file.close()
    if result:
        print(f"model per frame: {percentiles(result['model_ms'][10:])}", file=log)
        if result["age_ms"]:
            ages = percentiles(result["age_ms"][10:])
            print(f"frame age at action: {ages}", file=log)
        print(f"frames read {frames.read}, skipped {frames.skipped}", file=log)
        print(f"it would have pressed, over {len(result['actions'])} frames:", file=log)
        for line in press_summary(result["actions"]):
            print(f"  {line}", file=log)
        if args.truth is not None and args.video is not None:
            player, mask = truth_actions(args.truth, args.video)
            count = min(len(mask), len(result["actions"]))
            kept = np.flatnonzero(mask[:count])
            minutes = len(kept) / FPS / 60
            print(
                f"over the {len(kept)} frames the game follows ({minutes:.1f} min):",
                file=log,
            )
            for who, lines in (("policy", result["actions"]), ("the player", player)):
                print(f"  {who}:", file=log)
                for line in press_summary([lines[n] for n in kept]):
                    print(f"    {line}", file=log)
        if events is not None:
            end = {
                "event": "end",
                "frames": len(result["actions"]),
                "read": frames.read,
                "skipped": frames.skipped,
                "model_ms": percentile_values(result["model_ms"][10:]),
                "age_ms": percentile_values(result["age_ms"][10:]),
                "held": held_shares(result["actions"]),
            }
            events.write(json.dumps(end) + "\n")
            events.flush()


if __name__ == "__main__":
    main()
