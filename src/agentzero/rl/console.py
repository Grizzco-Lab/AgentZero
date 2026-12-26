"""The game as a live environment: the emulator's units, its frames, its state
rows and the controller, each a small class here, none knowing what learns.

One instance of its own, without the lab, with no window on any display and no
sound (``console.sh --no-sound``; ``SDL_VIDEO_DRIVER=dummy`` and an empty
``DISPLAY`` are the script's). Guest memory is read, and written only for a job's
seed and weapons before the jump that starts it (:mod:`agentzero.rl.reset`).
"""

import json
import math
import os
import signal
import socket
import struct
import subprocess
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from agentzero.corpus.youtube import setting
from agentzero.rl.rows import Layout, Row, parse_header, parse_row, row_size

CONSOLE_VAR = "GRIZZCO_CONSOLE_DIR"
"""The variable naming the software console's folder (its sockets, the
emulator's data and home), in the environment or the env file, as Grizzco
Lab reads it."""

E = Path(setting(CONSOLE_VAR) or "~/.local/share/grizzco-console").expanduser()
"""This machine's emulator folder (:data:`CONSOLE_VAR`), as
``$E/console-here.sh`` has it."""

GAME_VAR = "AGENTZERO_GAME"
"""The variable naming the game image the emulator loads (its path), in the
environment or the env file (:func:`agentzero.corpus.youtube.env_file`): the
code names no image of its own."""

PLAYER = "AgentZero"
"""The emulator's profile, which names the player in the game."""


def game(env=None, file: Path | None = None) -> str:
    """The game image the emulator loads (:data:`GAME_VAR`); a RuntimeError
    naming the variable when it is not set."""
    image = setting(GAME_VAR, env, file)
    if not image:
        raise RuntimeError(
            f"no game image: set {GAME_VAR} to the path of the game image the "
            "emulator loads, in the environment or the env file ($PROCON_ENV, "
            "else ~/.config/procon/env)"
        )
    return image


FRAME_MAGIC = b"PCFR"
FRAME_HEADER = struct.Struct("<4s4sIIQQ")
"""A frame on the socket: magic, format, width, height, number, present time."""

WIDTH, HEIGHT = 1920, 1080
FRAME_BYTES = WIDTH * HEIGHT * 4
FRAMES_KEPT = 6
"""Newest frames the reader holds: decisions read 3 of them, 2 presents apart."""


@dataclass
class Paths:
    """Where one console's parts live."""

    procon: Path  # the procon-rs checkout with tools/emulator
    lab: Path  # a grizzco-lab binary with game-state --serve
    proxy: Path  # an emu_proxy binary
    logs: Path
    frames: Path = E / "frames-rl.sock"
    # The running lab's reader too, so the Studio follows a run: a slow or absent
    # lab loses only its own frames, and nothing here depends on it
    lab_frames: Path | None = E / "frames-lab.sock"
    mem: Path = E / "mem.sock"
    unit: str = "grizzco-rl"
    # The lab's [proxy] address; the replay port is the next one
    port: int = 7331
    resolution_scale: str = "0.5"
    vsync: str = "Unbounded"  # a teacher measured at the game's own speed needs Switch
    textures: Path | None = None  # the emulator's texture socket, for a teacher that reads the map of ink
    emulator: str = "ryubing-next3"  # the build whose memory socket can write


class Console:
    """``console.sh`` as a child, which brings ``emu_proxy`` and the emulator up
    as capped units and stops them when told."""

    def __init__(self, paths: Paths):
        self.paths = paths
        self.process: subprocess.Popen | None = None

    def start(self) -> None:
        p = self.paths
        image = game()
        p.logs.mkdir(parents=True, exist_ok=True)
        log = open(p.logs / "console.log", "ab")
        self.process = subprocess.Popen(
            [
                str(p.procon / "tools/emulator/console.sh"),
                "--emulator",
                str(E / p.emulator),
                "--data",
                str(E / "ryu-data"),
                "--home",
                str(E / "home"),
                "--frames",
                f"{p.frames}:{p.lab_frames}" if p.lab_frames else str(p.frames),
                "--mem",
                str(p.mem),
                "--mem-write",
                "--proxy",
                str(p.proxy),
                "--unit",
                p.unit,
                "--port",
                str(p.port),
                "--no-sound",
                "--logs",
                str(p.logs),
                *(("--textures", str(p.textures)) if p.textures else ()),
                "--",
                image,
                "--profile",
                PLAYER,
                "--vsync-mode",
                p.vsync,
                "--resolution-scale",
                p.resolution_scale,
            ],
            stdout=log,
            stderr=log,
            stdin=subprocess.DEVNULL,
            start_new_session=True,
        )

    def alive(self) -> bool:
        return self.process is not None and self.process.poll() is None

    def stop(self, patience_s: float = 15.0) -> None:
        """The script stops its units on SIGTERM; a run killed before this one
        left them, so they are stopped by name too, and the memory is really back."""
        if self.process is not None:
            if self.process.poll() is None:
                self.process.send_signal(signal.SIGTERM)
                try:
                    self.process.wait(patience_s)
                except subprocess.TimeoutExpired:
                    self.process.kill()
                    self.process.wait()
            self.process = None
        for unit in ("emu", "proxy"):
            subprocess.run(
                ["systemctl", "--user", "stop", f"{self.paths.unit}-{unit}.service"],
                check=False,
                stderr=subprocess.DEVNULL,
            )


class Frames:
    """Listens on the frame socket, where the emulator connects (and connects
    again after a restart), and keeps the newest frames in a ring, on a thread
    that sits in ``recv_into`` without the GIL. Only their numbers cross to the
    caller's thread: :meth:`frame` lends a slot's pixels."""

    def __init__(self, path: Path):
        self.path = path
        self.ring = np.zeros((FRAMES_KEPT, HEIGHT, WIDTH, 4), np.uint8)
        self.numbers = [-1] * FRAMES_KEPT
        self.times = [0] * FRAMES_KEPT
        self.formats = [b""] * FRAMES_KEPT
        self.newest = -1  # the ring's slot
        self.condition = threading.Condition()
        self.stopping = False
        self.connected = False
        self.count = 0
        if path.exists() or path.is_symlink():
            path.unlink()
        self.server = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        self.server.bind(str(path))
        self.server.listen(1)
        self.server.settimeout(0.5)
        self.thread = threading.Thread(target=self._run, name="rl-frames", daemon=True)
        self.thread.start()

    def _read_into(self, conn: socket.socket, view: memoryview) -> bool:
        got = 0
        while got < len(view):
            n = conn.recv_into(view[got:])
            if n == 0:
                return False
            got += n
        return True

    def _run(self) -> None:
        header = bytearray(FRAME_HEADER.size)
        while not self.stopping:
            try:
                conn, _ = self.server.accept()
            except TimeoutError:
                continue
            except OSError:
                return
            conn.settimeout(5.0)
            self.connected = True
            # A new run of the emulator counts from 0 again
            with self.condition:
                self.newest = -1
                self.numbers = [-1] * FRAMES_KEPT
            try:
                while not self.stopping:
                    if not self._read_into(conn, memoryview(header)):
                        break
                    magic, fmt, w, h, number, t_ns = FRAME_HEADER.unpack(header)
                    if magic != FRAME_MAGIC or (w, h) != (WIDTH, HEIGHT):
                        raise ValueError(f"not a frame: {magic} {w}x{h}")
                    slot = (self.newest + 1) % FRAMES_KEPT
                    if not self._read_into(conn, memoryview(self.ring[slot]).cast("B")):
                        break
                    self.numbers[slot], self.times[slot] = number, t_ns
                    self.formats[slot] = fmt
                    with self.condition:
                        self.newest = slot
                        self.count += 1
                        self.condition.notify_all()
            except OSError, TimeoutError, ValueError:
                pass
            finally:
                conn.close()
                self.connected = False

    def wait_newer(self, number: int, timeout_s: float) -> int | None:
        """The newest frame's number once it is above ``number``, else None."""
        deadline = time.monotonic() + timeout_s
        with self.condition:
            while self.newest < 0 or self.numbers[self.newest] <= number:
                left = deadline - time.monotonic()
                if left <= 0:
                    return None
                self.condition.wait(left)
            return self.numbers[self.newest]

    def slot_of(self, number: int) -> int | None:
        """The ring's slot holding the newest frame up to ``number``, by its
        number; a slot being written holds an old number until it is whole,
        and the slot after :attr:`newest` may be overwritten any moment, so a
        reader copies within a frame's time."""
        best, best_n = None, -1
        for slot, n in enumerate(self.numbers):
            if best_n < n <= number:
                best, best_n = slot, n
        return best

    def pixels(self, number: int) -> np.ndarray:
        """The pixels of the newest frame up to ``number``; of the oldest there is
        when a slow step let the ring move past it."""
        slot = self.slot_of(number)
        if slot is None:
            slot = min(range(FRAMES_KEPT), key=lambda s: self.numbers[s])
        return self.ring[slot]

    def close(self) -> None:
        self.stopping = True
        self.server.close()
        self.thread.join(2.0)
        if self.path.exists():
            self.path.unlink()


class State:
    """``grizzco-lab game-state --serve`` as a child: a row when asked. The
    process ends with the emulator; :meth:`row` then raises ``OSError``."""

    def __init__(self, lab: Path, mem: Path):
        self.process = subprocess.Popen(
            [str(lab), "game-state", "--socket", str(mem), "--serve"],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            bufsize=0,
        )
        self.lock = threading.Lock()
        self.header_bytes = self._read(64)
        self.layout: Layout = parse_header(self.header_bytes)

    def _read(self, count: int) -> bytes:
        parts = []
        while count > 0:
            part = self.process.stdout.read(count)
            if not part:
                raise OSError("the state reader ended")
            parts.append(part)
            count -= len(part)
        return b"".join(parts)

    def row(self) -> Row | None:
        """The newest row, None when no present came since the last."""
        self.process.stdin.write(b"\n")
        head = self._read(2)
        size = row_size(head)
        if size == 0:
            return None
        return parse_row(head + self._read(size - 2), self.layout)

    def close(self) -> None:
        if self.process.poll() is None:
            self.process.kill()
        self.process.wait()


BUTTONS_ALLOWED = frozenset({"zr", "zl", "b", "a", "r", "y"})
"""All the policy may ever press: never L, Home, Capture, plus, minus, X or the
d-pad (outside lobbies L alone opens Flexlion's menu and toggles things). R is the
sub weapon: a Flyfish can't be killed without it, and only R with L opens the menu."""

STICK_REST = (2100, 1847)
"""The owner's controller's sticks at rest, ``uinput::STICK_REST[0]`` and the
position the proxy holds when no line says otherwise; right stick's rest is
close to it, and the deadzone in the input profile covers the difference."""


@dataclass
class Action:
    """One decision as the controller sees it, in raw units. One with a tilt (``accel``)
    is all there is: of a line mixed with a person's controller the replay port keeps
    that one's accelerometer, and with nobody there it lies flat."""

    buttons: list[str] = field(default_factory=list)
    left_stick: tuple[int, int] | None = None
    right_stick: tuple[int, int] | None = None
    gyro: tuple[int, int, int] | None = None
    accel: tuple[int, int, int] | None = None

    def line(self) -> bytes:
        if not BUTTONS_ALLOWED.issuperset(self.buttons):
            raise ValueError(f"the policy may not press {self.buttons}")
        out: dict = {"buttons": list(self.buttons), "mix": self.accel is None}
        if self.left_stick is not None:
            out["left_stick"] = list(self.left_stick)
        if self.right_stick is not None:
            out["right_stick"] = list(self.right_stick)
        if self.gyro is not None:
            out["gyro"] = list(self.gyro)
        if self.accel is not None:
            out["accel"] = list(self.accel)
        return (json.dumps(out) + "\n").encode()


class Tilt:
    """A controller that its gyro tilts: what its accelerometer reads, and how it turns.

    The game holds the two against each other (559 moments of a game of nods). For a degree
    of the gyro's pitch the camera looks :data:`NOW` up or down at once, and from there it
    comes, by 0.64 of the way a second, to :data:`THEN` for every degree the accelerometer
    says the controller is tilted, 7 degrees below level. A person's does both, 1.86 for one
    over a moment (:data:`TOLD`), and all who tell it a pitch reckon with that. With the
    stand-in's own reading, a controller that lies flat whatever its gyro says, the camera
    went back to level all the while (from 20 degrees down at 8 a second); with one tilted
    as far as the gyro had turned, it went on by as much again as it had been told.

    So that the camera does as it is told and stays there, the gyro turns by as much more as
    it takes, and the accelerometer tells of the tilt at which the camera rests where that
    has brought it."""

    NOW, THEN, TOLD = 1.26, 2.43, 1.86
    G = 4096
    """Raw units per g."""
    UP, DOWN = 45.0, 75.0
    """How far up and down the camera looks at most."""

    def __init__(self):
        self.camera = 0.0  # degrees it was told to look down
        self.rate = 0.0  # degrees a second, since present ``at``
        self.at: int | None = None

    @property
    def angle(self) -> float:
        """Degrees it is tilted about the gyro's pitch axis."""
        return self.camera / self.THEN

    def read(self, rate: float, f: int) -> tuple[int, int, int]:
        """The reading at present ``f``, from which on the pitch told is ``rate``."""
        if self.at is not None:
            turned = self.camera + self.TOLD * self.rate * (f - self.at) / 60.0
            self.camera = min(max(turned, -self.UP), self.DOWN)
        self.at, self.rate = f, rate
        a = math.radians(self.angle)
        return -round(math.sin(a) * self.G), 0, round(math.cos(a) * self.G)

    def upright(self, turn: float) -> tuple[float, float]:
        """The gyro's roll and yaw, degrees a second, as it turns by ``turn`` about the
        upright, as a person does. Turned about its own axis what it is tilted goes into
        roll, and the camera with it back to level."""
        a = math.radians(self.angle)
        return -math.sin(a) * turn, math.cos(a) * turn


class Pad:
    """The replay port, which takes one client at a time. Closing the connection
    gives the controller back."""

    def __init__(self, port: int):
        self.socket = socket.create_connection(("127.0.0.1", port + 1), timeout=3)
        self.socket.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)

    def send(self, action: Action) -> None:
        self.socket.sendall(action.line())

    def neutral(self) -> None:
        self.socket.sendall(b'{"buttons": [], "mix": true}\n')

    def menu(self, buttons: tuple[str, ...]) -> None:
        """Flexlion's keys, for :mod:`agentzero.rl.reset` alone, never the policy."""
        self.socket.sendall((json.dumps({"mix": True, "buttons": list(buttons)}) + "\n").encode())

    def close(self) -> None:
        try:
            self.neutral()
        except OSError:
            pass
        self.socket.close()


def wait_for_socket(path: Path, timeout_s: float) -> bool:
    """The emulator opens its memory socket some seconds after it starts."""
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        if path.exists():
            try:
                probe = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
                probe.connect(str(path))
                probe.close()
                return True
            except OSError:
                pass
        time.sleep(0.25)
    return False


def memory_available_mb() -> int:
    """``MemAvailable``, the number the run stops on."""
    for line in Path("/proc/meminfo").read_text().splitlines():
        if line.startswith("MemAvailable:"):
            return int(line.split()[1]) // 1024
    return 0


def xid_lines(since: str = "1 hour ago") -> list[str]:
    """The kernel's NVIDIA errors: this GPU also drives the desktop."""
    try:
        text = subprocess.run(
            ["journalctl", "-k", "--since", since, "--no-pager", "-o", "short-iso"],
            capture_output=True,
            text=True,
            timeout=20,
        ).stdout
    except OSError, subprocess.TimeoutExpired:
        return []
    return [line for line in text.splitlines() if "NVRM: Xid" in line]


def gpu_memory_free_mb() -> int | None:
    try:
        out = subprocess.run(
            ["nvidia-smi", "--query-gpu=memory.free", "--format=csv,noheader,nounits"],
            capture_output=True,
            text=True,
            timeout=10,
        ).stdout
        return int(out.strip().splitlines()[0])
    except OSError, ValueError, IndexError, subprocess.TimeoutExpired:
        return None
