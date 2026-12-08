"""Each job kept as a session folder, as exact training data for vision and 3D
reconstruction later (the user's call of 11-04): ``state.bin`` always, a row every
2 presents; ``actions.jsonl``, what was sent; and ``video-01.mkv`` (NVENC at about
30 game frames a second, full frame) with ``video-01.frames.bin``, each video
frame's ``f``, for evaluation jobs, jobs past :data:`LONG_JOB_S` of game time and 1
in :data:`ONE_IN` of the others, since the long jobs are where the Salmonids vary.
Every job is encoded while it plays, since nobody knows yet how long it will last;
a video not kept goes at the job's end.

``jobs/`` is a link into the nosnap subvolume, and each kept video goes on from
there to the backup pool (:class:`VideoStore`), a link staying in its place, since
this host's disk is nearly full.
"""

import fcntl
import json
import os
import queue
import shutil
import subprocess
import threading
import time
from pathlib import Path

import numpy as np

from agentzero.rl.console import FRAME_BYTES, HEIGHT, WIDTH, Action, Frames
from agentzero.rl.reward import on_screen, reticle_angle
from agentzero.rl.rows import SALMONID_KINDS, Row

LESSER = (0, 1, 2)
BOMB_DROP = 0.1
"""Of a tank at once: a bomb thrown (0.7), which a shot (0.009) never is."""
NEAR_UNITS = 10.0
"""Within this of the player, a lesser Salmonid counts in the share aimed at."""
"""Chum, Cohock, Smallfry in the game's order; any other is a boss."""
LONG_JOB_S = 30.0
ONE_IN = 5
SPOOL_BYTES = 2_000_000_000
"""Local video waiting for the mount, at most: past it no job encodes one."""
SHORT_MARK = "short"
VIDEO_FILE = "video-01.mkv"
FRAMES_FILE = "video-01.frames.bin"
GAME_SETTINGS = {
    "invert_x": False,
    "invert_y": False,
    "motion_controls": True,
    "motion_sensitivity": 4.5,
    "stick_sensitivity": 5.0,
}
"""The save's own, as the user's job on it recorded them."""
PIPE_BYTES = 1 << 20
F_SETPIPE_SZ = 1031


def prepare(link: Path, real: Path) -> Path:
    """``link`` -> ``real``, made once."""
    real.mkdir(parents=True, exist_ok=True)
    if not link.exists():
        link.symlink_to(real, target_is_directory=True)
    return link


class Recorder:
    """A job's video: frames of the socket every 2 presents to NVENC, on a thread
    that skips what it cannot take, so the acting loop never waits for it. NVENC
    takes RGBA as it is, so the conversion costs no CPU."""

    def __init__(self, frames: Frames, path: Path):
        self.frames = frames
        self.numbers: list[int] = []
        self.first_t_ns = 0
        self.stopping = False
        self.process = subprocess.Popen(
            ["ffmpeg", "-loglevel", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgba",
             "-s", f"{WIDTH}x{HEIGHT}", "-r", "30", "-i", "-",
             "-c:v", "h264_nvenc", "-preset", "p2", "-rc", "constqp", "-qp", "32", "-g", "30",
             # Its frames in flight are 8 MB each: 256 MB by default
             "-surfaces", "4", "-delay", "0", "-bf", "0",
             "-an", str(path)],
            stdin=subprocess.PIPE,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            bufsize=0,
        )
        try:
            fcntl.fcntl(self.process.stdin.fileno(), F_SETPIPE_SZ, PIPE_BYTES)
        except OSError:
            pass
        self.thread = threading.Thread(target=self._run, daemon=True, name="rl-video")
        self.thread.start()

    def _run(self) -> None:
        buffer = np.empty((HEIGHT, WIDTH, 4), np.uint8)
        view = memoryview(buffer).cast("B")
        last = -1
        fd = self.process.stdin.fileno()
        while not self.stopping:
            n = self.frames.wait_newer(last + 1, 0.2)
            if n is None:
                continue
            slot = self.frames.slot_of(n)
            if slot is None:
                continue
            t_ns = self.frames.times[slot]
            np.copyto(buffer, self.frames.ring[slot])
            if self.frames.numbers[slot] != n:  # overwritten while copied
                continue
            last = n
            try:
                at = 0
                while at < FRAME_BYTES:
                    at += os.write(fd, view[at:])
            except OSError:
                return
            if not self.numbers:
                self.first_t_ns = t_ns
            self.numbers.append(n)

    def close(self) -> None:
        self.stopping = True
        self.thread.join(3.0)
        try:
            self.process.stdin.close()
        except OSError:
            pass
        try:
            self.process.wait(10.0)
        except subprocess.TimeoutExpired:
            self.process.kill()
            self.process.wait()


class JobLog:
    """One job's folder as it plays."""

    def __init__(self, folder: Path, number: int, frames: Frames, header: bytes, video: bool):
        self.folder = folder
        self.number = number
        folder.mkdir(parents=True, exist_ok=True)
        self.rows = open(folder / "state.bin", "wb", buffering=1 << 16)
        self.rows.write(header)
        self.actions = open(folder / "actions.jsonl", "w", buffering=1 << 16)
        self.started_ms = int(time.time() * 1000)
        self.unix_minus_mono = time.time_ns() - time.monotonic_ns()
        self.recorder = Recorder(frames, folder / VIDEO_FILE) if video else None

    def row(self, row: Row) -> None:
        self.rows.write(row.raw)

    def action(self, row: Row, action: Action, mode: str) -> None:
        self.actions.write(
            json.dumps(
                {
                    "f": row.f,
                    "t_ns": row.t_ns,
                    "mode": mode,
                    "buttons": action.buttons,
                    "left_stick": action.left_stick,
                    "right_stick": action.right_stick,
                    "gyro": action.gyro,
                }
            )
            + "\n"
        )

    def close(self, keep_video: bool, result: dict | None) -> None:
        self.rows.close()
        self.actions.close()
        segments = []
        if self.recorder is not None:
            self.recorder.close()
            video = self.folder / VIDEO_FILE
            if keep_video and self.recorder.numbers:
                numbers = np.array(self.recorder.numbers, "<u4")
                (self.folder / FRAMES_FILE).write_bytes(numbers.tobytes())
                segments.append(
                    {
                        "file": VIDEO_FILE,
                        "start_unix_ms": (self.recorder.first_t_ns + self.unix_minus_mono) // 1_000_000,
                    }
                )
            else:
                video.unlink(missing_ok=True)
        (self.folder / "controller.bin").touch()
        session = {
            "started_at_unix_ms": self.started_ms,
            "stopped_at_unix_ms": int(time.time() * 1000),
            "game_settings": GAME_SETTINGS,
            "controller": {"file": "controller.bin", "frame_size": 80, "frames": 0, "dropped": 0},
            "video": {"fps": 30, "height": HEIGHT, "input": "emulator, RL run", "segments": segments},
            "rl": result,
        }
        temp = self.folder / "session.json.tmp"
        temp.write_text(json.dumps(session))
        temp.replace(self.folder / "session.json")


JUMP_MOTIONS = frozenset({0x98, 0x99, 0x9b, 0xb3, 0xb4, 0xb8})
"""``Jump_St``, ``Jump`` and ``JumpShoot``, squid and human."""


class Measures:
    """What shows the copycat being fixed, per job: the longest ZR hold, shots
    fired, the share of the time moving, how fast the camera turned, jumps; all from
    rows every 2 presents and the buttons held. A job's folder has what it needs to
    make these again."""

    MOVING = 0.05  # units a frame
    INK_SHOT = 0.0005
    BETWEEN_SHOTS = 20  # frames

    def __init__(self, buttons: tuple[str, ...]):
        self.zr = buttons.index("zr")
        self.y = buttons.index("y") if "y" in buttons else None
        self.near_now = False
        self.actions = self.actions_near = self.zr_near = self.y_held = 0
        self.frames = 0
        self.moving = 0
        self.shots = 0
        self.since_ink = self.BETWEEN_SHOTS
        self.jumps = 0
        self.turned = 0.0
        self.hold = 0
        self.longest = 0
        self.before = None
        self.seen: dict[tuple[int, int], int] = {}  # a boss, its kind
        self.hp: dict[tuple[int, int], tuple[int, ...]] = {}
        self.boss_hits: dict[int, int] = {}
        self.boss_kills: tuple[int, ...] = ()
        self.near = 0
        self.within = 0
        self.bombs = 0
        self.pitches: list[float] = []
        self.screens = 0

    def _sight(self, row: Row) -> None:
        """The camera off the horizon, and whether any live Salmonid is on screen."""
        if not row.camera_ok:
            return
        self.pitches.append(abs(float(np.degrees(np.arcsin(np.clip(-row.rotation[2][1], -1.0, 1.0))))))
        self.screens += any(any(h > 0 for h in s.hp) and on_screen(row, s) for s in row.salmonids or ())

    def _aim(self, row: Row) -> None:
        """How often the nearest lesser Salmonid in sight is within 10 degrees of the reticle."""
        p = row.player
        near = [
            s for s in row.salmonids or ()
            if s.kind in LESSER and any(h > 0 for h in s.hp) and np.linalg.norm(s.position - p.position) <= NEAR_UNITS
        ]  # fmt: skip
        self.near_now = bool(near)
        if not near or not row.camera_ok:
            return
        s = min(near, key=lambda s: np.linalg.norm(s.position - p.position))
        v = row.rotation @ (s.position - row.camera_position)
        if v[2] < 0 and abs(v[1] / -v[2]) <= row.tan_half_fov and abs(v[0] / -v[2]) <= row.tan_half_fov * row.aspect:
            self.near += 1
            self.within += np.degrees(reticle_angle(row, s.position)) <= 10.0

    def _bosses(self, row: Row) -> None:
        now = {}
        for s in row.salmonids or ():
            if s.kind in LESSER:
                continue
            key = (s.record, s.activation)
            self.seen[key] = s.kind
            now[key] = s.hp
            for old, new in zip(self.hp.get(key, ()), s.hp):
                if old > 0 and 0 <= new < old:
                    self.boss_hits[s.kind] = self.boss_hits.get(s.kind, 0) + old - new
        self.hp = now

    def row(self, row: Row) -> None:
        self._bosses(row)
        p = row.player
        if p is None:
            return
        self._aim(row)
        self._sight(row)
        self.boss_kills = p.defeats_by_kind
        was = self.before
        self.before = (row.f, p.position.copy(), p.ink, p.motion, -row.rotation[2].copy())
        if was is None:
            return
        f, pos, ink, motion, forward = was
        if ink - p.ink >= BOMB_DROP:
            self.bombs += 1
        step = max(row.f - f, 1)
        self.frames += step
        if np.linalg.norm(p.position - pos) / step > self.MOVING:
            self.moving += step
        # A shot, or a burst: the tank falling after it had not for a moment, whatever
        # the weapon (the splatling's own fields read only for its own action)
        if ink - p.ink > self.INK_SHOT:
            if self.since_ink >= self.BETWEEN_SHOTS:
                self.shots += 1
            self.since_ink = 0
        else:
            self.since_ink += step
        if p.motion in JUMP_MOTIONS and motion not in JUMP_MOTIONS:
            self.jumps += 1
        cos = float(np.clip(np.dot(forward, -row.rotation[2]), -1.0, 1.0))
        if np.isfinite(cos):
            self.turned += float(np.degrees(np.arccos(cos)))

    def action(self, pressed, frames: int = 4) -> None:
        """A decision's buttons, held ``frames`` presents."""
        self.actions += 1
        if self.near_now:
            self.actions_near += 1
            self.zr_near += bool(pressed[self.zr])
        if self.y is not None:
            self.y_held += bool(pressed[self.y])
        if pressed[self.zr]:
            self.hold += frames
            self.longest = max(self.longest, self.hold)
        else:
            self.hold = 0

    def result(self) -> dict:
        seconds = max(self.frames, 1) / 60.0
        seen: dict[str, int] = {}
        for kind in self.seen.values():
            seen[SALMONID_KINDS[kind]] = seen.get(SALMONID_KINDS[kind], 0) + 1
        return {
            "bosses_seen": seen,
            "boss_hits": {SALMONID_KINDS[k]: v for k, v in self.boss_hits.items()},
            "bosses_killed": {
                SALMONID_KINDS[k]: n
                for k, n in enumerate(self.boss_kills)
                if k not in LESSER and n > 0
            },
            "longest_zr_s": round(self.longest / 60.0, 2),
            "shots": self.shots,
            "moving_share": round(self.moving / max(self.frames, 1), 3),
            "camera_deg_s": round(self.turned / seconds, 1),
            "jumps": self.jumps,
            "pitch_median_deg": round(float(np.median(self.pitches)), 1) if self.pitches else 0.0,
            "on_screen_share": round(self.screens / len(self.pitches), 3) if self.pitches else 0.0,
            "bombs": self.bombs,
            "zr_near": round(self.zr_near / self.actions_near, 3) if self.actions_near else 0.0,
            "y_share": round(self.y_held / self.actions, 3) if self.actions else 0.0,
            "near_rows": self.near,
            "within_10": round(self.within / self.near, 3) if self.near else 0.0,
        }


def free_gb(path: Path) -> float:
    """What the storage guard reads of this host."""
    return shutil.disk_usage(path).free / 1e9


class VideoStore:
    """Finished jobs' videos go from their folders, the local spool, to the backup
    pool (a mount that may be slow or gone), and a link stays. All of it on a
    thread of its own, the only one that touches the mount, so nothing it does can
    reach the acting loop: if the mount is gone a video is dropped, and past the
    budget the oldest short jobs' videos go, then no more is kept. It never stops
    the run. :meth:`room` only looks at local numbers."""

    def __init__(self, jobs: Path, root: Path, run: str, budget_file: Path, gb: float, floor_gb: float, say):
        self.jobs = jobs
        self.root = root / run
        self.budget_file = budget_file
        self.gb = gb
        self.floor_gb = floor_gb
        self.say = say
        self.keeping = True
        self.short: list[Path] = []  # on the mount, oldest first
        self.bytes = 0  # on the mount
        self.pending = 0  # local, waiting for the thread
        self.queue: queue.Queue = queue.Queue()
        self.moved = 0
        self.dropped = 0
        threading.Thread(target=self._run, daemon=True, name="rl-video-store").start()
        # What a run stopped before it had moved
        for folder in sorted(p for p in jobs.iterdir() if p.is_dir()):
            video = folder / VIDEO_FILE
            if video.is_file() and not video.is_symlink():
                self.add(folder, long=True)

    def room(self) -> bool:
        """Whether the next job may encode a video at all."""
        return (
            self.keeping
            and self.pending < SPOOL_BYTES
            and free_gb(self.jobs) >= self.floor_gb
        )

    def add(self, folder: Path, long: bool) -> None:
        video = folder / VIDEO_FILE
        if video.exists():
            self.pending += video.stat().st_size
            self.queue.put((folder, long))

    def drain(self, patience_s: float) -> None:
        """A little time for what waits, at the run's end; the rest waits for the next."""
        deadline = time.monotonic() + patience_s
        while self.pending > 0 and time.monotonic() < deadline:
            time.sleep(0.2)

    def _budget(self) -> float:
        try:
            return float(json.loads(self.budget_file.read_text())["video_gb"])
        except (OSError, ValueError, KeyError, TypeError):
            return self.gb

    def _run(self) -> None:
        try:
            self.root.mkdir(parents=True, exist_ok=True)
            for folder in sorted(p for p in self.root.iterdir() if p.is_dir()):
                video = folder / VIDEO_FILE
                if video.exists():
                    self.bytes += video.stat().st_size
                    if (folder / SHORT_MARK).exists():
                        self.short.append(folder)
        except OSError as error:
            self.say(f"the video mount does not read: {error}")
        while True:
            folder, long = self.queue.get()
            video = folder / VIDEO_FILE
            size = video.stat().st_size if video.exists() else 0
            try:
                self._move(folder, long, size)
                self.moved += 1
            except OSError as error:
                self.dropped += 1
                self.say(f"video of {folder.name} dropped: {error}")
                video.unlink(missing_ok=True)
            finally:
                self.pending = max(self.pending - size, 0)

    def _move(self, folder: Path, long: bool, size: int) -> None:
        budget = self._budget() * 1e9
        while self.bytes + size > budget and self.short:
            gone = self.short.pop(0)
            video = gone / VIDEO_FILE
            if video.exists():
                self.bytes -= video.stat().st_size
                video.unlink()
                self.say(f"video of {gone.name} dropped: the budget")
        if self.bytes + size > budget:
            self.keeping = False
            self.say("the video budget is spent: no more video")
            (folder / VIDEO_FILE).unlink(missing_ok=True)
            return
        target = self.root / folder.name
        target.mkdir(parents=True, exist_ok=True)
        video = folder / VIDEO_FILE
        temp = target / (VIDEO_FILE + ".part")
        shutil.copyfile(video, temp)
        temp.replace(target / VIDEO_FILE)
        if not long:
            (target / SHORT_MARK).touch()
            self.short.append(target)
        self.bytes += size
        video.unlink()
        video.symlink_to(target / VIDEO_FILE)


def read_rows(folder: Path) -> list[Row]:
    """A job's rows, from its ``state.bin``."""
    from agentzero.rl.rows import parse_header, parse_row, row_size

    data = (folder / "state.bin").read_bytes()
    layout = parse_header(data[:64])
    rows, at = [], layout.file_header
    while at + 2 <= len(data):
        size = row_size(data[at : at + 2])
        if size == 0 or at + size > len(data):
            break
        rows.append(parse_row(data[at : at + size], layout))
        at += size
    return rows


def measures_of(folder: Path, buttons: tuple[str, ...]) -> dict:
    """:class:`Measures` of a job from its folder."""
    measures = Measures(buttons)
    for row in read_rows(folder):
        measures.row(row)
    for line in (folder / "actions.jsonl").read_text().splitlines():
        action = json.loads(line)
        measures.action([name in action["buttons"] for name in buttons])
    return measures.result()
