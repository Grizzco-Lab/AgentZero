"""What a recorded session would have earned: the reward table (:mod:`agentzero.rl.reward`)
over a session's ``state.bin``, as the RL loop walks a job (``train2.episode``), for a
person who plays with the Studio's Record button.

A step is taken every :data:`FRAMES_A_ROW` presents, with ``zr`` and the left stick as
they were at the row before it, from ``controller.bin`` by time. A folder RL wrote
(``session.json`` with ``rl``) holds the rows its loop read and an empty
``controller.bin``, so there every row is a step and the input comes from
``actions.jsonl``, which is what lets a total be compared with that job's
``reward`` in ``episodes.jsonl``.

A session may hold several jobs and time between them. A job counts from the hand-over,
the moment the player can act (:func:`handed_over`, the reset's own rule), to its
end: a death, the result room, or its memory gone. Outside a job nothing counts.

Two files go into the session folder, each replaced whole:

- ``reward.jsonl``, a line per event: ``event``, ``value``, ``f``, ``job``, ``wave``
  (from 1, as the HUD counts), ``segment`` and ``frame`` (the video file and its
  frame showing ``f``, through ``<segment>.frames.bin``; null when no video has it).
- ``reward.json``: ``table`` (:data:`~agentzero.rl.reward.TABLE_VERSION`), ``total``,
  ``by_event``, ``by_wave``, ``jobs``, and for the page the discrete events as
  ``marks``, the running total at points of each video as ``curve``, and each wave's
  own running total as ``waves`` (``points``: ``[f, total, segment index, frame]``, the
  index into ``segments``).

The picture lags a row by about 1.5 presents (``gameplay_data::state``); a frame here
is simply the first of the video whose number is at or after the row's.

With ``--live`` it follows the game instead, for as long as a console runs: the same
walk over rows asked of ``grizzco-lab game-state --serve``, with the controller from the
frame stream, written as the ``live.json`` the Studio's overlay reads (``train.Live``'s
format). Every event of the table counts live too. ``tools/emulator/console.sh --also``
starts it with the console and stops it with it.
"""

import argparse
import json
import os
import socket
import struct
import sys
import threading
import time
from collections import Counter, deque
from collections.abc import Iterator
from dataclasses import dataclass, field
from pathlib import Path

import gameplay_data as gd
import numpy as np

from agentzero.rl import reward as W
from agentzero.rl.console import STICK_REST, State
from agentzero.rl.reset import ENTRY_MOTIONS, MOTIONS_OF_RESULT
from agentzero.rl.rows import UNKNOWN_I16, Row, parse_header, parse_row, row_size

FRAMES_A_ROW = 2
"""RL's step (``train2.FRAMES_A_ROW``): 30 a second of the game's 60."""

STICK_FULL = 1500
"""Raw units from a stick's rest to its full push (``train.STICK_FULL``, which a test
holds this to; ``train`` itself loads the model's whole world)."""

FIRST_TIMER = 6000
"""A wave's timer at its start, in frames."""

MEMORY_GONE_FRAMES = 60
"""A job's memory unread for this long has ended: one row can miss it."""

MARKED = frozenset(
    {
        "egg_delivered",
        "egg_lost",
        "death",
        "boss_kill",
        "cohock_kill",
        "chum_kill",
        "smallfry_kill",
        "volley_survived",
    }
)
"""The events that are moments, marked on the page's scrubber; the rest come in nearly
every step, or in hundreds (a pickup is marked by what becomes of it)."""

CURVE_EVERY_FRAMES = 30
"""A point of the running total every half a second of game."""

STATE_FILE = "state.bin"
EVENTS_FILE = "reward.jsonl"
SUMMARY_FILE = "reward.json"
ROW_F_AT = struct.calcsize("<H6B")


def handed_over(row: Row) -> bool:
    """The player can act in a first wave: the hand-over of ``reset.Starter._to_go``."""
    p = row.player
    return (
        row.in_job
        and row.wave == 0
        and p is not None
        and p.motion not in ENTRY_MOTIONS
        and p.motion != 0xFFFF
        and p.motion not in MOTIONS_OF_RESULT
        and p.hp > 0
        and 0 < row.timer_frames <= FIRST_TIMER
    )


def in_play(row: Row) -> bool:
    """The player can act in some wave: a recording begun with a job under way."""
    p = row.player
    return (
        row.in_job
        and row.wave >= 0
        and p is not None
        and p.motion not in ENTRY_MOTIONS
        and p.motion not in MOTIONS_OF_RESULT
        and p.motion != 0xFFFF
        and p.hp > 0
    )


def read_rows(path: Path) -> Iterator[tuple[int, bytes, object, int]]:
    """Each whole row of a state log: its index, its bytes, the layout, and Unix less
    monotonic ns; a partial row at the end (a file being written) is left out."""
    with open(path, "rb") as file:
        head = file.read(64)
        layout = parse_header(head)
        unix_minus_mono = struct.unpack_from("<q", head, 8)[0]
        file.seek(layout.file_header)
        index = 0
        while True:
            start = file.read(2)
            if len(start) < 2:
                return
            size = row_size(start)
            rest = file.read(size - 2)
            if len(rest) < size - 2:
                return
            yield index, start + rest, layout, unix_minus_mono
            index += 1


@dataclass
class Inputs:
    """What the buttons did, by time: ``zr`` and the left stick at or before a moment."""

    source: str
    times: np.ndarray = field(default_factory=lambda: np.zeros(0, np.int64))
    zr: np.ndarray = field(default_factory=lambda: np.zeros(0, bool))
    stick: np.ndarray = field(default_factory=lambda: np.zeros(0, np.float32))

    def at(self, moment: int) -> tuple[bool, float]:
        i = int(np.searchsorted(self.times, moment, side="right")) - 1
        if i < 0:
            return False, 0.0
        return bool(self.zr[i]), float(self.stick[i])


def stick_push(lx, ly):
    """How far a left stick was pushed in the policy's units, as RL's ``stick_now``."""
    return np.hypot((np.asarray(lx, np.float32) - STICK_REST[0]) / STICK_FULL, (np.asarray(ly, np.float32) - STICK_REST[1]) / STICK_FULL)


def controller_inputs(path: Path) -> Inputs:
    """``controller.bin``, by Unix ms."""
    log = gd.read_controller(path)
    sticks = np.asarray(log["sticks"])
    zr = np.asarray(log["buttons"])[:, gd.BUTTON_NAMES.index("zr")].astype(bool)
    return Inputs("controller.bin", np.asarray(log["time_ms"], np.int64), zr, stick_push(sticks[:, 0], sticks[:, 1]))


def action_inputs(path: Path) -> Inputs:
    """RL's ``actions.jsonl``, by ``f``: the action sent at a row is what RL's loop holds
    until the next one."""
    times, zr, lx, ly = [], [], [], []
    with open(path) as file:
        for line in file:
            action = json.loads(line)
            times.append(action["f"])
            zr.append("zr" in action["buttons"])
            stick = action.get("left_stick") or STICK_REST
            lx.append(stick[0])
            ly.append(stick[1])
    return Inputs("actions.jsonl", np.array(times, np.int64), np.array(zr, bool), stick_push(lx, ly))


def inputs_of(folder: Path, by_rl: bool) -> Inputs:
    """The session's input, ``none`` when it has none: then ``zr_no_ink``, ``full_charge``
    and ``wall_push`` cannot happen, and ``reward.json`` says so."""
    controller, actions = folder / "controller.bin", folder / "actions.jsonl"
    if by_rl and actions.exists():
        return action_inputs(actions)
    if controller.exists() and controller.stat().st_size > 0:
        return controller_inputs(controller)
    return Inputs("none")


@dataclass
class Job:
    """One job as the walk goes."""

    number: int
    started: str
    first_f: int
    first_row: int
    volley: W.Volley
    before_total: float
    ink: W.InkLedger = field(default_factory=W.InkLedger)
    escapes: W.Escapes = field(default_factory=W.Escapes)
    last_row: int = 0
    last_f: int = 0
    ended: str = "file end"
    wave: int = 1
    total: float = 0.0
    steps: int = 0
    timer_at_end: int = 0
    eggs: int = 0
    power_eggs: int = 0
    kills: int = 0
    boss_kills: int = 0
    mains: dict[int, int] = field(default_factory=dict)
    by_event: Counter = field(default_factory=Counter)
    counts: Counter = field(default_factory=Counter)
    by_wave: Counter = field(default_factory=Counter)

    def note(self, row: Row) -> None:
        p = row.player
        self.wave = max(row.wave, 0) + 1
        self.last_f = row.f
        self.timer_at_end = row.timer_frames
        if p is not None:
            self.mains.setdefault(self.wave, p.main)
            self.eggs = max(self.eggs, W._banked(row))
            self.power_eggs = max(self.power_eggs, p.power_eggs)
            self.kills = max(self.kills, p.defeats)
            self.boss_kills = max(self.boss_kills, p.boss_defeats)

    def summary(self) -> dict:
        return {
            "job": self.number,
            "started": self.started,
            "first_f": self.first_f,
            "last_f": self.last_f,
            "seconds": round((self.last_f - self.first_f) / W.FRAMES_PER_S, 2),
            "ended": self.ended,
            "waves": self.wave,
            "steps": self.steps,
            "total": round(self.total, 3),
            "before": round(self.before_total, 3),
            "timer_at_end": self.timer_at_end,
            "eggs": self.eggs,
            "power_eggs": self.power_eggs,
            "kills": self.kills,
            "boss_kills": self.boss_kills,
            "mains": {str(wave): main for wave, main in sorted(self.mains.items())},
            "by_wave": {str(wave): round(value, 3) for wave, value in sorted(self.by_wave.items())},
            "by_event": _by_event(self.by_event, self.counts),
        }


def _by_event(sums: Counter, counts: Counter) -> dict:
    """Name to count and sum, the largest sums first whatever their sign."""
    return {
        name: {"count": counts[name], "sum": round(value, 4)}
        for name, value in sorted(sums.items(), key=lambda item: -abs(item[1]))
    }


@dataclass
class Point:
    """A point of the running totals, the session's and its wave's."""

    row: int
    f: int
    total: float
    job: int
    wave: int
    wave_total: float


class Walk:
    """A session's rows into jobs and events."""

    def __init__(self, inputs: Inputs, every_row: bool):
        self.inputs = inputs
        self.every_row = every_row
        self.jobs: list[Job] = []
        self.events: list[dict] = []
        self.points: list[Point] = []
        self.fs: list[int] = []
        self.job: Job | None = None
        self.before: Row | None = None
        self.gone_f: int | None = None
        self.total = 0.0
        self.wait_for_break = False
        self.end_wave = self.end_timer = 0
        self.first_row = True
        self.last_step_f: int | None = None
        self.next_point_f = 0
        self.point_wave: tuple[int, int] | None = None

    def wanted(self, f: int) -> bool:
        """Whether the row of this present is a step; a number that falls is a new run."""
        self.fs.append(f)
        if not self.every_row and self.last_step_f is not None and 0 <= f - self.last_step_f < FRAMES_A_ROW:
            return False
        self.last_step_f = f
        return True

    def row(self, index: int, row: Row, unix_minus_mono: int = 0) -> None:
        """A row that is a step, inside a job or looking for one."""
        if self.job is None:
            self.outside(index, row)
        else:
            self.inside(index, row, unix_minus_mono)

    def outside(self, index: int, row: Row) -> None:
        # A job that ended stays in the game's memory with its numbers; a new one has
        # gone through no job at all, or has a lower wave, or a timer that came back up
        known = row.wave != UNKNOWN_I16
        if self.wait_for_break and (not row.in_job or (known and (row.wave < self.end_wave or row.timer_frames > self.end_timer))):
            self.wait_for_break = False
        if known:
            self.end_wave, self.end_timer = row.wave, row.timer_frames
        started = "mid job" if self.first_row and in_play(row) else "hand-over" if handed_over(row) else None
        self.first_row = False
        if not self.wait_for_break and started:
            self.job = Job(len(self.jobs) + 1, started, row.f, index, W.Volley(), self.total)
            self.jobs.append(self.job)
            self.before = row
            self.gone_f = None
            self.job.note(row)
            self.job.last_row = index
            self.point(index, row.f)

    def point(self, index: int, f: int) -> None:
        job = self.job
        self.points.append(Point(index, f, self.total, job.number, job.wave, job.by_wave[job.wave]))
        self.point_wave = (job.number, job.wave)
        self.next_point_f = f + CURVE_EVERY_FRAMES

    def end(self, why: str) -> None:
        self.point(self.job.last_row, self.job.last_f)
        self.job.ended = why
        self.end_wave, self.end_timer = self.before.wave, self.before.timer_frames
        self.job = None
        self.before = None
        self.wait_for_break = True

    def inside(self, index: int, row: Row, unix_minus_mono: int) -> None:
        job, before = self.job, self.before
        if row.wave == UNKNOWN_I16 and row.in_job:
            return  # the wave did not read: the next compares with the last that did
        timer_rose = row.wave == before.wave and row.timer_frames > before.timer_frames > 0
        if row.f < before.f or row.wave < before.wave or timer_rose:
            # The emulator restarted, or another job came without a gap between them
            self.end("next job" if row.f >= before.f else "emulator restarted")
            self.wait_for_break = False
            self.outside(index, row)
            return
        if not row.in_job:
            self.gone_f = row.f if self.gone_f is None else self.gone_f
            if row.f - self.gone_f >= MEMORY_GONE_FRAMES:
                self.end("job gone")
            return
        self.gone_f = None
        if row.player is None:
            return  # a row whose pools did not read: the next compares with the last that did
        self.step(index, row, unix_minus_mono)
        p = row.player
        self.before = row
        if W.is_dead(row):
            self.end("dead")
        elif p.motion in MOTIONS_OF_RESULT:
            self.end("result")

    def moment(self, row: Row, unix_minus_mono: int) -> int:
        if self.inputs.source == "actions.jsonl":
            return row.f
        return (row.t_ns + unix_minus_mono) // 1_000_000

    def step(self, index: int, row: Row, unix_minus_mono: int) -> None:
        job, before = self.job, self.before
        zr, stick = self.inputs.at(self.moment(before, unix_minus_mono))
        events = W.step(before, row, zr=zr, stick=stick)
        wasted = job.ink.update(before, row)
        if wasted:
            events["ink_wasted"] = wasted
        escaped = job.escapes.update(before, row)
        if escaped:
            events["danger_escaped"] = escaped
        paid = job.volley.update(row)
        if paid:
            events["volley_survived"] = paid
        job.note(row)
        job.last_row = index
        job.steps += 1
        wave = job.wave
        if self.point_wave != (job.number, wave):
            # A wave's curve starts at nothing, where the wave starts
            self.point(index, row.f)
        for name, value in events.items():
            self.events.append({"event": name, "value": value, "f": row.f, "job": job.number, "wave": wave, "row": index})
            job.by_event[name] += value
            job.counts[name] += 1
            job.by_wave[wave] += value
            job.total += value
            self.total += value
        if row.f >= self.next_point_f or events.keys() & MARKED:
            self.point(index, row.f)


def video_rows(folder: Path, session: dict, fs: list[int]) -> list[tuple[str, np.ndarray, np.ndarray]]:
    """Per video file its name, the rows with a frame (rising) and those frames."""
    segments = (session.get("video") or {}).get("segments") or []
    rows_f = np.array(fs, np.uint64)
    out = []
    for segment in segments:
        name = segment.get("file")
        video = folder / name if name else None
        if video is None or not video.with_suffix(".frames.bin").exists():
            continue
        numbers = np.asarray(gd.read_video_frames(video))
        rows = np.asarray(gd.rows_of_video_frames(rows_f, numbers))
        frames = np.flatnonzero(rows >= 0)
        if len(frames):
            out.append((name, rows[frames], frames))
    return out


def place(videos: list[tuple[str, np.ndarray, np.ndarray]], index: int) -> tuple[str | None, int | None]:
    """The video file and frame showing a row, or the first after it within that file."""
    for name, rows, frames in videos:
        if rows[0] <= index <= rows[-1]:
            return name, int(frames[np.searchsorted(rows, index)])
    return None, None


def compute(folder: Path) -> dict:
    """Walk a session folder; write nothing."""
    session_path = folder / "session.json"
    session = json.loads(session_path.read_text()) if session_path.exists() else {}
    by_rl = bool(session.get("rl"))
    inputs = inputs_of(folder, by_rl)
    walk = Walk(inputs, every_row=by_rl)
    rows = 0
    for index, data, layout, unix_minus_mono in read_rows(folder / STATE_FILE):
        rows = index + 1
        if walk.wanted(struct.unpack_from("<Q", data, ROW_F_AT)[0]):
            walk.row(index, parse_row(data, layout), unix_minus_mono)
    videos = video_rows(folder, session, walk.fs)

    sums: Counter = Counter()
    counts: Counter = Counter()
    if walk.job is not None:
        walk.point(walk.job.last_row, walk.job.last_f)
    for job in walk.jobs:
        sums.update(job.by_event)
        counts.update(job.counts)
    marks = []
    for event in walk.events:
        event["segment"], event["frame"] = place(videos, event.pop("row"))
        event["value"] = round(event["value"], 5)
        if event["event"] in MARKED:
            marks.append(event)
    curve: dict[str, list[list[float]]] = {}
    segments = [name for name, _, _ in videos]
    waves: dict[tuple[int, int], dict] = {}
    for point in walk.points:
        name, frame = place(videos, point.row)
        if name is not None:
            curve.setdefault(name, []).append([frame, round(point.total, 3)])
        wave = waves.setdefault((point.job, point.wave), {"job": point.job, "wave": point.wave, "first_f": point.f, "last_f": point.f, "total": 0.0, "points": []})
        wave["last_f"] = point.f
        wave["total"] = round(point.wave_total, 3)
        wave["points"].append([point.f, round(point.wave_total, 3), None if name is None else segments.index(name), frame])
    summary = {
        "table": W.TABLE_VERSION,
        "computed_ms": int(time.time() * 1000),
        "rows": rows,
        "input": inputs.source,
        "every_row": by_rl,
        "still_recording": not by_rl and "stopped_at_unix_ms" not in session,
        "total": round(walk.total, 3),
        "by_event": _by_event(sums, counts),
        "by_wave": [
            {"job": job.number, "wave": wave, "total": round(value, 3)}
            for job in walk.jobs
            for wave, value in sorted(job.by_wave.items())
        ],
        "jobs": [job.summary() for job in walk.jobs],
        "marks": marks,
        "curve": curve,
        "segments": segments,
        "waves": list(waves.values()),
    }
    return {"summary": summary, "events": walk.events}


STREAM_HEADER = b"PROCON\0\x01"
"""What a proxy's frame stream starts with (``procon_core::stream::HEADER``)."""
FRAME_BYTES = 80
FRAME_REPORT_AT = 16
FRAME_SIZE_AT = 8
ZR_BYTE, ZR_BIT = 3, 0x80
STICK_AT = 6
"""The 80-byte frame and, in its report, ``gameplay_data::controller``'s ZR and left stick."""
LIVE_EVERY_S = 0.2
"""``train.Live``'s rate."""
EVENT_SHOWN = 0.02
"""``train.EVENT_SHOWN``: smaller ones do not reach the overlay's list."""
EVENTS_SHOWN = 6
RETRY_S = 2.0
"""How long it waits for a console that is not up yet, or has gone."""
SPEED_EVERY_S = 1.0
OTHERS_FRESH_MS = 5000
"""A ``live.json`` of another run rewritten this recently is that run's: RL writes the
same file, and an RL run's overlay is never overwritten."""
LIVE_RUN = "person"


class ControllerStream:
    """The newest ``zr`` and left stick from a proxy's frame stream, on a thread that
    reconnects; the stream takes any number of readers, so this takes nothing from the
    lab's. ``at`` makes it an :class:`Inputs`."""

    source = "frame stream"

    def __init__(self, host: str, port: int):
        self.address = (host, port)
        self.zr = False
        self.stick = 0.0
        threading.Thread(target=self._run, daemon=True, name="controller").start()

    def at(self, moment: int) -> tuple[bool, float]:
        return self.zr, self.stick

    def take(self, frame: bytes) -> None:
        if frame[FRAME_SIZE_AT] == 0:
            return  # a heartbeat
        report = frame[FRAME_REPORT_AT:]
        self.zr = bool(report[ZR_BYTE] & ZR_BIT)
        lx = report[STICK_AT] | (report[STICK_AT + 1] & 0xF) << 8
        ly = report[STICK_AT + 1] >> 4 | report[STICK_AT + 2] << 4
        self.stick = float(stick_push(lx, ly))

    def _run(self) -> None:
        while True:
            try:
                with socket.create_connection(self.address, timeout=5) as link:
                    link.settimeout(5)
                    stream = link.makefile("rb")
                    if stream.read(len(STREAM_HEADER)) != STREAM_HEADER:
                        raise OSError("not a frame stream")
                    while len(frame := stream.read(FRAME_BYTES)) == FRAME_BYTES:
                        self.take(frame)
            except OSError:
                pass
            self.zr, self.stick = False, 0.0
            time.sleep(RETRY_S)


class Follower:
    """A running game's reward as ``live.json``: a :class:`Walk` that keeps nothing."""

    def __init__(self, inputs, out: Path):
        self.walk = Walk(inputs, every_row=False)
        self.out = out
        self.last_job: Job | None = None
        self.events: deque = deque(maxlen=EVENTS_SHOWN)
        self.index = 0
        self.speed = 0.0
        self.speed_at: tuple[float, int] | None = None
        self.wrote = 0.0
        self.yielded_to: str | None = None

    def row(self, row: Row) -> None:
        walk = self.walk
        self.index += 1
        now = time.monotonic()
        if self.speed_at is None or row.f < self.speed_at[1]:
            self.speed_at = (now, row.f)
        elif now - self.speed_at[0] >= SPEED_EVERY_S:
            self.speed = (row.f - self.speed_at[1]) / (now - self.speed_at[0]) / W.FRAMES_PER_S
            self.speed_at = (now, row.f)
        if walk.wanted(row.f):
            walk.row(self.index, row, 0)
        for event in walk.events:
            if abs(event["value"]) >= EVENT_SHOWN:
                self.events.append((event["event"], round(event["value"], 3), now))
        walk.events.clear()
        walk.points.clear()
        walk.fs.clear()
        if walk.job is not None:
            self.last_job = walk.job

    def body(self, now: float) -> dict:
        """What the overlay reads; a job over stays on it until the next one starts."""
        job = self.last_job
        playing = self.walk.job is not None
        damage = job.by_event.get("damage", 0.0) if job else 0.0
        return {
            "run": LIVE_RUN,
            "phase": "playing" if playing else "between",
            "episode": job.number if job else 0,
            "t_s": round((job.last_f - job.first_f) / W.FRAMES_PER_S, 2) if job else 0.0,
            "wave": job.wave if job else 0,
            "reward": round(job.total, 3) if job else 0.0,
            "events": [
                {"name": name, "value": value, "age_s": round(now - at, 2)} for name, value, at in self.events
            ],
            "totals": {
                "eggs": job.eggs if job else 0,
                "kills": job.kills if job else 0,
                "damage": round(damage / W.TABLE.damage_per_hp / 10.0, 1),
            },
            "speed_x": round(self.speed, 3),
            "steps_per_s": round(self.speed * W.FRAMES_PER_S / FRAMES_A_ROW, 2),
            "eval": None,
            "updated_ms": int(time.time() * 1000),
        }

    def anothers(self) -> str | None:
        """The name of another run still writing the file, if one is."""
        try:
            other = json.loads(self.out.read_text())
            fresh = time.time() * 1000 - float(other["updated_ms"]) < OTHERS_FRESH_MS
            return other.get("run") if fresh and other.get("run") != LIVE_RUN else None
        except (OSError, ValueError, KeyError, TypeError):
            return None

    def write(self) -> None:
        now = time.monotonic()
        if now - self.wrote >= LIVE_EVERY_S:
            self.wrote = now
            other = self.anothers()
            if other:
                if other != self.yielded_to:
                    print(f"{self.out} belongs to the run {other} for now: not writing it", file=sys.stderr, flush=True)
                self.yielded_to = other
                return
            self.yielded_to = None
            try:
                write_atomic(self.out, json.dumps(self.body(now)))
            except OSError as error:
                print(f"Cannot write {self.out}: {error}", file=sys.stderr, flush=True)


def follow(lab: Path, mem: Path, stream: str, out: Path) -> None:
    """For as long as it runs: the game's rows while it is up, waiting while it is not."""
    host, port = stream.rsplit(":", 1)
    follower = Follower(ControllerStream(host, int(port)), out)
    while True:
        state = None
        try:
            state = State(lab, mem)
            while True:
                row = state.row()
                if row is None:
                    time.sleep(0.004)
                else:
                    follower.row(row)
                follower.write()
        except (OSError, ValueError, struct.error) as error:
            print(f"The game's rows stopped: {error}", file=sys.stderr, flush=True)
        finally:
            if state is not None:
                state.close()
        time.sleep(RETRY_S)


def write_atomic(path: Path, text: str) -> None:
    part = path.with_name(path.name + ".part")
    part.write_text(text)
    os.replace(part, path)


def write(folder: Path, result: dict) -> None:
    write_atomic(folder / EVENTS_FILE, "".join(json.dumps(event, separators=(",", ":")) + "\n" for event in result["events"]))
    write_atomic(folder / SUMMARY_FILE, json.dumps(result["summary"], separators=(",", ":")))


def describe(summary: dict) -> str:
    """The run's last line, which the page shows while it has nothing else to say."""
    jobs = summary["jobs"]
    return f"{summary['total']:+.2f} over {len(jobs)} job{'' if len(jobs) == 1 else 's'} (table {summary['table']}, input from {summary['input']})"


def main() -> int:
    parser = argparse.ArgumentParser(description="The reward a recorded session earned, into reward.jsonl and reward.json in its folder")
    parser.add_argument("session", type=Path, nargs="?", help="a session folder with state.bin")
    parser.add_argument("--out", type=Path, help="write there instead of the session folder; with --live, the live.json")
    parser.add_argument("--live", action="store_true", help="follow the running game instead, into the overlay's live.json")
    parser.add_argument("--mem", type=Path, help="with --live: the emulator's memory socket")
    parser.add_argument("--stream", default="127.0.0.1:7331", help="with --live: the proxy's frame stream, HOST:PORT")
    parser.add_argument("--lab", type=Path, help="with --live: the grizzco-lab binary, for its game-state --serve")
    args = parser.parse_args()
    if args.live:
        if not (args.mem and args.lab and args.out):
            parser.error("--live needs --mem, --lab and --out")
        follow(args.lab, args.mem, args.stream, args.out)
        return 0
    if args.session is None:
        parser.error("a session folder, or --live")
    if not (args.session / STATE_FILE).exists():
        print(f"{args.session} has no {STATE_FILE}: only a software console's recordings do", file=sys.stderr)
        return 2
    try:
        result = compute(args.session)
    except (ValueError, OSError, struct.error) as error:
        print(f"Cannot read {args.session}: {error}", file=sys.stderr)
        return 1
    out = args.out or args.session
    out.mkdir(parents=True, exist_ok=True)
    write(out, result)
    summary = result["summary"]
    for job in summary["jobs"]:
        print(f"job {job['job']}: {job['total']:+.2f}, {job['waves']} wave(s), {job['seconds']} s, ended {job['ended']}, {job['eggs']} eggs, {job['kills']} kills")
    print(describe(summary))
    return 0


if __name__ == "__main__":
    sys.exit(main())
