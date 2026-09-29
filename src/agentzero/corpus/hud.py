"""The Salmon Run HUD, read by procon-rs's ``gameplay-vision hud`` (its
README describes the reader): whether sampled frames show a wave's
countdown (the visual check), and where a video's jobs are (the cut).

A sample point shows Salmon Run (:func:`salmon_point`) when its readings,
one per second, show a wave's timer (:func:`countdown_seen`: the timer in
the top-left corner shows 100 while a wave is about to start, counts from
99 to 0, and stays at 0 for a few seconds after) and at least one of them
read the wave number or the golden egg counter. The battle modes' counts (Splat Zones and the like
count from 100 too) and misreads, which stay on one digit, have neither.

A **job** (:func:`jobs`) is a run of waves whose numbers rise (1, 2, 3 and
the extra wave, or five in Eggstra Work), each starting at most
:data:`JOB_GAP_S` after the one before ended (the pause between waves is
about 20 s; between jobs come the results, the lobby and the next job's
intro). It spans the HUD's sightings around those waves
(:func:`sightings`: the wave number or the egg counter read, which also
covers a wave about to start and one lost within seconds, which the wave
table misses), from :data:`JOB_BEFORE_S` before the first to
:data:`JOB_AFTER_S` after the last: the failure or results screen has no
HUD.
"""

import gzip
import json
import os
import re
import subprocess
import tempfile
from collections.abc import Callable
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
"""The repository root."""

GAMEPLAY_VISION = Path(
    os.environ.get(
        "GAMEPLAY_VISION",
        ROOT.parent / "procon-rs" / "target" / "release" / "gameplay-vision",
    )
)
"""procon-rs's HUD reader, as for :mod:`agentzero.refresh`
(``cargo build --release -p gameplay-vision`` there; ``GAMEPLAY_VISION``
overrides the path)."""

CUT_EVERY_S = 1.0
"""Seconds between HUD samples when cutting a video (a job's bounds to
about half a second; decoding costs the same whatever the step)."""

JOB_GAP_S = 90.0
"""Longest pause between two waves of one job."""

SIGHTING_GAP_S = 25.0
"""Longest gap between two sightings of the HUD within a job (the pause
between waves shows it)."""

JOB_BEFORE_S = 5.0
"""Kept before a job's first countdown (the wave's intro)."""

JOB_AFTER_S = 8.0
"""Kept after a job's last wave (the clear or failure, up to the results)."""

COUNTED_MIN_TIMER = 90.0
"""A wave whose number was not read (only counted on from the wave before)
and whose countdown was first seen below this is not a wave: the results
screen shows the countdown to the next job in the same corner."""

TIMER_SLACK_S = 1.5
"""How far two readings of one countdown may disagree (each value stays
shown for a second)."""


def run_reader(
    args: list[str],
    binary: Path = GAMEPLAY_VISION,
    started: Callable[[subprocess.Popen], None] = lambda child: None,
) -> str:
    """Run ``gameplay-vision hud <args>`` and return what it printed,
    raising with its stderr's end on failure; ``started`` gets the process
    (to stop it)."""
    if not Path(binary).is_file():
        raise RuntimeError(
            f"no HUD reader at {binary}: build it in procon-rs with "
            "`cargo build --release -p gameplay-vision`, or set GAMEPLAY_VISION"
        )
    child = subprocess.Popen(
        [str(binary), "hud", *args],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        stdin=subprocess.DEVNULL,
        text=True,
    )
    started(child)
    stdout, stderr = child.communicate()
    if child.returncode != 0:
        raise RuntimeError(f"HUD reader failed: {stderr.strip()[-300:]}")
    return stdout


def scan(
    video: Path,
    out: Path,
    every_s: float = CUT_EVERY_S,
    binary: Path = GAMEPLAY_VISION,
    started: Callable[[subprocess.Popen], None] = lambda child: None,
    track: Path | None = None,
) -> dict:
    """The wave table of a video (``hud scan``), written to ``out``; with
    ``track``, every sample's reading is written there as JSON lines."""
    args = ["scan", str(video), "--every", str(every_s), "--out", str(out)]
    if track is not None:
        args += ["--track", str(track)]
    run_reader(args, binary, started)
    return json.loads(Path(out).read_text())


def picture(root: Path, job: dict) -> dict:
    """The game picture of a job's video (``x``, ``y``, ``w``, ``h``): the
    region of its wave table next to it in the corpus folder ``root``, else
    the whole frame."""
    table = Path(root) / Path(job["video"]).with_suffix(".wave_starts.json")
    region = json.loads(table.read_text()).get("region") if table.is_file() else None
    return region or {"x": 0, "y": 0, "w": job["width"], "h": job["height"]}


def track_readings(track: Path) -> list[dict]:
    """A scan's track (``--track``: JSON lines, gzipped when the name ends
    in ``.gz``) as readings: ``t``, ``timer``, ``wave`` and ``eggs``
    (``[delivered, quota]``), None where not read."""
    path = Path(track)
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt") as f:
        lines = f.read().splitlines()
    out = []
    for line in lines:
        sample = json.loads(line)
        hud = sample.get("hud") or {}
        out.append(
            {
                "t": sample["t"],
                "timer": hud.get("timer_s"),
                "wave": hud.get("wave"),
                "eggs": hud.get("eggs"),
            }
        )
    return out


def sample_readings(
    video: Path,
    binary: Path = GAMEPLAY_VISION,
    started: Callable[[subprocess.Popen], None] = lambda child: None,
) -> list[dict]:
    """Each frame's reading for a video of samples at one frame per second
    (:func:`track_readings`)."""
    with tempfile.TemporaryDirectory(prefix="corpus-hud-") as tmp:
        track = Path(tmp) / "track.jsonl"
        scan(video, Path(tmp) / "waves.json", 1.0, binary, started, track)
        return track_readings(track)


READ_LINE = re.compile(
    r"^\s*(?P<t>\d+(?:\.\d+)?): (?:None|Some\(Hud \{ wave: "
    r"(?:None|Some\((?P<wave>\d+)\)), timer_s: (?:None|Some\((?P<timer>\d+)\)))"
)
"""A line of ``hud read``: the time, then the reading (Rust's debug print)."""


def read_at(
    video: Path,
    times: list[float],
    binary: Path = GAMEPLAY_VISION,
    started: Callable[[subprocess.Popen], None] = lambda child: None,
) -> dict[float, tuple[int | None, int | None]]:
    """The HUD at some video times (``hud read``): ``(wave, timer)`` by the
    time (to the hundredth), ``(None, None)`` where it shows none."""
    at = ",".join(f"{t:.2f}" for t in times)
    printed = run_reader(["read", "--at", at, str(video)], binary, started)
    out = {}
    for line in printed.splitlines():
        match = READ_LINE.match(line)
        if match:
            wave, timer = match["wave"], match["timer"]
            out[round(float(match["t"]), 2)] = (
                None if wave is None else int(wave),
                None if timer is None else int(timer),
            )
    return out


def sightings(track: Path, every_s: float = CUT_EVERY_S) -> list[list[float]]:
    """The stretches of a scan's track (``--track``) where the HUD reads as
    Salmon Run (the wave number or the egg counter), as ``[start, end]``
    video times; samples at most one and a half steps apart are joined."""
    out: list[list[float]] = []
    for reading in track_readings(track):
        if reading["wave"] is None and reading["eggs"] is None:
            continue
        t = reading["t"]
        if out and t - out[-1][1] <= 1.5 * every_s:
            out[-1][1] = t
        else:
            out.append([t, t])
    return out


def countdown_seen(readings: list[tuple[float, int | None]]) -> bool:
    """Whether two ``(t, timer)`` readings fit one wave's timer: resting at
    100 (the wave about to start) or 0 (just ended) in both, or running: the
    later one lower with ``t + timer`` within :data:`TIMER_SLACK_S`."""
    timers = sorted((t, v) for t, v in readings if v is not None)
    for i, (t1, v1) in enumerate(timers):
        for t2, v2 in timers[i + 1 :]:
            if t2 == t1:
                continue
            if v1 == v2 and v1 in (0, 100):
                return True
            if v2 < v1 < 100 and abs((t1 + v1) - (t2 + v2)) <= TIMER_SLACK_S:
                return True
    return False


def salmon_point(readings: list[dict]) -> bool:
    """Whether one sample point's readings (``t``, ``timer``, ``wave``,
    ``eggs``) show Salmon Run: a countdown running, and the wave number or
    the egg counter read at least once."""
    evidence = any(r["wave"] is not None or r["eggs"] is not None for r in readings)
    return evidence and countdown_seen([(r["t"], r["timer"]) for r in readings])


def _grow(
    start: float,
    end: float,
    seen: list[list[float]],
    low: float,
    high: float,
    gap: float = SIGHTING_GAP_S,
) -> tuple[float, float]:
    """``[start, end]`` grown over the sightings that follow each other at
    most ``gap`` apart, within ``[low, high]``."""
    for a, b in seen:
        if a > high or a - end > gap:
            break
        if b > end:
            end = min(b, high)
    for a, b in reversed(seen):
        if b < low or start - b > gap:
            break
        if a < start:
            start = max(a, low)
    return start, end


def jobs(
    waves: list[dict],
    duration_s: float | None = None,
    seen: list[list[float]] | None = None,
    before_s: float = JOB_BEFORE_S,
    after_s: float = JOB_AFTER_S,
    gap_s: float = JOB_GAP_S,
) -> list[dict]:
    """The jobs of a wave table's ``waves`` (see the module; misread waves,
    :data:`COUNTED_MIN_TIMER`, are left out), grown over the HUD's
    sightings ``seen`` when given: each with ``start_s``, ``end_s`` and its
    ``waves`` (``wave``, ``start_s``, ``end_s``, ``extra``, ``to_zero``:
    whether its countdown was followed to 0 rather than ending early, a
    wipe)."""
    waves = [
        w
        for w in waves
        if w.get("wave_read", True)
        or w.get("timer_at_start", 100.0) >= COUNTED_MIN_TIMER
    ]
    groups: list[list[dict]] = []
    for wave in sorted(waves, key=lambda w: w["start_video_s"]):
        if groups:
            last = groups[-1][-1]
            if (
                wave["wave"] > last["wave"]
                and wave["start_video_s"] - last["end_video_s"] <= gap_s
            ):
                groups[-1].append(wave)
                continue
        groups.append([wave])
    out, low = [], 0.0
    end_of_video = float("inf") if duration_s is None else duration_s
    for number, group in enumerate(groups):
        start, end = group[0]["start_video_s"], group[-1]["end_video_s"]
        high = (
            groups[number + 1][0]["start_video_s"] - before_s
            if number + 1 < len(groups)
            else end_of_video
        )
        if seen:
            start, end = _grow(start, end, seen, low, high)
        start_s = max(low, start - before_s, 0.0)
        end_s = min(end + after_s, end_of_video)
        low = end_s
        out.append(
            {
                "start_s": round(start_s, 2),
                "end_s": round(end_s, 2),
                "waves": [
                    {
                        "wave": w["wave"],
                        "start_s": w["start_video_s"],
                        "end_s": w["end_video_s"],
                        "extra": bool(w.get("extra")),
                        "to_zero": w["end_video_s"] - w["start_video_s"]
                        >= w.get("timer_at_start", 100.0) - TIMER_SLACK_S,
                    }
                    for w in group
                ],
            }
        )
    return out
