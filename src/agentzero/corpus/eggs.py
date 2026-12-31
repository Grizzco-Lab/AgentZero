"""The team's golden eggs through every job of the corpus: the reward of
advantage-weighted imitation (a golden egg delivered) and the situation
its value head sees (the count against the quota, the players standing).

**Reading** (:func:`read_job`): one ffmpeg pass decodes the job's range of
the video and keeps, every :data:`EVERY_S`, the HUD's corner scaled as a
1280x720 picture's, as a small lossless clip (:func:`hud_clip`): the
reader's own crop (wave label, timer, egg counter ``delivered/quota``) and
below it the team's four icons. procon-rs's HUD reader
(``gameplay-vision hud scan``, :mod:`agentzero.corpus.hud`) reads the clip;
the icons are told here (:func:`icon_state`): a player standing shows the
team's ink color behind its weapon, a player down a dark gray icon with a
cross. The King Salmonid's wave keeps the icons but has no egg counter.

**Cleaning** (:func:`fit_wave`): within a wave the delivered count only
rises, by a few eggs at a time (:func:`rises`), and the quota only falls
(a player who leaves takes a share of it along, :func:`falls`). A reading
counts once the same value is read again within :data:`CONFIRM_S` (a lone
misread does not), and of those the longest chain that keeps that course
is kept (:func:`longest_chain`), which drops the misreads that did repeat:
after the quota is met the counter sparkles and flashes with each egg, and
the quota loses a digit (``30`` read as ``3``) or gains a stroke. A count
of 100 or more may also be one of its :func:`variants` (the reader takes
its 0 for an 8). Between two kept readings the count rises in even steps
(the rises are somewhere in the gap), after the last one it stays.

Checked on 32 of Azu's jobs from 29 streams (99,271 samples inside
countdowns; 8 Eggstra Work and 3 Big Run jobs among them): the final count
of all 92 waves whose results screen was read by eye matches it (without
the variants, 6 of the 8 counts from 100 up came out wrong), and of 120
random frames the 109 whose counter a person can read show the cleaned
count in 106, one egg off in 3 (where a rise falls in a gap). The reader
alone reads 97.9% of the samples before the quota is met, 99.7% of them
right, and 78.4% after it, 87.0% right. The icons gave the players
standing in 140 of 148 frames checked (40 of them with players down) and
none wrong; the other 8 fell where the reader saw no HUD, where they are
not trusted (a dark scene reads as four down). They are read in 90% of
the samples inside countdowns.

**Output** (:func:`write_job`): ``<channel folder>/eggs/<video id>/job-NN.jsonl``
(``NN`` the job's number in the segment index), one line per sample:

.. code-block:: json

    {"t": 716.3, "wave": 1, "delivered": 12, "quota": 30, "alive": 4}

``t`` the video time; ``wave`` the wave of the segment index whose window
holds it (from :data:`WAIT_S` before its countdown, the waiting count at
100, to :data:`AFTER_S` after it ended), null between waves; ``delivered``
and ``quota`` the cleaned counter, null in the King Salmonid's wave (which
carries ``"extra": true``) and before the first reading of a wave already
under way; ``alive`` the players standing, null when the icons are not
read (the HUD hidden or flashing).
"""

import json
import subprocess
import tempfile
from pathlib import Path

import numpy as np

from agentzero.corpus import hud
from agentzero.corpus.store import write_atomic

EVERY_S = 0.1
"""Seconds between samples (10 Hz; decoding costs the same at any rate)."""

CROP_FRAC_W = 0.3125
"""Share of the game picture's width the reader's crop covers (procon-rs's
``hud::CROP_FRAC_W``)."""

CLIP_W, CLIP_H = 400, 180
"""The clip's size: the HUD corner of a 1280x720 picture at its own size,
the reader's 400x120 and the team's icons below."""

CLIP_FRAC_H = 0.25
"""Share of the game picture's height the clip covers (the reader's crop is
the top two thirds of it)."""

ICON_CENTERS = (56, 108, 160, 211)
"""The team's icons' centers in the clip, left to right."""

ICON_ROWS = (132, 158)
"""Rows of the icons' cores in the clip (above the golden egg badge of a
player carrying one)."""

ICON_HALF_W = 12
"""Half the width of an icon's core."""

WAIT_S = 12.0
"""A wave's window starts this long before its countdown (the waiting count,
the timer at 100 and the counter at 0)."""

AFTER_S = 6.0
"""... and ends this long after its countdown (the count stays up until the
clear's banner)."""

WAVE_S = 100.0
"""A wave's countdown."""

UNSEEN_S = 10.0
"""A countdown last read within this of 0 ran out: the HUD is often hidden in
the last seconds, and the last eggs come then."""

CONFIRM_S = 1.0
"""A counter reading counts once the same value is read again this close."""

MAX_DELIVERED = 299
"""Readings above this are misreads (a wave's count stays well below)."""

MAX_JUMP = 6
"""Most golden eggs a count gains at once (four players delivering)."""

MAX_RATE = 5.0
"""Most golden eggs a count gains per second, over longer gaps."""


def hud_clip(
    video: Path,
    start_s: float,
    end_s: float,
    region: dict,
    out: Path,
    every_s: float = EVERY_S,
    threads: int = 4,
) -> None:
    """Decode ``[start_s, end_s]`` of ``video`` into ``out`` (FFV1): every
    ``every_s``, the top-left corner of the game picture ``region`` (``x``,
    ``y``, ``w``, ``h``), scaled to :data:`CLIP_W` x :data:`CLIP_H`."""
    w = max(2, round(region["w"] * CROP_FRAC_W))
    h = max(2, round(region["h"] * CLIP_FRAC_H))
    crop = f"crop={w}:{h}:{region['x']}:{region['y']}"
    scale = f"scale={CLIP_W}:{CLIP_H}:flags=area"
    subprocess.run(
        [
            "ffmpeg", "-v", "error", "-nostdin", "-y", "-threads", str(threads),
            "-ss", f"{start_s:.3f}", "-i", str(video),
            "-t", f"{end_s - start_s:.3f}", "-an", "-sn", "-dn",
            "-vf", f"fps={1 / every_s:.6f}:round=up,{crop},{scale}",
            "-c:v", "ffv1", "-pix_fmt", "bgr0", str(out),
        ],
        check=True,
        capture_output=True,
    )  # fmt: skip


def icon_state(core: np.ndarray) -> int | None:
    """One icon's state from its core (RGB): 1 standing (the team's ink),
    0 down (dark gray), None neither (hidden, flashing, no player)."""
    rgb = core.astype(np.int16)
    top = rgb.max(axis=2)
    ink = float((top - rgb.min(axis=2) > 60).mean())
    dark = float((top < 80).mean())
    if ink > 0.25:
        return 1
    if ink < 0.12 and dark > 0.2:
        return 0
    return None


def icon_states(clip: Path) -> list[list[int | None]]:
    """The four icons' states (:func:`icon_state`) in every frame of a clip
    from :func:`hud_clip`."""
    top, bottom = ICON_ROWS
    frame_bytes = CLIP_W * (bottom - top) * 3
    proc = subprocess.Popen(
        [
            "ffmpeg", "-v", "error", "-nostdin", "-i", str(clip),
            "-vf", f"crop={CLIP_W}:{bottom - top}:0:{top}",
            "-f", "rawvideo", "-pix_fmt", "rgb24", "-",
        ],
        stdout=subprocess.PIPE,
        stdin=subprocess.DEVNULL,
    )  # fmt: skip
    states = []
    while len(data := proc.stdout.read(frame_bytes)) == frame_bytes:
        band = np.frombuffer(data, np.uint8).reshape(bottom - top, CLIP_W, 3)
        states.append(
            [
                icon_state(band[:, c - ICON_HALF_W : c + ICON_HALF_W])
                for c in ICON_CENTERS
            ]
        )
    proc.stdout.close()
    if proc.wait() != 0:
        raise RuntimeError(f"ffmpeg could not decode {clip}")
    return states


def read_job(
    job: dict,
    video: Path,
    region: dict,
    every_s: float = EVERY_S,
    binary: Path = hud.GAMEPLAY_VISION,
    work: Path | None = None,
    clips: Path | None = None,
) -> list[dict]:
    """Every sample of a job (a line of the segment index): ``t`` (video
    time), the reader's ``timer``, ``wave`` and ``eggs`` (``[delivered,
    quota]``), and the ``icons`` (:func:`icon_state`, left to right). The
    clip is made in a temporary folder in ``work`` and kept in ``clips``
    if given."""
    with tempfile.TemporaryDirectory(prefix="eggs-", dir=work) as tmp:
        stem = f"{job['id']}-job{job['job']:02d}"
        clip = Path(clips or tmp) / f"{stem}.mkv"
        clip.parent.mkdir(parents=True, exist_ok=True)
        track = Path(tmp) / "track.jsonl"
        hud_clip(video, job["start_s"], job["end_s"], region, clip, every_s)
        # The clip's top 400x120 is the reader's crop of a 1280x720 picture
        hud.run_reader(
            [
                "scan", str(clip), "--every", str(every_s),
                "--region", "0,0,1280,720",
                "--out", str(Path(tmp) / "wave_starts.json"),
                "--track", str(track),
            ],
            binary,
        )  # fmt: skip
        readings = hud.track_readings(track)
        icons = icon_states(clip)
    return [
        {
            **reading,
            "t": round(job["start_s"] + k * every_s, 3),
            "icons": icons[k] if k < len(icons) else [None] * len(ICON_CENTERS),
        }
        for k, reading in enumerate(readings)
    ]


def variants(value: int) -> list[int]:
    """What a count read as ``value`` may be, the likelier first: from 100
    up an 8 of its last two digits may be a 0 (the reader takes the 0 of a
    three-digit count, set in narrower digits, for an 8 most of the time:
    100 comes out as 188, 101 as 181, 110 as 118). A count from 180 up is
    rarer than one from 100, so an 8 in the tens is a 0 first."""
    out = [value]
    if 180 <= value < 190:
        out.insert(0, value - 80)
    if value >= 100 and value % 10 == 8:
        out += [v - 8 for v in out]
    return out


def longest_chain(times: np.ndarray, values: np.ndarray, fits) -> list[int]:
    """Indices of a longest chain of candidates (sorted by time; the
    candidates of one reading share its time, and one of them at most is
    taken) in which each ``fits(values_before, times_before, value, time)``
    the one before; of equally long ones, the one ending in the earliest
    candidate."""
    length = np.ones(len(values))
    before = np.full(len(values), -1)
    for j in range(1, len(values)):
        ok = (times[:j] < times[j]) & fits(values[:j], times[:j], values[j], times[j])
        if ok.any():
            k = int(np.argmax(np.where(ok, length[:j], 0)))
            length[j] += length[k]
            before[j] = k
    chain = []
    j = int(np.argmax(length)) if len(values) else -1
    while j >= 0:
        chain.append(j)
        j = int(before[j])
    return chain[::-1]


def confirmed(readings: list[tuple[float, int]]) -> list[tuple[float, int]]:
    """The readings ``(t, value)`` whose value is read again within
    :data:`CONFIRM_S`."""
    out = []
    for i, (t, v) in enumerate(readings):
        near = range(max(0, i - 60), min(len(readings), i + 61))
        if any(
            j != i and readings[j][1] == v and abs(readings[j][0] - t) <= CONFIRM_S
            for j in near
        ):
            out.append((t, v))
    return out


def rises(before, t_before, value, t) -> np.ndarray:
    """A count may stay or rise, by at most :data:`MAX_JUMP` and
    :data:`MAX_RATE` a second."""
    gain = value - before
    return (gain >= 0) & (gain <= MAX_JUMP + MAX_RATE * (t - t_before))


def falls(before, t_before, value, t) -> np.ndarray:
    """A quota may stay or fall to no less than half (a player leaving)."""
    return (value <= before) & (2 * value >= before)


def fit_steps(
    times: list[float],
    readings: list[tuple[float, int]],
    rising: bool,
    confirm: bool = True,
) -> list[int | None]:
    """A count that only rises (``rising``, :func:`rises`) or a quota that
    only falls (:func:`falls`), at each of ``times``, from its readings
    ``(t, value)``: the longest chain of readings, :func:`confirmed` ones
    with ``confirm`` (a count read as any of its :func:`variants`, the
    likelier on a tie), that keeps that course; between two of them a count
    rises in even steps, a quota falls at the second; None before the
    first."""
    pool = confirmed(readings) if confirm else readings
    cands = [(t, w) for t, v in pool for w in (variants(v) if rising else [v])]
    chain = longest_chain(
        np.array([t for t, _ in cands]),
        np.array([w for _, w in cands]),
        rises if rising else falls,
    )
    kept = [cands[i] for i in chain]
    out = []
    j = 0
    for t in times:
        while j < len(kept) and kept[j][0] <= t:
            j += 1
        if j == 0:
            out.append(None)
        elif j == len(kept) or not rising:
            out.append(kept[j - 1][1])
        else:
            (t0, v0), (t1, v1) = kept[j - 1], kept[j]
            out.append(v0 + int((v1 - v0) * (t - t0) / (t1 - t0) + 0.5))
    return out


def fit_wave(
    times: list[float],
    readings: list[tuple[float, int, int]],
    confirm: bool = True,
) -> list[tuple[int | None, int | None]]:
    """The cleaned counter ``(delivered, quota)`` at each of ``times`` (one
    wave's samples) from its readings ``(t, delivered, quota)``: the count
    and the quota each fitted on its own (:func:`fit_steps`; the sparkles
    of a quota met break its digits more often than the count's). The
    quota before its first reading is the first one read, the count 0 if
    the first one read is (else the wave was under way: unknown until
    read). Without ``confirm``, a count read once counts too: in a track
    read once a second, a rising count is seldom read twice (the quota,
    which stays, is always confirmed)."""
    delivered = fit_steps(
        times, [(t, d) for t, d, _ in readings if d <= MAX_DELIVERED], True, confirm
    )
    quota = fit_steps(times, [(t, q) for t, _, q in readings if q > 0], False)
    first_quota = next((q for q in quota if q is not None), None)
    if next((d for d in delivered if d is not None), None) == 0:
        delivered = [0 if d is None else d for d in delivered]
    return [(d, first_quota if q is None else q) for d, q in zip(delivered, quota)]


def countdown_end(wave: dict) -> float:
    """When a wave's countdown ended: the index's ``end_s``, the last timer
    read. One not followed ``to_zero`` but to within :data:`UNSEEN_S` of it
    ran out with the HUD hidden: 100 s after its start."""
    seen = wave["end_s"] - wave["start_s"]
    if not wave.get("to_zero", True) and seen >= WAVE_S - UNSEEN_S:
        return max(wave["end_s"], wave["start_s"] + WAVE_S)
    return wave["end_s"]


def wave_windows(job: dict) -> list[tuple[float, float]]:
    """Each wave's window ``[start, end)``: from :data:`WAIT_S` before its
    countdown to :data:`AFTER_S` after it (:func:`countdown_end`), not past
    the middle of the pause to a neighbour."""
    waves = job["waves"]
    windows = []
    for i, w in enumerate(waves):
        start, end = w["start_s"] - WAIT_S, countdown_end(w) + AFTER_S
        if i > 0:
            start = max(start, (countdown_end(waves[i - 1]) + w["start_s"]) / 2)
        if i + 1 < len(waves):
            end = min(end, (countdown_end(w) + waves[i + 1]["start_s"]) / 2)
        windows.append((start, end))
    return windows


def alive_counts(samples: list[dict], half: int = 2) -> list[int | None]:
    """Players standing at each sample whose four icons were all read while
    the reader saw the HUD (a dark scene without it would read as four
    down): the median of the counts read within ``half`` samples of it."""
    raw = [
        None
        if None in s["icons"] or (s["timer"], s["wave"], s["eggs"]) == (None,) * 3
        else sum(s["icons"])
        for s in samples
    ]
    out = []
    for i, v in enumerate(raw):
        near = [u for u in raw[max(0, i - half) : i + half + 1] if u is not None]
        out.append(None if v is None else int(np.median(near)))
    return out


def timeline(job: dict, samples: list[dict]) -> list[dict]:
    """The rows of a job's ``eggs.jsonl`` (see the module) from its samples
    (:func:`read_job`)."""
    rows = [
        {"t": s["t"], "wave": None, "delivered": None, "quota": None, "alive": a}
        for s, a in zip(samples, alive_counts(samples))
    ]
    for wave, (start, end) in zip(job["waves"], wave_windows(job)):
        inside = [i for i, s in enumerate(samples) if start <= s["t"] < end]
        for i in inside:
            rows[i]["wave"] = wave["wave"]
            if wave.get("extra"):
                rows[i]["extra"] = True
        if wave.get("extra") or not inside:
            continue
        readings = [
            (samples[i]["t"], *samples[i]["eggs"]) for i in inside if samples[i]["eggs"]
        ]
        fitted = fit_wave([samples[i]["t"] for i in inside], readings)
        for i, (delivered, quota) in zip(inside, fitted):
            rows[i]["delivered"] = delivered
            rows[i]["quota"] = quota
    return rows


def wave_totals(
    job: dict, rows: list[dict]
) -> list[tuple[int, int | None, int | None]]:
    """Each wave's ``(wave, delivered, quota)`` at its window's end (None in
    the King Salmonid's wave): the last row with a count, as a file made when
    the window was shorter (before :func:`countdown_end`) has none in its last
    rows."""
    out = []
    for wave, (start, end) in zip(job["waves"], wave_windows(job)):
        counted = [
            r for r in rows if start <= r["t"] < end and r["delivered"] is not None
        ]
        final = counted[-1] if counted else {}
        out.append((wave["wave"], final.get("delivered"), final.get("quota")))
    return out


def eggs_path(root: Path, job: dict) -> Path:
    """Where a job's ``eggs.jsonl`` lives: ``<channel folder>/eggs/<video
    id>/job-NN.jsonl`` in the corpus folder ``root``."""
    folder = Path(job["video"]).parent
    return Path(root) / folder / "eggs" / job["id"] / f"job-{job['job']:02d}.jsonl"


def write_job(path: Path, rows: list[dict]) -> None:
    """Write a job's rows as JSON lines (under a temporary name, then
    renamed)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    write_atomic(path, "".join(json.dumps(r) + "\n" for r in rows).encode())


def read_eggs(path: Path) -> list[dict]:
    """A job's rows from its ``eggs.jsonl``."""
    return [json.loads(line) for line in Path(path).read_text().splitlines()]


def covers(path: Path, job: dict, every_s: float = EVERY_S) -> bool:
    """Whether the ``eggs.jsonl`` at ``path`` holds the job's range: its
    first and last rows within a sample of the job's start and end. Files
    go by the job's number in its video, which a new cut may give another
    job."""
    if not Path(path).exists():
        return False
    rows = read_eggs(path)
    return (
        bool(rows)
        and abs(rows[0]["t"] - job["start_s"]) <= every_s
        and abs(rows[-1]["t"] - job["end_s"]) <= 2 * every_s
    )
