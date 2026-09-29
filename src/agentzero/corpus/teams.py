"""Who a job is played with: a fixed team (friends, the overfishing teams
of the top players' streams) or random teammates (野良, freelance), from
the four name plates each job's intro shows.

**The plates frame** (:func:`plates_frame`): a job's intro shows the four
players' name plates in a row at the bottom of the picture, from about
:data:`INTRO_S` before wave 1's countdown. Of the frames there (four a
second), those with the plates' borders (:func:`border_score`) are kept,
and the one where all four plates are fully shown (they fade in and out)
is taken: the largest weakest-plate stroke energy.

**Matching plates** (:func:`plate_ncc`): a plate is compared by its name's
strokes, not its colors (many players use the same banner): the blurred
gradient of the name line, correlated with the other plate's over a few
pixels of shift (some intros show the plates higher). A frame counts only
if it shows the recorder's own plate (:func:`own_plate`, the one found in
most frames spread over the video); the others were the boat's scene.

**The label** (:func:`label_jobs`): frames with the same four plates (each
found in the other both ways) are one team. A job is ``fixed`` when its
team plays at least :data:`FIXED_JOBS` jobs of the video, ``random``
otherwise: random matchmaking at the top brings the same players back now
and then, the same four hardly ever three times. Jobs without an intro
(a wave-5 half of Eggstra Work, a stream joined mid-job) take the label
of the job before when it ended within a minute; else ``unknown``.

**Output**: ``<channel folder>/<video id>.teams.json`` next to the wave
table: ``{"method": 1, "jobs": {"<job>": {"team": "fixed", "id": 0,
"jobs": 27}}}``, ``id`` the team's number in the video (null for no
plates), ``jobs`` how many jobs it plays there.
"""

import json
import subprocess
from pathlib import Path

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view
from scipy.ndimage import gaussian_filter

from agentzero.corpus.store import write_atomic

METHOD = 1
"""Version of the labels (``method`` in the file)."""

INTRO_S = (21.5, 16.5)
"""The plates show between these many seconds before wave 1's countdown."""

FPS = 4
"""Frames a second looked at in that window."""

EDGES = (100, 373, 640, 913, 1187)
"""The plates' left and right edges in a 1280x720 picture."""

ROWS = (580, 690)
"""Rows of the picture holding the plates."""

NAME_ROWS = (606, 648)
"""The name line of a plate."""

NAME_X = (25, 192)
"""The part of a plate compared, from its left edge: the same on all four,
the last one short of a stream's clock in the corner."""

SHIFT = (26, 10)
"""How far (rows, columns) a plate is looked for around its place."""

MIN_BORDER = 1.0
"""Least :func:`border_score` of a frame showing the plates."""

MATCH = 0.8
"""Least correlation of two plates of one player."""

OWN = 0.85
"""Least correlation with the recorder's own plate for a frame to count."""

FIXED_JOBS = 3
"""Jobs a team plays in a video to count as fixed."""


def strips(video: Path, region: dict, start_s: float, end_s: float) -> np.ndarray:
    """The plates' rows of the game picture ``region`` scaled to 1280x720,
    :data:`FPS` frames a second over ``[start_s, end_s]`` (RGB)."""
    top, bottom = ROWS
    x, y, w, h = region["x"], region["y"], region["w"], region["h"]
    picture = f"crop={w}:{h}:{x}:{y},scale=1280:720"
    out = subprocess.run(
        [
            "ffmpeg", "-v", "error", "-nostdin", "-threads", "2",
            "-ss", f"{start_s:.2f}", "-i", str(video), "-t", f"{end_s - start_s:.2f}",
            "-vf", f"fps={FPS},{picture},crop=1280:{bottom - top}:0:{top}",
            "-f", "rawvideo", "-pix_fmt", "rgb24", "-",
        ],
        capture_output=True,
        check=True,
    ).stdout  # fmt: skip
    return np.frombuffer(out, np.uint8).reshape(-1, bottom - top, 1280, 3)


def border_score(strip: np.ndarray) -> float:
    """How clearly the borders between the plates show: the weakest of the
    three inner borders' vertical edges against the row's median."""
    gray = strip.astype(np.float32).mean(axis=-1)
    column = np.abs(np.diff(gray, axis=1))[15:95].mean(axis=0)
    borders = [column[c - 4 : c + 5].max() for c in EDGES[1:4]]
    return float(min(borders) / (np.median(column) + 1.0))


def stroke_map(strip: np.ndarray) -> np.ndarray:
    """The blurred gradient magnitude of a strip's gray, at half size."""
    gray = strip.astype(np.float32).mean(axis=-1)
    grad = np.zeros_like(gray)
    grad[1:-1] += np.abs(gray[2:] - gray[:-2])
    grad[:, 1:-1] += np.abs(gray[:, 2:] - gray[:, :-2])
    grad = gaussian_filter(grad, 2.0)
    h, w = grad.shape[0] // 2 * 2, grad.shape[1] // 2 * 2
    return grad[:h, :w].reshape(h // 2, 2, w // 2, 2).mean(axis=(1, 3))


def plates(strokes: np.ndarray) -> list[tuple[np.ndarray, np.ndarray]]:
    """Each plate's name line (from :func:`stroke_map`) and the area around
    it where another frame's plate is looked for."""
    out = []
    top = ROWS[0]
    y0, y1 = (NAME_ROWS[0] - top) // 2, (NAME_ROWS[1] - top) // 2
    dy, dx = SHIFT[0] // 2, SHIFT[1] // 2
    for i in range(4):
        x0, x1 = (EDGES[i] + NAME_X[0]) // 2, (EDGES[i] + NAME_X[1]) // 2
        name = strokes[y0:y1, x0:x1]
        area = strokes[max(0, y0 - dy) : y1 + dy, max(0, x0 - dx) : x1 + dx]
        out.append((name, area))
    return out


def plate_ncc(name: np.ndarray, area: np.ndarray) -> float:
    """The best normalized correlation of a plate's name line anywhere in
    another frame's area."""
    windows = sliding_window_view(area, name.shape)
    windows = windows - windows.mean(axis=(2, 3), keepdims=True)
    t = name - name.mean()
    num = (windows * t).sum(axis=(2, 3))
    den = np.sqrt((windows**2).sum(axis=(2, 3)) * (t**2).sum()) + 1e-6
    return float((num / den).max())


def found(a: list, b: list, least: float = MATCH) -> int:
    """How many of frame ``a``'s plates show in frame ``b`` (from
    :func:`plates`)."""
    return sum(max(plate_ncc(name, area) for _, area in b) >= least for name, _ in a)


def plates_frame(video: Path, region: dict, job: dict) -> np.ndarray | None:
    """The stroke map (:func:`stroke_map`) of a job's intro frame with all
    four plates shown, None when the job has no intro (it starts past wave
    1) or no frame shows the plates."""
    first = job["waves"][0]
    if first["wave"] != 1:
        return None
    start = max(0.0, first["start_s"] - INTRO_S[0])
    best = None
    for strip in strips(video, region, start, start + INTRO_S[0] - INTRO_S[1]):
        if border_score(strip) < MIN_BORDER:
            continue
        strokes = stroke_map(strip)
        weakest = min(float(name.mean()) for name, _ in plates(strokes))
        if best is None or weakest > best[0]:
            best = (weakest, strokes)
    return None if best is None else best[1]


def own_plate(frames: dict[int, list]) -> np.ndarray | None:
    """The recorder's own plate: of up to 12 frames spread over the video,
    the plate found in most of the others."""
    order = sorted(frames)
    picks = sorted({order[round(k * (len(order) - 1) / 11)] for k in range(12)})
    best, own = 0, None
    for a in picks:
        counts = np.zeros(4)
        for b in picks:
            if b != a:
                counts += [
                    max(plate_ncc(name, area) for _, area in frames[b]) >= OWN
                    for name, _ in frames[a]
                ]
        if counts.max() > best:
            best, own = counts.max(), frames[a][int(np.argmax(counts))][0]
    return own


def label_jobs(jobs: list[dict], strokes: dict[int, np.ndarray]) -> dict[str, dict]:
    """Each job's label (see the module) from the stroke maps of its intro
    (:func:`plates_frame`, by job number)."""
    frames = {j: plates(s) for j, s in strokes.items()}
    own = own_plate(frames) if frames else None
    valid = [
        j
        for j in sorted(frames)
        if own is not None and max(plate_ncc(own, area) for _, area in frames[j]) >= OWN
    ]
    teams: list[list[int]] = []
    for j in valid:
        for team in teams:
            ref = frames[team[0]]
            if found(frames[j], ref) == 4 and found(ref, frames[j]) == 4:
                team.append(j)
                break
        else:
            teams.append([j])
    out: dict[str, dict] = {}
    for number, team in enumerate(teams):
        for j in team:
            kind = "fixed" if len(team) >= FIXED_JOBS else "random"
            out[str(j)] = {"team": kind, "id": number, "jobs": len(team)}
    jobs = sorted(jobs, key=lambda job: job["job"])
    for before, job in zip([None, *jobs], jobs):
        if str(job["job"]) in out:
            continue
        near = before is not None and job["start_s"] - before["end_s"] < 60
        if near and job["waves"][0]["wave"] != 1 and str(before["job"]) in out:
            out[str(job["job"])] = out[str(before["job"])]
        else:
            out[str(job["job"])] = {"team": "unknown", "id": None, "jobs": None}
    return out


def teams_path(root: Path, video: str) -> Path:
    """Where a video's labels live: ``<channel folder>/<video id>.teams.json``
    (``video`` as in the segment index)."""
    return Path(root) / Path(video).with_suffix(".teams.json")


def label_video(root: Path, jobs: list[dict]) -> dict:
    """Label the jobs of one video (lines of the segment index) and write
    its ``teams.json``; returns the labels by job number."""
    video = jobs[0]["video"]
    table = Path(root) / Path(video).with_suffix(".wave_starts.json")
    region = json.loads(table.read_text()).get("region") if table.is_file() else None
    region = region or {"x": 0, "y": 0, "w": jobs[0]["width"], "h": jobs[0]["height"]}
    strokes = {}
    for job in jobs:
        s = plates_frame(Path(root) / video, region, job)
        if s is not None:
            strokes[job["job"]] = s
    labels = label_jobs(jobs, strokes)
    text = json.dumps({"method": METHOD, "jobs": labels}, indent=1) + "\n"
    write_atomic(teams_path(root, video), text.encode())
    return labels
