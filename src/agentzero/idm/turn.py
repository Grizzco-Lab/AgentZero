"""The camera turn per frame, the effect that gyro aiming and the right stick share.

In Splatoon 3 with motion controls, the camera turns sideways with gyro yaw
*and* the right stick's x, and up and down with gyro pitch only (the stick's
y does nothing). Any mix of yaw and stick that gives the same sideways turn
looks the same on screen: players twist the controller where they can and
push the stick where the wrist cannot twist further. So the IDM also
predicts the turn itself, whose value the video does show:

    turn_x = a * yaw + b * (stick_x - STICK_CENTER)
    turn_y = c * pitch

in pixels per frame at 640 x 360, with the gyro's rest bias removed
(:func:`agentzero.idm.actions.turn`). One fit per game settings gives ``a``,
``b`` and ``c`` (the game's sensitivity settings and the invert options end
up in them):

1. **Camera motion.** Phase correlation between consecutive frames
   (:func:`agentzero.data.calibrate.frame_motion`) in the four cells of a
   4 x 4 grid above the screen's centre (:data:`TURN_CELLS`), and their
   median. The player's character stands in the middle and moves with the
   camera, and the HUD sits in the corners; the upper middle shows the
   scenery, whose shift is the camera's turn. On the whole picture, the
   same fit finds a gyro slope 2 to 8 times smaller, since the still parts
   pull the correlation peak to 0.
2. **Aiming frames.** As for calibration
   (:func:`agentzero.data.calibrate.aiming_mask`): clear gyro or stick input,
   no running, frames where the game follows the controller. Actions are
   aligned with the calibrated delay, so frame ``t``'s input shows in the
   shift from ``t`` to ``t + 1``.
3. **Robust fit.** Huber regression (iteratively reweighted least squares)
   with an offset, so the jumps, cuts and hits that phase correlation also
   catches weigh little. On the recorded sessions (all with motion
   sensitivity 4.5 and stick sensitivity 5) the shared fit is ``a`` 7.68
   pixels per degree, ``b`` -0.0105 pixels per raw stick unit and ``c``
   -4.93, so a stick pushed all the way (about 1500 units) turns like
   about 2 degrees of yaw per frame; a session's own fit explains 28 to 59%
   of its sideways motion's variance and 11 to 64% of the vertical. The
   stick's effect is not quite linear (small deflections turn less, full
   ones about 25% more than the line); the line is kept for now.
4. **One map per game settings.** The sessions recorded with the same
   game settings share one fit over all their aiming frames
   (``source: settings``); each session's own fit, with bootstrap
   intervals, is kept under ``own`` for comparison. The game turns the
   camera by the settings alone, and on the recorded sessions the own
   fits agree on ``b / a`` (the stick's worth in yaw, which decides which
   mixes are equivalent: -0.0011 to -0.0014, intervals overlapping) but
   not on the scale ``a`` (7.4 to 11, intervals apart), which reflects how
   well phase correlation follows each scene rather than the game. An IDM
   trained on the shared map scored as well as or better than one trained
   on the per-session fits.

The fits go to ``sessions.json`` under ``turn`` (see
:func:`agentzero.data.session.read_sessions`). Usage::

    uv run python -m agentzero.idm.turn --all /path/to/Dataset
"""

import argparse
import json
from pathlib import Path

import numpy as np

from agentzero.data.calibrate import aiming_mask, bursts, frame_motion
from agentzero.data.controllable import controllable_mask
from agentzero.data.dataset import decodable_frames, open_video
from agentzero.data.session import (
    SESSIONS_FILE,
    Segment,
    Session,
    find_sessions,
    load_session,
    read_sessions,
)
from agentzero.idm.actions import STICK_CENTER, gyro_bias

METHOD_VERSION = 1
"""Bumped when the fit changes."""

TURN_CELLS = (slice(0, 180), slice(160, 480))
"""Rows and columns of a 360 x 640 frame whose four 90 x 160 cells measure
the camera's turn: the top two rows of a 4 x 4 grid, middle two columns."""

CELL = (90, 160)
"""Height and width of one cell."""

BOOTSTRAP = 200
"""Resamplings of the aiming bursts for the coefficients' 90% intervals."""

HUBER_K = 1.345
"""Residuals beyond this many robust standard deviations weigh less."""

CHUNK = 256
"""Frames decoded at a time."""


def segment_turn_motion(segment: Segment) -> np.ndarray:
    """float32 ``[F - 1, 2]``: the median shift of the :data:`TURN_CELLS`
    from each frame of ``segment`` to the next, in pixels at 360p."""
    decoder = open_video(segment, 360, 640)
    frames = decodable_frames(segment)
    rows, cols = TURN_CELLS
    motion = []
    for start in range(0, frames - 1, CHUNK):
        stop = min(start + CHUNK + 1, frames)
        grey = decoder.get_frames_in_range(start, stop).data.float().mean(1)
        area = grey[:, rows, cols].numpy()
        h, w = CELL
        cells = [
            frame_motion(area[:, i : i + h, j : j + w])
            for i in range(0, area.shape[1], h)
            for j in range(0, area.shape[2], w)
        ]
        motion.append(np.median(np.stack(cells), 0))
    return np.concatenate(motion) if motion else np.zeros((0, 2), np.float32)


def huber_fit(x: np.ndarray, y: np.ndarray, iterations: int = 30) -> np.ndarray:
    """Huber regression of ``y`` on ``x`` ``[N, D]`` plus an offset;
    returns the ``D`` slopes."""
    x = np.column_stack([np.ones(len(x)), x])
    weights = np.ones(len(y))
    for _ in range(iterations):
        root = np.sqrt(weights)
        beta = np.linalg.lstsq(x * root[:, None], y * root, rcond=None)[0]
        residual = np.abs(y - x @ beta)
        scale = 1.4826 * np.median(residual) + 1e-9
        weights = np.minimum(1.0, HUBER_K * scale / np.maximum(residual, 1e-12))
    return beta[1:]


def aiming_samples(session: Session) -> dict[str, np.ndarray]:
    """The aiming frames of a session (all segments): ``yaw``, ``pitch`` and
    ``stick`` (x minus :data:`STICK_CENTER`) as inputs, ``dx`` and ``dy``
    the camera motion they caused, ``frame_s`` each frame's duration and
    ``burst`` the aiming burst each frame belongs to (numbered across the
    session)."""
    parts, first_burst = [], 0
    for segment in session.segments:
        a = segment.actions
        motion = segment_turn_motion(segment)
        n = len(motion)
        gyro = a.gyro[:n] - gyro_bias(a.gyro, a.mask)
        sticks = a.sticks[:n].astype(np.float64)
        ok = controllable_mask(session.name, segment.video.name, len(a))[:n]
        aim = aiming_mask(gyro, sticks, a.mask[:n], segment.fps) & ok
        burst = np.zeros(n, np.int64)
        runs = bursts(aim)
        for k, (start, stop) in enumerate(runs):
            burst[start:stop] = first_burst + k
        first_burst += len(runs)
        parts.append(
            {
                "yaw": gyro[aim, 2],
                "pitch": gyro[aim, 1],
                "stick": sticks[aim, 2] - STICK_CENTER,
                "dx": motion[aim, 0],
                "dy": motion[aim, 1],
                "frame_s": np.full(int(aim.sum()), 1 / segment.fps),
                "burst": burst[aim],
            }
        )
    return {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}


def fit(samples: dict[str, np.ndarray], bootstrap: int = 0, seed: int = 0) -> dict:
    """``a``, ``b``, ``c`` of :func:`turn` from :func:`aiming_samples`, with
    the seconds of aiming and each direction's R². With ``bootstrap``
    resamplings of the aiming bursts, also ``interval``: the 90% interval of
    ``a``, ``b``, ``c`` and ``b / a`` (the stick's worth in degrees of yaw
    per raw unit, which decides which mixes count as the same turn)."""
    aiming_s = float(samples["frame_s"].sum())
    if len(samples["dx"]) < 30:
        return {"a": None, "b": None, "c": None, "aiming_s": round(aiming_s, 1)}
    x = np.stack([samples["yaw"], samples["stick"]], 1)
    a, b = huber_fit(x, samples["dx"])
    (c,) = huber_fit(samples["pitch"][:, None], samples["dy"])

    def r2(prediction, y):
        residual = y - prediction
        residual -= np.median(residual)
        return 1 - np.mean(residual**2) / np.var(y)

    result = {
        "a": round(float(a), 4),
        "b": round(float(b), 7),
        "c": round(float(c), 4),
        "aiming_s": round(aiming_s, 1),
        "r2_x": round(float(r2(x @ [a, b], samples["dx"])), 3),
        "r2_y": round(float(r2(c * samples["pitch"], samples["dy"])), 3),
        "method": METHOD_VERSION,
    }
    if bootstrap:
        rng = np.random.default_rng(seed)
        ids = np.unique(samples["burst"])
        rows = {i: np.flatnonzero(samples["burst"] == i) for i in ids}
        draws = []
        for _ in range(bootstrap):
            chosen = np.concatenate([rows[i] for i in rng.choice(ids, len(ids))])
            a_, b_ = huber_fit(x[chosen], samples["dx"][chosen])
            (c_,) = huber_fit(samples["pitch"][chosen, None], samples["dy"][chosen])
            draws.append([a_, b_, c_, b_ / a_])
        low, high = np.percentile(draws, [5, 95], axis=0)
        result["interval"] = {
            name: [float(f"{lo:.4g}"), float(f"{hi:.4g}")]
            for name, lo, hi in zip(("a", "b", "c", "b_over_a"), low, high)
        }
    return result


def turn_coef(name: str, entries: dict | None = None) -> np.ndarray | None:
    """float32 ``[3]``: a session's ``a``, ``b``, ``c`` from
    ``sessions.json``, or None when it has no fit."""
    entries = read_sessions() if entries is None else entries
    entry = entries.get(name, {}).get("turn") or {}
    if entry.get("a") is None:
        return None
    return np.array([entry["a"], entry["b"], entry["c"]], np.float32)


def main() -> None:
    """Command line entry point."""
    parser = argparse.ArgumentParser(description="Fit each session's camera turn.")
    parser.add_argument("sessions", type=Path, nargs="*", help="session folders")
    parser.add_argument("--all", type=Path, help="every session under ROOT")
    args = parser.parse_args()
    paths = list(args.sessions) + (find_sessions(args.all) if args.all else [])
    if not paths:
        parser.error("give session folders or --all ROOT")

    samples, settings = {}, {}
    for path in paths:
        session = load_session(path)
        samples[session.name] = aiming_samples(session)
        settings[session.name] = settings_key(session)
    entries = read_sessions()
    for name, result in fit_sessions(samples, settings).items():
        entries.setdefault(name, {})["turn"] = result
        print(describe(name, result), flush=True)
    SESSIONS_FILE.write_text(json.dumps(entries, indent=2, sort_keys=True) + "\n")


def settings_key(session: Session) -> str:
    """The game settings a session was played with, as a string that groups
    the sessions sharing one turn fit."""
    return json.dumps(session.info.get("game_settings"), sort_keys=True)


def fit_sessions(
    samples: dict[str, dict[str, np.ndarray]], settings: dict[str, str]
) -> dict[str, dict]:
    """Each session's ``turn`` entry: the fit pooled over the sessions with
    the same game settings (``source: settings``) and its own fit under
    ``own``, both with bootstrap intervals.

    Args:
        samples: each session's :func:`aiming_samples`.
        settings: each session's :func:`settings_key`.
    """
    groups: dict[str, dict] = {}
    for key in set(settings.values()):
        same = [samples[n] for n in samples if settings[n] == key]
        # Burst numbers restart per session: keep them apart
        pooled = {
            k: np.concatenate(
                [
                    s[k] + 100_000 * j if k == "burst" else s[k]
                    for j, s in enumerate(same)
                ]
            )
            for k in same[0]
        }
        groups[key] = fit(pooled, BOOTSTRAP)
    return {
        name: groups[settings[name]]
        | {"source": "settings", "own": fit(own, BOOTSTRAP)}
        for name, own in samples.items()
    }


def describe(name: str, result: dict) -> str:
    """One line about a session's turn fit."""
    mine = result["own"]
    return (
        f"{name}: own fit a {mine['a']} px/deg, b {mine['b']} px/unit, "
        f"c {mine['c']} px/deg (R² x {mine.get('r2_x')}, y "
        f"{mine.get('r2_y')}; {mine['aiming_s']} s aiming); uses its "
        f"settings' fit a {result['a']}, b {result['b']}, c {result['c']}"
    )


if __name__ == "__main__":
    main()
