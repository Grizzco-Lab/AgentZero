"""Measure each session's ``video_delay_ms`` from camera motion.

In Splatoon 3, gyro aiming and the right stick turn the camera at once, so the
video's camera motion follows the controller's rotation by the input-to-video
delay. For every pair of consecutive frames, phase correlation on a
grayscale, downscaled centre crop (away from the HUD, Hann-windowed) gives the
camera's shift. Three signals are cross-correlated with it over lags of
:data:`LAGS` frames, per window of :data:`WINDOW` frames:

- ``gyro_z`` (yaw rate) with the horizontal shift, positively,
- ``gyro_y`` (pitch rate) with the vertical shift, negatively,
- ``stick_rx`` (right stick x) with the horizontal shift, negatively.

The signs (see :data:`SIGNS`, measured on sessions checked by eye) are
required: a peak of the other sign is noise or a distractor, so a session
whose correlations are all noise ends with low or no confidence rather than
a made-up delay.

Frames without controller reports are left out and windows with little camera
motion (menus, the lobby) are skipped. The session's delay is the median of
the per-window, per-signal lags weighted by their correlation, with sub-frame
peaks from a parabola. Results go to
:data:`~agentzero.data.session.CALIBRATION_FILE`. Usage::

    uv run agentzero-calibrate <session_dir>... [--all ROOT] [--force]
"""

import argparse
import json
from pathlib import Path

import numpy as np

from agentzero.data.dataset import open_video
from agentzero.data.session import (
    CALIBRATION_FILE,
    Segment,
    find_sessions,
    load_session,
    read_calibration,
)

METHOD_VERSION = 3
"""Bumped when the method changes, so older results can be told apart."""

LAGS = range(-5, 31)
"""Lags searched, in frames."""

WINDOW = 2000
"""Frames per window."""

SIGNS = {"gyro_z": 1, "gyro_y": -1, "stick_rx": -1}
"""Expected sign of each signal's correlation with the camera's shift."""

MIN_CORRELATION = 0.1
"""Correlations below this are not used."""

MIN_MOVING = 0.3
"""Windows where fewer frames than this show camera motion are skipped."""

MOTION_SIZE = (180, 320)
"""Height and width frames are decoded at to measure motion."""

MOTION_CROP = (slice(36, 144), slice(48, 272))
"""Centre crop of the downscaled frame, away from the HUD."""

CHUNK = 256
"""Frames decoded at a time."""


def frame_motion(gray: np.ndarray) -> np.ndarray:
    """Shift from each frame to the next by phase correlation.

    Args:
        gray: float ``[N, H, W]`` grayscale frames.

    Returns:
        float32 ``[N - 1, 2]``: whole-pixel ``(dx, dy)`` of frame ``i + 1``
        relative to frame ``i``.
    """
    n, h, w = gray.shape
    window = np.outer(np.hanning(h), np.hanning(w)).astype(np.float32)
    spectra = np.fft.fft2(gray.astype(np.float32) * window)
    cross = spectra[1:] * np.conj(spectra[:-1])
    cross /= np.abs(cross) + 1e-9
    peaks = np.fft.ifft2(cross).real.reshape(n - 1, -1).argmax(1)
    y, x = np.unravel_index(peaks, (h, w))
    x = np.where(x < w // 2, x, x - w)
    y = np.where(y < h // 2, y, y - h)
    return np.stack([x, y], 1).astype(np.float32)


def segment_motion(segment: Segment, max_frames: int | None = None) -> np.ndarray:
    """Camera shift from each frame of ``segment`` to the next, ``[F - 1, 2]``,
    over the first ``max_frames`` frames if given."""
    decoder = open_video(segment, *MOTION_SIZE)
    frames = min(len(segment), max_frames or len(segment))
    motion = []
    for start in range(0, frames - 1, CHUNK):
        stop = min(start + CHUNK + 1, frames)
        batch = decoder.get_frames_in_range(start, stop).data.numpy()
        gray = batch.mean(1, dtype=np.float32)[:, *MOTION_CROP]
        motion.append(frame_motion(gray))
    return np.concatenate(motion) if motion else np.zeros((0, 2), np.float32)


def lag_correlation(
    series: np.ndarray,
    target: np.ndarray,
    valid: np.ndarray,
    sign: int = 1,
    lags=LAGS,
) -> tuple[float, float]:
    """Lag at which ``target`` best follows ``series``.

    Correlates ``series[i]`` with ``target[i + lag]`` over the ``i`` where
    ``valid[i]``, takes the lag where ``sign * correlation`` is largest (a
    peak of the other sign is a distractor, never the answer) and refines it
    with a parabola through the neighbouring lags.

    Returns:
        The lag in (fractional) frames and the correlation at the peak. The
        correlation is 0 when no lag has the expected sign, or when the peak
        is at either end of ``lags`` and may lie outside them.
    """
    n = len(series)
    correlations = []
    for lag in lags:
        i = np.arange(max(0, -lag), min(n, n - lag))
        i = i[valid[i]]
        a, b = series[i], target[i + lag]
        ok = len(i) > 2 and a.std() > 0 and b.std() > 0
        correlations.append(np.corrcoef(a, b)[0, 1] if ok else 0.0)
    scores = sign * np.array(correlations)
    k = int(np.argmax(scores))
    if scores[k] <= 0 or not 0 < k < len(scores) - 1:
        return float(lags[k]), 0.0
    y0, y1, y2 = scores[k - 1 : k + 2]
    curvature = y0 - 2 * y1 + y2
    offset = 0.5 * (y0 - y2) / curvature if curvature < 0 else 0.0
    return lags[k] + offset, float(correlations[k])


def weighted_median(values: np.ndarray, weights: np.ndarray) -> float:
    """Median of ``values`` where each counts with its weight."""
    order = np.argsort(values)
    cumulative = np.cumsum(weights[order])
    return float(values[order][np.searchsorted(cumulative, cumulative[-1] / 2)])


def segment_estimates(
    segment: Segment, max_frames: int | None = None
) -> tuple[list[dict], int]:
    """Lag estimates of one segment aligned without video delay, over the
    first ``max_frames`` frames if given.

    Returns:
        One ``{"segment", "window", "signal", "lag_frames", "lag_ms", "corr"}``
        per used window and signal, and the number of skipped windows.
    """
    actions = segment.actions
    motion = segment_motion(segment, max_frames)
    n = len(motion)
    signals = {
        "gyro_z": (actions.gyro[:n, 2], motion[:, 0]),
        "gyro_y": (actions.gyro[:n, 1], motion[:, 1]),
        "stick_rx": (actions.sticks[:n, 2] - 2048, motion[:, 0]),
    }
    valid = actions.mask[:n]
    moving = np.any(motion != 0, 1)
    estimates, skipped = [], 0
    for start in range(0, n, WINDOW):
        stop = min(start + WINDOW, n)
        if stop - start < WINDOW // 4 and start > 0:
            break  # too short a tail; its frames are few
        if valid[start:stop].mean() < 0.5 or moving[start:stop].mean() < MIN_MOVING:
            skipped += 1
            continue
        for name, (series, target) in signals.items():
            lag, corr = lag_correlation(
                series[start:stop], target[start:stop], valid[start:stop], SIGNS[name]
            )
            estimates.append(
                {
                    "segment": segment.video.name,
                    "window": [start, stop],
                    "signal": name,
                    "lag_frames": round(lag, 2),
                    "lag_ms": round(lag * 1000 / segment.fps, 1),
                    "corr": round(corr, 3),
                }
            )
    return estimates, skipped


def calibrate(path: str | Path, max_frames: int | None = None) -> dict:
    """Measure a session's ``video_delay_ms``, from the first ``max_frames``
    frames of each segment if given.

    Returns:
        ``video_delay_ms`` (None when nothing could be measured), a
        ``confidence`` of ``high`` (at least 3 estimates, spread within one
        frame), ``medium`` (at least 3, within two frames), ``low`` or
        ``none``, the spread (weighted mean absolute deviation) in ms,
        per-signal summaries, every window's estimates and the method
        version.
    """
    session = load_session(path, video_delay_ms=0.0)
    estimates, skipped = [], 0
    for segment in session.segments:
        found, missed = segment_estimates(segment, max_frames)
        estimates += found
        skipped += missed
    # Correlations are 0 or of the expected sign, so their size is the weight
    used = [e for e in estimates if abs(e["corr"]) >= MIN_CORRELATION]
    frame_ms = 1000 / session.segments[0].fps if session.segments else 0.0
    result = {
        "video_delay_ms": None,
        "confidence": "none",
        "spread_ms": None,
        "estimates": len(used),
        "skipped_windows": skipped,
        "signals": {},
        "windows": estimates,
        "method": METHOD_VERSION,
    }
    if not used:
        return result
    lags = np.array([e["lag_ms"] for e in used])
    weights = np.array([abs(e["corr"]) for e in used])
    delay = weighted_median(lags, weights)
    spread = float(np.average(np.abs(lags - delay), weights=weights))
    if len(used) >= 3 and spread <= frame_ms:
        confidence = "high"
    elif len(used) >= 3 and spread <= 2 * frame_ms:
        confidence = "medium"
    else:
        confidence = "low"
    for name in SIGNS:
        mine = [e for e in used if e["signal"] == name]
        if mine:
            result["signals"][name] = {
                "lag_ms": round(
                    weighted_median(
                        np.array([e["lag_ms"] for e in mine]),
                        np.array([abs(e["corr"]) for e in mine]),
                    ),
                    1,
                ),
                "corr": round(float(np.mean([abs(e["corr"]) for e in mine])), 3),
                "windows": len(mine),
            }
    result |= {
        "video_delay_ms": round(delay, 1),
        "confidence": confidence,
        "spread_ms": round(spread, 1),
    }
    return result


def main() -> None:
    """Command line entry point."""
    parser = argparse.ArgumentParser(description="Measure sessions' video delay.")
    parser.add_argument("sessions", type=Path, nargs="*", help="session folders")
    parser.add_argument("--all", type=Path, help="calibrate every session under ROOT")
    parser.add_argument(
        "--force", action="store_true", help="redo sessions already calibrated"
    )
    args = parser.parse_args()

    paths = list(args.sessions) + (find_sessions(args.all) if args.all else [])
    if not paths:
        parser.error("give session folders or --all ROOT")
    for path in paths:
        cache = read_calibration()
        known = cache.get(path.name, {})
        if known.get("method") == METHOD_VERSION and not args.force:
            result = known
        else:
            result = calibrate(path)
            cache[path.name] = result
            CALIBRATION_FILE.write_text(json.dumps(cache, indent=2) + "\n")
        signals = "  ".join(
            f"{name} {s['lag_ms']:.0f} ms (r {s['corr']:.2f}, {s['windows']})"
            for name, s in result["signals"].items()
        )
        delay = result["video_delay_ms"]
        delay = "   —   " if delay is None else f"{delay:5.0f} ms"
        print(
            f"{path.name}  {delay}  {result['confidence']:<6}  "
            f"spread {result['spread_ms']} ms  {signals}",
            flush=True,
        )


if __name__ == "__main__":
    main()
