"""Measure each session's ``video_delay_ms`` from camera motion.

In Splatoon 3, gyro aiming and the right stick turn the camera at once, so the
video's camera motion follows the controller's rotation by the input-to-video
delay. The method (version :data:`METHOD_VERSION`):

1. **Camera motion.** For every pair of consecutive frames, phase correlation
   on a grayscale 360p centre crop (away from the HUD, Hann-windowed) gives
   the camera's shift ``(dx, dy)`` in pixels, refined below a pixel with a
   parabola through the correlation peak.
2. **Aiming frames.** Only frames with clear aiming input count: gyro yaw or
   pitch above :data:`AIM_DPS`, or the right stick's x off centre by more
   than :data:`AIM_STICK`, grown by :data:`AIM_GROW` frames so that starts
   and ends of a movement count too. Frames where the left stick is pushed
   past :data:`WALK_STICK` are left out, since running moves the picture as
   well, and so are frames without controller reports. Consecutive aiming
   frames form a burst.
3. **Joint fit per lag.** For each lag ``L`` in :data:`LAGS` frames, least
   squares over all aiming frames of the session fit
   ``dx[t + L] = a·gyro_z[t] + b·(stick_x[t] − 2048)`` and
   ``dy[t + L] = c·gyro_y[t]`` (with offsets). Yaw and the stick turn the
   camera the same way, so ``a`` and ``b`` must have opposite signs (which
   one is positive depends on the game's invert setting); a fit breaking
   that drops the offending term. The lag explaining the most of the
   motion's variance (R²) wins, refined below a frame with a parabola.
4. **Confidence.** The aiming bursts are resampled
   (:data:`BOOTSTRAP` times) and the fit repeated; the 90% interval of the
   lags says how sure the estimate is. ``high``: the interval is within ±1
   frame and there are at least :data:`HIGH_AIMING_S` seconds of aiming;
   ``medium``: within ±2 frames and :data:`MEDIUM_AIMING_S` seconds;
   ``low`` otherwise, and ``none`` without aiming. A weak fit is ``low``
   whatever its interval, with a ``reason``: one explaining less than
   :data:`MIN_R2` of the motion's variance, or whose best lag hardly stands
   out of the lag curve (:func:`sharpness` below :data:`MIN_SHARPNESS`).

5. **Button events.** Where aiming says little (the camera barely follows
   the controller in some scenes), presses of :data:`EVENT_BUTTON` (jump,
   squid roll) still move the picture up or down at once. Only presses
   likely to start a jump count: fresh ones (the button free for
   :data:`EVENT_FRESH_S` before; pressing in the air does nothing) with a
   calm picture just before. The average vertical shift ``|dy|`` around
   them, minus the same average around matched moments without a press,
   rises steeply a few frames after the press; that lag, plus
   :data:`EVENT_OFFSET_MS` (the jump's own animation latency, measured
   against confident aiming on 2026-09-25_11-26-22, 13-06-16 and 11-55-36:
   +33, +26 and +65 ms), estimates the delay. Resampling the presses gives
   its interval, widened by the offset's own spread
   (:data:`EVENT_OFFSET_SPREAD_MS`).
6. **Combined.** When both estimates are usable (high or medium) and agree
   within their intervals, they are averaged weighted by their inverse
   variances; when only one is usable, it is taken; when they disagree, the
   one with the narrower interval is taken a confidence level lower, and
   the entry says so (``disagree``, ``reason``). A session whose combined
   estimate is high or medium gets ``source: session``.

Every session also belongs to a setup era (:data:`ERAS`): before and after
the studio started stamping frames with the capture card's own clock. A
session without a usable estimate of its own falls back to its era's
delay (``source: setup``): the average of the era's usable sessions, with an
interval covering how much they differ.

7. **Setup check.** A session's own estimate is compared with the delay of
   its era's *other* sessions (``setup`` of :func:`combine`); estimates
   whose intervals do not overlap disagree. An estimate that disagrees with
   the era stands (at most ``medium``) only if the other method backs it:
   both were averaged, or the other one, whatever its confidence, agrees
   with it and not with the era; then it is the era that does not fit this
   session. When aiming and events disagree with each other, the one the
   era agrees with is taken (at most ``medium``). Otherwise the session's
   estimate is the outlier: it drops to ``low`` and the session takes the
   setup delay. ``reason`` says what happened. Every run combines and
   checks afresh from ``aiming`` and ``events``, so running it again
   changes nothing.

Entries the user set by hand (``source: manual``, written by the studio's
Inkspector) are never replaced, unless ``--replace-manual`` is given; the
computed result is kept under ``computed`` next to them (combined and
checked like the others, the manual delay counting as one of the era's).

Results go to :data:`~agentzero.data.session.CALIBRATION_FILE`. Usage::

    uv run agentzero-calibrate <session_dir>... [--all ROOT] [--force]
        [--replace-manual]
"""

import argparse
import copy
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from agentzero.data.controller import BUTTON_NAMES
from agentzero.data.dataset import decodable_frames, open_video
from agentzero.data.session import (
    CALIBRATION_FILE,
    Segment,
    find_sessions,
    load_session,
    read_calibration,
)

METHOD_VERSION = 6
"""Bumped when the method changes, so older results can be told apart."""

LAGS = np.arange(-5, 31)
"""Lags searched, in frames."""

AIM_DPS = 15.0
"""Gyro yaw or pitch rate, in °/s, that counts as aiming."""

AIM_STICK = 300
"""Right stick x deflection (raw units from 2048) that counts as aiming."""

AIM_GROW = 5
"""Frames added before and after aiming input."""

WALK_STICK = 1500
"""Left stick deflection (raw units from the centre) that counts as running."""

BOOTSTRAP = 200
"""Resamplings of the aiming bursts for the confidence interval."""

HIGH_AIMING_S = 10.0
"""Seconds of aiming needed for high confidence."""

MEDIUM_AIMING_S = 5.0
"""Seconds of aiming needed for medium confidence."""

MIN_R2 = 0.015
"""Share of the camera motion's variance the aiming fit must explain at its
best lag for more than ``low`` confidence. The motion holds everything else
on screen too, so even good fits explain little: 0.022 to 0.076 on the
sessions whose aiming the button events confirm (0.022 on
2026-09-25_13-06-16); this is two thirds of the weakest."""

MIN_SHARPNESS = 0.6
"""How far the best lag must stand out of the lag curve (:func:`sharpness`)
for more than ``low`` confidence: 0.70 to 0.98 on the fits the button events
confirm (2026-09-25_11-55-36, whose horizontal motion alone would say
466 ms, 0.67), 0.54 at most on the short sessions whose fit is ambiguous."""

RIVAL_FRAMES = 3
"""Lags at least this many frames from the best one are its rivals
(:func:`sharpness`)."""

USABLE = ("high", "medium")
"""Confidences whose estimate is used."""

LOWER = {"high": "medium", "medium": "low", "low": "low", "none": "none"}
"""Each confidence one level lower."""

EVENT_BUTTON = "b"
"""Button whose presses move the picture at once (jump, squid roll)."""

EVENT_PRE = 10
"""Frames before a press used as the baseline."""

EVENT_FRESH_S = 1.0
"""Seconds before a press that must be free of it: a press while airborne
does nothing, and a fresh one more likely starts a jump."""

EVENT_CALM_FRAMES = 5
"""Frames before a press whose vertical motion must be calm."""

EVENT_CALM_PX = 3.0
"""Average ``|dy|`` (pixels at 360p) over those frames below which the
picture counts as calm."""

EVENT_POST = 31
"""Frames after a press searched for the response."""

EVENT_OFFSET_MS = 33.0
"""Added to the onset lag of presses: the median of aiming minus event
estimates on the sessions where aiming is confident (see step 5)."""

EVENT_OFFSET_SPREAD_MS = 20.0
"""How much that offset varies between sessions, added to event intervals."""

MIN_EVENTS = 5
"""Presses needed for an event estimate."""

MIN_EVENT_SNR = 4.0
"""Peak response over the baseline's noise needed for an event estimate."""

ERAS = (("arrival stamps", 0), ("capture stamps", 1_790_378_555_000))
"""Setup eras by the Unix ms they start at: frames stamped on arrival at the
studio, then with the capture time (procon-rs e75fba7, 2026-09-25 23:22 UTC).
Sessions of one era share their setup's delay as a fallback."""

MOTION_SIZE = (360, 640)
"""Height and width frames are decoded at to measure motion."""

MOTION_CROP = (slice(72, 288), slice(96, 544))
"""Centre crop of the decoded frame, away from the HUD."""

CHUNK = 256
"""Frames decoded at a time."""


def frame_motion(gray: np.ndarray) -> np.ndarray:
    """Shift from each frame to the next by phase correlation.

    Args:
        gray: float ``[N, H, W]`` grayscale frames.

    Returns:
        float32 ``[N - 1, 2]``: ``(dx, dy)`` of frame ``i + 1`` relative to
        frame ``i``, refined below a pixel by a parabola through the peak.
    """
    n, h, w = gray.shape
    window = np.outer(np.hanning(h), np.hanning(w)).astype(np.float32)
    spectra = np.fft.fft2(gray.astype(np.float32) * window)
    cross = spectra[1:] * np.conj(spectra[:-1])
    cross /= np.abs(cross) + 1e-9
    corr = np.fft.ifft2(cross).real
    y, x = np.unravel_index(corr.reshape(n - 1, -1).argmax(1), (h, w))
    i = np.arange(n - 1)

    def refine(before, peak, after):
        curvature = before - 2 * peak + after
        safe = np.where(curvature < 0, curvature, -1.0)
        return np.where(curvature < 0, 0.5 * (before - after) / safe, 0.0)

    fx = refine(corr[i, y, (x - 1) % w], corr[i, y, x], corr[i, y, (x + 1) % w])
    fy = refine(corr[i, (y - 1) % h, x], corr[i, y, x], corr[i, (y + 1) % h, x])
    x = np.where(x < w // 2, x, x - w) + fx
    y = np.where(y < h // 2, y, y - h) + fy
    return np.stack([x, y], 1).astype(np.float32)


def segment_motion(segment: Segment, max_frames: int | None = None) -> np.ndarray:
    """Camera shift from each frame of ``segment`` to the next, ``[F - 1, 2]``,
    over the first ``max_frames`` frames if given."""
    decoder = open_video(segment, *MOTION_SIZE)
    frames = min(decodable_frames(segment), max_frames or len(segment))
    motion = []
    for start in range(0, frames - 1, CHUNK):
        stop = min(start + CHUNK + 1, frames)
        batch = decoder.get_frames_in_range(start, stop).data.numpy()
        gray = batch.mean(1, dtype=np.float32)[:, *MOTION_CROP]
        motion.append(frame_motion(gray))
    return np.concatenate(motion) if motion else np.zeros((0, 2), np.float32)


def aiming_mask(
    gyro: np.ndarray, sticks: np.ndarray, valid: np.ndarray, fps: float
) -> np.ndarray:
    """Frames with clear aiming input and no running (see step 2 above).

    Args:
        gyro: ``[F, 3]`` rotation over each frame in degrees.
        sticks: ``[F, 4]`` raw sticks (lx, ly, rx, ry).
        valid: ``[F]`` frames with controller reports.
        fps: frame rate.
    """
    sticks = sticks.astype(np.float64) - 2048
    rate = np.abs(gyro) * fps
    aiming = (rate[:, 2] > AIM_DPS) | (rate[:, 1] > AIM_DPS)
    aiming |= np.abs(sticks[:, 2]) > AIM_STICK
    aiming = np.convolve(aiming, np.ones(2 * AIM_GROW + 1), "same") > 0
    running = np.hypot(sticks[:, 0], sticks[:, 1]) > WALK_STICK
    return aiming & ~running & valid


def bursts(mask: np.ndarray) -> list[tuple[int, int]]:
    """Runs ``[start, stop)`` of consecutive true frames."""
    edges = np.flatnonzero(np.diff(np.concatenate([[0], mask.astype(int), [0]])))
    return list(zip(edges[::2].tolist(), edges[1::2].tolist()))


@dataclass
class AimStats:
    """Least-squares sums of every aiming burst at every lag, so fits over
    any resampling of bursts are cheap.

    ``horizontal[b, l]`` is ``Xᵀ[X y]`` for ``X = [1, gyro_z, stick_x]`` and
    ``y = dx`` at lag ``LAGS[l]``; ``vertical`` the same for
    ``X = [1, gyro_y]`` and ``y = dy``; ``squares[b, l]`` holds ``yᵀy`` of
    both.
    """

    horizontal: np.ndarray
    """``[B, L, 3, 4]``"""
    vertical: np.ndarray
    """``[B, L, 2, 3]``"""
    squares: np.ndarray
    """``[B, L, 2]``"""
    fps: float
    """Frame rate of the frames."""
    aiming_s: float
    """Seconds of aiming frames."""

    @staticmethod
    def join(parts: list[AimStats]) -> AimStats:
        """All bursts of several sessions or segments of one frame rate."""
        return AimStats(
            np.concatenate([p.horizontal for p in parts]),
            np.concatenate([p.vertical for p in parts]),
            np.concatenate([p.squares for p in parts]),
            parts[0].fps,
            sum(p.aiming_s for p in parts),
        )


def aim_stats(
    gyro: np.ndarray,
    sticks: np.ndarray,
    valid: np.ndarray,
    motion: np.ndarray,
    fps: float,
) -> AimStats:
    """Sums of the aiming bursts of one segment aligned without video delay;
    ``motion[t]`` is the shift from frame ``t`` to ``t + 1``."""
    n = len(motion)
    gyro, sticks, valid = gyro[:n], sticks[:n].astype(np.float64), valid[:n]
    mask = aiming_mask(gyro, sticks, valid, fps)
    runs = bursts(mask)
    shape = (len(runs), len(LAGS))
    horizontal = np.zeros((*shape, 3, 4))
    vertical = np.zeros((*shape, 2, 3))
    squares = np.zeros((*shape, 2))
    for b, (start, stop) in enumerate(runs):
        t = np.arange(start, stop)
        for k, lag in enumerate(LAGS):
            s = t[(t + lag >= 0) & (t + lag < n)]
            one = np.ones(len(s))
            x = np.stack([one, gyro[s, 2], sticks[s, 2] - 2048], 1)
            dx = motion[s + lag, 0]
            horizontal[b, k] = x.T @ np.column_stack([x, dx])
            v = np.stack([one, gyro[s, 1]], 1)
            dy = motion[s + lag, 1]
            vertical[b, k] = v.T @ np.column_stack([v, dy])
            squares[b, k] = [dx @ dx, dy @ dy]
    return AimStats(horizontal, vertical, squares, fps, mask.sum() / fps)


def explained(
    sums: np.ndarray, squares: float, signs: list[int]
) -> tuple[float, float]:
    """Explained and total sum of squares of a least-squares fit with an
    offset, from ``Xᵀ[X y]`` and ``yᵀy``, with each slope's sign required
    (a term whose slope has the wrong sign is dropped and the rest refit).
    """
    xtx, xty = sums[:, :-1], sums[:, -1]
    count, total_y = xtx[0, 0], xty[0]
    if count < 3:
        return 0.0, 0.0
    total = squares - total_y**2 / count
    keep = list(range(len(signs)))
    while keep:
        idx = [0] + [i + 1 for i in keep]
        beta = np.linalg.lstsq(xtx[np.ix_(idx, idx)], xty[idx], rcond=None)[0]
        wrong = [i for j, i in enumerate(keep) if signs[i] * beta[j + 1] <= 0]
        if not wrong:
            return float(beta @ xty[idx] - total_y**2 / count), float(total)
        keep = [i for i in keep if i not in wrong]
    return 0.0, float(total)


def lag_curve(stats: AimStats, weights: np.ndarray | None = None) -> np.ndarray:
    """R² of the joint fit at every lag of :data:`LAGS`, over the bursts
    weighted by ``weights``."""
    weights = np.ones(len(stats.horizontal)) if weights is None else weights
    horizontal = np.tensordot(weights, stats.horizontal, 1)
    vertical = np.tensordot(weights, stats.vertical, 1)
    squares = np.tensordot(weights, stats.squares, 1)
    r2 = np.zeros(len(LAGS))
    for k in range(len(LAGS)):
        # Either invert setting: yaw and the stick always turn opposite ways
        ex, tx = max(
            explained(horizontal[k], squares[k, 0], [1, -1]),
            explained(horizontal[k], squares[k, 0], [-1, 1]),
        )
        ey, ty = max(
            explained(vertical[k], squares[k, 1], [1]),
            explained(vertical[k], squares[k, 1], [-1]),
        )
        r2[k] = (ex + ey) / (tx + ty) if tx + ty > 0 else 0.0
    return r2


def best_lag(r2: np.ndarray) -> tuple[float, float]:
    """The lag (fractional frames) with the highest R² of a lag curve,
    refined by a parabola, and that R²."""
    k = int(np.argmax(r2))
    if r2[k] <= 0 or not 0 < k < len(r2) - 1:
        return float(LAGS[k]), float(r2[k])
    y0, y1, y2 = r2[k - 1 : k + 2]
    curvature = y0 - 2 * y1 + y2
    offset = 0.5 * (y0 - y2) / curvature if curvature < 0 else 0.0
    return float(LAGS[k] + offset), float(y1)


def fit_lag(stats: AimStats, weights: np.ndarray | None = None) -> tuple[float, float]:
    """The lag (fractional frames) whose joint fit explains the most camera
    motion, and that fit's R², over the bursts weighted by ``weights``."""
    return best_lag(lag_curve(stats, weights))


def sharpness(r2: np.ndarray) -> float:
    """How far the best lag stands out of a lag curve: 1 minus its highest
    rival (a lag at least as high as its neighbours, at least
    :data:`RIVAL_FRAMES` frames from the best one) as a share of the best
    R²; 1 without a rival, near 0 for a flat curve or a rival that fits
    about as well. A broad single peak counts as sharp: how precisely it
    places the lag is the bootstrap interval's business."""
    k = int(np.argmax(r2))
    if r2[k] <= 0:
        return 0.0
    padded = np.concatenate([[-np.inf], r2, [-np.inf]])
    peaks = (r2 >= padded[:-2]) & (r2 >= padded[2:])
    rivals = peaks & (np.abs(np.arange(len(r2)) - k) >= RIVAL_FRAMES)
    return float(1 - r2[rivals].max() / r2[k]) if rivals.any() else 1.0


def estimate(stats: AimStats, seed: int = 0) -> dict:
    """The delay with its bootstrap interval and confidence (see step 4)."""
    count = len(stats.horizontal)
    result = {
        "video_delay_ms": None,
        "confidence": "none",
        "interval_ms": None,
        "spread_ms": None,
        "r2": None,
        "sharpness": None,
        "aiming_s": round(stats.aiming_s, 1),
        "bursts": count,
    }
    if count == 0:
        return result
    frame_ms = 1000 / stats.fps
    curve = lag_curve(stats)
    lag, r2 = best_lag(curve)
    sharp = sharpness(curve)
    rng = np.random.default_rng(seed)
    lags = [
        fit_lag(stats, np.bincount(rng.integers(0, count, count), minlength=count))[0]
        for _ in range(BOOTSTRAP)
    ]
    low, high = np.percentile(lags, [5, 95]) * frame_ms
    half = (high - low) / 2
    if half <= frame_ms and stats.aiming_s >= HIGH_AIMING_S:
        confidence = "high"
    elif half <= 2 * frame_ms and stats.aiming_s >= MEDIUM_AIMING_S:
        confidence = "medium"
    else:
        confidence = "low"
    weak = [f"R² {r2:.3f} below {MIN_R2}"] if r2 < MIN_R2 else []
    if sharp < MIN_SHARPNESS:
        weak.append(f"sharpness {sharp:.2f} below {MIN_SHARPNESS}")
    reason = {}
    if weak and confidence in USABLE:
        confidence = "low"
        reason = {"reason": "weak fit: " + ", ".join(weak)}
    return (
        result
        | {
            "video_delay_ms": round(lag * frame_ms, 1),
            "confidence": confidence,
            "interval_ms": [round(low, 1), round(high, 1)],
            "spread_ms": round(half, 1),
            "r2": round(r2, 4),
            "sharpness": round(sharp, 3),
        }
        | reason
    )


@dataclass
class Presses:
    """Picture responses around the presses of :data:`EVENT_BUTTON` that
    likely start a jump, and around matched moments without presses."""

    curves: np.ndarray
    """``[presses, PRE + POST]``: ``|dy|`` from :data:`EVENT_PRE` frames
    before to :data:`EVENT_POST` frames after each kept press."""
    control: np.ndarray
    """``[PRE + POST]``: the average ``|dy|`` around moments that pass the
    same filters but have no press nearby."""
    total: int
    """Presses before filtering."""

    @staticmethod
    def join(parts: list[Presses]) -> Presses:
        """Presses of several segments (the control weighted by presses)."""
        curves = np.concatenate([p.curves for p in parts])
        weights = np.array([len(p.curves) for p in parts], float)
        control = (
            np.average([p.control for p in parts], axis=0, weights=weights)
            if weights.sum()
            else np.zeros(EVENT_PRE + EVENT_POST)
        )
        return Presses(curves, control, sum(p.total for p in parts))


def presses(pressed: np.ndarray, motion: np.ndarray, fps: float) -> Presses:
    """Responses around the presses likely to start a jump: fresh (the button
    free for :data:`EVENT_FRESH_S` before) and calm (``|dy|`` below
    :data:`EVENT_CALM_PX` on average over the :data:`EVENT_CALM_FRAMES`
    frames before, so not already airborne or knocked around).

    Choosing calm moments makes the frames after any of them look busier
    than the ones before, press or not; the control, the same filters at
    moments without a press nearby, measures that and is subtracted.

    Args:
        pressed: ``[F]`` whether :data:`EVENT_BUTTON` is pressed in each frame.
        motion: ``[F - 1, 2]`` camera shift from each frame to the next.
        fps: frame rate.
    """
    n = len(motion)
    pressed = pressed[:n]
    response = np.abs(motion[:, 1])
    fresh = max(round(EVENT_FRESH_S * fps), EVENT_PRE)
    window = EVENT_PRE + EVENT_POST

    def calm(t: int) -> bool:
        return response[t - EVENT_CALM_FRAMES : t].mean() < EVENT_CALM_PX

    def fits(t: int) -> bool:
        return fresh <= t <= n - EVENT_POST and calm(t)

    onsets = np.flatnonzero(pressed[1:] & ~pressed[:-1]) + 1
    kept = [t for t in onsets if fits(t) and not pressed[t - fresh : t].any()]
    # Any press within the window around t rules t out as a control
    near = np.convolve(pressed, np.ones(window), "full")[EVENT_POST - 1 :][:n] > 0
    control = [t for t in range(n) if not near[t] and fits(t)]

    def around(times: list[int]) -> np.ndarray:
        return np.array(
            [response[t - EVENT_PRE : t + EVENT_POST] for t in times]
        ).reshape(-1, window)

    control_curves = around(control)
    return Presses(
        around(kept),
        control_curves.mean(0) if len(control_curves) else np.zeros(window),
        len(onsets),
    )


def event_onset(curves: np.ndarray, control: np.ndarray) -> tuple[float, float]:
    """The lag (fractional frames after the press) of the steepest rise of
    the average response minus the control: the largest step from the 3
    frames before a lag to the 3 frames from it on, refined by a parabola.
    Also the step's size over the baseline's noise."""
    mean = curves.mean(0) - control
    lags = np.arange(EVENT_PRE, EVENT_PRE + EVENT_POST - 3)
    steps = np.array([mean[i : i + 3].mean() - mean[i - 3 : i].mean() for i in lags])
    k = int(np.argmax(steps))
    noise = curves[:, :EVENT_PRE].std() / np.sqrt(len(curves)) + 1e-9
    offset = 0.0
    if 0 < k < len(steps) - 1:
        y0, y1, y2 = steps[k - 1 : k + 2]
        curvature = y0 - 2 * y1 + y2
        offset = 0.5 * (y0 - y2) / curvature if curvature < 0 else 0.0
    # A step between frames k - 1 and k is at k - 0.5
    return k + offset - 0.5, float(steps[k] / noise)


def event_estimate(found: Presses, fps: float, seed: int = 0) -> dict:
    """The delay from press onsets (see step 5), with interval and
    confidence."""
    curves = found.curves
    count = len(curves)
    result = {
        "video_delay_ms": None,
        "confidence": "none",
        "interval_ms": None,
        "spread_ms": None,
        "events": count,
        "presses": found.total,
        "snr": None,
        "offset_ms": EVENT_OFFSET_MS,
    }
    if count < 3:
        return result
    frame_ms = 1000 / fps
    lag, snr = event_onset(curves, found.control)
    rng = np.random.default_rng(seed)
    lags = [
        event_onset(curves[rng.integers(0, count, count)], found.control)[0]
        for _ in range(BOOTSTRAP)
    ]
    low, high = np.percentile(lags, [5, 95]) * frame_ms
    delay = lag * frame_ms + EVENT_OFFSET_MS
    half = float(np.hypot((high - low) / 2, EVENT_OFFSET_SPREAD_MS))
    usable = count >= MIN_EVENTS and snr >= MIN_EVENT_SNR
    if usable and half <= frame_ms:
        confidence = "high"
    elif usable and half <= 2 * frame_ms:
        confidence = "medium"
    else:
        confidence = "low"
    return result | {
        "video_delay_ms": round(delay, 1),
        "confidence": confidence,
        "interval_ms": [round(delay - half, 1), round(delay + half, 1)],
        "spread_ms": round(half, 1),
        "snr": round(snr, 1),
    }


def agree(a: dict, b: dict) -> bool:
    """Whether two estimates' intervals overlap (``video_delay_ms`` and
    ``spread_ms``, the interval's half width)."""
    return (
        abs(a["video_delay_ms"] - b["video_delay_ms"])
        <= a["spread_ms"] + b["spread_ms"]
    )


def describe(estimate: dict) -> str:
    """``"159 ms ±23"``, with the confidence when it is not used."""
    if estimate.get("video_delay_ms") is None:
        return "none"
    text = f"{estimate['video_delay_ms']:.0f} ms ±{estimate['spread_ms']:.0f}"
    confidence = estimate.get("confidence")
    return (
        text if confidence in USABLE or confidence is None else f"{text} {confidence}"
    )


def combine(
    aiming: dict, events: dict, frame_ms: float, setup: dict | None = None
) -> dict:
    """One estimate from the aiming and event ones (see step 6), checked
    against ``setup``, the delay of the era's other sessions, when given
    (step 7)."""
    usable = [e for e in (aiming, events) if e["confidence"] in USABLE]
    if not usable:
        return {
            "video_delay_ms": None,
            "interval_ms": None,
            "spread_ms": None,
            "confidence": "none",
            "from": [],
        }
    names = {id(aiming): "aiming", id(events): "events"}
    others = setup and (
        f"the other {setup['era']} sessions ({describe(setup)})"
        if setup.get("era")
        else f"the setup ({describe(setup)})"
    )
    # Each outcome: the estimate taken, where from, and what capped it
    capped, note = None, None
    if len(usable) == 2 and agree(aiming, events):
        weights = [1 / e["spread_ms"] ** 2 for e in usable]
        delay = sum(w * e["video_delay_ms"] for w, e in zip(weights, usable)) / sum(
            weights
        )
        half = 1 / np.sqrt(sum(weights))
        chosen = {"from": ["aiming", "events"]}
    elif len(usable) == 2:
        both = f"aiming {describe(aiming)} and events {describe(events)} disagree"
        backed = [e for e in usable if setup and agree(e, setup)]
        best = (
            backed[0] if len(backed) == 1 else min(usable, key=lambda e: e["spread_ms"])
        )
        delay, half = best["video_delay_ms"], best["spread_ms"]
        chosen = {"from": [names[id(best)]], "disagree": True}
        if len(backed) == 1:
            capped, note = (
                "medium",
                f"{both}: took {names[id(best)]}, which agrees with {others}",
            )
        elif setup and not backed:
            capped = "low"
            note = f"{both}, and neither agrees with {others}: setup delay used"
        else:
            capped, note = "lower", f"{both}: took {names[id(best)]}, the narrower"
    else:
        delay, half = usable[0]["video_delay_ms"], usable[0]["spread_ms"]
        chosen = {"from": [names[id(usable[0])]]}
    result = chosen | {
        "video_delay_ms": round(delay, 1),
        "interval_ms": [round(delay - half, 1), round(delay + half, 1)],
        "spread_ms": round(float(half), 1),
    }
    if setup and note is None and not agree(result, setup):
        # The session's own estimate against its era: it stands if the other
        # method backs it, else it is the outlier
        used = chosen["from"]
        other = "events" if used == ["aiming"] else "aiming"
        alternative = {"aiming": aiming, "events": events}[other]
        if len(used) == 2:
            capped, note = (
                "medium",
                f"differs from {others}, but aiming and events agree",
            )
        elif (
            alternative.get("video_delay_ms") is not None
            and agree(alternative, result)
            and not agree(alternative, setup)
        ):
            capped = "medium"
            note = (
                f"differs from {others}, but {other} ({describe(alternative)}) agrees"
            )
        else:
            capped = "low"
            note = (
                f"{used[0]} {describe(result)} disagrees with {others}, and {other} "
                f"({describe(alternative)}) does not back it: setup delay used"
            )
    confidence = (
        "high" if half <= frame_ms else "medium" if half <= 2 * frame_ms else "low"
    )
    if capped == "lower":
        confidence = LOWER[confidence]
    elif capped == "medium" and confidence == "high":
        confidence = "medium"
    elif capped == "low":
        confidence = "low"
    return result | {"confidence": confidence} | ({"reason": note} if note else {})


def session_estimates(
    path: str | Path, max_frames: int | None = None, info: dict | None = None
) -> dict:
    """A session's own estimates, from aiming and from presses, and their
    combination (see the module docs), from the first ``max_frames`` frames
    of each segment if given; ``info`` is its ``session.json`` when known
    (see :func:`~agentzero.data.session.load_session`)."""
    session = load_session(path, video_delay_ms=0.0, info=info)
    parts, found = [], []
    for segment in session.segments:
        actions = segment.actions
        motion = segment_motion(segment, max_frames)
        parts.append(
            aim_stats(actions.gyro, actions.sticks, actions.mask, motion, segment.fps)
        )
        pressed = actions.buttons[:, BUTTON_NAMES.index(EVENT_BUTTON)] & actions.mask
        found.append(presses(pressed, motion, segment.fps))
    fps = session.segments[0].fps if session.segments else 30.0
    aiming = estimate(AimStats.join(parts) if parts else _empty())
    events = event_estimate(
        Presses.join(found)
        if found
        else Presses(
            np.zeros((0, EVENT_PRE + EVENT_POST)), np.zeros(EVENT_PRE + EVENT_POST), 0
        ),
        fps,
    )
    combined = combine(aiming, events, 1000 / fps)
    source = "session" if combined["confidence"] in USABLE else None
    return combined | {
        "source": source,
        "era": era(Path(path), session.info),
        "aiming": aiming,
        "events": events,
        "fps": fps,
        "method": METHOD_VERSION,
    }


def calibrate(path: str | Path, max_frames: int | None = None) -> dict:
    """Measure a session's ``video_delay_ms`` from its own frames (see the
    module docs), from the first ``max_frames`` frames of each segment if
    given; the setup fallback needs the other sessions (see :func:`main`)."""
    return session_estimates(path, max_frames)


def _empty() -> AimStats:
    """Sums of no bursts."""
    lags = len(LAGS)
    return AimStats(
        np.zeros((0, lags, 3, 4)),
        np.zeros((0, lags, 2, 3)),
        np.zeros((0, lags, 2)),
        30.0,
        0.0,
    )


def era(path: Path, info: dict | None = None) -> str:
    """The setup era a session was recorded in (see :data:`ERAS`), from its
    ``session.json`` (``info`` when known)."""
    if info is None:
        info = json.loads((path / "session.json").read_text())
    starts = [s.get("start_unix_ms") or 0 for s in info["video"]["segments"]]
    start = min(starts, default=0)
    return [name for name, since in ERAS if start >= since][-1]


def setup_delays(entries: dict[str, dict]) -> dict[str, dict]:
    """Each era's delay from its sessions with a delay of their own (by hand
    or usable estimates): their inverse-variance weighted average, with an
    interval covering both their own uncertainty and how much they differ."""
    delays: dict[str, list[tuple[str, float, float]]] = {}
    for name, entry in entries.items():
        if entry.get("source") in ("session", "manual") and entry.get("era"):
            spread = entry.get("spread_ms") or 1000 / 30
            delays.setdefault(entry["era"], []).append(
                (name, entry["video_delay_ms"], spread)
            )
    setups = {}
    for era_name, known in delays.items():
        values = np.array([d for _, d, _ in known])
        weights = np.array([1 / s**2 for _, _, s in known])
        mean = float(np.average(values, weights=weights))
        between = float(np.sqrt(np.average((values - mean) ** 2, weights=weights)))
        half = 1.645 * float(np.hypot(between, 1 / np.sqrt(weights.sum())))
        setups[era_name] = {
            "era": era_name,
            "video_delay_ms": round(mean, 1),
            "interval_ms": [round(mean - half, 1), round(mean + half, 1)],
            "spread_ms": round(half, 1),
            "sessions": [name for name, _, _ in known],
        }
    return setups


def main() -> None:
    """Command line entry point."""
    parser = argparse.ArgumentParser(description="Measure sessions' video delay.")
    parser.add_argument("sessions", type=Path, nargs="*", help="session folders")
    parser.add_argument("--all", type=Path, help="calibrate every session under ROOT")
    parser.add_argument(
        "--force", action="store_true", help="redo sessions already calibrated"
    )
    parser.add_argument(
        "--replace-manual",
        action="store_true",
        help="replace delays set by hand with computed ones",
    )
    args = parser.parse_args()

    paths = list(args.sessions) + (find_sessions(args.all) if args.all else [])
    if not paths:
        parser.error("give session folders or --all ROOT")
    cache = read_calibration()
    computed = {}
    for path in paths:
        known = cache.get(path.name, {})
        previous = (
            known.get("computed", {}) if known.get("source") == "manual" else known
        )
        if previous.get("method") == METHOD_VERSION and not args.force:
            continue
        computed[path.name] = session_estimates(path)
    cache = update_calibration(cache, computed, args.replace_manual)
    for path in paths:
        print_result(path.name, cache[path.name])
    CALIBRATION_FILE.write_text(json.dumps(cache, indent=2, sort_keys=True) + "\n")


def update_calibration(
    cache: dict[str, dict], computed: dict[str, dict], replace_manual: bool = False
) -> dict[str, dict]:
    """The calibration file's entries with new computed ones: entries set by
    hand stay (the computed result goes under ``computed``) unless
    ``replace_manual``; every own estimate of the current method is combined
    afresh and checked against its era's other sessions (step 7), and every
    session without a delay of its own falls back to its setup era's."""
    cache = copy.deepcopy(cache)
    for name, entry in computed.items():
        known = cache.get(name, {})
        if known.get("source") == "manual" and not replace_manual:
            cache[name] = known | {"computed": entry, "era": entry["era"]}
        else:
            cache[name] = dict(entry)
    own = {}
    for name, entry in cache.items():
        mine = entry.get("computed", {}) if entry.get("source") == "manual" else entry
        if mine.get("method") == METHOD_VERSION:
            own[name] = mine
    # Each session's own combination first, so that every check (and every
    # later run) sees the same pool...
    for mine in own.values():
        set_combined(mine, combine(mine["aiming"], mine["events"], 1000 / mine["fps"]))
    # ... then each checked against the era of all the others
    checked = {
        name: combine(
            mine["aiming"],
            mine["events"],
            1000 / mine["fps"],
            setup_delays({n: e for n, e in cache.items() if n != name}).get(
                mine["era"]
            ),
        )
        for name, mine in own.items()
    }
    for name, combined in checked.items():
        set_combined(own[name], combined)
    for entry in cache.values():
        if entry.get("source") in (None, "setup"):
            entry.pop("setup", None)
            entry["source"] = None
    setups = setup_delays(cache)
    for entry in cache.values():
        setup = setups.get(entry.get("era")) if entry.get("source") is None else None
        if setup:
            entry |= {"source": "setup", "setup": setup}
    return cache


COMBINED = (
    "from",
    "disagree",
    "reason",
    "video_delay_ms",
    "interval_ms",
    "spread_ms",
    "confidence",
)
"""Keys of an entry that :func:`combine` writes."""


def set_combined(entry: dict, combined: dict) -> None:
    """Replace an entry's combination (and its ``source``) with ``combined``."""
    for key in COMBINED:
        entry.pop(key, None)
    entry |= combined
    entry["source"] = "session" if combined["confidence"] in USABLE else None


def result_line(name: str, entry: dict) -> str:
    """One line about a session: the applied delay, both own estimates and
    the reason for any doubt."""
    own = entry.get("computed", entry)

    def delay(e: dict) -> str:
        if not e or e.get("video_delay_ms") is None:
            return "—"
        return f"{e['video_delay_ms']:.0f} ms ±{e['spread_ms']:.0f} {e['confidence']}"

    applied = entry.get("setup", entry).get("video_delay_ms")
    applied = "—" if applied is None else f"{applied:.0f} ms"
    reasons = [r for r in (own.get("reason"), own.get("aiming", {}).get("reason")) if r]
    return (
        f"{name}  {applied:>7} ({entry.get('source') or 'unknown'})  "
        f"aiming {delay(own.get('aiming', {}))} ({own.get('aiming', {}).get('aiming_s')} s)  "
        f"events {delay(own.get('events', {}))} ({own.get('events', {}).get('events')} presses)"
        + "".join(f"; {r}" for r in reasons)
    )


def print_result(name: str, entry: dict) -> None:
    """Print :func:`result_line`."""
    print(result_line(name, entry), flush=True)


if __name__ == "__main__":
    main()
