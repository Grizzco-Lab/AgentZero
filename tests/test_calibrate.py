"""Delay calibration on synthetic motion and on a gameplay session."""

import numpy as np
import pytest

from agentzero.data.calibrate import (
    EVENT_OFFSET_MS,
    LAGS,
    METHOD_VERSION,
    MIN_SHARPNESS,
    aim_stats,
    aiming_mask,
    bursts,
    calibrate,
    combine,
    estimate,
    event_estimate,
    fit_lag,
    frame_motion,
    presses,
    sharpness,
    update_calibration,
)

GAMEPLAY = "2026-09-25_11-26-22"
"""A Salmon Run session whose delay was confirmed by eye at about 400 ms."""


def test_frame_motion():
    rng = np.random.default_rng(0)
    # A smooth random texture seen through a window that moves every frame
    texture = rng.normal(size=(400, 700))
    texture = np.fft.ifft2(np.fft.fft2(texture) * np.hanning(400)[:, None]).real
    velocity = rng.integers(-3, 4, size=(99, 2))
    position = np.concatenate([[[100, 150]], 100 + np.cumsum(velocity, 0)])
    position = np.clip(position, 0, [400 - 108, 700 - 224])
    velocity = np.diff(position, axis=0)
    gray = np.stack([texture[y : y + 108, x : x + 224] for x, y in position[:, ::-1]])
    # The picture moves against the window
    np.testing.assert_allclose(frame_motion(gray), -velocity[:, ::-1], atol=0.1)


def test_bursts_and_mask():
    assert bursts(np.array([0, 1, 1, 0, 1], bool)) == [(1, 3), (4, 5)]
    fps = 30.0
    gyro = np.zeros((40, 3))
    gyro[20, 2] = 1.0  # 30 °/s of yaw
    sticks = np.full((40, 4), 2048)
    sticks[30:, 1] = 4000  # running
    mask = aiming_mask(gyro, sticks, np.ones(40, bool), fps)
    assert mask[15:26].all() and not mask[:15].any() and not mask[30:].any()


def synthetic(lag: int, frames: int = 30 * 60, invert: bool = False, seed: int = 0):
    """A minute of play: aiming bursts (gyro yaw and pitch, right stick)
    whose camera motion shows `lag` frames later, running stretches where
    the picture moves on its own, and measurement noise."""
    rng = np.random.default_rng(seed)
    fps = 30.0
    gyro = rng.normal(0, 0.05, (frames, 3))
    sticks = np.full((frames, 4), 2048.0)
    for start in rng.integers(0, frames - 40, 40):
        length = rng.integers(10, 30)
        gyro[start : start + length, 1:] += rng.normal(0, 2.0, 2)
        if rng.random() < 0.3:
            sticks[start : start + length, 2] += rng.choice([-1, 1]) * 1500
    sign = -1 if invert else 1
    dx = np.zeros(frames)
    dy = np.zeros(frames)
    dx[lag:] = sign * 6 * gyro[:-lag, 2] - sign * 0.004 * (sticks[:-lag, 2] - 2048)
    dy[lag:] = -6 * gyro[:-lag, 1]
    # Running: the picture drifts, unrelated to aiming
    for start in rng.integers(0, frames - 60, 15):
        sticks[start : start + 60, 1] = 4095
        dx[start : start + 60] += rng.normal(0, 8, 60)
    motion = np.stack([dx, dy], 1) + rng.normal(0, 1.0, (frames, 2))
    return gyro, sticks, np.ones(frames, bool), motion[:-1], fps


@pytest.mark.parametrize("invert", [False, True])
def test_known_lag(invert):
    stats = aim_stats(*synthetic(7, invert=invert))
    lag, r2 = fit_lag(stats)
    assert abs(lag - 7) < 0.5
    assert r2 > 0.3
    result = estimate(stats)
    assert abs(result["video_delay_ms"] - 7000 / 30) < 1000 / 60
    assert result["confidence"] == "high"


def test_no_aiming_is_not_confident():
    gyro, sticks, valid, motion, fps = synthetic(7)
    # Only noise: the camera does not follow the controller
    motion = np.random.default_rng(3).normal(0, 1, motion.shape)
    result = estimate(aim_stats(gyro, sticks, valid, motion, fps))
    assert result["confidence"] in ("low", "none")


def jumps(lag: int, frames: int = 30 * 120, seed: int = 0):
    """Two minutes with presses of B: fresh ones on a calm picture start a
    jump `lag` frames later (a burst of vertical motion); presses soon after
    another (in the air) do nothing; the picture has noise and busy spells."""
    rng = np.random.default_rng(seed)
    pressed = np.zeros(frames, bool)
    dy = np.abs(rng.normal(0, 1.0, frames))
    for start in rng.integers(0, frames - 200, 12):
        dy[start : start + 60] += np.abs(rng.normal(0, 6, 60))
    for t in range(60, frames - 60, 90):
        pressed[t : t + 5] = True
        if dy[t - 5 : t].mean() < 3:
            dy[t + lag : t + lag + 8] += 12
        # A second press in the air, with no effect
        pressed[t + 12 : t + 16] = True
    motion = np.stack([np.zeros(frames), dy], 1)[:-1]
    return pressed, motion


def test_event_onset():
    pressed, motion = jumps(6)
    found = presses(pressed, motion, 30.0)
    # The presses in the air are not fresh
    assert found.total == len(np.flatnonzero(pressed[1:] & ~pressed[:-1]))
    assert len(found.curves) <= found.total // 2
    result = event_estimate(found, 30.0)
    # The rise sits between frames 5 and 6 after the press
    assert abs(result["video_delay_ms"] - EVENT_OFFSET_MS - 5.5 * 1000 / 30) < 1000 / 60
    assert result["confidence"] in ("high", "medium")


def test_combine_and_setup_fallback():
    aiming = {"video_delay_ms": 200.0, "spread_ms": 20.0, "confidence": "high"}
    events = {"video_delay_ms": 210.0, "spread_ms": 20.0, "confidence": "high"}
    both = combine(aiming, events, 1000 / 30)
    assert both["from"] == ["aiming", "events"] and both["video_delay_ms"] == 205.0
    far = combine(aiming, events | {"video_delay_ms": 400.0, "spread_ms": 30.0}, 33.3)
    assert far["from"] == ["aiming"] and far["disagree"]
    none = combine(aiming | {"confidence": "low"}, events | {"confidence": "low"}, 33.3)
    assert none["video_delay_ms"] is None

    def entry(delay, source, era="arrival stamps"):
        return {
            "video_delay_ms": delay,
            "spread_ms": 20.0,
            "source": source,
            "era": era,
        }

    cache = {
        "a": entry(200.0, "session"),
        "b": entry(300.0, "session"),
        "manual": entry(250.0, "manual") | {"interval_ms": None},
        "short": entry(None, None),
        "other era": entry(None, None, "capture stamps"),
    }
    updated = update_calibration(cache, {"manual": entry(999.0, "session")})
    # By hand wins; the computed result is kept next to it
    assert updated["manual"]["video_delay_ms"] == 250.0
    assert updated["manual"]["computed"]["video_delay_ms"] == 999.0
    # A session without its own delay takes its era's
    setup = updated["short"]["setup"]
    assert updated["short"]["source"] == "setup"
    assert setup["video_delay_ms"] == 250.0
    assert set(setup["sessions"]) == {"a", "b", "manual"}
    low, high = setup["interval_ms"]
    assert low < 200.0 and high > 300.0
    # An era without any known delay stays unknown
    assert updated["other era"]["source"] is None
    replaced = update_calibration(cache, {"manual": entry(999.0, "session")}, True)
    assert replaced["manual"]["video_delay_ms"] == 999.0


def test_gameplay_delay(session_dirs):
    path = next((p for p in session_dirs if p.name == GAMEPLAY), None)
    if path is None:
        pytest.skip(f"no session {GAMEPLAY}")
    result = calibrate(path, max_frames=4000)
    assert 380 <= result["video_delay_ms"] <= 450
    assert result["confidence"] in ("high", "medium")


def test_sharpness():
    lags = np.arange(len(LAGS))
    peak = np.exp(-0.5 * ((lags - 10) / 1.5) ** 2)
    assert sharpness(0.05 * peak) > 0.8
    # A flat curve, or a rival lag that fits almost as well
    assert sharpness(np.full(len(LAGS), 0.05)) == 0.0
    rival = 0.05 * (peak + 0.95 * np.exp(-0.5 * ((lags - 25) / 1.5) ** 2))
    assert sharpness(rival) < MIN_SHARPNESS
    assert sharpness(np.zeros(len(LAGS))) == 0.0


def test_rival_lag_is_weak_fit():
    gyro, sticks, valid, motion, fps = synthetic(7)
    # The picture also moves, nearly as much, with the input 12 frames later
    echo = np.zeros_like(motion)
    echo[12:] = 0.95 * (
        motion[:-12] - np.random.default_rng(1).normal(0, 1, (len(motion) - 12, 2))
    )
    result = estimate(aim_stats(gyro, sticks, valid, motion + echo, fps))
    assert result["sharpness"] < MIN_SHARPNESS
    assert result["confidence"] == "low"
    assert result["reason"].startswith("weak fit")


def estimate_of(delay, spread, confidence):
    return {"video_delay_ms": delay, "spread_ms": spread, "confidence": confidence}


FRAME_MS = 1000 / 30
CAPTURE = {"era": "capture stamps", "video_delay_ms": 119.0, "spread_ms": 11.0}


def test_setup_outlier_gives_way():
    # 2026-09-27_13-27-42: confident aiming far from the era, events no help
    aiming = estimate_of(158.6, 22.6, "high")
    events = estimate_of(119.8, 404.3, "low")
    alone = combine(aiming, events, FRAME_MS)
    assert alone["confidence"] == "high" and "reason" not in alone
    checked = combine(aiming, events, FRAME_MS, CAPTURE)
    assert checked["confidence"] == "low"
    assert checked["from"] == ["aiming"]
    assert "setup delay used" in checked["reason"]
    # Agreeing with the era changes nothing
    near = combine(aiming | {"video_delay_ms": 125.0}, events, FRAME_MS, CAPTURE)
    assert near["confidence"] == "high" and "reason" not in near


def test_session_backed_by_both_methods_stands():
    # 2026-09-25_11-26-22: events, though low, agree with aiming, not the era
    aiming = estimate_of(410.2, 14.3, "high")
    events = estimate_of(410.0, 68.4, "low")
    arrival = {"era": "arrival stamps", "video_delay_ms": 232.0, "spread_ms": 56.0}
    checked = combine(aiming, events, FRAME_MS, arrival)
    assert checked["video_delay_ms"] == 410.2
    assert checked["confidence"] == "medium"
    assert "events" in checked["reason"] and "agrees" in checked["reason"]
    # Both usable and averaged: the same
    both = combine(aiming, events | {"confidence": "medium"}, FRAME_MS, arrival)
    assert both["from"] == ["aiming", "events"] and both["confidence"] == "medium"


def test_disagreeing_methods_follow_the_setup():
    aiming = estimate_of(158.0, 20.0, "high")
    events = estimate_of(112.0, 22.0, "high")
    # Without the era: the narrower, a level lower
    alone = combine(aiming, events, FRAME_MS)
    assert alone["from"] == ["aiming"] and alone["confidence"] == "medium"
    assert "disagree" in alone["reason"]
    # With it: the one the era agrees with
    checked = combine(aiming, events, FRAME_MS, CAPTURE)
    assert checked["from"] == ["events"] and checked["video_delay_ms"] == 112.0
    assert checked["confidence"] == "medium" and "took events" in checked["reason"]
    # Neither agrees with the era: the setup's delay
    far = combine(aiming, events | {"video_delay_ms": 300.0}, FRAME_MS, CAPTURE)
    assert far["confidence"] == "low" and "setup delay used" in far["reason"]


def own_entry(aiming, events, era="capture stamps"):
    """A current-method entry as :func:`session_estimates` writes it."""
    entry = {
        "aiming": aiming,
        "events": events,
        "era": era,
        "fps": 30.0,
        "method": METHOD_VERSION,
    }
    combined = combine(aiming, events, FRAME_MS)
    return entry | combined | {"source": "session"}


def test_update_calibration_checks_each_session_against_its_era():
    cache = {
        f"s{i}": own_entry(
            estimate_of(118.0 + 3 * (i % 3), 20.0, "high"),
            estimate_of(110.0 + 3 * (i % 3), 22.0, "high"),
        )
        for i in range(6)
    }
    cache["outlier"] = own_entry(
        estimate_of(158.6, 22.6, "high"), estimate_of(119.8, 404.3, "low")
    )
    cache["by hand"] = {
        "video_delay_ms": 120.0,
        "source": "manual",
        "era": "capture stamps",
    }
    cache["by hand"]["computed"] = own_entry(
        estimate_of(170.0, 20.0, "high"), estimate_of(None, None, "none")
    )
    updated = update_calibration(cache, {})
    for i in range(6):
        assert updated[f"s{i}"]["source"] == "session"
        assert "reason" not in updated[f"s{i}"]
    outlier = updated["outlier"]
    assert outlier["source"] == "setup" and outlier["confidence"] == "low"
    assert "setup delay used" in outlier["reason"]
    assert "outlier" not in outlier["setup"]["sessions"]
    assert abs(outlier["setup"]["video_delay_ms"] - 116) < 5
    # The delay set by hand stays; its computed result is checked too
    assert updated["by hand"]["video_delay_ms"] == 120.0
    assert updated["by hand"]["computed"]["confidence"] == "low"
    # The input is left alone, and running it again changes nothing
    assert cache["outlier"]["source"] == "session"
    assert update_calibration(updated, {}) == updated
