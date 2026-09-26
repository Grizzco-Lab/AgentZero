"""Delay calibration on synthetic motion and on a gameplay session."""

import numpy as np
import pytest

from agentzero.data.calibrate import (
    aim_stats,
    aiming_mask,
    bursts,
    calibrate,
    estimate,
    fit_lag,
    frame_motion,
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


def test_gameplay_delay(session_dirs):
    path = next((p for p in session_dirs if p.name == GAMEPLAY), None)
    if path is None:
        pytest.skip(f"no session {GAMEPLAY}")
    result = calibrate(path, max_frames=4000)
    assert 380 <= result["video_delay_ms"] <= 450
    assert result["confidence"] in ("high", "medium")
