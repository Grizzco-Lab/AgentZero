"""Delay calibration on synthetic motion and on a gameplay session."""

import numpy as np
import pytest

from agentzero.data.calibrate import (
    MIN_CORRELATION,
    calibrate,
    frame_motion,
    lag_correlation,
)

GAMEPLAY = "2026-09-25_11-26-22"
"""A Salmon Run session whose delay was confirmed by eye at about 400 ms."""


def test_synthetic_lag():
    rng = np.random.default_rng(0)
    # A smooth random texture seen through a window that moves every frame
    texture = rng.normal(size=(400, 700))
    texture = np.fft.ifft2(np.fft.fft2(texture) * np.hanning(400)[:, None]).real
    frames, lag = 600, 12
    velocity = rng.integers(-3, 4, size=(frames - 1, 2))
    position = np.concatenate([[[100, 150]], 100 + np.cumsum(velocity, 0)])
    position = np.clip(position, 0, [400 - 108, 700 - 224])
    velocity = np.diff(position, axis=0)
    gray = np.stack([texture[y : y + 108, x : x + 224] for x, y in position[:, ::-1]])

    motion = frame_motion(gray)
    # The picture moves against the window
    np.testing.assert_array_equal(motion, -velocity[:, ::-1])

    # The controller turns `lag` frames before the camera does
    series = np.roll(motion[:, 0], -lag) + rng.normal(0, 0.5, len(motion))
    estimate, corr = lag_correlation(series, motion[:, 0], np.ones(len(motion), bool))
    assert abs(estimate - lag) < 0.5
    assert corr > 0.5


def test_distractor_of_the_wrong_sign():
    rng = np.random.default_rng(1)
    target = rng.normal(size=2000)
    valid = np.ones(len(target), bool)
    # A weak true peak at 7 frames and a stronger anti-correlated one at 20
    series = 0.4 * np.roll(target, -7) - 0.8 * np.roll(target, -20)
    series += rng.normal(0, 0.3, len(target))
    estimate, corr = lag_correlation(series, target, valid, sign=1)
    assert abs(estimate - 7) < 0.5
    assert corr > 0.2
    # Only the distractor: nothing of the expected sign stands out
    _, corr = lag_correlation(-np.roll(target, -20), target, valid, sign=1)
    assert corr < MIN_CORRELATION
    # Expecting a negative correlation finds it instead
    _, corr = lag_correlation(-np.roll(target, -20), target, valid, sign=-1)
    assert corr < -0.9


def test_gameplay_delay(session_dirs):
    path = next((p for p in session_dirs if p.name == GAMEPLAY), None)
    if path is None:
        pytest.skip(f"no session {GAMEPLAY}")
    result = calibrate(path, max_frames=4000)
    assert 380 <= result["video_delay_ms"] <= 450
    assert result["estimates"] >= 3
