"""Alignment of controller reports to video frames, synthetic and real."""

import numpy as np
import pytest
import torch

from agentzero.data.controller import BUTTON_NAMES, ControllerLog
from agentzero.data.dataset import ClipDataset, load_audio
from agentzero.data.session import align, load_session


def make_log(time_ms: list[int], pressed: list[bool], gyro_dps: float) -> ControllerLog:
    """A log whose reports press Y or not and rotate at a constant rate."""
    n = len(time_ms)
    buttons = np.zeros((n, len(BUTTON_NAMES)), bool)
    buttons[:, 0] = pressed
    imu_time_ms = np.repeat(np.asarray(time_ms, float), 3)
    return ControllerLog(
        time_ms=np.asarray(time_ms, np.int64),
        seq=np.arange(n, dtype=np.uint32),
        report_id=np.full(n, 0x30, np.uint8),
        forward_us=np.full(n, np.nan, np.float32),
        buttons=buttons,
        sticks=np.full((n, 4), 2048, np.uint16),
        imu_time_ms=imu_time_ms,
        imu_dt_ms=np.full(3 * n, 10 / 3),
        gyro=np.full((3 * n, 3), gyro_dps, np.float32),
        accel=np.zeros((3 * n, 3), np.float32),
        dropped=0,
    )


def test_align_synthetic():
    log = make_log([0, 10, 20, 30, 80], [False, True, False, True, True], 100.0)
    frames = np.array([0.0, 25.0, 50.0])
    actions = align(log, frames, 25.0)
    assert actions.mask.tolist() == [True, True, False]
    assert actions.buttons[:, 0].tolist() == [True, True, False]
    assert actions.buttons_held[:, 0].tolist() == [False, True, False]
    # Reports at 0, 10, 20: 9 samples of 10/3 ms at 100 deg/s = 3 degrees
    np.testing.assert_allclose(actions.gyro[0], 3.0, rtol=1e-6)
    assert actions.gyro[2].tolist() == [0, 0, 0]
    # Shifting the controller by +30 ms moves all reports past the first frame
    shifted = align(log, frames, 25.0, controller_shift_ms=30.0)
    assert shifted.mask.tolist() == [False, True, True]


def test_real_sessions(session_dirs):
    for path in session_dirs:
        session = load_session(path)
        assert session.controller.dropped == session.info["controller"]["dropped"]
        forward_us = session.controller.forward_us
        assert forward_us.shape == session.controller.time_ms.shape
        assert np.all(np.isnan(forward_us) | (forward_us > 0))
        for segment in session.segments:
            actions = segment.actions
            assert len(segment) > 0
            assert np.all(np.diff(actions.time_ms) > 0)
            assert actions.buttons.shape == (len(segment), len(BUTTON_NAMES))
            assert actions.sticks.shape == actions.gyro.shape[:1] + (4,)
            # Reports come every ~13 ms, so nearly every frame has one
            assert actions.mask.mean() > 0.9
            valid = actions.accel[actions.mask]
            # Gravity: about 1 g in total
            assert np.median(np.linalg.norm(valid, axis=1)) == pytest.approx(1, 0.1)


def test_clip_dataset(session_dirs):
    sessions = [load_session(session_dirs[-1])]
    dataset = ClipDataset(sessions, clip_len=16, height=144)
    item = dataset[len(dataset) - 1]
    assert item["frames"].shape == (16, 3, 144, 256)
    assert item["mask"].shape == (16,)
    assert item["buttons"].shape == (16, len(BUTTON_NAMES))
    segment = sessions[0].segments[0]
    assert len(dataset) == len(segment) - 16 + 1
    # The decoder sees as many frames as ffprobe found timestamps
    assert dataset._decoders[0].metadata.num_frames == len(segment)
    assert "audio" not in item
    # Sessions without sound give no audio
    assert ClipDataset(sessions, clip_len=16, with_audio=True)[0]["audio"] is None


def test_sound_session(sound_session_dir):
    session = load_session(sound_session_dir)
    assert len(session.controller.time_ms) == 0
    segment = session.segments[0]
    assert segment.has_audio
    assert not segment.actions.mask.any()

    audio, rate = load_audio(segment, 1.0, 2.0)
    assert rate == session.info["video"]["audio"]["sample_rate"]
    assert audio.shape == (session.info["video"]["audio"]["channels"], rate)

    dataset = ClipDataset([session], clip_len=30, with_audio=True)
    # The last clip ends at the last frame; the sound is padded to fit
    for index in (0, len(dataset) - 1):
        item = dataset[index]
        assert item["audio"].shape == (2, 48000)
        assert item["audio"].dtype == torch.float32
