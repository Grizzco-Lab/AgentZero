"""Alignment of controller reports to video frames, synthetic and real."""

import json
import os
import signal
import subprocess
import sys
import time

import numpy as np
import pytest
import torch
from torchcodec.decoders import VideoDecoder

from agentzero.data.controller import BUTTON_NAMES, ControllerLog
from agentzero.data.dataset import ClipDataset, decodable_frames, load_audio
from agentzero.data.session import (
    GameSettings,
    align,
    load_session,
    skipped_sessions,
)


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


def test_clip_dataset(sessions_by_height):
    if 360 not in sessions_by_height:
        pytest.skip("no 360p session")
    sessions = [load_session(sessions_by_height[360])]
    dataset = ClipDataset(sessions, clip_len=16)
    item = dataset[len(dataset) - 1]
    assert item["frames"].shape == (16, 3, 360, 640)
    assert item["mask"].shape == (16,)
    assert item["buttons"].shape == (16, len(BUTTON_NAMES))
    segment = sessions[0].segments[0]
    # Clips stop at the last frame the decoder can deliver (see decodable_frames)
    assert len(dataset) == decodable_frames(segment) - 16 + 1
    # A 360p source is decoded as is, without any resize
    end = decodable_frames(segment)
    raw = VideoDecoder(segment.video).get_frames_in_range(end - 16, end)
    assert torch.equal(item["frames"], raw.data)
    # As many frames as a full scan of the video finds
    assert VideoDecoder(segment.video).metadata.num_frames == len(segment)
    assert "audio" not in item
    # Sessions without sound give no audio
    assert ClipDataset(sessions, clip_len=16, with_audio=True)[0]["audio"] is None
    # Asking for more pixels than the source has is an error, not an upscale
    with pytest.raises(ValueError, match="upscale"):
        ClipDataset(sessions, clip_len=16, height=720, width=1280)[0]


def test_clip_dataset_downscale(sessions_by_height):
    larger = [h for h in sessions_by_height if h > 360]
    if not larger:
        pytest.skip("no session above 360p")
    sessions = [load_session(sessions_by_height[h]) for h in larger]
    dataset = ClipDataset(sessions, clip_len=16)
    for index in (0, len(dataset) - 1):
        assert dataset[index]["frames"].shape == (16, 3, 360, 640)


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


def test_game_settings(tmp_path, monkeypatch):
    settings = {
        "motion_controls": True,
        "motion_sensitivity": 1.5,
        "stick_sensitivity": -0.5,
        "invert_y": False,
        "invert_x": False,
    }
    info = {
        "controller": {"dropped": 0, "file": "controller.bin", "frame_size": 80},
        "game_settings": settings,
        "video": {
            "fps": 30,
            "height": 360,
            "segments": [{"file": "video-01.mkv", "start_unix_ms": 0}],
        },
    }
    (tmp_path / "session.json").write_text(json.dumps(info))
    (tmp_path / "controller.bin").touch()
    subprocess.run(
        ["ffmpeg", "-v", "error", "-f", "lavfi", "-i", "testsrc=size=640x360:rate=30"]
        + ["-t", "1", "-c:v", "libx264", str(tmp_path / "video-01.mkv")],
        check=True,
    )

    session = load_session(tmp_path)
    assert session.game_settings == GameSettings(**settings)
    item = ClipDataset([session], clip_len=8)[0]
    assert item["sensitivity"].tolist() == [1.5, -0.5]

    # Older sessions have no settings
    del info["game_settings"]
    (tmp_path / "session.json").write_text(json.dumps(info))
    session = load_session(tmp_path)
    assert session.game_settings is None
    assert ClipDataset([session], clip_len=8)[0]["sensitivity"].isnan().all()

    # The calibrated delay applies unless one is given, if it is confident
    calibration = tmp_path / "calibration.json"
    monkeypatch.setattr("agentzero.data.session.CALIBRATION_FILE", calibration)
    assert load_session(tmp_path).video_delay_ms == 0
    for confidence, expected in (("high", 400), ("low", 0)):
        result = {"video_delay_ms": 400, "confidence": confidence}
        calibration.write_text(json.dumps({tmp_path.name: result}))
        assert load_session(tmp_path).video_delay_ms == expected
    assert load_session(tmp_path, video_delay_ms=100).video_delay_ms == 100


TRAINER = """
import functools, os, time
from torch.utils.data import DataLoader, Dataset
from agentzero.data.dataset import exit_with

class Pids(Dataset):
    def __len__(self):
        return 10**6

    def __getitem__(self, i):
        time.sleep(0.01)
        return os.getpid()

if __name__ == "__main__":
    init = functools.partial(exit_with, os.getpid())
    loader = DataLoader(Pids(), num_workers=2, persistent_workers=True, worker_init_fn=init)
    seen = set()
    for pid in loader:
        seen.add(int(pid))
        if len(seen) == 2:
            print(*seen, flush=True)
            time.sleep(60)
"""


def running(pid: int) -> bool:
    """Whether a process exists and is not a zombie."""
    try:
        with open(f"/proc/{pid}/stat") as stat:
            return stat.read().rsplit(")", 1)[1].split()[0] != "Z"
    except FileNotFoundError:
        return False


def test_workers_end_with_the_trainer(tmp_path):
    script = tmp_path / "trainer.py"
    script.write_text(TRAINER)
    trainer = subprocess.Popen(
        [sys.executable, str(script)],
        stdout=subprocess.PIPE,
        text=True,
        start_new_session=True,
    )
    try:
        workers = [int(pid) for pid in trainer.stdout.readline().split()]
        assert len(workers) == 2 and all(running(pid) for pid in workers)
        trainer.kill()  # no chance to shut its workers down
        trainer.wait()
        deadline = time.time() + 10
        while any(running(pid) for pid in workers) and time.time() < deadline:
            time.sleep(0.1)
        assert not any(running(pid) for pid in workers)
    finally:
        try:
            os.killpg(trainer.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass


def test_skipped_sessions():
    entries = {
        "bot": {"bot": True},
        "idle": {"idle_controller": True},
        "practice": {"practice": True},
        "job": {"turn": {}},
    }
    assert skipped_sessions(entries) == {"bot", "idle", "practice"}
    assert skipped_sessions(entries, include_practice=True) == {"bot", "idle"}
    assert "console" in skipped_sessions({"console": {"emulator": True}})
    assert "console" in skipped_sessions({"console": {"emulator": True}}, include_practice=True)
