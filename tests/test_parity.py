"""The gameplay_data crate against the former pure-Python loader (frozen in
legacy.py): controller parsing, alignment and labels must agree, exactly for
bools and integers and to 1e-5 relative for floats."""

import legacy
import numpy as np
import pytest

from agentzero.data.controller import load_controller
from agentzero.data.labels import frame_labels
from agentzero.data.session import align, header_frame_count, load_session, probe_frames


def assert_same(new, old, name: str):
    """Compare one array of the crate's output with the legacy one."""
    new, old = np.asarray(new), np.asarray(old)
    assert new.shape == old.shape, name
    if np.issubdtype(old.dtype, np.floating):
        np.testing.assert_allclose(new, old, rtol=1e-5, atol=1e-9, err_msg=name)
    else:
        np.testing.assert_array_equal(new, old, err_msg=name)


def check_controller(path):
    new, old = load_controller(path), legacy.load_controller(path)
    for name in [
        "time_ms",
        "seq",
        "report_id",
        "forward_us",
        "buttons",
        "sticks",
        "imu_time_ms",
        "imu_dt_ms",
        "gyro",
        "accel",
    ]:
        assert_same(getattr(new, name), getattr(old, name), name)
    assert new.dropped == old.dropped
    return new, old


def check_actions(new_log, old_log, frame_time_ms, frame_ms, shift):
    new = align(new_log, frame_time_ms, frame_ms, shift)
    old = legacy.align(old_log, frame_time_ms, frame_ms, shift)
    for name in [
        "time_ms",
        "mask",
        "buttons",
        "buttons_held",
        "sticks",
        "gyro",
        "accel",
    ]:
        assert_same(getattr(new, name), getattr(old, name), name)
    assert frame_labels(new) == legacy.frame_labels(old)


def synthetic_file(path, rng):
    """A controller.bin with heartbeats, other report ids, sequence gaps
    (one wrapping) and report intervals from 0 to 80 ms."""
    n = 3000
    records = np.zeros(n, legacy.RECORD_DTYPE)
    records["timestamp_ms"] = 1_790_000_000_000 + np.cumsum(rng.integers(0, 80, n))
    records["packet_size"] = np.where(rng.random(n) < 0.05, 0, 64)
    seq = np.cumsum(rng.integers(1, 3, n)).astype(np.uint64) + 2**32 - 100
    records["seq"] = (seq % 2**32).astype(np.uint32)
    records["forward_us"] = rng.integers(0, 3, n) * rng.integers(1, 2000, n)
    records["report"] = rng.integers(0, 256, (n, 64), dtype=np.uint8)
    records["report"][:, 0] = rng.choice([0x30, 0x30, 0x30, 0x21, 0x81], n)
    records.tofile(path)


def test_synthetic(tmp_path):
    rng = np.random.default_rng(0)
    path = tmp_path / "controller.bin"
    synthetic_file(path, rng)
    new, old = check_controller(path)
    assert new.dropped > 0
    start = float(old.time_ms[0])
    frames = start + np.sort(rng.uniform(-500, 60_000, 2000))
    for shift in (0.0, 12.5, -40.0):
        check_actions(new, old, frames, 1000 / 30, shift)


def test_empty(tmp_path):
    path = tmp_path / "controller.bin"
    path.touch()
    new, old = check_controller(path)
    check_actions(new, old, np.arange(5) * 33.3, 33.3, 0.0)


def test_real_sessions(session_dirs):
    for path in session_dirs:
        session = load_session(path)
        new, old = check_controller(path / "controller.bin")
        for entry, segment in zip(session.info["video"]["segments"], session.segments):
            fps = session.info["video"].get("fps")
            count = header_frame_count(segment.video, fps) if fps else None
            if count is not None:
                pts_ms = np.arange(count) * 1000 / fps
            else:
                fps, pts_ms = probe_frames(segment.video)
            old_times = entry["start_unix_ms"] + pts_ms - session.video_delay_ms
            assert_same(segment.actions.time_ms, old_times, "frame times")
            check_actions(new, old, old_times, 1000 / fps, session.controller_shift_ms)


@pytest.mark.parametrize("shift", [0.0, 25.0])
def test_real_shifts(session_dirs, shift):
    path = session_dirs[-1]
    session = load_session(path, controller_shift_ms=shift, video_delay_ms=100.0)
    new, old = check_controller(path / "controller.bin")
    segment = session.segment()
    check_actions(new, old, segment.actions.time_ms, 1000 / segment.fps, shift)
