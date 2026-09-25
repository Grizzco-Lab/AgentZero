"""Report parsing on hand-made HID reports and controller logs."""

import numpy as np

from agentzero.data.controller import (
    BUTTON_NAMES,
    RECORD_DTYPE,
    load_controller,
    parse_buttons,
    parse_imu,
    parse_sticks,
)


def make_report() -> np.ndarray:
    """A 0x30 report with ZR, Plus and ZL pressed, known sticks and IMU."""
    report = np.zeros(64, np.uint8)
    report[0] = 0x30
    report[3:6] = [0x80, 0x02, 0x80]
    # Left stick (x=0x123, y=0x456), right stick (x=0xFFF, y=0x000)
    report[6:9] = [0x23, 0x61, 0x45]
    report[9:12] = [0xFF, 0x0F, 0x00]
    samples = np.arange(18, dtype="<i2").reshape(3, 6) - 9
    report[13:49] = samples.view(np.uint8).ravel()
    return report


def test_parse_report():
    reports = make_report()[None]
    pressed = [BUTTON_NAMES[i] for i in np.nonzero(parse_buttons(reports)[0])[0]]
    assert pressed == ["ZR", "Plus", "ZL"]
    assert parse_sticks(reports)[0].tolist() == [0x123, 0x456, 0xFFF, 0x000]
    imu = parse_imu(reports)
    assert imu.shape == (1, 3, 6)
    assert imu[0, 0].tolist() == [-9, -8, -7, -6, -5, -4]
    assert imu[0, 2, 5] == 8


def test_load_controller(tmp_path):
    records = np.zeros(5, RECORD_DTYPE)
    records["timestamp_ms"] = [1000, 1010, 1015, 1020, 1030]
    records["packet_size"] = [64, 64, 0, 64, 64]
    records["seq"] = [7, 8, 8, 9, 12]
    records["forward_us"] = [0, 800, 0, 0, 1200]
    records["report"] = make_report()
    records["report"][3, 0] = 0x81  # not an input report
    path = tmp_path / "controller.bin"
    records.tofile(path)

    log = load_controller(path)
    assert log.time_ms.tolist() == [1000, 1010, 1030]
    assert log.dropped == 2
    np.testing.assert_array_equal(log.forward_us, [np.nan, 800, 1200])
    assert log.buttons.shape == (3, len(BUTTON_NAMES))
    # Three samples per report, spread over the previous interval
    assert log.imu_time_ms[3:9].tolist() == [1010 - 20 / 3, 1010 - 10 / 3, 1010] + [
        1030 - 40 / 3,
        1030 - 20 / 3,
        1030,
    ]
    np.testing.assert_allclose(log.gyro[0], [-6 * 0.07, -5 * 0.07, -4 * 0.07])
    np.testing.assert_allclose(log.accel[0], np.array([-9, -8, -7]) / 4096)


def test_load_empty_controller(tmp_path):
    path = tmp_path / "controller.bin"
    path.touch()
    log = load_controller(path)
    assert len(log.time_ms) == 0
    assert log.buttons.shape == (0, len(BUTTON_NAMES))
    assert log.gyro.shape == (0, 3)
