"""Controller logs (``controller.bin``) recorded by the procon-rs studio.

The file is a sequence of packed little-endian 80-byte records:

======  ====  =====================================================
offset  size  field
======  ====  =====================================================
0       8     ``timestamp_ms``: Unix ms on the Raspberry Pi's clock
8       1     ``packet_size``: valid report bytes, 0 for a heartbeat
9       4     ``seq``: report sequence number, gaps are dropped reports
13      2     ``forward_us``: µs from the proxy reading the report to the
              Switch taking it from the USB gadget; 0 = unknown
15      1     padding
16      64    HID input report of a Nintendo Switch Pro Controller
======  ====  =====================================================

Older files have zeros in place of ``forward_us``, so they read the same.

Only report ids 0x30 (standard full input) and 0x21 (subcommand reply) carry
input; 0x30 also carries three IMU samples. All values stay raw except that
the gyro is converted to deg/s and the accelerometer to g.
"""

from dataclasses import dataclass
from pathlib import Path

import numpy as np

RECORD_DTYPE = np.dtype(
    [
        ("timestamp_ms", "<u8"),
        ("packet_size", "u1"),
        ("seq", "<u4"),
        ("forward_us", "<u2"),
        ("padding", "V1"),
        ("report", "u1", (64,)),
    ]
)
"""One ``controller.bin`` record."""

INPUT_REPORT_IDS = (0x30, 0x21)
"""Report ids that carry buttons and sticks."""

IMU_REPORT_ID = 0x30
"""The only report id that carries IMU samples."""

BUTTONS = (
    ("y", 3, 0x01),
    ("x", 3, 0x02),
    ("b", 3, 0x04),
    ("a", 3, 0x08),
    ("sr_right", 3, 0x10),
    ("sl_right", 3, 0x20),
    ("r", 3, 0x40),
    ("zr", 3, 0x80),
    ("minus", 4, 0x01),
    ("plus", 4, 0x02),
    ("r_stick", 4, 0x04),
    ("l_stick", 4, 0x08),
    ("home", 4, 0x10),
    ("capture", 4, 0x20),
    ("down", 5, 0x01),
    ("up", 5, 0x02),
    ("right", 5, 0x04),
    ("left", 5, 0x08),
    ("sr_left", 5, 0x10),
    ("sl_left", 5, 0x20),
    ("l", 5, 0x40),
    ("zl", 5, 0x80),
)
"""Button name (as in procon-rs), report byte and bit mask, in the order of
button arrays."""

BUTTON_NAMES = tuple(name for name, _, _ in BUTTONS)
"""Names of the columns of button arrays."""

STICK_NAMES = ("lx", "ly", "rx", "ry")
"""Names of the columns of stick arrays (raw 12-bit, center about 2048)."""

IMU_OFFSETS = (13, 25, 37)
"""Byte offsets of the three IMU samples in a 0x30 report."""

GYRO_DPS_PER_LSB = 0.07
"""Gyro sensitivity in deg/s per raw unit."""

ACCEL_G_PER_LSB = 1 / 4096
"""Accelerometer sensitivity in g per raw unit (±8 g range)."""

MAX_REPORT_INTERVAL_MS = 50.0
"""Longest report interval the IMU samples are assumed to cover, so a pause
in reports cannot turn into a large rotation."""


def parse_buttons(reports: np.ndarray) -> np.ndarray:
    """Unpack button states from HID reports.

    Args:
        reports: uint8 array ``[N, >=6]`` of reports, report id at byte 0.

    Returns:
        bool array ``[N, len(BUTTONS)]`` ordered like :data:`BUTTON_NAMES`.
    """
    return np.stack([(reports[:, byte] & mask) != 0 for _, byte, mask in BUTTONS], 1)


def parse_sticks(reports: np.ndarray) -> np.ndarray:
    """Unpack the two 12-bit sticks from HID reports.

    Args:
        reports: uint8 array ``[N, >=12]`` of reports, report id at byte 0.

    Returns:
        uint16 array ``[N, 4]`` with columns :data:`STICK_NAMES`.
    """
    columns = []
    for offset in (6, 9):
        b0, b1, b2 = (reports[:, offset + i].astype(np.uint16) for i in range(3))
        columns += [b0 | (b1 & 0x0F) << 8, b1 >> 4 | b2 << 4]
    return np.stack(columns, 1)


def parse_imu(reports: np.ndarray) -> np.ndarray:
    """Unpack the raw IMU samples from 0x30 reports.

    Args:
        reports: uint8 array ``[N, 49]`` or wider of 0x30 reports.

    Returns:
        int16 array ``[N, 3, 6]``: three samples of accel x/y/z then gyro
        x/y/z, oldest first.
    """
    raw = np.ascontiguousarray(reports[:, IMU_OFFSETS[0] : IMU_OFFSETS[0] + 36])
    return raw.view("<i2").reshape(-1, 3, 6)


@dataclass
class ControllerLog:
    """Input reports of one recording, heartbeats and other reports removed.

    Report arrays have one row per input report (ids 0x30 and 0x21); IMU
    arrays have one row per IMU sample (three per 0x30 report). Times are
    Unix ms on the Pi's clock.
    """

    time_ms: np.ndarray
    """int64 ``[N]``: when the proxy read each report."""
    seq: np.ndarray
    """uint32 ``[N]``: sequence numbers."""
    report_id: np.ndarray
    """uint8 ``[N]``: 0x30 or 0x21."""
    forward_us: np.ndarray
    """float32 ``[N]``: µs until the Switch took the report, NaN if unknown."""
    buttons: np.ndarray
    """bool ``[N, 22]``: columns :data:`BUTTON_NAMES`."""
    sticks: np.ndarray
    """uint16 ``[N, 4]``: columns :data:`STICK_NAMES`."""
    imu_time_ms: np.ndarray
    """float64 ``[S]``: estimated time of each IMU sample."""
    imu_dt_ms: np.ndarray
    """float64 ``[S]``: time each IMU sample stands for."""
    gyro: np.ndarray
    """float32 ``[S, 3]``: angular rate in deg/s (x, y, z)."""
    accel: np.ndarray
    """float32 ``[S, 3]``: acceleration in g (x, y, z)."""
    dropped: int
    """Reports missing from the sequence."""


def load_controller(path: str | Path) -> ControllerLog:
    """Read a ``controller.bin`` file.

    The three IMU samples of a 0x30 report are taken to be equally spaced
    over the interval since the previous 0x30 report, ending at the report's
    timestamp. That interval is capped at :data:`MAX_REPORT_INTERVAL_MS`;
    the first report uses the median interval.
    """
    records = np.fromfile(path, dtype=RECORD_DTYPE)
    records = records[records["packet_size"] > 0]
    # uint32 differences wrap like the sequence numbers do
    gaps = np.diff(records["seq"]).astype(np.int64) - 1
    dropped = int(np.maximum(gaps, 0).sum())
    records = records[np.isin(records["report"][:, 0], INPUT_REPORT_IDS)]
    reports = records["report"]

    imu_reports = records[reports[:, 0] == IMU_REPORT_ID]
    report_ms = imu_reports["timestamp_ms"].astype(np.float64)
    interval = np.diff(report_ms, prepend=np.nan)
    if len(interval) > 0:
        interval[0] = np.median(interval[1:]) if len(interval) > 1 else 0.0
    interval = np.clip(interval, 0.0, MAX_REPORT_INTERVAL_MS)
    # Samples end at the report time: t - 2/3 dt, t - 1/3 dt, t
    steps = np.array([2, 1, 0]) / 3
    imu_time_ms = (report_ms[:, None] - interval[:, None] * steps).ravel()
    imu_dt_ms = np.repeat(interval / 3, 3)
    imu = parse_imu(imu_reports["report"]).reshape(-1, 6).astype(np.float32)

    return ControllerLog(
        time_ms=records["timestamp_ms"].astype(np.int64),
        seq=records["seq"],
        report_id=reports[:, 0],
        forward_us=np.where(
            records["forward_us"] > 0, records["forward_us"], np.nan
        ).astype(np.float32),
        buttons=parse_buttons(reports),
        sticks=parse_sticks(reports),
        imu_time_ms=imu_time_ms,
        imu_dt_ms=imu_dt_ms,
        gyro=imu[:, 3:] * GYRO_DPS_PER_LSB,
        accel=imu[:, :3] * ACCEL_G_PER_LSB,
        dropped=dropped,
    )
