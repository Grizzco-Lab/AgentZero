"""Frozen copy of AgentZero's former pure-Python loader (controller parsing,
alignment and labels), kept only to check the gameplay_data crate against it
in test_parity.py. Do not use it elsewhere or change it."""

from dataclasses import dataclass, fields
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


@dataclass
class FrameActions:
    """Controller actions over each video frame of a segment.

    Frame ``n`` covers ``[time_ms[n], time_ms[n] + 1000 / fps)``. Frames
    without any report in their interval have ``mask`` False and zeros
    elsewhere.
    """

    time_ms: np.ndarray
    """float64 ``[F]``: host Unix ms at which each frame was on screen."""
    mask: np.ndarray
    """bool ``[F]``: whether any input report falls in the frame."""
    buttons: np.ndarray
    """bool ``[F, 22]``: pressed in any report of the frame."""
    buttons_held: np.ndarray
    """bool ``[F, 22]``: pressed in every report of the frame."""
    sticks: np.ndarray
    """float32 ``[F, 4]``: mean raw 12-bit stick positions (lx, ly, rx, ry)."""
    gyro: np.ndarray
    """float32 ``[F, 3]``: rotation over the frame in degrees (x, y, z)."""
    accel: np.ndarray
    """float32 ``[F, 3]``: mean acceleration in g (x, y, z)."""

    def __len__(self) -> int:
        return len(self.time_ms)

    def window(self, start: int, stop: int) -> dict[str, np.ndarray]:
        """Return every per-frame array sliced to frames ``[start, stop)``."""
        return {f.name: getattr(self, f.name)[start:stop] for f in fields(self)}


def _interval_sums(
    times: np.ndarray, values: np.ndarray, starts: np.ndarray, stops: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Sum ``values`` over the samples whose time lies in ``[start, stop)``.

    ``times`` must be sorted. Returns the per-interval sums ``[F, ...]`` and
    sample counts ``[F]``.
    """
    lo = np.searchsorted(times, starts, "left")
    hi = np.searchsorted(times, stops, "left")
    prefix = np.concatenate([np.zeros((1, *values.shape[1:])), np.cumsum(values, 0)])
    return prefix[hi] - prefix[lo], hi - lo


def align(
    controller: ControllerLog,
    frame_time_ms: np.ndarray,
    frame_ms: float,
    controller_shift_ms: float = 0.0,
) -> FrameActions:
    """Aggregate controller reports over video frames.

    Args:
        controller: the session's controller log.
        frame_time_ms: sorted host Unix ms at which each frame was on screen.
        frame_ms: duration of a frame, ``1000 / fps``.
        controller_shift_ms: added to the report timestamps.

    Returns:
        The frames' actions: buttons pressed at any / every report, mean
        sticks, gyro integrated to degrees and mean accelerometer.
    """
    starts = frame_time_ms
    stops = frame_time_ms + frame_ms
    report_ms = controller.time_ms + controller_shift_ms
    pressed, count = _interval_sums(
        report_ms, controller.buttons.astype(np.int64), starts, stops
    )
    sticks, _ = _interval_sums(
        report_ms, controller.sticks.astype(np.float64), starts, stops
    )
    imu_ms = controller.imu_time_ms + controller_shift_ms
    rotation = controller.gyro * controller.imu_dt_ms[:, None] / 1000
    gyro, _ = _interval_sums(imu_ms, rotation.astype(np.float64), starts, stops)
    accel, imu_count = _interval_sums(
        imu_ms, controller.accel.astype(np.float64), starts, stops
    )
    mask = count > 0
    return FrameActions(
        time_ms=frame_time_ms,
        mask=mask,
        buttons=pressed > 0,
        buttons_held=mask[:, None] & (pressed == count[:, None]),
        sticks=(sticks / np.maximum(count, 1)[:, None]).astype(np.float32),
        gyro=gyro.astype(np.float32),
        accel=(accel / np.maximum(imu_count, 1)[:, None]).astype(np.float32),
    )


def frame_labels(
    actions: FrameActions, start: int = 0, stop: int | None = None
) -> list[dict]:
    """Turn a segment's per-frame table into one label per frame, for frames
    ``[start, stop)`` (default all)."""
    labels = []
    for n in range(start, len(actions) if stop is None else stop):
        sticks = [round(float(v), 1) for v in actions.sticks[n]]
        labels.append(
            {
                "frame": n,
                "valid": bool(actions.mask[n]),
                "buttons": [
                    name
                    for name, pressed in zip(BUTTON_NAMES, actions.buttons[n])
                    if pressed
                ],
                "left_stick": sticks[:2],
                "right_stick": sticks[2:],
                "gyro_deg": [round(float(v), 4) for v in actions.gyro[n]],
            }
        )
    return labels
