"""Controller logs (``controller.bin``) recorded by the procon-rs studio.

Parsing lives in the ``gameplay_data`` crate (procon-rs
``crates/gameplay-data``), which also defines the 80-byte record: the
recorder and this loader share one definition. Only report ids 0x30 and 0x21
carry input; 0x30 also carries three IMU samples. Values stay raw except that
the gyro is in deg/s and the accelerometer in g.
"""

from dataclasses import dataclass
from pathlib import Path

import gameplay_data
import numpy as np

BUTTON_NAMES: tuple[str, ...] = tuple(gameplay_data.BUTTON_NAMES)
"""Names of the columns of button arrays, as in procon-rs."""

STICK_NAMES: tuple[str, ...] = tuple(gameplay_data.STICK_NAMES)
"""Names of the columns of stick arrays (raw 12-bit, center about 2048)."""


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
    over the interval since the previous 0x30 report (capped at 50 ms; the
    first report uses the median interval), ending at the report's time.
    """
    return ControllerLog(**gameplay_data.read_controller(Path(path)))
