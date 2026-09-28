"""What the policy predicts, and how it reaches the Switch.

**The action space** is the IDM's (:mod:`agentzero.idm.actions`): 22
buttons, four stick axes in mu-law bins, gyro pitch and yaw in degrees per
frame (roll is ignored by the game) and the camera turn those two make. The
IDM's labels and the true controller share it, so a policy trained on either
predicts the same thing, and the heads, loss and decoding are reused as
they are. The gyro and stick values are "what our controller would read at
our settings" (motion sensitivity 4.5, stick 5): the IDM labels other
players' video in those units, and the bot plays with the same settings.

**Which action a frame predicts.** In a session, ``actions[n]`` holds the
reports sent ``video_delay_ms`` before frame ``n`` was captured (the
alignment of :mod:`agentzero.data.session`), so the input whose effect
first shows in frame ``n``. The bot sees frame ``n`` when it is captured
plus its own loop latency (capture, model, network, proxy), and what it
sends then is applied to reports from that moment on. Those reports are the
ones that recorded play stores in ``actions[n + lead]`` with::

    lead = round((video_delay_ms + loop_latency_ms) / frame_ms)

where ``video_delay_ms`` is the *bot's* setup's input-to-capture delay (the
game's and the capture card's; the recorded sessions' own delays are
already undone by the alignment). With today's setup (about 120 ms, the
2026-09-27 calibrations) and a loop of about 80 ms that is 6 frames
(200 ms), about a human's reaction time: the target is what the player
did while they could only have seen frames up to ``n``. ``lead`` must be at
least 1, or the picture already shows the action and the policy degenerates
into an IDM.

**The camera as gyro alone.** Players turn sideways with gyro yaw and the
right stick's x together, because a wrist cannot keep twisting one way; the
bot can. So by default the camera turn the policy predicts (its turn head,
pixels per frame) is sent as gyro only, through the camera turn fit
``turn_x = a * yaw``, ``turn_y = c * pitch``, and the right stick's x rests
(:func:`camera_as_gyro`). The split between yaw and stick, which the video
cannot tell, then no longer matters.

**Replay lines.** The proxy's replay port (procon-rs ``src/replay.rs``)
takes JSON lines ``{"buttons": [...], "left_stick": [x, y], "right_stick":
[x, y], "gyro": [x, y, z]}``: button names as in
:data:`~agentzero.data.controller.BUTTON_NAMES`, sticks raw 12-bit integers,
gyro raw IMU units (:data:`GYRO_DPS_PER_LSB` degrees per second each) that
the proxy writes into all three IMU samples of every input report until the
next line. The accelerometer is left to the physical controller. Unknown
keys are refused by the proxy, so :func:`replay_line` writes only these
(and ``t_ms`` for files the studio's Replay panel plays).
"""

import json

import numpy as np

from agentzero.data.controller import BUTTON_NAMES
from agentzero.idm.actions import STICK_CENTER

FRAME_MS = 1000 / 30
"""Duration of a frame at the policy's 30 fps."""

VIDEO_DELAY_MS = 120.0
"""Input-to-capture delay of the bot's setup: the median of the 2026-09-27
sessions' calibrated delays (104 to 159 ms), same console, display and
capture card."""

LOOP_LATENCY_MS = 80.0
"""Time from a frame's capture to the bot's action being in the proxy's
reports: capture and decoding, the model, the network and the proxy. An
estimate until measured end to end (``agentzero-play`` measures the model's
part)."""

GYRO_DPS_PER_LSB = 0.07
"""Degrees per second per raw gyro unit (procon-rs ``gameplay-data``
``GYRO_DPS_PER_LSB``)."""

STICK_MAX = 4095
"""Largest raw stick value (12 bits)."""

GYRO_RAW_MAX = 32767
"""Largest raw gyro value (int16)."""


def lead_frames(
    video_delay_ms: float = VIDEO_DELAY_MS,
    loop_latency_ms: float = LOOP_LATENCY_MS,
    frame_ms: float = FRAME_MS,
) -> int:
    """How many frames after the last frame seen the predicted action lies
    (see the module docs); at least 1."""
    return max(1, round((video_delay_ms + loop_latency_ms) / frame_ms))


LEAD_FRAMES = lead_frames()
"""The default lead: 6 frames (200 ms)."""


def replay_action(
    buttons: np.ndarray,
    sticks: np.ndarray,
    gyro_deg: np.ndarray,
    fps: float = 30.0,
) -> dict:
    """One frame's action as a replay line's fields.

    Args:
        buttons: bool ``[22]``, pressed buttons.
        sticks: ``[4]`` raw lx, ly, rx, ry (rounded and clipped to 12 bits).
        gyro_deg: ``[3]`` rotation over the frame in degrees (x, y, z), the
            controller's rest bias included, as decoding gives it.
        fps: frames per second, which turns degrees per frame into a rate.

    Returns:
        ``buttons`` (names), ``left_stick``, ``right_stick`` and ``gyro``
        (raw units, int16).
    """
    stick = np.clip(np.rint(np.asarray(sticks, np.float64)), 0, STICK_MAX)
    stick = stick.astype(int).tolist()
    rate = np.asarray(gyro_deg, np.float64) * fps / GYRO_DPS_PER_LSB
    gyro = np.clip(np.rint(rate), -GYRO_RAW_MAX, GYRO_RAW_MAX).astype(int).tolist()
    return {
        "buttons": [name for name, on in zip(BUTTON_NAMES, buttons) if on],
        "left_stick": stick[:2],
        "right_stick": stick[2:],
        "gyro": gyro,
    }


def from_replay(action: dict, fps: float = 30.0) -> dict[str, np.ndarray]:
    """The inverse of :func:`replay_action`: ``buttons`` bool ``[22]``,
    ``sticks`` float32 ``[4]`` and ``gyro`` float32 ``[3]`` degrees per
    frame."""
    pressed = set(action["buttons"])
    return {
        "buttons": np.array([name in pressed for name in BUTTON_NAMES]),
        "sticks": np.array([*action["left_stick"], *action["right_stick"]], np.float32),
        "gyro": (np.array(action["gyro"], np.float64) * GYRO_DPS_PER_LSB / fps).astype(
            np.float32
        ),
    }


def camera_as_gyro(
    turn_px: np.ndarray, sticks: np.ndarray, coef: np.ndarray, bias: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """The camera turn as gyro alone (see the module docs).

    Args:
        turn_px: ``[2]`` predicted camera turn (x, y), pixels per frame at
            640 x 360.
        sticks: ``[4]`` predicted raw sticks; the right stick's x is set to
            rest, the rest kept.
        coef: ``[3]`` the camera turn fit ``a``, ``b``, ``c`` of the bot's
            game settings.
        bias: ``[3]`` the controller's gyro reading at rest, added back.

    Returns:
        ``gyro`` float32 ``[3]`` (degrees per frame, roll at rest) and the
        sticks.
    """
    a, _, c = (float(v) for v in coef)
    gyro = np.array([0.0, turn_px[1] / c, turn_px[0] / a]) + bias
    sticks = np.array(sticks, np.float32)
    sticks[2] = STICK_CENTER
    return gyro.astype(np.float32), sticks


def replay_line(action: dict, t_ms: int | None = None, mix: bool = False) -> str:
    """A JSON line the proxy's replay port (and the studio's Replay panel,
    with ``t_ms``) accepts."""
    line = ({} if t_ms is None else {"t_ms": int(t_ms)}) | action
    if mix:
        line["mix"] = True
    return json.dumps(line, separators=(",", ":"))


def neutral_action() -> dict:
    """Nothing pressed, sticks at rest, the controller still: what the bot
    sends before it lets go."""
    return replay_action(
        np.zeros(len(BUTTON_NAMES), bool), np.full(4, 2048.0), np.zeros(3)
    )
