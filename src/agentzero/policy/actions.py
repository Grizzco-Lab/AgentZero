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
2026-09-27 calibrations) and the loop measured at about 20 ms with direct
capture, that is 4 frames (133 ms; v0 assumed an 80 ms loop and 6
frames): the target is what the player did while they could only have seen
frames up to ``n``. ``lead`` must be at least 1, or the picture already
shows the action and the policy degenerates into an IDM.

**Presses and holds.** Each frame's buttons come from their probabilities.
Deciding every frame alone makes a probability that hovers near its
threshold flicker into many short presses (v0 pressed ZR 88 times a minute
where the player pressed 29, B 160 times against 20), so buttons go
through a latch (:class:`ButtonLatch`): a button is pressed when its
probability rises above its press threshold and stays pressed until it
falls below its release threshold, and for at least its minimum hold.
:func:`tune_latch` picks the three per button on held-out play.

**The left stick's direction.** Each frame's stick takes its most likely
bin on its own, so where the model is torn between directions the stick
jumps between them: open loop on the player's held-out sessions it
reversed (turned by more than 90 degrees from one frame to the next while
pushed) 0.84 times a second, live in real waves 1.23, the player 0.03. A
causal moving average of the stick's vector (:class:`StickSmoother`,
:data:`STICK_SMOOTH`) takes that to none, live runs' sent sticks too, with
the same agreement with the player's stick.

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

LOOP_LATENCY_MS = 20.0
"""Time from a frame's capture to the bot's action being in the proxy's
reports: capture and decoding (5 to 15 ms, direct V4L2), the model (4.2 ms
median, measured by ``agentzero-play --timings``) and the network and
proxy (1 to 9 ms); ``doc/agentzero-whiteboard.html`` section 8. The
round-trip test (press, count frames until the game shows it) will replace
the sum. v0 was trained for 80 ms."""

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
"""The default lead: 4 frames (133 ms)."""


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


def neutral_action(mix: bool = False) -> dict:
    """Nothing pressed, sticks at rest, the controller still: what the bot
    sends before it lets go. Mixed with the controller (``mix``), nothing
    pressed alone: the proxy takes a line's stick wherever the controller's
    rests within its deadzone, and a resting stick reads its calibrated
    centre rather than 2048, so sticks and gyro are left to the controller."""
    if mix:
        return {"buttons": []}
    return replay_action(
        np.zeros(len(BUTTON_NAMES), bool), np.full(4, 2048.0), np.zeros(3)
    )


MIN_PRESSES = 10
"""Presses a button needs in the held-out play for :func:`tune_latch` to
tune its latch; the others keep their threshold for both and no minimum."""

PRESS_BAND = (0.5, 1.5)
"""How many presses a tuned latch may make, as shares of the player's."""


STICK_SMOOTH = 0.35
"""Weight of the newest frame in :class:`StickSmoother`'s average (about
60 ms at 30 fps). Open loop on the player's held-out sessions (policy
advbs-s1, in waves) it took the left stick's reversals from 0.84 to 0.00 a
second (the player's: 0.03) and its correlation with the player's stick
from 0.52 to 0.54; 0.5 left 0.03, 0.2 lowered the correlation again. The
camera turn is left alone: read by its bins' mean it reverses less than the
player's already (0.37 against 0.79 a second above 1 px per frame), and the
same average lowered its correlation with the player's (0.50 to 0.46)."""


class StickSmoother:
    """The left stick through an exponential moving average of its vector
    from the centre (see the module docs), frame by frame as live play needs
    it: ``smooth = weight * stick + (1 - weight) * smooth``. A stick the
    model rests (its centre bin on both axes) rests at once and the average
    starts again from there, as a player lets go; the average of sticks
    within the 12-bit range stays in it. ``weight`` 0 (or 1) leaves the
    stick as it is.
    """

    def __init__(self, weight: float = STICK_SMOOTH):
        self.weight = float(weight)
        self.reset()

    def reset(self) -> None:
        """At rest, as at the start of play."""
        self.vector = np.zeros(2)

    def step(self, sticks: np.ndarray) -> np.ndarray:
        """float32 ``[4]``: raw sticks ``[4]`` (lx, ly, rx, ry) with the left
        stick smoothed; the right stick as it is."""
        sticks = np.array(sticks, np.float32)
        if not 0 < self.weight < 1:
            return sticks
        vector = sticks[:2].astype(np.float64) - STICK_CENTER
        if not vector.any():
            self.reset()
            return sticks
        self.vector = self.weight * vector + (1 - self.weight) * self.vector
        sticks[:2] = self.vector + STICK_CENTER
        return sticks


class ButtonLatch:
    """Buttons from per-frame probabilities with hysteresis (see the module
    docs), frame by frame as live play needs them.

    A button is pressed when its probability is above ``press`` and it was
    released; it is released when its probability is below ``release`` and
    it has been held for at least ``hold`` frames. With ``release ==
    press`` and ``hold == 1`` this is a plain threshold.
    """

    def __init__(self, press: np.ndarray, release: np.ndarray, hold: np.ndarray):
        self.press = np.asarray(press, np.float32)
        self.release = np.minimum(np.asarray(release, np.float32), self.press)
        self.hold = np.maximum(np.asarray(hold, np.int64), 1)
        self.reset()

    def reset(self) -> None:
        """Everything released, as at the start of play."""
        self.pressed = np.zeros(len(self.press), bool)
        self.held = np.zeros(len(self.press), np.int64)

    def step(self, probs: np.ndarray) -> np.ndarray:
        """bool ``[22]``: the buttons pressed at this frame, given its
        probabilities ``[22]``."""
        let_go = self.pressed & (probs < self.release) & (self.held >= self.hold)
        start = ~self.pressed & (probs > self.press)
        self.pressed = (self.pressed & ~let_go) | start
        self.held = np.where(self.pressed, self.held + 1, 0)
        return self.pressed.copy()


def latch(
    probs: np.ndarray,
    press: np.ndarray,
    release: np.ndarray,
    hold: np.ndarray,
    starts: np.ndarray | None = None,
) -> np.ndarray:
    """:class:`ButtonLatch` over a sequence: bool ``[F, n]`` from
    probabilities ``[F, n]``; ``starts`` (bool ``[F]``) marks frames where
    play starts again (the latch lets go of everything before them)."""
    buttons = ButtonLatch(press, release, hold)
    out = np.zeros(probs.shape, bool)
    for i, row in enumerate(probs):
        if starts is not None and starts[i]:
            buttons.reset()
        out[i] = buttons.step(row)
    return out


def latch_grid(
    probs: np.ndarray,
    press: np.ndarray,
    release: np.ndarray,
    hold: np.ndarray,
    starts: np.ndarray | None = None,
) -> np.ndarray:
    """One button's :func:`latch` for many settings at once: bool ``[F,
    G]`` from its probabilities ``[F]`` and ``G`` settings (``press``,
    ``release``, ``hold`` each ``[G]``)."""
    pressed = np.zeros(len(press), bool)
    held = np.zeros(len(press), np.int64)
    out = np.empty((len(probs), len(press)), bool)
    for i, p in enumerate(probs):
        if starts is not None and starts[i]:
            pressed[:] = False
            held[:] = 0
        let_go = pressed & (p < release) & (held >= hold)
        pressed = (pressed & ~let_go) | (~pressed & (p > press))
        held = np.where(pressed, held + 1, 0)
        out[i] = pressed
    return out


def _near(events: np.ndarray, tolerance: int) -> np.ndarray:
    """Whether an event lies within ``tolerance`` frames of each frame
    (along the first axis)."""
    near = events.copy()
    for k in range(1, tolerance + 1):
        near[k:] |= events[:-k]
        near[:-k] |= events[k:]
    return near


def tune_latch(
    probs: np.ndarray,
    truth: np.ndarray,
    mask: np.ndarray,
    thresholds: np.ndarray,
    starts: np.ndarray | None = None,
    min_presses: int = MIN_PRESSES,
    tolerance: int = 2,
    press_band: tuple[float, float] = PRESS_BAND,
) -> dict[str, np.ndarray]:
    """Each button's press and release thresholds and minimum hold with the
    best mean of frame F1 and onset F1 (a press starting within
    ``tolerance`` frames of a true one) over the frames of ``mask``, among
    the settings that press about as often as the player (``press_band``,
    as a share of the true presses; the closest count when none does):
    flickering costs onsets, holding too long costs frames, and a policy
    that presses five times as often as a player does not play like one.

    Args:
        probs: float ``[F, 22]``, predicted probabilities of consecutive
            frames (``starts`` marks where a new sequence begins).
        truth: bool ``[F, 22]``, the buttons pressed.
        mask: bool ``[F]``, frames that count.
        thresholds: float ``[22]``, the per-frame thresholds, which buttons
            with fewer than ``min_presses`` presses keep.
        starts: bool ``[F]``, first frames of sequences.
        min_presses: presses a button needs to be tuned.
        tolerance: frames an onset may be off.
        press_band: the presses a setting may make, as shares of the true
            ones.

    Returns:
        ``press``, ``release`` (float32 ``[22]``) and ``hold`` (int64
        ``[22]``).
    """
    grid = np.array(
        [
            (on, off, frames)
            for on in np.arange(3, 20) / 20
            for off in np.arange(1, 20) / 20
            if off <= on
            for frames in (1, 2, 3, 4, 6, 8, 12, 16, 24)
        ]
    )
    press = np.asarray(thresholds, np.float32).copy()
    release = press.copy()
    hold = np.ones(len(press), np.int64)
    first = np.ones(len(mask), bool) if starts is None else starts.copy()
    first[0] = True
    for i in range(probs.shape[1]):
        real = truth[:, i] & mask
        real_onsets = real & ~np.concatenate([[False], real[:-1]]) & ~first
        real_onsets |= real & first
        if real_onsets.sum() < min_presses:
            continue
        got = latch_grid(probs[:, i], grid[:, 0], grid[:, 1], grid[:, 2], starts)
        got &= mask[:, None]
        got_onsets = got.copy()
        got_onsets[1:] &= ~got[:-1]
        got_onsets[first] = got[first]
        hits = (got & real[:, None]).sum(0)
        frame_f1 = 2 * hits / np.maximum(got.sum(0) + real.sum(), 1)
        matched_guesses = (got_onsets & _near(real_onsets, tolerance)[:, None]).sum(0)
        matched_truth = (_near(got_onsets, tolerance) & real_onsets[:, None]).sum(0)
        guesses = np.maximum(got_onsets.sum(0), 1)
        precision = matched_guesses / guesses
        recall = matched_truth / real_onsets.sum()
        onset = 2 * precision * recall / np.maximum(precision + recall, 1e-9)
        share = got_onsets.sum(0) / real_onsets.sum()
        allowed = (share >= press_band[0]) & (share <= press_band[1])
        if allowed.any():
            best = int(np.argmax(np.where(allowed, frame_f1 + onset, -1.0)))
        else:
            best = int(np.argmin(np.abs(np.log(np.maximum(share, 1e-6)))))
        press[i], release[i], hold[i] = grid[best]
    return {"press": press, "release": release, "hold": hold}
