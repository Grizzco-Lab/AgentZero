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
where the player pressed 29, B 160 times against 20), and a draw per frame
flickers more still. So a press is a held state, which the bot plays in
one of two ways:

- **Sampled** (:class:`ButtonSampler`, the default): each button is a
  two-state process driven by its probability. Released, it is pressed at
  a frame with a probability (its hazard) that grows with the button's
  probability; held, it is let go with one that grows as the probability
  falls, after a minimum hold. A probability just under the threshold
  presses soon, a low one seldom, and neither never; the hazards' scales
  (:data:`SAMPLE_ODDS`) make the presses as frequent and as long as the
  player's.
- **Latched** (:class:`ButtonLatch`): a button is pressed when its
  probability rises above its press threshold and stays pressed until it
  falls below its release threshold, and for at least its minimum hold;
  :func:`tune_latch` picks the three per button on held-out play. Live, a
  probability that stays just under its threshold never presses, so a
  policy unsure of itself there never starts anything.

**The left stick.** Each of its axes is its own categorical over bins, and
taking each axis's most likely bin welds the stick to rest wherever the
policy spreads a push over directions: each axis's rest bin is then its
most likely one although rest as a whole is not (the player's controller
rests in the bins :data:`~agentzero.idm.actions.STICK_REST_BINS`, so the push mass is one less
the product of those two bins' probabilities). Open loop on the player's
held-out jobs (advbs, true context) the push mass passes one half at 93%
of the frames, and at 16% of those both axes' most likely bins are rest;
the argmax rests the stick at 21% of the frames (the player 15%) and
flickers, 48 pushes a minute where the player makes 21, a third of them
1 or 2 frames long. On the bot's live run of 30 September 20:51, which
never walked (replayed offline through the same checkpoint on the frames
it saw: the argmax's bins are the live ones at 98.5% of the frames), the
push mass passed one half at 15% of the frames and both axes rested at
96% of those, but mostly the policy expected rest itself (a mean push
mass of 0.29 against 0.89 on the held-out jobs). So the stick's pushes are
drawn (:class:`StickSampler`): pushed or not is a held state driven by
the push mass, as a press is by its button's probability, calibrated to
push as often and as long as the player (:data:`STICK_ODDS`); a push's
direction is drawn when it starts and kept while the policy backs it,
its length likewise. Open loop on the held-out jobs (four checkpoints) the
draws push 84 to 86% of the frames (the player 85%, the argmax 77 to 78%),
23 times a minute for 64 to 67 frames on average (the player 21 for 72;
the argmax 47 to 51 for 27 to 29), 1% of them 1 or 2 frames long (the
player 1%, the argmax 31 to 33%), and the pushed frames agree with the
player's at 85 to 86% (the argmax 82 to 83%); their direction agrees less
with the player's than each frame's most likely bins (cosine 0.60 to 0.61
against 0.67 to 0.68 while both push, r 0.45 against 0.53 to 0.54), and
they time pushes' starts and stops less well (F1 within 4 frames 0.17 to
0.19 and 0.16 to 0.17; the argmax, which starts twice as many, 0.22 to
0.24 and 0.25 to 0.28). On the live run above they would have pushed 7% of
the frames (4 to 10%, 16 draws, in pushes of 7 frames), the argmax 0.6%;
on the next one (20:55) 53%, the argmax 50%.

A causal moving average of the stick's vector (:class:`StickSmoother`,
:data:`STICK_SMOOTH`) then smooths what is left: each frame's most likely
bins jump between directions where the model is torn between them (open
loop on the player's held-out sessions the stick reversed, turning by more
than 90 degrees from one frame to the next while pushed, 0.84 times a
second, live in real waves 1.23, the player 0.03), which the average takes
to none, live runs' sent sticks too, with the same agreement with the
player's stick.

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
from scipy.special import expit, logit

from agentzero.data.controller import BUTTON_NAMES
from agentzero.idm.actions import (
    STICK,
    STICK_BINS,
    STICK_CENTER,
    STICK_LENGTHS,
    STICK_REST_BINS,
    stick_class_grid,
    stick_rest,
)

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


def joint_stick(probs: dict[str, np.ndarray]) -> np.ndarray:
    """float ``[..., STICK_BINS, STICK_BINS]``: the probability of each pair
    of the left stick's bins (lx, ly), from
    :func:`~agentzero.idm.actions.probabilities`: a joint head's classes
    (``stick_joint``) on the pairs they decode into
    (:func:`~agentzero.idm.actions.stick_class_grid`), else the product of
    the two axes' heads, independent as they are trained."""
    if "stick_joint" in probs:
        return np.einsum("...c,cxy->...xy", probs["stick_joint"], stick_class_grid())
    sticks = np.asarray(probs["sticks"])
    return sticks[..., 0, :, None] * sticks[..., 1, None, :]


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
    from rest (see the module docs), frame by frame as live play needs it:
    ``smooth = weight * stick + (1 - weight) * smooth``. A stick at rest
    (:func:`~agentzero.idm.actions.stick_rest`, the rest bins' centres) rests at once and the
    average starts again from there, as a player lets go; the average of
    sticks within the 12-bit range stays in it. ``weight`` 0 (or 1) leaves
    the stick as it is. ``turns``: the average says only which way, the stick
    how far: one pushed all the way (:class:`FairStick`) stays so, where the
    average of two ways is a shorter one (for 0.37 of the time a policy's push
    was under 0.9 of the whole, the rules' never, and it walked that much slower).
    """

    def __init__(self, weight: float = STICK_SMOOTH, turns: bool = False):
        self.weight, self.turns = float(weight), turns
        self.rest = stick_rest()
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
        vector = sticks[:2].astype(np.float64) - self.rest
        if np.abs(vector).max() < 0.5:
            self.reset()
            return sticks
        self.vector = self.weight * vector + (1 - self.weight) * self.vector
        out, length = self.vector, np.hypot(*self.vector)
        if self.turns and length > 1:
            out = out * (np.hypot(*vector) / length)
        sticks[:2] = out + self.rest
        return sticks


SAMPLE_TEMPERATURE = 1.0
"""The default temperature of :class:`ButtonSampler`, at which
:data:`SAMPLE_ODDS` were calibrated: the odds of pressing follow the
probability's odds as they are, as the player's own presses do. Fitted to
when the player starts a press in their held-out jobs given f12-yes's
probabilities, the odds of a press rise with the probability's odds to the
power 0.94 for A and 1.16 for Y, which the policy foresees, and 0.45 to
0.69 for R, ZL, ZR and B, which it copies once on screen. At 0.5 the draws
time the foreseen presses better offline (onset F1 within 4 frames, the
mean of four checkpoints: A 0.57 against 0.48, Y 0.58 against 0.50, ZR the
same), but replayed on the bot's live runs they start fewer presses where
the probabilities are low than even the latch does (ZR 7.5 a minute
against 9.9; at 1, 11.7, and 3.5 to 17 in the runs where the latch pressed
nothing at all)."""

SAMPLE_MIN_HOLD = 2
"""Fewest frames a sampled press lasts (67 ms): 1% of the player's presses
are shorter (the studio's limits hold each at least 40 ms)."""

SAMPLE_ODDS = {
    "y": (0.0652, 1.43),
    "b": (0.0314, 0.0667),
    "a": (0.0846, 0.358),
    "r": (0.0248, 0.0674),
    "zr": (0.047, 0.0976),
    "down": (0.0201, 1.31),
    "zl": (0.0406, 0.0751),
}
"""Each button's odds of being pressed, and of being let go, in a frame
where its probability equals its press threshold (:class:`ButtonSampler`),
at :data:`SAMPLE_TEMPERATURE`, for the buttons the player's held-out jobs
press at least :data:`MIN_PRESSES` times. Calibrated there (the three jobs
of 2026-09-27, 20 minutes of play the game follows), open loop on each
policy's probabilities read with the true context, so that the draws press
each button as often (presses a minute) and hold it as long (mean frames)
as the player: per checkpoint with its own thresholds (16 of the f12-yes
family's, Y and down on 4 with every button's probabilities), then the
median, around which the checkpoints scatter by a factor of 1.1 to 1.3.
Calibrated on two of the jobs, the third is pressed as often and held as
long too. The press odds are the player's own: fitted directly to when the
player starts a press given f12-yes's probabilities, 0.079 for A, 0.045
for ZR, 0.041 for ZL, 0.031 for B, 0.016 for R and 0.056 for Y."""

SAMPLE_ODDS_OTHER = (0.001, 0.3)
"""The odds of the buttons :data:`SAMPLE_ODDS` leaves out, which the
player's held-out jobs press fewer than :data:`MIN_PRESSES` times (the
special, X, L, plus, the d-pad but down, ...): seldom pressed even at their
threshold, and let go like a tap. There, the 15 of them together are drawn
0.3 times a minute (the player: 0.6; the latch 3.7 to 4.5, the special 2.7
times a minute at its threshold of 0.05, against the player's 0.3)."""


def sample_odds() -> tuple[np.ndarray, np.ndarray]:
    """:data:`SAMPLE_ODDS` as float ``[22]`` press and release odds in the
    order of :data:`~agentzero.data.controller.BUTTON_NAMES`."""
    odds = np.array([SAMPLE_ODDS.get(name, SAMPLE_ODDS_OTHER) for name in BUTTON_NAMES])
    return odds[:, 0], odds[:, 1]


class ButtonSampler:
    """Buttons drawn from per-frame probabilities, each a held state (see
    the module docs), frame by frame as live play needs them.

    A released button is pressed at a frame with probability ``h_on``; a
    held one, once held for ``min_hold`` frames, is let go with probability
    ``h_off``. Both follow the button's probability ``p`` through its odds
    against its press threshold ``t``::

        odds(h_on)  = press   * (odds(p) / odds(t)) ** (1 / temperature)
        odds(h_off) = release * (odds(t) / odds(p)) ** (1 / temperature)

    so ``press`` and ``release`` are the odds of pressing and of letting go
    in a frame where ``p`` sits at the threshold, a probability twice as
    likely (in odds) doubles the odds of pressing and halves those of
    letting go, and the thresholds carry each checkpoint's own scale. A
    sustained probability presses sooner the higher it is, however low, and
    a held button is let go sooner the lower it falls; a press still lasts
    as long as a draw keeps it. A lower ``temperature`` makes both steeper:
    towards 0 this is the latch (pressed above the threshold at once,
    released below it); a higher one presses more often where the
    probability is low. ``press`` and ``release`` were calibrated at
    :data:`SAMPLE_TEMPERATURE` (:data:`SAMPLE_ODDS`).
    """

    def __init__(
        self,
        thresholds: np.ndarray,
        press: np.ndarray,
        release: np.ndarray,
        temperature: float = SAMPLE_TEMPERATURE,
        min_hold: int = SAMPLE_MIN_HOLD,
        rng: np.random.Generator | None = None,
    ):
        """
        Args:
            thresholds: float ``[n]``, each button's press threshold.
            press: float ``[n]``, odds of pressing in a frame at the
                threshold.
            release: float ``[n]``, odds of letting go in a frame at the
                threshold.
            temperature: above 0; see above.
            min_hold: fewest frames a press lasts.
            rng: the draws' generator (seeded for repeatable play).
        """
        if temperature <= 0:
            raise ValueError("the temperature must be above 0")
        self.center = logit(np.clip(np.asarray(thresholds, np.float64), 1e-6, 1 - 1e-6))
        self.press = np.log(np.asarray(press, np.float64))
        self.release = np.log(np.asarray(release, np.float64))
        self.temperature = float(temperature)
        self.min_hold = int(min_hold)
        self.rng = np.random.default_rng() if rng is None else rng
        self.reset()

    def reset(self) -> None:
        """Everything released, as at the start of play."""
        self.pressed = np.zeros(len(self.center), bool)
        self.held = np.zeros(len(self.center), np.int64)

    def hazards(self, probs: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """float ``[n]`` each: the probabilities of pressing (released) and
        of letting go (held) in a frame, given the frame's probabilities
        ``[n]``."""
        p = np.clip(np.asarray(probs, np.float64), 1e-6, 1 - 1e-6)
        z = (logit(p) - self.center) / self.temperature
        return expit(self.press + z), expit(self.release - z)

    def step(self, probs: np.ndarray, frames: int = 1) -> np.ndarray:
        """bool ``[n]``: the buttons pressed at this frame, given its
        probabilities ``[n]``; ``frames``, the frames since the last step
        (more than 1 when a live source skipped some), over which the
        hazards add up."""
        on, off = self.hazards(probs)
        if frames > 1:
            on, off = 1 - (1 - on) ** frames, 1 - (1 - off) ** frames
        draw = self.rng.random(len(self.center))
        start = ~self.pressed & (draw < on)
        # A held button stayed held through the skipped frames
        held = self.held + frames - 1
        let_go = self.pressed & (held >= self.min_hold) & (draw < off)
        self.pressed = (self.pressed & ~let_go) | start
        self.held = np.where(start, 1, np.where(self.pressed, held + 1, 0))
        return self.pressed.copy()


STICK_THRESHOLD = 0.5
"""The push mass (``1 - P(rest)``) at which :data:`STICK_ODDS` hold: the
stick's counterpart of a button's press threshold."""

STICK_ODDS = {1.0: (0.022, 0.34), 3.0: (0.032, 0.048)}
"""The odds of starting a push, and of letting the stick go, in a frame
where the push mass equals :data:`STICK_THRESHOLD` (:class:`StickSampler`),
at each temperature they were calibrated at (:func:`stick_odds` between
them). Calibrated as :data:`SAMPLE_ODDS` were: on the player's three
held-out jobs of 2026-09-27 (20 minutes the game follows; a frame pushed
when its pair of bins is not :data:`~agentzero.idm.actions.STICK_REST_BINS`), open loop on each
policy's probabilities read with the true context (the product of its two
axes'), so that the draws start pushes as often (21.0 a minute) and hold
them as long (71.6 frames on average) as the player: per checkpoint (advbs,
f12-yes and their second seeds; at 1, press 0.018 to 0.032 and release
0.28 to 0.34), then the median. Fitted on two of the jobs, the third is
pushed 17 to 26 times a minute against the player's 19 to 24 there.

At 1 the odds of a start or a stop follow the push mass's odds as they
are; the player's own, fitted directly to when they start and stop pushing
given advbs's push mass, rise with its odds only to the power 0.34 (start)
and 0.27 (stop): the push mass foretells their pushes loosely. At 3 the
draws follow it as loosely: offline they push as often and as long but
time it worse (onset F1 within 4 frames 0.13 against 0.17 to 0.19 at 1,
the pushed frames agreeing with the player's at 81% against 85 to 86%),
and where the push mass is low they push more (on the bot's live run of
30 September 20:51, 31% of the frames instead of 7%)."""


def stick_odds(temperature: float = SAMPLE_TEMPERATURE) -> tuple[float, float]:
    """The press and release odds of :class:`StickSampler` at
    ``temperature``: :data:`STICK_ODDS`'s, log-linear in the temperature's
    log between the temperatures calibrated, the nearest one's outside
    them."""
    known = sorted(STICK_ODDS)
    where = np.log(np.clip(temperature, known[0], known[-1]))
    logs = np.log([STICK_ODDS[t] for t in known])
    press, release = (np.interp(where, np.log(known), logs[:, k]) for k in range(2))
    return float(np.exp(press)), float(np.exp(release))


STICK_MIN_HOLD = 4
"""Fewest frames a drawn push lasts (133 ms): 2% of the player's pushes are
shorter, a third of the per-axis argmax's."""

STICK_SWITCH = 0.03
"""``s`` of :class:`StickSampler`'s switch: the per-frame odds that a push's
direction is drawn again while its cone holds as much of the push mass as
any other direction's, multiplied by how many times more the best one
holds. Open loop on the player's held-out jobs, 0.03 keeps the stick
reversing (by more than 90 degrees from one pushed frame to the next) 0.06
to 0.08 times a second (four checkpoints), the player's 0.07, with its
direction within 45 degrees of theirs at 67 to 68% of the frames both push
(advbs: 0.01 gave 0.04 a second and 67%, 0.08 gave 0.11 and 68%)."""

STICK_CONE = np.pi / 3
"""Half the width of the cone around a push's direction (60 degrees) whose
mass backs it and sets its direction and length: wider than 45 degrees
follows the player's turns a little better (advbs: the cosine to their
direction 0.615 against 0.604)."""

STICK_SECTORS = 16
"""Directions a push's is drawn among: sectors of 22.5 degrees, each
holding the push mass of the pairs of bins pointing into it."""

STICK_AIM = 0.25
"""The temperature of a push's direction draw: the sectors' masses to the
power ``1 / aim``, so towards 0 the most likely direction, at 1 as the
policy gives them; 0.25 to 1 change the agreement with the player's
direction by 0.01 at most (the push mass's direction is uncertain itself:
its most likely sector's cosine to the player's is 0.62, the per-axis
argmax's 0.68)."""


FAIR_FRAMES = 10.0
"""Frames :class:`FairDraws` takes to change its mind where a chance is even
(a third of a second)."""


class FairDraws:
    """Held states that hold as often as their chances say: a state let go is
    taken up in a frame with ``p / d``, a held one let go with ``(1 - p) /
    d``, so that at a steady chance ``p`` it is held ``p`` of the frames,
    for ``d / (1 - p)`` of them on end. ``d`` is :data:`FAIR_FRAMES` at an
    even chance and falls to 1 as the chance nears 0 or 1: what is sure is
    done at once.

    :class:`ButtonSampler`'s odds follow the chance twice, in taking up and
    in letting go, and were set on policies whose chances near a push are 0.9
    and more. A plan policy's are the chances themselves (a cross-entropy's),
    and those draws took a push of 0.5 for 11% of the frames, 0.7 for 32%
    and 0.8 for 51%: ev13 stood in the emulator's real waves for 71% of the
    time.

    A chance of 0.7 so takes 0.4 seconds to be taken up. Whom the rules of
    :mod:`agentzero.rl.drill` taught to fire has the reticle on an enemy for less:
    what is likelier than ``sure`` is done at once and kept up (1: only what is
    certain)."""

    def __init__(
        self, count: int, rng: np.random.Generator | None = None, sure: float = 1.0
    ):
        self.rng = np.random.default_rng() if rng is None else rng
        self.held = np.zeros(count, bool)
        self.sure = sure

    def reset(self) -> None:
        """Everything let go, as at the start of play."""
        self.held[:] = False

    def step(self, probs: np.ndarray, frames: int = 1) -> np.ndarray:
        """bool ``[n]``: what is held at this frame, given its chances
        ``[n]``; ``frames`` as :meth:`ButtonSampler.step`'s."""
        p = np.clip(np.asarray(probs, np.float64), 0.0, 1.0)
        d = np.maximum(4 * p * (1 - p) * FAIR_FRAMES, 1.0)
        other = np.where(self.held, 1 - p, p)
        change = 1 - (1 - other / d) ** frames
        change = np.where(other >= self.sure, 1.0, change)
        change = np.where(1 - other >= self.sure, 0.0, change)
        self.held = self.held ^ (self.rng.random(len(p)) < change)
        return self.held.copy()


class FairStick:
    """The left stick of a plan policy, frame by frame: pushed as often as its
    chance says (:class:`FairDraws`), all the way along its plan
    (:func:`pushed_along`). A plan's own length is the mean of the futures
    it stands for, some of them at rest, and too short to walk by."""

    def __init__(self, rng: np.random.Generator | None = None, sure: float = 1.0):
        self.held = FairDraws(1, rng, sure)

    def reset(self) -> None:
        """At rest, as at the start of play."""
        self.held.reset()

    def step(self, joint: np.ndarray, frames: int = 1) -> np.ndarray:
        """float ``[2]``: the left stick (lx, ly raw) at this frame, given its
        pairs' probabilities as :meth:`StickSampler.step`'s."""
        pushed = 1 - joint[STICK_REST_BINS[0], STICK_REST_BINS[1]]
        if self.held.step([pushed], frames)[0]:
            return pushed_along(joint)
        return stick_rest().astype(np.float64)


def pushed_along(joint: np.ndarray) -> np.ndarray:
    """float ``[2]``: the left stick (lx, ly raw) pushed all the way where the
    joint stick's mass off rest (:func:`joint_stick`) points on the whole;
    rest where it has none."""
    rest, centers = stick_rest(), STICK.centers().astype(np.float64)
    mass = np.array(joint, np.float64)
    mass[STICK_REST_BINS[0], STICK_REST_BINS[1]] = 0
    way = np.array(
        (mass.sum(1) @ (centers - rest[0]), mass.sum(0) @ (centers - rest[1]))
    )
    length = np.hypot(*way)
    if length < 1e-9:
        return rest.astype(np.float64)
    return rest + way / length * STICK_LENGTHS[-1]


class StickSampler:
    """The left stick drawn from its bins' probabilities, frame by frame as
    live play needs it (see the module docs): whether it is pushed as a
    held state, as a button's press is drawn (:class:`ButtonSampler`), and
    where to as a direction drawn when a push starts and kept while the
    policy backs it.

    Each frame, ``joint`` ``[STICK_BINS, STICK_BINS]`` gives the probability
    of each pair of bins (lx, ly) (:func:`joint_stick`). Its push mass, ``1
    - joint[STICK_REST_BINS]``, drives the held state: released, a push
    starts with a hazard whose odds follow the push mass's odds against
    ``threshold``, scaled by ``press``; pushed, it is let go with the
    inverse, scaled by ``release``, after ``min_hold`` frames. While pushed,
    the stick's direction and length come from the push mass alone (each
    pair of bins a vector from rest, :func:`~agentzero.idm.actions.stick_rest`): at a push's start
    one of :data:`STICK_SECTORS` directions is drawn from their masses at
    temperature ``aim`` and a quantile ``u`` at random; each frame after,
    the direction is the mass's circular mean within :data:`STICK_CONE` of
    it and the length the ``u`` quantile of that cone's lengths, so a
    policy that keeps its push keeps the stick where it was, and one that
    turns it turns the stick with it. With odds ``s * best / m`` a frame,
    for the cone's share ``m`` of the push mass, the largest share ``best``
    of any sector's cone and ``switch`` ``s``, the direction is drawn
    again: seldom while the policy backs it as much as any other, within a
    few frames once another direction holds several times its mass.
    """

    def __init__(
        self,
        threshold: float = STICK_THRESHOLD,
        press: float | None = None,
        release: float | None = None,
        temperature: float = SAMPLE_TEMPERATURE,
        min_hold: int = STICK_MIN_HOLD,
        switch: float = STICK_SWITCH,
        aim: float = STICK_AIM,
        rng: np.random.Generator | None = None,
    ):
        """
        Args:
            threshold: the push mass at which ``press`` and ``release`` hold.
            press: odds of starting a push in a frame at the threshold
                (None: :func:`stick_odds`' at ``temperature``).
            release: odds of letting go in a frame at the threshold (None:
                :func:`stick_odds`').
            temperature: above 0, as :class:`ButtonSampler`'s.
            min_hold: fewest frames a push lasts.
            switch: ``s`` above: 0 keeps a push's direction while its cone
                holds any mass, larger draws it again sooner.
            aim: above 0, the direction draws' temperature.
            rng: the draws' generator (seeded for repeatable play).
        """
        if aim <= 0:
            raise ValueError("the direction's temperature must be above 0")
        self.rng = np.random.default_rng() if rng is None else rng
        calibrated = stick_odds(temperature)
        press = calibrated[0] if press is None else press
        release = calibrated[1] if release is None else release
        self.held = ButtonSampler(
            [threshold], [press], [release], temperature, min_hold, self.rng
        )
        self.switch = float(switch)
        self.aim = float(aim)
        self.rest = stick_rest()
        centers = STICK.centers().astype(np.float64)
        x = np.repeat(centers - self.rest[0], STICK_BINS)
        y = np.tile(centers - self.rest[1], STICK_BINS)
        self.angle = np.arctan2(y, x)
        """Each pair of bins' direction from rest, ``[STICK_BINS ** 2]``
        (row-major: lx, then ly)."""
        self.length = np.hypot(x, y)
        """Each pair's distance from rest, raw."""
        width = 2 * np.pi / STICK_SECTORS
        self.sector = np.rint(self.angle / width).astype(int) % STICK_SECTORS
        self.rest_index = STICK_REST_BINS[0] * STICK_BINS + STICK_REST_BINS[1]
        self.cones = np.stack([self.cone(k * width) for k in range(STICK_SECTORS)])
        """float ``[STICK_SECTORS, STICK_BINS ** 2]``: the pairs within the
        cone of each sector's direction."""
        self.reset()

    def reset(self) -> None:
        """At rest, as at the start of play."""
        self.held.reset()
        self.direction: float | None = None
        self.quantile = 0.5
        self.extent = 0.0

    def draw_direction(self, push: np.ndarray) -> float:
        """A direction (radians) drawn among the sectors from the push mass
        ``[STICK_BINS ** 2]`` (summing to 1), at temperature ``aim``."""
        mass = np.bincount(self.sector, push, STICK_SECTORS)
        logs = np.log(np.maximum(mass, 1e-30)) / self.aim
        odds = np.where(mass > 0, np.exp(logs - logs.max()), 0.0)
        k = draw_index(odds / odds.sum(), self.rng)
        return k * 2 * np.pi / STICK_SECTORS

    def cone(self, direction: float | None = None) -> np.ndarray:
        """bool ``[STICK_BINS ** 2]``: the pairs within :data:`STICK_CONE` of
        ``direction`` (radians; the push's by default), the rest pair
        never."""
        direction = self.direction if direction is None else direction
        inside = np.cos(self.angle - direction) >= np.cos(STICK_CONE) - 1e-9
        inside[self.rest_index] = False
        return inside

    def step(self, joint: np.ndarray, frames: int = 1) -> np.ndarray:
        """float ``[2]``: the left stick (lx, ly raw) at this frame, given its
        pairs' probabilities ``[STICK_BINS, STICK_BINS]``; ``frames``, the
        frames since the last step (more than 1 when a live source skipped
        some), over which the hazards add up."""
        push = np.array(joint, np.float64).reshape(-1)
        push[self.rest_index] = 0.0
        mass = push.sum()
        if not self.held.step(np.array([mass]), frames)[0]:
            self.direction = None
            return self.rest.astype(np.float32)
        if mass <= 0:  # held for its minimum, nothing left to read
            if self.direction is None:
                return self.rest.astype(np.float32)
        else:
            push /= mass
            if self.direction is None:  # a push starts
                self.direction = self.draw_direction(push)
                self.quantile = float(self.rng.random())
            else:
                backing = push[self.cone()].sum()
                best = (self.cones @ push).max()
                odds = self.switch * best / max(backing, 1e-12)
                if self.rng.random() < 1 - (1 + odds) ** -frames:
                    self.direction = self.draw_direction(push)
            inside = self.cone()
            weights = push[inside]
            if weights.sum() > 0:
                angles = self.angle[inside]
                self.direction = float(
                    np.arctan2(
                        (weights * np.sin(angles)).sum(),
                        (weights * np.cos(angles)).sum(),
                    )
                )
                order = np.argsort(self.length[inside])
                cumulative = np.cumsum(weights[order]) / weights.sum()
                k = min(np.searchsorted(cumulative, self.quantile), len(order) - 1)
                self.extent = float(self.length[inside][order][k])
        vector = self.extent * np.array(
            [np.cos(self.direction), np.sin(self.direction)]
        )
        return np.clip(self.rest + vector, 0, STICK_MAX).astype(np.float32)


def draw_index(probs: np.ndarray, rng: np.random.Generator) -> int:
    """An index drawn from probabilities ``[n]`` that sum to 1."""
    return int(min(np.searchsorted(np.cumsum(probs), rng.random()), len(probs) - 1))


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
