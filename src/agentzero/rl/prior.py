"""Frozen ev13-30hz as the behaviour: all of it runs on every other present, as
``agentzero-play`` runs it (committed plans, ``--select bid``; buttons and pushes
drawn; the camera as gyro), its decoded action mapped onto the RL loop's actions,
which only ever hold ZR, ZL, B and A, plus correlated noise, since ev13 freezes on
its own footage and holds ZR.

The noise (:meth:`Driver.action`): pink noise added to the sticks and the camera;
for each button, the rare stretches of its pink noise past ``BUTTON_FLIP`` standard
deviations overrule ev13: pressed one way, released the other, in runs.
"""

import numpy as np
import torch

from agentzero.data.controller import BUTTON_NAMES
from agentzero.idm.actions import decode_probabilities
from agentzero.policy.actions import (
    SAMPLE_TEMPERATURE,
    STICK_SMOOTH,
    FairDraws,
    FairStick,
    StickSampler,
    StickSmoother,
    camera_as_gyro,
    joint_stick,
)
from agentzero.policy.around import RAYS
from agentzero.policy.chunks import direct_probs
from agentzero.policy.commit import Mode
from agentzero.policy.future import load_any_policy, stream_for
from agentzero.policy.model import button_sampler
from agentzero.rl.model import BUTTONS

BID_RHO = 0.97
BID_LAMBDA = 0.5
"""``agentzero-play``'s default commitment."""
FPS = 30.0
BUTTON_FLIP = 0.935
"""A uniform number past this, or under its complement (1.5 standard deviations of
the pink noise), overrules ev13 on that button."""


class Driver:
    def __init__(self, checkpoint, device: str, noise: float, rng: np.random.Generator,
                 view: str = "window", fair: bool = False, shun: float = 0.0, lead: int = 0,
                 sure: float = 1.0, heed: float = 0.0):
        self.view = view  # PixelLive.view
        self.shun, self.heed = shun, heed  # PixelLive's
        # Which frame of its plan it plays now. A plan's first frame is what the next
        # picture shows, and a command sent now shows 6 to 7 presents after the picture
        # it was decided on (one until it is sent, 4 to 5 until the state turns with it,
        # 1 to 2 until a picture shows that): at 0 every plan is played 2.3 frames late
        self.lead = lead
        self.fair = fair  # FairDraws in place of the frame policies' odds
        self.sure = sure  # FairDraws.sure
        self.device = device
        self.noise = noise
        self.rng = rng
        self.model = load_any_policy(checkpoint, device)
        c = self.model
        self.thresholds = c.button_thresholds.cpu().numpy()
        self.bias = c.gyro_bias.cpu().numpy()
        self.coef = c.turn_coef.cpu().numpy()
        self.totals = bool(c.config.totals)
        self.before = getattr(c.config, "pixel_frames", 1) - 1  # frames a look reads before its own
        self.indices = [BUTTON_NAMES.index(name) for name in BUTTONS]
        self.raw: torch.Tensor | None = None
        c.frame_encoder.register_forward_hook(self._keep_tokens)
        self.start()

    def _keep_tokens(self, _module, _input, output) -> None:
        output = output.detach().float()
        # Another checkpoint's encoder may have other sizes: then no tokens for the
        # replay, which a run of plain jobs does without. After them there may be the
        # picture's map (agentzero.policy.around)
        tokens = 33 * 512
        known = output.numel() in (tokens, tokens + RAYS)
        self.raw = output.flatten()[:tokens].view(33, 512) if known else None

    def start(self) -> None:
        """A new job: nothing seen, nothing drawn."""
        self.stream = stream_for(self.model)
        self.stream.mode = Mode(
            "bid", "bid", BID_RHO, BID_LAMBDA, 0, False, 0, blend="all"
        )
        self.buttons = button_sampler(self.model, SAMPLE_TEMPERATURE, self.rng)
        self.smoother = StickSmoother(STICK_SMOOTH, turns=self.fair)
        self.pushes = StickSampler(temperature=SAMPLE_TEMPERATURE, rng=self.rng)
        if self.fair:
            self.pushes = FairStick(self.rng, self.sure)
            self.holds = FairDraws(len(BUTTON_NAMES), self.rng, self.sure)
        self.stream.view = self.view
        self.stream.shun, self.stream.heed = self.shun, self.heed
        self.probs = None
        self.last_index = None

    @torch.no_grad()
    def step(self, frame: torch.Tensor, index: int, before: list[torch.Tensor] | None = None) -> None:
        """A frame (uint8 ``[3, 360, 640]``, its number at 30 a second) through all
        of it, with the :attr:`before` just ``before`` it; the draws go on as the frames go."""
        with torch.autocast("cuda", torch.bfloat16):
            outputs = self.stream.step(frame, index=index, **({"before": before} if before else {}))
        self.probs = direct_probs(outputs, self.lead, self.totals)
        self.gap = 1 if self.last_index is None else max(1, index - self.last_index)
        self.last_index = index
        self._decide()

    def _decide(self) -> None:
        probs = self.probs
        if "turn_px" in probs:
            probs = dict(probs)
            turn_px = probs.pop("turn_px")
        else:
            turn_px = None
        decoded = decode_probabilities(probs, self.thresholds, self.bias, aim="mean", rng=self.rng)
        if turn_px is not None:
            decoded["turn"] = np.asarray(turn_px, np.float32)
        if self.fair:
            pressed = self.holds.step(probs["buttons"], self.gap)
        else:
            pressed = self.buttons.step(probs["buttons"], self.gap)
        decoded["sticks"][:2] = self.pushes.step(joint_stick(probs), self.gap)
        sticks = self.smoother.step(decoded["sticks"])
        gyro, sticks = camera_as_gyro(decoded["turn"], sticks, self.coef, self.bias)
        self.pressed = pressed[self.indices].astype(bool)
        self.sticks = np.asarray(sticks, np.float32)
        self.gyro_deg = np.asarray(gyro, np.float32) - self.bias  # a frame, less the rest

    def plain(self, stick_rest, stick_full, gyro_full_dps) -> tuple[np.ndarray, np.ndarray]:
        """ev13's latest action in the loop's numbers: ``[lx, ly, yaw, pitch, rx]`` in
        [-1, 1] (the camera by the square root, the loop's mapping) and the buttons."""
        lx = (self.sticks[0] - stick_rest[0]) / stick_full
        ly = (self.sticks[1] - stick_rest[1]) / stick_full
        rate = self.gyro_deg * FPS / gyro_full_dps
        root = lambda r: float(np.sign(r) * np.sqrt(min(abs(r), 1.0)))
        cont = np.array((lx, ly, root(rate[2]), root(rate[1]), 0.0), np.float32)
        return np.clip(cont, -1.0, 1.0), self.pressed.copy()

    def action(self, plain, noise_row, uniform) -> tuple[np.ndarray, np.ndarray]:
        """``plain`` with this step's correlated noise."""
        cont, press = plain
        if self.noise <= 0:
            return cont, press
        cont = np.clip(cont + self.noise * noise_row, -1.0, 1.0).astype(np.float32)
        press = np.where(uniform > BUTTON_FLIP, True, np.where(uniform < 1 - BUTTON_FLIP, False, press))
        return cont, press

