"""The policy on the live game: a position every third 30 Hz frame, 10 a game second,
one encoding with its 3 consecutive frames, and frames 0, 1, 2 of the committed plan's
chunk sent as they come, decoded as ``agentzero-play`` decodes them."""

from collections import deque

import numpy as np
import torch

from agentzero.data.controller import BUTTON_NAMES
from agentzero.idm.actions import decode_probabilities
from agentzero.policy.actions import (
    SAMPLE_TEMPERATURE,
    STICK_SMOOTH,
    StickSampler,
    StickSmoother,
    camera_as_gyro,
    joint_stick,
)
from agentzero.policy.chunks import direct_probs
from agentzero.policy.commit import Committer, Mode
from agentzero.policy.events import split_direct
from agentzero.policy.model import button_sampler
from agentzero.rl import state as S
from agentzero.rl import vision as V
from agentzero.rl.policy2 import StatePolicy, weapon_expert

BUTTONS = ("zr", "zl", "b", "a", "r", "y")
CONTINUOUS = 4  # left stick x, y, yaw, pitch
COMBOS = 2 ** len(BUTTONS)
BID_RHO = 0.97
BID_LAMBDA = 0.5
FPS = 30.0
FRAMES_PER_POSITION = 3
PLAN_FRAMES = (0, 1, 2, 5, 11, 23, 47)
"""A plan's frames the frozen copy's outputs keep in the replay."""
BUTTON_FLIP = 0.935
"""As ever: a uniform number past this, or under its complement (1.5 standard deviations
of the pink noise), overrules the policy on that button."""


def tensors(o: S.Tokens, device: str) -> dict:
    return {
        "players": torch.from_numpy(o.players)[None].to(device),
        "motions": torch.from_numpy(o.motions)[None].to(device),
        "player_mask": torch.from_numpy(o.player_mask)[None].to(device),
        "salmonids": torch.from_numpy(o.salmonids)[None].to(device),
        "kinds": torch.from_numpy(o.kinds)[None].to(device),
        "eggs": torch.from_numpy(o.eggs)[None].to(device),
        "egg_mask": torch.from_numpy(o.egg_mask)[None].to(device),
        "attacks": torch.from_numpy(o.attacks)[None].to(device),
        "attack_mask": torch.from_numpy(o.attack_mask)[None].to(device),
        "attack_kinds": torch.from_numpy(o.attack_kinds)[None].to(device),
        "attack_states": torch.from_numpy(o.attack_states)[None].to(device),
        "salmonid_extra": torch.from_numpy(o.salmonid_extra)[None].to(device),
        "behaviours": torch.from_numpy(o.behaviours)[None].to(device),
        "terrain": torch.from_numpy(o.terrain)[None].to(device),
    }


def frozen_summary(outputs: dict, indices: list[int]) -> dict:
    """What the replay keeps of the frozen copy's outputs ``[1, ...]``."""
    parts = split_direct(outputs["direct"][0].float(), totals=True, plans=True)
    return {
        "scores": outputs["scores"][0].float().cpu().numpy(),
        "plans": outputs["plans"][0, :, list(PLAN_FRAMES)].float().cpu().numpy(),
        "buttons": torch.sigmoid(parts["buttons"][:3][:, indices]).float().cpu().numpy(),
        "pushed": torch.sigmoid(parts["pushed"][:3, 0]).float().cpu().numpy(),
    }


def filled_window(tokens, length: int) -> torch.Tensor:
    """The job's positions so far ``[1, length, width]``, its first standing in for those before the job: as
    the replay reads a place, so that a job's first 8 s are learned and played alike."""
    tokens = list(tokens)
    return torch.stack([tokens[0]] * (length - len(tokens)) + tokens, 1)


class Driver2:
    def __init__(self, checkpoint, device: str, rng: np.random.Generator):
        self.device = device
        self.rng = rng
        self.policy = StatePolicy(checkpoint, device)
        base = self.policy.base
        self.config = base.config
        self.indices = [BUTTON_NAMES.index(b) for b in BUTTONS]
        self.thresholds = base.button_thresholds.cpu().numpy()
        self.bias = base.gyro_bias.cpu().numpy()
        self.coef = base.turn_coef.cpu().numpy()
        self.totals = bool(self.config.totals)
        self.start()

    def start(self) -> None:
        """A new job."""
        self.committer = Committer(Mode("bid", "bid", BID_RHO, BID_LAMBDA, 0, False, 0, blend="all"))
        self.buttons = button_sampler(self.policy.base, SAMPLE_TEMPERATURE, self.rng)
        self.smoother = StickSmoother(STICK_SMOOTH)
        self.pushes = StickSampler(temperature=SAMPLE_TEMPERATURE, rng=self.rng)
        self.windows: deque = deque(maxlen=self.config.context)
        self.outputs = None
        self.raw: torch.Tensor | None = None
        self.token: torch.Tensor | None = None

    @torch.no_grad()
    def position(self, frames: torch.Tensor, o: S.Tokens, main: int, index: int) -> dict:
        """A position: uint8 ``[3, 3, H, W]`` oldest first, the state, the weapon's id,
        the newest frame's number at 30 a second. The frozen copy's outputs come back,
        for the replay; the policy's chunk stays for :meth:`frame_action`."""
        base = self.policy.base
        weapon = torch.tensor([weapon_expert(base, main)], device=self.device)
        with torch.autocast("cuda", torch.bfloat16):
            x = V.tokens_of(base.frame_encoder(frames[None]))
            self.raw = x.detach().float().view(33, 512)
            x = x.unflatten(-1, (-1, self.config.d_model))
            token, newest = x[:, 0], x[:, 1:]
            fused = base.fuse(token[:, None], {})[:, 0]
            self.token = fused.detach().float()[0]
            self.windows.append(fused)
            window = filled_window(self.windows, self.config.context)
            outputs = self.policy.read(window, newest, tensors(o, self.device), weapon)
            frozen = self.policy.frozen_read(window, newest, tensors(o, self.device), weapon)
        self.outputs = {k: v[:, None] for k, v in self.committer(outputs, index).items()}
        return frozen_summary(frozen, self.indices)

    def frame_action(self, j: int) -> tuple[np.ndarray, np.ndarray]:
        """Frame ``j`` of the chunk, drawn on: ``[lx, ly, yaw, pitch]`` raw offsets over
        the stick's full and gyro deg/s, and the 5 buttons."""
        probs = direct_probs(self.outputs, j, self.totals)
        turn_px = probs.pop("turn_px")
        decoded = decode_probabilities(probs, self.thresholds, self.bias, aim="mean", rng=self.rng)
        decoded["turn"] = np.asarray(turn_px, np.float32)
        pressed = self.buttons.step(probs["buttons"], 1)
        decoded["sticks"][:2] = self.pushes.step(joint_stick(probs), 1)
        sticks = self.smoother.step(decoded["sticks"])
        gyro, sticks = camera_as_gyro(decoded["turn"], sticks, self.coef, self.bias)
        deg = (np.asarray(gyro, np.float32) - self.bias) * FPS
        return np.array((sticks[0], sticks[1], deg[2], deg[1]), np.float32), pressed[self.indices].astype(bool)
