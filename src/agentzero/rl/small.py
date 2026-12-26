"""A small actor from zero (``python -m agentzero.rl.small``, queue entry ``rl-small``): no prior, no KL,
its own entropy, no history beyond the state's tracks. It reads the game's tokens, the terrain's and
the PCA'd vision tokens of ``epoch15``'s frozen encoder, as the critics do, and acts at a position's
rate, 10 a second: the critics' action is a position's, and a chunk would need history it does not
have. The camera's rate is ``100 atanh`` of its number, so its noise is in deg/s; its entropy target is set
for about 12 deg/s of gyro, about 30 of camera. Table 8, stages, decomposed critics, the rule's jobs and
everything else as :mod:`agentzero.rl.train3`; ``epoch15`` moves only in the rule's jobs."""

import json
import math
import os
import select
import subprocess
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from agentzero.rl import console as C
from agentzero.rl import obs as O
from agentzero.rl import reward as W
from agentzero.rl import state as S
from agentzero.rl import train2 as T2
from agentzero.rl import train3 as T3
from agentzero.rl import vision as V
from agentzero.rl.driver2 import BUTTONS, CONTINUOUS, Driver2, tensors
from agentzero.rl.policy2 import weapon_expert
from agentzero.rl.replay2 import PLANS, Replay2
from agentzero.rl.sac2 import (
    CriticEncoder,
    Sac2Config,
    combos,
    zone_inputs,
    zone_numbers,
)
from agentzero.rl.sac3 import CHECK_EVERY, GAMMAS, GROUPS, GroupCritic, Sac3, lower
from agentzero.rl.stages import Stages

TEACHER_MODE = "teacher"
TEACHER_PATIENCE_S = 2.0
TEACHER_LEVEL = "-1"
"""The spawn table's level the teacher goes by: the lowest, which our jobs are."""
TEACHER_ROW = 10
"""A line of the teacher's own numbers, every so many of its jobs."""
WIDTH, LAYERS = 160, 3
STICK, CAMERA = (0, 1), (2, 3)
LOG_STD_STICK, LOG_STD_CAMERA = math.log(0.4), math.log(0.12)
LOG_STD_CAMERA_MOST = math.log(0.15)
"""The camera's noise never over 15 deg/s of gyro, about 30 of camera: its entropy alone, with the
critics flat, took it to 100."""
"""Where its noise starts: of the stick's push, and of 100 deg/s of gyro."""
ENTROPY_STICK, ENTROPY_CAMERA, ENTROPY_BUTTON, ENTROPY_Y = 0.4, -0.7, 0.1, 0.05
"""Each number's target in nats: a stick wide, the camera about its start, a button pressed against its
mean about 1 time in 50 (at 0.3, 1 in 12, it jumped and dived about 24 times a job), and Y, which recenters the camera, about 1 in 100."""
ALPHA_LR = 3e-3
"""Faster than the rest: at their rate the buttons all but stopped varying (0.01 nats against 0.3), held
down on a flat critic's say, long before the temperature answered."""
PRESS_BIAS = -2.0
"""A button's logit at the start: rarely down."""
Y_BIAS = -5.0
"""Y's: it recenters the camera, so it starts rarely down, with an entropy target of its own."""
Y = BUTTONS.index("y")
CLONE_NEAR = 15.0
"""Units: cloned only with a live Salmonid this near, so its camera with no target is not."""
CLONE_INK = 0.1
"""Tank: nor its empty ZR."""
CLONED_BUTTONS = ("zr", "zl", "y")
"""Stick, B, A and R stay with RL."""
CLONE_CAMERA = 4.0
"""The camera's squared error against a button's cross entropy: its numbers run about 0.3, against 0.5 of those."""
CLONE_STICK = 2.0
"""The left stick's, a teacher's: its numbers run nearer 1."""
CLONE_BATCH = 64
LIFE_TASKS = ("leave", "heal", "land", "eel", "eel_lead", "escape", "away")
"""A teacher's tasks that keep it alive, which count for more than how often they come."""
LIFE_WEIGHT = 6.0
RARE_MOST = 8.0
"""A task's weight in cloning: one over its share, against an even one, at most this, times the above."""
IN_RING_WEIGHT = 3.0
"""And a position inside a lethal zone, where the jobs end."""
RENEW_WEIGHTS = 2000
EGG_EVENT = 0.25
"""In the job group a position: an egg picked up, lost or delivered, above the walking toward them."""
BOSS_EVENT = 1.0
"""In the shoot group: a boss killed, a launcher, a bomb eaten, a ring painted."""
EVENT_LEAD = 20
"""Positions before such an event that led to it."""
EVENT_WEIGHT = 5.0
START_LEAD = 2
"""Positions before a button goes down or the camera starts to turn."""
START_WEIGHT = 3.0
"""Those count for more than the holding: whether to go on firing is what the frames before show anyway, and
copying that is the copycat."""
TURN_STARTS = 0.2
"""The camera's number, about 20 deg/s of gyro: under it, not turning."""
CAMERA_FULL = 500.0
"""Gyro deg/s, the most asked of it."""


class SmallActor(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = CriticEncoder(WIDTH, LAYERS)
        self.mean = nn.Linear(WIDTH, CONTINUOUS)
        self.log_std = nn.Linear(WIDTH, CONTINUOUS)
        self.press = nn.Linear(WIDTH, len(BUTTONS))
        for part in (self.mean, self.log_std, self.press):
            nn.init.zeros_(part.weight)
            nn.init.zeros_(part.bias)
        self.log_std.bias.data.copy_(torch.tensor((LOG_STD_STICK, LOG_STD_STICK, LOG_STD_CAMERA, LOG_STD_CAMERA)))
        self.press.bias.data.fill_(PRESS_BIAS)
        self.press.bias.data[BUTTONS.index("y")] = Y_BIAS
        most = (0.5, 0.5, LOG_STD_CAMERA_MOST, LOG_STD_CAMERA_MOST)
        self.register_buffer("log_std_most", torch.tensor(most), persistent=False)

    def forward(self, o: dict) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        h = self.encoder(o)
        most = self.log_std_most.to(h.dtype)
        return self.mean(h), torch.minimum(self.log_std(h).clamp_min(-5.0), most), self.press(h)

    def sample(self, o: dict) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """A reparametrized action in the critics' numbers ``[B, 4]``, each number's log chance
        ``[B, 4]``, and each button's chance ``[B, 5]``."""
        mean, log_std, press = self(o)
        u = mean + log_std.exp() * torch.randn_like(mean)
        action = torch.tanh(u)
        log_p = -0.5 * ((u - mean) / log_std.exp()) ** 2 - log_std - 0.5 * math.log(2 * math.pi)
        log_p = log_p - 2 * (math.log(2.0) - u - F.softplus(-2 * u))
        return action, log_p, torch.sigmoid(press)


def bernoulli_entropy(p: torch.Tensor) -> torch.Tensor:
    p = p.clamp(1e-5, 1 - 1e-5)
    return -(p * p.log() + (1 - p) * (1 - p).log())


def starts_ahead(replay) -> np.ndarray:
    """Which of a replay's places have a press or a turn starting within :data:`START_LEAD`."""
    buttons = np.array(replay.columns["buttons"][: replay.size], np.int64) > 0
    turning = np.abs(np.array(replay.columns["continuous"][: replay.size, 2], np.float32)) >= TURN_STARTS
    seen = np.array(replay.columns["seen"][: replay.size], np.int64)
    rising = np.zeros(replay.size, bool)
    rising[1:] = ((buttons[1:] & ~buttons[:-1]).any(1) | (turning[1:] & ~turning[:-1])) & (seen[1:] > 0)
    out = rising.copy()
    for lead in range(1, START_LEAD + 1):
        out[:-lead] |= rising[lead:] & (seen[lead:] >= lead)
    return out


class Cloning:
    """What to copy and how much: a teacher's replay, by task, and a person's, by what only they have. A
    subclass says how a batch of it is copied, ``_copy_at``."""

    clone_batch = CLONE_BATCH

    def set_cloning(self) -> None:
        self.clone_replay = None  # the rule's, set by the loop
        self.clone_start, self.clone_floor, self.clone_decay = 0.0, 0.0, 1.0
        self.clone_from = None  # the actor step it began at
        self.clone_places = None
        self.clone_all = False  # a teacher: every position, stick and every button, by task
        self.clone_weights = None
        self.person_replay = None  # a person's jobs: all positions, by what only they have
        self.person_start, self.person_floor = 0.0, 0.0
        self.person_from = None
        self.person_chances = None
        self.person_lead_share = 0.0
        self.person_left_out = None  # places never copied, for a check on them
        self.clone_at = None
        self.clone_size = 0
        self.task_names: list[str] = []

    def clone_weight(self) -> float:
        """Decaying to a floor, which stays until a row shows the critics have learned aim."""
        if not self.clone_start or self.clone_replay is None:
            return 0.0
        if self.clone_from is None:
            self.clone_from = self.actor_steps
        decayed = self.clone_start * math.exp(-(self.actor_steps - self.clone_from) / self.clone_decay)
        return max(self.clone_floor, decayed)

    def _places_to_clone(self) -> np.ndarray:
        """The rule's positions with a target near and ink: the replay no longer grows."""
        r = self.clone_replay
        if self.clone_all:
            draw = np.arange(r.size)
            return draw[r._good(draw, 1)] if r.size else draw
        if self.clone_places is None:
            kinds = np.array(r.columns["kinds"][: r.size], np.int64)
            distance = np.array(r.columns["salmonids"][: r.size, :, 3], np.float32) * O.UNITS
            target = (kinds != S.KIND_NONE) & (kinds != W.KIND_EEL) & (distance <= CLONE_NEAR)
            ink = np.array(r.columns["players"][: r.size, 0, S.PLAYER_INK], np.float32)
            good = r._good(np.arange(r.size), 1) & target.any(1) & (ink >= CLONE_INK)
            self.clone_places = np.flatnonzero(good)
        return self.clone_places

    def _clone_chances(self, places: np.ndarray) -> np.ndarray:
        """Each position's chance in cloning, made again as the replay grows."""
        r = self.clone_replay
        if (
            self.clone_weights is None
            or len(self.clone_weights) != len(places)
            and r.size >= self.clone_size + RENEW_WEIGHTS
        ):
            tasks = np.array(r.columns["task"][places], np.int64)
            shares = np.bincount(tasks, minlength=256) / max(len(tasks), 1)
            even = 1.0 / max((shares > 0).sum(), 1)
            task_weight = np.minimum(even / np.maximum(shares, 1e-6), RARE_MOST)
            for name in LIFE_TASKS:
                if name in self.task_names:
                    task_weight[self.task_names.index(name)] *= LIFE_WEIGHT
            weights = task_weight[tasks]
            inside = (zone_numbers(zone_inputs(r, places))[..., 0] > 0).any(1).numpy()
            weights = weights * np.where(inside, IN_RING_WEIGHT, 1.0)
            weights = weights * np.where(starts_ahead(r)[places], START_WEIGHT, 1.0)
            self.clone_weights = weights / weights.sum()
            self.clone_at = places
            self.clone_size = r.size
        return self.clone_weights

    def _clone_loss(self, rng) -> tuple[torch.Tensor, dict]:
        """A teacher's camera, stick and buttons, or the rule's camera, ZR, ZL and Y where it has a target
        and ink."""
        places = self._places_to_clone()
        if not len(places):
            return torch.zeros(1, device=self.device).sum(), {}
        if self.clone_all:
            chances = self._clone_chances(places)
            at = np.sort(rng.choice(self.clone_at, self.clone_batch, p=chances))
        else:
            at = np.sort(rng.choice(places, self.clone_batch))
        return self._copy_at(self.clone_replay, at, self.clone_all)

    def person_weight(self) -> float:
        if not self.person_start or self.person_replay is None or self.person_replay.size < 2:
            return 0.0
        if self.person_from is None:
            self.person_from = self.actor_steps
        decayed = self.person_start * math.exp(-(self.actor_steps - self.person_from) / self.clone_decay)
        return max(self.person_floor, decayed)

    def _person_chances(self) -> tuple[np.ndarray, np.ndarray]:
        """A person's positions, more of what only they have: the seconds before an egg picked up or
        delivered, a boss killed or a weak point taken, a bomb thrown; and inside a ring."""
        if self.person_chances is None:
            r = self.person_replay
            places = np.flatnonzero(r._good(np.arange(r.size), 1))
            parts = np.array(r.columns["parts"][: r.size], np.float32)
            buttons = np.array(r.columns["buttons"][: r.size], np.int64)
            seen = np.array(r.columns["seen"][: r.size], np.int64)
            events = np.abs(parts[:, W.GROUP_NAMES.index("job")]) >= EGG_EVENT
            events |= parts[:, W.GROUP_NAMES.index("shoot")] >= BOSS_EVENT
            events |= buttons[:, BUTTONS.index("r")] > 0
            lead = np.zeros(r.size, bool)
            for at in np.flatnonzero(events):
                lead[max(at - min(int(seen[at]), EVENT_LEAD), 0) : at + 1] = True
            inside = (zone_numbers(zone_inputs(r, np.arange(r.size)))[..., 0] > 0).any(1).numpy()
            # A Steelhead in sight: no one has stood where its bomb lands, so where they stand is the lesson
            steelhead = (np.array(r.columns["kinds"][: r.size], np.int64) == W.KIND_STEELHEAD).any(1)
            weights = np.where(lead | steelhead, EVENT_WEIGHT, 1.0) * np.where(inside, IN_RING_WEIGHT, 1.0)
            weights = (weights * np.where(starts_ahead(r), START_WEIGHT, 1.0))[places]
            if self.person_left_out is not None:
                weights[self.person_left_out[places]] = 0.0
            self.person_chances = (places, weights / weights.sum())
            self.person_lead_share = float(lead[places].mean())
        return self.person_chances


class SmallSac(Cloning, Sac3):
    def __init__(self, actor: SmallActor, config: Sac2Config, device: str, stages: Stages):
        self.config, self.device, self.stages = config, device, stages
        self.actor = actor.to(device)
        self.critic = GroupCritic().to(device)
        self.target = GroupCritic().to(device)
        self.target.load_state_dict(self.critic.state_dict())
        self.target.requires_grad_(False)
        self.opt_actor = torch.optim.Adam(self.actor.parameters(), config.lr_new)
        self.opt_critic = torch.optim.Adam(self.critic.parameters(), config.lr_new)
        self.log_alpha = nn.Parameter(torch.full((4,), math.log(0.01), device=device))
        self.opt_alpha = torch.optim.Adam([self.log_alpha], ALPHA_LR)
        self.gammas = torch.from_numpy(GAMMAS).to(device)
        self.combos = combos(device)
        self.indices = None
        self.steps = 0
        self.actor_steps = 0
        self.set_cloning()

    def _combo(self, press: torch.Tensor) -> torch.Tensor:
        c = self.combos
        return torch.exp(
            (press.clamp_min(1e-6).log()[:, None] * c + (1 - press).clamp_min(1e-6).log()[:, None] * (1 - c)).sum(-1)
        )

    def update(self, replay, tok, rng) -> dict:
        c = self.config
        device = self.device
        weights = self._weights()
        at = replay.choose(c.critic_batch, rng, c.n_step)
        parts, following, terminal, steps = replay.n_step_parts(at, c.n_step, GAMMAS)
        o = replay.state(at, device)
        next_o = replay.state(following, device)
        continuous, buttons = replay.action(at, device)
        with torch.no_grad():
            action, _, press = self.actor.sample(next_o)
            q = lower(self.target.values(self.target.encode(next_o), action), weights)  # [B, G, 32]
            v = (q * self._combo(press)[:, None]).sum(-1)
        discount = self.gammas[None] ** torch.from_numpy(steps).to(device)[:, None]
        alive = 1 - torch.from_numpy(terminal).to(device)[:, None]
        target = torch.from_numpy(parts).to(device) + discount * alive * v
        code = (buttons * (2 ** torch.arange(len(BUTTONS), device=device))).sum(-1)
        q = self.critic.values(self.critic.encode(o), continuous)
        taken = q.gather(3, code[:, None, None, None].expand(-1, 2, len(GROUPS), 1))[..., 0]
        by_group = (((taken - target[:, None]) / self.critic.scale[None, None]) ** 2).mean((0, 1))
        loss_q = by_group.sum() * 2
        self.opt_critic.zero_grad(set_to_none=True)
        loss_q.backward()
        grad_q = nn.utils.clip_grad_norm_(self.critic.parameters(), 10.0)
        self.opt_critic.step()
        with torch.no_grad():
            for t, s in zip(self.target.parameters(), self.critic.parameters()):
                t.lerp_(s, c.tau)
        out = {
            "loss_q": float(loss_q.detach()),
            "q": float((taken.detach().mean((0, 1)) * weights).sum()),
            "grad_q": float(grad_q),
            "target": float((target.mean(0) * weights).sum()),
            "stage": float(self.stages.index),
        }
        for name, value in zip(GROUPS, by_group.detach().tolist()):
            out[f"loss_{name}"] = value
        self.steps += 1
        if self.steps >= c.actor_after and self.steps % c.actor_every == 0:
            out |= self.update_actor(replay, tok, rng)
        if self.steps % CHECK_EVERY == 0:
            out |= self.read_aim(replay, tok, rng)
            if self.clone_replay is not None and self.clone_all:
                out |= self.read_clone(rng)
        return out

    def _copy_at(self, replay, at: np.ndarray, everything: bool) -> tuple[torch.Tensor, dict]:
        o = replay.state(at, self.device)
        continuous, buttons = replay.action(at, self.device)
        mean, _, press = self.actor(o)
        camera = F.mse_loss(torch.tanh(mean[:, list(CAMERA)]), continuous[:, list(CAMERA)])
        which = list(range(len(BUTTONS))) if everything else [BUTTONS.index(b) for b in CLONED_BUTTONS]
        pressed = F.binary_cross_entropy_with_logits(press[:, which], buttons[:, which].float())
        total = CLONE_CAMERA * camera + pressed
        out = {"clone_camera": float(camera.detach()), "clone_buttons": float(pressed.detach())}
        if everything:
            stick = F.mse_loss(torch.tanh(mean[:, list(STICK)]), continuous[:, list(STICK)])
            total = total + CLONE_STICK * stick
            out["clone_stick"] = float(stick.detach())
        return total, out

    @torch.no_grad()
    def read_clone(self, rng) -> dict:
        """How well it copies, by the teacher's task: camera and stick errors, a press's agreement."""
        places = self._places_to_clone()
        if not len(places) or not self.task_names:
            return {}
        at = np.sort(rng.choice(places, min(1024, len(places))))
        tasks = np.array(self.clone_replay.columns["task"][at], np.int64)
        continuous, buttons = self.clone_replay.action(at, self.device)
        mean, press = [], []
        for start in range(0, len(at), 256):
            m, _, p = self.actor(self.clone_replay.state(at[start : start + 256], self.device))
            mean.append(m)
            press.append(p)
        mean, press = torch.cat(mean), torch.cat(press)
        camera = ((torch.tanh(mean[:, list(CAMERA)]) - continuous[:, list(CAMERA)]) ** 2).mean(1).cpu().numpy()
        stick = ((torch.tanh(mean[:, list(STICK)]) - continuous[:, list(STICK)]) ** 2).mean(1).cpu().numpy()
        agree = ((press > 0) == (buttons > 0)).float().mean(1).cpu().numpy()
        out = {}
        for i, name in enumerate(self.task_names):
            here = tasks == i
            if here.sum() >= 8:
                out[f"clone_{name}_camera"] = float(camera[here].mean())
                out[f"clone_{name}_stick"] = float(stick[here].mean())
                out[f"clone_{name}_press"] = float(agree[here].mean())
                out[f"clone_{name}_share"] = float(here.mean())
        return out

    def update_actor(self, replay, tok, rng) -> dict:
        c = self.config
        weights = self._weights()
        o = replay.state(replay.choose(c.actor_batch, rng, c.n_step), self.device)
        action, log_p, press = self.actor.sample(o)
        with torch.no_grad():
            h = self.critic.encode(o)
        q = (lower(self.critic.values(h, action), weights) * weights[:, None]).sum(-2)
        value = (q * self._combo(press)).sum(-1)
        entropy = torch.stack(
            [
                -log_p[:, list(STICK)].mean(1),
                -log_p[:, list(CAMERA)].mean(1),
                bernoulli_entropy(press[:, :Y]).mean(1),
                bernoulli_entropy(press[:, Y]),
            ],
            1,
        )
        alpha = self.log_alpha.exp().detach()
        loss = (-value - (alpha * entropy).sum(1)).mean()
        cloned = {}
        weight = self.clone_weight()
        if weight:
            clone, cloned = self._clone_loss(rng)
            loss = loss + weight * clone
            cloned["clone_weight"] = weight
        weight = self.person_weight()
        if weight:
            places, chances = self._person_chances()
            at = np.sort(rng.choice(places, CLONE_BATCH, p=chances))
            clone, theirs = self._copy_at(self.person_replay, at, True)
            loss = loss + weight * clone
            cloned |= {f"person_{k}": v for k, v in theirs.items()} | {"person_weight": weight}
        self.opt_actor.zero_grad(set_to_none=True)
        loss.backward()
        grad = nn.utils.clip_grad_norm_(self.actor.parameters(), 10.0)
        self.opt_actor.step()
        targets = torch.tensor((ENTROPY_STICK, ENTROPY_CAMERA, ENTROPY_BUTTON, ENTROPY_Y), device=self.device)
        loss_alpha = (self.log_alpha * (entropy.detach().mean(0) - targets)).sum()
        self.opt_alpha.zero_grad(set_to_none=True)
        loss_alpha.backward()
        self.opt_alpha.step()
        self.log_alpha.data.clamp_(math.log(1e-5), math.log(10.0))
        self.actor_steps += 1
        means = entropy.detach().mean(0).tolist()
        return {
            "loss_pi": float(loss.detach()),
            "value": float(value.detach().mean()),
            "grad_old": float(grad),
            "entropy_stick": means[0],
            "entropy_camera": means[1],
            "entropy_button": means[2],
            "entropy_y": means[3],
            "alpha_button": float(alpha[2]),
            "chance_y": float(press[:, Y].detach().mean()),
            **cloned,
            "alpha_camera": float(alpha[1]),
        }

    def _view(self, r, places, tok) -> tuple:
        o = r.state(places, self.device)
        mean, _, press = self.actor(o)
        return torch.tanh(mean), self._combo(torch.sigmoid(press)), self.critic.encode(o)

    def state(self) -> dict:
        return {
            "actor": self.actor.state_dict(),
            "critic": self.critic.state_dict(),
            "target": self.target.state_dict(),
            "log_alpha": self.log_alpha.detach().cpu(),
            "opt_actor": self.opt_actor.state_dict(),
            "opt_critic": self.opt_critic.state_dict(),
            "opt_alpha": self.opt_alpha.state_dict(),
            "steps": self.steps,
            "actor_steps": self.actor_steps,
            "clone_from": self.clone_from,
            "person_from": self.person_from,
        }

    def load(self, state: dict) -> None:
        self.actor.load_state_dict(state["actor"])
        self.critic.load_state_dict(state["critic"])
        self.target.load_state_dict(state["target"])
        self.log_alpha.data.copy_(state["log_alpha"].to(self.device))
        if "opt_actor" in state:  # regroup leaves it out: the actor's shape changed
            self.opt_actor.load_state_dict(state["opt_actor"])
        if "opt_critic" in state:  # regroup leaves it out: the critics' shape changed
            self.opt_critic.load_state_dict(state["opt_critic"])
        if "opt_alpha" in state:
            self.opt_alpha.load_state_dict(state["opt_alpha"])
        self.steps, self.actor_steps = state["steps"], state["actor_steps"]
        self.clone_from = state.get("clone_from")
        self.person_from = state.get("person_from")


class SmallDriver(Driver2):
    """``epoch15`` in the rule's jobs, for their stick; the small actor in every other. The frozen
    copy's outputs mean nothing here and go in the replay as zeros."""

    def __init__(self, checkpoint, device, rng, pca):
        super().__init__(checkpoint, device, rng)
        self.policy.frozen = None
        self.pca = pca
        self.actor: SmallActor | None = None
        self.rule = False
        self.plain = False
        self.teacher = False
        self.zeros = {
            "scores": np.zeros(PLANS, np.float32),
            "plans": np.zeros((PLANS, 7, 4), np.float32),
            "buttons": np.zeros((3, len(BUTTONS)), np.float32),
            "pushed": np.zeros(3, np.float32),
        }
        self.held = None

    @torch.no_grad()
    def position(self, frames: torch.Tensor, o: S.Tokens, main: int, index: int) -> dict:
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
            if self.rule:
                window = torch.stack(list(self.windows), 1)
                outputs = self.policy.read(window, newest, tensors(o, self.device), weapon)
                self.outputs = {k: v[:, None] for k, v in self.committer(outputs, index).items()}
        if not self.rule and not self.teacher:
            state = tensors(o, self.device) | {"vision": self.pca.compress(self.raw)[None].float(), "weapon": weapon}
            mean, log_std, press = self.actor(state)
            u = mean if self.plain else mean + log_std.exp() * torch.randn_like(mean)
            p = torch.sigmoid(press)[0]
            down = p > 0.5 if self.plain else torch.rand_like(p) < p
            self.held = (u[0].cpu().numpy(), down.cpu().numpy())
        return self.zeros

    def frame_action(self, j: int) -> tuple[np.ndarray, np.ndarray]:
        if self.rule:
            return super().frame_action(j)
        u, down = self.held
        lx, ly = np.tanh(u[0]), np.tanh(u[1])
        rest = T2.T.STICK_REST[0]
        yaw = float(np.clip(u[2] * 100.0, -CAMERA_FULL, CAMERA_FULL))
        pitch = float(np.clip(u[3] * 100.0, -CAMERA_FULL, CAMERA_FULL))
        return np.array((rest[0] + lx * T2.T.STICK_FULL, rest[1] + ly * T2.T.STICK_FULL, yaw, pitch), np.float32), down


class Teacher:
    """A hand-written bot (``grizzco-bot serve``), a line for each row it is given."""

    def __init__(self, program: Path, grid: Path, header: bytes, further: tuple = ()):
        self.process = subprocess.Popen(
            [str(program), "serve", "--grid", str(grid), *further],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            bufsize=0,
            env={**os.environ, "JOB_DIFFICULTY": TEACHER_LEVEL},
        )
        self.buffer = b""
        self.process.stdin.write(header[:64])

    def new_job(self) -> None:
        """Its mind dropped: a frame of size 0."""
        self.process.stdin.write(b"\0\0")

    def answer(self, raw: bytes) -> dict:
        """The line for a row, as the reader wrote it."""
        self.process.stdin.write(raw)
        out = self.process.stdout.fileno()
        while b"\n" not in self.buffer:
            if not select.select([out], [], [], TEACHER_PATIENCE_S)[0]:
                raise T2.T.Crash(f"the teacher said nothing for {TEACHER_PATIENCE_S} s")
            data = os.read(out, 65536)
            if not data:
                raise T2.T.Crash("the teacher ended")
            self.buffer += data
        line, self.buffer = self.buffer.split(b"\n", 1)
        return json.loads(line)

    def act(self, row) -> C.Action:
        """Its action for a row, without the buttons the policy may not press."""
        return numbers_of(self.answer(row.raw))[2]

    def close(self) -> None:
        self.process.kill()
        self.process.wait()


def numbers_of(line: dict) -> tuple[np.ndarray, np.ndarray, C.Action, list[str]]:
    """A teacher's line: the critics' 4 numbers, the 5 and Y, the action to send, and any button it
    pressed that the policy may not (dropped)."""
    rest = T2.T.STICK_REST[0]
    stick = line.get("left_stick")
    lx, ly = (
        (0.0, 0.0)
        if stick is None
        else ((stick[0] - rest[0]) / T2.T.STICK_FULL, (stick[1] - rest[1]) / T2.T.STICK_FULL)
    )
    gyro = line.get("gyro")
    yaw, pitch = 0.0, 0.0
    if gyro is not None:
        yaw = (gyro[2] - T2.T.GYRO_REST[2]) * T2.GYRO_LSB
        pitch = (gyro[1] - T2.T.GYRO_REST[1]) * T2.GYRO_LSB
    buttons = line.get("buttons") or []
    kept = [b for b in buttons if b in C.BUTTONS_ALLOWED]
    pressed = np.array([b in kept for b in BUTTONS], bool)
    coord = np.array((np.clip(lx, -1, 1), np.clip(ly, -1, 1), np.tanh(yaw / 100.0), np.tanh(pitch / 100.0)), np.float32)
    action = C.Action(
        buttons=kept,
        left_stick=tuple(stick) if stick is not None else (int(rest[0]), int(rest[1])),
        gyro=tuple(gyro) if gyro is not None else tuple(int(v) for v in T2.T.GYRO_REST),
    )
    return coord, pressed, action, [b for b in buttons if b not in C.BUTTONS_ALLOWED]


class TeacherJobs:
    """A loop's jobs played by a teacher (:class:`Teacher`, ``--bot``): every present's row goes to it and its line
    to the game, the positions into a replay of their own."""

    def set_up_teacher(self) -> None:
        self.bot_replay = None
        self.teacher = None
        self.line = None
        self.teacher_jobs = 0
        self.teacher_results: list[dict] = []
        self.dropped: dict[str, int] = {}

    def keep_in(self, mode: str):
        return self.bot_replay if mode == TEACHER_MODE else super().keep_in(mode)

    def look_every(self, mode: str) -> int:
        return 1 if mode == TEACHER_MODE else super().look_every(mode)

    def frame_of(self, mode, row, j):
        if mode != TEACHER_MODE:
            return super().frame_of(mode, row, j)
        self.row_now = row
        self.line = self.teacher.answer(row.raw)
        return None, None

    def position_extra(self) -> dict:
        if self.line is None:
            return {}
        names = self.sac.task_names
        task = str(self.line.get("task"))
        if task not in names and len(names) < 255:
            names.append(task)
            T2.T.write_atomic(self.args.bot_replay / "tasks.json", json.dumps(names))
        return {"task": names.index(task) if task in names else 255}

    def extra_state(self) -> dict:
        return super().extra_state() | {"teacher_jobs": self.teacher_jobs}

    def load_extra(self, state: dict) -> None:
        super().load_extra(state)
        self.teacher_jobs = state.get("teacher_jobs", 0)

    def job_done(self, mode: str, result: dict) -> None:
        super().job_done(mode, result)
        if mode != TEACHER_MODE:
            return
        self.teacher_jobs += 1
        self.bot_replay.save()
        self.teacher_results.append(result)
        if len(self.teacher_results) >= TEACHER_ROW:
            x, self.teacher_results = self.teacher_results, []
            row = {
                "jobs": len(x),
                "teacher_jobs": self.teacher_jobs,
                "clear_rate": sum(r["cleared_wave_1"] for r in x) / len(x),
                "median_alive": float(np.median([r["seconds_alive"] for r in x])),
                "kills": float(np.mean([r["kills"] for r in x])),
                "bosses": float(np.mean([r["boss_kills"] for r in x])),
                "within_10": float(np.mean([r["within_10"] for r in x])),
                "drowned": float(np.mean([r["drowned"] for r in x])),
                "bombs": float(np.mean([r["bombs"] for r in x])),
                "dropped_buttons": self.dropped,
                "positions": self.bot_replay.size,
            }
            with open(self.out / "teacher-rows.jsonl", "a") as file:
                file.write(json.dumps(row) + "\n")
            self.say(f"the teacher's last {len(x)} jobs: {row}")

    def teacher_due(self) -> bool:
        """First ``--bot-first`` of its jobs, then one in ``--bot-every`` while its replay has room."""
        if self.teacher_jobs < self.args.bot_first:
            return True
        every = self.args.bot_every
        room = self.bot_replay.size + T2.T.EPISODE_FRAMES // 6 < self.bot_replay.capacity
        return bool(room and every and self.episodes % every == every - 1)

    def episode(self, mode, log) -> dict:
        self.driver.teacher = mode == TEACHER_MODE
        self.line = None
        if mode == TEACHER_MODE:
            if self.teacher is None:
                further = tuple((self.args.bot_args or "").split())
                self.teacher = Teacher(self.args.bot, self.args.bot_grid, self.env.state.header_bytes, further)
            self.teacher.new_job()
        return super().episode(mode, log)

    def teacher_act(self) -> tuple:
        coord, pressed, action, dropped = numbers_of(self.line)
        for b in dropped:
            self.dropped[b] = self.dropped.get(b, 0) + 1
        return action, coord, pressed


class LoopSmall(TeacherJobs, T3.Loop3):
    def make_driver(self) -> SmallDriver:
        pca = torch.load(self.args.pca, weights_only=True)
        from agentzero.rl.vision import Pca

        return SmallDriver(self.args.prior, self.device, self.rng, Pca(pca, self.device))

    def context(self) -> int:
        return 1

    def make_sac(self, config) -> SmallSac:
        self.set_up()
        self.set_up_teacher()
        actor = SmallActor()
        self.driver.actor = actor.to(self.device)
        count = sum(p.numel() for p in actor.parameters())
        self.say(f"a small actor of {count:,} parameters")
        sac = SmallSac(actor, config, self.device, self.stages)
        sac.clone_start, sac.clone_floor = self.args.clone_start, self.args.clone_floor
        sac.clone_decay = self.args.clone_decay
        return sac

    def shares(self, person, pca) -> list:
        out = super().shares(person, pca)
        self.sac.clone_replay = self.rule_replay
        if person is not None:
            self.sac.person_replay = person
            self.sac.person_start, self.sac.person_floor = self.args.person_start, self.args.person_floor
        if self.args.bot_replay:
            vision = (V.TOKENS, pca["basis"].shape[1])
            self.bot_replay = Replay2(self.args.bot_replay, self.args.bot_capacity, 512, vision, self.context())
            out.append((self.bot_replay, self.args.bot_share))
            self.sac.clone_replay, self.sac.clone_all = self.bot_replay, True
            names = self.args.bot_replay / "tasks.json"
            self.sac.task_names = json.loads(names.read_text()) if names.exists() else []
        return out

    def best_state(self) -> dict:
        return self.sac.actor.state_dict()

    def job_mode(self) -> str:
        if self.args.bot:
            return TEACHER_MODE if self.teacher_due() else "train"
        if self.args.rule_every and self.rule_jobs < self.args.seed_jobs:
            return T3.RULE_MODE
        return super().job_mode()

    def episode(self, mode, log) -> dict:
        self.driver.rule = mode == T3.RULE_MODE
        self.driver.plain = mode in ("eval", "plain")
        return super().episode(mode, log)

    def act(self, mode, plain, pressed, noise, uniform):
        """Its own entropy is all its noise; the rule's jobs keep theirs; the teacher has none."""
        if mode == TEACHER_MODE:
            return self.teacher_act()
        return super().act(mode if mode == T3.RULE_MODE else "plain", plain, pressed, noise, uniform)

    def warm_up(self) -> None:
        self.driver.rule = True
        super().warm_up()
        self.driver.rule = False


def main() -> None:
    parser = T3.make_parser()
    parser.add_argument("--seed-jobs", type=int, default=30, help="the rule's jobs before any of the actor's")
    parser.add_argument("--bot", type=Path, help="a teacher: grizzco-bot, its serve")
    parser.add_argument("--bot-grid", type=Path, help="its map of the stage")
    parser.add_argument("--bot-args", help="further arguments of its serve")
    parser.add_argument("--bot-replay", type=Path, help="its positions, a folder of their own")
    parser.add_argument("--bot-capacity", type=int, default=150_000)
    parser.add_argument("--bot-share", type=float, default=0.4)
    parser.add_argument("--bot-first", type=int, default=30, help="its jobs before any of the actor's")
    parser.add_argument("--bot-every", type=int, default=3, help="then one job in this many is its")
    parser.add_argument(
        "--person-start", type=float, default=0.0, help="a person's jobs, in cloning: its weight at first"
    )
    parser.add_argument("--person-floor", type=float, default=0.0, help="and where it stays")
    parser.add_argument("--clone-start", type=float, default=0.0, help="the rule's near a target: its weight at first")
    parser.add_argument("--clone-floor", type=float, default=0.0, help="and where it stays")
    parser.add_argument("--clone-decay", type=float, default=20000.0, help="actor updates to fall by e")
    parser.set_defaults(rule_share=0.5, learn_after=500)
    T2.run_main(parser, LoopSmall, extra_paths=("rule_replay", "terrain", "bot", "bot_grid", "bot_replay"))


if __name__ == "__main__":
    main()
