"""The learner for ev13's own weights. New critics read the state's tokens and the vision
tokens; the actor's objective is the exact expectation of Q over the 8 plans, the stick
pushed or not and the button combinations, from frames 0 to 2 of the chunk, less ``beta``
times KL to the frozen copy, held at a target of 1 nat."""

import copy
import math
from dataclasses import dataclass

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from agentzero.policy.chunks import STICK_RANGE
from agentzero.policy.events import split_direct
from agentzero.rl import obs as O
from agentzero.rl import state as S
from agentzero.rl.driver2 import BUTTONS, COMBOS, CONTINUOUS, PLAN_FRAMES
from agentzero.rl.policy2 import ZONE_NAMES, ZONE_NUMBERS, StatePolicy, zone_inputs, zone_numbers
from agentzero.rl.replay2 import CONTEXT

CAMERA_PX = 10.0
"""A plan's camera motion in the KL's units."""
PLAN_SIGMA = 0.2
"""The squared distance's scale, on sticks in -1..1 and the camera over CAMERA_PX."""


def combos(device) -> torch.Tensor:
    return torch.tensor(
        [[(c >> i) & 1 for i in range(len(BUTTONS))] for c in range(COMBOS)],
        dtype=torch.float32,
        device=device,
    )


@dataclass
class Sac2Config:
    gamma: float = 0.9925  # 10 a second, the horizon of 13 s as before
    n_step: int = 5
    lr_old: float = 1e-4
    lr_new: float = 3e-4
    tau: float = 0.005
    critic_batch: int = 128
    actor_batch: int = 32
    actor_after: int = 3000
    actor_every: int = 2
    kl_target: float = 1.0
    beta_low: float = 0.05
    beta_high: float = 5.0
    beta_start: float = 1.0


class CriticEncoder(nn.Module):
    """State and vision tokens to a vector, as the first loop's critics."""

    def __init__(self, width: int = 128, layers: int = 2, heads: int = 4, vision: int = 64):
        super().__init__()
        self.player = nn.Linear(S.PLAYER_DIM, width)
        self.motion = nn.Embedding(O.MOTIONS, width)
        self.weapon = nn.Embedding(16, width)
        self.salmonid = nn.Linear(S.SALMONID_DIM, width)
        self.kind = nn.Embedding(O.KINDS, width)
        self.egg = nn.Linear(S.EGG_DIM, width)
        self.salmonid_extra = nn.Linear(S.SALMONID_EXTRA, width)
        self.behaviour = nn.Embedding(S.BEHAVIOURS, width)
        self.attack_numbers = nn.Linear(S.ATTACK_DIM, width)
        self.attack_kind = nn.Embedding(S.ATTACK_KINDS, width)
        self.attack_state = nn.Embedding(S.ATTACK_STATES, width)
        self.terrain = nn.Linear(int(np.prod(S.TERRAIN_SHAPE)), width)
        self.zones = nn.Linear(len(ZONE_NAMES) * ZONE_NUMBERS, width)
        nn.init.zeros_(self.zones.bias)
        nn.init.zeros_(self.terrain.bias)
        parts = (self.salmonid_extra, self.behaviour, self.attack_numbers, self.attack_kind, self.attack_state)
        for part in (*parts, self.terrain, self.zones):
            nn.init.zeros_(part.weight)
        nn.init.zeros_(self.salmonid_extra.bias)
        nn.init.zeros_(self.attack_numbers.bias)
        self.vision_norm = nn.LayerNorm(vision)
        self.vision = nn.Linear(vision, width)
        self.vision_place = nn.Parameter(torch.randn(33, width) * 0.02)
        self.cls = nn.Parameter(torch.randn(1, 1, width) * 0.02)
        layer = nn.TransformerEncoderLayer(
            width, heads, 2 * width, dropout=0.0, activation="gelu", batch_first=True, norm_first=True
        )
        self.blocks = nn.TransformerEncoder(layer, layers, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(width)

    def forward(self, o: dict) -> torch.Tensor:
        b = len(o["players"])
        tokens = torch.cat(
            [
                self.cls.expand(b, -1, -1),
                self.player(o["players"]) + self.motion(o["motions"]) + self.weapon(o["weapon"] + 1)[:, None],
                self.salmonid(o["salmonids"])
                + self.kind(o["kinds"])
                + self.salmonid_extra(o["salmonid_extra"])
                + self.behaviour(o["behaviours"]),
                self.egg(o["eggs"]),
                self.attack_numbers(o["attacks"])
                + self.attack_kind(o["attack_kinds"])
                + self.attack_state(o["attack_states"]),
                self.terrain(o["terrain"].flatten(1))[:, None],
                self.zones(zone_numbers(o).flatten(1))[:, None],
                self.vision(self.vision_norm(o["vision"])) + self.vision_place,
            ],
            1,
        )
        device = o["players"].device
        masks = torch.cat(
            [
                torch.zeros(b, 1, dtype=torch.bool, device=device),
                o["player_mask"] < 0.5,
                o["kinds"] == S.KIND_NONE,
                o["egg_mask"] < 0.5,
                o["attack_mask"] < 0.5,
                torch.zeros(b, 35, dtype=torch.bool, device=device),
            ],
            1,
        )
        return self.norm(self.blocks(tokens, src_key_padding_mask=masks)[:, 0])


class Critic2(nn.Module):
    """Two values for each combination of buttons; the state read once, then any
    number of continuous actions cheaply."""

    def __init__(self, width: int = 128):
        super().__init__()
        self.a, self.b = CriticEncoder(width), CriticEncoder(width)
        make = lambda: nn.Sequential(nn.Linear(width + CONTINUOUS, width), nn.GELU(), nn.Linear(width, COMBOS))
        self.head_a, self.head_b = make(), make()

    def encode(self, o: dict) -> tuple[torch.Tensor, torch.Tensor]:
        return self.a(o), self.b(o)

    def values(self, h, action: torch.Tensor) -> torch.Tensor:
        """``action`` ``[B, ..., 4]`` -> ``[B, ..., 2, 32]``."""
        shape = action.shape[1:-1]
        expand = lambda x: x.view(len(x), *([1] * len(shape)), -1).expand(-1, *shape, -1)
        a = self.head_a(torch.cat([expand(h[0]), action], -1))
        b = self.head_b(torch.cat([expand(h[1]), action], -1))
        return torch.stack([a, b], -2)


def camera_coord(rate_dps: torch.Tensor) -> torch.Tensor:
    """The critic's camera number, from deg/s of gyro."""
    return torch.tanh(rate_dps / 100.0)


class Sac2:
    def __init__(self, policy: StatePolicy, config: Sac2Config, device: str):
        self.policy = policy
        self.config = config
        self.device = device
        base = policy.base
        self.stick_range = 1500.0
        coef = base.turn_coef
        self.yaw_per_px = 1.0 / float(coef[0])
        self.pitch_per_px = 1.0 / float(coef[2])
        self.critic = Critic2().to(device)
        self.target = copy.deepcopy(self.critic).requires_grad_(False)
        self.log_beta = nn.Parameter(torch.tensor(math.log(config.beta_start), device=device))
        old, new = policy.trainable()
        self.opt_actor = torch.optim.Adam([{"params": old, "lr": config.lr_old}, {"params": new, "lr": config.lr_new}])
        self.opt_critic = torch.optim.Adam(self.critic.parameters(), config.lr_new)
        self.opt_beta = torch.optim.Adam([self.log_beta], config.lr_new)
        self.combos = combos(device)
        self.indices = None
        self.steps = 0
        self.actor_steps = 0

    def distribution(self, outputs: dict) -> dict:
        """From a batch's outputs: the plans' probabilities ``[B, 8]``, each plan's action
        over frames 0 to 2, pushed and not ``[B, 8, 2, 4]``, the chance of a push ``[B]``
        and each combination's ``[B, 32]``."""
        pi = torch.softmax(outputs["scores"].float(), -1)
        plans = outputs["plans"].float()[:, :, :3].mean(2)  # [B, 8, 4]
        parts = split_direct(outputs["direct"].float()[:, :3], totals=True, plans=True)
        pushed = torch.sigmoid(parts["pushed"][..., 0]).mean(1)
        press = torch.sigmoid(parts["buttons"][..., self.indices]).mean(1)
        stick = (plans[..., :2] * STICK_RANGE / self.stick_range).clamp(-1, 1)
        yaw = camera_coord(plans[..., 2] * self.yaw_per_px * 30.0)
        pitch = camera_coord(plans[..., 3] * self.pitch_per_px * 30.0)
        camera = torch.stack([yaw, pitch], -1)
        on = torch.cat([stick, camera], -1)
        off = torch.cat([torch.zeros_like(stick), camera], -1)
        action = torch.stack([off, on], 2)
        c = self.combos
        combo = torch.exp(
            (
                torch.log(press.clamp_min(1e-6))[:, None] * c
                + torch.log((1 - press).clamp_min(1e-6))[:, None] * (1 - c)
            ).sum(-1)
        )
        return {"pi": pi, "action": action, "pushed": pushed, "combo": combo}

    def expected(self, q: torch.Tensor, d: dict) -> torch.Tensor:
        """The exact expectation of values ``[B, 8, 2, 32]`` over the distribution."""
        over_buttons = (q * d["combo"][:, None, None]).sum(-1)
        push = torch.stack([1 - d["pushed"], d["pushed"]], -1)[:, None]
        return ((over_buttons * push).sum(-1) * d["pi"]).sum(-1)

    def kl(self, outputs: dict, frozen: dict) -> dict:
        """KL to the frozen copy: categorical on plan scores, Bernoulli on buttons and
        push, squared distance on the plans' vectors at the kept frames."""
        log_pi = F.log_softmax(outputs["scores"].float(), -1)
        log_q = F.log_softmax(frozen["scores"], -1)
        plan_kl = (log_pi.exp() * (log_pi - log_q)).sum(-1)
        parts = split_direct(outputs["direct"].float()[:, :3], totals=True, plans=True)

        def bernoulli(p, q):
            p, q = p.clamp(1e-5, 1 - 1e-5), q.clamp(1e-5, 1 - 1e-5)
            return p * (p.log() - q.log()) + (1 - p) * ((1 - p).log() - (1 - q).log())

        press = torch.sigmoid(parts["buttons"][..., self.indices])
        button_kl = bernoulli(press, frozen["ev13_buttons"]).mean(1).sum(-1)
        push_kl = bernoulli(torch.sigmoid(parts["pushed"][..., 0]), frozen["pushed"]).mean(1)
        plans = outputs["plans"].float()[:, :, list(PLAN_FRAMES)]
        delta = plans - frozen["plans"]
        scale = delta.new_tensor((1.0, 1.0, CAMERA_PX, CAMERA_PX))
        square = ((delta / scale) ** 2).sum(-1).mean(-1)  # a plan's mean over frames
        distance = (log_pi.exp().detach() * square).sum(-1) / (2 * PLAN_SIGMA**2)
        total = plan_kl + button_kl + push_kl + distance
        return {"total": total, "plan": plan_kl, "button": button_kl, "push": push_kl, "distance": distance}

    def update(self, replay, tok, rng) -> dict:
        """One critic's update, and every ``actor_every`` one of the actor."""
        c = self.config
        device = self.device
        at = replay.choose(c.critic_batch, rng, c.n_step)
        reward, following, terminal, discount = replay.n_step(at, c.n_step, c.gamma)
        o = replay.state(at, device)
        next_o = replay.state(following, device)
        continuous, buttons = replay.action(at, device)
        with torch.no_grad(), torch.autocast("cuda", torch.bfloat16):
            windows = replay.windows(following, device)
            newest = tok(next_o["vision"])
            read = self.policy.read(windows, newest, next_o, next_o["weapon"])
            d = self.distribution(read)
            kl = self.kl(read, replay.frozen(following, device))["total"]
            h = self.target.encode(next_o)
            q = self.target.values(h, d["action"]).float().min(-2).values
            v = self.expected(q, d) - self.log_beta.exp() * kl
        target = (
            torch.from_numpy(reward).to(device)
            + torch.from_numpy(discount).to(device) * (1 - torch.from_numpy(terminal).to(device)) * v.float()
        )
        code = (buttons * (2 ** torch.arange(len(BUTTONS), device=device))).sum(-1)
        h = self.critic.encode(o)
        q = self.critic.values(h, continuous)  # [B, 2, 32]
        taken = q.gather(2, code[:, None, None].expand(-1, 2, 1))[..., 0]
        loss_q = F.mse_loss(taken[:, 0], target) + F.mse_loss(taken[:, 1], target)
        self.opt_critic.zero_grad(set_to_none=True)
        loss_q.backward()
        grad_q = nn.utils.clip_grad_norm_(self.critic.parameters(), 10.0)
        self.opt_critic.step()
        with torch.no_grad():
            for t, s in zip(self.target.parameters(), self.critic.parameters()):
                t.lerp_(s, c.tau)
        out = {
            "loss_q": float(loss_q.detach()),
            "q": float(taken.detach().mean()),
            "grad_q": float(grad_q),
            "target": float(target.mean()),
        }
        self.steps += 1
        if self.steps >= c.actor_after and self.steps % c.actor_every == 0:
            out |= self.update_actor(replay, tok, rng)
        return out

    def update_actor(self, replay, tok, rng) -> dict:
        """One step of the actor; ``replay`` :class:`~agentzero.rl.person.Mixed`."""
        c = self.config
        device = self.device
        at = replay.choose(c.actor_batch, rng, c.n_step)
        o = replay.state(at, device)
        with torch.autocast("cuda", torch.bfloat16):
            read = self.policy.read(replay.windows(at, device), tok(o["vision"]), o, o["weapon"], again=True)
            d = self.distribution(read)
            kl = self.kl(read, replay.frozen(at, device))
            with torch.no_grad():
                h = self.critic.encode(o)
            q = self.critic.values(h, d["action"]).float().min(-2).values
            value = self.expected(q, d)
            beta = self.log_beta.exp().detach()
            loss = (beta * kl["total"] - value).mean()
        self.opt_actor.zero_grad(set_to_none=True)
        loss.backward()
        old, _ = self.policy.trainable()
        grad = nn.utils.clip_grad_norm_(old, 10.0)
        self.opt_actor.step()
        loss_beta = self.log_beta * (c.kl_target - kl["total"].detach().mean())
        self.opt_beta.zero_grad(set_to_none=True)
        loss_beta.backward()
        self.opt_beta.step()
        self.log_beta.data.clamp_(math.log(c.beta_low), math.log(c.beta_high))
        self.actor_steps += 1
        return {
            "loss_pi": float(loss.detach()),
            "kl": float(kl["total"].detach().mean()),
            "kl_plan": float(kl["plan"].detach().mean()),
            "kl_button": float(kl["button"].detach().mean()),
            "kl_push": float(kl["push"].detach().mean()),
            "kl_distance": float(kl["distance"].detach().mean()),
            "beta": float(beta),
            "value": float(value.detach().mean()),
            "grad_old": float(grad),
            "state_gate": float(self.policy.state_gates.detach().abs().mean()),
        }

    def state(self) -> dict:
        return {
            "policy": self.policy.state_for_save(),
            "critic": self.critic.state_dict(),
            "target": self.target.state_dict(),
            "log_beta": self.log_beta.detach().cpu(),
            "opt_actor": self.opt_actor.state_dict(),
            "opt_critic": self.opt_critic.state_dict(),
            "opt_beta": self.opt_beta.state_dict(),
            "steps": self.steps,
            "actor_steps": self.actor_steps,
        }

    def load(self, state: dict) -> None:
        # A save from before a part was added: that part stays as it starts, and the
        # optimizers start again, whose state no longer fits
        wanted = {n for n, p in self.policy.named_parameters() if p.requires_grad}
        missing_policy = wanted - set(state["policy"])
        self.policy.load_state_dict(state["policy"], strict=False)
        missing_critic = self.critic.load_state_dict(state["critic"], strict=False).missing_keys
        self.target.load_state_dict(state["target"], strict=False)
        self.log_beta.data.copy_(state["log_beta"].to(self.device))
        if not missing_policy:
            self.opt_actor.load_state_dict(state["opt_actor"])
        if not missing_critic:
            self.opt_critic.load_state_dict(state["opt_critic"])
        self.opt_beta.load_state_dict(state["opt_beta"])
        self.steps = state["steps"]
        self.actor_steps = state["actor_steps"]
