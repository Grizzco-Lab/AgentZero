"""The decomposed critic (van Seijen's Hybrid Reward Architecture on :class:`Sac2`'s actor): one set of
outputs per reward group, each learned from its own part in its own units and at its own horizon, and
summed with the stage's weights for the policy. Its aim term by formula is behind a flag."""

import math

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from agentzero.rl import obs as O
from agentzero.rl import reward as W
from agentzero.rl import state as S
from agentzero.rl.driver2 import BUTTONS, COMBOS, CONTINUOUS
from agentzero.rl.policy2 import StatePolicy
from agentzero.rl.sac2 import CriticEncoder, Sac2, Sac2Config, camera_coord
from agentzero.rl.stages import Stages

GROUPS = W.GROUP_NAMES
GAMMAS = np.array([0.9, 0.95, 0.9925, 0.95, 0.9925, 0.95, 0.9925, 0.9925, 0.95, 0.95, 0.9], np.float32)
"""Each group's discount at 10 a second, in :data:`GROUPS`' order: the short-lived parts short."""
SCALES = np.array([0.064, 0.20, 0.30, 0.05, 0.30, 0.05, 0.08, 0.50, 0.06, 0.25, 0.05], np.float32)
"""Each group's outputs in units of about its 5-step return's standard deviation on rl-v2's replay,
so that the aim has as much of the loss as a death; a guess for the eggs, unseen there, and for being
alive, whose return hardly varies and whose value is what grows. Danger .25 from table 14: its +3 now and
then, 0.1 to 0.7% of the steps, over the .10 it had."""
CHECK_EVERY = 2000
"""Updates between the critic's reading of aiming, which goes in the metrics."""
YAW_ACTUAL_DEG = 2.5 * 0.1
"""The camera's degrees in a position per gyro deg/s."""
PITCH_ACTUAL_DEG = 0.45 * 0.1


class GroupCritic(nn.Module):
    """Two critics, each ``[..., G, 32]`` values for each combination of buttons; the state read
    once, then any number of continuous actions cheaply."""

    def __init__(self, width: int = 128):
        super().__init__()
        self.a, self.b = CriticEncoder(width), CriticEncoder(width)
        make = lambda: nn.Sequential(
            nn.Linear(width + CONTINUOUS, width), nn.GELU(), nn.Linear(width, len(GROUPS) * COMBOS)
        )
        self.head_a, self.head_b = make(), make()
        self.register_buffer("scale", torch.from_numpy(SCALES))

    def encode(self, o: dict) -> tuple[torch.Tensor, torch.Tensor]:
        return self.a(o), self.b(o)

    def values(self, h, action: torch.Tensor) -> torch.Tensor:
        """``action`` ``[B, ..., 4]`` -> ``[B, ..., 2, G, 32]``, in the reward's units."""
        shape = action.shape[1:-1]
        expand = lambda x: x.view(len(x), *([1] * len(shape)), -1).expand(-1, *shape, -1)
        a = self.head_a(torch.cat([expand(h[0]), action], -1))
        b = self.head_b(torch.cat([expand(h[1]), action], -1))
        q = torch.stack([a, b], -2).unflatten(-1, (len(GROUPS), COMBOS))
        return q * self.scale[:, None]


def lower(q: torch.Tensor, weights: torch.Tensor) -> torch.Tensor:
    """``[..., 2, G, 32]`` -> ``[..., G, 32]``: each combination's groups from the critic whose
    weighted sum is the lower."""
    total = (q * weights[:, None]).sum(-2)
    pick = total.argmin(-2)
    index = pick[..., None, None, :].expand(*q.shape[:-3], 1, q.shape[-2], q.shape[-1])
    return torch.gather(q, -3, index).squeeze(-3)


def aim_by_formula(o: dict, action: torch.Tensor) -> torch.Tensor:
    """The aim reward a camera action earns on the nearest Salmonid, known from its place:
    ``action`` ``[B, ..., 4]`` -> ``[B, ...]``. Off by default: the user's call."""
    s = o["salmonids"][:, 0]
    real = (o["kinds"][:, 0] != S.KIND_NONE) & (s[:, 3] * O.UNITS <= W.TABLE.aim_range)
    bearing = torch.atan2(s[:, 0], -s[:, 2])
    elevation = torch.atan2(s[:, 1], torch.hypot(s[:, 0], s[:, 2]))
    shape = (len(s), *([1] * (action.dim() - 2)))
    yaw = torch.atanh(action[..., 2].clamp(-0.999, 0.999)) * 100.0
    pitch = torch.atanh(action[..., 3].clamp(-0.999, 0.999)) * 100.0
    b, e = bearing.view(shape), elevation.view(shape)
    after_b = b + torch.deg2rad(yaw * YAW_ACTUAL_DEG)
    after_e = e - torch.deg2rad(pitch * PITCH_ACTUAL_DEG)
    closed = torch.sqrt(b**2 + e**2 + 1e-6) - torch.sqrt(after_b**2 + after_e**2 + 1e-6)
    closed = closed.clamp(-W.TABLE.aim_cap, W.TABLE.aim_cap)
    return W.TABLE.aim_per_radian * closed * real.float().view(shape)


class Sac3(Sac2):
    def __init__(self, policy: StatePolicy, config: Sac2Config, device: str, stages: Stages, aim_formula: bool = False):
        super().__init__(policy, config, device)
        self.critic = GroupCritic().to(device)
        self.target = GroupCritic().to(device)
        self.target.load_state_dict(self.critic.state_dict())
        self.target.requires_grad_(False)
        self.opt_critic = torch.optim.Adam(self.critic.parameters(), config.lr_new)
        self.stages = stages
        self.gammas = torch.from_numpy(GAMMAS).to(device)
        self.aim_formula = aim_formula
        self.actor_on = True

    def _weights(self) -> torch.Tensor:
        return torch.from_numpy(self.stages.weights(self.steps)).to(self.device)

    def update(self, replay, tok, rng) -> dict:
        """One critic's update per group, and every ``actor_every`` one of the actor."""
        c = self.config
        device = self.device
        weights = self._weights()
        at = replay.choose(c.critic_batch, rng, c.n_step)
        parts, following, terminal, steps = replay.n_step_parts(at, c.n_step, GAMMAS)
        o = replay.state(at, device)
        next_o = replay.state(following, device)
        continuous, buttons = replay.action(at, device)
        with torch.no_grad(), torch.autocast("cuda", torch.bfloat16):
            read = self.policy.read(replay.windows(following, device), tok(next_o["vision"]), next_o, next_o["weapon"])
            d = self.distribution(read)
            q = lower(self.target.values(self.target.encode(next_o), d["action"]).float(), weights)
            over = (q * d["combo"][:, None, None, None]).sum(-1)  # [B, 8, 2, G]
            push = torch.stack([1 - d["pushed"], d["pushed"]], -1)[:, None, :, None]
            v = ((over * push).sum(2) * d["pi"][..., None]).sum(1)  # [B, G]
        discount = self.gammas[None] ** torch.from_numpy(steps).to(device)[:, None]
        alive = 1 - torch.from_numpy(terminal).to(device)[:, None]
        target = torch.from_numpy(parts).to(device) + discount * alive * v.float()
        code = (buttons * (2 ** torch.arange(len(BUTTONS), device=device))).sum(-1)
        q = self.critic.values(self.critic.encode(o), continuous)  # [B, 2, G, 32]
        taken = q.gather(3, code[:, None, None, None].expand(-1, 2, len(GROUPS), 1))[..., 0]
        scale = self.critic.scale[None, None]
        by_group = (((taken - target[:, None]) / scale) ** 2).mean((0, 1))
        loss_q = by_group.sum() * 2  # both critics', as the undecomposed one's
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
        if self.actor_on and self.steps >= c.actor_after and self.steps % c.actor_every == 0:
            out |= self.update_actor(replay, tok, rng)
        if self.steps % CHECK_EVERY == 0:
            out |= self.read_aim(replay, tok, rng)
        return out

    def update_actor(self, replay, tok, rng) -> dict:
        c = self.config
        device = self.device
        weights = self._weights()
        at = replay.choose(c.actor_batch, rng, c.n_step)
        o = replay.state(at, device)
        with torch.autocast("cuda", torch.bfloat16):
            read = self.policy.read(replay.windows(at, device), tok(o["vision"]), o, o["weapon"], again=True)
            d = self.distribution(read)
            frozen = replay.frozen(at, device)
            kl = self.kl(read, frozen)
            known = (frozen["scores"] != 0).any(-1).float()  # a replay without them has zeros
            with torch.no_grad():
                h = self.critic.encode(o)
            if self.aim_formula:
                without = weights.clone()
                without[GROUPS.index("aim")] = 0.0
                q = lower(self.critic.values(h, d["action"]).float(), without)
                value = self.expected((q * without[:, None]).sum(-2), d)
                by_plan = aim_by_formula(o, d["action"][:, :, 1]).float()
                value = value + weights[GROUPS.index("aim")] * (by_plan * d["pi"]).sum(1)
            else:
                q = lower(self.critic.values(h, d["action"]).float(), weights)
                value = self.expected((q * weights[:, None]).sum(-2), d)
            beta = self.log_beta.exp().detach()
            loss = (beta * kl["total"] * known - value).mean()
            extra, more = self.actor_extra(tok, rng)
            loss = loss + extra
        self.opt_actor.zero_grad(set_to_none=True)
        loss.backward()
        old, _ = self.policy.trainable()
        grad = nn.utils.clip_grad_norm_(old, 10.0)
        self.opt_actor.step()
        on_known = lambda v: (v.detach() * known).sum() / known.sum().clamp_min(1.0)
        loss_beta = self.log_beta * (c.kl_target - on_known(kl["total"]))
        self.opt_beta.zero_grad(set_to_none=True)
        loss_beta.backward()
        self.opt_beta.step()
        self.log_beta.data.clamp_(math.log(c.beta_low), math.log(c.beta_high))
        self.actor_steps += 1
        return {
            "loss_pi": float(loss.detach()),
            "kl": float(on_known(kl["total"])),
            "kl_plan": float(on_known(kl["plan"])),
            "kl_button": float(on_known(kl["button"])),
            "kl_push": float(on_known(kl["push"])),
            "kl_distance": float(on_known(kl["distance"])),
            "beta": float(beta),
            "value": float(value.detach().mean()),
            "grad_old": float(grad),
            "state_gate": float(self.policy.state_gates.detach().abs().mean()),
            **more,
        }

    def actor_extra(self, tok, rng) -> tuple:
        """A further term of the actor's loss, and what to log of it: none here."""
        return 0.0, {}

    def _view(self, r, places, tok) -> tuple:
        """The actor's mean action ``[B, 4]`` and its chance of each combination at these places,
        and the critic's reading of them."""
        o = r.state(places, self.device)
        with torch.autocast("cuda", torch.bfloat16):
            d = self.distribution(self.policy.read(r.windows(places, self.device), tok(o["vision"]), o, o["weapon"]))
            h = self.critic.encode(o)
        d = {k: v.float() for k, v in d.items()}
        push = torch.stack([1 - d["pushed"], d["pushed"]], -1)[:, None, :, None]
        return ((d["action"] * push).sum(2) * d["pi"][..., None]).sum(1), d["combo"], h

    @torch.no_grad()
    def read_aim(self, replay, tok, rng) -> dict:
        """The critic on aiming now, on a sample of the replays: Q with the camera turned toward a
        lesser Salmonid within 10 units against away at 30 deg/s, the aim's part alone, and ZR on
        against off with it within 10 degrees."""
        weights = self._weights()
        off, on = [], []
        for r in replay.replays:
            if r.size < 2 * r.context:
                continue
            draw = np.sort(rng.integers(0, r.size, 4000))
            draw = draw[r._good(draw, 1)]
            columns = np.array(r.columns["salmonids"][draw], np.float32)[:, :, [0, 3, 7]]
            kinds = np.array(r.columns["kinds"][draw], np.int64)
            lesser = (kinds == W.KIND_CHUM) | (kinds == W.KIND_COHOCK) | (kinds == W.KIND_SMALLFRY)
            distance = np.where(lesser, columns[..., 1] * O.UNITS, 1e9)
            nearest = distance.argmin(1)
            index = np.arange(len(draw))
            close = distance[index, nearest] < 10
            angle = columns[index, nearest, 2] * 180
            side = columns[index, nearest, 0]
            off.append((r, draw[close & (angle > 10)][:128], side[close & (angle > 10)][:128]))
            on.append((r, draw[close & (angle <= 10)][:128]))

        toward, part = [], []
        for r, places, side in off:
            if not len(places):
                continue
            mean, combo, h = self._view(r, places, tok)
            sign = torch.from_numpy(np.sign(side)).float().to(self.device)
            coord = float(camera_coord(torch.tensor(30.0)))
            t, a = mean.clone(), mean.clone()
            t[:, 2], a[:, 2] = -sign * coord, sign * coord
            qt, qa = self.critic.values(h, t), self.critic.values(h, a)
            vt = ((lower(qt, weights) * weights[:, None]).sum(-2) * combo).sum(-1)
            va = ((lower(qa, weights) * weights[:, None]).sum(-2) * combo).sum(-1)
            toward += (vt - va).tolist()
            part += (((qt - qa).mean(-3)[:, GROUPS.index("aim")] * combo).sum(-1)).tolist()
        gaps = []
        zr = self.combos[:, 0]
        for r, places in on:
            if not len(places):
                continue
            mean, combo, h = self._view(r, places, tok)
            by = (lower(self.critic.values(h, mean), weights) * weights[:, None]).sum(-2)
            gaps += (
                (by * combo * zr).sum(1) / (combo * zr).sum(1).clamp_min(1e-6)
                - (by * combo * (1 - zr)).sum(1) / (combo * (1 - zr)).sum(1).clamp_min(1e-6)
            ).tolist()
        out = {}
        if toward:
            out |= {
                "aim_toward_30": float(np.median(toward)),
                "aim_toward_right": float(np.mean(np.array(toward) > 0)),
                "aim_part_30": float(np.median(part)),
                "aim_part_right": float(np.mean(np.array(part) > 0)),
            }
        if gaps:
            out |= {"zr_on_target": float(np.median(gaps)), "zr_on_target_right": float(np.mean(np.array(gaps) > 0))}
        return out
