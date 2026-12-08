"""The learner: soft actor-critic on the replay buffer, two temperatures (the
sticks' and the buttons'), target critics by Polyak averaging.

The exploration lives in :mod:`agentzero.rl.noise`, not here: a person's Heavy
Splatling needs ZR held about 1.5 s and then released, which independent noise at
every step never does. Learning runs during resets (an environment step is the
expensive thing, and resets are most of the time early on), so it never fights
the acting loop for the GPU.
"""

import copy
from dataclasses import dataclass

import torch
from torch import nn
from torch.nn import functional as F

from agentzero.rl.model import (
    BUTTONS,
    COMBOS,
    CONTINUOUS,
    Actor,
    Critic,
    ModelConfig,
    button_probs,
    combos,
    kl_to_prior,
    squash,
)


@dataclass
class SacConfig:
    gamma: float = 0.995  # at 15 decisions a game second, a horizon of 13 s
    lr: float = 3e-4
    tau: float = 0.005
    batch: int = 256
    target_entropy_continuous: float = -0.5 * CONTINUOUS
    target_entropy_buttons: float = 0.25 * len(BUTTONS) * 0.693  # nats of 4 buttons
    init_alpha: float = 0.1
    # With a residual actor: KL to ev13 in place of entropy, its coefficient kept by
    # a target that grows, so that the prior guides early and rewards take over
    kl_start: float = 0.2
    kl_end: float = 8.0
    kl_updates: int = 200_000
    actor_after: int = 3000  # updates: the critics learn ev13's worth first


class Sac:
    def __init__(self, model: ModelConfig, config: SacConfig, device: str):
        self.config = config
        self.device = device
        self.actor = Actor(model).to(device)
        self.critic = Critic(model).to(device)
        self.target = copy.deepcopy(self.critic).requires_grad_(False)
        start = float(torch.tensor(config.init_alpha).log())
        self.residual = model.residual
        self.log_beta = nn.Parameter(torch.tensor(0.0, device=device))
        self.log_alpha_c = nn.Parameter(torch.tensor(start, device=device))
        self.log_alpha_b = nn.Parameter(torch.tensor(start, device=device))
        self.opt_actor = torch.optim.Adam(self.actor.parameters(), config.lr)
        self.opt_critic = torch.optim.Adam(self.critic.parameters(), config.lr)
        self.opt_alpha = torch.optim.Adam([self.log_alpha_c, self.log_alpha_b, self.log_beta], config.lr)
        self.combos = combos(device)
        self.steps = 0

    @torch.no_grad()
    def _target(self, batch):
        c = self.config
        mean, log_std, logits = self.actor(batch["next"])
        action, log_c = squash(mean, log_std, torch.randn_like(mean))
        p, log_p = button_probs(logits, self.device)
        q = self.target(batch["next"], action).min(1).values  # [B, 16]
        if self.residual:
            v = (p * q).sum(-1) - self.log_beta.exp() * kl_to_prior(mean, log_std, logits, batch["next"])
        else:
            v = (p * (q - self.log_alpha_b.exp() * log_p)).sum(-1)
            v = v - self.log_alpha_c.exp() * log_c
        return batch["reward"] + batch["discount"] * (1 - batch["terminal"]) * v

    def update(self, batch) -> dict[str, float]:
        c = self.config
        target = self._target(batch)
        code = (batch["buttons"] * (2 ** torch.arange(len(BUTTONS), device=self.device))).sum(-1)
        q = self.critic(batch["o"], batch["continuous"])  # [B, 2, 16]
        taken = q.gather(2, code[:, None, None].expand(-1, 2, 1))[..., 0]
        loss_q = F.mse_loss(taken[:, 0], target) + F.mse_loss(taken[:, 1], target)
        self.opt_critic.zero_grad(set_to_none=True)
        loss_q.backward()
        grad_q = nn.utils.clip_grad_norm_(self.critic.parameters(), 10.0)
        self.opt_critic.step()

        if self.residual:
            extra = self._residual_actor(batch) if self.steps >= c.actor_after else {}
            with torch.no_grad():
                for t, s in zip(self.target.parameters(), self.critic.parameters()):
                    t.lerp_(s, c.tau)
            self.steps += 1
            return {
                "loss_q": float(loss_q.detach()),
                "q": float(taken.detach().mean()),
                "grad_q": float(grad_q),
                **extra,
            }

        mean, log_std, logits = self.actor(batch["o"])
        action, log_c = squash(mean, log_std, torch.randn_like(mean))
        p, log_p = button_probs(logits, self.device)
        alpha_c, alpha_b = self.log_alpha_c.exp().detach(), self.log_alpha_b.exp().detach()
        self.critic.requires_grad_(False)
        q_pi = self.critic(batch["o"], action).min(1).values
        self.critic.requires_grad_(True)
        loss_pi = (p * (alpha_b * log_p - q_pi)).sum(-1).mean() + (alpha_c * log_c).mean()
        self.opt_actor.zero_grad(set_to_none=True)
        loss_pi.backward()
        nn.utils.clip_grad_norm_(self.actor.parameters(), 10.0)
        self.opt_actor.step()

        entropy_b = -(p * log_p).sum(-1).detach()
        loss_alpha = -(self.log_alpha_c * (log_c.detach() + c.target_entropy_continuous)).mean()
        loss_alpha = loss_alpha + (self.log_alpha_b * (entropy_b - c.target_entropy_buttons)).mean()
        self.opt_alpha.zero_grad(set_to_none=True)
        loss_alpha.backward()
        self.opt_alpha.step()

        with torch.no_grad():
            for t, s in zip(self.target.parameters(), self.critic.parameters()):
                t.lerp_(s, c.tau)
        self.steps += 1
        return {
            "loss_q": float(loss_q.detach()),
            "loss_pi": float(loss_pi.detach()),
            "q": float(taken.detach().mean()),
            "grad_q": float(grad_q),
            "alpha_continuous": float(alpha_c),
            "alpha_buttons": float(alpha_b),
            "entropy_continuous": float(-log_c.detach().mean()),
            "entropy_buttons": float(entropy_b.mean()),
        }

    def _residual_actor(self, batch) -> dict[str, float]:
        c = self.config
        mean, log_std, logits = self.actor(batch["o"])
        action, _ = squash(mean, log_std, torch.randn_like(mean))
        p, _ = button_probs(logits, self.device)
        beta = self.log_beta.exp().detach()
        kl = kl_to_prior(mean, log_std, logits, batch["o"])
        self.critic.requires_grad_(False)
        q_pi = self.critic(batch["o"], action).min(1).values
        self.critic.requires_grad_(True)
        value = (p * q_pi).sum(-1)
        loss_pi = (beta * kl - value).mean()
        self.opt_actor.zero_grad(set_to_none=True)
        loss_pi.backward()
        nn.utils.clip_grad_norm_(self.actor.parameters(), 10.0)
        self.opt_actor.step()
        share = min(self.steps / c.kl_updates, 1.0)
        target = c.kl_start + (c.kl_end - c.kl_start) * share
        loss_beta = (self.log_beta * (target - kl.detach().mean())).mean()
        self.opt_alpha.zero_grad(set_to_none=True)
        loss_beta.backward()
        self.opt_alpha.step()
        self.log_beta.data.clamp_(-7.0, 5.0)
        return {
            "loss_pi": float(loss_pi.detach()),
            "kl": float(kl.detach().mean()),
            "kl_target": target,
            "beta": float(beta),
            "value": float(value.detach().mean()),
        }

    def state(self) -> dict:
        return {
            "actor": self.actor.state_dict(),
            "critic": self.critic.state_dict(),
            "target": self.target.state_dict(),
            "log_alpha_c": self.log_alpha_c.detach().cpu(),
            "log_alpha_b": self.log_alpha_b.detach().cpu(),
            "log_beta": self.log_beta.detach().cpu(),
            "opt_actor": self.opt_actor.state_dict(),
            "opt_critic": self.opt_critic.state_dict(),
            "opt_alpha": self.opt_alpha.state_dict(),
            "steps": self.steps,
        }

    def load(self, state: dict) -> None:
        # A save from before a part was added: that part stays as it starts, and the
        # optimizers start again, whose state no longer fits
        missing = self.actor.load_state_dict(state["actor"], strict=False).missing_keys
        missing += self.critic.load_state_dict(state["critic"], strict=False).missing_keys
        self.target.load_state_dict(state["target"], strict=False)
        self.log_alpha_c.data.copy_(state["log_alpha_c"].to(self.device))
        self.log_alpha_b.data.copy_(state["log_alpha_b"].to(self.device))
        if "log_beta" in state:
            self.log_beta.data.copy_(state["log_beta"].to(self.device))
        if not missing:
            self.opt_actor.load_state_dict(state["opt_actor"])
            self.opt_critic.load_state_dict(state["opt_critic"])
        if "log_beta" in state:
            self.opt_alpha.load_state_dict(state["opt_alpha"])
        self.steps = state["steps"]
