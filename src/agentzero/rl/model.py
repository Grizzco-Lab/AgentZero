"""The policy and critics: a small attention network over state tokens and the
frozen vision tokens. Sticks and camera are continuous (a squashed Gaussian),
the four buttons discrete (independent Bernoullis), a hybrid soft actor-critic:
a critic takes the continuous action and answers a value for each of the 16
button combinations, so the policy's expectation over buttons is exact.
"""

from dataclasses import dataclass

import torch
from torch import nn
from torch.nn import functional as F

from agentzero.rl import obs as O

BUTTONS = ("zr", "zl", "b", "a")
CONTINUOUS = 5  # left stick x, y, gyro yaw, gyro pitch, right stick x
COMBOS = 2 ** len(BUTTONS)
LOG_STD = (-5.0, 1.0)


def combos(device) -> torch.Tensor:
    """``[16, 4]``: each combination's buttons."""
    return torch.tensor(
        [[(c >> i) & 1 for i in range(len(BUTTONS))] for c in range(COMBOS)],
        dtype=torch.float32,
        device=device,
    )


@dataclass
class ModelConfig:
    width: int = 128
    layers: int = 2
    heads: int = 4
    vision_tokens: int = 33
    vision_dim: int = 64
    use_vision: bool = True
    residual: bool = False  # the actor is a zero-started residual on ev13's outputs


class Encoder(nn.Module):
    """A batch of observations -> a vector, read from a class token at the head
    of a transformer over the player, Salmonids, eggs and picture."""

    def __init__(self, c: ModelConfig, extra: int = 0):
        super().__init__()
        self.c = c
        w = c.width
        self.player = nn.Linear(O.PLAYER_DIM + O.ACTION_DIM, w)
        self.motion = nn.Embedding(O.MOTIONS, w)
        self.weapon = nn.Embedding(O.WEAPONS, w)
        self.threat = nn.Linear(O.THREAT, w)
        self.water_line = nn.Linear(O.WATER, w)
        nn.init.zeros_(self.water_line.weight)
        nn.init.zeros_(self.water_line.bias)
        # Zero: a run from before them goes on as it was
        nn.init.zeros_(self.weapon.weight)
        nn.init.zeros_(self.threat.weight)
        nn.init.zeros_(self.threat.bias)
        self.salmonid = nn.Linear(O.SALMONID_DIM, w)
        self.kind = nn.Embedding(O.KINDS, w)
        self.egg = nn.Linear(O.EGG_DIM, w)
        self.vision_norm = nn.LayerNorm(c.vision_dim)
        self.vision = nn.Linear(c.vision_dim, w)
        self.vision_place = nn.Parameter(torch.randn(c.vision_tokens, w) * 0.02)
        self.cls = nn.Parameter(torch.randn(1, 1, w) * 0.02)
        self.extra = nn.Linear(extra, w) if extra else None
        layer = nn.TransformerEncoderLayer(
            w, c.heads, 2 * w, dropout=0.0, activation="gelu", batch_first=True, norm_first=True
        )
        self.blocks = nn.TransformerEncoder(layer, c.layers, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(w)

    def forward(self, o: dict[str, torch.Tensor], extra=None) -> torch.Tensor:
        b = o["player"].shape[0]
        tokens = [
            self.cls.expand(b, -1, -1),
            (
                self.player(o["player"])
                + self.motion(o["motion"])
                + self.weapon(o["weapon"])
                + self.threat(o["threat"])
                + self.water_line(o["water"])
            )[:, None],
            self.salmonid(o["salmonids"]) + self.kind(o["salmonid_kinds"]),
            self.egg(o["eggs"]),
        ]
        device = o["player"].device
        free = torch.zeros(b, 2, dtype=torch.bool, device=device)
        masks = [
            free,
            o["salmonid_kinds"] == O.KINDS - 1,
            o["egg_mask"] < 0.5,
        ]
        if self.c.use_vision:
            tokens.append(self.vision(self.vision_norm(o["vision"].float())) + self.vision_place)
            masks.append(torch.zeros(b, self.c.vision_tokens, dtype=torch.bool, device=device))
        if self.extra is not None:
            tokens.append(self.extra(extra)[:, None])
            masks.append(torch.zeros(b, 1, dtype=torch.bool, device=device))
        x = self.blocks(torch.cat(tokens, 1), src_key_padding_mask=torch.cat(masks, 1))
        return self.norm(x[:, 0])


EV13_DIM = CONTINUOUS + len(BUTTONS)
PRIOR_STD = (0.7, 0.7, 0.3, 0.3, 0.3)
"""The prior's spread on the left stick (x, y), the camera's yaw and pitch and the
right stick, in the squashed Gaussian's numbers: ev13 gives one action, not a
density, and the noise is of this size. The left stick's is wide: a job's first
learner stood still by 0.3, its pushes never past a creep."""
PRIOR_BUTTON_FLIP = 0.1
"""The prior's chance on a button against ev13's choice."""


def log_prior_std(like: torch.Tensor) -> torch.Tensor:
    return like.new_tensor(PRIOR_STD).log()


def prior_mean(ev13_continuous: torch.Tensor) -> torch.Tensor:
    """ev13's action as the squashed Gaussian's mean."""
    return torch.atanh(ev13_continuous.clamp(-0.999, 0.999))


def prior_logits(ev13_buttons: torch.Tensor) -> torch.Tensor:
    """ev13's buttons as logits."""
    p = PRIOR_BUTTON_FLIP + (1 - 2 * PRIOR_BUTTON_FLIP) * ev13_buttons
    return torch.log(p) - torch.log1p(-p)


class Actor(nn.Module):
    """With ``residual``: ev13's action plus what this network adds, its last layers
    at zero, so that at step 0 it is ev13 with the noise of the prior's spread."""

    def __init__(self, c: ModelConfig):
        super().__init__()
        self.residual = c.residual
        self.encoder = Encoder(c, extra=EV13_DIM if c.residual else 0)
        self.continuous = nn.Linear(c.width, 2 * CONTINUOUS)
        self.buttons = nn.Linear(c.width, len(BUTTONS))
        if c.residual:
            for layer in (self.continuous, self.buttons):
                nn.init.zeros_(layer.weight)
                nn.init.zeros_(layer.bias)

    def forward(self, o):
        if not self.residual:
            h = self.encoder(o)
            mean, log_std = self.continuous(h).chunk(2, -1)
            return mean, log_std.clamp(*LOG_STD), self.buttons(h)
        extra = torch.cat([o["ev13_continuous"], o["ev13_buttons"]], -1)
        h = self.encoder(o, extra)
        mean, log_std = self.continuous(h).chunk(2, -1)
        mean = prior_mean(o["ev13_continuous"]) + mean
        log_std = (log_std + log_prior_std(mean)).clamp(*LOG_STD)
        return mean, log_std, prior_logits(o["ev13_buttons"]) + self.buttons(h)


def kl_to_prior(mean, log_std, logits, o) -> torch.Tensor:
    """KL from the policy to the prior, ``[B]`` nats: the Gaussians' in closed form
    (the squashing cancels) and the buttons' Bernoullis."""
    m0 = prior_mean(o["ev13_continuous"])
    s0 = log_prior_std(mean)
    var = (2 * log_std).exp()
    gauss = (s0 - log_std + (var + (mean - m0) ** 2) / (2 * (2 * s0).exp()) - 0.5).sum(-1)
    q = prior_logits(o["ev13_buttons"])
    p, log_on, log_off = torch.sigmoid(logits), F.logsigmoid(logits), F.logsigmoid(-logits)
    bern = (p * (log_on - F.logsigmoid(q)) + (1 - p) * (log_off - F.logsigmoid(-q))).sum(-1)
    return gauss + bern


class Critic(nn.Module):
    """Two value heads on their own encoders: ``[B, 2, 16]``."""

    def __init__(self, c: ModelConfig):
        super().__init__()
        self.a = Encoder(c, extra=CONTINUOUS)
        self.b = Encoder(c, extra=CONTINUOUS)
        self.head_a = nn.Sequential(nn.Linear(c.width, c.width), nn.GELU(), nn.Linear(c.width, COMBOS))
        self.head_b = nn.Sequential(nn.Linear(c.width, c.width), nn.GELU(), nn.Linear(c.width, COMBOS))

    def forward(self, o, action):
        return torch.stack(
            [self.head_a(self.a(o, action)), self.head_b(self.b(o, action))], 1
        )


def squash(mean, log_std, noise):
    """The squashed Gaussian's sample for ``noise`` and its log-density."""
    std = log_std.exp()
    raw = mean + std * noise
    action = torch.tanh(raw)
    log_prob = (-0.5 * noise**2 - log_std - 0.9189385).sum(-1)
    log_prob = log_prob - (2 * (0.6931472 - raw - F.softplus(-2 * raw))).sum(-1)
    return action, log_prob


def button_probs(logits: torch.Tensor, device) -> tuple[torch.Tensor, torch.Tensor]:
    """``[B, 4]`` logits -> each combination's probability ``[B, 16]`` and its log."""
    c = combos(device)
    log_on = F.logsigmoid(logits)
    log_off = F.logsigmoid(-logits)
    log_p = (log_on[:, None] * c + log_off[:, None] * (1 - c)).sum(-1)
    return log_p.exp(), log_p
