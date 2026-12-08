"""ev13's own weights training, with the game's state as new tokens.

A loaded :class:`~agentzero.policy.events.EventPolicy` keeps its frame encoder and what
makes a position's token frozen; its transformer, experts, plan and direct heads and
prefix parts train. The new tokens join at the newest position and are read through a
gate group of their own that starts at zero, as ``extra_gates`` reads the reader's, so at
step 0 the outputs equal ev13's exactly. A frozen copy stays for the KL.
"""

import copy

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

from agentzero.policy.future import load_any_policy
from agentzero.policy.model import rotate
from agentzero.rl import obs as O
from agentzero.rl import reward as W
from agentzero.rl import state as S

TRAINS = ("transformer", "experts", "direct_head", "plan_head", "prefix_mlp", "prefix_embed", "extra_gates")
WEAPON_CLASSES = {20: "Shooter", 21: "Roller", 22: "Charger", 23: "Slosher", 24: "Spinner",
                  25: "Maneuver", 26: "Shelter", 27: "Stringer", 28: "Saber"}  # fmt: skip
"""A Salmon Run weapon's class by its id's thousands; blasters and brushes below."""


def weapon_expert(model, main: int) -> int:
    """The index in the checkpoint's ``experts`` of a weapon's class, by its id; -1 none."""
    if 20200 <= main < 20300:
        name = "Blaster"
    elif 21100 <= main < 21200:
        name = "Brush"
    else:
        name = WEAPON_CLASSES.get(main // 1000)
    experts = tuple(model.config.experts)
    return experts.index(name) if name in experts else -1


def _zero_linear(inputs: int, width: int) -> nn.Linear:
    layer = nn.Linear(inputs, width)
    nn.init.zeros_(layer.weight)
    nn.init.zeros_(layer.bias)
    return layer


def _zero_embedding(count: int, width: int) -> nn.Embedding:
    layer = nn.Embedding(count, width)
    nn.init.zeros_(layer.weight)
    return layer


def _mlp(inputs: int, width: int) -> nn.Sequential:
    return nn.Sequential(nn.Linear(inputs, width), nn.GELU(), nn.Linear(width, width))


ZONE_NAMES = ("flipper", "maws", "missile", "bomb", "eel")
"""The lethal zones of :data:`agentzero.rl.reward.ZONES`, a place in the numbers below for each."""
ZONE_NUMBERS = 4
AIM = slice(7, 10)
"""A place among a Salmonid's later numbers, over ``O.UNITS``."""
RING_BEHAVIOURS = (6, 7, 8, 9)
"""A Flipper-Flopper's ``Jump``, ``DiveSt``, ``Dive``, ``Attack``, as the tokens number them (one past the
rows'), while it aims at a place."""
MAWS_BEHAVIOURS = tuple(b + 1 for b in W.MAWS_ABOUT_TO_BITE)
BOMB_STATES = tuple(b + 1 for b in W.BOMB_THROWN)


def _deepest(name: str, x: torch.Tensor, z: torch.Tensor, real: torch.Tensor) -> torch.Tensor:
    """``[B, 4]``, the deepest of a kind's zones: how deep, the way to its centre, that one is there."""
    distance = torch.hypot(x, z).clamp_min(1e-3)
    depth = (1 - distance / W.ZONES[name].radius).clamp_min(0) * real
    # Among those there, the deepest or the nearest
    choice = torch.where(real > 0, depth - distance * 1e-3, torch.full_like(depth, -1e9)).argmax(1, keepdim=True)
    take = lambda v: v.gather(1, choice)[:, 0]
    d = take(distance)
    return torch.stack([take(depth), take(x) / d, take(z) / d, (real > 0).any(1).to(x.dtype)], -1) * take(real)[:, None]


def zone_numbers(o: dict) -> torch.Tensor:
    """``[B, 5, 4]``: how deep the player is in each kind of lethal zone, the way to its centre, and that
    one is there, on the camera's level, from the tokens' own numbers. Their places are there, but over 50
    units, where a zone is about 0.1: too fine for a straight layer to tell in or out."""
    extra, kinds, behaviours = o["salmonid_extra"], o["kinds"], o["behaviours"]
    salmonids = o["salmonids"]
    attacks, attack_kinds, states = o["attacks"], o["attack_kinds"], o["attack_states"]
    live = o["attack_mask"] > 0.5
    is_in = lambda v, values: sum((v == x for x in values), torch.zeros_like(v, dtype=torch.bool))
    # A Salmonid's own place: its distance from the player, its bearing from the camera
    away = salmonids[..., 3] * O.UNITS
    own_x, own_z = salmonids[..., 4] * away, -salmonids[..., 5] * away
    aim_x, aim_z = extra[..., AIM.start] * O.UNITS, extra[..., AIM.start + 2] * O.UNITS
    at_x, at_z = attacks[..., 0] * O.UNITS, attacks[..., 2] * O.UNITS
    land_x, land_z = attacks[..., 8] * O.UNITS, attacks[..., 10] * O.UNITS
    ring = (kinds == W.KIND_FLIPPER) & is_in(behaviours, RING_BEHAVIOURS)
    maws = (kinds == W.KIND_MAWS) & is_in(behaviours, MAWS_BEHAVIOURS)
    missile = live & (attack_kinds == W.ATTACK_MISSILE) & (attacks[..., 11] > 0.5)
    bomb = live & (attack_kinds == W.ATTACK_BOMB) & is_in(states, BOMB_STATES)
    head = kinds == W.KIND_EEL
    # An Eel's pool has its points while it has none out: only with an Eel
    body = live & (attack_kinds == W.ATTACK_EEL) & head.any(1, keepdim=True)
    return torch.stack(
        [
            _deepest("flipper", aim_x, aim_z, ring.to(aim_x.dtype)),
            _deepest("maws", own_x, own_z, maws.to(own_x.dtype)),
            _deepest("missile", land_x, land_z, missile.to(land_x.dtype)),
            _deepest("bomb", at_x, at_z, bomb.to(at_x.dtype)),
            _deepest(
                "eel",
                torch.cat([own_x, at_x], 1),
                torch.cat([own_z, at_z], 1),
                torch.cat([head, body], 1).to(at_x.dtype),
            ),
        ],
        1,
    )


def zone_inputs(replay, places: np.ndarray) -> dict:
    """The columns :func:`zone_numbers` reads, on the CPU."""
    c = replay.columns
    floats = lambda name: torch.from_numpy(np.array(c[name][places], np.float32))
    longs = lambda name: torch.from_numpy(np.array(c[name][places], np.int64))
    return {
        "salmonid_extra": floats("salmonid_extra"),
        "salmonids": floats("salmonids"),
        "attacks": floats("attack_numbers"),
        "attack_mask": floats("attack_mask"),
        "kinds": longs("kinds"),
        "behaviours": longs("behaviours"),
        "attack_kinds": longs("attack_kinds"),
        "attack_states": longs("attack_states"),
    }


class StateTokens(nn.Module):
    """Raw numbers (:mod:`agentzero.rl.state`) to tokens of the policy's width, each a
    small MLP plus a kind's embedding."""

    def __init__(self, width: int):
        super().__init__()
        self.player = _mlp(S.PLAYER_DIM, width)
        self.motion = nn.Embedding(O.MOTIONS, width)
        self.salmonid = _mlp(S.SALMONID_DIM, width)
        self.kind = nn.Embedding(O.KINDS, width)
        self.egg = _mlp(S.EGG_DIM, width)
        self.types = nn.Parameter(torch.randn(4, width) * 0.02)
        # Later inputs start at nothing, so a saved run's outputs do not change
        self.salmonid_extra = _zero_linear(S.SALMONID_EXTRA, width)
        self.behaviour = _zero_embedding(S.BEHAVIOURS, width)
        self.attack_numbers = _mlp(S.ATTACK_DIM, width)
        self.attack_kind = nn.Embedding(S.ATTACK_KINDS, width)
        self.attack_state = nn.Embedding(S.ATTACK_STATES, width)
        self.terrain = _mlp(int(np.prod(S.TERRAIN_SHAPE)), width)
        # A token of its own for the lethal zones, too fine for the others' numbers to tell in or out
        self.zones = _mlp(len(ZONE_NAMES) * ZONE_NUMBERS, width)
        nn.init.zeros_(self.zones[-1].weight)
        nn.init.zeros_(self.zones[-1].bias)
        self.zone_type = nn.Parameter(torch.randn(width) * 0.02)

    def forward(self, o: dict) -> tuple[torch.Tensor, ...]:
        """Tokens ``[B, N, width]`` and which are real (bool ``[B, N]``), then the attacks', then
        the terrain's one ``[B, 1, width]``.
        Each group's first always counts, so that attention always has something to read:
        its gate holds it at nothing while none is there."""
        salmonid = self.salmonid(o["salmonids"]) + self.kind(o["kinds"]) + self.types[1]
        salmonid = salmonid + self.salmonid_extra(o["salmonid_extra"]) + self.behaviour(o["behaviours"])
        tokens = torch.cat(
            [
                self.player(o["players"]) + self.motion(o["motions"]) + self.types[0],
                salmonid,
                self.egg(o["eggs"]) + self.types[2],
                self.zones(zone_numbers(o).flatten(1))[:, None] + self.zone_type,
            ],
            1,
        )
        always = torch.ones_like(o["player_mask"][:, :1], dtype=torch.bool)
        real = torch.cat([o["player_mask"] > 0.5, o["kinds"] != S.KIND_NONE, o["egg_mask"] > 0.5, always], 1)
        real[:, 0] = True
        attacks = (
            self.attack_numbers(o["attacks"])
            + self.attack_kind(o["attack_kinds"])
            + self.attack_state(o["attack_states"])
            + self.types[3]
        )
        attack_real = o["attack_mask"] > 0.5
        attack_real[:, 0] = True
        return tokens, real, attacks, attack_real, self.terrain(o["terrain"].flatten(1))[:, None]


class StatePolicy(nn.Module):
    def __init__(self, checkpoint_path, device: str):
        super().__init__()
        self.base = load_any_policy(checkpoint_path, device)
        self.frozen = copy.deepcopy(self.base).requires_grad_(False).eval()
        self.frozen.frame_encoder = None  # the base's encodes; no second copy on the GPU
        self.frozen_parts = None  # after teaching: the taught tokens and gates (:meth:`teach`)
        c = self.base.config
        self.base.requires_grad_(False)
        for name in TRAINS:
            part = getattr(self.base, name, None)
            if isinstance(part, nn.Parameter):
                part.requires_grad_(True)
            elif part is not None:
                part.requires_grad_(True)
        self.tokens = StateTokens(c.d_model).to(device)
        self.state_gates = nn.Parameter(torch.zeros(c.layers, c.heads, device=device))
        # The attacks' own group: added to a run whose state gates are open, a shared one
        # would change its outputs the moment attacks exist
        self.attack_gates = nn.Parameter(torch.zeros(c.layers, c.heads, device=device))
        self.terrain_gates = nn.Parameter(torch.zeros(c.layers, c.heads, device=device))
        self.eval()

    def teach(self, saved: dict) -> None:
        """The KL's copy becomes a taught model, :meth:`state_for_save`'s, whole."""
        cut = lambda prefix: {k[len(prefix) :]: v for k, v in saved.items() if k.startswith(prefix)}
        self.frozen.load_state_dict(cut("base."), strict=False)
        tokens = copy.deepcopy(self.tokens).requires_grad_(False)
        tokens.load_state_dict(cut("tokens."))
        self.frozen_parts = (
            tokens,
            saved["state_gates"].detach().clone(),
            saved["attack_gates"].detach().clone(),
            saved["terrain_gates"].detach().clone(),
        )

    def trainable(self) -> tuple[list[nn.Parameter], list[nn.Parameter]]:
        """The old weights and the new, which have their own learning rates."""
        old = [p for p in self.base.parameters() if p.requires_grad]
        return old, [*self.tokens.parameters(), self.state_gates, self.attack_gates, self.terrain_gates]

    def state_for_save(self) -> dict:
        names = {n for n, p in self.named_parameters() if p.requires_grad}
        return {k: v for k, v in self.state_dict().items() if k in names}

    def _layer(
        self, layer, x, positions, context, extra, count, gate, state_gate, attack_gate, terrain_gate, real, attack_real
    ):
        b, t, width = x.shape
        qkv = layer.qkv(layer.norm1(x)).view(b, t, 3, layer.heads, width // layer.heads)
        q, k, v = qkv.permute(2, 0, 3, 1, 4)
        q, k = rotate(q, positions), rotate(k, positions)
        new = context + extra
        a = F.scaled_dot_product_attention(q, k[:, :, :context], v[:, :, :context])
        e = F.scaled_dot_product_attention(q, k[:, :, context:new], v[:, :, context:new])
        end = new + count
        s = F.scaled_dot_product_attention(q, k[:, :, new:end], v[:, :, new:end], attn_mask=real[:, None, None, :])
        t_ = F.scaled_dot_product_attention(
            q, k[:, :, end:-1], v[:, :, end:-1], attn_mask=attack_real[:, None, None, :]
        )
        g = F.scaled_dot_product_attention(q, k[:, :, -1:], v[:, :, -1:])
        a = (
            a
            + gate.view(1, -1, 1, 1).to(a.dtype) * e
            + state_gate.view(1, -1, 1, 1).to(a.dtype) * s
            + attack_gate.view(1, -1, 1, 1).to(a.dtype) * t_
            + terrain_gate.view(1, -1, 1, 1).to(a.dtype) * g
        )
        x = x + layer.out(a.transpose(1, 2).reshape(b, t, width))
        return x + layer.mlp(layer.norm2(x))

    def read(self, windows, newest, o: dict, weapon: torch.Tensor, again: bool = False) -> dict:
        """As :meth:`EventPolicy.window_read` and ``direct_outputs``, with the state's
        tokens at the newest position. ``again``: each layer recomputed in the backward
        pass, for a layer's memory at a time."""
        gates = (self.state_gates, self.attack_gates, self.terrain_gates)
        return self._read(self.base, self.tokens, *gates, windows, newest, o, weapon, again)

    def _read(
        self, base, state_tokens, state_gates, attack_gates, terrain_gates, windows, newest, o, weapon, again=False
    ) -> dict:
        context = windows.shape[1]
        n = len(windows)
        token = base.prefix_token(
            torch.zeros(n, base.config.prefix, _prefix_width(), device=windows.device, dtype=windows.dtype),
            torch.zeros(n, dtype=torch.long, device=windows.device),
        )
        tokens, real, attacks, attack_real, terrain = state_tokens(o)
        extra = newest.shape[1] + 1
        count = tokens.shape[1]
        x = torch.cat(
            [
                windows,
                newest.to(windows.dtype),
                token[:, None].to(windows.dtype),
                tokens.to(windows.dtype),
                attacks.to(windows.dtype),
                terrain.to(windows.dtype),
            ],
            1,
        )
        positions = torch.arange(x.shape[1], device=x.device).clamp(max=context - 1)
        gates = base.extra_gates
        for i, layer in enumerate(base.transformer.layers):
            if again:
                x = checkpoint(
                    self._layer,
                    layer,
                    x,
                    positions,
                    context,
                    extra,
                    count,
                    gates[i],
                    state_gates[i],
                    attack_gates[i],
                    terrain_gates[i],
                    real,
                    attack_real,
                    use_reentrant=False,
                )
            else:
                x = self._layer(
                    layer,
                    x,
                    positions,
                    context,
                    extra,
                    count,
                    gates[i],
                    state_gates[i],
                    attack_gates[i],
                    terrain_gates[i],
                    real,
                    attack_real,
                )
        states = base.transformer.norm(x)[:, context - 1]
        states = base.route(states, weapon)
        return base.direct_outputs(states)

    @torch.no_grad()
    def frozen_read(self, windows, newest, o: dict, weapon: torch.Tensor) -> dict:
        """The frozen copy's outputs, ev13's alone until it is taught."""
        if self.frozen_parts is None:
            states = self.frozen.window_read(windows, newest, weapon=weapon)
            return self.frozen.direct_outputs(states)
        tokens, *gates = self.frozen_parts
        return self._read(self.frozen, tokens, *gates, windows, newest, o, weapon)


def _prefix_width() -> int:
    from agentzero.policy.events import PREFIX_WIDTH

    return PREFIX_WIDTH
