"""The net that plays whole waves, and the file the bot reads it from.

It reads the things of a kind (lessers, bosses, thrown things, landings, eggs) each by the same small net,
whatever their order, and goes by the most and the sum of what these say, beside the player, the ways and
the wave. A way's score has a part from its own ground and its two neighbours', a boss's one from the boss
itself, so what is learnt of one place in the page holds in the others. The critic is of the same make with
one number for its heads.

The file (``grizzco-bot``'s ``gym/sets.rs`` runs it): ``SETS``, u32 1 for a policy and 0 for a value, then
the layers in :meth:`Sets.layers`' order, each u32 inputs and outputs, its weights by input and its biases,
f32.
"""

import math
import os
import struct
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from agentzero.rl.waves import gym as G

MAGIC = b"SETS"
OWN = G.ME + G.WAYS * G.WAY
"""The page's first part, the player and the ways; the kinds follow, then the wave and the goal."""
KINDS = (
    (G.LESSERS, G.LESSER),
    (G.BOSSES, G.BOSS),
    (G.THINGS, G.THING),
    (G.LANDS, G.LAND),
    (G.EGGS, G.EGG),
)
"""How many of a kind the page tells of, and in how many numbers each."""
BOSS_KIND = 1
PLAIN_GUNS = G.GUNS - G.BOSSES
SUM_SCALE = 0.25
IMPOSSIBLE = -1e9
"""The score of a boss there is not, and of the special where it cannot be pressed."""
GOAL_PULL = (2.0, 1.0, 1.0, 2.0)
"""How much a goal's advice counts at first: its way, a stay, a refill, the gun."""


def linear(inputs: int, outputs: int, gain: float = math.sqrt(2)) -> nn.Linear:
    layer = nn.Linear(inputs, outputs)
    nn.init.orthogonal_(layer.weight, gain)
    nn.init.zeros_(layer.bias)
    return layer


class Sets(nn.Module):
    """A policy's scores ``[B, ACTS + GUNS + LONGS]`` or, with ``value``, a critic's ``[B, 1]``, from pages
    ``[B, sees]``; ``sees`` says whether it knows goals."""

    def __init__(
        self,
        trunk: int = 768,
        value: bool = False,
        sees: int = G.SEES,
        wide=(64, 64, 32, 32, 16),
    ):
        super().__init__()
        self.value, self.goals = value, sees == G.SEES + G.GOAL
        self.kinds = nn.ModuleList(
            nn.ModuleList([linear(long, w), linear(w, w)])
            for (_, long), w in zip(KINDS, wide)
        )
        page = OWN + G.WAVE + 2 * sum(wide) + (G.GOAL if self.goals else 0)
        inner = trunk // 2
        self.trunk = nn.ModuleList([linear(page, trunk), linear(trunk, inner)])
        if value:
            self.heads = linear(inner, 1, 1.0)
            return
        self.heads = linear(inner, G.ACTS + PLAIN_GUNS + G.LONGS, 0.01)
        self.way = nn.ModuleList(
            [linear(inner, 32), linear(3 * G.WAY, 32), linear(32, 1, 0.01)]
        )
        self.boss = nn.ModuleList(
            [linear(wide[BOSS_KIND] + inner, 64), linear(64, 1, 0.01)]
        )
        if self.goals:
            self.goal = linear(inner, len(GOAL_PULL), 0.0)
            self.goal.bias.data = torch.tensor(GOAL_PULL)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        n, goal = len(x), x[:, G.SEES : G.SEES + G.GOAL]
        page = [x[:, :OWN], x[:, G.SEES - G.WAVE : G.SEES]]
        at, bosses, is_boss = OWN, None, None
        for kind, ((many, long), (first, then)) in enumerate(zip(KINDS, self.kinds)):
            things = x[:, at : at + many * long].reshape(n, many, long)
            at += many * long
            there = (things != 0).any(2, keepdim=True)
            said = F.relu(then(F.relu(first(things)))) * there
            page += [said.amax(1), said.sum(1) * SUM_SCALE]
            if kind == BOSS_KIND:
                bosses, is_boss = said, there[:, :, 0]
        if self.goals:
            page.append(goal)
        h = F.relu(self.trunk[1](F.relu(self.trunk[0](torch.cat(page, 1)))))
        y = self.heads(h)
        if self.value:
            return y

        ground = x[:, G.ME : OWN].reshape(n, G.WAYS, G.WAY)
        ground = torch.cat([ground.roll(1, 1), ground, ground.roll(-1, 1)], 2)
        ways = self.way[2](F.relu(self.way[1](ground) + self.way[0](h)[:, None]))[
            :, :, 0
        ]
        beside = h[:, None].expand(-1, G.BOSSES, -1)
        on_boss = self.boss[1](F.relu(self.boss[0](torch.cat([bosses, beside], 2))))[
            :, :, 0
        ]
        on_boss = on_boss.masked_fill(~is_boss, IMPOSSIBLE)
        stay, ways = y[:, :1], y[:, 1 : 1 + G.WAYS] + ways
        refill, rest = (
            y[:, 1 + G.WAYS : 2 + G.WAYS],
            y[:, 2 + G.WAYS : G.ACTS + PLAIN_GUNS],
        )
        if self.goals:
            pull = self.goal(h)
            turn = torch.arange(G.WAYS, device=x.device) * (2 * math.pi / G.WAYS)
            ways = ways + pull[:, :1] * (
                turn.sin() * goal[:, 6:7] + turn.cos() * goal[:, 7:8]
            )
            stay = stay + pull[:, 1:2] * goal[:, 8:9]
            refill = refill + pull[:, 2:3] * goal[:, 9:10]
            on_boss = (
                on_boss + pull[:, 3:4] * goal[:, 10:11] * goal[:, 1 : 1 + G.BOSSES]
            )
        longs = y[:, G.ACTS + PLAIN_GUNS : -1]
        special = y[:, -1:].masked_fill(x[:, G.SEES - 1 : G.SEES] < 0.5, IMPOSSIBLE)
        return torch.cat([stay, ways, refill, rest, on_boss, longs, special], 1)

    def layers(self) -> list[str]:
        """The layers' names in the file's order."""
        names = [f"kinds.{kind}.{k}" for kind in range(len(KINDS)) for k in (0, 1)]
        names += ["trunk.0", "trunk.1", "heads"]
        if not self.value:
            names += ["way.0", "way.1", "way.2", "boss.0", "boss.1"]
            names += ["goal"] if self.goals else []
        return names

    def write(self, path: str | Path) -> None:
        """Writes the file, whole or not at all."""
        out = [MAGIC, struct.pack("<I", 0 if self.value else 1)]
        for name in self.layers():
            layer = self.get_submodule(name)
            weight, bias = (
                t.detach().cpu().float().numpy() for t in (layer.weight, layer.bias)
            )
            out.append(struct.pack("<II", layer.in_features, layer.out_features))
            out += [
                np.ascontiguousarray(weight.T, "<f4").tobytes(),
                bias.astype("<f4").tobytes(),
            ]
        new = Path(f"{path}.new")
        new.write_bytes(b"".join(out))
        os.replace(new, path)

    def read(self, path: str | Path) -> None:
        """Takes the weights of a file :meth:`write` wrote, of a net that knew no goals too."""
        data = Path(path).read_bytes()
        if data[:4] != MAGIC or struct.unpack_from("<I", data, 4)[0] != (
            0 if self.value else 1
        ):
            raise ValueError(
                f"{path} is no file of a {'value' if self.value else 'policy'}"
            )
        at, state = 8, {}
        for name in self.layers():
            if name == "goal" and at == len(data):
                break
            inputs, outputs = struct.unpack_from("<II", data, at)
            weight = np.frombuffer(data, "<f4", inputs * outputs, at + 8).reshape(
                inputs, outputs
            )
            at += 8 + weight.nbytes
            bias = np.frombuffer(data, "<f4", outputs, at)
            at += bias.nbytes
            state[f"{name}.weight"] = torch.from_numpy(weight.T.copy())
            state[f"{name}.bias"] = torch.from_numpy(bias.copy())
        if at != len(data):
            raise ValueError(f"{path} has {len(data) - at} bytes more than this net")
        self.load_state_dict(self._with_goals(state))

    def _with_goals(self, state: dict) -> dict:
        """A state from before the net knew goals gets their inputs at zero, so it plays as it did but for
        the goal's advice (:data:`GOAL_PULL`)."""
        weight = state["trunk.0.weight"]
        if not self.goals or weight.shape[1] == self.trunk[0].in_features:
            return state
        state["trunk.0.weight"] = torch.cat(
            [weight, weight.new_zeros(len(weight), G.GOAL)], 1
        )
        if not self.value:
            state["goal.weight"] = torch.zeros_like(self.goal.weight, device="cpu")
            state["goal.bias"] = torch.tensor(GOAL_PULL)
        return state


def log_chances(
    scores: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """The logs of what the feet, the gun and the length are each drawn by."""
    parts = scores.split([G.ACTS, G.GUNS, G.LONGS], 1)
    return tuple(F.log_softmax(part, 1) for part in parts)


def chance(scores: torch.Tensor, moves: torch.Tensor) -> torch.Tensor:
    """The log chance ``[B, k]`` of moves ``[B, k, 3]``."""
    return sum(
        part.gather(1, moves[:, :, k]) for k, part in enumerate(log_chances(scores))
    )


def entropy(scores: torch.Tensor) -> torch.Tensor:
    """``[B]``, nats."""
    return -sum(
        (part.exp() * part.clamp(min=-50)).sum(1) for part in log_chances(scores)
    )
