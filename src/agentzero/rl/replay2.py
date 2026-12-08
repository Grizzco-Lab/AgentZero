"""The replay: a per-job stream of 10 Hz positions in memory-mapped columns, half
precision: the position's token raw, the reader's through the PCA, the state's raw numbers
with their tracks, the action, the reward and the frozen copy's outputs, so the learner
never runs it. A window is the 80 positions before a place in its job, its first position standing in
for those before the job, as live."""

import json
from pathlib import Path

import numpy as np
import torch

from agentzero.rl import reward as W
from agentzero.rl import state as S
from agentzero.rl.driver2 import BUTTONS, CONTINUOUS, PLAN_FRAMES

CONTEXT = 80
PLANS = 8


def _columns(token: int, vision: tuple[int, int]) -> dict:
    return {
        "token": ("f2", (token,)),
        "vision": ("f2", vision),
        "players": ("f2", (S.PLAYERS, S.PLAYER_DIM)),
        "motions": ("i2", (S.PLAYERS,)),
        "player_mask": ("u1", (S.PLAYERS,)),
        "salmonids": ("f2", (S.SALMONIDS, S.SALMONID_DIM)),
        "kinds": ("u1", (S.SALMONIDS,)),
        "eggs": ("f2", (S.EGGS, S.EGG_DIM)),
        "egg_mask": ("u1", (S.EGGS,)),
        # A column added to a run's replay starts at nothing: none known in its old rows
        "attack_numbers": ("f2", (S.ATTACKS, S.ATTACK_DIM)),
        "attack_mask": ("u1", (S.ATTACKS,)),
        "attack_kinds": ("u1", (S.ATTACKS,)),
        "attack_states": ("u1", (S.ATTACKS,)),
        "salmonid_extra": ("f2", (S.SALMONIDS, S.SALMONID_EXTRA)),
        "behaviours": ("u1", (S.SALMONIDS,)),
        "terrain": ("f2", S.TERRAIN_SHAPE),
        "weapon": ("i1", ()),  # the expert's index, -1 none
        "task": ("u1", ()),  # a teacher's task at this position, by the replay's own table
        "continuous": ("f4", (CONTINUOUS,)),
        "buttons": ("u1", (len(BUTTONS),)),
        "reward": ("f4", ()),
        "parts": ("f4", (len(W.GROUP_NAMES),)),  # the reward by group; a decomposed critic's
        "terminal": ("u1", ()),
        "last": ("u1", ()),
        "seen": ("i4", ()),  # positions of its job before this one
        "scores": ("f2", (PLANS,)),
        "plans": ("f2", (PLANS, len(PLAN_FRAMES), 4)),
        "ev13_buttons": ("f2", (3, len(BUTTONS))),
        "pushed": ("f2", (3,)),
    }


class Replay2:
    def __init__(self, folder: Path, capacity: int, token: int, vision: tuple[int, int], context: int = CONTEXT):
        self.folder = folder
        self.context = context  # positions of its job a place needs behind it
        self.capacity = capacity
        folder.mkdir(parents=True, exist_ok=True)
        self.columns = {}
        self.at = 0
        self.size = 0
        meta = folder / "meta.json"
        fresh = not meta.exists()
        for name, (dtype, shape) in _columns(token, vision).items():
            path = folder / f"{name}.bin"
            mode = "w+" if fresh or not path.exists() else "r+"
            self.columns[name] = np.memmap(path, dtype, mode, shape=(capacity, *shape))
        if not fresh:
            state = json.loads(meta.read_text())
            self.at, self.size = state["at"], state["size"]

    def add(self, row: dict) -> None:
        i = self.at
        for name, value in row.items():
            self.columns[name][i] = value
        self.at = (self.at + 1) % self.capacity
        self.size = min(self.size + 1, self.capacity)

    def save(self) -> None:
        for column in self.columns.values():
            column.flush()
        (self.folder / "meta.json").write_text(json.dumps({"at": self.at, "size": self.size}))

    def _good(self, places: np.ndarray, n: int) -> np.ndarray:
        """Full windows of one job, not across where writing goes on, and with a next."""
        c = self.columns
        good = np.array(c["seen"][places]) >= self.context - 1
        good &= np.array(c["last"][places]) == 0
        # The window's oldest and the next places: the head may be neither inside
        behind = (self.at - places) % self.capacity
        good &= behind > n + 1
        ahead = (places - self.at) % self.capacity
        good &= (ahead >= CONTEXT) | (self.size < self.capacity)
        return good

    def choose(self, batch: int, rng: np.random.Generator, n: int) -> np.ndarray:
        chosen = []
        need = batch
        for _ in range(200):
            draw = rng.integers(0, self.size, 3 * need + 16)
            draw = draw[self._good(draw, n)][:need]
            chosen.append(draw)
            need -= len(draw)
            if need == 0:
                return np.sort(np.concatenate(chosen))
        raise RuntimeError("no full windows in the replay")

    def n_step(self, at: np.ndarray, n: int, gamma: float):
        c = self.columns
        reward = np.zeros(len(at), np.float32)
        terminal = np.zeros(len(at), np.float32)
        place = at.copy()
        factor = np.ones(len(at), np.float32)
        going = np.ones(len(at), bool)
        head = (self.at - 1) % self.capacity
        for _ in range(n):
            reward[going] += factor[going] * np.array(c["reward"][place[going]])
            ended = np.array(c["terminal"][place[going]], bool)
            terminal[np.flatnonzero(going)[ended]] = 1.0
            factor[going] *= gamma
            place[going] = (place[going] + 1) % self.capacity
            stop = terminal[going] > 0
            stop |= np.array(c["last"][place[going]], bool)
            stop |= place[going] == head
            going[np.flatnonzero(going)[stop]] = False
            if not going.any():
                break
        return reward, place, terminal, factor

    def n_step_parts(self, at: np.ndarray, n: int, gammas: np.ndarray):
        """As :meth:`n_step` per reward group, each with its own discount: ``[B, G]``
        returns, where each ended, whether by a death, and the steps it took."""
        c = self.columns
        parts = np.zeros((len(at), len(gammas)), np.float32)
        terminal = np.zeros(len(at), np.float32)
        place = at.copy()
        steps = np.zeros(len(at), np.float32)
        going = np.ones(len(at), bool)
        head = (self.at - 1) % self.capacity
        for i in range(n):
            parts[going] += gammas**i * np.array(c["parts"][place[going]])
            ended = np.array(c["terminal"][place[going]], bool)
            terminal[np.flatnonzero(going)[ended]] = 1.0
            steps[going] += 1
            place[going] = (place[going] + 1) % self.capacity
            stop = terminal[going] > 0
            stop |= np.array(c["last"][place[going]], bool)
            stop |= place[going] == head
            going[np.flatnonzero(going)[stop]] = False
            if not going.any():
                break
        return parts, place, terminal, steps

    def state(self, places: np.ndarray, device) -> dict:
        c = self.columns
        as_float = lambda name: torch.from_numpy(np.array(c[name][places], np.float32)).to(device)
        as_long = lambda name: torch.from_numpy(np.array(c[name][places], np.int64)).to(device)
        return {
            "players": as_float("players"),
            "motions": as_long("motions"),
            "player_mask": as_float("player_mask"),
            "salmonids": as_float("salmonids"),
            "kinds": as_long("kinds"),
            "eggs": as_float("eggs"),
            "egg_mask": as_float("egg_mask"),
            "attacks": as_float("attack_numbers"),
            "attack_mask": as_float("attack_mask"),
            "attack_kinds": as_long("attack_kinds"),
            "attack_states": as_long("attack_states"),
            "salmonid_extra": as_float("salmonid_extra"),
            "behaviours": as_long("behaviours"),
            "terrain": as_float("terrain"),
            "vision": as_float("vision"),
            "weapon": as_long("weapon"),
        }

    def windows(self, places: np.ndarray, device) -> torch.Tensor:
        """The positions' tokens up to each place: ``[B, 80, width]``."""
        seen = np.array(self.columns["seen"][places], np.int64)[:, None]
        index = (places[:, None] - np.minimum(np.arange(CONTEXT - 1, -1, -1), seen)) % self.capacity
        shape = index.shape
        data = np.array(self.columns["token"][index.ravel()], np.float32)
        return torch.from_numpy(data.reshape(*shape, -1)).to(device)

    def frozen(self, places: np.ndarray, device) -> dict:
        c = self.columns
        as_float = lambda name: torch.from_numpy(np.array(c[name][places], np.float32)).to(device)
        return {k: as_float(k) for k in ("scores", "plans", "ev13_buttons", "pushed")}

    def action(self, places: np.ndarray, device):
        c = self.columns
        return (
            torch.from_numpy(np.array(c["continuous"][places])).to(device),
            torch.from_numpy(np.array(c["buttons"][places], np.int64)).to(device),
        )


READY = 2 * CONTEXT
"""Positions a share's replay needs before it is drawn from."""


class Mixed:
    """A batch from a run's replay and others', each of those a fixed share: the same calls
    as :class:`Replay2`, a place being one array per replay (``None`` while it gives none)."""

    def __init__(self, run: Replay2, others: list[tuple[Replay2, float]] = ()):
        self.run = run
        self.others = [(r, share) for r, share in others if r is not None]
        self.growing: list[Replay2] = []  # a teacher's, whose positions count as the run's

    @property
    def size(self) -> int:
        return self.run.size + sum(r.size for r in self.growing)

    @property
    def replays(self) -> list[Replay2]:
        return [self.run, *(r for r, _ in self.others)]

    def choose(self, batch: int, rng: np.random.Generator, n: int) -> tuple:
        theirs, left = [], batch
        for replay, share in self.others:
            count = int(round(batch * share)) if replay.size > READY else 0
            ready = count and np.any(replay._good(rng.integers(0, replay.size, 512), n))
            theirs.append(replay.choose(count, rng, n) if ready else None)
            left -= count if ready else 0
        if self.run.size > READY or not self.growing:
            return (self.run.choose(left, rng, n), *theirs)
        # None of its own yet: the teacher's instead
        last = next(i for i, (r, _) in enumerate(self.others) if r is self.growing[0])
        more = self.growing[0].choose(left, rng, n)
        theirs[last] = more if theirs[last] is None else np.sort(np.concatenate([theirs[last], more]))
        return (None, *theirs)

    def _each(self, method: str, at: tuple, *args) -> list:
        return [getattr(r, method)(a, *args) for r, a in zip(self.replays, at) if a is not None]

    def n_step(self, at: tuple, n: int, gamma: float):
        parts = self._each("n_step", at, n, gamma)
        following = iter(p[1] for p in parts)
        return (
            np.concatenate([p[0] for p in parts]),
            tuple(next(following) if a is not None else None for a in at),
            np.concatenate([p[2] for p in parts]),
            np.concatenate([p[3] for p in parts]),
        )

    def n_step_parts(self, at: tuple, n: int, gammas: np.ndarray):
        parts = self._each("n_step_parts", at, n, gammas)
        following = iter(p[1] for p in parts)
        return (
            np.concatenate([p[0] for p in parts]),
            tuple(next(following) if a is not None else None for a in at),
            np.concatenate([p[2] for p in parts]),
            np.concatenate([p[3] for p in parts]),
        )

    def state(self, at: tuple, device) -> dict:
        parts = self._each("state", at, device)
        return {k: torch.cat([p[k] for p in parts]) for k in parts[0]}

    def windows(self, at: tuple, device) -> torch.Tensor:
        return torch.cat(self._each("windows", at, device))

    def frozen(self, at: tuple, device) -> dict:
        parts = self._each("frozen", at, device)
        return {k: torch.cat([p[k] for p in parts]) for k in parts[0]}

    def action(self, at: tuple, device):
        parts = self._each("action", at, device)
        return torch.cat([p[0] for p in parts]), torch.cat([p[1] for p in parts])
