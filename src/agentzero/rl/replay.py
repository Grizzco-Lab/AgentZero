"""The replay buffer on disk: one memory-mapped file per column, a ring of
steps. A step is the observation and what was done on it; the next observation
is the next place, which an episode's end marks. Small enough for a nearly full
disk: about 6 KB a step with vision. Learning reads from it during resets, so
page faults here never touch the acting loop."""

import json
from pathlib import Path

import numpy as np
import torch

from agentzero.rl import obs as O
from agentzero.rl.model import BUTTONS, CONTINUOUS


def _columns(vision: tuple[int, int] | None) -> dict[str, tuple[str, tuple[int, ...]]]:
    columns = {
        "player": ("f4", (O.PLAYER_DIM + O.ACTION_DIM,)),
        "motion": ("i2", ()),
        "weapon": ("u1", ()),
        "threat": ("f4", (O.THREAT,)),
        "water": ("f4", (O.WATER,)),
        "salmonids": ("f4", (O.SALMONIDS, O.SALMONID_DIM)),
        "salmonid_kinds": ("u1", (O.SALMONIDS,)),
        "eggs": ("f4", (O.EGGS, O.EGG_DIM)),
        "egg_mask": ("u1", (O.EGGS,)),
        "continuous": ("f4", (CONTINUOUS,)),
        "buttons": ("u1", (len(BUTTONS),)),
        "reward": ("f4", ()),
        "terminal": ("u1", ()),  # the step ended the episode by dying
        "last": ("u1", ()),  # the place holds an episode's last observation
        "prior": ("u1", ()),  # a person's job, the prior data
        "ev13_continuous": ("f4", (CONTINUOUS,)),  # what ev13 wanted on this step
        "ev13_buttons": ("u1", (len(BUTTONS),)),
    }
    if vision is not None:
        columns["vision"] = ("f2", vision)
    return columns


class Replay:
    def __init__(self, folder: Path, capacity: int, vision: tuple[int, int] | None, prior: int = 0):
        self.folder = folder
        self.capacity = capacity
        self.prior = prior  # places 0 .. prior-1 hold prior data, never overwritten
        folder.mkdir(parents=True, exist_ok=True)
        meta = folder / "meta.json"
        self.at = prior
        self.size = prior
        self.columns = {}
        fresh = not meta.exists()
        for name, (dtype, shape) in _columns(vision).items():
            path = folder / f"{name}.bin"
            mode = "w+" if fresh or not path.exists() else "r+"
            self.columns[name] = np.memmap(path, dtype, mode, shape=(capacity, *shape))
        if not fresh:
            state = json.loads(meta.read_text())
            self.at, self.size, self.prior = state["at"], state["size"], state["prior"]

    def add(
        self, o: O.Obs, vision, continuous, buttons, reward: float, terminal: bool, last: bool, ev13=None
    ) -> None:
        i = self.at
        c = self.columns
        c["player"][i] = o.player
        c["motion"][i] = o.motion
        c["weapon"][i] = o.weapon
        c["threat"][i] = o.threat
        c["water"][i] = o.water
        c["salmonids"][i] = o.salmonids
        c["salmonid_kinds"][i] = o.salmonid_kinds
        c["eggs"][i] = o.eggs
        c["egg_mask"][i] = o.egg_mask
        c["continuous"][i] = continuous
        c["buttons"][i] = buttons
        c["reward"][i] = reward
        c["terminal"][i] = terminal
        c["last"][i] = last
        c["prior"][i] = False
        if vision is not None:
            c["vision"][i] = vision
        if ev13 is not None:
            c["ev13_continuous"][i], c["ev13_buttons"][i] = ev13
        self.at += 1
        if self.at >= self.capacity:
            self.at = self.prior
        self.size = min(self.size + 1, self.capacity)

    def save(self) -> None:
        for column in self.columns.values():
            column.flush()
        (self.folder / "meta.json").write_text(
            json.dumps({"at": self.at, "size": self.size, "prior": self.prior})
        )

    def _valid(self, indices: np.ndarray) -> np.ndarray:
        """Places whose next place is theirs: not an episode's last, not the
        place just before where writing goes on."""
        good = self.columns["last"][indices] == 0
        return good & (indices != (self.at - 1) % self.capacity)

    def n_step(self, at: np.ndarray, n: int, gamma: float):
        """From each place: the rewards of up to ``n`` steps, discounted, the place
        the value is read at, whether the job died on the way, and the discount left.
        A job's end stops it short, as does the place where writing goes on."""
        c = self.columns
        reward = np.zeros(len(at), np.float32)
        terminal = np.zeros(len(at), np.float32)
        place = at.copy()
        factor = np.ones(len(at), np.float32)
        going = np.ones(len(at), bool)
        head = (self.at - 1) % self.capacity
        for k in range(n):
            reward[going] += factor[going] * np.array(c["reward"][place[going]])
            ended = np.array(c["terminal"][place[going]], bool)
            terminal[np.flatnonzero(going)[ended]] = 1.0
            factor[going] *= gamma
            place[going] = (place[going] + 1) % self.capacity
            # Stop at the terminal step, an episode's last place, or the head
            stop = terminal[going] > 0
            stop |= np.array(c["last"][place[going]], bool)
            stop |= place[going] == head
            going[np.flatnonzero(going)[stop]] = False
            if not going.any():
                break
        return reward, place, terminal, factor

    def sample(self, batch: int, rng: np.random.Generator, device, prior_share: float = 0.0, n: int = 1, gamma: float = 0.995):
        """A batch as tensors on ``device``: ``o``, ``next`` (each a dict), the
        action, the ``n``-step reward, the discount left and terminal."""
        n_prior = int(batch * prior_share) if self.prior else 0
        chosen = []
        need = batch - n_prior
        online_low, online_high = self.prior, self.size
        while need > 0:
            draw = rng.integers(online_low, online_high, 2 * need + 8)
            draw = draw[self._valid(draw)][:need]
            chosen.append(draw)
            need -= len(draw)
        need = n_prior
        while need > 0:
            draw = rng.integers(0, self.prior, 2 * need + 8)
            draw = draw[self._valid(draw)][:need]
            chosen.append(draw)
            need -= len(draw)
        at = np.sort(np.concatenate(chosen))  # sorted reads are kinder to the disk
        reward, following, terminal, discount = self.n_step(at, n, gamma)

        def obs(places):
            c = self.columns
            out = {
                "player": torch.from_numpy(np.array(c["player"][places])),
                "motion": torch.from_numpy(np.array(c["motion"][places], np.int64)),
                "weapon": torch.from_numpy(np.array(c["weapon"][places], np.int64)),
                "threat": torch.from_numpy(np.array(c["threat"][places])),
                "water": torch.from_numpy(np.array(c["water"][places])),
                "salmonids": torch.from_numpy(np.array(c["salmonids"][places])),
                "salmonid_kinds": torch.from_numpy(np.array(c["salmonid_kinds"][places], np.int64)),
                "eggs": torch.from_numpy(np.array(c["eggs"][places])),
                "egg_mask": torch.from_numpy(np.array(c["egg_mask"][places], np.float32)),
            }
            if "vision" in c:
                out["vision"] = torch.from_numpy(np.array(c["vision"][places], np.float32))
            out["ev13_continuous"] = torch.from_numpy(np.array(c["ev13_continuous"][places]))
            out["ev13_buttons"] = torch.from_numpy(np.array(c["ev13_buttons"][places], np.float32))
            return {k: v.to(device, non_blocking=True) for k, v in out.items()}

        c = self.columns
        return {
            "o": obs(at),
            "next": obs(following),
            "continuous": torch.from_numpy(np.array(c["continuous"][at])).to(device),
            "buttons": torch.from_numpy(np.array(c["buttons"][at], np.int64)).to(device),
            "reward": torch.from_numpy(reward).to(device),
            "terminal": torch.from_numpy(terminal).to(device),
            "discount": torch.from_numpy(discount).to(device),
        }
