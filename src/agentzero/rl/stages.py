"""What the policy is asked for, stage by stage: the same critics, one per reward group, summed with
other weights, so a new stage has nothing to relearn. A stage is reached on the no-noise evaluation
row of the 12 seeds, is brought in over :data:`RAMP_UPDATES` updates, and is never left."""

from dataclasses import dataclass, field

import numpy as np

from agentzero.rl.reward import GROUP_NAMES

RAMP_UPDATES = 5000
ROW_JOBS = 12


@dataclass(frozen=True)
class Stage:
    name: str
    weights: dict[str, float]
    reach: dict[str, float] = field(default_factory=dict)
    """What an evaluation row must show to come here, each at least this."""


_EARNED = {
    "aim": 1.0,
    "shoot": 1.0,
    "alive": 1.0,
    "paint": 1.0,
    "job": 1.0,
    "evade": 1.0,
    "danger": 1.0,
    "hurt": 1.0,
    "view": 1.0,
}
STAGES = (
    Stage("aim and shoot", {**_EARNED, "death": 0.0, "costs": 0.0}),
    Stage("stay alive", {**_EARNED, "death": 1.0, "costs": 0.0}, {"within_10": 0.40, "kills": 2.0}),
    Stage("the job", {**_EARNED, "death": 1.0, "costs": 1.0}, {"median_alive": 40.0}),
)
"""Table 10: table 6's numbers, being alive and the rest, with these weights over its groups. The thresholds
are a first guess, for the user to change. Death is at 0 in the first stage: the user's."""


def vector(stage: Stage) -> np.ndarray:
    return np.array([stage.weights[n] for n in GROUP_NAMES], np.float32)


def row_of(results: list[dict]) -> dict:
    """An evaluation row's numbers from its jobs' results."""
    near = sum(r["near_rows"] for r in results)
    within = sum(r["within_10"] * r["near_rows"] for r in results)
    return {
        "jobs": len(results),
        "within_10": round(within / near, 3) if near else 0.0,
        "kills": round(float(np.mean([r["kills"] for r in results])), 2),
        "median_alive": round(float(np.median([r["seconds_alive"] for r in results])), 1),
        "mean_alive": round(float(np.mean([r["seconds_alive"] for r in results])), 1),
        "drowned": round(float(np.mean([r["drowned"] for r in results])), 3),
        "pitch_median": round(float(np.mean([r.get("pitch_median_deg", np.nan) for r in results])), 1),
        "on_screen": round(float(np.mean([r.get("on_screen_share", np.nan) for r in results])), 3),
        "score": round(float(np.mean([r["reward"] for r in results])), 3),
        "by_group": {
            name: round(float(np.mean([r["reward_by_group"].get(name, 0.0) for r in results])), 3)
            for name in GROUP_NAMES
        },
        "ink_wasted_tanks": round(float(np.mean([r.get("ink_wasted_tanks", 0.0) for r in results])), 3),
        "bombs": round(float(np.mean([r.get("bombs", 0) for r in results])), 2),
        "eggs": round(float(np.mean([r.get("eggs", 0) for r in results])), 2),
        "boss_kills": round(float(np.mean([r.get("boss_kills", 0) for r in results])), 2),
        "zr_near": round(float(np.mean([r.get("zr_near", 0.0) for r in results])), 3),
        "y_share": round(float(np.mean([r.get("y_share", 0.0) for r in results])), 3),
        "drowned_before_go": round(float(np.mean([r["drowned"] and r["timer_at_end"] >= 6000 for r in results])), 3),
    }


class Stages:
    def __init__(self):
        self.index = 0
        self.at_update = 0  # when the present stage began
        self.history: list[dict] = []

    @property
    def stage(self) -> Stage:
        return STAGES[self.index]

    def weights(self, update: int) -> np.ndarray:
        """The groups' weights at this update, a new stage's coming in along its ramp."""
        now = vector(self.stage)
        if self.index == 0:
            return now
        t = min((update - self.at_update) / RAMP_UPDATES, 1.0)
        return vector(STAGES[self.index - 1]) * (1 - t) + now * t

    def check(self, row: dict, update: int) -> bool:
        """An evaluation row: on to the next stage if it shows what that one asks."""
        if self.index + 1 >= len(STAGES):
            return False
        if all(row[k] >= v for k, v in STAGES[self.index + 1].reach.items()):
            self.index += 1
            self.at_update = update
            self.history.append({"stage": self.index, "name": self.stage.name, "update": update, "row": row})
            return True
        return False

    def below(self, row: dict) -> list[str]:
        """What of the present stage's own threshold this row no longer shows."""
        return [f"{k} {row[k]} under {v}" for k, v in self.stage.reach.items() if row[k] < v]

    def state(self) -> dict:
        return {"index": self.index, "at_update": self.at_update, "history": self.history}

    def load(self, state: dict) -> None:
        self.index, self.at_update, self.history = state["index"], state["at_update"], state["history"]
