"""The run with stages (``python -m agentzero.rl.train3``, queue entry ``rl-v3``): a decomposed critic
(:mod:`agentzero.rl.sac3`), the stage's weights over its groups (:mod:`agentzero.rl.stages`) reached on
the evaluation rows, every job at high tide, and one job in four the rule's (:mod:`agentzero.rl.rule`)
while the run seldom aims, which join a share of each batch and never the policy. Everything else is
:mod:`agentzero.rl.train2`'s."""

import json
from dataclasses import replace
from pathlib import Path

import numpy as np

from agentzero.rl import obs as O
from agentzero.rl import reset as R
from agentzero.rl import reward as W
from agentzero.rl import rule as U
from agentzero.rl import stages as G
from agentzero.rl import train2 as T2
from agentzero.rl import vision as V
from agentzero.rl.driver2 import BUTTONS
from agentzero.rl.replay2 import Replay2
from agentzero.rl.rows import UNKNOWN_U8
from agentzero.rl.sac3 import Sac3
from agentzero.rl.terrain import Terrain

RULE_MODE = "rule"
ON_TARGET_EVERY = 40
ON_TARGET_OVER = 5000
ON_TARGET_HEALTHY = 0.10
"""Of the run's latest positions (rl-v2's: 0.016). A first guess."""


class Loop3(T2.Loop2):
    def make_sac(self, config) -> Sac3:
        self.set_up()
        return Sac3(self.driver.policy, config, self.device, self.stages, aim_formula=self.args.aim_formula)

    def set_up(self) -> None:
        self.stages = G.Stages()
        self.rule_on = True
        self.rule_jobs = 0
        self.row_jobs: list[dict] = []
        self.rule_replay = None
        self.baseline_done = not self.args.baseline
        self.row_on_all = False
        self.rows_closed = 0
        self.tide_wrong = 0
        if self.args.terrain:
            self.world = Terrain.load(self.args.terrain)

    def shares(self, person: Replay2 | None, pca: dict) -> list:
        vision = (V.TOKENS, pca["basis"].shape[1])
        self.rule_replay = Replay2(self.args.rule_replay, self.args.rule_capacity, 512, vision, self.context())
        return [*super().shares(person, pca), (self.rule_replay, self.args.rule_share)]

    def keep_in(self, mode: str) -> Replay2 | None:
        return self.rule_replay if mode == RULE_MODE else super().keep_in(mode)

    def seeds_to_sweep(self) -> int:
        return G.ROW_JOBS  # a run's own seed may follow them in the list

    def next_choice(self, mode: str, fixed: bool = False) -> R.JobChoice:
        """Evaluation on the 12 seeds; every other job on a fresh seed at high tide. With
        ``--one-seed`` every job is on that one of the 12, but for a row now and then on all."""
        if mode == "eval" and (self.args.one_seed is None or self.row_on_all):
            return super().next_choice(mode, fixed)
        if self.args.one_seed is not None:
            return R.JobChoice(self.sweep_seeds[self.args.one_seed], self.args.weapon, "one")
        return R.JobChoice(R.high_tide_seed(self.rng), self.args.weapon, "high")

    def shown(self, events: dict) -> dict:
        weights = self.stages.weights(self.sac.steps)
        return {name: value * float(weights[W.group_of(name)]) for name, value in events.items()}

    def act(self, mode, plain, pressed, noise, uniform):
        """The rule's jobs stay on land by the terrain's map, whatever the stick and the noise say:
        they are data only."""
        action, coord, pressed = super().act(mode, plain, pressed, noise, uniform)
        if mode == RULE_MODE and self.world is not None:
            lx, ly = U.on_land(self.row_now, self.world, float(coord[0]), float(coord[1]))
            if lx != coord[0] or ly != coord[1]:
                rest = T2.T.STICK_REST[0]
                coord = coord.copy()
                coord[0], coord[1] = lx, ly
                stick = lambda r, v: int(np.clip(r + v * T2.T.STICK_FULL, 0, 4095))
                action = replace(action, left_stick=(stick(rest[0], lx), stick(rest[1], ly)))
        if mode == RULE_MODE and "y" in action.buttons:  # it would take the camera off what it aims at
            action = replace(action, buttons=[b for b in action.buttons if b != "y"])
            pressed = pressed.copy()
            pressed[BUTTONS.index("y")] = False
        return action, coord, pressed

    def steer(self, mode, row, plain, pressed):
        self.row_now = row
        if mode != RULE_MODE:
            return plain, pressed
        hand = U.aim(row)
        if hand is None:
            return plain, pressed
        plain, pressed = plain.copy(), pressed.copy()
        plain[2], plain[3], pressed[0] = hand
        return plain, pressed

    def job_mode(self) -> str:
        if self.args.plain:
            return "plain"
        every = self.args.rule_every
        return RULE_MODE if every and self.rule_on and self.episodes % every == every - 1 else "train"

    def before_jobs(self) -> None:
        """Before any training: the model as it stands on the 12 seeds, for the baseline."""
        if not self.baseline_done:
            self.evaluate(G.ROW_JOBS - len(self.row_jobs))
            self.baseline_done = True

    def job_done(self, mode: str, result: dict) -> None:
        if mode == RULE_MODE:
            self.rule_jobs += 1
            self.rule_replay.save()
        if not self.rule_on or self.episodes % ON_TARGET_EVERY:
            return
        share = on_target(self.replay, ON_TARGET_OVER)
        rule_share = on_target(self.rule_replay, ON_TARGET_OVER)
        self.say(f"on target: {share:.3f} of the run's latest positions, {rule_share:.3f} of the rule's")
        full = self.rule_replay.size + T2.T.EPISODE_FRAMES // 6 >= self.rule_replay.capacity
        if self.steps >= ON_TARGET_OVER and share >= ON_TARGET_HEALTHY or full:
            self.rule_on = False
            self.note(
                f"the rule's jobs stop after {self.rule_jobs}: on target {share:.3f} of the run's latest positions"
            )

    def episode(self, mode, log) -> dict:
        self.show_stage()
        result = super().episode(mode, log)
        result |= {"stage": self.stages.index, "stage_name": self.stages.stage.name}
        by_group = W.parts_of(result["reward_by_event"])
        result["reward_by_group"] = {name: round(float(v), 3) for name, v in zip(W.GROUP_NAMES, by_group)}
        result["stage_weights"] = [round(float(v), 3) for v in self.stages.weights(self.sac.steps)]
        if result["tide"] not in (R.TIDE_HIGH, UNKNOWN_U8):
            self.tide_wrong += 1
            self.note(
                f"job {log.number} read tide {result['tide']}, its seed {self.choice.seed} said high; {self.tide_wrong} so far"
            )
        result["tide_wrong_so_far"] = self.tide_wrong
        if mode == "eval":
            keep = (
                "near_rows",
                "within_10",
                "kills",
                "seconds_alive",
                "drowned",
                "timer_at_end",
                "reward",
                "reward_by_group",
                "pitch_median_deg",
                "on_screen_share",
                "ink_wasted_tanks",
                "bombs",
                "zr_near",
                "eggs",
                "boss_kills",
                "y_share",
            )
            self.row_jobs.append({k: result[k] for k in keep})
        return result

    def show_stage(self) -> None:
        self.live.extra = {"stage": self.stages.index, "stage_name": self.stages.stage.name}

    def evaluate(self, jobs: int, fixed: bool = False) -> dict:
        if self.args.one_seed is None:
            row = super().evaluate(jobs, fixed)
            if len(self.row_jobs) >= G.ROW_JOBS:
                self.close_row(G.ROW_JOBS)
            return row
        # A row at once, on the one seed, and every so often on the 12
        every = self.args.all_seeds_every
        self.row_on_all = every > 0 and self.rows_closed % every == every - 1
        size = G.ROW_JOBS if self.row_on_all else jobs
        row = super().evaluate(size, fixed)
        self.close_row(len(self.row_jobs))
        self.row_on_all = False
        self.rows_closed += 1
        return row

    def close_row(self, size: int) -> None:
        """A full row: the numbers a stage asks, and the stage."""
        if not size:
            return
        row = G.row_of(self.row_jobs[:size])
        self.row_jobs = self.row_jobs[size:]
        before = self.stages.index
        baseline = not self.baseline_done
        reached = not baseline and self.stages.check(row, self.sac.steps)
        row |= {
            "step": self.steps,
            "updates": self.sac.steps,
            "stage": self.stages.index,
            "baseline": baseline,
            "table": W.TABLE_VERSION,
            "seeds": 12 if self.args.one_seed is None or self.row_on_all else 1,
            "one_seed": self.args.one_seed,
        }
        with open(self.out / "stage-rows.jsonl", "a") as file:
            file.write(json.dumps(row) + "\n")
        self.say(f"row of the 12 seeds: {row}")
        if reached:
            self.note(f"stage {self.stages.index}, {self.stages.stage.name}, reached on {row}, from stage {before}")
            if row["seeds"] == 1:
                self.note("that row was on one seed, which says less than one on the 12")
            self.show_stage()
        for falling in self.stages.below(row):
            self.note(f"stage {self.stages.index} stands, but this row shows {falling}")

    def extra_state(self) -> dict:
        self.rule_replay.save()
        return {
            "stages": self.stages.state(),
            "rule_on": self.rule_on,
            "rule_jobs": self.rule_jobs,
            "row_jobs": self.row_jobs,
            "baseline_done": self.baseline_done,
            "rows_closed": self.rows_closed,
            "tide_wrong": self.tide_wrong,
        }

    def load_extra(self, state: dict) -> None:
        self.stages.load(state["stages"])
        self.rule_on, self.rule_jobs = state["rule_on"], state["rule_jobs"]
        self.row_jobs, self.baseline_done = state["row_jobs"], state["baseline_done"]
        self.tide_wrong = state["tide_wrong"]
        self.rows_closed = state.get("rows_closed", 0)


def on_target(replay: Replay2, last: int) -> float:
    """The share of a replay's latest positions with a lesser Salmonid within 10 units and 10 degrees."""
    if not replay.size:
        return 0.0
    places = np.arange(max(replay.at - last, 0), replay.at)
    columns = np.array(replay.columns["salmonids"][places], np.float32)[:, :, [3, 7]]
    kinds = np.array(replay.columns["kinds"][places], np.int64)
    lesser = (kinds == W.KIND_CHUM) | (kinds == W.KIND_COHOCK) | (kinds == W.KIND_SMALLFRY)
    near = lesser & (columns[..., 0] * O.UNITS < 10)
    return float((near & (columns[..., 1] * 180 <= 10)).any(1).mean())


def main() -> None:
    parser = make_parser()
    T2.run_main(parser, Loop3, extra_paths=("rule_replay", "terrain"))


def make_parser():
    parser = T2.parser()
    parser.add_argument("--rule-replay", type=Path, required=True, help="the rule's positions, a folder of their own")
    parser.add_argument("--rule-capacity", type=int, default=80_000)
    parser.add_argument("--rule-share", type=float, default=0.25)
    parser.add_argument(
        "--rule-every", type=int, default=2, help="one job in this many is the rule's, for a while; 0 none"
    )
    parser.add_argument("--terrain", type=Path, help="the stage's height map: the terrain token")
    parser.add_argument("--baseline", action="store_true", help="first a no-noise row of the model as it stands")
    parser.add_argument("--one-seed", type=int, help="every job on this one of the sweep's seeds")
    parser.add_argument(
        "--all-seeds-every", type=int, default=6, help="with --one-seed: a row on the 12, every so many"
    )
    parser.add_argument("--aim-formula", action="store_true", help="the aim's term by formula: off unless told")
    return parser


if __name__ == "__main__":
    main()
