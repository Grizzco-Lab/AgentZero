"""PPO on whole waves in the bot's offline world (``python -m agentzero.rl.waves.learn``).

Each round plays some thousand jobs by the net as it is (:class:`~agentzero.rl.waves.gym.Gym`), pays their
moves by :func:`rewards` and makes a few epochs of PPO on them. The nets are :class:`~.sets.Sets`: a policy
and a critic. ``--bot`` is the command the bot is started by, with whatever caps and environment it needs;
the two lists of moments are where jobs to learn from and exams begin (``grizzco-bot gym-cut``).

::

    python -m agentzero.rl.waves.learn runs/waves/a --bot "grizzco-bot" --starts wave.txt \\
        --exam fresh.txt levels=h40-100 lr=2e-4 world=GB_HOME_TIME=home.bin

**The run's folder:** ``settings.json``, ``log.jsonl``, ``latest.pt`` with everything to go on from,
``latest.net`` and ``latest.net.v`` for the bot, ``r<round>.pt``. Two files steer it while it runs, read
before every round: ``ctl.json`` may change any of :class:`Settings`, ``STOP`` ends it, saved.

**Learning from looks ahead** (``looks``): beside the rounds the bot plays jobs in which it tries several
moves before each it makes, plays each on in the same few worlds, and says what each came to
(``gym/ahead.rs``). :class:`Lessons` keeps the latest and pulls the policy toward what came out best.
"""

import argparse
import json
import os
import queue
import shlex
import sys
import threading
import time
from dataclasses import asdict, dataclass, fields
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from agentzero.rl.waves import gym as G
from agentzero.rl.waves.sets import Sets, chance, entropy

WHOLE_WAVE = 6000
"""Frames a job may last: the wave's 100 s."""
WAIT = 12
"""The frames ``gamma`` is for, the least a move goes on."""
SEED_STEP, LOOK_SEED_STEP = 1000003, 7000003
EXAM_SEED = 11
EXAM_VISIT = 64
"""An exam's jobs from one moment."""


@dataclass
class Settings:
    """What a run goes by; any of them ``name=value`` on the command line or in ``ctl.json``."""

    levels: str = "h0-60"
    """The hazards waves are drawn at."""
    jobs: int = 4000
    """A round's."""
    atonce: int = 6
    """Jobs the bot plays at once, a process each."""
    seeds: int = 8
    """Jobs from one moment, one after another."""
    rounds: int = 100000
    gamma: float = 0.995
    lam: float = 0.95
    lr: float = 5e-4
    vlr: float = 5e-4
    """The critic's."""
    ent: float = 0.004
    epochs: int = 4
    batch: int = 16384
    clip: float = 0.2
    kl: float = 0.03
    """A round's epochs end once the policy is this far from the one that played, a batch at half more."""
    warm: int = 6
    """Rounds at the start in which only the critic learns."""
    ema: float = 0.95
    """The net that is examined and looks ahead is this mean of the policy over rounds."""
    trunk: int = 768
    vtrunk: int = 1024

    egg: float = 1.0
    """The rewards, by the move: an egg home."""
    held: float = 0.6
    """The worth of the state: an egg in hand, by its worth (0.2 more for any),"""
    lying: float = 0.4
    """an egg that lies there, by how soon it can be home,"""
    hp: float = 1.0
    """and all of the HP."""
    damage: float = 0.25
    """A third of what a boss's damage is worth, by its eggs."""
    kill: float = 0.5
    alive: float = 0.04
    """A second alive."""
    boss: float = 0.006
    """What a boss alive costs a second, at most six of them."""
    death: float = 5.0
    goal: float = 1.0
    """What a goal's own pay counts, where the bot gives goals."""

    evalevery: int = 20
    exams: str = "h100,h60,h0"
    examjobs: int = 256

    looks: str = ""
    """Looks ahead to learn from: ``<moves>x<worlds>x<frames>``, none when empty."""
    looklevels: str = "h60-100"
    lookatonce: int = 8
    lookbatch: int = 48
    lookw: float = 1.0
    looktau: float = 0.15
    """How sharply what a try came to tells: a move worth this much more is e times as likely."""
    lookshrink: float = 4.0
    """A try's worth is drawn to the look's middle as if by so many worlds more."""
    lookmem: int = 250000
    lookmin: int = 4096
    lookn: int = 256

    drift: float = 0.015
    """The offline world's noise: of its things a frame,"""
    feet: float = 0.3
    """and of the feet a move."""
    world: str = ""
    """The offline world's switches for every job, ``NAME=value`` with spaces between."""
    learn: str = ""
    """More of them for the jobs to learn from alone."""
    threads: int = 2

    def put(self, name: str, value) -> None:
        kind = type(getattr(self, name))
        setattr(self, name, str(value) if kind is str else kind(float(value)))


def potential(told: np.ndarray, s: Settings) -> np.ndarray:
    """What each state of a job is worth by itself."""
    hp, held, lying, whole, left = (
        told[:, G.COLUMN[name]] for name in ("hp", "held", "lying", "whole", "left")
    )
    eggs = s.held * held + 0.2 * (held > 0) + s.lying * lying
    return s.hp * hp / 1000 + eggs + 3 * s.damage * (whole - left)


def rewards(told: np.ndarray, s: Settings) -> tuple[np.ndarray, np.ndarray]:
    """What each move of a job paid, and what it leaves of what comes after it (the discount over its
    frames). The worth of the state is a potential: it pays only as it changes, and nothing stands once the
    wave or the life is over."""

    def of(name):
        return told[:, G.COLUMN[name]]

    seconds = np.diff(of("t")) / G.FRAMES
    discount = s.gamma ** (seconds * G.FRAMES / WAIT)
    worth = potential(told, s)
    after = discount * worth[1:]
    after[-1] = 0.0
    living = s.alive - s.boss * np.minimum(of("bosses")[:-1], 6)
    paid = (
        s.goal * of("goal")[1:]
        + s.egg * np.diff(of("banked"))
        + s.kill * np.diff(of("killed"))
    )
    paid = (
        paid + after - worth[:-1] + seconds * living - s.death * (1 - of("alive")[1:])
    )
    return paid, discount


def advantages(paid, discount, values, lam: float) -> np.ndarray:
    """Generalised advantage estimates of a job's moves; ``values`` has the state after the last one too,
    which counts for nothing."""
    values = np.append(values[:-1], 0.0)
    off = (paid + discount * values[1:] - values[:-1]).tolist()
    keep = (discount * lam).tolist()
    out, after = [0.0] * len(off), 0.0
    for k in range(len(off) - 1, -1, -1):
        out[k] = after = off[k] + keep[k] * after
    return np.array(out, np.float32)


def sound(*tensors) -> bool:
    return all(bool(torch.isfinite(t).all()) for t in tensors)


def repeated(
    moves: torch.Tensor, there: torch.Tensor, worth: torch.Tensor
) -> torch.Tensor:
    """Which tries ``[B, k]`` begin with the same move as another that came to more: an errand's first
    move is often the net's own."""
    code = moves[:, :, 0] * 100 + moves[:, :, 1] * 10 + moves[:, :, 2]
    order = torch.arange(code.shape[1], device=code.device)
    earlier = order[None, None, :] < order[None, :, None]
    ahead = worth[:, None, :] > worth[:, :, None]
    ahead |= (worth[:, None, :] == worth[:, :, None]) & earlier
    same = code[:, :, None] == code[:, None, :]
    return (same & there[:, :, None] & there[:, None, :] & ahead).any(2)


class Lessons:
    """The latest looks: the pages, the moves tried and how likely each should be. All a look's tries
    together stay as likely as the net had them, since a look says nothing of the moves it did not try."""

    def __init__(self, policy: Sets, settings: Settings, device: str):
        self.policy, self.s, self.device = policy, settings, device
        self.kept: tuple[torch.Tensor, ...] | None = None

    def __len__(self) -> int:
        return 0 if self.kept is None else len(self.kept[0])

    @torch.no_grad()
    def take(self, jobs: list[dict], net: Sets) -> dict:
        """Adds jobs played with looks by ``net``; how much the looks moved it."""
        s, jobs = self.s, [job for job in jobs if "tries" in job]
        if not jobs:
            return {"looks": 0, "kept": len(self)}
        seen = np.concatenate([job["seen"][:-1] for job in jobs])
        tries = torch.from_numpy(np.concatenate([job["tries"] for job in jobs])).to(
            self.device
        )
        x = torch.from_numpy(seen).to(self.device)
        moves, there = tries[:, :, :3].long().clamp(min=0), tries[:, :, 0] >= 0
        worlds, worth = tries[:, :, 3], tries[:, :, 4]
        there = there & ~repeated(moves, there, worth)

        logp = chance(net(x.float()), moves).masked_fill(~there, -1e9)
        mass = logp.exp().sum(1, keepdim=True).clamp(max=0.999)
        was = F.softmax(logp, 1)
        middle = (worth.masked_fill(~there, 0.0) * was).sum(1, keepdim=True)
        gain = (worth - middle) * worlds / (worlds + s.lookshrink)
        should = F.softmax(logp + gain / s.looktau, 1)
        now = F.softmax(
            chance(self.policy(x.float()), moves).masked_fill(~there, -1e9), 1
        )

        new = (x, moves, should * mass, there)
        if self.kept is not None:
            new = tuple(
                torch.cat([old, more])[-s.lookmem :]
                for old, more in zip(self.kept, new)
            )
        self.kept = new
        return {
            "looks": len(x),
            "kept": len(self),
            "mass": round(float(mass.mean()), 3),
            "moved": round(float(divergence(should, was)), 3),
            "fresh": round(float(divergence(should, now)), 3),
            "best_new": round(
                float((should.argmax(1) != was.argmax(1)).float().mean()), 3
            ),
        }

    def loss(self) -> torch.Tensor:
        """The cross entropy of some of them, the moves not tried as one."""
        some = torch.randint(len(self), (self.s.lookn,), device=self.device)
        x, moves, should, there = (kept[some] for kept in self.kept)
        logp = chance(self.policy(x.float()), moves)
        rest = 1 - logp.masked_fill(~there, -1e9).exp().sum(1)
        others = (1 - should.sum(1)) * rest.clamp(min=1e-4).log()
        return -((should * logp.clamp(min=-30)).sum(1) + others).mean()


def divergence(p: torch.Tensor, q: torch.Tensor) -> torch.Tensor:
    return (p * (p.clamp(min=1e-9) / q.clamp(min=1e-9)).log()).sum(1).mean()


class Looker(threading.Thread):
    """Plays jobs with looks ahead beside the rounds, by the latest nets it was given (``weights`` and
    ``weights.v``); half its jobs go by the look and half by the net itself, so that it is told what is best
    where it gets to by itself too."""

    def __init__(self, play, weights: Path, settings: Settings, seed: int):
        super().__init__(daemon=True)
        self.play, self.weights, self.s, self.seed = play, weights, settings, seed
        self.played: queue.Queue = queue.Queue(2)

    def run(self) -> None:
        for k in range(sys.maxsize):
            seed = self.seed + k * 1009
            jobs = self.play(
                self.weights, self.s.lookbatch, seed, "teach", self.s.looklevels
            )
            self.played.put(jobs)


class Learner:
    def __init__(
        self, run: Path, settings: Settings, bot, starts: Path, exam: Path, device: str
    ):
        self.run, self.s, self.device = run, settings, device
        run.mkdir(parents=True, exist_ok=True)
        (run / "settings.json").write_text(json.dumps(asdict(settings), indent=1))
        self.began = time.monotonic()
        self._bot, self._starts = bot, starts
        self.gym = self._gym(starts, settings.atonce, settings.seeds, settings.learn)
        self.exam_gym = self._gym(
            exam, settings.atonce, max(settings.examjobs // EXAM_VISIT, 1), ""
        )
        self.look_gym: G.Gym | None = None
        sees = self.gym.sees
        self.policy = Sets(settings.trunk, sees=sees).to(device)
        self.critic = Sets(settings.vtrunk, value=True, sees=sees).to(device)
        self.mean = Sets(settings.trunk, sees=sees).to(device).requires_grad_(False)
        self.mean.load_state_dict(self.policy.state_dict())
        self.adam = torch.optim.Adam(
            [
                {"params": self.policy.parameters(), "lr": settings.lr},
                {"params": self.critic.parameters(), "lr": settings.vlr},
            ],
            eps=1e-5,
        )
        self.round = self.begun = 0
        self.lessons = (
            Lessons(self.policy, settings, device) if settings.looks else None
        )
        self.looker: Looker | None = None

    def _gym(self, starts: Path, at_once: int, seeds: int, more: str) -> G.Gym:
        s = self.s
        world = dict(pair.split("=", 1) for pair in f"{s.world} {more}".split())
        settings = [
            f"drift={s.drift}",
            f"feet={s.feet}",
            f"frames={WHOLE_WAVE}",
            f"stop={WHOLE_WAVE}",
        ]
        settings += [f"jobs={at_once}", f"seeds={seeds}"]
        return G.Gym(self._bot, starts, *settings, env=world, log=self.run / "gym.log")

    def say(self, line: dict) -> None:
        text = json.dumps(line)
        print(text, flush=True)
        with open(self.run / "log.jsonl", "a") as log:
            log.write(text + "\n")

    def start_from(self, weights: Path) -> None:
        """Begins from a run's nets for the bot, ``weights`` and ``weights.v``."""
        self.policy.read(weights)
        self.critic.read(f"{weights}.v")
        self.mean.load_state_dict(self.policy.state_dict())

    def resume(self, path: Path) -> None:
        kept = torch.load(path, weights_only=True, map_location=self.device)
        for name in ("policy", "critic", "mean", "adam"):
            getattr(self, name).load_state_dict(kept[name])
        self.round = self.begun = kept["round"]

    def save(self, path: Path) -> None:
        state = {
            n: getattr(self, n).state_dict()
            for n in ("policy", "critic", "mean", "adam")
        }
        new = path.with_suffix(".new")
        torch.save(dict(state, round=self.round), new)
        os.replace(new, path)

    def steer(self) -> bool:
        """Takes what ``ctl.json`` changes; whether to go on."""
        try:
            changes = json.loads((self.run / "ctl.json").read_text())
        except FileNotFoundError:
            changes = {}
        for name, value in changes.items():
            before = getattr(self.s, name)
            self.s.put(name, value)
            if getattr(self.s, name) != before:
                self.say(
                    {"set": name, "to": getattr(self.s, name), "round": self.round}
                )
        for group, lr in zip(self.adam.param_groups, (self.s.lr, self.s.vlr)):
            group["lr"] = lr
        return not (self.run / "STOP").exists()

    def learn(self) -> None:
        first = True
        while self.round < self.s.rounds and self.steer():
            self._look_ahead()
            weights = self.gym.folder / "policy.net"
            self.policy.write(weights)
            began = time.monotonic()
            seed = SEED_STEP * (self.round + 1)
            jobs = self.gym.round(weights, self.s.jobs, seed, "sample", self.s.levels)
            played = time.monotonic()
            line = self.update(jobs)
            keep = self.s.ema if self.round - self.begun >= 10 else 0.0
            with torch.no_grad():
                for mean, now in zip(self.mean.parameters(), self.policy.parameters()):
                    mean.lerp_(now, 1 - keep)
            self.say(
                dict(
                    round=self.round,
                    **line,
                    play_s=round(played - began, 1),
                    learn_s=round(time.monotonic() - played, 1),
                    **G.summary(jobs),
                    **G.goal_summary(jobs),
                )
            )
            self.round += 1
            if self.round % self.s.evalevery == 0 or first:
                self.save(self.run / "latest.pt")
                self.exam()
            if self.round % 100 == 0:
                self.save(self.run / f"r{self.round}.pt")
            first = False
        self.save(self.run / "latest.pt")

    def _look_ahead(self) -> None:
        """Gives the looker the nets as they are and takes what it has played."""
        if self.lessons is None:
            return
        weights = self.gym.folder / "look.net"
        self.critic.write(f"{weights}.v")
        self.mean.write(weights)
        if self.looker is None:
            # A bomb where one would go in is among a look's tries already
            more = f"{self.s.learn} GB_LOB_TRY=0 GB_NET_LOOK={self.s.looks}"
            self.look_gym = self._gym(self._starts, self.s.lookatonce, 1, more)
            seed = LOOK_SEED_STEP * (self.round + 1)
            self.looker = Looker(self.look_gym.round, weights, self.s, seed)
            self.looker.start()
        if not self.looker.is_alive():
            raise RuntimeError("the looks ahead ended; gym.log has more")
        for _ in range(self.looker.played.qsize()):
            taken = self.lessons.take(self.looker.played.get(), self.mean)
            self.say({"lessons": taken, "round": self.round})

    def update(self, jobs: list[dict]) -> dict:
        """PPO on a round's jobs; its line for the log."""
        s, device = self.s, self.device
        x = torch.from_numpy(np.concatenate([job["seen"] for job in jobs])).to(device)
        with torch.no_grad():
            values = torch.cat(
                [self.critic(part.float())[:, 0] for part in x.split(65536)]
            )
        values = values.cpu().numpy()
        told = np.concatenate([job["told"] for job in jobs])
        gain, use = np.zeros(len(x), np.float32), np.ones(len(x), bool)
        total, start = [], 0
        for job in jobs:
            end = start + len(job["told"]) - 1  # the last row is the job's end, no move
            paid, discount = rewards(job["told"], s)
            gain[start:end] = advantages(paid, discount, values[start : end + 1], s.lam)
            use[end] = False
            total.append(paid.sum())
            start = end + 1
        fine = np.isfinite(told).all(1) & np.isfinite(gain) & np.isfinite(values)
        if (use & ~fine).any():
            self.say(
                {"round": self.round, "moves_without_numbers": int((use & ~fine).sum())}
            )
        use &= fine

        rows = torch.from_numpy(np.flatnonzero(use)).to(device)
        moves = torch.from_numpy(told[use, :3].astype(np.int64)).to(device)[:, None]
        old = torch.from_numpy(told[use, G.COLUMN["logp"]]).to(device)
        gains = torch.from_numpy(gain[use]).to(device)
        returns = gains + torch.from_numpy(values[use]).to(device)
        warm = self.round - self.begun < s.warm
        teach = not warm and self.lessons is not None and len(self.lessons) >= s.lookmin
        stats, taught, skipped, over = [], [], 0, False
        nets = [*self.policy.parameters()], [*self.critic.parameters()]
        for _epoch in range(s.epochs):
            for some in torch.randperm(len(rows), device=device).split(s.batch):
                page = x[rows[some]].float()
                scores = self.policy(page)
                change = chance(scores, moves[some])[:, 0] - old[some]
                ratio, spread = change.exp(), entropy(scores).mean()
                gained = gains[some]
                gained = (gained - gained.mean()) / (gained.std(correction=0) + 1e-8)
                clipped = ratio.clamp(1 - s.clip, 1 + s.clip)
                policy_loss = -torch.min(ratio * gained, clipped * gained).mean()
                value_loss = F.smooth_l1_loss(
                    self.critic(page)[:, 0], returns[some], beta=2.0
                )
                loss = 0.5 * value_loss
                if not warm:
                    loss = loss + policy_loss - s.ent * spread
                if teach:
                    lesson = self.lessons.loss()
                    loss = loss + s.lookw * lesson
                    taught.append(lesson.detach())
                self.adam.zero_grad(set_to_none=True)
                good = sound(loss)
                if good:
                    loss.backward()
                    good = sound(
                        *[torch.nn.utils.clip_grad_norm_(net, 1.0) for net in nets]
                    )
                if not good:
                    skipped += 1  # a step whose numbers are none is not made
                    self.adam.zero_grad(set_to_none=True)
                    continue
                self.adam.step()
                kl = ((ratio - 1) - change).clamp(max=1.0).mean().detach()
                stats.append(torch.stack([spread.detach(), kl]))
                over = not warm and float(kl) > 1.5 * s.kl
                if over:
                    break
            if over or (stats and float(stats[-1][1]) > s.kl):
                break
        if not stats or not sound(*nets[0], *nets[1]):
            raise SystemExit(
                f"round {self.round}: no sound step; latest.pt is the last sound one"
            )

        spread = torch.stack([row[0] for row in stats]).mean()
        unexplained = np.var(gain[use]) / np.var(gain[use] + values[use])
        line = {
            "moves": len(rows),
            "reward": round(float(np.mean(total)), 2),
            "explained": round(float(1 - unexplained), 3),
            "ent": round(float(spread), 2),
            "kl": round(float(stats[-1][1]), 4),
            "steps": len(stats),
        }
        for name, most in (("way", G.ACTS), ("gun", G.GUNS), ("long", G.LONGS)):
            share = np.bincount(
                told[use, G.COLUMN[name]].astype(int), minlength=most
            ) / len(rows)
            if name == "way":  # a stay, a way, a refill, off, an egg
                share = [share[0], share[1 : 1 + G.WAYS].sum(), *share[1 + G.WAYS :]]
            line[f"{name}s"] = [round(float(v), 2) for v in share]
        if taught:
            line["lesson"] = round(float(torch.stack(taught).mean()), 3)
        if skipped:
            line["skipped"] = skipped
        return line

    def exam(self) -> None:
        """The mean net's best moves on the same fresh waves every time, a line for each hazard."""
        weights = self.run / "latest.net"
        self.mean.write(weights)
        self.critic.write(f"{weights}.v")
        jobs = max(self.s.examjobs // EXAM_VISIT, 1) * EXAM_VISIT
        for level in self.s.exams.split(","):
            played = self.exam_gym.round(weights, jobs, EXAM_SEED, "greedy", level)
            eggs = G.last(played, "banked")
            line = dict(
                eval=level,
                round=self.round,
                min=round((time.monotonic() - self.began) / 60, 1),
                eggs=round(float(eggs.mean()), 2),
                four=round(float((eggs >= 4).mean()), 3),
                reward=round(
                    float(
                        np.mean([rewards(j["told"], self.s)[0].sum() for j in played])
                    ),
                    2,
                ),
                **G.summary(played),
                **G.goal_summary(played),
                hurt=G.hurt_by(played),
            )
            self.say(line)

    def close(self) -> None:
        self.gym.close()
        self.exam_gym.close()
        if self.look_gym is not None:
            self.look_gym.process.terminate()  # in the middle of a round
            self.look_gym.close()


def main(argv: list[str] | None = None) -> None:
    names = ", ".join(field.name for field in fields(Settings))
    parser = argparse.ArgumentParser(
        description="PPO on whole waves in the bot's offline world."
    )
    parser.add_argument("run", type=Path, help="the run's folder")
    parser.add_argument(
        "settings", nargs="*", metavar="name=value", help=f"any of {names}"
    )
    parser.add_argument(
        "--bot", required=True, help="the command that starts grizzco-bot"
    )
    parser.add_argument(
        "--starts", type=Path, required=True, help="where jobs to learn from begin"
    )
    parser.add_argument("--exam", type=Path, required=True, help="and where exams do")
    parser.add_argument(
        "--start", type=Path, help="a run's latest.net to begin from, its .v beside it"
    )
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args(argv)
    settings = Settings()
    for pair in args.settings:
        settings.put(*pair.split("=", 1))
    torch.set_num_threads(settings.threads)
    torch.manual_seed(1)
    learner = Learner(
        args.run, settings, shlex.split(args.bot), args.starts, args.exam, args.device
    )
    if (args.run / "latest.pt").exists():
        learner.resume(args.run / "latest.pt")
    elif args.start:
        learner.start_from(args.start)
    try:
        learner.learn()
    finally:
        learner.close()


if __name__ == "__main__":
    main()
