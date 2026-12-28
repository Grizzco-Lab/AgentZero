"""The client of ``grizzco-bot gym``: rounds of jobs told over a pipe, their moves read from shared memory.

The bot is started once with a list of moments to begin from. A round is a line on its standard input,
``<weights> <out> <jobs> <seed> <how> <level>``, answered by ``done``; job ``k``'s moves are then in
``<out>.<k>``: u32 moves and the moment it began at, :data:`TOLD` as f32 and the page the net saw as f16 for
each move, then either what a pupil's eye knew (:data:`EYE_MAP`, :data:`EYE_OWN`) or the tries of a look
ahead. The last row of a job is its end, no move.

``how``: ``greedy`` makes the best move, ``sample`` draws it, ``look`` looks ahead before each and ``teach``
does so to learn from. ``level``: ``h100`` or ``h40-100``, whole waves at a hazard or one drawn between two.
"""

import json
import os
import shutil
import struct
import subprocess
import tempfile
from collections import Counter
from pathlib import Path

import numpy as np

TOLD = (
    "way", "gun", "long", "logp",  # the move, and the log of its chance
    "hp", "ink", "banked", "held", "bosses", "left", "whole", "lying",
    "killed", "lessers", "alive", "t",
    "goal", "aimed",
)  # fmt: skip
"""What is told of a move beside the page: ``banked`` eggs, the worth of one ``held``, ``bosses`` alive,
what is ``left`` of them by their eggs' worth against that when ``whole``, the worth of the eggs ``lying``,
bosses ``killed`` and ``lessers``, ``alive``, the frame ``t``; what a goal paid and whether there is one."""
COLUMN = {name: k for k, name in enumerate(TOLD)}

ME = 52
WAYS, WAY = 24, 14
LESSERS, LESSER = 10, 14
BOSSES, BOSS = 5, 46
THINGS, THING = 6, 16
LANDS, LAND = 5, 9
EGGS, EGG = 5, 5
WAVE = 16
GOAL = 12
"""How the page is laid out, as ``gym.rs`` writes it: the player, 24 ways with what lies along each, then
so many lessers, bosses, thrown things, landings and eggs, the nearest first, and the wave; a net that knows
goals has one more part."""
SEES = (
    ME
    + WAYS * WAY
    + LESSERS * LESSER
    + BOSSES * BOSS
    + THINGS * THING
    + LANDS * LAND
    + EGGS * EGG
    + WAVE
)

ACTS = 1 + WAYS + 3
"""What the feet can do: stay, go one of the ways, dive to refill, get off what is near, fetch the nearest
egg and bring it home."""
GUNS = 3 + BOSSES
"""What the gun can: meet what bites on a swim, what comes, the way ahead, or one of the bosses."""
LONGS = 4
"""For how long: 12, 24 or 48 frames, or 12 with a press of the special."""

EYE_MAP, EYE_OWN = 58, 52
"""What a pupil's eye knows (``eyes.rs``): by way, a byte each, and of itself, halves."""
TRY = 5
"""A look's try: the move (way, gun, long), the worlds it was played on in, what it came to."""

FRAMES = 60


class Gym:
    """A running ``grizzco-bot gym``. ``bot`` is the command that starts it, whatever caps it needs
    included; ``starts`` its list of moments; ``settings`` more of its arguments; ``env`` what is set beside
    the environment, the offline world's switches."""

    def __init__(
        self, bot: list[str], starts: str | Path, *settings: str, env=None, log=None
    ):
        memory = "/dev/shm" if os.path.isdir("/dev/shm") else None
        self.folder = Path(tempfile.mkdtemp(prefix="gym-", dir=memory))
        with open(log or os.devnull, "a") as err:
            self.process = subprocess.Popen(
                [*bot, "gym", str(starts), *settings],
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=err,
                text=True,
                env={**os.environ, **(env or {})},
            )
        words = self._answer("ready").split()
        self.moments, self.sees, acts, guns, _longs, told = map(int, words[1:12:2])
        if (acts, guns, told) != (ACTS, GUNS, len(TOLD)) or self.sees not in (
            SEES,
            SEES + GOAL,
        ):
            self.close()
            raise ValueError(f"the bot's gym is laid out otherwise: {' '.join(words)}")

    def _answer(self, word: str) -> str:
        line = self.process.stdout.readline()
        if not line.startswith(word):
            raise RuntimeError(f"the gym said {line!r} for {word!r}; its log has more")
        return line

    def round(
        self, weights: str | Path, jobs: int, seed: int, how="sample", level="-"
    ) -> list[dict]:
        """Plays ``jobs`` jobs by the net in ``weights`` and gives each as arrays (:func:`read_job`)."""
        out = self.folder / "round"
        self.process.stdin.write(f"{weights} {out} {jobs} {seed} {how} {level}\n")
        self.process.stdin.flush()
        self._answer("done")
        played = []
        for k in range(jobs):
            path, by = Path(f"{out}.{k}"), Path(f"{out}.{k}.json")
            if not path.exists():
                continue
            job = read_job(path.read_bytes(), self.sees)
            path.unlink()
            if by.exists():
                job["by"] = json.loads(by.read_text())
                by.unlink()
            played.append(job)
        return played

    def close(self) -> None:
        self.process.stdin.close()
        self.process.wait()
        shutil.rmtree(self.folder, ignore_errors=True)

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()


def read_job(data: bytes, sees: int) -> dict:
    """A job as the bot wrote it: ``at`` the moment it began at, ``told`` ``[n, len(TOLD)]``, ``seen`` ``[n,
    sees]``, and ``map`` and ``own`` or ``tries`` where it has them."""
    n, at = struct.unpack_from("<II", data)
    end = 8
    told = np.frombuffer(data, "<f4", n * len(TOLD), end).reshape(n, len(TOLD))
    end += told.nbytes
    seen = np.frombuffer(data, "<f2", n * sees, end).reshape(n, sees)
    end += seen.nbytes
    job = {"at": at, "told": told, "seen": seen}
    eye = WAYS * EYE_MAP
    if len(data) - end == n * (eye + 2 * EYE_OWN):
        page = np.frombuffer(data, "u1", -1, end).reshape(n, -1)
        job["map"], job["own"] = (
            page[:, :eye],
            np.ascontiguousarray(page[:, eye:]).view("<f2"),
        )
    elif n > 1 and len(data) > end:
        job["tries"] = np.frombuffer(data, "<f4", -1, end).reshape(n - 1, -1, TRY)
    return job


def column(job: dict, name: str) -> np.ndarray:
    """One of :data:`TOLD` of a job, by move."""
    return job["told"][:, COLUMN[name]]


def last(jobs: list[dict], name: str) -> np.ndarray:
    """One of :data:`TOLD` as each job ended."""
    return np.array([column(job, name)[-1] for job in jobs])


def summary(jobs: list[dict]) -> dict:
    """How a round went: seconds played, the share that lived to its end, and by the minute deaths, bosses
    and lessers killed and eggs home; ``boss_life_s`` is boss seconds over bosses killed, ``bosses`` how
    many were alive at once."""
    seconds, lived = last(jobs, "t") / FRAMES, last(jobs, "alive") > 0
    minutes = seconds.sum() / 60
    kills = last(jobs, "killed").sum()
    boss_minutes = sum(
        (column(j, "bosses")[:-1] * np.diff(column(j, "t"))).sum() for j in jobs
    )
    boss_minutes /= FRAMES * 60
    return {
        "jobs": len(jobs),
        "sec": round(float(seconds.mean()), 2),
        "lived": round(float(lived.mean()), 3),
        "deaths_min": round(float((~lived).sum() / minutes), 2),
        "kills_min": round(float(kills / minutes), 2),
        "boss_life_s": round(float(boss_minutes * 60 / max(kills, 1)), 1),
        "eggs_min": round(float(last(jobs, "banked").sum() / minutes), 2),
        "bosses": round(float(boss_minutes / minutes), 2),
        "lessers_min": round(float(last(jobs, "lessers").sum() / minutes), 1),
    }


def goal_summary(jobs: list[dict]) -> dict:
    """Of the jobs that were given bosses to kill: the share of their moves with one, how many of these died
    a minute, what was lost besides, and their kills a minute against the other jobs'."""
    given, others = [], []
    for job in jobs:
        (given if column(job, "aimed").any() else others).append(job)
    if not given:
        return {}
    pay = np.concatenate([column(job, "goal")[1:] for job in given])
    minutes = last(given, "t").sum() / FRAMES / 60
    goals = {
        "jobs": len(given),
        "aimed": round(
            float(np.concatenate([column(j, "aimed")[:-1] for j in given]).mean()), 2
        ),
        "dead_min": round(float((pay >= 1).sum() / minutes), 2),
        "lost_min": round(float(np.where(pay >= 1, pay - 1, pay).sum() / minutes), 2),
        "kills_min": summary(given)["kills_min"],
    }
    if others:
        goals["others_kills_min"] = summary(others)["kills_min"]
    return {"goals": goals}


def hurt_by(jobs: list[dict]) -> dict[str, int]:
    """What took the player's HP, by the minute, the most first (exams only: ``by`` is not told of jobs to
    learn from)."""
    total = Counter()
    for job in jobs:
        total.update({k: v for k, v in job["by"].items() if not k.startswith("us ")})
    minutes = last(jobs, "t").sum() / FRAMES / 60
    return {name: round(hp / minutes) for name, hp in total.most_common()}
