"""Nets against each other on the same fresh waves (``python -m agentzero.rl.waves.exams``).

Every net plays waves drawn from the same seeds, so the first net's job ``k`` and another's are the same wave
and their difference is told by pairs, which says far more than two means. A net named with ``:look`` at its
end looks ahead before each move (``--look``), by the value beside it (``<net>.v``).
"""

import argparse
import shlex
import time
from pathlib import Path

import numpy as np

from agentzero.rl.waves import gym as G
from agentzero.rl.waves.learn import EXAM_SEED, EXAM_VISIT, WHOLE_WAVE, Settings


def spread(x) -> str:
    """The mean and its standard error."""
    x = np.asarray(x, float)
    return f"{x.mean():.2f} +- {x.std() / max(len(x) - 1, 1) ** 0.5:.2f}"


def told(
    name: str, level: str, jobs: list[dict], against: list[dict] | None = None
) -> list[str]:
    """An exam in lines; ``against``: the first net's jobs on the same waves."""
    seconds, eggs = G.last(jobs, "t") / G.FRAMES, G.last(jobs, "banked")
    whole = (G.last(jobs, "alive") > 0).mean()
    rate = G.summary(jobs)
    said = (
        f"{len(jobs)} waves",
        f"lives {spread(seconds)} s, middle {np.median(seconds):.0f}, to the end {whole:.3f}",
        f"eggs {spread(eggs)}, 4 or more {np.mean(eggs >= 4):.2f}",
        f"bosses killed {spread(G.last(jobs, 'killed'))}, one lives {rate['boss_life_s']} s",
        f"a minute: deaths {rate['deaths_min']}, kills {rate['kills_min']}, eggs {rate['eggs_min']}",
    )
    lines = [f"{name} {level}: {'; '.join(said)}"]
    if against is not None and len(against) == len(jobs):
        more = seconds - G.last(against, "t") / G.FRAMES
        lines.append(f"    against the first, by pairs: {spread(more)} s")
    return lines


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Nets against each other on the same fresh waves."
    )
    parser.add_argument("nets", nargs="+", metavar="name=net[:look]")
    parser.add_argument(
        "--bot", required=True, help="the command that starts grizzco-bot"
    )
    parser.add_argument("--exam", type=Path, required=True, help="where exams begin")
    parser.add_argument("--levels", default="h100")
    parser.add_argument("--jobs", type=int, default=256)
    parser.add_argument("--at-once", type=int, default=Settings.atonce)
    parser.add_argument("--look", default="8x4x120", help="moves x worlds x frames")
    parser.add_argument(
        "--world", default="", help="the offline world's switches, NAME=value ..."
    )
    parser.add_argument(
        "--hurt", action="store_true", help="what took the player's HP, too"
    )
    args = parser.parse_args()
    visits = max(args.jobs // EXAM_VISIT, 1)
    settings = [
        f"drift={Settings.drift}",
        f"feet={Settings.feet}",
        f"frames={WHOLE_WAVE}",
    ]
    settings += [f"stop={WHOLE_WAVE}", f"jobs={args.at_once}", f"seeds={visits}"]
    first: dict[str, list] = {}
    for named in args.nets:
        name, net = named.split("=", 1)
        look = net.endswith(":look")
        net = net.removesuffix(":look")
        world = dict(pair.split("=", 1) for pair in args.world.split())
        if look:
            world["GB_NET_LOOK"] = args.look
        with G.Gym(shlex.split(args.bot), args.exam, *settings, env=world) as gym:
            for level in args.levels.split(","):
                began = time.monotonic()
                how = "look" if look else "greedy"
                jobs = gym.round(net, visits * EXAM_VISIT, EXAM_SEED, how, level)
                print(*told(name, level, jobs, first.get(level)), sep="\n")
                print(f"    in {time.monotonic() - began:.0f} s", flush=True)
                if args.hurt:
                    print("    hurt by, HP a minute:", G.hurt_by(jobs))
                first.setdefault(level, jobs)


if __name__ == "__main__":
    main()
