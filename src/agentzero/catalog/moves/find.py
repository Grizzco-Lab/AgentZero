"""The finders of the movement tricks, one rule each, working on a View (what an expert's table holds), and, run as
`python -m agentzero.catalog.moves.find [check KIND ...]`, their hit rate on the owner's games, whose truth is the game's own
state (KIND: its misses too).

  roll     B as a squid at speed with the stick swung off the way by 60 degrees and more in the third of a second before
           (the mean of two angles: from the way gone, and the stick's own largest swing)
  leap     B as a squid, no such swing, over a gap or up onto a ledge
  wall     1.2 and more up a steep face with ZL held (a surge's B too), and staying up there
  cancel   R for a moment out of a swim on the move, ZL let go for it and down again as R comes up
  thunder  a swim, a short burst (ZR), a swim again, going on, over ground not all ours
  throw    an egg (A) or a bomb (R let go) within 0.65 s of a squid's B
"""

import sys
from collections import defaultdict

import numpy as np

from agentzero.catalog.moves.view import View, edges, games, owner, truth
from agentzero.rl.terrain import Terrain

LAND = Terrain.load("/home/cjr/.local/share/grizzco-lab/terrain/Cop_Shakeup.npz")
WATER = {0: 7.0, 1: 11.0, 2: 15.0}
AIR = 0.6
"""A squid jump and a roll last about 36 frames."""
ROLL_TURN, ROLL_BEFORE, ROLL_AFTER = 60.0, 0.06, 0.085
WALL_RISE = 1.6


def ground(x, z, y) -> np.ndarray:
    """The height of the ground under places, at most 0.8 above the feet."""
    x, z = np.atleast_1d(x), np.atleast_1d(z)
    return np.array([float(LAND.ground(np.array([a]), np.array([b]), float(c) + 0.8)[0]) for a, b, c in zip(x, z, np.broadcast_to(y, x.shape))])


def turned(u, v) -> float:
    return float(np.degrees(np.arccos(np.clip(u @ v / max(np.hypot(*u) * np.hypot(*v), 1e-6), -1, 1))))


def over(a, b, tide: int) -> tuple[float, float]:
    """(rise, gap): how much higher b's ground is than a's, and the units on the straight way between them that lie 1.5
    and more under both ends, or under water."""
    m = max(int(np.hypot(b[0] - a[0], b[2] - a[2]) / 0.25), 2)
    w = np.linspace(0, 1, m + 1)
    top = max(a[1], b[1])
    g = ground(a[0] + (b[0] - a[0]) * w, a[2] + (b[2] - a[2]) * w, top + 0.4)
    low = ~np.isfinite(g) | (g < min(a[1], b[1]) - 1.5) | (np.nan_to_num(g, nan=-99) < WATER[tide] - 0.2)
    return float(b[1] - a[1]), float(low[1:-1].sum() * np.hypot(b[0] - a[0], b[2] - a[2]) / m)


def steep(a, b, y0: float, y1: float) -> bool:
    """A step of 1.0 and more in the ground between two places, or within 1.5 units about them."""
    for turn in (0.0, 0.5, 1.0, 1.5):
        d = b - a
        d = d / max(np.hypot(*d), 1e-6) if np.hypot(*d) > 0.3 else np.array([1.0, 0.0])
        c, s_ = np.cos(turn * np.pi / 2), np.sin(turn * np.pi / 2)
        d = np.array([d[0] * c - d[1] * s_, d[0] * s_ + d[1] * c])
        ends = a - 1.5 * d, b + 1.5 * d
        w = np.linspace(0, 1, 25)[:, None]
        q = ends[0] + (ends[1] - ends[0]) * w
        g = ground(q[:, 0], q[:, 1], y1 + 0.3)
        g = g[np.isfinite(g)]
        if len(g) > 1 and np.abs(np.diff(g)).max() >= 1.0 and g.max() > y0 + 1.0:
            return True
    return False


def spot(v: View, t: float, near: float = 0.15) -> tuple[float, float, float]:
    """The place about a time, its height the ground's under it."""
    i, j = v.at(t - near), v.at(t + near) + 1
    return float(np.median(v.x[i:j])), float(np.median(v.y[i:j])), float(np.median(v.z[i:j]))


def lands(v: View, t: float) -> float:
    """When a leap begun at t is on the ground again: the first two places from 0.3 s on that lie on the map's ground."""
    a, z = v.at(t + 0.3), min(v.at(t + 1.0), len(v.t) - 2)
    g = ground(v.x[a : z + 2], v.z[a : z + 2], v.y[a : z + 2])
    on = np.abs(v.y[a : z + 2] - g) < 0.4
    k = next((k for k in range(z - a + 1) if on[k] and on[k + 1]), None)
    return float(v.t[a + k]) if k is not None else t + 0.8


def finds(v: View) -> list[dict]:
    out = []

    def add(kind, t, end, **more):
        out.append({"kind": kind, "t": float(t), "end": float(end), "from": spot(v, t), "to": spot(v, end)} | more)

    B, tb = v.B, v.tb
    leaps = []
    last = -9.0
    for a, _ in edges(B["b"]):
        t = tb[a]
        if t < v.t[0] + 1 or t > v.t[-1] - 1.2 or t - last < 0.45 or v.held("zl", t - 0.17, t + 0.02) < 0.6:
            continue
        last = t
        now = v.stick(t - 0.02, t + 0.06)
        i, j = v.at(t - 0.4), v.at(t - 0.05)
        way = np.array([v.x[j] - v.x[i], v.z[j] - v.z[i]])
        push = np.hypot(*now) > 0.4
        swing = [turned(q, now) for q in (v.stick(t - k - 0.04, t - k) for k in (0.05, 0.1, 0.15, 0.2, 0.25, 0.3)) if np.hypot(*q) > 0.4]
        off = turned(way, now) if np.hypot(*way) > 0.8 else 0.0
        turn = (max(swing, default=0.0) + off) / 2 if push else 0.0
        was, far = v.speed(t - 0.4, t - 0.05), v.speed(t + 0.05, t + 0.55)
        leaps.append(t)
        if turn >= ROLL_TURN and was > ROLL_BEFORE and far > ROLL_AFTER:
            kind = "roll"
        else:
            kind = "jump"
        end = lands(v, t)
        rise, gap = over(spot(v, t - 0.05, 0.1), spot(v, end + 0.05, 0.1), v.tide)
        add(kind, t, end, turn=turn, speed=far, rise=rise, gap=gap)
    # throws out of the leap
    for t in leaps:
        i, j = v.b(t + 0.03), v.b(t + 0.65)
        gone = [k for k in range(v.at(t), v.at(t + 0.75)) if v.egg[k] > 0.5 and v.egg[k + 1] < 0.5]
        if gone and B["a"][max(i - 2, 0) : j + 1].any():
            add("throw", v.t[gone[0]], t + AIR, what="egg", b=t)
        else:
            let = [z for s, z in edges(B["r"][i - 6 : j]) if i - 6 + z < j and i - 6 + z > i]
            if let and v.held("zl", t + 0.1, tb[i - 6 + let[0]]) < 0.7:
                add("throw", tb[i - 6 + let[0]], t + AIR, what="bomb", b=t)
    # walls: every rise of the feet that stays, its steep face under it
    n, i = len(v.t), 2
    low = np.array([np.median(v.y[max(k - 1, 0) : k + 2]) for k in range(n)])
    while i < n - 6:
        if low[i + 2] - low[i] < 0.5:
            i += 1
            continue
        j = i + 2
        while j < n - 5 and max(low[j + 1 : j + 4]) > low[j] + 0.25:
            j += 1
        rise = low[j] - low[i]
        stays = np.median(low[j : j + 5]) > low[j] - 0.6
        if rise >= WALL_RISE and stays and v.held("zl", v.t[i], v.t[j]) > 0.6 and v.speed(v.t[i], v.t[j]) < 0.09:
            a, b = np.array([v.x[i], v.z[i]]), np.array([v.x[j], v.z[j]])
            if rise >= 4 or steep(a, b, low[i], low[j]):
                add("wall", v.t[i], v.t[j], rise=float(rise), pillar=bool(not steep(a, b, low[i], low[j])))
        i = j + 1
    # the cancel
    for a, z in edges(B["r"]):
        t, end = tb[a], tb[min(z, len(tb) - 1)]
        if t < v.t[0] + 1 or t > v.t[-1] - 1 or end - t > 0.42:
            continue
        off = ~B["zl"][v.b(t - 0.05) : v.b(end + 0.05)]
        if v.held("zl", t - 0.35, t - 0.05) > 0.5 and off.any() and v.held("zl", end - 0.05, end + 0.08) > 0.4 and v.held("zl", end + 0.03, end + 0.17) > 0.7 and v.speed(t - 0.35, t) > 0.08:
            add("cancel", t, end)
    # the thunder step
    for a, z in edges(B["zr"]):
        t, end = tb[a], tb[min(z, len(tb) - 1)]
        if t < v.t[0] + 1 or t > v.t[-1] - 1.5 or end - t > 0.26 or v.held("zl", t - 0.27, t) < 0.6 and v.held("zl", t - 0.35, t - 0.08) < 0.6:
            continue
        if v.held("zl", end + 0.1, end + 0.45) < 0.7 or v.held("b", t - 0.2, end + 0.3) > 0 or v.speed(t - 0.2, end + 0.4) < 0.075:
            continue
        i, j = v.at(t - 0.2), v.at(end + 0.4) + 1
        if v.own[i:j].min() < 0.6:
            add("thunder", t, end, foul=float(1 - v.own[i:j].mean()))
    climbs = [(x["t"], x["end"]) for x in out if x["kind"] == "wall"]
    out = [x for x in out if x["kind"] not in ("jump", "roll") or not any(a - 0.1 <= x["t"] <= b for a, b in climbs)]
    return sorted(out, key=lambda x: x["t"])


def leap(x: dict) -> bool:
    """A jump that crosses a gap or goes up a ledge (its flight rises 1.7 at most)."""
    far = np.hypot(x["to"][0] - x["from"][0], x["to"][2] - x["from"][2])
    return x["kind"] == "jump" and far > 1.8 and (0.8 < x["rise"] < 1.9 or x["gap"] >= 1.0 and x["rise"] < 1.9)


def check(blur: float, seeds: int = 1) -> dict:
    """Per trick: the owner's true ones, how many are found, how many of the finds are true (within 0.35 s)."""
    n = defaultdict(lambda: [0, 0, 0, 0])
    wrong = defaultdict(list)
    for seed in range(seeds):
        for g in games():
            for v in owner(g, blur, seed):
                T, F = truth(v), finds(v)
                for x in T:
                    if x["kind"] == "jump":
                        x["gap"] = over(x["from"], x["to"], v.tide)[1]
                T = [x for x in T if v.t[0] + 1 <= x["t"] <= v.t[-1] - 1.5]
                F = [x for x in F if v.t[0] + 1 <= x["t"] <= v.t[-1] - 1.5]
                sets = {"roll": (T, F, "roll"), "wall": (T, F, "wall"), "cancel": (T, F, "cancel"), "thunder": (T, F, "thunder"), "throw": (T, F, "throw"),
                        "leap": ([x | {"kind": "leap"} for x in T if leap(x)], [x | {"kind": "leap"} for x in F if leap(x)], "leap"),
                        "squid B": ([x | {"kind": "q"} for x in T if x["kind"] in ("roll", "jump")], [x | {"kind": "q"} for x in F if x["kind"] in ("roll", "jump")], "q")}
                for name, (ts, fs, kind) in sets.items():
                    ts, fs = [x for x in ts if x["kind"] == kind], [x for x in fs if x["kind"] == kind]
                    slack = 0.7 if kind == "wall" else 0.35
                    got = [any(abs(x["t"] - y["t"]) <= slack for y in fs) for x in ts]
                    good = [any(abs(x["t"] - y["t"]) <= slack for y in ts) for x in fs]
                    c = n[name]
                    c[0] += len(ts)
                    c[1] += sum(got)
                    c[2] += len(fs)
                    c[3] += sum(good)
                    wrong[name] += [("missed", v.name, v.first, round(x["t"], 2), {k: round(q, 2) for k, q in x.items() if isinstance(q, float)}) for x, ok in zip(ts, got) if not ok]
                    wrong[name] += [("not so", v.name, v.first, round(x["t"], 2), {k: round(q, 2) for k, q in x.items() if isinstance(q, float)}, "true there:", [(y["kind"], round(y["t"] - x["t"], 2), round(y.get("rise", 9), 1), round(y.get("gap", 9), 1)) for y in T if abs(y["t"] - x["t"]) < 0.9]) for x, ok in zip(fs, good) if not ok]
    print(f"blur {blur}:")
    for name, (t, got, f, good) in n.items():
        print(f"   {name:8s} true {t / seeds:5.0f}, found {got / max(t, 1):4.0%} | finds {f / seeds:5.0f}, right {good / max(f, 1):4.0%}")
    return wrong


if __name__ == "__main__":
    wrong = check(0.0)
    if len(sys.argv) > 2:
        for name in sys.argv[2:]:
            print(name)
            for x in wrong[name][:30]:
                print("     ", *x)
        sys.exit()
    check(1.0, 3)
    check(2.0, 3)
