"""A wave as the finders see it, the same for the experts and for the owner.

Places ten times a second (t, x, y, z, yaw, own = the share of our ink under the feet, egg in hand), buttons and the left
stick thirty times a second, the stick as a direction on the map. The experts' come from the tables read off their videos
(experts/ in the work folder: places by the eye, as they were read on 2026-12-28; buttons by the IDM, the corpus's labels). The
owner's come from the game's own rows (own/: the columns of 17 games on the emulator, and what they held), brought to the same rates; blur=1 adds
the eye's error to their places, so that a finder is tried under the experts' conditions. truth(): what the owner really
did, told by the game's motions at 60 frames a second.
"""

import json
from pathlib import Path

import numpy as np

from agentzero.catalog import PLACES, WORK
from agentzero.policy.corpus import CORPUS

HERE = WORK / "moves"
E = PLACES
OWN = HERE / "own"
COLS = "f wave timer x y z vx vy vz ny under motion ink hp pitch yaw zl zr b a r sx sz stick l3 l6 l10 lnear tide play".split()
C = {k: i for i, k in enumerate(COLS)}
SQUID = [*range(147, 159), *range(162, 167)]
"""The motions of a swimming squid."""
INFO = json.loads((E / "high.info.json").read_text())
WEAPON = {k["wave"]: k["weapon"] for k in map(json.loads, (E / "kills-new.jsonl").read_text().splitlines())}
BASKET = np.array([-25.5, 2.5])


class Game:
    """One game of the owner's: a column by its name; g the ground under the feet (0 ours, 1 bare, 2 the enemy's, 3 air, 4 a
    grate, 5 else)."""

    def __init__(self, path: Path):
        self.name, self.F = path.stem, np.load(path, allow_pickle=False)["F"]
        self.n, self.squid = len(self.F), np.isin(self.F[:, C["motion"]], SQUID)
        self.g = np.select([np.isin(self.F[:, C["under"]], q) for q in ((0,), (1,), (2, 3), (5,), (4,))], (0, 1, 2, 3, 4), 5)
        self.play = self.F[:, C["play"]] > 0

    def __getattr__(self, k: str) -> np.ndarray:
        if k in C:
            return self.F[:, C[k]]
        raise AttributeError(k)


def games():
    for path in sorted(OWN.glob("own_*.npz")):
        g = Game(path)
        if g.play.sum() > 300:
            yield g


def edges(m) -> np.ndarray:
    return np.flatnonzero(np.diff(np.r_[0, np.asarray(m).astype(int), 0])).reshape(-1, 2)


def mended(m, gap: int, least: int) -> np.ndarray:
    """A press with its short holes filled and its blips gone (the IDM flickers)."""
    m = m.copy()
    for a, z in edges(~m):
        if z - a <= gap and a > 0 and z < len(m):
            m[a:z] = True
    for a, z in edges(m):
        if z - a < least:
            m[a:z] = False
    return m


class View:
    """t, x, y, z, yaw, own, egg, less, sure: at 10 Hz. tb and B[button], sx, sz: at 30 Hz. bosses: [(name, t, x, z)]."""

    def at(self, tb: float) -> int:
        return int(np.clip(np.searchsorted(self.t, tb), 0, len(self.t) - 1))

    def b(self, t: float) -> int:
        return int(np.clip(np.searchsorted(self.tb, t), 0, len(self.tb) - 1))

    def speed(self, t0: float, t1: float) -> float:
        """Units a frame (1/60 s) in a straight line between two times (a swim is 0.18)."""
        i, j = self.at(t0), self.at(t1)
        return float(np.hypot(self.x[j] - self.x[i], self.z[j] - self.z[i]) / max((self.t[j] - self.t[i]) * 60, 1))

    def stick(self, t0: float, t1: float) -> np.ndarray:
        """The mean of the stick's pushes between two times, a direction on the map."""
        q = slice(self.b(t0), max(self.b(t1), self.b(t0) + 1))
        return np.array([self.sx[q].mean(), self.sz[q].mean()])

    def held(self, button: str, t0: float, t1: float) -> float:
        q = slice(self.b(t0), max(self.b(t1), self.b(t0) + 1))
        return float(self.B[button][q].mean())


def expert(name: str) -> View | None:
    D, (video, job, _) = E / name, name.rsplit("_", 2)
    try:
        table = json.loads((D / "table.json").read_text())
        p, about = np.load(D / "place.npz"), json.loads((D / "about.json").read_text())
        stand = np.load(D / "read.npz")["stand"][:, 6:9]
    except (OSError, ValueError, KeyError):
        return None
    R = table["rows"]
    v = View()
    v.name, v.who, v.weapon = name, INFO.get(name, {}).get("channel", "?"), WEAPON.get(name) or INFO.get(name, {}).get("weapon")
    v.video, v.wave0, v.real = name[:11], about["wave0"], False
    v.t = np.array([w["t"] for w in R], float)
    v.x, v.y, v.z, v.yaw, v.sure = (p[k].astype(float) for k in ("x", "y", "z", "yaw", "far"))
    v.sure = v.sure < 3
    v.tide = int(np.argmax(np.median(stand, 0)))
    for k in ("own", "egg", "hp", "tank"):
        setattr(v, k, np.array([w["me"][k] for w in R], float))
    v.less = [[(q[1], q[2]) for q in w["less"]] for w in R]
    v.eggs_on = [w["eggs_on"] for w in R]
    v.bosses = [(b["kind"], *pt) for b in table["bosses"] for pt in b["pts"]]
    v.events = table["events"]
    L = [json.loads(x) for x in (CORPUS / f"labels/v4/{video}/job-{job}.pred.jsonl").read_text().splitlines()]
    v.tb = np.arange(len(L)) / 30 - (about["wave0"] - about["job0"])
    v.B = {b: mended(np.array([b in q["buttons"] for q in L]), 2, 1) for b in ("zl", "zr", "b", "r", "a")}
    s = (np.array([q["left_stick"] for q in L], float) - 2048) / 1400
    s[np.hypot(s[:, 0], s[:, 1]) < 0.3] = 0
    yaw = np.interp(v.tb, v.t, np.unwrap(v.yaw))
    v.sx, v.sz = -np.cos(yaw) * s[:, 0] + np.sin(yaw) * s[:, 1], np.sin(yaw) * s[:, 0] + np.cos(yaw) * s[:, 1]
    # only the wave with some seconds about it
    keep = (v.tb > v.t[0]) & (v.tb < v.t[-1])
    v.tb, v.sx, v.sz = v.tb[keep], v.sx[keep], v.sz[keep]
    v.B = {k: m[keep] for k, m in v.B.items()}
    v.play = (v.t >= 0) & (v.t < 100)
    return v


def owner(g, blur: float = 0.0, seed: int = 0) -> list[View]:
    """The owner's game, a view a stretch of play without a hole in its frames."""
    held = np.load(OWN / (g.name.replace("own_", "owner_") + ".npz"))["P"]
    egg = np.interp(g.f, held[:, 0], held[:, 13]) > 0.5
    rng, out = np.random.default_rng(seed), []
    cut = np.flatnonzero((np.diff(g.f) > 2) | (np.diff(g.play.astype(int)) != 0)) + 1
    for a, z in zip(np.r_[0, cut], np.r_[cut, g.n]):
        if z - a < 600 or not g.play[a:z].all():
            continue
        k, j = np.arange(a, z, 6), np.arange(a, z - 1, 2)
        v = View()
        v.name, v.who, v.weapon, v.real, v.game, v.first = g.name, "own", "Splattershot", True, g, a
        v.t, v.tb = (k - a) / 60, (j - a) / 60
        v.x, v.y, v.z, v.yaw = g.x[k].copy(), g.y[k].copy(), g.z[k].copy(), g.yaw[k]
        if blur:
            n = len(k)
            # the smoothed eye's error wanders: its own size over about a second
            for name, sd in (("x", 0.55), ("z", 0.55), ("y", 0.3)):
                e = np.convolve(rng.normal(0, 1, n + 14), np.ones(8) / 8**0.5, "same")[7 : 7 + n]
                setattr(v, name, getattr(v, name) + blur * sd * e)
        own = (g.g == 0).astype(float)
        own[g.g == 3] = np.nan
        i, have = np.arange(a, z), ~np.isnan(own[a:z])
        v.own = np.interp(k, i[have], own[a:z][have]) if have.any() else np.ones(len(k))
        v.egg, v.hp, v.tank = egg[k].astype(float), g.hp[k] / 1000, g.ink[k]
        v.sure, v.tide, v.play = np.ones(len(k), bool), int(np.median(g.tide[a:z])), np.ones(len(k), bool)
        two = lambda m: (m[j] > 0) | (m[j + 1] > 0)
        v.B = {b: two(g.F[:, C[b]]) for b in ("zl", "zr", "b", "r", "a")}
        v.sx, v.sz = g.sx[j], g.sz[j]
        v.less, v.bosses = None, None
        out.append(v)
    return out


def truth(v: View) -> list[dict]:
    """What the owner really did in a view's stretch: kind, t (s in the view), end, from, to."""
    g, a0 = v.game, v.first
    z0 = a0 + int(v.t[-1] * 60)
    q = slice(a0, z0 + 1)
    F = {k: g.F[q, C[k]] for k in ("x", "y", "z", "b", "zl", "zr", "r", "a", "ink", "ny", "motion")}
    ground, squid = g.g[q], g.squid[q]
    n, mot, out = len(ground), F["motion"].astype(int), []
    held = np.load(OWN / (g.name.replace("own_", "owner_") + ".npz"))["P"]
    egg = np.interp(g.f[q], held[:, 0], held[:, 13]) > 0.5
    place = lambda i: tuple(float(F[k][min(max(i, 0), n - 1)]) for k in "xyz")

    def add(kind, i, j, **more):
        out.append({"kind": kind, "t": i / 60, "end": j / 60, "from": place(i - 6 if kind in ("roll", "jump") else i), "to": place(j)} | more)

    # in the air for 12 frames and more, B pressed as a squid: a leap; motion 158 in it: a roll
    leaps = []
    for a, z in edges(ground == 3):
        if z - a < 12 or a < 12 or z + 5 >= n or not (F["b"][max(a - 8, 0) : a + 3] > 0).any() or squid[a - 3 : a + 3].mean() < 0.5:
            continue
        roll = bool((mot[a:z] == 158).any())
        rise = F["y"][z + 3] - F["y"][a - 6]  # on its last frames on the ground a leaping squid is up by 0.4 already
        far = float(np.hypot(F["x"][z] - F["x"][a - 1], F["z"][z] - F["z"][a - 1]))
        leaps.append((a, z))
        add("roll" if roll else "jump", a, z, rise=float(rise), far=far)
        # an egg or a bomb let go in the air
        let = [i for i in range(a, z) if egg[i] and not egg[min(i + 1, n - 1)]]
        bomb = [e for s, e in edges(F["r"] > 0) if a <= e < z and F["ink"][max(s - 1, 0)] - F["ink"][e : e + 25].min() > 0.3]
        if let or bomb:
            add("throw", (let or bomb)[0], z, what="egg" if let else "bomb")
    # a wall swum up: a squid on steep ground, 1.2 and more higher at its end
    last = -99
    for a, z in edges(squid & (F["ny"] < 0.6) & (ground != 3)):
        if z - a < 3 or a < 25 or a < last or z + 10 >= n:
            continue
        i = max((k for k in range(a - 25, a) if F["ny"][k] > 0.8 and ground[k] != 3), default=a - 1)
        j = next((k for k in range(z, min(z + 75, n)) if F["ny"][k] > 0.8 and ground[k] != 3), None)
        if j is not None and F["y"][j] - F["y"][i] >= 1.2:
            last = j
            add("wall", i, j, rise=float(F["y"][j] - F["y"][i]))
    # the inertia cancel: R down on the move, the throwing stance, no bomb leaves
    stance = np.isin(mot, [*range(69, 80), *range(85, 93), 95, 110, 117])
    for a, z in edges(F["r"] > 0):
        if a < 20 or z + 30 >= n or z - a > 20 or F["ink"][a - 1] - F["ink"][a : z + 25].min() > 0.3 or not stance[a : z + 10].any():
            continue
        if np.hypot(F["x"][a] - F["x"][a - 8], F["z"][a] - F["z"][a - 8]) / 8 > 0.1:
            add("cancel", a, z)
    # the thunder step: a swim, a short burst, a swim again, going on over ground not all ours
    for a, z in edges(F["zr"] > 0):
        if z - a > 14 or a < 25 or z + 60 >= n or squid[a - 14 : a].mean() < 0.6:
            continue
        back = next((k for k in range(z, z + 40) if squid[k : k + 6].all() and ground[k] != 3), None)
        if back is None or back - a > 45:
            continue
        e = min(back + 14, n - 1)
        pace = np.hypot(F["x"][e] - F["x"][a - 10], F["z"][e] - F["z"][a - 10]) / (e - a + 10)
        if pace > 0.07 and (ground[a - 10 : e] == 3).mean() < 0.3:
            foul = float((ground[a - 10 : e] != 0).mean())
            add("thunder" if foul > 0.15 else "tap", a, back, foul=foul, pace=float(pace))
    return sorted(out, key=lambda x: x["t"])

