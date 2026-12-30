"""Every expert wave on Spawning Grounds through the finders -> moves.json: what, when (in the wave and in the
video), from where to where, how sure, and what it was for, told by what stands about it in the wave's table:

  scoop   the egg is picked up in the move itself
  egg     an egg in hand, and 1.5 and more nearer to the basket two seconds on (or it is thrown or banked by then)
  fetch   empty hands, and an egg on the ground within 3 of where the way leads in 1.5 s
  boss    a boss within 30 that the way of the next 1.5 s brings 2 and more nearer
  crowd   three lessers and more within 6, and fewer than half of them still so near 1.2 s on
  way     none of these
"""

import json
from collections import Counter, defaultdict
from multiprocessing import get_context

import numpy as np

from agentzero.catalog.moves.find import finds, lands, leap, spot
from agentzero.catalog.moves.view import BASKET, HERE, E, expert, games, owner

SURE = {"roll": 0.85, "wall": 0.85, "leap": 0.7, "jump": 0.85, "bank": 0.8, "throw": 0.7, "cancel": 0.35, "bomb": 0.2, "thunder": 0.2}
"""How likely a find is right: the hit rate on the owner's games (find.py, blur 1) and what 73 of the experts' cases showed
on their pictures together. The IDM reads R and short ZR taps poorly: cancels were seen in 2 of 6, no bomb in 4, a thunder
step in 2 of 8 at most."""
FAR = 8.0
"""An egg let go in a leap nearer to the basket than this is banked, not thrown."""


def what_for(v, t: float) -> tuple[str, str | None]:
    i, j, k = v.at(t), v.at(t + 1.5), v.at(t + 2.0)
    me = lambda q: np.array([v.x[q], v.z[q]])
    home = lambda q: float(np.hypot(*(me(q) - BASKET)))
    if v.egg[v.at(t - 0.2)] < 0.5 and (v.egg[i : v.at(t + 0.9) + 1] > 0.5).any():
        return "scoop", None
    if v.egg[i] > 0.5:
        gone = (v.egg[i:k] < 0.5).any()
        if gone or home(k) < home(i) - 1.5:
            return "egg", None
    crowd = [q for q in v.less[i] if np.hypot(q[0] - v.x[i], q[1] - v.z[i]) < 6]
    if len(crowd) >= 3:
        m = v.at(t + 1.2)
        after = sum(np.hypot(q[0] - v.x[m], q[1] - v.z[m]) < 6 for q in v.less[m])
        if after < len(crowd) / 2:
            return "crowd", None
    if v.egg[i] < 0.5:
        for q in v.eggs_on[i]:
            if np.hypot(q[0] - v.x[j], q[1] - v.z[j]) < 3 and np.hypot(q[0] - v.x[i], q[1] - v.z[i]) > 3:
                return "fetch", None
    best = None
    for kind, bt, x, z in v.bosses:
        if abs(bt - t) < 0.6:
            a, b = np.hypot(x - v.x[i], z - v.z[i]), np.hypot(x - v.x[j], z - v.z[j])
            if a < 30 and a - b >= 2 and (best is None or a - b > best[0]):
                best = a - b, kind
    return ("boss", best[1]) if best else ("way", None)


def named(v, x: dict) -> tuple[str, bool, tuple]:
    """A find's kind for the table, whether it goes onto a face that is then swum up, and the place 1.5 s on."""
    after = spot(v, min(x["t"] + 1.5, v.t[-1]))
    onto = x["kind"] in ("jump", "roll") and after[1] - x["from"][1] >= 1.6 and v.held("zl", x["t"] + 0.5, x["t"] + 1.1) > 0.7
    kind = "leap" if leap(x) or onto and x["kind"] == "jump" else x["kind"]
    if kind == "throw":
        kind = "bomb" if x["what"] == "bomb" else "bank" if np.hypot(x["from"][0] - BASKET[0], x["from"][2] - BASKET[1]) < FAR else "throw"
    return kind, bool(onto), after


def whole(v, x: dict, onto: bool) -> dict:
    """The move from its button (a wall: its foot) to its end: on the ground again, or up on top of the face. Places, the
    camera's yaw in degrees (0 = +z, 90 = +x, as atan2(dx, dz)), the share of our ink under the feet, an egg in hand."""
    a = float(x.get("b", x["t"]))
    if x["kind"] == "wall":
        z = x["end"]
    elif onto:
        i, j = v.at(a + 0.2), v.at(a + 2.5) + 1
        z = float(v.t[i + int(np.argmax(v.y[i:j] >= v.y[i:j].max() - 0.4))])
    else:
        # the experts' smoothed heights look landed in mid air: no flight is shorter than the owner's true ones (measured on 17 games)
        z = max(lands(v, a), a + 0.6 - 0.12 * min(max(x.get("rise", 0.0), 0.0), 2.0))
    i, j = v.at(a), v.at(z)
    return {"start": [round(q, 2) for q in spot(v, a)], "end": [round(q, 2) for q in spot(v, z)], "s": round(z - a, 2), "yaw": [round(float(np.degrees(v.yaw[k])) % 360, 1) for k in (i, j)],
            "ink": [round(float(v.own[k]), 2) for k in (i, j)], "egg": bool(v.egg[i] > 0.5), "egg_after": bool(v.egg[j] > 0.5)}


def own() -> dict:
    """The owner's moves at high tide by the same finders, from the game's own places."""
    out, minutes = [], 0.0
    for g in games():
        for v in owner(g):
            if v.tide != 2:
                continue
            minutes += (v.t[-1] - v.t[0]) / 60
            for x in finds(v):
                kind, onto, after = named(v, x)
                out.append({"kind": kind, "onto": onto, "from": [round(float(q), 1) for q in x["from"]], "to": [round(float(q), 1) for q in x["to"]], "after": [round(float(q), 1) for q in after], "placed": True, "who": "own", "name": v.name, "t": round(x["t"], 2), "whole": whole(v, x, onto)})
    return {"minutes": minutes, "moves": out}


def wave(name: str):
    v = expert(name)
    if v is None:
        return None
    out = []
    for x in finds(v):
        if not 0 <= x["t"] < 100:
            continue
        kind, onto, after = named(v, x)
        a, b = v.at(x["t"]), v.at(x["end"] + 0.3) + 1
        aim, boss = what_for(v, x["t"])
        out.append({"after": [round(float(q), 1) for q in after], "onto": bool(onto), "whole": whole(v, x, onto), "name": name, "who": v.who, "weapon": v.weapon, "kind": kind, "t": round(x["t"], 2), "end": round(x["end"], 2), "video": v.video, "at_s": round(v.wave0 + x["t"], 1),
                    "from": [round(float(q), 1) for q in x["from"]], "to": [round(float(q), 1) for q in x["to"]], "placed": bool(v.sure[a:b].mean() > 0.4), "sure": SURE[kind], "for": aim, "boss": boss,
                    "less": int(sum(np.hypot(q[0] - v.x[a], q[1] - v.z[a]) < 6 for q in v.less[a]))} | {k: (round(q, 2) if isinstance(q, float) else q) for k, q in x.items() if k in ("turn", "speed", "rise", "gap", "what", "foul", "pillar")})
    return out, float(v.play.sum() / 600), v.who


if __name__ == "__main__":
    names = sorted(p.parent.name for p in E.glob("*/table.json"))
    with get_context("fork").Pool(2) as pool:
        got = [g for g in pool.map(wave, names, 4) if g]
    moves = [x for g in got for x in g[0]]
    minutes = defaultdict(float)
    for g in got:
        minutes[g[2]] += g[1]
        minutes["all"] += g[1]
    (HERE / "moves.json").write_text(json.dumps({"minutes": minutes, "waves": len(got), "moves": moves}))
    print(len(got), "waves", dict(minutes))
    mine = own()
    (HERE / "own.json").write_text(json.dumps(mine))
    print("the owner:", round(mine["minutes"], 1), "min", {k: round(n / mine["minutes"], 2) for k, n in Counter(x["kind"] for x in mine["moves"]).items()})
    kinds = ("roll", "leap", "jump", "wall", "bank", "throw", "cancel", "bomb", "thunder")
    print(f"{'a minute':10s}" + "".join(f"{k:>9s}" for k in kinds))
    for who, m in minutes.items():
        print(f"{who:10s}" + "".join(f"{sum(x['kind'] == k and who in ('all', x['who']) for x in moves) / m:9.2f}" for k in kinds))
    for k in kinds:
        mine = [x for x in moves if x["kind"] == k]
        print(k, len(mine), "onto a wall", sum(x["onto"] for x in mine), "placed", sum(x["placed"] for x in mine), dict(Counter(x["for"] for x in mine)))
