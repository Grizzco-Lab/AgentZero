"""The places on Spawning Grounds (high tide) where the experts' tricks gather, each named by eye from the groups
of cluster.py; every move with a sure place goes to the nearest spot of its kind -> told.json, and "spot" in moves.json.

A spot: its kinds of move, its ways (from, to; the nearest counts, within NEAR), the words for the page, and one clip that
was looked at frame by frame (the number of the wave and its second).
"""

import json
from collections import Counter

import numpy as np

from agentzero.catalog.moves.view import HERE

NEAR = 4.5
SPOTS = [
    dict(key="face", kinds=("wall", "leap", "roll"), onto=True, ways=[((-22.5, -4.8), (-24.7, -1.2)), ((-22.9, -3.0), (-27.0, -0.2)), ((-24.0, -7.5), (-26.0, -3.0))],
         title="从低层贴墙游上蛋筐高台", trick="鱿鱼滚行或游着起跳贴墙，再游上去",
         why="多半是手里有蛋，从低层回筐。高台太高，跳不上去，所以先把墙涂好，游着起跳或者用鱿鱼滚行贴到墙上，一直按着潜游就能上台，正好到筐边。",
         clip=("6q6IbO9ASO0_20_1", 50.0)),
    dict(key="side", kinds=("leap", "wall"), ways=[((-23.2, -0.2), (-25.1, 0.0))], title="从筐边跳上高台", trick="游着起跳，接着爬墙",
         why="人在筐右边，一跳贴上高台侧面就上去了，不用绕到斜坡。多半是换到高处，也有带蛋入筐和冲向头目的。",
         clip=("6q6IbO9ASO0_04_3", 95.77)),
    dict(key="ramp", kinds=("leap", "roll", "wall"), ways=[((-26.8, 4.0), (-27.2, 0.9)), ((-26.9, 5.6), (-28.4, 4.3)), ((-26.2, 5.0), (-28.2, 0.7)), ((-25.5, 5.2), (-26.0, -1.2))],
         title="从筐的左下绕斜坡上高台", trick="转弯的鱿鱼滚行，或游着起跳",
         why="从筐前绕到斜坡，用鱿鱼滚行把转弯和上坡并成一个动作，速度不断。多半是为了换到高处，有时顺势冲向头目或去捡蛋。",
         clip=("v4wA9d0ABTQ_06_1", 53.03)),
    dict(key="step", kinds=("leap", "roll"), ways=[((-21.2, -4.7), (-22.0, -1.6)), ((-16.3, -4.5), (-18.5, -0.7)), ((-14.0, -2.9), (-17.2, -0.8)), ((-11.1, -2.8), (-11.2, -0.1))],
         title="低层跳上中层的台阶", trick="游着跳上台阶",
         why="带蛋回筐的主路，近一半是手里有蛋时跳的。离台阶一小段就起跳，一跳就上，不用停下来，也不会卡在台阶边上。",
         clip=("v4wA9d0ABTQ_03_1", 24.27)),
    dict(key="scoop", kinds=("roll",), ways=[((-1.6, -7.8), (-4.2, -7.3)), ((-5.8, -8.1), (-6.3, -5.4))], title="右滩用鱿鱼滚行捞蛋，立刻回头", trick="鱿鱼滚行掉头",
         why="潜游到最远处的蛋，快碰到时把摇杆往回打并起跳，在鱿鱼滚行里把蛋带走，落地已经朝着蛋筐，省掉停下和转身。",
         clip=("v4wA9d0ABTQ_02_3", 21.23)),
    dict(key="back", kinds=("roll",), ways=[((-8.6, -5.7), (-10.5, -3.8))], title="右滩口往回鱿鱼滚行", trick="鱿鱼滚行",
         why="从右滩往回撤，路上要转弯时用鱿鱼滚行，手里拿着蛋，或者顺路捞一个。",
         clip=("gstNFs_r9ps_04_3", 39.0)),
    dict(key="farthrow", kinds=("throw",), ways=[((-4.8, -7.2), (-4.9, -7.0)), ((-8.3, -6.0), (-8.9, -6.0)), ((0.6, -8.0), (-0.1, -8.2))], title="右滩边跳边往回扔蛋", trick="游着起跳，空中扔金鲑鱼卵",
         why="这里离筐最远，扔一个能省下来回一趟。从潜游里跳起来直接扔，不用停下，扔完马上潜下去捞下一个。",
         clip=("gstNFs_r9ps_22_3", 12.6)),
    dict(key="midthrow", kinds=("throw",), ways=[((-15.8, -6.2), (-15.9, -5.8)), ((-14.5, -10.7), (-15.1, -10.0)), ((-13.2, 3.2), (-13.6, 4.3))], title="低层中间接着往筐扔", trick="游着起跳，空中扔金鲑鱼卵",
         why="把蛋往筐的方向再送一程，自己不用回到筐边，留在外面继续打。",
         clip=("Rne4WQcFjpQ_30_1", 54.0)),
    dict(key="bank", kinds=("bank",), ways=[((-21.4, 3.0), (-21.6, 3.6)), ((-23.4, -0.6), (-23.4, -0.4)), ((-27.1, 2.4), (-27.1, 1.2)), ((-25.9, 6.2), (-26.4, 6.0)), ((-21.2, -3.3), (-21.9, -3.6))],
         title="跳过筐边时入筐", trick="跳起来的同时入筐",
         why="不在筐前停下，游着跳过筐边时按入筐，落地接着往下一个蛋去。",
         clip=("u2PG37_-eUQ_09_1", 9.0)),
    dict(key="round", kinds=("roll",), ways=[((-22.1, 5.2), (-23.3, 5.5)), ((-21.1, 1.0), (-23.0, 3.9)), ((-19.4, 2.3), (-16.9, 2.5))], title="筐前鱿鱼滚行掉头", trick="鱿鱼滚行",
         why="入完筐或者捞到蛋就要掉头，用鱿鱼滚行转向不掉速度，也能顺便躲开脚边的爆炸。",
         clip=("Rne4WQcFjpQ_21_2", 11.3)),
    dict(key="right", kinds=("roll",), ways=[((-15.0, 4.7), (-18.5, 5.8)), ((-11.1, 5.3), (-16.3, 4.5))], title="从右侧高堤滚回中层", trick="鱿鱼滚行",
         why="从右侧高堤回中层要跨过一道缺口，或者从斜坡下来，用鱿鱼滚行过去，直接接上往筐的路。一半以上带着蛋。",
         clip=("Rne4WQcFjpQ_06_3", 50.7)),
    dict(key="pillar", kinds=("wall", "leap"), onto=True, ways=[((-26.4, -13.2), (-26.6, -14.3))], title="爬柱鱼留下的柱子取蛋", trick="涂一面，一路游到顶",
         why="柱鱼打掉以后，金鲑鱼卵留在柱顶。高手涂好朝里的一面，跳上去一口气游到顶，在上面拿蛋往回送。柱子不是地图的一部分，它落在哪里就在哪里爬，这里只是最常见的一处。",
         clip=("UJiNl9K7fjE_13_1", 27.5)),
]


BADGE = {"face": (-26.6, -6.8), "side": (-28.4, -1.2), "ramp": (-30.0, 3.4), "step": (-18.0, -4.6), "scoop": (0.4, -10.2), "back": (-9.6, -2.6), "farthrow": (-4.6, -4.8),
         "midthrow": (-14.0, -8.4), "bank": (-20.0, 1.0), "round": (-22.0, 8.0), "right": (-13.4, 7.4), "pillar": (-29.0, -14.4)}
"""Where each spot's number stands on the page's map, clear of the others."""


def nearest(x: dict) -> str | None:
    best = None
    for s in SPOTS:
        if x["kind"] not in s["kinds"] or s.get("onto") and not (x["onto"] or x["kind"] == "wall"):
            continue
        b = x["after"] if s.get("onto") else x["to"]
        for w in s["ways"]:
            d = np.hypot(np.hypot(x["from"][0] - w[0][0], x["from"][2] - w[0][1]), np.hypot(b[0] - w[1][0], b[2] - w[1][1])) / 2**0.5
            if d <= NEAR and (best is None or d < best[0]):
                best = d, s["key"]
    return best and best[1]


if __name__ == "__main__":
    data, own = json.loads((HERE / "moves.json").read_text()), json.loads((HERE / "own.json").read_text())
    M = data["moves"]
    for x in M:
        x["spot"] = nearest(x) if x["placed"] else None
    for x in own["moves"]:
        x["spot"] = nearest(x)
    out = []
    for s in SPOTS:
        mine = [x for x in M if x["spot"] == s["key"]]
        name, t = s["clip"]
        case = next(x for x in M if x["name"] == name and abs(x["t"] - t) < 0.06)
        out.append({k: s[k] for k in ("key", "title", "trick", "why", "kinds")} | {
            "ways": s["ways"], "badge": BADGE[s["key"]], "n": len(mine), "waves": len({x["name"] for x in mine}), "who": Counter(x["who"] for x in mine).most_common(), "for": Counter(x["for"] for x in mine).most_common(),
            "own": sum(x["spot"] == s["key"] for x in own["moves"]), "clip": {"video": case["video"], "at": case["at_s"], "who": case["who"], "weapon": case["weapon"], "spot": case["spot"]},
            "lines": [[x["from"][0], x["from"][2], (x["after"] if s.get("onto") else x["to"])[0], (x["after"] if s.get("onto") else x["to"])[2]] for x in mine]})
    placed = sum(x["placed"] for x in M if x["kind"] in ("wall", "leap", "roll", "throw", "bank"))
    told = {"spots": out, "waves": data["waves"], "minutes": data["minutes"]["all"], "own_minutes": own["minutes"], "placed": placed, "in_spots": sum(s["n"] for s in out), "all": sum(x["kind"] in ("wall", "leap", "roll", "throw", "bank") for x in M),
            "kinds": Counter(x["kind"] for x in M)}
    (HERE / "told.json").write_text(json.dumps(told, ensure_ascii=False))
    (HERE / "moves.json").write_text(json.dumps(data))
    print(told["in_spots"], "of", placed, "placed of", told["all"], told["kinds"])
    for s in out:
        print(s["key"], s["n"], "in", s["waves"], "waves; own", s["own"], s["who"], s["for"], s["clip"])
