"""spots.json: the twelve places for the agent that writes the bot's movement: each one's most common way, from
the button to the end of the move, measured on the experts' cases, and on the owner's own (the game's exact places) where
there are any. From moves.json and own.json (run.py, then spots.py, which gives each move its spot)."""

import json
from collections import Counter

import numpy as np

from agentzero.catalog.moves.find import ground
from agentzero.catalog.moves.spots import SPOTS, nearest
from agentzero.catalog.moves.view import HERE

MOVE = {
    "face": ("squid roll or swim jump onto the wall, then swim up it", "wall"),
    "side": ("swim jump up the platform's side, swim over its edge", "wall"),
    "ramp": ("swim jump onto the ramp, or a turning squid roll up it", None),
    "step": ("swim jump up the step", None),
    "scoop": ("squid roll that turns back and picks an egg up on the way", None),
    "back": ("turning squid roll", None),
    "farthrow": ("swim jump, the egg thrown home in the air", None),
    "midthrow": ("swim jump, the egg thrown home in the air", None),
    "bank": ("swim jump past the basket, the egg banked in the air", None),
    "round": ("turning squid roll", None),
    "right": ("squid roll across the gap", None),
    "pillar": ("swim jump onto the pillar, then swim up to its top", "wall"),
}
NOTE = {
    "pillar": "The pillar is what a Fish Stick leaves: not in the map's terrain, and it stands where the Fish Stick came down. Use the shape of the move, not the place.",
    "bank": "The egg is in hand at the start or picked up in the same jump; it is in the basket before the landing.",
    "round": "The turns go every way: take it as a place to turn, not as a path.",
    "scoop": "The way back is only known by the egg: the roll starts about where the egg lies.",
}


def way(x: dict, s: dict) -> int:
    """Which of a spot's ways a move is nearest to."""
    b = x["after"] if s.get("onto") else x["to"]
    return int(np.argmin([np.hypot(np.hypot(x["from"][0] - w[0][0], x["from"][2] - w[0][1]), np.hypot(b[0] - w[1][0], b[2] - w[1][1])) for w in s["ways"]]))


def face(a, b) -> dict | None:
    """The steepest step of 1.0 and more on the straight way a to b (and 1.5 on): where it stands, its foot, its top."""
    a, b = np.array(a, float), np.array(b, float)
    d = b[[0, 2]] - a[[0, 2]]
    n = np.hypot(*d)
    at = a[[0, 2]] + d / n * np.arange(0, n + 1.5, 0.125)[:, None]
    g = ground(at[:, 0], at[:, 1], max(a[1], b[1]) + 3)
    up = g[4:] - g[:-4]
    if not np.isfinite(up).any() or np.nanmax(up) < 1.0:
        return None
    k = int(np.nanargmax(up)) + 2
    return {"x": round(float(at[k][0]), 2), "z": round(float(at[k][1]), 2), "foot_y": round(float(g[k - 2]), 2), "top_y": round(float(g[k + 2]), 2)}


def turn(u, v) -> float:
    return float(abs((u - v + 180) % 360 - 180))


def told(mine: list[dict]) -> dict:
    """The medians of some cases' whole moves; headings as the mean direction."""
    w = [x["whole"] for x in mine]
    a, b = np.array([q["start"] for q in w]), np.array([q["end"] for q in w])
    s, e = np.median(a, 0), np.median(b, 0)
    under = lambda p: float(ground(p[0], p[2], p[1] + 0.8)[0])
    ways = np.degrees(np.arctan2(b[:, 0] - a[:, 0], b[:, 2] - a[:, 2]))
    mean = lambda q: float(np.degrees(np.arctan2(np.sin(np.radians(q)).mean(), np.cos(np.radians(q)).mean())) % 360)
    cam = np.array([q["yaw"] for q in w])
    d = np.array([np.sin(np.radians(mean(ways))), np.cos(np.radians(mean(ways)))])
    t = [q["s"] for q in w]
    return {
        "start": {"x": round(float(s[0]), 2), "y": round(float(s[1]), 2), "z": round(float(s[2]), 2), "ground_y": round(under(s), 2)},
        "end": {"x": round(float(e[0]), 2), "y": round(float(e[1]), 2), "z": round(float(e[2]), 2), "ground_y": round(under(e), 2)},
        "heading": {"deg": round(mean(ways), 1), "dx": round(float(d[0]), 3), "dz": round(float(d[1]), 3), "spread_deg": round(float(np.median([turn(q, mean(ways)) for q in ways])), 1)},
        "camera_deg": {"start": round(mean(cam[:, 0]), 1), "end": round(mean(cam[:, 1]), 1)},
        "seconds": {"median": round(float(np.median(t)), 2), "quarter": round(float(np.quantile(t, 0.25)), 2), "three_quarters": round(float(np.quantile(t, 0.75)), 2)},
        "spread": {"start": round(float(np.median(np.hypot(a[:, 0] - s[0], a[:, 2] - s[2]))), 2), "end": round(float(np.median(np.hypot(b[:, 0] - e[0], b[:, 2] - e[2]))), 2)},
        "own_ink_under_feet": {"start": round(float(np.mean([q["ink"][0] >= 0.5 for q in w])), 2), "end": round(float(np.mean([q["ink"][1] >= 0.5 for q in w])), 2)},
        "egg_in_hand": {"start": round(float(np.mean([q["egg"] for q in w])), 2), "end": round(float(np.mean([q["egg_after"] for q in w])), 2)},
        "cases": len(mine), "kinds": dict(Counter(x["kind"] for x in mine)),
    }


if __name__ == "__main__":
    M = [x for x in json.loads((HERE / "moves.json").read_text())["moves"] if x["spot"]]
    O = [x | {"spot": nearest(x)} for x in json.loads((HERE / "own.json").read_text())["moves"]]
    clips = {s["key"]: s["clip"] for s in json.loads((HERE / "told.json").read_text())["spots"]}
    out = []
    for s in SPOTS:
        key = s["key"]
        all_, own = [x for x in M if x["spot"] == key], [x for x in O if x["spot"] == key]
        by = Counter(way(x, s) for x in all_)
        k, n = by.most_common(1)[0]
        mine, his = [x for x in all_ if way(x, s) == k], [x for x in own if way(x, s) == k]
        got = told(mine)
        egg = got["egg_in_hand"]["start"]
        wall = MOVE[key][1]
        paint = "none beyond our ink on the ground at the start"
        if wall:
            f = face([got["start"][c] for c in "xyz"], [got["end"][c] for c in "xyz"]) if key != "pillar" else None
            paint = {"wall_strip": f or "the face toward the player, from its foot to its top"}
        spread = max(got["spread"].values())
        sure = "none (it moves)" if key == "pillar" else "weak" if got["heading"]["spread_deg"] > 45 else "good" if len(mine) >= 15 and spread <= 2 else "fair" if len(mine) >= 6 and spread <= 3 else "weak"
        out.append({"key": key, "number": len(out) + 1, "move": MOVE[key][0], "title": s["title"], "paint": paint, "egg": "yes" if egg >= 0.7 else "no" if egg <= 0.3 else "either",
                    "place_sure": sure, "find_right": round(float(np.mean([x["sure"] for x in mine])), 2), "way": got, "waves": len({x["name"] for x in mine}), "all_ways_cases": len(all_),
                    "owner_exact": told(his) if len(his) >= 2 else None, "note": NOTE.get(key), "clip": f"https://youtu.be/{clips[key]['video']}?t={max(0, int(clips[key]['at']) - 2)}"})
        g, o = got, out[-1]["owner_exact"]
        print(f"{key:9s} {n}/{len(all_)} {sure:6s} {list(g['start'].values())} > {list(g['end'].values())} head {g['heading']['deg']} (spread {g['heading']['spread_deg']}) cam {g['camera_deg']} {g['seconds']['median']} s spread {g['spread']} ink {g['own_ink_under_feet']} egg {g['egg_in_hand']} {paint if wall else ''} {g['kinds']}")
        if o:
            print("          owner", o["cases"], list(o["start"].values()), ">", list(o["end"].values()), "head", o["heading"]["deg"], o["seconds"]["median"], "s", "cam", o["camera_deg"], "ink", o["own_ink_under_feet"], "egg", o["egg_in_hand"])
    about = {
        "stage": "Cop_Shakeup (Spawning Grounds), high tide",
        "what": "Twelve places where the experts' movement tricks gather. `way`: medians over the cases of the most common way there. `owner_exact`: the same over the owner's own cases of that way, from the game's own state.",
        "axes": "The game's world units: x right and z down on moves.html's map, y up. y is the feet's height as read (an expert's is smoothed: trust ground_y), ground_y the terrain's under it (null: none in the map there).",
        "heading": "Degrees of atan2(dx, dz): 0 = +z, 90 = +x; dx, dz the same as a unit vector. The way from start to end, not the camera's; camera_deg is the camera's yaw in the same measure.",
        "start_end": "start: B pressed (a wall found without a jump before it: its foot). end: on the ground again, or up on top of the wall.",
        "seconds": "From start to end. The experts' heights are smoothed, so a flight's end is not seen: it is given at least the time the owner's true flights take (0.60 s on the flat, 0.36 s up a step of 2). Onto a wall it is measured, 0.1 to 0.2 s either way.",
        "paint": "wall_strip: where the straight way meets the step in the terrain, its foot and top; the width was not measured. own_ink_under_feet: share of the cases on our ink.",
        "place_sure": "good: 15 cases and more within 2 units of the median (half of them); fair: 6 and more within 3; weak: less, or headings all ways. An expert's place itself is off by 1 to 2 units; owner_exact is exact. Prefer it where it has cases.",
        "find_right": "How likely a find is the move it is called, 0 to 1.",
        "egg": "yes: in hand at the start in 70% of the cases and more; no: 30% and less; either: between.",
    }
    clean = json.loads(json.dumps({"about": about, "spots": out}), parse_constant=lambda _: None)
    (HERE / "spots.json").write_text(json.dumps(clean, ensure_ascii=False, indent=1) + "\n")
    every = [x["whole"] for x in O if x["kind"] == "leap"]
    print("check of the angles: camera against the way in the owner's leaps, median", np.median([turn(q["yaw"][0], np.degrees(np.arctan2(q["end"][0] - q["start"][0], q["end"][2] - q["start"][2]))) for q in every]).round(1), "degrees")
