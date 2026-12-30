"""The climbs and jumps of stages.py with the catalog's weapons: a page a stage (moves-<stage>.html, from climbs.html and the
ground's picture), the same places for the bot (spots-<stage>.json), and their rows in the catalog's table `spots`. Made anew
each time the catalog is, for it asks the catalog who holds what in each clip."""

import base64
import json
import math
import sqlite3
import statistics
from pathlib import Path

from agentzero.catalog import THEME, WORK
from agentzero.catalog.moves.stages import SCREEN, STAGES, V

ASSETS = Path(__file__).resolve().parent
OUT = WORK / "moves"
ABOUT = {
    "axes": "The game's world units: x right and z down on the page's map, y up. ground_y is the terrain's height under the feet.",
    "heading": "Degrees of atan2(dx, dz): 0 = +z, 90 = +x; dx, dz the same as a unit vector: the way from start to end. camera_deg: about where the camera looks, the same measure.",
    "start_end": "climb: start the foot of the wall, end standing on top. jump, drop, step: start leaving the ground, end on the ground again.",
    "seconds": "Of the clips, from start to end, read from pictures 0.1 to 0.17 s apart: 0.15 s either way. least and most are the clips' own.",
    "places": "Read by eye, by a picture of the stage's own ground from the same place and heading beside the video's: 1 to 2 units off. No camera pose was measured, and there are no cases of the owner's.",
    "paint": "wall_strip: the wall one swims up, along x or z, its foot and top. All of the strip a player used was inked up to its top edge.",
    "gap": "The water, pit or grate jumped over: its x and z, and how wide it is along the jump.",
    "place_sure": "good: a clear match beside the ground's picture, several clips; fair: 1 to 2 along the edge unsure; weak: one clip, the side by reasoning.",
    "seen": "How many times this move was seen in all in the waves looked at. Not a rate: only a part of the waves was looked at, and climbs only where they caught the eye.",
    "wave_left_s": "Seconds left in the wave: off the video's clock where wave_left_read is true, else by the catalog's wave end, up to 4 off.",
    "egg": "yes, no: in hand in nearly all the cases seen; mixed: either.",
}


def clock(s: float) -> str:
    return f"{int(s) // 3600}:{int(s) // 60 % 60:02d}:{int(s) % 60:02d}"


def clip(db: sqlite3.Connection, stage: str, seen: tuple) -> dict:
    code, a, b, what, *more = seen
    rows = db.execute("SELECT id, player, weapon, end_s, tide, stage, mode, event FROM everything WHERE video = ? AND start_s - 6 <= ? AND end_s + 6 >= ?", (V[code], a, a)).fetchall()
    assert len(rows) == 1 and rows[0][4:6] == ("high", stage), (seen, rows)
    wave, who, gun, end, _, _, mode, event = rows[0]
    read = (code, a) in SCREEN
    left = SCREEN[code, a] if read else min(100, max(0, math.ceil(end - a - 0.2)))
    zh = db.execute("SELECT zh FROM names WHERE kind = 'weapon' AND key = ?", (gun,)).fetchone()
    return {"url": f"https://youtu.be/{V[code]}?t={int(a) - 2}", "video": V[code], "wave": wave, "who": who, "weapon": gun, "weapon_zh": zh and zh[0], "from_s": a, "to_s": b,
            "seconds": round(b - a, 2) if b else None, "wave_left_s": left, "wave_left_read": read, "way": more[0] if more else 0, "for": what, "mode": mode, "event": event}


def way(k: int, s: dict, clips: list[dict]) -> dict:
    a, b = s["ways"][k]
    dx, dz = b[0] - a[0], b[2] - a[2]
    r, took = math.hypot(dx, dz), [c["seconds"] for c in clips if c["way"] == k and c["seconds"]]
    return {"start": {"x": a[0], "z": a[2], "ground_y": a[1]}, "end": {"x": b[0], "z": b[2], "ground_y": b[1]},
            "heading": {"deg": round(math.degrees(math.atan2(dx, dz)) % 360, 1), "dx": round(dx / r, 3), "dz": round(dz / r, 3)}, "camera_deg": s["camera"][k],
            "seconds": {"median": round(statistics.median(took), 2), "least": min(took), "most": max(took), "clips": len(took)} if took else None}


def apart(a, b, s: dict) -> list:
    """A way on the page's map: there and back over one gap are drawn side by side, each a little to its own right."""
    dx, dz = b[0] - a[0], b[2] - a[2]
    k = 0.8 / math.hypot(dx, dz) if len(s["ways"]) > 1 and "gap" in s else 0
    return [[round(p[0] - dz * k, 2), round(p[2] + dx * k, 2)] for p in (a, b)]


def page(stage: str, S: dict, spots: list[dict]) -> str:
    shown = [{"title": s["title"], "trick": s["trick"], "why": s["why"], "badge": s["badge"], "ways": [apart(a, b, s) for a, b in s["ways"]],
              "seen": s["seen"], "climb": s["move"] == "climb", "sure": s["sure"], "wall": s.get("wall"),
              "clips": [{"url": c["url"], "who": c["who"], "gun": c["weapon_zh"], "at": clock(c["from_s"]), "took": c["seconds"], "left": c["wave_left_s"], "read": c["wave_left_read"], "what": c["for"]} for c in told["clips"]]}
             for s, told in zip(S["spots"], spots)]
    data = {k: S.get(k) for k in ("lead", "players", "waves", "jumps", "seen_waves", "seen_jumps", "extra")} | {"spots": shown, "scenario": any(c["video"] == V["r"] for s in spots for c in s["clips"])}
    labels = "".join(f'<text x="{x}" y="{z}">{word}</text>' for x, z, word in S["labels"])
    if "edge" in S:
        labels += f'<path d="{S["edge"]}" fill="none" stroke="#5d4833" stroke-width=".3" stroke-dasharray=".9 .6"/>'
    x, z, w, h = S["view"]
    ground = "data:image/png;base64," + base64.b64encode((ASSETS / f"ground-{stage}.png").read_bytes()).decode()
    text = (ASSETS / "climbs.html").read_text().replace("/*THEME*/", THEME).replace("/*DATA*/", json.dumps(data, ensure_ascii=False, separators=(",", ":")).replace("</", "<\\/")).replace("GROUND", ground)
    for mark, value in {"@ZH@": S["zh"], "@VIEW@": f"{x} {z} {w} {h}", "@X@": x, "@Z@": z, "@W@": w, "@H@": h, "@LABELS@": labels, "@BX@": S["basket"][0] - 1, "@BZ@": S["basket"][1] - 1}.items():
        text = text.replace(mark, str(value))
    return text


def main() -> None:
    db = sqlite3.connect(WORK / "catalog.sqlite")
    for stage, S in STAGES.items():
        spots = []
        for n, s in enumerate(S["spots"], 1):
            clips = [clip(db, stage, c) for c in s["clips"]]
            spots.append({"key": s["key"], "number": n, "move": s["move"], "title": s["title"], "trick": s["trick"], "why": s["why"], "paint": {"wall_strip": s["wall"]} if "wall" in s else None,
                          "gap": s.get("gap"), "egg": s.get("egg", "mixed"), "place_sure": s["sure"], "ways": [way(k, s, clips) for k in range(len(s["ways"]))], "seen": s["seen"],
                          "players": sorted({c["who"] for c in clips}), "note": s["note"], "clips": clips})
        about = {"stage": f"{stage} ({S['en']}), high tide, water at 7.0", "what": f"Where experts climb a wall or jump from platform to platform, seen by eye in {S['seen_waves']} of {S['waves']} high waves of the videos named in the clips."} | ABOUT
        (OUT / f"spots-{stage}.json").write_text(json.dumps({"about": about, "spots": spots}, ensure_ascii=False, indent=1) + "\n")
        (OUT / f"moves-{stage}.html").write_text(page(stage, S, spots))
        db.execute("DELETE FROM spots WHERE stage = ?", (stage,))
        db.executemany("INSERT INTO spots (key, stage, title, trick, why, cases, clip) VALUES (?,?,?,?,?,?,?)", [(s["key"], stage, s["title"], s["trick"], s["why"], s["seen"], s["clips"][0]["url"]) for s in spots])
        db.commit()
        print(stage, len(spots), "spots", sum(len(s["clips"]) for s in spots), "clips")
    db.close()


if __name__ == "__main__":
    main()
