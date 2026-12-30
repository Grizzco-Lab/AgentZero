"""The tables `moves` and `spots` (moves.sqlite, which build.py takes into the catalog), those of other stages in them kept,
and the page moves.html from page.html, told.json and the ground's picture."""

import base64
import json
import sqlite3
from pathlib import Path

from agentzero.catalog import THEME, WORK
from agentzero.catalog.moves.view import HERE

ASSETS = Path(__file__).resolve().parent
told, moves = json.loads((HERE / "told.json").read_text()), json.loads((HERE / "moves.json").read_text())["moves"]
db = sqlite3.connect(f"file:{HERE / 'moves.sqlite'}", uri=True)
db.execute("ATTACH ? AS catalog", (f"file:{WORK / 'catalog.sqlite'}?mode=ro",))
db.executescript("""
CREATE TABLE IF NOT EXISTS spots (key TEXT PRIMARY KEY, stage TEXT, title TEXT, trick TEXT, why TEXT, cases INTEGER, waves INTEGER, own_cases INTEGER, clip TEXT);
CREATE TABLE IF NOT EXISTS moves (id INTEGER PRIMARY KEY, wave TEXT, video TEXT, kind TEXT, start_s REAL, length_s REAL, sure REAL, placed INTEGER,
  from_x REAL, from_y REAL, from_z REAL, to_x REAL, to_y REAL, to_z REAL, purpose TEXT, boss TEXT, spot TEXT);
""")
known = {r[0] for r in db.execute("SELECT id FROM catalog.waves")}
db.execute("DELETE FROM spots WHERE stage = 'Cop_Shakeup'")
db.execute("DELETE FROM moves WHERE wave IN (SELECT id FROM catalog.everything WHERE stage = 'Cop_Shakeup')")
first = db.execute("SELECT COALESCE(MAX(id) + 1, 0) FROM moves").fetchone()[0]
rows, lost = [], set()
for i, x in enumerate(moves, first):
    video, job, wave = x["name"].rsplit("_", 2)
    at = f"{video}/job-{job}#{wave}"
    if at not in known:
        lost.add(at)
    rows.append((i, at, video, x["kind"], x["at_s"], round(x["end"] - x["t"], 2), x["sure"], x["placed"], *x["from"], *x["to"], x["for"], x["boss"], x["spot"]))
db.executemany(f"INSERT INTO moves VALUES ({','.join('?' * 17)})", rows)
link = lambda c: f"https://youtu.be/{c['video']}?t={max(0, int(c['at']) - 2)}"
db.executemany("INSERT INTO spots VALUES (?,?,?,?,?,?,?,?,?)", [(s["key"], "Cop_Shakeup", s["title"], s["trick"], s["why"], s["n"], s["waves"], s["own"], link(s["clip"])) for s in told["spots"]])
db.commit()
print(len(rows), "moves,", len(told["spots"]), "spots; waves not in the catalog:", sorted(lost))

zh = {r[0]: r[1] for r in db.execute("SELECT en, zh FROM catalog.names WHERE kind = 'weapon'")}
FOR = {"egg": "带蛋", "scoop": "捞蛋", "fetch": "去捡蛋", "boss": "冲向头目", "way": "换位置", "crowd": "脱身"}
spots = [{"title": s["title"], "trick": s["trick"], "why": s["why"], "ways": s["ways"], "badge": s["badge"], "lines": s["lines"], "n": s["n"], "waves": s["waves"], "own": s["own"],
          "for": [[FOR[k], n] for k, n in s["for"]], "who": s["clip"]["who"], "gun": zh[s["clip"]["weapon"]], "url": link(s["clip"])} for s in told["spots"]]
data = {"spots": spots, "waves": told["waves"], "minutes": round(told["minutes"]), "own": round(told["own_minutes"])}
page = (ASSETS / "page.html").read_text().replace("/*THEME*/", THEME).replace("/*DATA*/", json.dumps(data, ensure_ascii=False, separators=(",", ":")).replace("</", "<\\/"))
page = page.replace("GROUND", "data:image/png;base64," + base64.b64encode((ASSETS / "ground.png").read_bytes()).decode())
(HERE / "moves.html").write_text(page)
print("moves.html", len(page) // 1000, "KB")
