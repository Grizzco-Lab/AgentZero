#!/usr/bin/env -S python3 -I
"""Ask the catalog of the top players' Salmon Run videos (catalog.sqlite beside this file).

  catalog.py find weapon=Splattershot tide=high event=none stage="Spawning Grounds"
  catalog.py find crew=Splattershot stage=鲑坝 mode=normal,private result=cleared --lines 20
  catalog.py find weapon=斯普拉射击枪 --by stage --by tide
  catalog.py find team=random stage=鲑坝                      (freelance jobs; 野工 will do too)
  catalog.py find weapon=Splattershot --out list.jsonl      (one wave a line for other scripts; .csv too)
  catalog.py names weapon                                   (every name a field takes; also stage, tide, event, mode, team, player)
  catalog.py sql "SELECT count(*) FROM everything WHERE eggs >= 100"

Conditions are FIELD=VALUE, several values with commas, a leading - for "not" (event=-none). Names in English, Chinese or
the game's keys, in any case. Fields:
  weapon   the player's own weapon            crew     a weapon in the hands of any of the four
  stage  mode  player  video                  tide     high, normal, low
  event    none, any, or a night wave's name  hazard   max, "below max"
  result   cleared, wiped, quota, failed      wave     1 to 5; extra=yes for the King Salmonid's wave
  team     random (freelance, teammates the game matched), fixed (a team), mixed (the video has both, this job's is not known)
  eggs  quota  date                           also with >= and <= (eggs>=80, date>=2026-01-01)
  dive  buttons  local  places  extra  random     yes or no
  together yes or no: a shift filmed by several of its four players; together=1-12 is shift 12 of session 1
  FIELD=unknown finds what was not read; sure=0.9 leaves out reads of the named fields under that confidence.
Dives (jobs thrown on purpose) are left out unless dive= is named. A wave that several of its players filmed is found once,
in the first film that fits; views=all lists every film.

The same for sql: the rows of one wave share same_wave (NULL where there is one film), so averages of eggs want
WHERE same_wave IS NULL OR same_wave = id. together says who played, together_job the session and the shift.

Who the team is told by, for sql: team_by is 'job' where the job's own name plates tell, 'video' where the title or the
video's other jobs do; team_source says which words. Random means that no same four stay together for three jobs of the
video, so two friends who enter together pass for it.

Movement tricks, for sql: `moves`, one row a move in the waves read into tables (126 on Spawning Grounds, nearly all high
tide), joined by moves.wave = everything.id. kind: roll, leap (a swim jump across a gap or onto a ledge), wall, bank (an egg
into the basket out of a leap), throw (an egg thrown out of a leap), jump (a plain swim jump); cancel, bomb and thunder are
guesses (see `sure`, how likely the find is right). start_s is the video's second, places are the game's units, sure ones
have placed = 1; purpose: egg (in hand), scoop (picked up in the move), fetch, boss, crowd, way (none of these). `spots` has
the places they gather at, with the words and one clip each: twelve on Spawning Grounds (moves.html) and, seen by eye and
without rows in `moves`, the climbs and jumps of Gone Fission Hydroplant and Bonerattle Arena (stage = 'Cop_Shakedent',
'Cop_Shakerail'; every clip is in spots-<stage>.json).
  catalog.py sql "SELECT url, m.start_s, player FROM moves m JOIN everything e ON m.wave = e.id WHERE spot = 'face'"
"""

import argparse
import csv
import json
import re
import sqlite3
import sys
from pathlib import Path

DB = Path(__file__).resolve().parent / "catalog.sqlite"
NAMED = ("weapon", "stage", "tide", "event", "mode", "team")
FLAGS = {"dive": "dive = 1", "buttons": "buttons = 1", "extra": "extra = 1", "random": "random = 1", "local": "local IS NOT NULL", "together": "together IS NOT NULL", "places": "places IS NOT NULL"}
CREW = ("crew1", "crew2", "crew3", "crew4")


def plain(text: str) -> str:
    return re.sub(r"[\s'’·.\-]", "", text).lower()


def stop(text: str):
    sys.exit(f"catalog.py: {text}")


def key_of(db, kind: str, value: str) -> str:
    """The key of a name in any language; stops with the near ones when there is none."""
    rows = db.execute("SELECT key, en, zh, ja FROM names WHERE kind = ?", (kind,)).fetchall()
    for row in rows:
        if any(x and plain(x) == plain(value) for x in row):
            return row[0]
    near = [f"{en} ({zh})" for _, en, zh, ja in rows if any(x and plain(value) in plain(x) for x in (en, zh, ja))]
    stop(f"no {kind} is called {value!r}; " + (f"near: {', '.join(near)}" if near else f"see: catalog.py names {kind}"))


def condition(db, text: str) -> tuple[str, list, list[str]]:
    """One FIELD=VALUE as SQL, its parameters and the columns whose confidence counts."""
    m = re.fullmatch(r"([a-z]+)(>=|<=|=)(.+)", text, re.DOTALL)
    if not m:
        stop(f"cannot read {text!r}; conditions look like tide=high")
    field, op, value = m.groups()
    if field in ("eggs", "quota", "date", "wave", "start_s"):
        if value == "unknown":
            return f"{field} IS NULL", [], []
        got = [v if field == "date" else float(v) for v in value.split(",")] if op == "=" else [value if field == "date" else float(value)]
        sql = f"{field} IN ({','.join('?' * len(got))})" if op == "=" else f"{field} {op} ?"
        return sql, got, [field] if field in ("eggs", "quota") else []
    if op != "=":
        stop(f"{field} takes = only")
    if field == "together" and re.fullmatch(r"\d+-\d+(,\d+-\d+)*", value):
        got = value.split(",")
        return f"together_job IN ({','.join('?' * len(got))})", got, []
    if field in FLAGS:
        if value not in ("yes", "no"):
            stop(f"{field}= takes yes or no")
        return FLAGS[field] if value == "yes" else f"NOT ({FLAGS[field]})", [], []
    if field not in (*NAMED, "crew", "player", "video", "hazard", "result"):
        stop(f"no field {field!r}; see catalog.py --help")
    no = value.startswith("-")
    values = value.removeprefix("-").split(",")
    if values == ["unknown"]:
        cols = CREW if field == "crew" else (field,)
        return ("NOT " if no else "") + "(" + " OR ".join(f"{c} IS NULL" for c in cols) + ")", [], []
    if field == "event" and values == ["any"]:
        return "event = 'none'" if no else "event != 'none'", [], ["event"]
    if field == "result":
        values = [x for v in values for x in (("wiped", "quota") if v == "failed" else (v,))]
    elif field == "player":
        known = db.execute("SELECT DISTINCT player, folder FROM videos").fetchall()
        found = [[p for p, f in known if plain(v) in (plain(p), plain(f))] for v in values]
        if not all(found):
            stop(f"no such player; there are: {', '.join(sorted(p for p, _ in known))}")
        values = [x[0] for x in found]
    elif field in NAMED or field == "crew":
        values = [key_of(db, "weapon" if field == "crew" else field, v) for v in values]
    marks = ",".join("?" * len(values))
    if field == "crew":
        sql = "(" + " OR ".join(f"{c} IN ({marks})" for c in CREW) + ")"
        # a tile that was not read may hold it: "not in the crew" is known only when all four were read
        return f"(NOT {sql} AND {' AND '.join(f'{c} IS NOT NULL' for c in CREW)})" if no else sql, values * 4, []
    # a field that was not read is neither: NULL drops out of both
    return f"{field} {'NOT ' if no else ''}IN ({marks})", values, [field] if field not in ("player", "video") else []


def clock(s: float) -> str:
    s = int(s)
    return f"{s // 3600}:{s // 60 % 60:02d}:{s % 60:02d}"


def once(rows: list[dict]) -> list[dict]:
    """The rows with each wave once: of a wave in several films the first."""
    seen: set = set()
    return [r for r in rows if not r["same_wave"] or not (r["same_wave"] in seen or seen.add(r["same_wave"]))]


def find(db, args) -> None:
    where, params, sure, floor, films = [], [], [], None, False
    for text in args.conditions:
        if text.startswith("views="):
            films = text == "views=all" or stop("views= takes all")
            continue
        if text.startswith("sure="):
            floor = float(text[5:])
            continue
        sql, got, cols = condition(db, text)
        where.append(sql)
        params += got
        sure += cols
    if not any(c.startswith("dive=") for c in args.conditions):
        where.append("dive = 0")
    if floor is not None:
        where += [f"{c}_conf >= {floor}" for c in sorted(set(sure))]
    clause = " AND ".join(where)
    db.row_factory = sqlite3.Row
    rows = [dict(r) for r in db.execute(f"SELECT * FROM everything WHERE {clause} ORDER BY date DESC, video, start_s", params)]
    every, rows = len(rows), rows if films else once(rows)
    names = {(k, key): en for k, key, en in db.execute("SELECT kind, key, en FROM names")}
    hours = sum(r["end_s"] - r["start_s"] for r in rows) / 3600
    print(f"{len(rows)} waves, {hours:.2f} hours, in {len({r['job'] for r in rows})} jobs of {len({r['video'] for r in rows})} videos")
    if every > len(rows):
        print(f"({every - len(rows)} more films of the same waves left out; views=all lists them)")
    for r in db.execute("SELECT COUNT(*) AS n, SUM(jobs) AS j FROM videos WHERE NOT read"):
        if r["n"]:
            print(f"({r['n']} videos with {r['j']} jobs are cut but not read yet: their weapon, stage, tide and event are unknown)")
    for by in args.by or []:
        cols = CREW if by == "crew" else (by,)
        count: dict = {}
        for r in rows:
            for v in {r[c] for c in cols}:
                n = count.setdefault(v, [0, 0.0])
                n[0] += 1
                n[1] += (r["end_s"] - r["start_s"]) / 3600
        print(f"\nby {by}")
        for v, (n, h) in sorted(count.items(), key=lambda kv: -kv[1][0]):
            print(f"  {n:6d} {h:7.2f} h  {names.get(('weapon' if by == 'crew' else by, v), v) if v is not None else 'unknown'}")
    if args.lines:
        print()
    for r in rows[: args.lines]:
        say = lambda f: names.get((f, r[f]), r[f]) if r[f] is not None else "?"
        eggs = f"{r['eggs'] if r['eggs'] is not None else '?'}/{r['quota'] if r['quota'] is not None else '?'}"
        print(f"{r['url']}?t={int(r['start_s'])}  {clock(r['start_s'])}  {r['date']} {r['player']}  W{r['wave']}  {say('stage')}, {say('weapon')}, {say('tide')}, {say('event')}, {say('mode')}, {say('team')}, {eggs}, {r['result'] or '?'}  {r['id']}")
    if len(rows) > args.lines > 0:
        print(f"... {len(rows) - args.lines} more (--lines, --out)")
    if args.out:
        for r in rows:
            r["link"] = f"{r['url']}?t={int(r['start_s'])}"
        with open(args.out, "w", newline="") as f:
            if args.out.endswith(".csv"):
                w = csv.DictWriter(f, list(rows[0]) if rows else ["id"])
                w.writeheader()
                w.writerows(rows)
            else:
                f.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)
        print(f"written: {args.out}")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="do", required=True)
    f = sub.add_parser("find")
    f.add_argument("conditions", nargs="*")
    f.add_argument("--by", action="append", help="count by a field (weapon, crew, stage, tide, event, mode, team, player, result, wave, video)")
    f.add_argument("--lines", type=int, default=10, help="how many waves to print (default 10)")
    f.add_argument("--out", help="write every wave found, .jsonl or .csv")
    n = sub.add_parser("names")
    n.add_argument("kind", choices=[*NAMED, "player"])
    s = sub.add_parser("sql")
    s.add_argument("query")
    args = p.parse_args()
    db = sqlite3.connect(f"file:{DB}?mode=ro", uri=True)
    if args.do == "find":
        cols = {c[1] for c in db.execute("PRAGMA table_info(everything)")} | {"crew"}
        if bad := [b for b in args.by or [] if b not in cols]:
            stop(f"cannot count by {', '.join(bad)}")
        find(db, args)
    elif args.do == "names":
        if args.kind == "player":
            for row in db.execute("SELECT player, folder, COUNT(*) FROM videos GROUP BY player ORDER BY 3 DESC"):
                print(*row, sep="\t")
        else:
            for row in db.execute("SELECT key, en, zh FROM names WHERE kind = ?", (args.kind,)):
                print(*row, sep="\t")
    else:
        for row in db.execute(args.query):
            print(*row, sep="\t")


if __name__ == "__main__":
    main()
