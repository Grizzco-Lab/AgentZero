"""The catalog (catalog.sqlite in the work folder) from rows.json, the corpus's index and HUD tracks, extra.json and
extrawave.json, the label folders, the tables of places and the movement tricks (moves.sqlite). Every field that was read has <field>_conf (0 to 1) and <field>_source beside it; NULL is unknown.

Each video's HUD track is on Dropbox (small files); what is worked out of it is kept in eggs.json, by job.
"""

import json
import sqlite3
from collections import Counter, defaultdict
from pathlib import Path

from agentzero.catalog import LOCAL, PLACES, WORK, teams
from agentzero.corpus import eggs as eggs_reader
from agentzero.corpus import hud
from agentzero.state import intros, waves

D = waves.CORPUS
LANG = waves.KNOWLEDGE / "raw/leanny/splat3/data/language/CNzh.json"
TIDES = {"high": "满潮", "normal": "普通", "low": "干潮"}  # the game's words (its manual), stat.ink's for the middle
TEAMS = {"random": ("freelance", "野工", "野良"), "fixed": ("fixed team", "车队", "固定"), "mixed": ("mixed", "混合", None)}
MODES = {"normal": "普通打工", "big_run": "大型跑", "eggstra": "团队打工竞赛", "private": "私人打工"}
UNREAD = "HUD counter not read"
ENDING = "HUD counter at the countdown's end (the job's ending)"
EGGS = {"HUD counter, twice a second": 0.99, "HUD counter, once a second": 0.95, ENDING: 0.95, UNREAD: 0.0}
HAZARD_MATCH = 0.6
CREW = ((0.75, 0.01, 0.97), (0.45, 0.12, 0.98), (0.45, 0.08, 0.95))
"""A crew tile's weapon is taken at a score with a lead over the second, with a confidence: the first line that holds.
Of 6,177 tiles of the player's own, whose weapon the banner names, the first two lines were right in every one and the
third in 146 of 148; under them two in five are wrong."""


def lines(path):
    return [json.loads(x) for x in Path(path).read_text().splitlines() if x.strip()]


def end_count(job: dict, readings: list[dict], home: int | None) -> list | None:
    """The eggs of a cleared job's last wave from the job's ending, where the wave table lost its countdown before 0 (a jump or a
    dark stretch in the video) and so its window stops short: only a count the HUD showed while the timer stood at 0, and no
    lower than the window's ``home``."""
    wave, end = job["waves"][-1], job["ending"]
    if end["kind"] != "clear" or end["wave"] != wave["wave"] or wave.get("extra") or wave.get("to_zero", True) or end["eggs"] is None:
        return None
    stood = any(r["timer"] == 0 and r["eggs"] == [end["eggs"], end["quota"]] for r in readings if wave["end_s"] < r["t"] <= job["end_s"])
    return [end["eggs"], end["quota"], ENDING] if stood and end["eggs"] > (home or 0) else None


def wave_eggs(jobs: dict) -> dict:
    """{job name: [[eggs, quota, how it was read] per wave]}: the corpus's egg files (the counter twice a second) where
    a job has one, else its once-a-second HUD track."""
    path = WORK / "eggs.json"
    kept = json.loads(path.read_text()) if path.is_file() else {}
    by = {}
    for name, job in jobs.items():
        if name not in kept:
            by.setdefault(job["id"], []).append((name, job))
    for mine in by.values():
        readings = hud.track_readings((D / mine[0][1]["video"]).with_suffix(".track.jsonl.gz"))
        for name, job in mine:
            row, fine = [], eggs_reader.eggs_path(D, job)
            if fine.is_file():
                for wave, (_, home, quota) in zip(job["waves"], eggs_reader.wave_totals(job, lines(fine))):
                    row.append([home, quota, "HUD counter, twice a second"] if None not in (home, quota) else [None, None, UNREAD])
            for wave, (a, b) in zip(job["waves"], [] if row else eggs_reader.wave_windows(job)):
                inside = [r for r in readings if a <= r["t"] < b]
                counted = [(r["t"], *r["eggs"]) for r in inside if r["eggs"]]
                if wave.get("extra") or not counted:
                    row.append([None, None, UNREAD])
                    continue
                known = [x for x in eggs_reader.fit_wave([r["t"] for r in inside], counted, confirm=False) if None not in x]
                row.append([*known[-1], "HUD counter, once a second"] if known else [None, None, UNREAD])
            row[-1] = end_count(job, readings, row[-1][0]) or row[-1]
            kept[name] = row
    path.write_text(json.dumps(kept) + "\n")
    return kept


def results(job: dict) -> list[tuple]:
    """Each wave's result from the job's ending: (result, confidence, source)."""
    end, out = job["ending"], []
    last = len(job["waves"]) - 1
    for i, wave in enumerate(job["waves"]):
        if wave.get("extra"):
            out.append((None, 0.0, "the King Salmonid's wave: whether it fell is not read"))
        elif i < last:
            out.append(("cleared", 0.98, "another wave follows"))
        elif end["kind"] == "clear":
            out.append(("cleared", 0.95, "the job's ending: cleared"))
        elif end["kind"] == "wipe" and end["wave"] > wave["wave"]:
            out.append(("cleared", 0.95, "the next wave showed (and was lost before its countdown)"))
        elif end["kind"] == "wipe":
            out.append(("wiped", 0.9, "the countdown broke off for good"))
        elif end["kind"] == "quota":
            out.append(("quota", 0.9, "time ran out short of the quota"))
        else:
            out.append((None, 0.0, "the video or its HUD breaks off"))
    return out


def shift_fours(J: list, W: list) -> Counter:
    """The crew's tiles held against what is surer. The player's own tile takes the banner's weapon. In a shift with four
    fixed weapons (one video, one stage: four cover 97% of the banners read there) each wave gives every player another of
    the four (in 9,700 waves never one twice): a tile outside of them is a misread and goes, and in an ordinary job a
    single tile left open is the fourth weapon."""
    where = {j["id"]: (j["video"], j["stage"], j["mode"]) for j in J}
    own, done = defaultdict(Counter), Counter()
    for w in W:
        if w["weapon"] and w["weapon_conf"] >= 0.9 and "banner" in w["weapon_source"] and where[w["job"]][2] in ("normal", "private"):
            own[where[w["job"]][:2]][w["weapon"]] += 1
    four = {}
    for k, c in own.items():
        top = [n for _, n in c.most_common(4)]
        if k[1] and len(top) == 4 and sum(c.values()) >= 12 and top[3] >= 2 and sum(top) >= 0.97 * sum(c.values()):
            four[k] = {x for x, _ in c.most_common(4)}
    for w in W:
        video, stage, mode = where[w["job"]]
        me = w["own_tile"]
        if me and w["weapon"] and w["weapon_conf"] >= 0.9 and w[f"crew{me}"] not in (None, w["weapon"]):
            w[f"crew{me}"], w[f"crew{me}_conf"], w[f"crew{me}_source"] = w["weapon"], w["weapon_conf"], w["weapon_source"]
            done["own tile by the banner"] += 1
        shift = four.get((video, stage))
        if not shift or mode not in ("normal", "private"):
            continue
        for t in range(1, 5):
            if w[f"crew{t}"] and w[f"crew{t}"] not in shift:
                w[f"crew{t}"], w[f"crew{t}_conf"], w[f"crew{t}_source"] = None, 0, "HUD tile read as a weapon this shift does not have"
                done["tile outside the four"] += 1
        read = {w[f"crew{t}"] for t in range(1, 5)} - {None}
        if mode == "normal" and len(read) == 3:
            t = next(t for t in range(1, 5) if not w[f"crew{t}"])
            w[f"crew{t}"], w[f"crew{t}_conf"], w[f"crew{t}_source"] = (shift - read).pop(), 0.95, "the shift's fourth weapon, the other three read"
            done["fourth filled in"] += 1
    return done


def contest_pieces(J: list, W: list) -> int:
    """Eggstra Work is told by its fifth wave; a job of it cut short passed for an ordinary one. In a video of a contest a
    job whose crew holds the contest's four weapons is the contest's."""
    crew, fours, n = defaultdict(set), defaultdict(Counter), 0
    for w in W:
        crew[w["job"]].add(frozenset(w[f"crew{t}"] for t in range(1, 5)))
    for j in J:
        if j["mode"] == "eggstra":
            fours[j["video"]].update(c for c in crew[j["id"]] if None not in c and len(c) == 4)
    for j in J:
        if j["mode"] == "normal" and fours[j["video"]]:
            four, seen = fours[j["video"]].most_common(1)[0]
            mine = {c for c in crew[j["id"]] if None not in c}
            if seen >= 5 and mine == {four}:
                j["mode"], j["mode_conf"], j["mode_source"] = "eggstra", 0.9, "the contest's four weapons in the contest's video"
                n += 1
    return n


def tile_read(tile: list) -> tuple:
    """A crew tile's weapon: (key or None, confidence, source)."""
    key, score, _, second, down = tile
    if down:
        return None, 0, "the player was down"
    sure = next((c for a, b, c in CREW if score >= a and score - second >= b), None)
    return (key, sure, "HUD tile") if sure else (None, 0, f"HUD tile unsure ({key} {score})")


def extra_weapon(got: dict | None, slot: int | None) -> tuple:
    """The weapon handed out for the King Salmonid's wave (extrawave.py): the banner's, else the player's tile's. Of 344
    waves with both read, they agree in 343; in a regular shift it is the fourth weapon, never wave 3's (272 of 272)."""
    if not got:
        return None, 0, "the extra wave's weapon is not read yet"
    key, score, _, second = got["banner"]
    if score >= 0.745 and score - second >= 0.03:
        return key, 0.97, "banner at the extra wave's start"
    key, score, _, second = got["notice"]
    if score >= 0.5 and score - second >= 0.15:
        return key, 0.95, "notice at the extra wave's start"
    if slot is not None and got["tiles"]:
        key = tile_read(got["tiles"][slot])[0]
        if key:
            return key, 0.95, "HUD: the player's tile after the extra wave's start"
    return None, 0, "the extra wave's banner and tile unread"


def quota_hazard(job: dict, row: list, mode: str | None) -> tuple:
    """The hazard level the quotas tell: 30, 32 and 35 only at the maximum (all but 5 of 998 whole jobs whose title card says
    so), lower ones below it. Not for Eggstra Work, whose quotas are its own."""
    top = {1: 30, 2: 32, 3: 35}
    known = [(w["wave"], q) for w, (_, q, _) in zip(job["waves"], row) if q and w["wave"] in top and not w.get("extra")]
    if mode in (None, "eggstra") or len(known) < 2:
        return None, 0
    if all(q == top[n] for n, q in known):
        return "max", 0.95
    return ("below max", 0.9) if all(q < top[n] for n, q in known) else (None, 0)


def together() -> tuple[dict, dict]:
    """Shifts filmed by more than one of their players: {job: (who, "session-shift")} and {wave: the one id all of its films'
    rows share}, from the work folder's together*.json."""
    jobs, same = {}, {}
    for path in sorted(WORK.glob("together*.json")):
        told = json.loads(path.read_text())
        jobs |= {job: (told["who"], number) for job, number in told["jobs"].items()}
        same |= told["waves"]
    return jobs, same


def settle(J: list[dict], W: list[dict]) -> int:
    """The films of one wave show the same game: where one reads its quota, eggs, result, tide or event otherwise than most of
    them (two at least), or not at all, it takes theirs; so with how their shift ended and whether it was a dive. Returns how
    many values were set."""
    groups, n = {}, 0
    for w in W:
        if w["same_wave"]:
            groups.setdefault(w["same_wave"], []).append(w)
    for films in groups.values():
        for f in ("quota", "eggs", "result", "tide", "event"):
            (value, votes), *_ = Counter(w[f] for w in films if w[f] is not None).most_common() or [(None, 0)]
            if votes < 2 or 2 * votes <= sum(w[f] is not None for w in films):
                continue
            sure = max(w[f"{f}_conf"] for w in films if w[f] == value)
            for w in films:
                if w[f] != value:
                    add(w, f, value, sure, f"{votes} other films of the same wave")
                    n += 1
    shifts = {}
    for j in J:
        if j["together_job"]:
            shifts.setdefault(j["together_job"], []).append(j)
    for films in shifts.values():
        dive, votes = Counter(j["dive"] for j in films).most_common(1)[0]
        if votes < 2 or 2 * votes <= len(films):
            continue
        told = next(j for j in films if j["dive"] == dive)
        for j in films:
            if j["dive"] != dive:
                j |= {f: told[f] for f in ("dive", "dive_reason", "ending", "ending_wave", "ending_after_s")} | {"ending_source": f"{votes} other films of the same shift"}
                n += 1
    return n


def add(table: dict, field: str, value, conf, source) -> None:
    table[field] = value
    table[field + "_conf"] = round(float(conf), 3) if value is not None else 0.0
    table[field + "_source"] = source


def copy_tables(db: sqlite3.Connection, source: str, target: str) -> None:
    """The movement layer's two tables from one attached database into another, made anew there."""
    for table in ("moves", "spots"):
        db.execute(f"DROP TABLE IF EXISTS {target}.{table}")
        sql = db.execute(f"SELECT sql FROM {source}.sqlite_master WHERE name = ?", (table,)).fetchone()[0]
        db.execute(sql.replace(f"CREATE TABLE {table}", f"CREATE TABLE {target}.{table}", 1))
        db.execute(f"INSERT INTO {target}.{table} SELECT * FROM {source}.{table}")


def main() -> None:
    segs = {waves.job_name(j): j | {"video": str(Path(j["video"]).relative_to(D))} for j in waves.corpus_jobs()}
    man = {m["id"]: m for m in lines(D / "manifest.jsonl")}
    rows = {}
    for r in json.loads((WORK / "rows.json").read_text())["rows"]:
        rows[r["job"], r["start_s"]] = r
    late, extra = (json.loads((WORK / f).read_text()) for f in ("extrawave.json", "extra.json"))
    items = {i["key"]: i["names"] for i in json.loads(waves.weapons.ITEMS.read_text())["value"] if i["kind"] == "weapon"}
    stage = waves.stages()
    events = {k: json.loads(LANG.read_text())["CommonMsg/Glossary"][k] for k in intros.EVENTS}
    eggs = wave_eggs(segs)
    shared, same = together()
    names_out = []
    names_out += [("weapon", k, v["en"], v["zh"], v["ja"]) for k, v in items.items()]
    names_out += [("stage", k, v["en"], v["zh"], v["ja"]) for k, v in stage.items()]
    names_out += [("event", k, intros.EVENTS[k], z, None) for k, z in events.items()] + [("event", "none", "none", "白天", None)]
    names_out += [("tide", k, k, z, None) for k, z in TIDES.items()] + [("mode", k, k, z, None) for k, z in MODES.items()]
    names_out += [("team", k, *n) for k, n in TEAMS.items()]
    V, J, W = [], [], []
    for video in dict.fromkeys(j["id"] for j in segs.values()):
        m, mine = man[video], [(n, j) for n, j in segs.items() if j["id"] == video]
        path = D / mine[0][1]["video"]
        here = LOCAL / mine[0][1]["video"]
        labels = D / "labels/v4" / video
        plates = teams.plates(video)
        whole = teams.video(m["title"], m.get("description") or "", plates)
        V.append({
            "id": video, "player": mine[0][1]["channel"], "folder": m["folder"], "title": m["title"], "date": m["date"],
            "date_exact": int(not m["date_approx"]), "duration_s": m["duration_s"], "gb": round(path.stat().st_size / 1e9, 2),
            "url": f"https://youtu.be/{video}", "file": str(path), "local": str(here) if here.exists() else None,
            "buttons": int(labels.is_dir()), "jobs": len(mine), "waves": sum(len(j["waves"]) for _, j in mine),
            "team": whole[0], "team_source": whole[1],
            "read": int(any((n, j["waves"][0]["start_s"]) in rows for n, j in mine)),
        })
        labelled = {p.name for p in labels.iterdir()} if labels.is_dir() else set()
        for name, job in mine:
            first = rows.get((name, job["waves"][0]["start_s"]))
            more = extra.get(name) or {}
            end = job["ending"]
            unread = "not read yet"
            j = {"id": name, "video": video, "job": job["job"], "start_s": job["start_s"], "end_s": job["end_s"]}
            s, mode = (first["stage"], first["mode"]) if first else ({"key": None, "confidence": 0, "source": unread}, {"mode": None, "confidence": 0, "evidence": unread})
            add(j, "stage", s["key"], s["confidence"], s["source"])
            add(j, "mode", mode["mode"], mode["confidence"], mode["evidence"])
            *team, by = teams.job(whole, plates.get(job["job"]))
            add(j, "team", *team)
            j["team_by"] = by if team[0] else None
            j["together"], j["together_job"] = shared.get(name, (None, None))
            hz = more.get("hazard") or {}
            told = (hz.get("score") or 0) >= HAZARD_MATCH
            add(j, "hazard", "max" if told else None, 0.99, "title card: hazard level MAX" if told else (unread if not first else "the quotas say neither" if hz.get("cards") else "no title card seen"))
            if not told and first:
                level, sure = quota_hazard(job, eggs[name], mode["mode"])
                if level:
                    add(j, "hazard", level, sure, "the waves' quotas")
            j |= {"ending": end["kind"], "ending_wave": end["wave"], "ending_after_s": end["after_s"], "ending_source": "HUD track (agentzero.corpus.dives)",
                  "dive": int(job["dive"]), "dive_reason": job["dive_reason"], "buttons": int(f"job-{job['job']:02d}.pred.jsonl" in labelled)}
            J.append(j)
            numbers = [w["wave"] for w in job["waves"]]
            for i, (wave, res, egg) in enumerate(zip(job["waves"], results(job), eggs[name])):
                r = rows.get((name, wave["start_s"]))
                w = {"id": f"{name}#{i + 1}", "job": name, "video": video, "wave": wave["wave"], "extra": int(bool(wave.get("extra"))),
                     "start_s": wave["start_s"], "end_s": wave["end_s"], "same_wave": same.get(f"{name}#{i + 1}")}
                empty = {"key": None, "confidence": 0, "source": unread}
                for f in ("weapon", "tide", "event"):
                    x = r[f] if r else empty
                    add(w, f, x["key"], x["confidence"], x["source"])
                slots = [((rows.get((name, x["start_s"])) or {}).get("weapon", {}).get("hud") or {}).get("slot") for x in job["waves"]]
                if r and wave.get("extra"):
                    add(w, "weapon", *extra_weapon(late.get(name), next((s for s in reversed(slots) if s is not None), None)))
                w["random"] = int(bool(r["weapon"].get("random"))) if r and "random" in r["weapon"] else None
                slot = next((s for s in reversed(slots) if s is not None), None) if wave.get("extra") else slots[i]
                w["own_tile"] = None if slot is None else slot + 1
                tiles = (more.get("tiles") or {}).get(intros.wave_key(wave["wave"], wave["start_s"], numbers))
                if wave.get("extra"):
                    tiles = (late.get(name) or {}).get("tiles")
                for t in range(4):
                    if tiles:
                        add(w, f"crew{t + 1}", *tile_read(tiles[t]))
                    else:
                        add(w, f"crew{t + 1}", None, 0, unread if not more else "the crew's tiles are not read in this wave")
                home, quota, how = egg
                bad = res[0] == "cleared" and home is not None and home < quota
                add(w, "quota", quota, EGGS[how], how)
                add(w, "eggs", None if bad else home, EGGS[how], f"{how}: unsure (read {home} of {quota} in a cleared wave)" if bad else how)
                add(w, "result", *res)
                place = PLACES / f"{video}_{job['job']:02d}_{wave['wave']}" / "table.json"
                w["places"] = str(place) if place.is_file() else None
                W.append(w)
    print("set by the other films of the same wave:", settle(J, W), "values")
    print("crew:", dict(shift_fours(J, W)), "jobs cut short of a contest:", contest_pieces(J, W))
    target = WORK / "catalog.new.sqlite"
    target.unlink(missing_ok=True)
    db = sqlite3.connect(target)
    for table, data in (("videos", V), ("jobs", J), ("waves", W)):
        cols = list(data[0])
        kind = {c: "REAL" if c.endswith(("_s", "_conf", "gb")) else "INTEGER" if all(isinstance(x[c], int) or x[c] is None for x in data) and any(x[c] is not None for x in data) else "TEXT" for c in cols}
        db.execute(f"CREATE TABLE {table} ({', '.join(c + ' ' + kind[c] + (' PRIMARY KEY' if c == 'id' else '') for c in cols)})")
        db.executemany(f"INSERT INTO {table} VALUES ({','.join('?' * len(cols))})", [[x[c] for c in cols] for x in data])
    db.execute("CREATE TABLE names (kind TEXT, key TEXT, en TEXT, zh TEXT, ja TEXT)")
    db.executemany("INSERT INTO names VALUES (?,?,?,?,?)", names_out)
    db.execute("""CREATE VIEW everything AS SELECT w.*, j.job AS job_number, j.stage, j.stage_conf, j.stage_source, j.mode, j.mode_conf,
        j.mode_source, j.team, j.team_conf, j.team_source, j.team_by, j.together, j.together_job, j.hazard, j.hazard_conf, j.dive, j.ending, j.buttons, v.player, v.title, v.date, v.url, v.file, v.local, v.read
        FROM waves w JOIN jobs j ON w.job = j.id JOIN videos v ON w.video = v.id""")
    for c in ("job", "video", "weapon", "tide", "event"):
        db.execute(f"CREATE INDEX waves_{c} ON waves({c})")
    db.execute("CREATE INDEX jobs_stage ON jobs(stage)")
    db.commit()
    if (WORK / "moves/moves.sqlite").is_file():
        db.execute("ATTACH ? AS m", (str(WORK / "moves/moves.sqlite"),))
        copy_tables(db, "m", "main")
        db.execute("CREATE INDEX moves_wave ON moves(wave)")
        lost = [r[0] for r in db.execute("SELECT DISTINCT wave FROM moves WHERE wave NOT IN (SELECT id FROM waves)")]
        print(db.execute("SELECT COUNT(*) FROM moves").fetchone()[0], "moves; of waves not in the catalog:", lost)
        db.commit()
    db.close()
    target.replace(WORK / "catalog.sqlite")
    print(len(V), "videos", len(J), "jobs", len(W), "waves; read:", sum(v["read"] for v in V), "videos")
    here = [w["same_wave"] for w in W if w["same_wave"]]
    print(len(here), "rows are", len(set(here)), "waves in several films; of the lists not in the catalog:", len(shared.keys() - {j["id"] for j in J}), "jobs", len(same) - len(here), "waves")


if __name__ == "__main__":
    main()
