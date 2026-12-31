"""Where more of a weapon is, by the shifts that the titles of the listed videos and our own reads tell.

1. Titles: one channel writes date, stage and the four weapons into its titles (in full or in players' short names).
2. Our reads: the crew's four weapons, stage and date of every regular job read (catalog.sqlite).
Both give shifts (date, stage, four weapons), into the work folder's shifts.json; then every listed video that is not in the corpus is held
against them: its own title, or its date and stage falling in a known shift. Into wanted.json, the best first.
3. The public schedule's answers kept in api/, for the days asked: on those days only they tell, the start and end known
to the hour (days in Japan's time, as the channels').

No web, but for `python -m agentzero.catalog.shifts ask N`: at most N requests to the public schedule (JelonzoBot's
documented API) for the 8-day windows that hold the most hours of listed Spawning Grounds video with an unknown shift, 4 s
apart, stopping at the first answer that is not 200. Each answer is kept; a window asked before is not asked again.
"""

import collections
import datetime as dt
import json
import re
import sqlite3
import sys
import time
import unicodedata
import urllib.error
import urllib.request

from agentzero.catalog import WORK
from agentzero.state import waves, weapons

D = waves.CORPUS
LANG = waves.KNOWLEDGE / "raw/leanny/splat3/data/language"
ITEMS = [i for i in json.loads(weapons.ITEMS.read_text())["value"] if i["kind"] == "weapon"]
URL = "https://splatoon.oatmealdome.me/api/v1/three/coop/phases?count=5&startsAfter="
SPAN = dt.timedelta(7)
GUN = "Shooter_Normal_Coop"
HOLDER = {13: "みゆみゆーのあそびば"}
"""Eggstra Work events whose Splattershot player is known: #13 by the name tags over the crew's tiles in Azu's stream of it
(8 of 8 jobs looked at, every line-up)."""
RATE = {"shift": 0.141, "contest": 0.57}
"""Hours with the Splattershot in hand to an hour of video: in the two streams read of a shift with it (55 waves in 10.2 h),
and in a contest stream, where the holder keeps it all job (115 waves in 5.25 h)."""
START = "2022-09-09"  # Splatoon 3's first day: titles of before are Splatoon 2's


def flat(t: str) -> str:
    return re.sub(r"[\s・･·.\-'’]", "", unicodedata.normalize("NFKC", t)).lower()


NICK = {"アラマキ": "Cop_Shakespiral", "シェケナ": "Cop_Shakeup", "ダム": "Cop_Shakeup", "damu": "Cop_Shakeup", "鮭壩": "Cop_Shakeup", "ドンブラコ": "Cop_Shakeship",
        "難破船": "Cop_Shakeship", "沈没船": "Cop_Shakeship", "破船": "Cop_Shakeship", "トキシラズ": "Cop_Shakelift", "すじこ": "Cop_Shakehighway",
        "ムニエール": "Cop_Shakedent", "どんぴこ": "Cop_Shakerail", "ドンピコ": "Cop_Shakerail"}
SHORT = {
    "ボールド": "Shooter_Short", "わかば": "Shooter_First", "シャプマ": "Shooter_Precision", "モデラー": "Shooter_Blaze", "スシ": "Shooter_Normal",
    "52": "Shooter_Gravity", "ZAP": "Shooter_QuickMiddle", "プライム": "Shooter_Expert", "96": "Shooter_Heavy", "ジェット": "Shooter_Long",
    "スペシュ": "Shooter_QuickLong", "ノヴァ": "Blaster_Short", "ホット": "Blaster_Middle", "ロング": "Blaster_Long", "クラブラ": "Blaster_LightShort",
    "ラピ": "Blaster_Light", "ラピエリ": "Blaster_LightLong", "Sブラ": "Blaster_Precision", "L3": "Shooter_TripleQuick", "H3": "Shooter_TripleMiddle",
    "ボトル": "Shooter_Flash", "カーボン": "Roller_Compact", "スプロラ": "Roller_Normal", "ダイナモ": "Roller_Heavy", "ヴァリ": "Roller_Hunter",
    "ワイド": "Roller_Wide", "フィン": "Brush_Heavy", "スクイク": "Charger_Quick", "スクイックリン": "Charger_Quick", "スプチャ": "Charger_Normal",
    "リッター": "Charger_Long", "竹": "Charger_Light", "ソイチュ": "Charger_Keeper", "鉛筆": "Charger_Pencil", "バケツ": "Slosher_Strong",
    "スクスロ": "Slosher_Launcher", "オフロ": "Slosher_Bathtub", "エクス": "Slosher_Washtub", "モップ": "Slosher_Double", "スプスピ": "Spinner_Quick",
    "バレル": "Spinner_Standard", "ハイドラ": "Spinner_Hyper", "クーゲル": "Spinner_Downpour", "クゲ": "Spinner_Downpour", "ノーチ": "Spinner_Serein",
    "ノーチラス": "Spinner_Serein", "スパ": "Maneuver_Short", "マニュ": "Maneuver_Normal", "デュアル": "Maneuver_Dual", "クアッド": "Maneuver_Stepper",
    "ガエン": "Maneuver_Long", "パラシェル": "Shelter_Normal", "キャンプ": "Shelter_Wide", "黒傘": "Shelter_Compact", "和傘": "Shelter_Focus",
    "弓": "Stringer_Normal", "ラクト": "Stringer_Short", "フルイド": "Stringer_Explosion", "ジム": "Saber_Normal", "ドライブ": "Saber_Lite",
    "デンタル": "Saber_Heavy",
}
FULL = {flat(i["names"][lang]): i["key"] for i in ITEMS for lang in ("ja", "en")} | {flat(k): v + "_Coop" for k, v in SHORT.items()}


def stage_names() -> dict[str, str]:
    out = {}
    for code in ("JPja", "EUen", "CNzh"):
        for short, name in json.loads((LANG / f"{code}.json").read_text())["CommonMsg/Coop/CoopStageName"].items():
            if short not in ("Random", "Unknown", "Tutorial", "Manbou"):
                out[flat(name)] = "Cop_" + short + ("00" if short == "District" else "")
    return out | {flat(k): v for k, v in NICK.items()}


STAGES = sorted(stage_names().items(), key=lambda x: -len(x[0]))


def read_title(title: str) -> dict:
    n = unicodedata.normalize("NFKC", title)
    weapons = []
    for b in re.findall(r"[\[【〔(「]([^\]】〕)」]*)[\]】〕)」]", n):
        parts = [flat(p) for p in b.split("/")]
        if len(parts) == 4 and sum(p in FULL for p in parts) >= 3 and all(p in FULL or p in ("?", "？") for p in parts):
            weapons = [FULL.get(p, "?") for p in parts]
    date = None
    m = re.search(r"(?<!\d)(?:20)?(2[2-6])[./年](\d{1,2})[./月](\d{1,2})(?![\d/])", n)
    if m and 1 <= int(m[2]) <= 12 and 1 <= int(m[3]) <= 31:
        date = f"20{m[1]}-{int(m[2]):02d}-{int(m[3]):02d}"
    t = flat(title).replace("ランダム", "?")
    return {"stage": next((k for name, k in STAGES if name in t), None), "weapons": weapons, "date": date}


def schedule() -> dict[str, list[tuple[str, list[str]]]]:
    """The shifts (stage, weapons) running on each day of Japan that the kept answers cover for half of it at least."""
    mush = LANG.parent / "mush/1130"
    stage = {x["Id"]: x["__RowId"] for x in json.loads((mush / "CoopSceneInfo.json").read_text())}
    weapon = {x["Id"]: x["__RowId"] for x in json.loads((mush / "WeaponInfoMain.json").read_text()) if x["__RowId"].endswith("_Coop")}
    runs = {}
    for f in (WORK / "api").glob("20*.json"):
        got = json.loads(f.read_text())
        for x in got["Normal"] + (got.get("BigRun") or []):
            runs[x["startTime"]] = x
    japan = dt.timedelta(hours=9)
    when = lambda t: dt.datetime.fromisoformat(t.replace("Z", "")) + japan
    out, whole = collections.defaultdict(list), collections.Counter()
    for x in runs.values():
        a, b = when(x["startTime"]), when(x["endTime"])
        day = dt.datetime.combine(a.date(), dt.time())
        while day < b:
            hours = (min(b, day + dt.timedelta(1)) - max(a, day)).total_seconds() / 3600
            whole[day.date().isoformat()] += hours
            out[day.date().isoformat()].append((stage.get(x["stage"], "?"), [weapon.get(w + 20000, "?") for w in x["weapons"]]))
            day += dt.timedelta(1)
    return {d: v for d, v in out.items() if whole[d] >= 12}


def main() -> None:
    man = [json.loads(x) for x in (D / "manifest.jsonl").read_text().splitlines()]
    have = {json.loads(x)["id"] for x in (D / "segments.jsonl").read_text().splitlines()}
    reads = {m["id"]: read_title(m["title"] or "") for m in man}
    shifts = {}

    def add(date, stage, weapons, how):
        s = shifts.setdefault((date, stage, tuple(sorted(weapons))), {"date": date, "stage": stage, "weapons": sorted(weapons), "from": []})
        s["from"].append(how)

    for m in man:
        r = reads[m["id"]]
        if r["date"] and r["date"] >= START and r["stage"] and r["weapons"]:
            add(r["date"], r["stage"], r["weapons"], f"title {m['id']}")
    db = sqlite3.connect(f"file:{WORK / 'catalog.sqlite'}?mode=ro", uri=True)
    by = collections.defaultdict(collections.Counter)
    for date, stage, video, *crew in db.execute("SELECT date, stage, video, crew1, crew2, crew3, crew4 FROM everything WHERE mode='normal' AND stage IS NOT NULL AND NOT extra"):
        if None not in crew and len(set(crew)) == 4:
            by[date, stage, video][tuple(sorted(crew))] += 1
    for (date, stage, video), c in by.items():
        four, n = c.most_common(1)[0]
        if n >= 5 and n >= 0.8 * sum(c.values()):  # a random slot's weapon changes from job to job: no fixed four
            add(date, stage, four, f"read {video}")
    shifts = sorted(shifts.values(), key=lambda s: s["date"])
    (WORK / "shifts.json").write_text(json.dumps(shifts, ensure_ascii=False, indent=0))
    # two sources of one shift: do they agree?
    agree = [0, 0, []]
    for i, a in enumerate(shifts):
        for b in shifts[i + 1 :]:
            if b["date"] == a["date"] and a["stage"] == b["stage"]:
                agree[1] += 1
                agree[2].append((a, b))
    print("shift days:", len(shifts), "told twice or more:", sum(len(s["from"]) > 1 for s in shifts), "same day and stage but other weapons:", agree[1])
    for a, b in agree[2][:8]:
        print("   ", a["date"], a["stage"], a["weapons"], a["from"][:2], "|", b["weapons"], b["from"][:2])
    gun = [s for s in shifts if GUN in s["weapons"]]
    print("with the Splattershot:")
    for s in gun:
        print("  ", s["date"], s["stage"], s["weapons"], len(s["from"]), "sources", s["from"][0])
    day = dt.date.fromisoformat
    told = schedule()
    print("days the public schedule told:", len(told), "with the Splattershot:", sorted({(d, x[0]) for d, v in told.items() for x in v if GUN in x[1]}))
    wrong = [(s["date"], s["stage"], s["from"][:2]) for s in shifts if s["date"] in told and s["stage"] not in {x[0] for x in told[s["date"]]}]
    print("shifts of titles and reads on those days:", sum(s["date"] in told for s in shifts), "on another stage than the schedule's:", wrong[:12])
    more = []
    events = [e for e in json.loads((waves.KNOWLEDGE / "corpus/eggstra_events.json").read_text())["events"] if "Splattershot" in e["weapons"]]
    for m in man:
        r, title = reads[m["id"]], m["title"] or ""
        if m.get("filter", {}).get("status") != "candidate" or not m["duration_s"]:
            continue
        date = r["date"] or (None if m["date_approx"] else m["date"])
        if date and date < START:
            continue
        contest = re.search(r"バチコン|バイトチームコンテスト|バイトコンテスト|Eggstra", title, re.IGNORECASE)
        why = sure = stage = None
        if GUN in r["weapons"]:
            why, sure, stage = "the title names it among the shift's four", 0.97, r["stage"]
        elif re.search(r"スプラシューター\s*視点|納品（スプラシューター）", title):
            why, sure, stage = "the title: seen from the Splattershot's player, all job long", 0.97, r["stage"]
        elif re.search(r"(?<!ー)スシ[とのを！]", title) and "寿司" not in title:
            why, sure, stage = "the title names it", 0.9, r["stage"]
        elif date in told and not contest:
            on = [x for x in told[date] if r["stage"] in (None, x[0])]
            beside = [(day(date) + dt.timedelta(k)).isoformat() for k in (-1, 1)]  # a stream's date may be a day off
            off = on or [x for d in beside for x in told.get(d, []) if r["stage"] == x[0]]
            if any(GUN in x[1] for x in off):
                if r["stage"]:
                    why, sure, stage = f"its day and stage are a known shift's ({date}, the public schedule)", 0.95 if on else 0.85, r["stage"]
                else:
                    why, sure = f"its day is a known shift's ({date}, the public schedule), the title names no stage", 0.5
        elif date and not contest:
            near = [s for s in gun if abs((day(s["date"]) - day(date)).days) <= 1 and (r["stage"] is None or r["stage"] == s["stage"])]
            other = [s for s in shifts if s["date"] == date and GUN not in s["weapons"]]
            if near and r["stage"]:
                same = any(s["date"] == date for s in near)
                clash = any(s["stage"] == r["stage"] for s in other)
                if not clash:
                    why, sure, stage = f"its day and stage are a known shift's ({near[0]['date']})", 0.95 if same else 0.85, r["stage"]
            elif near and not other:
                why, sure, stage = f"its day is a known shift's ({near[0]['date']}), the title names no stage", 0.6, None
        if not why and contest:
            hit = [e for e in events if date and day(e["start"][:10]) - dt.timedelta(1) <= day(date) <= day(e["end"][:10]) + dt.timedelta(1)]
            named = [e for e in events if re.search(rf"第\s*{e['number']}\s*回", unicodedata.normalize("NFKC", title))]
            if hit or named:
                e = (hit or named)[0]
                mine = HOLDER.get(e["number"]) == m["channel"]
                why, sure, stage = f"Eggstra Work #{e['number']}: " + ("this player holds it, by the name tags in Azu's stream" if mine else "one of its four weapons, which player holds it is not said"), 0.95 if mine else 0.25, {"Sockeye Station": "Cop_Shakespiral", "Bonerattle Arena": "Cop_Shakerail"}[e["stage"]]
        if why and ("視点" in title or "（スプラシューター）" in title) and m["duration_s"] < 1800:
            gun_h = 0.95 * m["duration_s"] / 3600 * 0.8
        elif why:
            gun_h = m["duration_s"] / 3600 * (RATE["contest"] if why.startswith("Eggstra") else RATE["shift"]) * (sure if sure > 0.25 else 0)
        if why:
            more.append({"id": m["id"], "channel": m["channel"], "title": title, "date": date, "listed_date": m["date"], "hours": round(m["duration_s"] / 3600, 2),
                         "stage": stage, "why": why, "sure": sure, "gun_h": round(gun_h, 2), "kind": m["filter"].get("kind"), "in_corpus": m["id"] in have})
    (WORK / "wanted.json").write_text(json.dumps(more, ensure_ascii=False, indent=0))
    print(len(more), "videos,", sum(x["in_corpus"] for x in more), "in the corpus already")
    for x in sorted(more, key=lambda x: (x["stage"] != "Cop_Shakeup", -x["sure"], -x["hours"])):
        print("  ", x["id"], x["date"], x["channel"][:8], x["hours"], "h", x["stage"], x["sure"], "HAVE" if x["in_corpus"] else "", x["title"][:70], "|", x["why"][:60])


def open_days() -> dict:
    """{day: hours of listed Spawning Grounds video whose shift nothing tells}."""
    have = {json.loads(x)["id"] for x in (D / "segments.jsonl").read_text().splitlines()}
    told = {(s["date"], s["stage"]) for s in json.loads((WORK / "shifts.json").read_text())}
    out = collections.defaultdict(float)
    for line in (D / "manifest.jsonl").read_text().splitlines():
        m = json.loads(line)
        r = read_title(m["title"] or "")
        date = r["date"] or (None if m["date_approx"] else m["date"])
        if m["id"] in have or m.get("filter", {}).get("status") != "candidate" or not date or date < START or r["stage"] != "Cop_Shakeup":
            continue
        if not r["weapons"] and (date, r["stage"]) not in told and "シナリオ" not in m["title"]:
            out[dt.date.fromisoformat(date)] += (m["duration_s"] or 0) / 3600
    return out


def ask(most: int) -> None:
    days, asked = open_days(), 0
    print(round(sum(days.values())), "hours on", len(days), "days")
    for path in (WORK / "api").glob("20*.json"):
        a = dt.date.fromisoformat(path.stem)
        for d in [d for d in days if a + dt.timedelta(1) <= d <= a + SPAN]:
            del days[d]
    while days and asked < most:
        # a shift lasts up to 2 days: the window starts 2 days before its first video
        best = max(days, key=lambda d: sum(h for x, h in days.items() if d <= x <= d + SPAN - dt.timedelta(2)))
        start = best - dt.timedelta(2)
        hours = sum(days.pop(d) for d in [d for d in days if best <= d <= best + SPAN - dt.timedelta(2)])
        request = urllib.request.Request(f"{URL}{start}T00:00:00Z", headers={"User-Agent": "schedule-reader/1.0", "Accept": "application/json"})
        try:
            with urllib.request.urlopen(request, timeout=30) as answer:
                data = json.loads(answer.read())
        except (urllib.error.URLError, ValueError) as error:
            print("stopped:", error)
            return
        asked += 1
        (WORK / "api" / f"{start}.json").write_text(json.dumps(data))
        print(start, f"{hours:.1f} h", [(p["startTime"][:13], p["stage"], p["weapons"]) for p in data["Normal"]], "big run" if data["BigRun"] else "")
        time.sleep(4)
    print("left:", round(sum(days.values())), "hours on", len(days), "days")


if __name__ == "__main__":
    ask(int(sys.argv[2])) if sys.argv[1:2] == ["ask"] else main()
