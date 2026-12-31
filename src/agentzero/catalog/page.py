"""The page (index.html in the work folder, one file) from catalog.sqlite, wanted.json and page.html; and the pages of the
movement tricks take the lab's look as it is now, however long ago they were made."""
import json
import re
import sqlite3

from agentzero.catalog import HERE, THEME, WORK

PLAYERS = {"*tasu7ちゃんねる*": "+7", "らんど": "らんど", "しょりお": "しょりお", "みゆみゆーのあそびば": "みゆみゆー", "神人87": "神人87",
           "Marty (マー)": "Marty", "Kenshiro SalmonRun けんしろ": "けんしろ"}
RESULTS = {"cleared": "通关", "wiped": "全灭", "quota": "没到目标"}
db = sqlite3.connect(f"file:{WORK / 'catalog.sqlite'}?mode=ro", uri=True)
db.row_factory = sqlite3.Row
zh = {(r["kind"], r["key"]): r["zh"] for r in db.execute("SELECT * FROM names")}


def coder(kind):
    seen: dict = {}
    names: list = []

    def code(key):
        if key is None:
            return -1
        if key not in seen:
            seen[key] = len(names)
            names.append(zh[kind, key])
        return seen[key]

    return code, names


stage, stages = coder("stage")
weapon, weapons = coder("weapon")
tide, tides = coder("tide")
event, events = coder("event")
mode, modes = coder("mode")
team, teams = coder("team")
for key in ("high", "normal", "low"):
    tide(key)
event("none")
for key in ("normal", "big_run", "eggstra", "private"):
    mode(key)
for key in ("random", "fixed", "mixed"):
    team(key)
weapon("Shooter_Normal_Coop")
results = list(RESULTS.values())
players, videos, at, waves, shared, played = [], [], {}, [], {}, []
for v in db.execute("SELECT * FROM videos WHERE read ORDER BY date DESC, id"):
    name = PLAYERS.get(v["player"], v["player"])
    if name not in players:
        players.append(name)
    at[v["id"]] = len(videos)
    videos.append([v["id"], players.index(name), v["date"]])
for r in db.execute("SELECT * FROM everything WHERE read AND stage_source != 'not read yet' ORDER BY date DESC, video, start_s"):
    m = mode(r["mode"])
    flags = (m if m >= 0 else 7) | r["dive"] << 3 | r["buttons"] << 4 | r["job_number"] << 5 | r["extra"] << 30
    crew = sorted({weapon(r[f"crew{i}"]) for i in range(1, 5)} | {weapon(r["weapon"])} - {-1})
    waves.append([at[r["video"]], round(r["start_s"]), r["wave"], stage(r["stage"]), weapon(r["weapon"]), tide(r["tide"]), event(r["event"]),
                  -1 if r["eggs"] is None else r["eggs"], -1 if r["quota"] is None else r["quota"],
                  list(RESULTS).index(r["result"]) if r["result"] else -1, flags, crew, round(r["end_s"] - r["start_s"]),
                  team(r["team"]), int(r["team_by"] == "job"),
                  shared.setdefault(r["same_wave"], len(shared)) if r["same_wave"] else -1,
                  -1 if not r["together_job"] else played.index(r["together_job"]) if r["together_job"] in played else played.append(r["together_job"]) or len(played) - 1])

WHY = [(r"the title names it among", "标题写了这一班的四把武器，里面有它"), (r"the title: seen from", "标题写明是拿斯普拉射击枪的视角，整局都是"),
       (r"the title names it$", "标题里提到了它"), (r"its day and stage", "日期和地图都对得上一班有它的打工"), (r"this player holds it", "拿枪的就是这位玩家，一局五波都是它")]


def item(x):
    why = next((z for p, z in WHY if re.search(p, x["why"])), "")
    title = re.sub(r"\s+", " ", re.sub(r"【(スプラトゥーン.?3?[^】]*|サーモンラン[^】]*|XP\d+)】", "", x["title"])).strip()
    title = re.sub(r"[\U0001F000-\U0001FAFF\u2600-\u27BF\uFE0F]", "", title).strip()
    return {"id": x["id"], "title": title, "player": PLAYERS.get(x["channel"], x["channel"]), "date": x["date"], "hours": x["hours"], "gun": x["gun_h"], "why": why}


more = [x for x in json.loads((WORK / "wanted.json").read_text()) if not x["in_corpus"] and x["sure"] >= 0.85]
more.sort(key=lambda x: (-x["gun_h"], x["id"]))
dam = [x for x in more if x["stage"] == "Cop_Shakeup"]
event13 = [x for x in more if x["why"].startswith("Eggstra") and x["sure"] >= 0.9]
clips = [x for x in more if x["why"].startswith("the title: seen from")]
rest = [x for x in more if x not in dam and x not in event13 and x not in clips]
hours = lambda q: sum(x["hours"] for x in q)
gun = lambda q: sum(x["gun_h"] for x in q)
tell = lambda q: f"{len(q)} 个录像，全长 {hours(q):.0f} 小时，估计拿着枪的有 {gun(q):.1f} 小时。"
total = db.execute("SELECT COUNT(*), SUM(read), SUM(jobs), SUM(CASE WHEN read THEN jobs END) FROM videos").fetchone()
built = db.execute("SELECT MIN(date), MAX(date) FROM videos WHERE read").fetchone()
unread = total[0] - total[1]
lead = f"十四位高手的 {total[0]} 个录像都切成了一局一局、一波一波" + (
    f"。其中 {total[1]} 个已经认出地图、武器、潮位和特殊夜，剩下 {unread} 个还在读，读完会补进来。" if unread else "，每一波认出了地图、武器、潮位和特殊夜。") + "点时间会跳到 YouTube 上那一波开始的地方。"
data = {
    "cols": ["video", "start", "wave", "stage", "weapon", "tide", "event", "eggs", "quota", "result", "flags", "crew", "length", "team", "by_job", "same", "together"],
    "stages": stages, "weapons": weapons, "tides": tides, "events": events, "modes": modes, "teams": teams, "players": players, "results": results, "together": played,
    "videos": videos, "waves": waves, "lead": lead,
    "want": {
        "lead": "这些录像我们还没有，一个都没下载。它们是从各频道的录像标题和日期里找出来的，肯定或者几乎肯定用到斯普拉射击枪。拿枪的时间是估计：平常打工时一人一波换一把，大约四分之一的波轮到它。",
        "groups": [
            {"name": "鲑坝", "note": tell(dam) + "其中 2025 年 3 月 23、24 日那一班最好，Azu 和 ガンジー 两边都录了。", "items": [item(x) for x in dam]},
            {"name": "第 13 回团队打工竞赛，みゆみゆー视角", "note": tell(event13) + "地图是新卷堡，五波固定，里面有一波干潮白天和一波满潮白天，每局都一样。", "items": [item(x) for x in event13]},
            {"name": "别的地图", "note": tell(rest), "items": [item(x) for x in rest]},
            {"name": "竞赛的高分单局", "note": "每个十分钟左右，一整局都是它，一局打到三百多个金鲑鱼卵。", "items": [item(x) for x in clips]},
        ],
    },
}
text = json.dumps(data, ensure_ascii=False, separators=(",", ":")).replace("</", "<\\/")
(WORK / "index.html").write_text((HERE / "page.html").read_text().replace("/*THEME*/", THEME).replace("/*DATA*/", text))
print(len(waves), "waves on the page,", round((WORK / "index.html").stat().st_size / 1e6, 2), "MB; to find:", [(g["name"], len(g["items"])) for g in data["want"]["groups"]])
print("dam", tell(dam), "| 13", tell(event13), "| rest", tell(rest), "| clips", tell(clips))
for path in sorted((WORK / "moves").glob("moves*.html")):
    old = path.read_text()
    new = re.sub(r"^(?:// Grizzco Lab shows|setTheme\(recall\().*?(?=^\$\(\"theme\"\)\.onclick)", lambda _: THEME + "\n", old, count=1, flags=re.MULTILINE | re.DOTALL)
    if new != old:
        path.write_text(new)
    print(path.name, "" if THEME in new else "will not follow the lab's look: it picks its theme in a way of its own")
