"""The catalog's questions, tables and pages, on a small database of its own."""

import sqlite3

import pytest

from agentzero.catalog import HERE, THEME, build, catalog, teams
from agentzero.catalog.build import copy_tables
from agentzero.catalog.moves import climbs
from agentzero.catalog.moves.stages import STAGES, V


@pytest.fixture
def db():
    db = sqlite3.connect(":memory:")
    db.execute("CREATE TABLE names (kind TEXT, key TEXT, en TEXT, zh TEXT, ja TEXT)")
    db.executemany(
        "INSERT INTO names VALUES (?,?,?,?,?)",
        [
            ("stage", "Cop_Shakeup", "Spawning Grounds", "鲑坝", "シェケナダム"),
            ("tide", "high", "high", "满潮", None),
            ("team", "random", "freelance", "野工", "野良"),
        ],
    )
    return db


@pytest.mark.parametrize("name", ["Spawning Grounds", "spawning-grounds", "鲑坝", "Cop_Shakeup"])
def test_a_name_is_known_in_every_language(db, name):
    assert catalog.condition(db, f"stage={name}") == ("stage IN (?)", ["Cop_Shakeup"], ["stage"])


def test_conditions(db):
    assert catalog.condition(db, "eggs>=80") == ("eggs >= ?", [80.0], ["eggs"])
    assert catalog.condition(db, "team=野工") == ("team IN (?)", ["random"], ["team"])
    assert catalog.condition(db, "event=any")[0] == "event != 'none'"
    assert catalog.condition(db, "tide=unknown")[0] == "(tide IS NULL)"
    assert catalog.condition(db, "result=failed") == ("result IN (?,?)", ["wiped", "quota"], ["result"])
    with pytest.raises(SystemExit, match="near: Spawning Grounds"):
        catalog.condition(db, "stage=Spawning")


def test_the_movement_tables_are_replaced_whole(tmp_path):
    db = sqlite3.connect(f"file:{tmp_path / 'a.sqlite'}", uri=True)
    db.execute("ATTACH ? AS theirs", (str(tmp_path / "b.sqlite"),))
    for schema, n in (("main", 1), ("theirs", 2)):
        db.execute(f"CREATE TABLE {schema}.moves (id INTEGER PRIMARY KEY, wave TEXT)")
        db.execute(f"CREATE TABLE {schema}.spots (key TEXT PRIMARY KEY, stage TEXT)")
        db.executemany(f"INSERT INTO {schema}.moves VALUES (?, ?)", [(i, schema) for i in range(n)])
        db.execute(f"INSERT INTO {schema}.spots VALUES ('face', ?)", (schema,))
    copy_tables(db, "theirs", "main")
    assert db.execute("SELECT * FROM main.moves").fetchall() == [(0, "theirs"), (1, "theirs")]
    assert db.execute("SELECT stage FROM main.spots").fetchall() == [("theirs",)]


def broken_off(**other):
    """A last wave whose countdown the table lost with 20 s left, and the HUD after it."""
    wave = {"wave": 3, "start_s": 0.0, "end_s": 80.0, "extra": False, "to_zero": False} | other
    ending = {"kind": "clear", "wave": 3, "eggs": 70, "quota": 35}
    rows = [(80.0, 20, [41, 35]), (99.0, 1, [67, 35]), (101.0, 0, [70, 35]), (102.0, 0, [70, 35])]
    readings = [{"t": t, "timer": timer, "eggs": eggs} for t, timer, eggs in rows]
    return {"end_s": 106.0, "waves": [wave], "ending": ending}, readings


def test_eggs_come_from_the_ending_where_the_table_broke_off():
    job, readings = broken_off()
    assert build.end_count(job, readings, 41) == [70, 35, build.ENDING]
    assert build.end_count(job, readings, None) == [70, 35, build.ENDING]
    assert build.EGGS[build.ENDING] > 0
    # never less than was read, and only a count that stood while the timer showed 0
    assert build.end_count(job, readings, 72) is None
    assert build.end_count(job, readings[:2], 41) is None
    job["ending"]["eggs"] = 67
    assert build.end_count(job, readings, 41) is None
    # a countdown followed to 0 has its whole window; a wipe has no such count
    assert build.end_count(*broken_off(to_zero=True), 41) is None
    job, readings = broken_off()
    job["ending"]["kind"] = "wipe"
    assert build.end_count(job, readings, 41) is None


def test_a_wave_in_several_films_counts_once(db, tmp_path, monkeypatch):
    (tmp_path / "together-four.json").write_text('{"who": "A, B", "jobs": {"a/job-00": "1-2", "b/job-04": "1-2"}, "waves": {"a/job-00#1": "a/job-00#1", "b/job-04#1": "a/job-00#1"}}')
    monkeypatch.setattr(build, "WORK", tmp_path)
    jobs, same = build.together()
    assert jobs["b/job-04"] == ("A, B", "1-2") and same["b/job-04#1"] == same["a/job-00#1"]
    rows = [{"id": i, "same_wave": same.get(i)} for i in ("c/job-01#1", "b/job-04#1", "a/job-00#1", "c/job-01#2")]
    assert [r["id"] for r in catalog.once(rows)] == ["c/job-01#1", "b/job-04#1", "c/job-01#2"]
    assert catalog.condition(db, "together=yes")[0] == "together IS NOT NULL"
    assert catalog.condition(db, "together=1-2,1-3") == ("together_job IN (?,?)", ["1-2", "1-3"], [])


def test_films_of_one_wave_agree():
    def film(eggs, result, same="a#1"):
        return {"same_wave": same} | {k: v for f, x in (("quota", 32), ("eggs", eggs), ("result", result), ("tide", None), ("event", None)) for k, v in ((f, x), (f"{f}_conf", 0.9), (f"{f}_source", "read"))}

    W = [film(17, None), film(71, "cleared"), film(71, "cleared"), film(5, None, None), film(50, "cleared", "b#1"), film(60, "cleared", "b#1")]
    ends = [("cut", 0, "1-2"), ("wipe", 1, "1-2"), ("wipe", 1, "1-2"), ("clear", 0, None)]
    J = [{"together_job": n, "dive": d, "dive_reason": e, "ending": e, "ending_wave": 3, "ending_after_s": 0.0, "ending_source": "read"} for e, d, n in ends]
    assert build.settle(J, W) == 3
    assert [(j["ending"], j["dive"]) for j in J] == [("wipe", 1)] * 3 + [("clear", 0)]
    assert (W[0]["eggs"], W[0]["result"], W[0]["eggs_source"]) == (71, "cleared", "2 other films of the same wave")
    # a wave with one film, and two films against one another, stay as they were read
    assert [w["eggs"] for w in W[3:]] == [5, 50, 60]


def plates(random=0, fixed=0, unknown=0):
    kinds = ["random"] * random + ["fixed"] * fixed + ["unknown"] * unknown
    return {n: {"team": kind, "jobs": 3} for n, kind in enumerate(kinds)}


@pytest.mark.parametrize(
    ("title", "jobs", "team"),
    [
        ("トキシラズで野良修行", {}, "random"),
        ("アラマキ乱獲", {}, "fixed"),
        ("開幕野良→乱獲", {}, "mixed"),
        ("野良バチコン", {}, "random"),
        ("スジコ", {}, None),
        ("スジコ", plates(random=2), None),
        ("スジコ", plates(random=9, fixed=8), "mixed"),
        ("アラマキ乱獲", plates(random=3, fixed=30), "fixed"),
        ("アラマキ乱獲", plates(random=20, fixed=20), "mixed"),
        ("乱獲 好記録集", plates(random=7), "fixed"),
    ],
)
def test_a_video_is_told_by_its_title_unless_its_plates_say_another(title, jobs, team):
    assert teams.video(title, "", jobs)[0] == team


def test_a_job_is_told_by_its_plates_first():
    random, fixed, unread = {"team": "random"}, {"team": "fixed", "jobs": 9}, {"team": "unknown"}
    assert teams.job(("mixed", ""), random)[::3] == ("random", "job")
    assert teams.job(("random", ""), fixed)[::3] == ("fixed", "job")
    # a substitute in an overfishing team is no matchmaking
    assert teams.job(("fixed", ""), random)[::3] == ("fixed", "video")
    assert teams.job(("random", ""), unread)[::3] == ("random", "video")
    assert teams.job((None, ""), None)[0] is None


@pytest.mark.parametrize("page", ["page.html", "moves/page.html", "moves/climbs.html"])
def test_pages_follow_the_lab(page):
    """What THEME needs of a page: its place, and the names it uses."""
    text = (HERE / page).read_text()
    assert text.count("/*THEME*/") == 1 and text.count("/*DATA*/") == 1
    for name in ("function setTheme(", "recall = (", 'id="theme"', "--bg:", "--panel:", "--ink:", "--soft:", "--rule:", "--accent:"):
        assert name in text
    assert "setTheme(" in THEME and "recall(" in THEME and '$("theme")' in THEME


@pytest.mark.parametrize("stage", STAGES)
def test_the_climbs_of_a_stage_hold_together(stage):
    spots = STAGES[stage]["spots"]
    assert len({s["key"] for s in spots}) == len(spots)
    assert (HERE / f"moves/ground-{stage}.png").is_file()
    x, z, w, h = STAGES[stage]["view"]
    for s in spots:
        assert len(s["camera"]) == len(s["ways"])
        assert ("wall" in s) == (s["move"] == "climb")
        assert all(x < at[0] < x + w and z < at[2] < z + h for way in s["ways"] for at in way)
        for video, start, end, _, *way in s["clips"]:
            assert video in V and (end is None or 0.35 <= end - start <= 1.0)
            assert (way or [0])[0] < len(s["ways"])


def test_a_way_there_and_back_is_drawn_side_by_side():
    there, back = ((0, 7, 0), (0, 7, 8)), ((0, 7, 8), (0, 7, 0))
    s = {"ways": [there, back], "gap": {}}
    assert climbs.apart(*there, s) == [[-0.8, 0.0], [-0.8, 8.0]]
    assert climbs.apart(*back, s) == [[0.8, 8.0], [0.8, 0.0]]
