"""The catalog's questions, tables and pages, on a small database of its own."""

import sqlite3

import pytest

from agentzero.catalog import HERE, THEME, catalog
from agentzero.catalog.build import copy_tables


@pytest.fixture
def db():
    db = sqlite3.connect(":memory:")
    db.execute("CREATE TABLE names (kind TEXT, key TEXT, en TEXT, zh TEXT, ja TEXT)")
    db.executemany(
        "INSERT INTO names VALUES (?,?,?,?,?)",
        [
            ("stage", "Cop_Shakeup", "Spawning Grounds", "鲑坝", "シェケナダム"),
            ("tide", "high", "high", "满潮", None),
        ],
    )
    return db


@pytest.mark.parametrize("name", ["Spawning Grounds", "spawning-grounds", "鲑坝", "Cop_Shakeup"])
def test_a_name_is_known_in_every_language(db, name):
    assert catalog.condition(db, f"stage={name}") == ("stage IN (?)", ["Cop_Shakeup"], ["stage"])


def test_conditions(db):
    assert catalog.condition(db, "eggs>=80") == ("eggs >= ?", [80.0], ["eggs"])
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


@pytest.mark.parametrize("page", ["page.html", "moves/page.html"])
def test_pages_follow_the_lab(page):
    """What THEME needs of a page: its place, and the names it uses."""
    text = (HERE / page).read_text()
    assert text.count("/*THEME*/") == 1 and text.count("/*DATA*/") == 1
    for name in ("function setTheme(", "recall = (", 'id="theme"'):
        assert name in text
    assert "setTheme(" in THEME and "recall(" in THEME and '$("theme")' in THEME
