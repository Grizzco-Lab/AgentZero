"""The experiment queue helper, on a queue file of its own."""

import json

import pytest

from agentzero.queue import lock_path, main, next_entry, run_order


def run(path, *args):
    main(["--file", str(path), *args])


def entries(path):
    return {e["id"]: e for e in json.loads(path.read_text())["entries"]}


def test_a_step_from_queued_to_done(tmp_path, capsys):
    path = tmp_path / "queue.json"
    run(
        path,
        "add",
        "a",
        "--title",
        "A",
        "--why",
        "Does A help?",
        "--group",
        "X",
        "--owner",
        "day agent",
        "--run-dir",
        "runs/a",
    )
    run(path, "add", "b", "--title", "B", "--why", "Does B?", "--device", "cpu")
    capsys.readouterr()
    run(path, "next")
    assert capsys.readouterr().out.strip() == "a"
    run(path, "next", "--device", "cpu")
    assert capsys.readouterr().out.strip() == "b"
    run(path, "start", "a", "--pgid", "4242", "--log", "a.log")
    a = entries(path)["a"]
    assert a["status"] == "running" and a["pgid"] == 4242 and a["started"]
    # Paths are made absolute, where the caller stands
    assert a["run_dir"].startswith("/") and a["log"].startswith("/")
    run(path, "done", "a", "--result", "A helps: 0.41 vs 0.40", "--next", "try B")
    a = entries(path)["a"]
    assert a["status"] == "done" and a["ended"]
    assert a["result_summary"].startswith("A helps") and a["next_step"] == "try B"
    run(path, "note", "b", "waits for A")
    assert entries(path)["b"]["notes"][0]["text"] == "waits for A"
    # Fields in the studio's order, the lock beside the file
    text = path.read_text()
    assert (
        text.index('"id"')
        < text.index('"title"')
        < text.index('"why"')
        < text.index('"status"')
    )
    assert lock_path(path).exists()


def test_the_order_is_the_priority_then_the_file(tmp_path, capsys):
    path = tmp_path / "queue.json"
    for name in "abcd":
        run(path, "add", name, "--title", name.upper())
    run(path, "pause", "a")
    doc = json.loads(path.read_text())
    assert [e["id"] for e in run_order(doc["entries"])] == ["a", "b", "c", "d"]
    # Paused entries keep their place but are never next
    assert next_entry(doc)["id"] == "b"
    run(path, "move", "d", "--first")
    run(path, "move", "a", "--after", "b")
    doc = json.loads(path.read_text())
    assert [e["id"] for e in run_order(doc["entries"])] == ["d", "b", "a", "c"]
    assert [entries(path)[i]["priority"] for i in "dbac"] == [4, 3, 2, 1]
    # A new entry goes last, one queued --first ahead of all
    run(path, "add", "e", "--title", "E")
    run(path, "add", "f", "--title", "F", "--first")
    doc = json.loads(path.read_text())
    assert [e["id"] for e in run_order(doc["entries"])] == [
        "f",
        "d",
        "b",
        "a",
        "c",
        "e",
    ]
    capsys.readouterr()
    run(path, "resume", "a")
    run(path, "start", "f")
    run(path, "next")
    assert capsys.readouterr().out.strip() == "d"
    with pytest.raises(SystemExit):
        run(path, "move", "f", "--last")


def test_fields_it_does_not_know_are_kept(tmp_path):
    path = tmp_path / "queue.json"
    path.write_text(
        json.dumps(
            {
                "version": 1,
                "board": "night",
                "entries": [
                    {"status": "queued", "id": "x", "custom": {"k": 1}, "title": "X"}
                ],
            }
        )
    )
    run(path, "edit", "x", "--why", "Why X?")
    doc = json.loads(path.read_text())
    assert doc["board"] == "night"
    assert doc["entries"][0] == {
        "id": "x",
        "title": "X",
        "why": "Why X?",
        "status": "queued",
        "custom": {"k": 1},
    }
    assert list(doc["entries"][0])[:4] == ["id", "title", "why", "status"]


def test_nothing_next_and_bad_files(tmp_path, capsys):
    path = tmp_path / "queue.json"
    with pytest.raises(SystemExit) as stop:
        run(path, "next")
    assert stop.value.code == 1
    path.write_text("{not json")
    with pytest.raises(SystemExit):
        run(path, "add", "a", "--title", "A")
    # A broken file is never overwritten
    assert path.read_text() == "{not json"
