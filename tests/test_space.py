"""The storage guard, on faked command outputs and a fake /proc."""

import json
import signal
import subprocess

import pytest

from agentzero import queue, space, win11

GB = space.GB


def zpool(free_gb, cap, code=0, stderr=""):
    """A fake ``subprocess.run`` answering for a pool that can take ``free_gb``."""

    def run(command, **_):
        assert command[:5] == ["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=10"]
        assert "zfs get -Hp -o value available rpool" in command[-1]
        return subprocess.CompletedProcess(
            command, code, f"{int(free_gb * GB)}\n{cap}\n", stderr
        )

    return run


def a_check(pool_free_gb, cap=50, local_free_gb=900, local_percent=50):
    config = space.Settings(recordings=None)
    return space.Check(
        config,
        [
            space.pool_reading(config, zpool(pool_free_gb, cap)),
            space.Reading("here", free=int(local_free_gb * GB), percent=local_percent),
        ],
    )


def test_levels_from_the_pool():
    assert a_check(844, 78).level == "ok"
    assert a_check(101, 95).level == "ok"  # what it can take, not the share used
    assert a_check(99, 50).level == "hold"
    assert a_check(49, 90).level == "critical"
    # The worst reading decides: this host low, the pool fine
    assert a_check(800, 50, local_free_gb=100).level == "critical"
    assert a_check(800, 50, local_percent=85).level == "hold"
    assert "critical" in a_check(10).reason() and "usable" in a_check(10).reason()


def test_what_else_writes_is_stopped_once():
    config = space.Settings(stop_units=("a-mount",))
    doc = {
        "entries": [
            {"id": "here", "status": "running", "pgid": 7},
            {"id": "there", "status": "running", "host": "win11"},
            {"id": "waits", "status": "paused", "host": "win11"},
        ]
    }
    asked = set()
    assert space.others_writing(doc, config, asked) == [
        ["agentzero-queue", "stop", "there"],
        ["systemctl", "--user", "stop", "a-mount"],
    ]
    assert space.others_writing(doc, config, asked) == []


def test_the_trend_sees_a_leak_and_not_a_copy():
    trend = space.Trend()
    for minute in range(20):
        trend.see(minute * 60, (300 - minute) * GB)
    assert trend.hours_left is None  # too short a past
    for minute in range(20, 120):
        trend.see(minute * 60, (300 - minute) * GB)
    assert trend.falling / GB == pytest.approx(60)
    assert trend.hours_left == pytest.approx(181 / 60, abs=0.01)
    for minute in range(120, 240):  # it stopped, and an hour went by
        trend.see(minute * 60, 181 * GB)
    assert trend.hours_left is None
    found = a_check(181)
    entries = {"entries": [{"id": "x", "space_stopped": "now"}, {"id": "y"}]}
    state = space.state_doc(found, trend, entries, "then")
    assert state["usable_gb"] == 181 and state["stopped"] == ["x"]
    assert state["level"] == "ok" and state["hours_left"] is None


def test_an_unreachable_host_is_unknown_and_allowed():
    config = space.Settings()
    reading = space.pool_reading(
        config, zpool(0, 0, code=255, stderr="ssh: connect to host pve: timed out")
    )
    assert reading.error and "timed out" in reading.error
    found = space.Check(config, [reading, space.Reading("here", 900 * GB, 50)])
    assert found.level == "ok" and not found.held
    assert found.unknown == [reading]
    assert "UNKNOWN" in found.reason() and "UNKNOWN" in found.text()

    def broken(command, **_):
        raise subprocess.TimeoutExpired(command, 30)

    assert space.pool_reading(config, broken).error
    assert space.parse_pool("p", "garbage\n").error


def test_settings_from_space_json_and_the_environment(tmp_path, monkeypatch):
    path = tmp_path / "queue.json"
    (tmp_path / "space.json").write_text(
        json.dumps({"host": "other", "hold_free_gb": 500, "recordings": None})
    )
    monkeypatch.setenv("AGENTZERO_SPACE_POOL", "tank")
    config = space.settings(path)
    assert (config.host, config.pool, config.hold_free) == ("other", "tank", 500 * GB)
    assert config.critical_free == space.CRITICAL_FREE and config.recordings is None
    disk = {"free": 40 * GB, "total": 500 * GB}
    assert "40 GB" in space.vm_disk_reason(disk, config)
    assert space.vm_disk_reason({"free": 60 * GB}, config) is None
    assert space.vm_disk_reason(None, config) is None


def test_next_hands_out_nothing_while_held(tmp_path, monkeypatch, capsys):
    path = tmp_path / "queue.json"
    queue.main(["--file", str(path), "add", "a", "--title", "A", "--why", "?"])
    here = space.Reading("here", 900 * GB, 5)
    monkeypatch.setattr(space, "local_reading", lambda p: here)

    def pool(free_gb, cap=50, code=0):
        monkeypatch.setattr(subprocess, "run", zpool(free_gb, cap, code))

    pool(80)
    for args in (["next"], ["next", "--take"], ["space"]):
        with pytest.raises(SystemExit) as out:
            queue.main(["--file", str(path), *args])
        assert out.value.code == space.HELD_EXIT
    err = capsys.readouterr().err
    assert "held: storage hold" in err and "rpool on pve: 80 GB usable" in err
    assert queue.load(path)["entries"][0]["status"] == "queued"
    # An unreachable pool: allowed, loudly
    pool(0, code=255)
    queue.main(["--file", str(path), "next", "--take"])
    out = capsys.readouterr()
    assert out.out.strip() == "a" and "WARNING: storage UNKNOWN" in out.err
    # Nothing left to run is still exit 1
    pool(800)
    with pytest.raises(SystemExit) as out:
        queue.main(["--file", str(path), "next"])
    assert out.value.code == 1


def entry(entry_id, pgid, **fields):
    return {"id": entry_id, "status": "running", "pgid": pgid} | fields


class Groups:
    """Fake process groups: their states, and the signals sent."""

    def __init__(self, **states):
        self.states = {int(k[1:]): v for k, v in states.items()}
        self.sent = []

    def of(self, pgid):
        return list(self.states.get(pgid, ""))

    def send(self, pgid, sig):
        if pgid not in self.states:
            return False
        self.sent.append((pgid, sig))
        self.states[pgid] = ("T" if sig == signal.SIGSTOP else "R") * len(
            self.states[pgid]
        )
        return True


def tick(doc, found, groups, recording=None):
    return space.guard_tick(
        doc, "t", found, groups.of, groups.send, lambda folder: recording
    )


def test_the_guard_stops_and_resumes_only_its_own():
    doc = {
        "entries": [
            entry("mine", 100),
            entry("frozen", 200),  # the recording watchdog froze it
            entry("remote", 300, host="win11"),
            entry("done", 400, status="done"),
        ]
    }
    groups = Groups(g100="RS", g200="TT", g300="R", g400="R")
    # Held but not critical: nothing stops
    assert tick(doc, a_check(80), groups) == [] and groups.sent == []
    # Critical: this host's running group that runs stops, and is marked
    assert tick(doc, a_check(40), groups) == ["stopped mine (group 100)"]
    assert groups.sent == [(100, signal.SIGSTOP)]
    mine, frozen = doc["entries"][:2]
    assert (
        mine["space_stopped"] == "t" and "stopped group 100" in mine["notes"][0]["text"]
    )
    assert "space_stopped" not in frozen
    # The recording watchdog lets it go while the pool is still low: stopped again
    groups.states[100] = "RR"
    assert tick(doc, a_check(80), groups) == ["stopped mine again (group 100)"]
    # Back above the hold threshold, but a recording runs: it waits
    groups.sent.clear()
    lines = tick(doc, a_check(800), groups, recording="2026-09-30_12-00-00")
    assert groups.sent == [] and "records 2026-09-30_12-00-00" in lines[0]
    # A reading unknown: it waits too
    unsure = a_check(800)
    unsure.readings.append(space.Reading("x", error="unreachable"))
    assert tick(doc, unsure, groups) == [] and groups.sent == []
    # Sure and idle: only its own group resumes, never the frozen one
    assert tick(doc, a_check(800), groups) == ["resumed mine (group 100)"]
    assert groups.sent == [(100, signal.SIGCONT)] and "space_stopped" not in mine
    assert groups.states[200] == "TT"
    # One it stopped stays its own when its entry is closed meanwhile
    tick(doc, a_check(40), groups)
    mine["status"] = "failed"
    assert tick(doc, a_check(800), groups) == ["resumed mine (group 100)"]
    mine["status"] = "running"
    # A group that ended while stopped loses the mark
    mine["space_stopped"] = "t"
    del groups.states[100]
    tick(doc, a_check(40), groups)
    assert "space_stopped" not in mine and "is gone" in mine["notes"][-1]["text"]


def test_group_states_from_proc(tmp_path):
    for pid, stat in (
        (11, "11 (python (x) y) R 1 500 500 0"),
        (12, "12 (tar) T 11 500 500 0"),
        (13, "13 (bash) S 1 600 600 0"),
    ):
        (tmp_path / str(pid)).mkdir()
        (tmp_path / str(pid) / "stat").write_text(stat)
    (tmp_path / "self").mkdir()
    assert sorted(space.group_states(500, tmp_path)) == ["R", "T"]
    assert space.group_states(700, tmp_path) == []


def test_recording_is_a_session_without_a_stop_time(tmp_path):
    (tmp_path / "a").mkdir()
    (tmp_path / "a" / "session.json").write_text('{"stopped_at_unix_ms": 1}')
    assert space.recording(tmp_path) is None
    (tmp_path / "b").mkdir()
    (tmp_path / "b" / "session.json").write_text("{}")
    assert space.recording(tmp_path) == "b"
    assert space.recording(None) is None


def test_the_vm_reports_its_disk():
    output = (
        "NVIDIA GeForce RTX 4080 SUPER, 73, 3100, 16376, 77, 210.93\n"
        "--apps-- \n24904, C:\\Python\\python.exe, [N/A]\n"
        "--disk-- \n358813962240 177124761600\n"
    )
    doc = win11.parse_gpu(output)
    assert doc["disk"] == {"free": 358813962240, "total": 535938723840}
    assert doc["processes"][0]["name"] == "python.exe"
    assert win11.parse_gpu(output.split("--disk--")[0])["disk"] is None


def test_the_win11_runner_holds_and_gives_back_what_it_took(tmp_path, monkeypatch):
    monkeypatch.setattr(win11, "root", lambda: tmp_path)
    path = tmp_path / "runs" / "queue.json"
    (tmp_path / "runs" / "win11").mkdir(parents=True)
    queue.main(
        ["--file", str(path), "add", "a", "--title", "A", "--why", "?"]
        + ["--command", "python -m x --out runs/a"]
    )
    runner = win11.Runner(path, None, False)
    ok = space.Check(space.Settings(), [space.Reading("d", 900 * GB, 5)])
    held = space.Check(space.Settings(), [space.Reading("rpool", 100 * GB, 90)])
    now = [ok, ok]  # two looks fine, then held
    monkeypatch.setattr(space, "check", lambda p: now.pop() if now else held)
    monkeypatch.setattr(win11, "push_code", lambda: "code at abc already")

    def no_push(paths):
        raise AssertionError("pushed while held")

    monkeypatch.setattr(win11, "push", no_push)
    assert runner.space_hold() is None
    # The VM's C: low holds it on its own
    runner.disk = {"free": 10 * GB, "total": 500 * GB}
    assert "win11 C:" in runner.space_hold()
    runner.disk = None
    entry = runner.take_next()
    assert runner.launch(entry) is None
    a = queue.load(path)["entries"][0]
    assert a["status"] == "queued" and "host" not in a and "started" not in a
    log = (tmp_path / "runs/win11/runner.log").read_text()
    assert "goes back to the queue: storage critical" in log
