"""The reward of a recorded session: a person's jobs walked as the RL loop walks one."""

import json
import struct
import time

import gameplay_data as gd
import numpy as np
import pytest

from agentzero.rl import reward as W
from agentzero.rl import rows as R
from agentzero.rl import session_reward as S
from test_rl import chum, egg, row


@pytest.fixture(autouse=True)
def without_alive(monkeypatch):
    """These tests count events by hand, and being alive pays at every step."""
    step = W.step
    monkeypatch.setattr(W, "step", lambda *a, **k: {n: v for n, v in step(*a, **k).items() if n != "alive"})


def walk(*rows, inputs=None):
    w = S.Walk(inputs or S.Inputs("none"), every_row=False)
    for i, r in enumerate(rows):
        if w.wanted(r.f):
            w.row(i, r)
    return w


def in_job(f, **k):
    wave = k.pop("wave", 0)
    timer = k.pop("timer", 5000)
    r = row(f, **k)
    r.wave, r.timer_frames = wave, timer
    return r


def gone(f):
    r = in_job(f)
    r.flags &= ~R.FLAG_IN_JOB
    return r


def banked(f, count, **k):
    return in_job(f, banked=count, **k)


def test_the_table_is_trains_own_stick():
    from agentzero.rl import train as T

    assert S.EVENT_SHOWN == T.EVENT_SHOWN
    assert S.LIVE_EVERY_S == 0.2
    assert S.STICK_FULL == T.STICK_FULL
    assert S.STICK_REST == T.STICK_REST[0]
    assert S.FRAMES_A_ROW == __import__("agentzero.rl.train2", fromlist=["FRAMES_A_ROW"]).FRAMES_A_ROW


def test_nothing_counts_before_the_hand_over():
    # Entry motions, with eggs moving: not yet the player's
    entry = next(iter(S.ENTRY_MOTIONS))
    w = walk(banked(100, 0, motion=entry), banked(102, 3, motion=entry), banked(104, 3), banked(106, 4))
    assert [j.number for j in w.jobs] == [1]
    assert w.jobs[0].by_event == {"egg_delivered": W.TABLE.egg_delivered}
    assert w.jobs[0].first_f == 104


def test_a_step_every_two_presents_sums_the_rows_between():
    w = walk(banked(100, 0), banked(101, 1), banked(102, 1), banked(103, 2), banked(104, 2))
    assert w.jobs[0].by_event["egg_delivered"] == 2 * W.TABLE.egg_delivered
    assert w.jobs[0].steps == 2


def test_a_death_ends_the_job_and_what_follows_counts_for_nothing():
    dead = next(iter(W.DEAD_MOTIONS))
    w = walk(
        in_job(100),
        in_job(102, motion=dead),
        in_job(104, motion=0x96, banked=5),  # the job's memory, the player back up
        in_job(106, motion=0x96, banked=6),
    )
    assert len(w.jobs) == 1
    assert w.jobs[0].ended == "dead"
    assert w.jobs[0].by_event == {"death": W.TABLE.death}
    assert w.total == W.TABLE.death


def test_each_job_is_counted_apart_with_the_time_between_them_not_at_all():
    dead = next(iter(W.DEAD_MOTIONS))
    w = walk(
        banked(100, 0),
        banked(102, 1),
        in_job(104, banked=1, motion=dead),
        gone(106),
        gone(108),
        banked(110, 0),
        banked(112, 2),
        gone(114),
    )
    assert [j.number for j in w.jobs] == [1, 2]
    assert w.jobs[0].total == W.TABLE.egg_delivered + W.TABLE.death
    assert w.jobs[0].ended == "dead"
    assert w.jobs[1].total == 2 * W.TABLE.egg_delivered
    assert w.jobs[1].before_total == w.jobs[0].total
    assert w.total == w.jobs[0].total + w.jobs[1].total
    assert w.jobs[1].ended == "file end"


def test_a_next_job_with_no_gap_is_seen_by_its_timer_coming_back_up():
    dead = next(iter(W.DEAD_MOTIONS))
    w = walk(in_job(100, timer=4000), in_job(102, timer=3990, motion=dead), in_job(104, timer=3990), in_job(106, timer=6000))
    assert len(w.jobs) == 2


def test_the_result_room_ends_a_job():
    motion = next(iter(S.MOTIONS_OF_RESULT))
    w = walk(banked(100, 0), banked(102, 0, motion=motion), banked(104, 9, motion=0x96), banked(106, 9))
    assert w.jobs[0].ended == "result"
    assert w.total == 0


def test_a_row_of_no_memory_is_no_end_a_second_of_them_is():
    w = walk(banked(100, 0), gone(102), banked(104, 1), *[gone(f) for f in range(106, 170, 2)], banked(170, 2, timer=4000), banked(172, 3, timer=3990))
    assert len(w.jobs) == 2
    assert w.jobs[0].ended == "job gone"
    assert w.jobs[0].total == W.TABLE.egg_delivered
    assert w.jobs[1].first_f == 170
    assert w.jobs[1].total == W.TABLE.egg_delivered


def test_a_recording_begun_in_a_later_wave_counts_from_its_first_row_only_then():
    w = walk(banked(100, 2, wave=1), banked(102, 3, wave=1), gone(104), *[gone(f) for f in range(106, 170, 2)], banked(170, 3, wave=2), banked(172, 4, wave=2))
    assert len(w.jobs) == 1
    assert w.jobs[0].started == "mid job"
    assert w.jobs[0].total == W.TABLE.egg_delivered


def test_a_timer_coming_back_up_in_a_wave_is_another_job_paused_across():
    w = walk(in_job(100, timer=3000), in_job(102, timer=2998), banked(9000, 4, timer=6000), banked(9002, 5, timer=5998))
    assert len(w.jobs) == 2
    assert w.jobs[0].ended == "next job"
    assert w.jobs[0].total == 0
    assert w.jobs[1].total == W.TABLE.egg_delivered


def test_a_row_without_players_compares_the_next_with_the_last_that_had_them():
    empty = banked(102, 1)
    empty.players = None
    w = walk(banked(100, 0), empty, banked(104, 1))
    assert w.jobs[0].by_event == {"egg_delivered": W.TABLE.egg_delivered}


def test_waves_count_from_one_and_later_waves_stay_in_the_job():
    w = walk(banked(100, 0), banked(102, 1), banked(104, 2, wave=1), banked(106, 2, wave=1), banked(108, 3, wave=2))
    assert len(w.jobs) == 1
    assert w.jobs[0].by_wave == {1: 1.0, 2: 1.0, 3: 1.0}
    assert [e["wave"] for e in w.events] == [1, 2, 3]


def test_a_row_whose_wave_did_not_read_ends_nothing():
    w = walk(banked(100, 0), in_job(102, wave=R.UNKNOWN_I16, timer=R.UNKNOWN_I32), banked(104, 1))
    assert len(w.jobs) == 1
    assert w.jobs[0].ended == "file end"
    assert w.jobs[0].by_event == {"egg_delivered": W.TABLE.egg_delivered}


def test_a_dead_jobs_rows_with_no_wave_start_nothing_after_it():
    dead = next(iter(W.DEAD_MOTIONS))
    result = next(iter(S.MOTIONS_OF_RESULT))
    w = walk(
        in_job(100, timer=4000),
        in_job(102, timer=3990, motion=dead),
        in_job(104, wave=R.UNKNOWN_I16, timer=R.UNKNOWN_I32, motion=result),
        in_job(106, timer=3990, motion=result),
        in_job(108, timer=3990),
    )
    assert len(w.jobs) == 1


def test_each_wave_has_its_own_running_total():
    w = walk(banked(100, 0), banked(102, 1), banked(104, 2, wave=1), banked(106, 3, wave=1))
    points = [(p.job, p.wave, p.f, p.wave_total) for p in w.points]
    assert points[0] == (1, 1, 100, 0)
    assert (1, 2, 104, 0) in points  # it starts at nothing where its first step is
    assert (1, 1, 102, 1.0) in points
    assert points[-1][:2] == (1, 2)


def test_a_volley_lived_through_pays_as_rl_pays_it():
    w = walk(in_job(100, missile_lock=1), in_job(102, missile_lock=1), *[in_job(f) for f in range(104, 200, 2)])
    assert w.jobs[0].by_event["volley_survived"] == W.TABLE.volley_survived


def test_zr_and_the_stick_are_those_at_the_row_before():
    inputs = S.Inputs("controller.bin", np.array([1000, 2000]), np.array([True, False]), np.array([0.0, 0.9], np.float32))
    assert inputs.at(999) == (False, 0.0)
    assert inputs.at(1500) == (True, 0.0)
    assert inputs.at(2000)[0] is False and inputs.at(2000)[1] > 0.8
    # zr with an empty tank between two rows, as the row before held it
    a, b = in_job(100, ink=0.0), in_job(102, ink=0.0)
    a.t_ns, b.t_ns = 1_500_000_000, 1_700_000_000
    w = walk(a, b, inputs=inputs)
    assert "zr_no_ink" in w.jobs[0].by_event


def test_a_full_push_is_about_one_at_the_players_stick():
    assert abs(float(S.stick_push(S.STICK_REST[0] + S.STICK_FULL, S.STICK_REST[1])) - 1.0) < 1e-6


def test_an_event_finds_its_frame_or_none():
    videos = [("a.mkv", np.array([10, 12, 14]), np.array([0, 1, 2])), ("b.mkv", np.array([100, 102]), np.array([5, 6]))]
    assert S.place(videos, 12) == ("a.mkv", 1)
    assert S.place(videos, 13) == ("a.mkv", 2)
    assert S.place(videos, 101) == ("b.mkv", 6)
    assert S.place(videos, 50) == (None, None)
    assert S.place(videos, 9) == (None, None)


def state_file(path, rows):
    """A log of just enough: rows of one player and no others, by the file's own sizes."""
    layout = R.Layout(64, 78, 64, R.PLAYER_FORMAT.size, 48, 24)
    head = bytearray(64)
    head[:4] = R.MAGIC
    struct.pack_into("<I", head, 4, R.VERSION)
    struct.pack_into("<q", head, 8, 0)
    struct.pack_into("<7H", head, 16, layout.file_header, layout.row_header, layout.camera, layout.player, layout.salmonid, layout.egg, 0)
    out = bytes(head)
    for r in rows:
        size = layout.row_header + layout.camera + layout.player
        data = bytearray(size)
        R.ROW_HEAD.pack_into(data, 0, size, 0, R.FLAG_IN_JOB | R.FLAG_CAMERA, 1, 0, 0, 0, r["f"], r["f"] * 16_666_667, 0, 0, r["timer"], 0, r["wave"], 1)
        at = R.ROW_HEAD.size
        struct.pack_into("<12h", data, at, 0, r["banked"], r["banked"], *([0] * 9))
        data[at + 24] = R.SPAWNING_GROUNDS
        p = layout.row_header + layout.camera
        struct.pack_into("<BBHHH", data, p, 0, 4, 20040, 0, 0)
        struct.pack_into("<i", data, p + 104, 1000)
        struct.pack_into("<H", data, p + 124, 0x96)
        out += bytes(data)
    path.write_bytes(out)


def test_a_session_folder_gives_its_files(tmp_path):
    rows = [dict(f=f, timer=5000 - f, wave=0, banked=0 if f < 110 else 1) for f in range(100, 130)]
    state_file(tmp_path / "state.bin", rows)
    with open(tmp_path / "state.bin", "ab") as partial:
        partial.write(b"\x40\x01\x00")  # a row being written
    (tmp_path / "video-01.frames.bin").write_bytes(np.arange(100, 130, 2, dtype="<u4").tobytes())
    (tmp_path / "session.json").write_text(json.dumps({"stopped_at_unix_ms": 1, "video": {"segments": [{"file": "video-01.mkv"}]}}))
    result = S.compute(tmp_path)
    S.write(tmp_path, result)
    summary = json.loads((tmp_path / "reward.json").read_text())
    assert summary["table"] == W.TABLE_VERSION
    assert summary["rows"] == 30
    assert summary["total"] == W.TABLE.egg_delivered
    assert summary["by_event"] == {"egg_delivered": {"count": 1, "sum": W.TABLE.egg_delivered}}
    assert summary["by_wave"] == [{"job": 1, "wave": 1, "total": W.TABLE.egg_delivered}]
    assert summary["jobs"][0]["mains"] == {"1": 20040}
    assert summary["input"] == "none"
    lines = [json.loads(line) for line in (tmp_path / "reward.jsonl").read_text().splitlines()]
    assert lines == [{"event": "egg_delivered", "value": W.TABLE.egg_delivered, "f": 110, "job": 1, "wave": 1, "segment": "video-01.mkv", "frame": 5}]
    assert summary["marks"] == lines
    assert summary["curve"]["video-01.mkv"][-1][1] == W.TABLE.egg_delivered
    assert summary["segments"] == ["video-01.mkv"]
    ((wave),) = summary["waves"]
    assert (wave["job"], wave["wave"], wave["total"]) == (1, 1, W.TABLE.egg_delivered)
    assert wave["points"][0] == [100, 0, 0, 0]
    assert wave["points"][-1][1] == W.TABLE.egg_delivered
    assert not list(tmp_path.glob("*.part"))


def frame_bytes(zr=False, lx=None, ly=None, heartbeat=False):
    report = bytearray(64)
    report[0] = 0x30
    if zr:
        report[3] = 0x80
    lx = S.STICK_REST[0] if lx is None else lx
    ly = S.STICK_REST[1] if ly is None else ly
    report[6:9] = bytes((lx & 0xFF, (lx >> 8) | (ly & 0xF) << 4, ly >> 4))
    return struct.pack("<QBIHx", 5000, 0 if heartbeat else 64, 1, 0) + bytes(report)


def test_the_stream_reads_as_the_controller_file_does(tmp_path):
    stream = object.__new__(S.ControllerStream)
    stream.zr, stream.stick = False, 0.0
    frame = frame_bytes(zr=True, lx=S.STICK_REST[0] + S.STICK_FULL)
    stream.take(frame)
    assert stream.at(0)[0] is True and abs(stream.at(0)[1] - 1.0) < 1e-3
    stream.take(frame_bytes(heartbeat=True))
    assert stream.at(0)[0] is True
    stream.take(frame_bytes())
    assert stream.at(0) == (False, 0.0)
    (tmp_path / "controller.bin").write_bytes(frame)
    assert S.controller_inputs(tmp_path / "controller.bin").at(6000)[0] is True


def test_live_follows_jobs_and_writes_what_the_overlay_reads(tmp_path):
    out = tmp_path / "live.json"
    dead = next(iter(W.DEAD_MOTIONS))
    f = S.Follower(S.Inputs("none"), out)
    for r in (banked(100, 0), banked(102, 1), banked(104, 2, wave=1)):
        f.row(r)
    f.write()
    body = json.loads(out.read_text())
    assert body["phase"] == "playing"
    assert body["episode"] == 1
    assert body["wave"] == 2
    assert body["reward"] == 2 * W.TABLE.egg_delivered
    assert body["totals"]["eggs"] == 2
    assert [e["name"] for e in body["events"]] == ["egg_delivered", "egg_delivered"]
    assert body["updated_ms"] > 0
    f.wrote = 0
    f.row(in_job(106, wave=1, banked=2, motion=dead))
    f.write()
    body = json.loads(out.read_text())
    assert body["phase"] == "between"  # a job over stays on it
    assert body["reward"] == round(2 * W.TABLE.egg_delivered + W.TABLE.death, 3)
    assert f.walk.events == [] and f.walk.points == [] and f.walk.fs == []  # it keeps nothing


def test_live_never_overwrites_a_run_still_writing_the_file(tmp_path):
    out = tmp_path / "live.json"
    now = int(time.time() * 1000)
    rl = json.dumps({"run": "rl-v2", "updated_ms": now})
    out.write_text(rl)
    f = S.Follower(S.Inputs("none"), out)
    f.write()
    assert out.read_text() == rl
    # Stale: that run has stopped; and its own file, or nonsense, is no reason to stop
    out.write_text(json.dumps({"run": "rl-v2", "updated_ms": now - 60000}))
    f.wrote = 0
    f.write()
    assert json.loads(out.read_text())["run"] == "person"
    f.wrote = 0
    f.write()
    assert json.loads(out.read_text())["updated_ms"] > 0
    out.write_text("{")
    f.wrote = 0
    f.write()
    assert json.loads(out.read_text())["run"] == "person"


def test_a_controller_file_is_read_for_its_zr(tmp_path):
    report = bytearray(64)
    report[0] = 0x30
    report[3] = 0x80  # zr
    # lx 2100 + 1500, ly at rest, packed 12 bits each, then the right stick
    lx, ly = S.STICK_REST[0] + S.STICK_FULL, S.STICK_REST[1]
    report[6:9] = bytes((lx & 0xFF, (lx >> 8) | (ly & 0xF) << 4, ly >> 4))
    frame = struct.pack("<QBIHx", 5000, 64, 1, 0) + bytes(report)
    assert len(frame) == 80
    path = tmp_path / "controller.bin"
    path.write_bytes(frame)
    inputs = S.controller_inputs(path)
    assert inputs.source == "controller.bin"
    zr, stick = inputs.at(6000)
    assert zr is True and abs(stick - 1.0) < 1e-3
    assert inputs.at(4999) == (False, 0.0)
