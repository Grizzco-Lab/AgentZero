"""The refresh pipeline's decisions, without sessions, GPU or HUD reader."""

import json
import subprocess

import numpy as np
from test_controller import RECORD_DTYPE, make_report
from torchcodec.decoders import VideoDecoder

from agentzero.data.calibrate import frame_motion
from agentzero.data.controllable import hud_features
from agentzero.data.dataset import decodable_frames, open_video_file
from agentzero.data.session import (
    INDEX_FILE,
    GameSettings,
    load_session,
    make_proxy,
    proxy_path,
)
from agentzero.idm.split import FrameRange, read_splits, write_splits
from agentzero.refresh import (
    HOLDOUT_SHARE,
    MAX_STEPS,
    MIN_STEPS,
    assign_sessions,
    calibrated,
    fresh_lines,
    is_bot_run,
    is_emulator,
    is_idle_controller,
    is_job,
    is_recording,
    previous_parts,
    segment_files,
    tag_practice,
    training_steps,
)


def test_assign_sessions_holds_out_a_share_and_keeps_old_choices():
    jobs = [f"s{i:02}" for i in range(8)]
    parts = assign_sessions(jobs, {})
    val = [n for n, p in parts.items() if p == "val"]
    assert len(val) == 2 and val == ["s02", "s07"]
    # Adding sessions never moves an assigned one
    more = assign_sessions([*jobs, "s08", "s09", "s10", "s11", "s12"], parts)
    assert all(more[n] == parts[n] for n in jobs)
    held = sum(p == "val" for p in more.values())
    assert abs(held / len(more) - HOLDOUT_SHARE) < 0.1
    # A hand-made assignment is respected, whatever the share
    kept = assign_sessions(jobs, {n: "val" for n in jobs[:4]})
    assert all(kept[n] == "val" for n in jobs[:4])
    assert all(kept[n] == "train" for n in jobs[4:])


def test_previous_parts_only_from_session_splits(tmp_path):
    ranges = {"train": [FrameRange("a", "v", 0, 100)], "val": [], "test": []}
    write_splits(tmp_path / "t.json", ranges, "/d", "time", 64)
    assert previous_parts(read_splits(tmp_path / "t.json")) == {}
    assert previous_parts(None) == {}
    ranges["val"] = [FrameRange("b", "v", 0, 100), FrameRange("b", "w", 0, 50)]
    write_splits(tmp_path / "s.json", ranges, "/d", "session", 64, version=3)
    data = read_splits(tmp_path / "s.json")
    assert previous_parts(data) == {"a": "train", "b": "val"}
    assert data["version"] == 3 and "updated" in data
    assert json.loads((tmp_path / "s.json").read_text())["version"] == 3


def test_training_steps_follow_the_data():
    assert training_steps(1000) == MIN_STEPS
    assert training_steps(20_000) == MIN_STEPS  # 14 minutes: v2's best step
    assert MIN_STEPS < training_steps(130_000) < MAX_STEPS  # about an hour
    assert training_steps(10_000_000) == MAX_STEPS


def test_practice_tag_from_hud_respects_hand_tags():
    waves = {"video-01.mkv": [{"wave": 1, "start_s": 3.0, "end_s": 103.0}]}
    assert is_job({"waves": waves}) and not is_job({"waves": {"video-01.mkv": []}})
    fresh = {"hud": {"waves": waves}}
    assert tag_practice(fresh) == "job"
    assert fresh["practice"] is False and fresh["practice_source"] == "hud"
    lobby = {"hud": {"waves": {"video-01.mkv": []}}}
    tag_practice(lobby)
    assert lobby["practice"] is True
    # Set by hand: kept, compared
    by_hand = {"practice": True, "hud": {"waves": waves}}
    assert "DISAGREES" in tag_practice(by_hand) and by_hand["practice"] is True
    agreed = {"practice": True, "hud": {"waves": {"video-01.mkv": []}}}
    assert "agrees" in tag_practice(agreed)
    # Set by the HUD before: follows a new scan
    again = {"practice": True, "practice_source": "hud", "hud": {"waves": waves}}
    tag_practice(again)
    assert again["practice"] is False


def test_calibrated_looks_under_manual_entries():
    from agentzero.data.calibrate import METHOD_VERSION

    assert calibrated({"method": METHOD_VERSION, "source": "session"})
    assert not calibrated({"method": METHOD_VERSION - 1, "source": "session"})
    assert not calibrated({})
    manual = {"source": "manual", "video_delay_ms": 200.0}
    assert not calibrated(manual)
    assert calibrated(manual | {"computed": {"method": METHOD_VERSION}})


def test_720p_sources_decode_at_360p_and_get_a_proxy(tmp_path, monkeypatch):
    """A larger recording is scaled to the model's size wherever it is
    decoded, and its 360p proxy stands in for it once made."""
    info = {
        "controller": {"dropped": 0, "file": "controller.bin", "frame_size": 80},
        "video": {
            "fps": 30,
            "height": 720,
            "segments": [{"file": "video-01.mkv", "start_unix_ms": 0}],
        },
    }
    session_dir = tmp_path / "2026-10-01_10-00-00"
    session_dir.mkdir()
    (session_dir / "session.json").write_text(json.dumps(info))
    (session_dir / "controller.bin").touch()
    source = session_dir / "video-01.mkv"
    subprocess.run(
        ["ffmpeg", "-v", "error", "-f", "lavfi", "-i", "testsrc=size=1280x720:rate=30"]
        + [
            "-t",
            "2",
            "-c:v",
            "libx264",
            "-g",
            "30",
            "-pix_fmt",
            "yuv420p",
            str(source),
        ],
        check=True,
    )
    monkeypatch.setattr("agentzero.data.session.PROXY_DIR", tmp_path / "proxy")

    session = load_session(session_dir)
    segment = session.segments[0]
    assert segment.video == source and segment.source == source
    assert VideoDecoder(source).metadata.height == 720
    frames = open_video_file(source, 360, 640).get_frames_in_range(0, 8).data.numpy()
    assert frames.shape == (8, 3, 360, 640)
    # The calibration's and the mask's front ends take the scaled frames
    assert hud_features(frames).shape[0] == 8
    assert frame_motion(frames.mean(1)).shape == (7, 2)

    proxy = proxy_path(session_dir.name, "video-01.mkv")
    make_proxy(source, proxy)
    assert proxy.is_file() and not list(proxy.parent.glob("*.part.mkv"))
    meta = VideoDecoder(proxy).metadata
    assert (meta.width, meta.height) == (640, 360)
    assert not any(source.parent.glob("*.part.mkv"))  # the dataset is untouched
    proxied = load_session(session_dir).segments[0]
    assert proxied.video == proxy and proxied.source == source
    assert decodable_frames(proxied) == decodable_frames(segment)
    scaled = open_video_file(proxy, 360, 640).get_frames_in_range(0, 8).data.numpy()
    assert scaled.shape == frames.shape
    assert np.abs(scaled.astype(int) - frames.astype(int)).mean() < 4


def test_is_idle_controller(tmp_path):
    """A controller holding no button in its reports lay idle while the
    player used another one; real play holds buttons most of the time."""
    path = tmp_path / "controller.bin"
    records = np.zeros(400, RECORD_DTYPE)
    records["timestamp_ms"] = 1000 + 8 * np.arange(400)
    records["packet_size"] = 64
    records["seq"] = np.arange(400)
    records["report"] = make_report()
    records["report"][:, 3:6] = 0
    records.tofile(path)
    assert is_idle_controller(tmp_path)
    records["report"][::10, 3] = 0x80  # ZR in a tenth of the reports
    records.tofile(path)
    assert not is_idle_controller(tmp_path)
    path.write_bytes(b"")
    assert is_idle_controller(tmp_path)


def write_session(root, name: str, info: dict):
    """A session folder under ``root`` with ``info`` as its ``session.json``
    and an empty ``controller.bin``."""
    path = root / name
    path.mkdir()
    (path / "session.json").write_text(json.dumps(info))
    (path / "controller.bin").touch()
    return path


def index_line(path, session: dict, bot: bool = False) -> str:
    """A line of the lab's index for the session at ``path``, its
    ``session.json`` as it is now, saying it holds ``session``."""
    stat = (path / "session.json").stat()
    line = {"name": path.name, "size": stat.st_size}
    line["modified_ms"] = stat.st_mtime_ns // 1_000_000
    return json.dumps(line | ({"bot": True} if bot else {}) | {"session": session})


def test_fresh_lines_of_the_labs_index_stand_for_their_sessions(tmp_path):
    """A session's line of the lab's index stands for its session.json while
    the file has the line's size and time: whether the studio records it
    still, whether it is a bot run, its videos and what load_session keeps;
    an index of another version, one that does not read or none, has no
    lines."""
    info = {
        "controller": {"file": "controller.bin"},
        "stopped_at_unix_ms": 5,
        "video": {
            "fps": 30,
            "segments": [{"file": "video-01.mkv", "start_unix_ms": 1}],
        },
    }
    job = write_session(tmp_path, "2026-10-01_10-00-00", info)
    bot = write_session(
        tmp_path, "bot-2026-10-02_10-00-00", info | {"bot": {"plays": []}}
    )
    new = write_session(tmp_path, "2026-10-03_10-00-00", info)
    paths = [job, bot, new]
    settings = {
        "motion_controls": True,
        "motion_sensitivity": 1.5,
        "stick_sensitivity": -0.5,
        "invert_y": False,
        "invert_x": False,
    }
    # What the lab read, unlike the file here, to tell which one is read
    told = {
        "controller": {"file": "controller.bin"},
        "game_settings": settings,
        "video": {"fps": 30, "segments": []},
    }
    index = tmp_path / INDEX_FILE
    lines = [index_line(job, told), index_line(bot, info, bot=True)]
    index.write_text("\n".join(['{"version":2}', *lines]) + "\n")
    fresh = fresh_lines(tmp_path, paths)
    assert set(fresh) == {job.name, bot.name}  # the index lacks the new one
    line = fresh[job.name]
    assert is_recording(job, line) and not is_recording(job)
    assert segment_files(job, line) == [] and segment_files(job) == ["video-01.mkv"]
    assert is_bot_run(bot, fresh[bot.name]) and is_bot_run(bot)
    assert not is_bot_run(job, line) and not is_bot_run(new)
    loaded = load_session(job, video_delay_ms=0.0, info=line.info)
    assert loaded.info == told and loaded.game_settings == GameSettings(**settings)

    # A session.json changed since: its line no longer stands for it
    (job / "session.json").write_text(json.dumps(info | {"markers": []}))
    assert set(fresh_lines(tmp_path, paths)) == {bot.name}
    # No lines from an index of version 1, one that does not read, or none
    for text in ['{"version":1}\n' + lines[1], '{"version":2}\n{"name": "2026-', ""]:
        index.write_text(text)
        assert fresh_lines(tmp_path, paths) == {}
    index.unlink()
    assert fresh_lines(tmp_path, paths) == {}


def test_a_session_of_the_software_console_is_told_by_its_input(tmp_path):
    for name, source in (("console", "frames:/run/user/1000/a.sock"), ("switch", "/dev/video0"), ("none", None)):
        folder = tmp_path / name
        folder.mkdir()
        (folder / "session.json").write_text(json.dumps({"video": {"input": source}}))
    assert is_emulator(tmp_path / "console")
    assert not is_emulator(tmp_path / "switch")
    assert not is_emulator(tmp_path / "none")
