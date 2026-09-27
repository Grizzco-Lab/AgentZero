"""The refresh pipeline's decisions, without sessions, GPU or HUD reader."""

import json
import subprocess

import numpy as np
from torchcodec.decoders import VideoDecoder

from agentzero.data.calibrate import frame_motion
from agentzero.data.controllable import hud_features
from agentzero.data.dataset import decodable_frames, open_video_file
from agentzero.data.session import load_session, make_proxy, proxy_path
from agentzero.idm.split import FrameRange, read_splits, write_splits
from agentzero.refresh import (
    HOLDOUT_SHARE,
    MAX_STEPS,
    MIN_STEPS,
    assign_sessions,
    calibrated,
    is_job,
    previous_parts,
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
