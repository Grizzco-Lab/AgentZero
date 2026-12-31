"""The corpus tool's decisions, without network, videos or HUD reader."""

import gzip
import json
from pathlib import Path

import numpy as np
import pytest

from agentzero.corpus import (
    dives,
    eggs,
    hud,
    local,
    pipeline,
    rules,
    teams,
    transcode,
    youtube,
)
from agentzero.corpus.cli import borderline, list_urls
from agentzero.corpus.store import Corpus, rclone_remote, read_segments


def entry(title, **fields):
    return {"id": "x", "title": title, "duration_s": 3 * 3600, **fields}


def test_normalize_and_terms():
    assert rules.normalize("ＸマッチＡ") == "xマッチa"
    assert rules.normalize("すじこ") == "スジコ"
    assert rules.find_terms("スジコ乱獲", ("すじこ", "乱獲")) == ["すじこ", "乱獲"]
    # Short Latin terms start a word, longer ones match anywhere
    assert rules.find_terms("damuyaruo-", ("damu",)) == ["damu"]
    assert rules.find_terms("adamu", ("damu",)) == []
    assert rules.find_terms("yurukuadofai", ("adofai",)) == ["adofai"]


def verdict(title, **fields):
    v = rules.classify(entry(title, **fields))
    return v["status"], v["kind"]


def test_titles():
    assert verdict("ドンブラコ乱獲！【サーモンランNW】") == ("candidate", "salmon")
    assert verdict("バイトチームコンテストフル配信　＃2") == ("candidate", "salmon")
    assert verdict("深夜乱！") == ("candidate", "salmon")
    assert verdict("Big Run grind, 999 Eggsecutive") == ("candidate", "salmon")
    assert verdict("打工 传说999") == ("candidate", "salmon")
    # A channel's Salmon Run tag on a battle stream keeps it for the check
    v = rules.classify(entry("エリアxマッチ　5位から　【サーモンランNW】"))
    assert v["kind"] == "salmon" and "also battle" in v["reason"]
    assert verdict("Xマッチ修行") == ("excluded", "battle")
    assert verdict("ごはん派フェス！　2600～") == ("excluded", "battle")
    assert verdict("ゆるadofai") == ("excluded", "other")
    assert verdict("スプラ2の大会【スプラトゥーン2】") == ("excluded", "splatoon2")
    assert verdict("バチコン振り返り") == ("excluded", "watching")
    assert verdict("開幕で遊ぶ【スプラトゥーン3】") == ("candidate", "ambiguous")
    assert verdict("33333333dream") == ("candidate", "ambiguous")


def test_metadata_rules():
    assert verdict("乱獲", duration_s=94) == ("excluded", "short")
    assert verdict("乱獲", live_status="is_upcoming") == ("excluded", "live")
    # Dates before Splatoon 3 exclude only when exact
    assert verdict("乱獲", date="2021-05-01") == ("excluded", "splatoon2")
    assert verdict("乱獲", date="2021-05-01", date_approx=True)[0] == "candidate"
    # The description counts only when the title names nothing, and weaker
    v = rules.classify(entry("a", description="#サーモンラン", tags=["splatoon3"]))
    assert (v["status"], v["kind"]) == ("candidate", "ambiguous")
    assert v["reason"].startswith("description")
    assert verdict("a", description="Xマッチ配信") == ("excluded", "battle")
    assert verdict("乱獲", description="Xマッチ配信") == ("candidate", "salmon")


def test_channel_tabs_and_failures():
    assert youtube.channel_tabs("https://www.youtube.com/@AzuJETMAN/") == [
        "https://www.youtube.com/@AzuJETMAN/streams",
        "https://www.youtube.com/@AzuJETMAN/videos",
    ]
    tab = "https://www.youtube.com/@AzuJETMAN/streams"
    assert youtube.channel_tabs(tab) == [tab]
    playlist = "https://www.youtube.com/playlist?list=PL123"
    assert youtube.channel_tabs(playlist) == [playlist]
    members = (
        "ERROR: [youtube] x: Join this channel to get access to members-only content"
    )
    assert isinstance(youtube.failure(members), youtube.Unavailable)
    private = "WARNING: a\nERROR: [youtube] x: Private video. Sign in if you've been granted access"
    assert youtube.unavailable_reason(private).startswith("[youtube] x: Private video")
    bot = "ERROR: [youtube] x: Sign in to confirm you're not a bot"
    assert isinstance(youtube.failure(bot), youtube.Transient)


def test_metadata_fields():
    info = {
        "title": "t", "duration": 100, "upload_date": "20251010",
        "live_status": "was_live", "description": "d" * 10_000, "tags": ["a"],
        "channel": "Azu", "channel_id": "UC1", "height": 1080, "fps": 60,
    }  # fmt: skip
    fields = youtube.metadata(info)
    assert fields["date"] == "2025-10-10" and fields["date_approx"] is False
    assert len(fields["description"]) == youtube.DESCRIPTION_CHARS
    assert fields["channel_id"] == "UC1" and fields["source_fps"] == 60


def test_m3u8_and_formats():
    text = """#EXTM3U
#EXT-X-MAP:URI="init.mp4"
#EXTINF:3.0,
https://a/seg0
#EXTINF:7.0,
seg1
#EXTINF:5.0,
seg2
#EXT-X-ENDLIST
"""
    segments, init = youtube.parse_m3u8(text, "https://host/path/list.m3u8")
    assert init == "https://host/path/init.mp4"
    assert [(s.start_s, s.duration_s) for s in segments] == [(0, 3), (3, 7), (10, 5)]
    assert segments[1].url == "https://host/path/seg1"
    assert youtube.segment_at(segments, 2.9).url == "https://a/seg0"
    assert youtube.segment_at(segments, 3.0).url.endswith("seg1")
    assert youtube.segment_at(segments, 99).url.endswith("seg2")
    formats = [
        {"format_id": "134", "height": 360, "vcodec": "avc1", "protocol": "https"},
        {
            "format_id": "605",
            "height": 360,
            "vcodec": "vp09",
            "protocol": "m3u8_native",
        },
        {
            "format_id": "230",
            "height": 360,
            "vcodec": "avc1",
            "protocol": "m3u8_native",
        },
        {
            "format_id": "231",
            "height": 480,
            "vcodec": "avc1",
            "protocol": "m3u8_native",
        },
        {"format_id": "140", "height": None, "vcodec": "none", "protocol": "https"},
    ]
    assert youtube.check_format({"formats": formats})["format_id"] == "230"
    assert youtube.check_format({"formats": formats[:1]})["format_id"] == "134"
    assert youtube.check_format({"formats": formats[3:]}) is None


def reading(t, timer, wave=None, eggs=None):
    return {"t": t, "timer": timer, "wave": wave, "eggs": eggs}


def test_salmon_points():
    running = [reading(0, 81, 3, [3, 35]), reading(1, 80), reading(2, None)]
    assert hud.salmon_point(running)
    about_to_start = [reading(0, 100, 2), reading(1, 100, 2)]
    assert hud.salmon_point(about_to_start)
    just_ended = [reading(0, 0, 2, [102, 31]), reading(1, 0, None, [102, 31])]
    assert hud.salmon_point(just_ended)
    # A misread digit that stays, and a battle count: no wave, no eggs
    assert not hud.salmon_point([reading(0, 9), reading(1, 9), reading(2, 8)])
    assert not hud.salmon_point([reading(0, 100), reading(1, 100)])
    # The wave number alone is not a countdown; nor are values that climb
    assert not hud.salmon_point([reading(0, 50, 1)])
    assert not hud.salmon_point([reading(0, 50, 1), reading(1, 51, 1)])
    assert not hud.salmon_point([reading(0, 50, 1), reading(5, 30, 1)])


def wave(number, start, end, extra=False, timer=100.0):
    return {
        "wave": number,
        "start_video_s": start,
        "end_video_s": end,
        "timer_at_start": timer,
        "extra": extra,
    }


def test_misread_waves_are_left_out():
    # The results screen's countdown to the next job, counted on as wave 4
    waves = [wave(1, 30, 130), wave(2, 150, 250), wave(3, 270, 370)]
    misread = {**wave(4, 430, 435, extra=True, timer=19.5), "wave_read": False}
    jobs = hud.jobs([*waves, misread])
    assert [w["wave"] for w in jobs[0]["waves"]] == [1, 2, 3]
    assert jobs[0]["end_s"] == 370 + hud.JOB_AFTER_S
    # A read wave first seen mid-countdown (the video starts there) stays
    late = {**wave(2, 0, 60, timer=60.0), "wave_read": True}
    assert hud.jobs([late])[0]["waves"][0]["wave"] == 2


def test_jobs():
    waves = [
        wave(1, 30, 130), wave(2, 150, 250), wave(3, 270, 370),
        wave(4, 390, 450, extra=True, timer=100.0),
        wave(1, 600, 700), wave(2, 720, 760),  # wiped in wave 2
        wave(2, 1000, 1100), wave(3, 1250, 1350),  # a wave 1 unseen; too far apart
    ]  # fmt: skip
    jobs = hud.jobs(waves, duration_s=1352)
    assert [[w["wave"] for w in j["waves"]] for j in jobs] == [
        [1, 2, 3, 4],
        [1, 2],
        [2],
        [3],
    ]
    assert jobs[0]["start_s"] == 30 - hud.JOB_BEFORE_S
    assert jobs[0]["end_s"] == 450 + hud.JOB_AFTER_S
    assert jobs[0]["waves"][3]["extra"] and not jobs[0]["waves"][3]["to_zero"]
    assert jobs[1]["waves"][0]["to_zero"] and not jobs[1]["waves"][1]["to_zero"]
    assert jobs[-1]["end_s"] == 1352


def counted(number, start, end, extra=False):
    return {**wave(number, start, end, extra=extra), "wave_read": False}


def numbers(jobs):
    return [[w["wave"] for w in j["waves"]] for j in jobs]


def test_jobs_by_their_pauses():
    # A stream overlay over the label: only wave 3 is read, and the wave
    # table counts on across jobs (4, 5, then 3 again 80 s after)
    waves = [
        counted(4, 0, 100), counted(5, 120, 220), wave(3, 240, 340),
        counted(4, 420, 520), counted(5, 540, 640), wave(3, 660, 760),
    ]  # fmt: skip
    assert numbers(hud.jobs(waves)) == [[1, 2, 3], [1, 2, 3]]
    # The overlay leaves wave 2's digit looking like a 1: a wave 1 does not
    # come 20 s after another
    waves = [counted(4, 0, 100), wave(1, 120, 220), wave(3, 240, 340)]
    assert numbers(hud.jobs(waves)) == [[1, 2, 3]]
    # Eggstra Work in a table read before the digits 4 and 5 were learned:
    # the fourth wave unread, the fifth read as a 3; read since, all five
    eggstra = [wave(1, 0, 100), wave(2, 120, 220), wave(3, 240, 340)]
    old = eggstra + [counted(4, 360, 460), wave(3, 480, 580)]
    assert numbers(hud.jobs(old)) == [[1, 2, 3, 4, 5]]
    new = eggstra + [wave(4, 360, 460), wave(5, 480, 580)]
    assert numbers(hud.jobs(new)) == [[1, 2, 3, 4, 5]]
    # Nothing follows the King Salmonid's wave, however soon
    king = eggstra + [wave(4, 360, 366, extra=True), wave(1, 395, 495)]
    assert numbers(hud.jobs(king)) == [[1, 2, 3, 4], [1]]
    # The stream skipped a second, and the wave table ended wave 1 30 s
    # early: the HUD seen through the pause keeps wave 2 in its job
    early = [wave(1, 0, 70), wave(2, 120, 220)]
    assert numbers(hud.jobs(early)) == [[1], [2]]
    seen = [[0.0, 71.0], [75.0, 102.0], [111.0, 221.0]]
    assert numbers(hud.jobs(early, seen=seen)) == [[1, 2]]
    # A cut in the stream: wave 2 goes on 5 s further in; a reel of jobs
    # cut together goes from a wave 3 to another job's wave 2
    cut = [wave(1, 0, 100), wave(2, 120, 150), wave(2, 151, 216, timer=65.0)]
    cut += [wave(3, 236, 336), wave(2, 360, 460)]
    assert numbers(hud.jobs(cut)) == [[1, 2, 2, 3], [2]]


def test_sightings_grow_jobs(tmp_path):
    track = tmp_path / "t.jsonl"
    rows = []
    for t in range(400):
        seen = 20 <= t <= 240 or 300 <= t <= 330  # a job, then another's pre-wave
        hud_ = {"wave": 1, "eggs": None, "timer_s": 50} if seen else None
        rows.append(json.dumps({"t": float(t), "hud": hud_}))
    rows[100] = json.dumps(
        {"t": 100.0, "hud": {"wave": None, "eggs": None, "timer_s": 9}}
    )
    track.write_text("\n".join(rows))
    seen = hud.sightings(track, 1.0)
    assert seen == [[20.0, 99.0], [101.0, 240.0], [300.0, 330.0]]
    # The cut keeps the track gzipped
    packed = tmp_path / "t.jsonl.gz"
    packed.write_bytes(gzip.compress(track.read_bytes()))
    assert hud.sightings(packed, 1.0) == seen
    assert hud.track_readings(packed)[100] == reading(100.0, 9)
    # Wave 2 was lost to a wipe right after its pre-countdown: the job grows
    # over its sightings (the pause and the start of wave 3), not into the
    # next job, whose pre-wave sightings start it earlier
    waves = [wave(1, 30, 130), wave(2, 150, 210), wave(1, 335, 400)]
    jobs = hud.jobs(waves, duration_s=450, seen=seen)
    assert (jobs[0]["start_s"], jobs[0]["end_s"]) == (15.0, 248.0)
    assert jobs[1]["start_s"] == 295.0
    # Without sightings, the waves alone
    assert hud.jobs(waves, duration_s=450)[0]["end_s"] == 218.0


def test_sample_points_and_codes():
    points = pipeline.sample_points(4 * 3600)
    assert len(points) == 12 and points[0] == 600 and points[-1] == 13800
    assert len(pipeline.sample_points(400)) == pipeline.CHECK_MIN_POINTS
    assert len(pipeline.sample_points(12 * 3600)) == pipeline.CHECK_MAX_POINTS
    readings = [
        reading(0, 81, 3), reading(1, 80, 3), reading(2, 79),  # point 0
        reading(3, None), reading(4, None),  # point 1
        reading(5, 9), reading(6, 9),  # point 3 (point 2 was not fetched)
    ]  # fmt: skip
    codes, waves = pipeline.point_codes(readings, [3, 2, -1, 2])
    assert (codes, waves) == ("S.xh", [3])
    result = pipeline.check_result(codes, [1, 2, 3, 4], 3 * 3600)
    assert result["status"] == "kept" and result["salmon_points"] == 1
    assert result["share"] == 0.333 and result["salmon_h"] == 1.0
    assert pipeline.check_result("..h", [1, 2, 3], 3600)["status"] == "dropped"
    assert pipeline.check_result("xx", [1, 2], 3600)["status"] == "failed"


def test_orders():
    def e(vid, kind="salmon", check=None, download=None, date="2025-01-01"):
        out = {"id": vid, "date": date, "filter": {"status": "candidate", "kind": kind}}
        if check:
            out["check"] = check
        if download:
            out["download"] = download
        return out

    kept = {"status": "kept", "share": 0.9, "method": pipeline.CHECK_METHOD}
    entries = [
        e("old", check={**kept}, date="2024-01-01"),
        e("new", check={**kept}, date="2026-01-01"),
        e("less", check={**kept, "share": 0.5}, date="2026-06-01"),
        e("done", check=kept, download={"status": "done"}),
        e("tired", check=kept, download={"status": "failed", "attempts": 3}),
        e("again", check={**kept, "share": 0.2}, download={"status": "downloading", "attempts": 1}),
        e("retry", check={**kept, "share": 0.3}, download={"status": "failed", "attempts": 2}),
        e("dropped", check={"status": "dropped", "method": pipeline.CHECK_METHOD}),
    ]  # fmt: skip
    order = [x["id"] for x in pipeline.download_order(entries)]
    assert order == ["retry", "again", "new", "old", "less"]
    unchecked = [
        e("a", "ambiguous", date="2026-01-01"),
        e("b"),
        e("c", date="2026-02-01"),
    ]
    stale = e("d", check={"status": "kept", "method": 0})
    order = [x["id"] for x in pipeline.check_order([*unchecked, stale, *entries])]
    assert order == ["c", "b", "d", "a"]


def test_manifest_and_segments(tmp_path):
    corpus = Corpus(tmp_path / "corpus", tmp_path / "staging")
    corpus.make_dirs()
    corpus.update(new=[{"id": "a", "title": "one"}, {"id": "b", "title": "two"}])
    corpus.update({"a": {"title": "uno"}}, new=[{"id": "b", "x": 1}, {"id": "c"}])
    assert [(e["id"], e.get("title")) for e in corpus.entries()] == [
        ("a", "uno"),
        ("b", "two"),
        ("c", None),
    ]
    job = {"start_s": 10.0, "end_s": 400.0, "waves": [{"wave": 1}]}
    corpus.update(
        {
            "a": {
                "download": {"status": "done", "file": "ch/a.mp4", "fps": 60.0},
                "cut": {"jobs": [job, job], "salmon_s": 780.0},
            },
            "b": {"cut": {"jobs": [job]}},  # not in the corpus: no lines
        }
    )
    assert corpus.write_segments() == 2
    lines = [json.loads(line) for line in corpus.segments_path.read_text().splitlines()]
    assert [(line["video"], line["job"], line["fps"]) for line in lines] == [
        ("ch/a.mp4", 0, 60.0),
        ("ch/a.mp4", 1, 60.0),
    ]
    assert pipeline.salmon_hours(corpus.by_id()["a"]) == 780 / 3600
    source = tmp_path / "source.bin"
    source.write_bytes(b"12345")
    target = corpus.root / "ch" / "a.bin"
    corpus.publish(source, target)
    assert target.read_bytes() == b"12345"
    assert not list(target.parent.glob(".*"))


def test_channels_and_list_urls(tmp_path):
    corpus = Corpus(tmp_path / "corpus", tmp_path / "staging")
    corpus.make_dirs()
    corpus.update(new=[{"id": "a", "source": "https://www.youtube.com/@A/streams"}])
    # Without channels.toml: the sources listed before
    assert list_urls(corpus, []) == ["https://www.youtube.com/@A/streams"]
    corpus.channels_path.write_text(
        '[[channel]]\nname = "A"\nurl = "https://www.youtube.com/@A"\n\n'
        '[[channel]]\nname = "B"\nurl = "https://www.youtube.com/@B/videos"\n'
        'state = "queued"\n'
    )
    assert [c["state"] for c in corpus.channels()] == ["active", "queued"]
    assert list_urls(corpus, []) == ["https://www.youtube.com/@A"]
    assert list_urls(corpus, ["B", "https://x"]) == [
        "https://www.youtube.com/@B/videos",
        "https://x",
    ]
    with pytest.raises(SystemExit):
        list_urls(corpus, ["C"])


def fake_ytdlp(tmp_path, body: str) -> str:
    script = tmp_path / "yt-dlp"
    script.write_text("#!/bin/sh\n" + body)
    script.chmod(0o755)
    return str(script)


def test_browser_user_agent(tmp_path):
    env = tmp_path / "env"
    env.write_text("# c\nexport DISCORD_USER_AGENT='Mozilla/5.0 D'\nX=1\n")
    assert youtube.browser_user_agent({}, env) == "Mozilla/5.0 D"
    given = {"BROWSER_USER_AGENT": " Mozilla/5.0 B "}
    assert youtube.browser_user_agent(given, env) == "Mozilla/5.0 B"
    env.write_text("X=1\n")
    with pytest.raises(RuntimeError, match="BROWSER_USER_AGENT"):
        youtube.browser_user_agent({}, env)


def test_ytdlp_sends_the_browser_user_agent(tmp_path, monkeypatch):
    monkeypatch.setenv("BROWSER_USER_AGENT", "Mozilla/5.0 (test)")
    echo = 'printf "%s\\n" "$@"\n'
    monkeypatch.setattr(youtube, "YT_DLP", fake_ytdlp(tmp_path, echo))
    args = youtube.run(["-J", "u"], timeout=10).stdout.splitlines()
    assert args[:2] == ["--user-agent", "Mozilla/5.0 (test)"]


def test_download_output(tmp_path, monkeypatch):
    monkeypatch.setenv("BROWSER_USER_AGENT", "Mozilla/5.0 (test)")
    # Progress and --print both on stdout, errors after a carriage return
    ok = r"""printf '[download]  10.0%% of 1.00GiB at 5.00MiB/s ETA 03:00\n'
printf '[download] Got error: 19378 bytes read, 10084871 more expected. Retrying (1/300)...\n'
printf '{"filepath": "%s/v.mp4", "format_id": "298+140", "height": 720}\n' "$PWD"
"""
    monkeypatch.setattr(youtube, "YT_DLP", fake_ytdlp(tmp_path, ok))
    lines = []
    out = youtube.download("u", tmp_path, "v", report=lines.append, every_s=0)
    assert out["format_id"] == "298+140" and out["height"] == 720
    assert lines[0].startswith("[download]  10.0%") and "Got error" in lines[1]
    fail = r"""printf 'ERROR: \r[download] Got error: 287505 bytes read. Giving up after 300 retries\n'
exit 1
"""
    monkeypatch.setattr(youtube, "YT_DLP", fake_ytdlp(tmp_path, fail))
    with pytest.raises(youtube.Transient, match="Giving up after 300 retries"):
        youtube.download("u", tmp_path, "v", report=lines.append)
    gone = "printf 'ERROR: [youtube] v: Private video. Sign in\\n'; exit 1\n"
    monkeypatch.setattr(youtube, "YT_DLP", fake_ytdlp(tmp_path, gone))
    with pytest.raises(youtube.Unavailable):
        youtube.download("u", tmp_path, "v", report=lines.append)


def test_partial_files_and_memory(tmp_path):
    corpus = Corpus(tmp_path / "corpus", tmp_path / "staging")
    corpus.make_dirs()
    (corpus.staging / "30fps").mkdir()
    for name in ("x.f298.mp4.part", "x.f140.m4a", "y.mp4", "30fps/x.mp4"):
        (corpus.staging / name).write_bytes(b"1")
    pipeline.remove_partial(corpus, "x")
    assert sorted(p.name for p in corpus.staging.rglob("*.*")) == ["y.mp4"]
    assert pipeline.available_gb() > 0


def test_rclone_remote():
    mounts = (
        "/dev/sda2 /home btrfs rw 0 0\n"
        "dropbox:SalmonRun /home/u/Dropbox\\040Remote/SalmonRun fuse.rclone rw 0 0\n"
    )
    path = "/home/u/Dropbox Remote/SalmonRun/TopPlayers/ch/a.mp4"
    assert rclone_remote(path, mounts) == "dropbox:SalmonRun/TopPlayers/ch/a.mp4"
    assert (
        rclone_remote("/home/u/Dropbox Remote/SalmonRun", mounts) == "dropbox:SalmonRun"
    )
    assert rclone_remote("/home/u/other", mounts) is None


def test_transcode_decisions(tmp_path):
    assert transcode.needed({"fps": 60.0}) and not transcode.needed({"fps": 30.0})
    assert not transcode.needed({"fps": 29.97}) and not transcode.needed({})
    # The studio records while a session has no stop time: libx264 then
    dataset = tmp_path / "Dataset"
    for name, stopped in (("a", 1), ("b", None)):
        (dataset / name).mkdir(parents=True)
        info = {"stopped_at_unix_ms": stopped}
        (dataset / name / "session.json").write_text(json.dumps(info))
    assert transcode.recording_in_progress(dataset) == "b"
    assert transcode.choose_encoder(dataset) == ("x264", "the studio is recording b")
    (dataset / "b" / "session.json").write_text('{"stopped_at_unix_ms": 2}')
    assert transcode.recording_in_progress(dataset) is None
    nvenc = transcode.command(Path("a.mp4"), Path("b.mp4"), "nvenc")
    assert nvenc[0] == "ffmpeg" and "h264_nvenc" in nvenc and "fps=30" in nvenc
    x264 = transcode.command(Path("a.mp4"), Path("b.mp4"), "x264")
    assert x264[:3] == ["nice", "-n", "19"] and "libx264" in x264
    assert x264.count("-threads") == 2  # decoding and encoding
    source = {"start_s": 0.0, "duration_s": 600.0, "frames": 36000}
    transcode.check_timing(
        source, {"start_s": 0.0, "duration_s": 600.2, "frames": 18006}
    )
    with pytest.raises(RuntimeError, match="starts at 0.500"):
        transcode.check_timing(
            source, {"start_s": 0.5, "duration_s": 600.0, "frames": 18000}
        )
    with pytest.raises(RuntimeError, match="lasts"):
        transcode.check_timing(
            source, {"start_s": 0.0, "duration_s": 590.0, "frames": 17700}
        )
    with pytest.raises(RuntimeError, match="36000 frames"):
        transcode.check_timing(
            source, {"start_s": 0.0, "duration_s": 600.0, "frames": 36000}
        )


def test_hud_moments(monkeypatch):
    waves = [
        wave(1, 30, 130), wave(2, 150, 250), wave(3, 270, 280),  # lost at once
        wave(1, 600, 700), wave(2, 720, 820), wave(3, 840, 940),
    ]  # fmt: skip
    assert transcode.hud_times(waves) == [40.5, 160.5, 730.5, 850.5]
    assert transcode.hud_times(waves[:2]) == [40.5, 160.5]
    before = {40.5: (1, 90), 160.5: (2, 90), 730.5: (None, 90), 850.5: (None, None)}
    after = {40.5: (1, 90), 160.5: (2, 89), 730.5: (2, 90), 850.5: (3, 90)}
    both, differ = transcode.compare_hud(before, after)
    assert both == 3 and differ == ["160.5 s: 90 before, 89 after"]
    printed = (
        "1280x720, game picture Region { x: 0, y: 0, w: 1280, h: 720 }\n"
        "    5.50: Some(Hud { wave: None, timer_s: Some(91), eggs: Some((3, 30)), "
        "confidence: 0.96 }) | timer [16x30@75,67 8x29@100,68]\n"
        "   12.00: None\n"
        "  125.50: Some(Hud { wave: Some(3), timer_s: Some(92), eggs: None, "
        "confidence: 0.94 })\n"
    )
    monkeypatch.setattr(hud, "run_reader", lambda args, binary, started: printed)
    assert hud.read_at(Path("v.mp4"), [5.5, 12, 125.5]) == {
        5.5: (None, 91),
        12.0: (None, None),
        125.5: (3, 92),
    }


def test_convert_order():
    def e(vid, fps, status="done", hours=1.0, **fields):
        download = {"status": status, "fps": fps, "duration_s": hours * 3600}
        return {"id": vid, "download": download, **fields}

    entries = [
        e("long", 60.0, hours=5), e("done", 30.0), e("short", 60.0, hours=0.5),
        e("staged", 60.0, status="downloaded"),
        e("tired", 60.0, transcode={"status": "failed", "attempts": 3}),
        e("again", 60.0, transcode={"status": "failed", "attempts": 1}),
    ]  # fmt: skip
    order = [x["id"] for x in pipeline.convert_order(entries)]
    assert order == ["short", "again", "long"]


def countdown(start, end, eggs=(0, 30), wave_=None, egg_every=None):
    """Readings of a wave's countdown from ``start`` (timer 100) to ``end``,
    the egg counter rising by one every ``egg_every`` seconds."""
    rows = []
    for t in range(int(start), int(end) + 1):
        done = eggs[0] if egg_every is None else (t - int(start)) // egg_every
        rows.append(reading(float(t), 100 - (t - int(start)), wave_, [done, eggs[1]]))
    return rows


def job_of(*waves_):
    return {
        "start_s": waves_[0][1] - 5,
        "end_s": waves_[-1][2] + 8,
        "waves": [
            {"wave": w, "start_s": a, "end_s": b, "extra": x, "to_zero": b - a >= 98.5}
            for w, a, b, x in waves_
        ],
    }


def test_dives():
    # Wave 1 thrown 6 s into its countdown, 0/30: then the results, no timer
    rows = countdown(100, 106) + [reading(float(t), None) for t in range(107, 140)]
    job = job_of((1, 100.0, 106.5, False))
    end = dives.ending(job, [], rows, 1000)
    assert end == {
        "kind": "wipe", "wave": 1, "after_s": 6.5, "at_s": 106.5,
        "eggs": 0, "quota": 30, "quota_was": None,
    }  # fmt: skip
    (marked,) = dives.mark([job], [], rows, 1000)
    assert marked["dive"] and marked["dive_score"] == 1.0
    assert marked["dive_reason"] == "wave 1 lost 6 s into its countdown with 0/30 eggs"
    assert marked["dive_at_s"] == job["start_s"]
    # Wave 1 fought for 50 s, 25/30 on the counter: kept
    rows = countdown(100, 150, egg_every=2)
    job = job_of((1, 100.0, 150.0, False))
    (marked,) = dives.mark([job], [], rows, 1000)
    assert marked["ending"]["kind"] == "wipe" and marked["ending"]["eggs"] == 25
    assert not marked["dive"] and marked["dive_score"] == 0.0
    # Wave 2 thrown 20 s in after a strong wave 1: the throw starts after it
    rows = countdown(0, 100, egg_every=1) + countdown(120, 140)
    job = job_of((1, 0.0, 100.0, False), (2, 120.0, 140.5, False))
    (marked,) = dives.mark([job], [], rows, 1000)
    assert marked["dive"] and marked["dive_at_s"] == 100.0
    # A cut in the stream: the countdown goes on at once, from elsewhere
    rows = countdown(100, 123) + [reading(125.0 + k, 36 - k) for k in range(10)]
    job = job_of((2, 100.0, 123.5, False))
    assert dives.ending(job, [], rows, 1000)["kind"] == "lost"
    assert not dives.mark([job], [], rows, 1000)[0]["dive"]
    # The video ends mid-wave; a wave first seen mid-countdown counts from 100
    job = job_of((1, 990.0, 995.0, False))
    assert dives.ending(job, [], countdown(990, 995), 1000)["kind"] == "cut"
    table = [{"start_video_s": 100.0, "timer_at_start": 60.0}]
    rows = countdown(100, 110)
    job = job_of((1, 100.0, 110.0, False))
    assert dives.ending(job, table, rows, 1000)["after_s"] == 50.0
    # The countdown ran out: short of the quota by far is a dive, close is not
    job = job_of((1, 0.0, 100.0, False))
    idle = dives.mark([job], [], countdown(0, 100, eggs=(5, 30)), 1000)[0]
    assert idle["ending"]["kind"] == "quota" and idle["dive"]
    assert idle["dive_reason"] == "wave 1 ran out of time with 5/30 eggs"
    close = dives.mark([job], [], countdown(0, 100, eggs=(25, 30)), 1000)[0]
    assert close["ending"]["kind"] == "quota" and not close["dive"]
    # Cleared: wave 3 to 0 with the quota met, or the King Salmonid's wave
    job = job_of(
        (1, 0.0, 100.0, False), (2, 120.0, 220.0, False), (3, 240.0, 340.0, False)
    )
    rows = countdown(240, 340, eggs=(40, 30))
    assert dives.mark([job], [], rows, 1000)[0]["dive_reason"] == "cleared"
    job["waves"].append(
        {"wave": 4, "start_s": 360.0, "end_s": 365.0, "extra": True, "to_zero": False}
    )
    assert dives.ending(job, [], [], 1000)["kind"] == "clear"


def test_ran_out_with_its_last_seconds_unseen():
    """Fourteen waves of the corpus whose HUD was hidden from 6 to 9 s before
    0 on (``ran_out_unseen.json``: the readings from then on as runs ``[t, how
    many, timer, eggs, wave]``, one a second). The 0 stood there afterwards:
    they were cleared, none was wiped; seven crews were lost in the pause
    after, the next wave's waiting count on the HUD."""
    path = Path(__file__).with_name("ran_out_unseen.json")
    waves = json.loads(path.read_text())
    assert len(waves) == 14
    for w in waves:
        rows = [
            reading(t + k, timer, wave, eggs_)
            for t, n, timer, eggs_, wave in w["readings"]
            for k in range(n)
        ]
        start, end = w["start_s"], w["end_s"]
        job = job_of((w["number"], start, end, False))
        table = [{"start_video_s": start, "timer_at_start": w["timer_at_start"]}]
        got = dives.ending(job, table, rows, 100000)
        if w["lost_next"]:
            assert (got["kind"], got["wave"]) == ("wipe", w["number"] + 1), w["wave"]
        else:
            assert (got["kind"], got["wave"]) == ("clear", w["number"]), w["wave"]
            assert got["eggs"] > got["quota"]
        # The same waves with the HUD gone for good were wiped
        gone = [r for r in rows if r["t"] <= end]
        got = dives.ending(job, table, gone, 100000)
        assert (got["kind"], got["wave"]) == ("wipe", w["number"])
    # Thrown 5 s in; the 0 of something else shows when its time would be up
    rows = countdown(100, 105) + [reading(200.0 + k, 0, 3, [0, 30]) for k in range(5)]
    job = job_of((3, 100.0, 105.5, False))
    assert dives.ending(job, [], rows, 1000)["kind"] == "wipe"


def test_egg_misreads():
    # The count rises to 90; a stray stroke reads 183, the clear's sparkles
    # 9 (for the last, 90) and the quota 23 once: the count read last is 89
    rows = [reading(float(t), 20 - t, 2, [70 + t, 32]) for t in range(21)]
    rows[5]["eggs"] = [183, 32]
    rows[20]["eggs"] = [9, 32]
    rows[19]["eggs"] = [89, 23]
    assert dives._eggs(rows, 0, 20) == {"eggs": 89, "quota": 32, "quota_was": None}


def test_ending_counts_the_last_eggs():
    # A clear: 36/30 when the timer reaches 0 at 340, and three more eggs
    # land in the next seconds, which the counter shows until the clear
    rows = countdown(240, 340, eggs=(36, 30))
    rows += [reading(341.0 + k, 0, 3, [min(39, 37 + k), 30]) for k in range(6)]
    job = job_of(
        (1, 0.0, 100.0, False), (2, 120.0, 220.0, False), (3, 240.0, 340.0, False)
    )
    end = dives.ending(job, [], rows, 1000)
    assert (end["kind"], end["eggs"], end["quota"]) == ("clear", 39, 30)
    # A count of 100 or more read with an 8 for its 0 (101 as 181)
    rows = countdown(240, 330, eggs=(97, 30))
    rows += [reading(331.0 + k, max(0, 9 - k), 3, [181, 30]) for k in range(15)]
    assert dives.ending(job, [], rows, 1000)["eggs"] == 101


def test_player_left():
    # A teammate left 28 s in (the quota falls from 30 to 22) and the three
    # were wiped at 34 s with 2 eggs: no dive, though no egg came for long
    rows = countdown(100, 128) + [
        reading(129.0 + k, 71 - k, 4, [2 * (k // 3), 22]) for k in range(6)
    ]
    job = job_of((4, 100.0, 134.5, False))
    (marked,) = dives.mark([job], [], rows, 1000)
    assert marked["ending"]["quota_was"] == 30 and marked["ending"]["eggs"] == 2
    assert not marked["dive"] and 0 < marked["dive_score"] < dives.DIVE_SCORE
    assert marked["dive_reason"].endswith("after a player left (quota 30 to 22)")


def test_dives_between_waves():
    # Wave 1 ran out with 81/30; wave 2 waits at 100 with 0/32, then the
    # failure banner and the results (whose count from 20 shows in the corner)
    cleared = countdown(0, 100, eggs=(81, 30))
    waiting = [reading(float(t), 100, 2, [0, 32]) for t in range(110, 121)]
    results = [reading(float(t), 20 - (t - 140)) for t in range(140, 150)]
    job = job_of((1, 0.0, 100.0, False))
    (marked,) = dives.mark([job], [], cleared + waiting + results, 1000)
    assert marked["ending"] == {
        "kind": "wipe", "wave": 2, "after_s": 0.0, "at_s": 120.0,
        "eggs": 0, "quota": 32, "quota_was": None,
    }  # fmt: skip
    assert marked["dive"] and marked["dive_at_s"] == 100.0
    assert marked["dive_reason"] == "wave 2 lost before its countdown began (0/32 eggs)"
    # Its countdown starts, 99 to 97, and stops: too short for the wave table
    begun = [reading(121.0 + k, 99 - k, 2, [0, 32]) for k in range(3)]
    (marked,) = dives.mark([job], [], cleared + waiting + begun, 1000)
    assert marked["ending"]["after_s"] == 3.0 and marked["ending"]["at_s"] == 123.0
    assert marked["dive"]
    # A countdown that goes on is a wave the table split off (not a loss);
    # the King Salmonid's wave shows no egg counter
    going = [reading(121.0 + k, 99 - k, 3, [0, 35]) for k in range(20)]
    assert dives.ending(job, [], cleared + waiting + going, 1000)["kind"] == "cut"
    king = [reading(float(t), 100, None, None) for t in range(110, 121)]
    job3 = job_of((3, 0.0, 100.0, False))
    assert dives.ending(job3, [], cleared + king, 1000)["kind"] == "clear"


def test_segments_carry_dives(tmp_path):
    corpus = Corpus(tmp_path / "corpus", tmp_path / "staging")
    corpus.make_dirs()
    played = {"start_s": 0.0, "end_s": 400.0, "waves": [], "dive": False}
    thrown = {"start_s": 500.0, "end_s": 540.0, "waves": [], "dive": True}
    thrown |= {"dive_score": 1.0, "dive_reason": "r", "dive_at_s": 500.0}
    download = {"status": "done", "file": "ch/a.mp4", "fps": 30.0}
    corpus.update(
        new=[{"id": "a", "download": download, "cut": {"jobs": [played, thrown]}}]
    )
    assert corpus.write_segments() == 2
    assert [j["job"] for j in read_segments(corpus.segments_path)] == [0]
    both = read_segments(corpus.segments_path, dives=True)
    assert [j["dive"] for j in both] == [False, True] and both[1]["dive_at_s"] == 500.0


def test_borderline_first():
    def lost(score, after):
        return {"dive_score": score, "ending": {"after_s": after}}

    jobs = [lost(1.0, 6), lost(0.0, 50), lost(1.0, 24), lost(0.44, 100), lost(1.0, 62)]
    jobs.append(lost(0.19, 35))
    # A loss within seconds is settled; the others nearest the line first
    order = [(j["dive_score"], j["ending"]["after_s"]) for j in borderline(jobs)]
    assert order == [(0.44, 100), (0.19, 35), (1.0, 62), (1.0, 24), (0.0, 50)]


def test_egg_count_variants():
    assert eggs.variants(99) == [99]
    assert eggs.variants(184) == [104, 184]
    assert eggs.variants(108) == [108, 100]
    assert eggs.variants(188) == [108, 188, 100, 180]
    assert eggs.variants(118) == [118, 110]


def test_egg_counter_fit():
    """A count rising from 90 to 109 against a quota of 30, read with the
    reader's faults: unread samples, a lone misread, three-digit counts'
    0 read as 8 to the end, the quota losing its 0 in the last seconds."""
    times = [k / 10 for k in range(200)]
    truth = [90 + k // 10 for k in range(200)]
    readings = []
    for k, (t, d) in enumerate(zip(times, truth)):
        if k % 7 == 3:
            continue
        if d >= 100 and k >= 150:
            d += 80
        q = 3 if k >= 180 else 30
        readings.append((t, 7 if k == 50 else d, q))
    fitted = eggs.fit_wave(times, readings)
    assert fitted[-1] == (109, 30)
    assert fitted[50] == (95, 30)
    wrong = sum(f != (d, 30) for f, d in zip(fitted, truth))
    assert wrong <= 20  # a rise may come a sample early or late


def test_egg_counter_starts():
    times = [k / 10 for k in range(50)]
    # The waiting count shows 0/30 from the second second
    fitted = eggs.fit_wave(times, [(t, 0, 30) for t in times[10:]])
    assert fitted[0] == (0, 30) and fitted[-1] == (0, 30)
    # A wave under way when the job starts: unknown until read
    fitted = eggs.fit_wave(times, [(t, 12, 30) for t in times[10:]])
    assert fitted[0] == (None, 30) and fitted[-1] == (12, 30)
    # A player leaves: the quota falls, but not to a lost digit's 3
    readings = [(t, 5, 30 if t < 2 else 23) for t in times]
    readings += [(4.95, 5, 3), (4.96, 5, 3)]
    assert eggs.fit_wave(times + [4.95, 4.96], readings)[-1] == (5, 23)


def test_wave_window_with_its_last_seconds_unseen():
    """Four waves of 2026-12-30's streams whose HUD was hidden in their last
    seconds, so that the index ends them at the last timer read: the index's
    times (the next wave's, if the job has one), the counter's readings ``(t,
    count, quota)`` once a second to the next wave's waiting count, and the
    count that stood when the time was up."""

    def held(first, n, count, quota):
        return [(first + k, count, quota) for k in range(n)]

    waves = [
        (4341.5, 4436.0, 4461.5, 50, 28,
         held(4433.0, 2, 44, 28) + held(4435.0, 2, 5, 28)
         + held(4442.0, 5, 50, 28) + held(4452.0, 10, 0, 30)),
        (4063.5, 4160.0, 4185.5, 80, 31,
         [(4154.0, 53, 31), (4157.0, 55, 31), (4160.0, 65, 31), (4165.0, 79, 31)]
         + held(4166.0, 5, 80, 31) + held(4176.0, 10, 0, 34)),
        (2284.5, 2382.0, 2404.5, 84, 29,
         held(2375.0, 7, 73, 29) + [(2382.0, 75, 29)]
         + held(2387.0, 3, 84, 29) + held(2397.0, 8, 0, 31)),
        (12258.5, 12356.0, None, 73, 30,
         [(12350.0, 58, 30), (12353.0, 63, 30), (12355.0, 66, 30)]
         + held(12361.0, 4, 73, 30) + [(12370.0, 0, 32)]),
    ]  # fmt: skip
    for start, end, following, stood, quota, readings in waves:
        job = {"waves": [{"start_s": start, "end_s": end, "to_zero": False}]}
        if following is not None:
            job["waves"].append(
                {"start_s": following, "end_s": following + 100, "to_zero": True}
            )
        a, b = eggs.wave_windows(job)[0]
        inside = [r for r in readings if a <= r[0] < b]
        assert {r[2] for r in inside} == {quota}  # nothing of the next wave
        fitted = eggs.fit_wave([r[0] for r in inside], inside, confirm=False)
        assert fitted[-1] == (stood, quota)

    def window(end, to_zero):
        wave = {"wave": 1, "start_s": 0.0, "end_s": end, "to_zero": to_zero}
        return {"waves": [wave]}

    # Followed to 0, or broken off long before it: the window stays
    assert eggs.wave_windows(window(100.0, True)) == [(-12.0, 106.0)]
    assert eggs.wave_windows(window(60.0, False)) == [(-12.0, 66.0)]
    assert eggs.wave_windows(window(94.5, False)) == [(-12.0, 106.0)]
    # Rows made with the shorter window have no count in the longer one's end
    rows = [{"t": 100.0, "delivered": 40, "quota": 30}]
    rows += [{"t": 105.0, "delivered": None, "quota": None}]
    assert eggs.wave_totals(window(94.5, False), rows) == [(1, 40, 30)]


def test_team_icons():
    core = np.zeros((26, 24, 3), np.uint8)
    core[:] = (250, 110, 20)  # the team's ink
    assert eggs.icon_state(core) == 1
    core[:] = (45, 45, 45)  # down: dark gray with a light cross
    for i in range(24):
        core[i, i] = core[i, 23 - i] = (150, 150, 150)
    assert eggs.icon_state(core) == 0
    core[:] = (250, 250, 245)  # a flash
    assert eggs.icon_state(core) is None


def test_egg_timeline(tmp_path):
    job = {
        "video": "AzuJETMAN/v.mp4", "id": "v", "job": 3, "start_s": 0.0, "end_s": 60.0,
        "waves": [
            {"wave": 1, "start_s": 14.0, "end_s": 24.0, "extra": False},
            {"wave": 2, "start_s": 44.0, "end_s": 54.0, "extra": True},
        ],
    }  # fmt: skip
    samples = []
    for k in range(600):
        t = k / 10
        count = min(max(0, int(t - 15)), 9)
        samples.append(
            {
                "t": t,
                "eggs": [count, 20] if 3 <= t <= 29 else None,
                "icons": [1, 1, 0 if 20 <= t < 22 else 1, 1],
                "timer": 100 if 3 <= t <= 57 else None,
                "wave": None,
            }
        )
    rows = eggs.timeline(job, samples)
    assert eggs.wave_windows(job) == [(2.0, 30.0), (34.0, 60.0)]
    # No HUD before 3 s: the icons are not trusted there
    assert rows[10] == {
        "t": 1.0,
        "wave": None,
        "delivered": None,
        "quota": None,
        "alive": None,
    }
    assert rows[100] == {"t": 10.0, "wave": 1, "delivered": 0, "quota": 20, "alive": 4}
    assert rows[210]["alive"] == 3 and rows[210]["delivered"] == 6
    assert rows[500] == {
        "t": 50.0, "wave": 2, "extra": True, "delivered": None, "quota": None, "alive": 4
    }  # fmt: skip
    assert eggs.wave_totals(job, rows) == [(1, 9, 20), (2, None, None)]
    path = eggs.eggs_path(tmp_path, job)
    assert path == tmp_path / "AzuJETMAN" / "eggs" / "v" / "job-03.jsonl"
    eggs.write_job(path, rows)
    assert eggs.read_eggs(path) == rows
    # A new cut gives job 3 of the video to another range: read it again
    assert eggs.covers(path, job)
    assert not eggs.covers(path, {**job, "start_s": 12.0})
    assert not eggs.covers(path, {**job, "end_s": 90.0})
    assert not eggs.covers(tmp_path / "none.jsonl", job)


def plates_map(names, rng):
    """A stroke map (as :func:`teams.stroke_map` gives) with these four name
    patterns on the plates' name line, and a little noise."""
    strokes = rng.random((55, 640)).astype(np.float32) * 0.1
    y0 = (teams.NAME_ROWS[0] - teams.ROWS[0]) // 2
    for i, name in enumerate(names):
        x0 = (teams.EDGES[i] + teams.NAME_X[0]) // 2
        strokes[y0 : y0 + name.shape[0], x0 : x0 + name.shape[1]] += name
    return strokes


def test_plate_matching():
    rng = np.random.default_rng(0)
    a, b = rng.random((21, 83)), rng.random((21, 83))
    area = rng.random((47, 93)) * 0.1
    area[20:41, 4:87] += a  # shifted down and sideways
    assert teams.plate_ncc(a, area) > 0.95
    assert teams.plate_ncc(b, area) < 0.5


def test_team_labels():
    rng = np.random.default_rng(1)
    own, *others = [rng.random((21, 83)) for _ in range(16)]
    team = [own, *others[:3]]

    def job(n, wave=1, start=None):
        s = 500.0 * n if start is None else start
        return {"job": n, "start_s": s, "end_s": s + 400, "waves": [{"wave": wave}]}

    jobs = [job(n) for n in range(8)] + [job(8, wave=3, start=3830.0)]
    strokes = {}
    # Jobs 0-3: the same four (the recorder's plate moving between slots is
    # allowed); jobs 4-6: random teammates each time; job 7: no intro frame
    for n in range(4):
        strokes[n] = plates_map([team[(k + n) % 4] for k in range(4)], rng)
    for n, trio in zip((4, 5, 6), (others[3:6], others[6:9], others[9:12])):
        strokes[n] = plates_map([own, *trio], rng)
    labels = teams.label_jobs(jobs, strokes)
    assert [labels[str(n)]["team"] for n in range(4)] == ["fixed"] * 4
    assert {labels[str(n)]["jobs"] for n in range(4)} == {4}
    assert [labels[str(n)]["team"] for n in (4, 5, 6)] == ["random"] * 3
    assert labels["7"] == {"team": "unknown", "id": None, "jobs": None}
    # A job's second half (Eggstra Work's wave 5) takes the label before it
    jobs[8]["start_s"] = jobs[7]["end_s"] + 30
    assert teams.label_jobs(jobs, strokes)["8"]["team"] == "unknown"
    jobs[7], jobs[8]["start_s"] = job(7, start=3000.0), 3430.0
    strokes[7] = plates_map([own, *others[12:15]], rng)
    assert teams.label_jobs(jobs, strokes)["8"]["team"] == "random"


def test_refusals_stop_a_run():
    from agentzero.corpus import youtube

    bot = "ERROR: [youtube] abc: Sign in to confirm you’re not a bot. Use --cookies"
    assert isinstance(youtube.failure(bot), youtube.Refused)
    assert isinstance(
        youtube.failure("ERROR: HTTP Error 429: Too Many Requests"), youtube.Refused
    )
    assert type(youtube.failure("ERROR: timed out")) is youtube.Transient
    assert isinstance(youtube.failure("ERROR: Private video"), youtube.Unavailable)


def test_transcode_scales_tall_videos():
    assert transcode.needed({"fps": 30.0, "height": 1080})
    assert not transcode.needed({"fps": 30.0, "height": 720})
    tall = transcode.command(Path("a.mkv"), Path("b.mp4"), "x264", 1080)
    assert "fps=30,scale=-2:720:flags=area" in tall
    assert "fps=30" in transcode.command(Path("a.mkv"), Path("b.mp4"), "x264", 720)


def test_timeline_of_matroska():
    # Matroska: no stream duration nor frame count, the container's duration
    mkv = {"streams": [{"start_time": "0.000"}], "format": {"duration": "724.75"}}
    assert transcode.timeline_of(mkv) == {
        "start_s": 0.0,
        "duration_s": 724.75,
        "frames": 0,
    }
    mp4 = {"streams": [{"duration": "10.0", "nb_frames": "300"}], "format": {}}
    assert transcode.timeline_of(mp4)["duration_s"] == 10.0


def test_local_ids_and_dates():
    prefix = "own-"
    assert local.video_id(Path("2024-01-02_18-59-53.mkv"), prefix) == (
        "own-2024-01-02_18-59-53"
    )
    assert local.video_id(Path("2025-04-05 15-07-55.mkv"), prefix) == (
        "own-2025-04-05_15-07-55"
    )
    long = local.video_id(Path("2343220593-556257201-1d453858-ad7f.mp4"), prefix)
    assert long.startswith("own-2343220593-556257201") and len(long) <= 4 + 32
    # A name without ASCII letters or digits becomes a hash of it
    chinese = local.video_id(Path("工房满潮烤架76蛋.mp4"), prefix)
    assert len(chinese) == 4 + 8
    assert local.video_id(Path("工房.mp4"), prefix) != local.video_id(
        Path("满潮.mp4"), prefix
    )
    assert local.file_date(Path("2024-01-02_18-59-53.mkv"), 0) == (
        "2024-01-02",
        "file name",
    )
    assert local.file_date(Path("x.mp4"), 1.7e9)[1] == "modified"


def test_local_register_and_marks(tmp_path, monkeypatch):
    source = tmp_path / "Past"
    source.mkdir()
    for name in ("2024-01-02_18-59-53.mkv", "match.mp4", "notes.txt", ".hidden.mkv"):
        (source / name).write_bytes(b"x" * 10)
    corpus = Corpus(tmp_path / "corpus", tmp_path / "staging")
    corpus.make_dirs()
    files = local.source_files([source])
    assert [p.name for p in files] == ["2024-01-02_18-59-53.mkv", "match.mp4"]
    marks = {"player": "you", "dataset": "own-archive", "provenance": "mine"}
    entries = local.register(corpus, files, "own", "own archive", marks, "own-")
    assert [e["id"] for e in entries] == ["own-2024-01-02_18-59-53", "own-match"]
    assert entries[0]["local"]["bytes"] == 10 and entries[0]["date"] == "2024-01-02"
    assert [e["id"] for e in local.pending(entries)] == [e["id"] for e in entries]
    # A file failed three times is left; one done is not pending
    job = {"start_s": 10.0, "end_s": 400.0, "waves": [{"wave": 1}]}
    corpus.update(
        {
            "own-match": {"download": {"status": "failed", "attempts": 3}},
            "own-2024-01-02_18-59-53": {
                "download": {"status": "done", "file": "own/x.mp4", "fps": 30.0},
                "cut": {"jobs": [job]},
            },
        }
    )
    assert local.pending(corpus.entries()) == []
    # Registering again keeps the steps
    local.register(corpus, files, "own", "own archive", marks, "own-")
    assert corpus.by_id()["own-match"]["download"]["attempts"] == 3
    assert corpus.write_segments() == 1
    line = json.loads(corpus.segments_path.read_text())
    assert (line["player"], line["dataset"], line["provenance"]) == (
        "you",
        "own-archive",
        "mine",
    )
    # Off an rclone mount the copy is a plain one
    monkeypatch.setattr(local, "rclone_remote", lambda path: None)
    assert local.copy_command(files[0], tmp_path / "x") is None
    monkeypatch.setattr(local, "rclone_remote", lambda path: "dropbox:/a/b.mkv")
    monkeypatch.setattr(local.shutil, "which", lambda name: "/usr/bin/rclone")
    assert local.copy_command(files[0], tmp_path / "x") == [
        "rclone",
        "copyto",
        "dropbox:/a/b.mkv",
        str(tmp_path / "x"),
    ]
