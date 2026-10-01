"""The frame store the state encoder trains on.

Every video is read once, sequentially (the corpus lives on a Dropbox
mount that caches each byte read), and kept as what training needs: the
frames at :data:`FPS` (every :data:`EVERY`-th frame of the 30 fps grid the
IDM's caches use, so store frame ``k`` is the token cache's frame ``3 k``:
:func:`agentzero.policy.scene.scene_index`) at :data:`~agentzero.state.signals.FRAME`
(448 x 252), as one H.264 file per job or session segment (libx264 CRF
:data:`CRF`, a keyframe every :data:`GOP` frames, no B-frames: 14 KB a
frame, a random 16-frame window decodes in about 20 ms), next to the
signals read from the 720p frames while they were decoded
(``signals.npz``):

- ``t_s`` float32 ``[K]``: each frame's time in the source video;
- ``timer``, ``wave``, ``delivered``, ``quota`` (int16, -1 unread) and
  ``alive`` (int8, -1 unread): the HUD read by procon-rs's reader from
  the frames' top-left corners (:mod:`agentzero.corpus.eggs`: the egg
  counter cleaned per wave), ``hud_seen`` bool: whether it read anything;
- ``icon`` int8 ``[K, 4]``: each crew icon's state (1 standing, 0 down,
  -1 not read), ``badge`` float16 ``[K, 4]``: the golden egg badge's
  yellow share under each, ``prompt`` float16 ``[K]``: the deliver
  prompt's score, ``team_hue`` float32 ``[K]``: the team's ink hue per
  frame (NaN where no standing icon shows it);

and, from a second pass over the stored frames once the team's hue is
known (:func:`ink_pass`), ``ink.npz`` with ``ink`` uint8 ``[K, 18, 32, 2]``
(:func:`~agentzero.state.signals.ink_map`). ``meta.json`` records the
source, the region, the job's waves and the team's hue. The store's
``index.json`` (:func:`write_index`) lists every entry with its own icon
(:mod:`agentzero.state.targets`).

Layout (the store's root is ``runs/state-store`` by default)::

    <store>/<video id>/job-NN/{frames.mp4, signals.npz, ink.npz, meta.json}
    <store>/sessions/<session>/<segment stem>/...
    <store>/index.json

Usage::

    uv run agentzero-state-store --jobs FILE [--sessions] [--out DIR]
    uv run agentzero-state-store --ink [--out DIR]    # the ink maps
    uv run agentzero-state-store --index [--out DIR]  # index.json
    uv run agentzero-state-store --npy [--out DIR]    # ink.npy, audio-mel.npy
"""

import argparse
import json
import os
import subprocess
import tempfile
import time
from collections.abc import Callable
from pathlib import Path

import numpy as np
from torchcodec.decoders import VideoDecoder

from agentzero.corpus import eggs, hud
from agentzero.corpus.store import write_atomic
from agentzero.data.dataset import decodable_frames
from agentzero.data.session import (
    Segment,
    find_sessions,
    load_session,
    read_sessions,
    skipped_sessions,
)
from agentzero.idm.predict import sample_times
from agentzero.policy.corpus import CORPUS, corpus_jobs
from agentzero.state import signals

STORE = Path(__file__).resolve().parents[3] / "runs" / "state-store"
"""Default store folder (``runs/`` lives outside the daily snapshots)."""

EVERY = 3
"""Frames of the 30 fps grid per store frame."""

FPS = 30 // EVERY
"""Store frames per second."""

CRF = 20
"""libx264's constant rate factor of the frames file."""

GOP = 16
"""Frames between keyframes of the frames file."""

CHUNK = 32
"""Frames decoded at a time."""

THREADS = 4
"""FFmpeg's decoding threads."""


def ffmpeg_encoder(path: Path) -> subprocess.Popen:
    """libx264 writing :data:`~agentzero.state.signals.FRAME` RGB frames
    from stdin to ``path`` (written whole, then renamed by the caller)."""
    height, width = signals.FRAME
    return subprocess.Popen(
        [
            "ffmpeg", "-v", "error", "-nostdin", "-y",
            "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{width}x{height}",
            "-r", str(FPS), "-i", "pipe:0",
            "-c:v", "libx264", "-preset", "medium", "-crf", str(CRF),
            "-g", str(GOP), "-bf", "0", "-x264-params", "scenecut=0",
            "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(path),
        ],
        stdin=subprocess.PIPE,
    )  # fmt: skip


def hud_encoder(path: Path) -> subprocess.Popen:
    """FFV1 writing the HUD corners from stdin, the clip the HUD reader
    scans (:func:`agentzero.corpus.eggs.hud_clip` makes the same)."""
    height, width = signals.HUD_CORNER
    return subprocess.Popen(
        [
            "ffmpeg", "-v", "error", "-nostdin", "-y",
            "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{width}x{height}",
            "-r", str(FPS), "-i", "pipe:0",
            "-c:v", "ffv1", "-pix_fmt", "bgr0", str(path),
        ],
        stdin=subprocess.PIPE,
    )  # fmt: skip


def read_hud(clip: Path, binary: Path = hud.GAMEPLAY_VISION) -> list[dict]:
    """The HUD reader's readings of a clip from :func:`hud_encoder`
    (:func:`agentzero.corpus.hud.track_readings`), one per frame."""
    with tempfile.TemporaryDirectory(prefix="state-hud-") as tmp:
        track = Path(tmp) / "track.jsonl"
        hud.run_reader(
            [
                "scan", str(clip), "--every", str(1 / FPS),
                "--region", "0,0,1280,720",
                "--out", str(Path(tmp) / "waves.json"), "--track", str(track),
            ],
            binary,
        )  # fmt: skip
        return hud.track_readings(track)


def build(
    get_frames: Callable[[np.ndarray], np.ndarray],
    count: int,
    t_s: np.ndarray,
    job: dict,
    out: Path,
    region: dict | None = None,
    binary: Path = hud.GAMEPLAY_VISION,
) -> dict:
    """Write one entry: ``frames.mp4``, ``signals.npz`` and ``meta.json``
    into ``out`` from ``get_frames(indices)`` (RGB uint8 ``[N, H, W, 3]``
    of store frames ``indices``), ``count`` frames at times ``t_s``.
    ``job`` gives the waves (``waves`` with ``wave``, ``start_s``,
    ``end_s``, ``extra``) for the egg counter's cleaning and the record.
    Returns the record written to ``meta.json``."""
    out.mkdir(parents=True, exist_ok=True)
    template = signals.load_prompt_template()
    frames_part = out / ".frames.part.mp4"
    encoder = ffmpeg_encoder(frames_part)
    icon = np.full((count, 4), -1, np.int8)
    badge = np.zeros((count, 4), np.float16)
    prompt = np.zeros(count, np.float16)
    team = np.full(count, np.nan, np.float32)
    with tempfile.TemporaryDirectory(prefix="state-store-") as tmp:
        clip = Path(tmp) / "hud.mkv"
        hud_writer = hud_encoder(clip)
        for start in range(0, count, CHUNK):
            index = np.arange(start, min(count, start + CHUNK))
            for k, frame in zip(index, get_frames(index)):
                pic = signals.picture(frame, region)
                encoder.stdin.write(
                    np.ascontiguousarray(signals.small(frame, region)).tobytes()
                )
                hud_writer.stdin.write(
                    np.ascontiguousarray(signals.hud_corner(pic)).tobytes()
                )
                states = signals.icon_states(pic)
                icon[k] = [-1 if s is None else s for s in states]
                badge[k] = signals.badges(pic)
                prompt[k] = signals.prompt_score(pic, template)
                team[k] = signals.team_hue(pic)
        hud_writer.stdin.close()
        if hud_writer.wait() != 0:
            raise RuntimeError("ffmpeg could not write the HUD clip")
        readings = read_hud(clip, binary)
    encoder.stdin.close()
    if encoder.wait() != 0:
        raise RuntimeError(f"ffmpeg could not write {frames_part}")
    os.replace(frames_part, out / "frames.mp4")
    samples = [
        {
            **reading,
            "t": float(t),
            "icons": [None if s < 0 else int(s) for s in icon[k]],
        }
        for k, (reading, t) in enumerate(zip(readings, t_s))
    ]
    while len(samples) < count:  # the reader never returns fewer, but be safe
        samples.append(
            {
                "t": float(t_s[len(samples)]),
                "timer": None,
                "wave": None,
                "eggs": None,
                "icons": [None] * 4,
            }
        )
    rows = eggs.timeline(job, samples[:count])
    hud_seen = np.array(
        [
            (s["timer"], s["wave"], s["eggs"]) != (None, None, None)
            for s in samples[:count]
        ],
        bool,
    )
    team_hue = float(np.nanmedian(team)) if np.isfinite(team).any() else float("nan")
    arrays = {
        "t_s": t_s.astype(np.float32),
        "timer": np.array(
            [-1 if s["timer"] is None else s["timer"] for s in samples[:count]],
            np.int16,
        ),
        "wave": np.array(
            [-1 if r["wave"] is None else r["wave"] for r in rows], np.int16
        ),
        "delivered": np.array(
            [-1 if r["delivered"] is None else r["delivered"] for r in rows], np.int16
        ),
        "quota": np.array(
            [-1 if r["quota"] is None else r["quota"] for r in rows], np.int16
        ),
        "alive": np.array(
            [-1 if r["alive"] is None else r["alive"] for r in rows], np.int8
        ),
        "hud_seen": hud_seen,
        "icon": icon,
        "badge": badge,
        "prompt": prompt,
        "team_hue": team,
    }
    save_npz(out / "signals.npz", arrays)
    meta = {
        "frames": int(count),
        "fps": FPS,
        "region": region,
        "waves": job.get("waves", []),
        "team_hue": None if np.isnan(team_hue) else round(team_hue, 1),
        "hud_read": round(float(hud_seen.mean()), 3),
    }
    write_atomic(out / "meta.json", (json.dumps(meta, indent=1) + "\n").encode())
    return meta


def save_npz(path: Path, arrays: dict) -> None:
    """Write arrays under a temporary name, then rename."""
    partial = path.with_name("." + path.name + ".part.npz")
    np.savez(partial, **arrays)
    os.replace(partial, path)


def job_name(job: dict) -> str:
    """``<video id>/job-NN``."""
    return f"{job['id']}/job-{job['job']:02d}"


def session_entry(session: str, file: str) -> str:
    """``sessions/<session>/<segment stem>`` of a segment's file name."""
    return f"sessions/{session}/{Path(file).stem}"


def session_name(session: str, segment: Segment) -> str:
    """The entry name of a loaded segment (:func:`session_entry`)."""
    return session_entry(session, segment.video.name)


def build_job(
    corpus: Path, job: dict, out: Path, binary: Path = hud.GAMEPLAY_VISION
) -> dict:
    """A corpus job's entry: its frames sampled as the labeller samples
    them (:func:`~agentzero.idm.predict.sample_times`), every
    :data:`EVERY`-th."""
    video = corpus / job["video"]
    decoder = VideoDecoder(
        str(video),
        dimension_order="NHWC",
        seek_mode="exact",
        num_ffmpeg_threads=THREADS,
    )
    meta = decoder.metadata
    times = sample_times(
        meta.begin_stream_seconds, meta.end_stream_seconds, job["start_s"], job["end_s"]
    )[::EVERY]
    region = hud.picture(corpus, job)
    if region == {"x": 0, "y": 0, "w": job.get("width"), "h": job.get("height")}:
        region = None

    def get_frames(index: np.ndarray) -> np.ndarray:
        return decoder.get_frames_played_at(times[index].tolist()).data.numpy()

    record = build(get_frames, len(times), times, job, out, region, binary)
    record.update(
        {
            "kind": "job",
            "video": str(video),
            "start_s": job["start_s"],
            "end_s": job["end_s"],
        }
    )
    write_atomic(out / "meta.json", (json.dumps(record, indent=1) + "\n").encode())
    return record


def build_segment(
    session: str,
    segment: Segment,
    waves: list[dict],
    out: Path,
    binary: Path = hud.GAMEPLAY_VISION,
) -> dict:
    """A session segment's entry: frames ``0, EVERY, 2 EVERY, ...`` of the
    recorded file (the 720p original, not the 360p proxy: the HUD's
    badges are read at full size)."""
    source = segment.source
    frames = decodable_frames(segment)
    count = (frames + EVERY - 1) // EVERY
    decoder = VideoDecoder(
        str(source),
        dimension_order="NHWC",
        seek_mode="approximate" if segment.constant_rate else "exact",
        num_ffmpeg_threads=THREADS,
    )
    t_s = np.arange(count) * EVERY / segment.fps
    job = {
        "start_s": 0.0,
        "end_s": frames / segment.fps,
        "waves": [
            {
                "wave": w["wave"],
                "start_s": w["start_s"],
                "end_s": w["end_s"],
                "extra": False,
            }
            for w in waves
        ],
    }

    def get_frames(index: np.ndarray) -> np.ndarray:
        return decoder.get_frames_at((index * EVERY).tolist()).data.numpy()

    record = build(get_frames, count, t_s, job, out, None, binary)
    record.update(
        {
            "kind": "session",
            "session": session,
            "video": str(source),
            "segment": segment.video.name,
        }
    )
    write_atomic(out / "meta.json", (json.dumps(record, indent=1) + "\n").encode())
    return record


def ink_pass(entry: Path) -> None:
    """``ink.npz`` of an entry from its stored frames and its team hue."""
    meta = json.loads((entry / "meta.json").read_text())
    team = float("nan") if meta.get("team_hue") is None else float(meta["team_hue"])
    decoder = VideoDecoder(
        str(entry / "frames.mp4"), dimension_order="NHWC", seek_mode="exact"
    )
    count = decoder.metadata.num_frames
    rows, cols = signals.GRID
    ink = np.zeros((count, rows, cols, 2), np.uint8)
    for start in range(0, count, 64):
        stop = min(count, start + 64)
        for k, frame in zip(
            range(start, stop), decoder.get_frames_in_range(start, stop).data.numpy()
        ):
            ink[k] = signals.ink_map(frame, team)
    save_npz(entry / "ink.npz", {"ink": ink})


def save_npy(path: Path, array: np.ndarray) -> None:
    """Write an array as ``.npy`` under a temporary name, then rename."""
    partial = path.with_name("." + path.name + ".part.npy")
    np.save(partial, array)
    os.replace(partial, path)


def npy_pass(entry: Path) -> list[str]:
    """``ink.npy`` and ``audio-mel.npy`` beside an entry's ``ink.npz`` and
    ``audio.npz``, so that training memory-maps them (every data worker
    then shares one copy in the system's cache instead of holding its
    own). Returns the files written."""
    made = []
    if (entry / "ink.npz").is_file() and not (entry / "ink.npy").is_file():
        save_npy(entry / "ink.npy", np.load(entry / "ink.npz")["ink"])
        made.append("ink.npy")
    if (entry / "audio.npz").is_file() and not (entry / "audio-mel.npy").is_file():
        save_npy(entry / "audio-mel.npy", np.load(entry / "audio.npz")["mel"])
        made.append("audio-mel.npy")
    return made


def entries(store: Path) -> list[Path]:
    """Every built entry folder (holding ``meta.json``) under the store."""
    return sorted(p.parent for p in store.rglob("meta.json"))


def entry_name(store: Path, entry: Path) -> str:
    return entry.relative_to(store).as_posix()


def write_index(store: Path) -> list[dict]:
    """``index.json``: each entry's name, kind, source, frames and the
    team's hue (:mod:`agentzero.state.targets` adds the own icon)."""
    from agentzero.state.targets import own_icon_of

    index = []
    for entry in entries(store):
        meta = json.loads((entry / "meta.json").read_text())
        own, drop, throws = own_icon_of(store, entry, meta)
        index.append(
            {
                "name": entry_name(store, entry),
                "kind": meta.get("kind"),
                "video": meta.get("video"),
                "session": meta.get("session"),
                "frames": meta["frames"],
                "team_hue": meta.get("team_hue"),
                "hud_read": meta.get("hud_read"),
                "own_icon": own,
                "own_drop": [round(float(d), 3) for d in drop],
                "throws": throws,
                "ink": (entry / "ink.npz").is_file(),
            }
        )
    write_atomic(store / "index.json", (json.dumps(index, indent=1) + "\n").encode())
    return index


def read_index(store: Path = STORE) -> list[dict]:
    return json.loads((store / "index.json").read_text())


def main() -> None:
    """Command line entry point."""
    parser = argparse.ArgumentParser(
        description="Build the state encoder's frame store."
    )
    parser.add_argument(
        "--jobs", type=Path, help="a file of corpus jobs, <video id>/job-NN per line"
    )
    parser.add_argument(
        "--sessions", action="store_true", help="the player's job sessions"
    )
    parser.add_argument("--out", type=Path, default=STORE)
    parser.add_argument("--corpus", type=Path, default=CORPUS)
    parser.add_argument(
        "--root",
        type=Path,
        default=Path(
            os.environ.get(
                "AGENTZERO_DATASET", "/home/cjr/DropboxRemote/SalmonRun/Dataset"
            )
        ),
    )
    parser.add_argument(
        "--ink", action="store_true", help="the ink maps of every entry lacking them"
    )
    parser.add_argument("--index", action="store_true", help="write index.json")
    parser.add_argument(
        "--npy",
        action="store_true",
        help="ink.npy and audio-mel.npy beside the npz files, for training's memory maps",
    )
    parser.add_argument(
        "--limit", type=int, default=0, help="stop after this many new entries"
    )
    args = parser.parse_args()
    made = 0
    if args.sessions:
        entries_ = read_sessions()
        skip = skipped_sessions(entries_)
        for path in find_sessions(args.root):
            if path.name in skip or path.name.startswith("bot"):
                continue
            session = load_session(path)
            for segment in session.segments:
                out = args.out / session_name(path.name, segment)
                if (out / "meta.json").is_file():
                    continue
                waves = (
                    entries_.get(path.name, {})
                    .get("hud", {})
                    .get("waves", {})
                    .get(segment.video.name, [])
                )
                started = time.time()
                record = build_segment(path.name, segment, waves, out)
                made += 1
                print(
                    f"{session_name(path.name, segment)}: {record['frames']} frames, HUD read {record['hud_read']:.0%}, {time.time() - started:.0f} s",
                    flush=True,
                )
                if args.limit and made >= args.limit:
                    return
    if args.jobs:
        wanted = {
            line.strip() for line in args.jobs.read_text().splitlines() if line.strip()
        }
        found = set()
        done_s = 0.0
        for jobs in corpus_jobs(args.corpus).values():
            for job in jobs:
                name = job_name(job)
                if name not in wanted:
                    continue
                found.add(name)
                out = args.out / name
                if (out / "meta.json").is_file():
                    continue
                started = time.time()
                record = build_job(args.corpus, job, out)
                made += 1
                seconds = job["end_s"] - job["start_s"]
                done_s += seconds
                print(
                    f"{name}: {seconds / 60:.1f} min in {time.time() - started:.0f} s ({seconds / max(time.time() - started, 1e-6):.1f}x real time), HUD read {record['hud_read']:.0%}; {done_s / 3600:.2f} h this run",
                    flush=True,
                )
                if args.limit and made >= args.limit:
                    return
        for name in sorted(wanted - found):
            print(f"{name}: not in the corpus index, skipped", flush=True)
    if args.ink:
        for entry in entries(args.out):
            if (entry / "ink.npz").is_file():
                continue
            started = time.time()
            ink_pass(entry)
            print(
                f"{entry_name(args.out, entry)}: ink maps in {time.time() - started:.0f} s",
                flush=True,
            )
    if args.npy:
        written = 0
        for entry in entries(args.out):
            written += len(npy_pass(entry))
        print(f"npy: {written} files written", flush=True)
    if args.index:
        index = write_index(args.out)
        hours = sum(e["frames"] for e in index) / FPS / 3600
        print(f"index: {len(index)} entries, {hours:.1f} h", flush=True)
    print("done", flush=True)


if __name__ == "__main__":
    main()
