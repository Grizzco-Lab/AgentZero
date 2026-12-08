"""One command after new recordings: calibrate, mask, tag, split and train.

``agentzero-refresh`` looks at every session under the dataset root, finds
the ones no run has handled yet (or handled with an older method) and takes
them through the steps the IDM's data needs. Every step is idempotent: it
does only what is missing, so running the command twice changes nothing,
and ``--dry-run`` prints what a run would do without touching a file.

Each session's ``session.json`` comes from the procon-rs lab's index at the
dataset root (:data:`~agentzero.data.session.INDEX_FILE`) while its line
there is fresh (the file still has the size and time the lab read), else
from the file: one file read in place of one per session, each a round
trip on the Dropbox mount when its cache lacks the file.

0. **Sources.** Each segment's size, frame rate and length are logged.
   Every model input is 640 x 360 (larger recordings are scaled down while
   decoding, :func:`agentzero.data.dataset.open_video_file`), but decoding
   720p costs three to four times a 360p decode, so each segment larger
   than 360p gets a local 360p proxy (:data:`~agentzero.data.session.PROXY_DIR`,
   ``--no-proxy`` skips it) that every later step and the training decode
   instead; the Dataset folder is never written to.
1. **Calibration.** Each new session's ``video_delay_ms``
   (:mod:`agentzero.data.calibrate`) goes to ``calibration.json``. Delays
   set by hand (``source: manual``) are never replaced. Every session's own
   estimate is checked against the other sessions of its setup (step 7
   there), so a new session can change an older one's. A session that ends
   without a usable delay is reported: set it in the studio's Inkspector.
2. **Masks.** Each new segment's frames where the game ignores the
   controller (:mod:`agentzero.data.controllable`, the HUD-corner
   classifier) go to ``controllable.json``.
3. **Tags** in ``sessions.json``: the session's ``game_settings``; whether
   it is a real job or the lobby's practice area, from the procon-rs HUD
   reader (``gameplay-vision hud scan``, :data:`GAMEPLAY_VISION`), which
   finds the waves' countdown: a session with at least one wave is a job,
   one without (the practice area, menus) gets ``practice: true``. A
   ``practice`` tag set by hand (no ``practice_source``) is kept and only
   compared. Then the camera turn fit (:mod:`agentzero.idm.turn`), refit
   for every group of game settings that gained a session; each session's
   aiming samples are cached under ``.cache/turn/`` so old sessions are not
   decoded again. A session that has been through every step gets
   ``refreshed`` (the date), which is what "new" means on the next run.
   A session the studio recorded of AgentZero's own play (``bot`` in its
   ``session.json``) only gets ``bot: true`` here and is left out of every
   step: not the player's game, never trained on.
4. **Splits** (``splits.json``). With at least :data:`SESSION_MODE_JOBS`
   job sessions, whole sessions are held out: about :data:`HOLDOUT_SHARE`
   of the job sessions validate (practice sessions always train, they are
   not the game to measure on), the assignment of a session never changes
   once made, and new sessions fill the share as they come (see
   :func:`assign_sessions`). Before that, the ``time`` split of
   :mod:`agentzero.idm.split` (the end of every segment validates), which
   keeps old segments' ranges as they were. The file carries a ``version``
   that grows whenever the ranges change, so a run can say which split it
   trained on.
5. **Training** (``--train``). Trains ``runs/<run>`` (``--run``, default
   :data:`RUN`) with v2's recipe (:data:`RECIPE`) for as many steps as the
   data asks (:func:`training_steps`, or ``--steps``), with early stopping;
   skipped when the run already has a ``best.pt``. Then it labels every
   session with the new run and with the baseline run (``--baseline``,
   default :data:`BASELINE`; only the sessions not yet labelled) into
   ``out/<run>/`` and writes ``out/<run>/eval.md`` and ``eval.json``: the
   validation scores per signal over controllable frames, next to the
   baseline and a constant prediction (no buttons, sticks at rest, gyro at
   its bias).

GPU work runs one job at a time, never while the studio is recording (a
session whose ``session.json`` has no ``stopped_at_unix_ms`` (or null); such
sessions are also left alone by the other steps) and never while another
process holds :data:`GPU_BUSY_MIB` or more of the GPU. Training and
prediction start with ``nice`` and idle IO priority
(:func:`agentzero.idm.train.yield_to_desktop`), as does this command.

Everything printed also goes to ``refresh.log`` at the repository root.

Usage::

    uv run agentzero-refresh [--root DATASET] [--dry-run] [--train]
        [--run v3] [--steps N] [--baseline v2] [--runs-dir runs]
        [--out-dir out] [--gameplay-vision PATH]
"""

import argparse
import hashlib
import json
import os
import shlex
import subprocess
import sys
import time
from collections.abc import Callable
from datetime import datetime
from pathlib import Path

import numpy as np
from torchcodec.decoders import VideoDecoder

from agentzero.data import calibrate, controllable
from agentzero.data.controllable import (
    CONTROLLABLE_FILE,
    HUD_FILE,
    controllable_mask,
    find_ignored,
    read_controllable,
)
from agentzero.data.controller import BUTTON_NAMES, load_controller
from agentzero.data.dataset import decodable_frames
from agentzero.data.labels import read_labels
from agentzero.data.session import (
    CALIBRATION_FILE,
    INDEX_FILE,
    INDEX_VERSION,
    PROXY_SIZE,
    SESSIONS_FILE,
    IndexLine,
    Session,
    find_sessions,
    header_frame_count,
    load_session,
    make_proxy,
    practice_sessions,
    proxy_path,
    read_calibration,
    read_index,
    read_sessions,
)
from agentzero.idm import turn as turn_fit
from agentzero.idm.actions import STICK_CENTER, label_arrays
from agentzero.idm.evaluate import evaluate, truth_arrays
from agentzero.idm.model import CLIP_LEN
from agentzero.idm.split import (
    PARTS,
    FrameRange,
    read_splits,
    session_split,
    time_split,
    write_splits,
)
from agentzero.idm.train import BATCH, yield_to_desktop

ROOT = Path(__file__).resolve().parents[2]
"""The repository root, where the JSON state files live."""

DATASET = Path(
    os.environ.get("AGENTZERO_DATASET", "/home/cjr/DropboxRemote/SalmonRun/Dataset")
)
"""Folder of recorded sessions (``AGENTZERO_DATASET`` overrides it)."""

GAMEPLAY_VISION = Path(
    os.environ.get(
        "GAMEPLAY_VISION",
        ROOT.parent / "procon-rs" / "target" / "release" / "gameplay-vision",
    )
)
"""procon-rs's HUD reader (``cargo build --release -p gameplay-vision`` there;
``GAMEPLAY_VISION`` overrides the path)."""

SPLITS_FILE = Path(os.environ.get("AGENTZERO_SPLITS", ROOT / "splits.json"))
"""The split the runs train on (``AGENTZERO_SPLITS`` overrides it, like the
other state files' variables, for a test on another dataset)."""
LOG_FILE = ROOT / "refresh.log"
HUD_CACHE = ROOT / ".cache" / "hud"
"""Wave tables written by the HUD reader, one per segment."""
TURN_CACHE = ROOT / ".cache" / "turn"
"""Each session's aiming samples for the turn fit."""

HUD_METHOD = 1
"""Bumped when the job/practice test changes."""

HUD_EVERY_S = 2.0
"""Seconds between HUD samples: a wave's countdown lasts 100 s, so this
finds every wave in a few seconds per minute of video."""

SESSION_MODE_JOBS = 8
"""Job sessions from which whole sessions are held out."""

HOLDOUT_SHARE = 0.2
"""Share of the job sessions that validate in session mode."""

RUN = "v3"
"""Default name of the run ``--train`` trains."""

BASELINE = "v2"
"""Run the new one is compared with."""

RECIPE = (
    "--accumulate", "2", "--freeze", "2", "--dropout", "0.2",
    "--token-dropout", "0.1", "--workers", "2",
)  # fmt: skip
"""v2's training arguments (``runs/v2/args.json``) with 2 decoding
workers: the trainer keeps as many again for validation, and 4 of each held
4.2 GB of RAM beside the trainer's 5.6 (v4 trained as fast with 2, no step
waiting for data, in 6.2 GB; each validation takes about a minute); the
rest are the defaults of :mod:`agentzero.idm.train`."""

EPOCHS = 12
"""Passes over the training frames a run gets (v2 was best after about 25
on 14 minutes of data; more data needs fewer)."""

MIN_STEPS = 2000
"""Fewest steps, whatever the data (v2 peaked at step 2000)."""

MAX_STEPS = 12000
"""Most steps (about 4 hours at 1.2 s per step); early stopping usually
ends a run before."""

GPU_BUSY_MIB = 1024
"""Another process holding this much GPU memory means a job is running."""

MIN_PRESSED = 20
"""Pressed validation frames a button needs to get a row in the table."""


class Log:
    """Print each line with the time and append it to :data:`LOG_FILE`."""

    def __init__(self, path: Path | None):
        self.path = path
        if path is not None:
            with path.open("a") as f:
                f.write(f"\n# agentzero-refresh {now()}\n")

    def __call__(self, message: str) -> None:
        line = f"[{time.strftime('%H:%M:%S')}] {message}"
        print(line, flush=True)
        if self.path is not None:
            with self.path.open("a") as f:
                f.write(line + "\n")

    def step(self, title: str) -> None:
        self(f"== {title} ==")


def write_json(path: Path, data: dict) -> None:
    """Write a state file as the tools do: indented, keys sorted."""
    path.write_text(json.dumps(data, indent=2, sort_keys=True) + "\n")


def now() -> str:
    """The local time, to the second, for the log and the stamps."""
    return datetime.now().astimezone().isoformat(timespec="seconds")


def session_json(path: Path, line: IndexLine | None = None) -> dict:
    """A session's ``session.json``: as its fresh line of the lab's index has
    it, when given (without ``bot``, which :attr:`IndexLine.bot` tells), else
    read."""
    if line is not None:
        return line.info
    return json.loads((path / "session.json").read_text())


def fresh_lines(root: Path, paths: list[Path]) -> dict[str, IndexLine]:
    """The lines of the lab's index at ``root`` that are fresh for the
    sessions at ``paths``, by session name."""
    index = read_index(root)
    return {
        path.name: index[path.name]
        for path in paths
        if path.name in index and index[path.name].fresh(path)
    }


def is_recording(path: Path, line: IndexLine | None = None) -> bool:
    """Whether the studio is still recording the session (no stop time), as
    its fresh line of the lab's index says when given."""
    return session_json(path, line).get("stopped_at_unix_ms") is None


def is_bot_run(path: Path, line: IndexLine | None = None) -> bool:
    """Whether the session recorded AgentZero's own play (the studio's
    ``bot`` record in ``session.json``), as its fresh line of the lab's index
    says when given."""
    if line is not None:
        return line.bot
    return bool(session_json(path).get("bot"))


def is_emulator(path: Path, line: IndexLine | None = None) -> bool:
    """Whether the session was recorded on the software console: its video's
    input is the lab's ``frames:<socket>``."""
    video = session_json(path, line).get("video") or {}
    return (video.get("input") or "").startswith("frames:")


IDLE_HELD = 0.01
"""Below this share of its reports with a button held, a session's
controller lay idle (:func:`is_idle_controller`)."""


def is_idle_controller(path: Path) -> bool:
    """Whether the Pi's controller lay still through the session while the
    player played with another one, so ``controller.bin`` does not match the
    video: a button held in under :data:`IDLE_HELD` of its reports. Real play
    holds one in two thirds of them or more, the bot's runs in over a
    quarter, and the idle sessions of 10-02, 10-05 and 10-07 in none."""
    buttons = load_controller(path / "controller.bin").buttons
    return len(buttons) == 0 or buttons.any(axis=1).mean() < IDLE_HELD


def segment_files(path: Path, line: IndexLine | None = None) -> list[str]:
    """The video files of a session that recorded at least one frame (from
    its fresh line of the lab's index when given)."""
    info = session_json(path, line)
    return [
        s["file"]
        for s in info["video"]["segments"]
        if s.get("start_unix_ms") is not None
    ]


def proxy_step(
    paths: list[Path],
    lines: dict[str, IndexLine],
    log: Log,
    dry_run: bool,
    enabled: bool,
) -> None:
    """Step 0: log each segment's source size and make the 360p proxy of
    every segment larger than that (:data:`PROXY_DIR`); ``lines`` are the
    fresh lines of the lab's index."""
    log.step("Sources and 360p proxies")
    height, width = PROXY_SIZE
    for path in paths:
        line = lines.get(path.name)
        fps = session_json(path, line)["video"].get("fps")
        for file in segment_files(path, line):
            source = path / file
            meta = VideoDecoder(source, seek_mode="approximate").metadata
            frames = meta.num_frames or 0
            line = (
                f"  {path.name} {file}: {meta.width}x{meta.height} "
                f"{meta.average_fps:g} fps, {frames} frames "
                f"({frames / (meta.average_fps or 30) / 60:.1f} min)"
            )
            proxy = proxy_path(path.name, file)
            if meta.height <= height and meta.width <= width:
                log(line)
            elif proxy.is_file():
                log(line + ", proxy ready")
            elif not enabled:
                log(line + ", no proxy (--no-proxy): decoded at source size")
            elif dry_run:
                log(line + ", would make the proxy")
            else:
                started = time.time()
                make_proxy(source, proxy)
                if fps and header_frame_count(proxy, fps) != header_frame_count(
                    source, fps
                ):
                    proxy.unlink()
                    log(
                        line + f", WARNING: the proxy's frame count differs from "
                        f"the source's; removed, {file} is decoded at source size"
                    )
                    continue
                log(line + f", proxy made in {time.time() - started:.0f} s")


def calibrated(entry: dict) -> bool:
    """Whether a calibration entry was computed with the current method."""
    own = entry.get("computed", {}) if entry.get("source") == "manual" else entry
    return own.get("method") == calibrate.METHOD_VERSION


def calibration_step(
    paths: list[Path], lines: dict[str, IndexLine], log: Log, dry_run: bool
) -> None:
    """Step 1: calibrate the sessions without a current estimate (``lines``:
    the fresh lines of the lab's index)."""
    log.step("Calibration")
    cache = read_calibration()
    todo = [p for p in paths if not calibrated(cache.get(p.name, {}))]
    if not todo:
        log(f"all {len(paths)} sessions calibrated (method {calibrate.METHOD_VERSION})")
    else:
        log(f"{len(todo)} to calibrate: {' '.join(p.name for p in todo)}")
    if dry_run or not todo:
        return
    computed = {}
    for path in todo:
        started = time.time()
        line = lines.get(path.name)
        computed[path.name] = calibrate.session_estimates(
            path, info=line.info if line else None
        )
        log(f"  {path.name}: measured in {time.time() - started:.0f} s")
    cache = calibrate.update_calibration(cache, computed)
    write_json(CALIBRATION_FILE, cache)
    for path in todo:
        entry = cache[path.name]
        log("  " + calibrate.result_line(path.name, entry))
        if entry.get("source") is None:
            log(
                f"  WARNING: {path.name} has no usable delay (its estimates are "
                "not confident and its setup era has no calibrated session): "
                "the loader applies 0 ms; set it by hand in the Inkspector"
            )


def mask_step(sessions: list[Session], log: Log, dry_run: bool) -> None:
    """Step 2: find the ignored frames of the segments without an entry."""
    log.step("Controllable masks")
    entries = read_controllable()
    todo = [
        (s, seg)
        for s in sessions
        for seg in s.segments
        if entries.get(s.name, {}).get(seg.video.name, {}).get("method")
        != controllable.METHOD_VERSION
    ]
    if not todo:
        log(f"all segments masked (method {controllable.METHOD_VERSION})")
    else:
        log(
            f"{len(todo)} segments to mask: "
            + " ".join(f"{s.name}/{seg.video.name}" for s, seg in todo)
        )
    if dry_run or not todo:
        return
    model = json.loads(HUD_FILE.read_text())
    for session, segment in todo:
        started = time.time()
        entry = find_ignored(segment, model)
        entries.setdefault(session.name, {})[segment.video.name] = entry
        write_json(CONTROLLABLE_FILE, entries)
        share = 1 - sum(b - a for a, b in entry["ignored"]) / max(entry["frames"], 1)
        log(
            f"  {session.name} {segment.video.name}: {share:.1%} controllable, "
            f"{len(entry['ignored'])} ignored ranges ({time.time() - started:.0f} s)"
        )


def scan_hud(binary: Path, video: Path, out: Path) -> dict:
    """Run the HUD reader over a video and return its wave table."""
    out.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        [str(binary), "hud", "scan", str(video), "--every", str(HUD_EVERY_S)]
        + ["--out", str(out)],
        check=True,
        capture_output=True,
        text=True,
    )
    return json.loads(out.read_text())


def is_job(hud: dict) -> bool:
    """Whether a session's HUD entry shows at least one wave."""
    return any(hud.get("waves", {}).values())


def tag_practice(entry: dict) -> str:
    """Set ``practice`` from the HUD unless it was set by hand; return what
    happened for the log."""
    job = is_job(entry["hud"])
    seen = "job" if job else "no wave: practice"
    if "practice" in entry and entry.get("practice_source") != "hud":
        agrees = bool(entry["practice"]) == (not job)
        by_hand = "practice" if entry["practice"] else "job"
        return f"{seen}; by hand {by_hand} ({'agrees' if agrees else 'DISAGREES'})"
    entry["practice"] = not job
    entry["practice_source"] = "hud"
    return seen


def hud_step(
    sessions: list[Session], entries: dict, binary: Path, log: Log, dry_run: bool
) -> None:
    """Step 3a: game settings and the job/practice tag of every session."""
    log.step("Tags: game settings and job/practice from the HUD")
    for session in sessions:
        entry = entries.setdefault(session.name, {})
        settings = session.info.get("game_settings")
        if entry.get("game_settings") != settings and not dry_run:
            entry["game_settings"] = settings
    todo = [
        s
        for s in sessions
        if entries.get(s.name, {}).get("hud", {}).get("method") != HUD_METHOD
    ]
    if not todo:
        log(f"all sessions scanned (method {HUD_METHOD})")
    else:
        log(f"{len(todo)} to scan: {' '.join(s.name for s in todo)}")
    if not binary.is_file():
        log(f"  WARNING: no HUD reader at {binary}; job/practice tags not updated")
        todo = []
    if dry_run:
        return
    for session in todo:
        started = time.time()
        waves = {}
        try:
            for segment in session.segments:
                out = (
                    HUD_CACHE / f"{session.name}-{segment.video.stem}.wave_starts.json"
                )
                table = scan_hud(binary, segment.video, out)
                waves[segment.video.name] = [
                    {
                        "wave": w["wave"],
                        "start_s": w["start_video_s"],
                        "end_s": w["end_video_s"],
                    }
                    for w in table["waves"]
                ]
        except subprocess.CalledProcessError as error:
            log(f"  {session.name}: HUD reader failed: {error.stderr.strip()[-300:]}")
            continue
        entry = entries[session.name]
        entry["hud"] = {"method": HUD_METHOD, "every_s": HUD_EVERY_S, "waves": waves}
        found = sum(len(v) for v in waves.values())
        log(
            f"  {session.name}: {found} waves, {tag_practice(entry)} "
            f"({time.time() - started:.0f} s)"
        )
    write_json(SESSIONS_FILE, entries)


def cached_aiming_samples(session: Session) -> dict[str, np.ndarray]:
    """:func:`agentzero.idm.turn.aiming_samples`, kept under
    :data:`TURN_CACHE` as long as the session's delay and mask are the same."""
    ignored = read_controllable().get(session.name, {})
    key = json.dumps(
        [session.video_delay_ms, ignored, turn_fit.METHOD_VERSION], sort_keys=True
    )
    digest = hashlib.sha1(key.encode()).hexdigest()
    path = TURN_CACHE / f"{session.name}.npz"
    if path.is_file():
        with np.load(path) as data:
            if str(data["key"]) == digest:
                return {k: data[k] for k in data.files if k != "key"}
    samples = turn_fit.aiming_samples(session)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(path, key=digest, **samples)
    return samples


def turn_step(sessions: list[Session], entries: dict, log: Log, dry_run: bool) -> None:
    """Step 3b: refit the turn map of every settings group with a new
    session, and every session in it."""
    log.step("Camera turn fit")
    settings = {s.name: turn_fit.settings_key(s) for s in sessions}
    stale = {
        settings[s.name]
        for s in sessions
        if entries.get(s.name, {}).get("turn", {}).get("method")
        != turn_fit.METHOD_VERSION
    }
    todo = [s for s in sessions if settings[s.name] in stale]
    if not todo:
        log(f"all sessions fitted (method {turn_fit.METHOD_VERSION})")
        return
    log(
        f"{len(stale)} settings group(s) changed; refitting {len(todo)} sessions: "
        + " ".join(s.name for s in todo)
    )
    if dry_run:
        return
    samples = {}
    for session in todo:
        started = time.time()
        samples[session.name] = cached_aiming_samples(session)
        log(f"  {session.name}: aiming samples ready ({time.time() - started:.0f} s)")
    results = turn_fit.fit_sessions(samples, {n: settings[n] for n in samples})
    for name, result in results.items():
        entries.setdefault(name, {})["turn"] = result
        log("  " + turn_fit.describe(name, result))
    write_json(SESSIONS_FILE, entries)


def stamp_step(
    sessions: list[Session], entries: dict, hud: bool, log: Log, dry_run: bool
) -> None:
    """Mark the sessions that have been through every step as refreshed."""
    calibration = read_calibration()
    masks = read_controllable()
    done = []
    for session in sessions:
        entry = entries.get(session.name, {})
        complete = (
            calibrated(calibration.get(session.name, {}))
            and all(
                masks.get(session.name, {}).get(seg.video.name, {}).get("method")
                == controllable.METHOD_VERSION
                for seg in session.segments
            )
            and (not hud or entry.get("hud", {}).get("method") == HUD_METHOD)
            and entry.get("turn", {}).get("method") == turn_fit.METHOD_VERSION
        )
        if complete and "refreshed" not in entry:
            done.append(session.name)
            if not dry_run:
                entry["refreshed"] = now()
    if done:
        log(f"refreshed: {' '.join(done)}")
        if not dry_run:
            write_json(SESSIONS_FILE, entries)


def assign_sessions(
    jobs: list[str], previous: dict[str, str], share: float = HOLDOUT_SHARE
) -> dict[str, str]:
    """Which job sessions validate in session mode: those already assigned
    keep their part; the others, in name order (start time), validate
    whenever the held-out sessions are fewer than ``share`` of the sessions
    assigned so far, so about every fifth session is held out and the
    share holds as sessions are added.

    Args:
        jobs: job session names, sorted.
        previous: part (``train``, ``val`` or ``test``) of the sessions an
            earlier split assigned.
    """
    assigned = {name: previous[name] for name in jobs if name in previous}
    for name in jobs:
        if name in assigned:
            continue
        held_out = sum(part != "train" for part in assigned.values())
        total = len(assigned) + 1
        assigned[name] = "val" if held_out < round(share * total) else "train"
    return assigned


def previous_parts(splits: dict | None) -> dict[str, str]:
    """Each session's part in an earlier session-mode split (empty for a
    time split, whose sessions are in every part)."""
    if splits is None or splits.get("mode") != "session":
        return {}
    return {r.session: part for part in PARTS for r in splits[part]}


def split_step(
    sessions: list[Session], entries: dict, root: Path, log: Log, dry_run: bool
) -> dict:
    """Step 4: the split, rewritten with a new version when it changes."""
    log.step("Splits")
    segments = [
        (s.name, seg.video.name, decodable_frames(seg))
        for s in sessions
        for seg in s.segments
    ]
    practice = practice_sessions(entries)
    jobs = sorted(s.name for s in sessions if s.name not in practice)
    previous = read_splits(SPLITS_FILE) if SPLITS_FILE.is_file() else None
    if len(jobs) >= SESSION_MODE_JOBS:
        mode = "session"
        parts = assign_sessions(jobs, previous_parts(previous))
        val = sorted(n for n, part in parts.items() if part == "val")
        test = sorted(n for n, part in parts.items() if part == "test")
        split = session_split(segments, val, test)
        log(
            f"session mode ({len(jobs)} job sessions, {len(practice)} practice): "
            f"{len(val)} held out: {' '.join(val)}"
        )
    else:
        mode = "time"
        split = time_split(segments, CLIP_LEN)
        log(
            f"time mode: {len(jobs)} job sessions of {SESSION_MODE_JOBS} needed to "
            f"hold out whole sessions ({len(practice)} practice)"
        )
    for part in PARTS:
        frames = sum(len(r) for r in split[part])
        log(f"  {part:5} {frames:7} frames ({frames / 30 / 60:5.1f} min at 30 fps)")
    changed = previous is None or previous["mode"] != mode
    changed = changed or any(previous[part] != split[part] for part in PARTS)
    version = previous.get("version", 0) if previous else 0
    if changed:
        version += 1
        log(
            f"ranges changed: {'writing' if not dry_run else 'would write'} version {version}"
        )
    elif previous is not None and "version" not in previous:
        version = 1
        log(
            f"ranges unchanged; {'numbering' if not dry_run else 'would number'} it version 1"
        )
    else:
        log(f"unchanged (version {version})")
    if not dry_run and (
        changed or (previous is not None and "version" not in previous)
    ):
        write_splits(SPLITS_FILE, split, root.resolve(), mode, CLIP_LEN, version)
    return {"mode": mode, "version": version} | split


def training_steps(train_frames: int) -> int:
    """Steps for :data:`EPOCHS` passes over ``train_frames`` at
    :data:`~agentzero.idm.train.BATCH` clips of :data:`CLIP_LEN` frames per
    step, within :data:`MIN_STEPS` and :data:`MAX_STEPS`."""
    wanted = round(EPOCHS * train_frames / (BATCH * CLIP_LEN))
    return int(min(MAX_STEPS, max(MIN_STEPS, wanted)))


def gpu_busy() -> str | None:
    """A compute process holding :data:`GPU_BUSY_MIB` or more, or None."""
    try:
        result = subprocess.run(
            ["nvidia-smi", "--query-compute-apps=pid,process_name,used_memory"]
            + ["--format=csv,noheader,nounits"],
            capture_output=True,
            text=True,
            check=True,
        )
    except OSError, subprocess.CalledProcessError:
        return None
    for line in result.stdout.splitlines():
        pid, name, used = (part.strip() for part in line.split(",", 2))
        if used.isdigit() and int(used) >= GPU_BUSY_MIB and int(pid) != os.getpid():
            return f"{name} (pid {pid}) holds {used} MiB of the GPU"
    return None


def machine_state() -> str:
    """GPU memory and utilisation, and available RAM, for the log."""
    gpu = "no nvidia-smi"
    try:
        out = subprocess.run(
            ["nvidia-smi", "--query-gpu=memory.used,memory.total,utilization.gpu"]
            + ["--format=csv,noheader,nounits"],
            capture_output=True,
            text=True,
            check=True,
        ).stdout.strip()
        used, total, util = (p.strip() for p in out.split(","))
        gpu = f"GPU {used}/{total} MiB used, {util}% busy"
    except OSError, subprocess.CalledProcessError, ValueError:
        pass
    ram = ""
    try:
        for line in Path("/proc/meminfo").read_text().splitlines():
            if line.startswith("MemAvailable:"):
                ram = f"; {int(line.split()[1]) / 2**20:.1f} GiB RAM available"
    except OSError:
        pass
    return gpu + ram


def guard_gpu(recording: list[Path], log: Log) -> None:
    """Refuse GPU work while the studio records or another job runs."""
    log(machine_state())
    if recording:
        raise SystemExit(
            "the studio is recording "
            + " ".join(p.name for p in recording)
            + "; no GPU work until it stops"
        )
    busy = gpu_busy()
    if busy:
        raise SystemExit(f"{busy}; one GPU job at a time")


def run_logged(command: list[str], log: Log, log_file: Path | None = None) -> None:
    """Run a command, printing its output line by line (and into
    ``log_file``); raise on failure."""
    log("  $ " + shlex.join(command))
    sink = log_file.open("a") if log_file else None
    with subprocess.Popen(
        command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True
    ) as process:
        for line in process.stdout:
            print("    " + line.rstrip(), flush=True)
            if sink:
                sink.write(line)
    if sink:
        sink.close()
    if process.returncode:
        raise SystemExit(f"{command[2]} failed with code {process.returncode}")


def prediction_file(out_dir: Path, run: str, session: Session, segment) -> Path:
    """Where a run's predictions of a segment go (as ``agentzero-predict``
    names them)."""
    name = session.name
    if len(session.segments) > 1:
        name += f"-{segment.video.stem}"
    return out_dir / run / f"{name}.pred.jsonl"


def predict_step(
    sessions: list[Session],
    runs: list[tuple[str, Path]],
    out_dir: Path,
    recording: list[Path],
    log: Log,
    dry_run: bool,
) -> None:
    """Label every segment with each run's checkpoint, where not yet done."""
    todo = [
        (run, checkpoint, session, segment)
        for run, checkpoint in runs
        for session in sessions
        for segment in session.segments
        if not prediction_file(out_dir, run, session, segment).is_file()
    ]
    if not todo:
        log("every segment labelled by " + ", ".join(run for run, _ in runs))
        return
    log(
        f"{len(todo)} segments to label: "
        + ", ".join(f"{run}:{s.name}" for run, _, s, _ in todo)
    )
    if dry_run:
        return
    guard_gpu(recording, log)
    for run, checkpoint, session, segment in todo:
        out = prediction_file(out_dir, run, session, segment)
        out.parent.mkdir(parents=True, exist_ok=True)
        command = [sys.executable, "-m", "agentzero.idm.predict", str(session.path)]
        command += ["--checkpoint", str(checkpoint), "--segment", segment.video.name]
        command += ["-o", str(out)]
        started = time.time()
        log("  $ " + shlex.join(command))
        result = subprocess.run(command, capture_output=True, text=True, check=False)
        if result.returncode:
            raise SystemExit(f"prediction failed:\n{result.stderr[-2000:]}")
        log(f"    {out} ({time.time() - started:.0f} s)")


def collect(
    sessions: dict[str, Session],
    ranges: list[FrameRange],
    predictions: Callable[[Session, object], Path] | None,
) -> tuple[dict, dict, np.ndarray]:
    """Truth, prediction and mask over the frames of ``ranges``, as
    :func:`agentzero.idm.evaluate.evaluate` takes them; ``predictions``
    names a run's labels file for a segment, or None for the constant
    prediction (no buttons, sticks at rest, gyro at its bias, no turn)."""
    truth_parts, predicted_parts, masks = [], [], []
    for r in ranges:
        session = sessions[r.session]
        segment = session.segment(r.segment)
        frames = decodable_frames(segment)
        truth, bias = truth_arrays(session, segment, frames)
        mask = segment.actions.mask[:frames].copy()
        mask &= controllable_mask(session.name, segment.video.name, frames)
        chosen = np.zeros(frames, bool)
        chosen[r.start : r.stop] = True
        mask &= chosen
        if predictions is None:
            predicted = {
                "buttons": np.zeros((frames, len(BUTTON_NAMES)), bool),
                "sticks": np.full((frames, 4), STICK_CENTER, np.float32),
                "gyro": np.zeros((frames, 3), np.float32),
                "turn": np.full((frames, 2), np.nan, np.float32),
            }
        else:
            predicted = label_arrays(read_labels(predictions(session, segment)), frames)
            predicted["gyro"] = predicted["gyro"] - bias
            mask &= predicted["present"]
        truth_parts.append(truth)
        predicted_parts.append(
            {k: predicted[k] for k in ("buttons", "sticks", "gyro", "turn")}
        )
        masks.append(mask)

    def join(parts):
        return {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}

    return join(truth_parts), join(predicted_parts), np.concatenate(masks)


def table_rows(columns: dict[str, dict]) -> list[tuple[str, list[str]]]:
    """Rows of the eval table: a signal and its value in each column
    (:func:`evaluate`'s metrics)."""

    def fmt(value, digits=2):
        return "—" if value is None else f"{value:.{digits}f}"

    def summary(key, digits=2):
        return [fmt(m["summary"].get(key), digits) for m in columns.values()]

    rows = [
        ("counted frames", [str(m["frames"]) for m in columns.values()]),
        ("gyro r pitch", summary("gyro_corr_pitch")),
        ("gyro r yaw", summary("gyro_corr_yaw")),
        ("right stick x r", summary("right_stick_x_corr")),
        ("left stick x r", [fmt(m["sticks"]["lx"]["corr"]) for m in columns.values()]),
        ("left stick y r", [fmt(m["sticks"]["ly"]["corr"]) for m in columns.values()]),
        ("turn x r (head)", summary("turn_corr_x")),
        ("turn x r (gyro+stick)", summary("turn_corr_x_components")),
        ("turn y r (head)", summary("turn_corr_y")),
        ("turn y r (gyro+stick)", summary("turn_corr_y_components")),
        ("gyro MAE pitch+yaw (deg/frame)", summary("gyro_mae", 3)),
        (
            "turn x MAE (head, px/frame)",
            [fmt(m.get("turn", {}).get("x", {}).get("mae")) for m in columns.values()],
        ),
    ]
    buttons = [
        name
        for name in BUTTON_NAMES
        if any(
            m["buttons"].get(name, {}).get("frames", {}).get("actual", 0) >= MIN_PRESSED
            for m in columns.values()
        )
    ]
    for kind in ("frames", "onsets"):
        for name in buttons:
            rows.append(
                (
                    f"{kind[:-1]} F1 {name.upper()}",
                    [
                        fmt(m["buttons"].get(name, {}).get(kind, {}).get("f1", 0.0))
                        for m in columns.values()
                    ],
                )
            )
    rows.append(("button F1 (mean over pressed)", summary("button_f1")))
    rows.append(("onset F1 (mean over pressed)", summary("onset_f1")))
    # Effect-aware scores (agentzero.idm.evaluate.effect_metrics)
    for name in buttons:
        rows.append(
            (
                f"press F1 {name.upper()} (merged bursts)",
                [
                    fmt(
                        m.get("effect", {})
                        .get("buttons", {})
                        .get(name, {})
                        .get("presses", {})
                        .get("f1", 0.0)
                    )
                    for m in columns.values()
                ],
            )
        )
    rows += [
        ("frame F1 ±2 frames (mean over pressed)", summary("frame_f1_tolerant")),
        ("onset F1 ±4 frames (mean over pressed)", summary("onset_f1_wide")),
        ("press F1, merged bursts (mean over pressed)", summary("press_f1")),
        ("hold IoU (ZR, ZL)", summary("hold_iou")),
        ("turn x r over 0.5 s (head)", summary("turn_corr_x_500ms")),
        ("turn x r over 0.5 s (gyro+stick)", summary("turn_corr_x_500ms_components")),
        ("turn x error over 0.5 s (head)", summary("turn_error_x_500ms")),
        ("turn y r over 0.5 s (head)", summary("turn_corr_y_500ms")),
        ("turn y error over 0.5 s (head)", summary("turn_error_y_500ms")),
    ]
    return rows


def markdown_table(header: list[str], rows: list[tuple[str, list[str]]]) -> str:
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    lines += ["| " + " | ".join([name, *values]) + " |" for name, values in rows]
    return "\n".join(lines)


def eval_step(
    sessions: dict[str, Session],
    splits: dict,
    runs: list[str],
    out_dir: Path,
    runs_dir: Path,
    log: Log,
) -> None:
    """Write ``out/<run>/eval.md`` and ``eval.json``: validation scores per
    signal for a constant prediction, the baseline and the new run, and the
    new run's scores per session."""
    run = runs[-1]
    ranges = splits["val"]
    columns = {"constant": collect(sessions, ranges, None)}
    for name in runs:
        columns[name] = collect(
            sessions, ranges, lambda s, seg, n=name: prediction_file(out_dir, n, s, seg)
        )
    metrics = {name: evaluate(*parts, effect=True) for name, parts in columns.items()}
    per_session = {}
    for session_name in sorted({r.session for r in ranges}):
        own = [r for r in ranges if r.session == session_name]
        per_session[session_name] = evaluate(
            *collect(
                sessions, own, lambda s, seg: prediction_file(out_dir, run, s, seg)
            ),
            effect=True,
        )
    step = None
    args_file = runs_dir / run / "args.json"
    try:
        import torch

        step = torch.load(
            runs_dir / run / "best.pt", map_location="cpu", weights_only=False
        )["step"]
    except OSError, KeyError, ImportError:
        pass
    lines = [
        f"# IDM {run}: validation scores",
        "",
        (
            f"Split: splits.json version {splits['version']}, mode {splits['mode']}; "
            "counted frames are validation frames with controller reports where "
            "the game follows the controller (controllable.json) and a prediction."
        ),
        f"Checkpoint: {runs_dir / run / 'best.pt'}"
        + (f" (step {step})" if step is not None else "")
        + (f", recipe in {args_file}" if args_file.is_file() else "")
        + ".",
        (
            "Constant: no buttons, sticks at rest, gyro at its bias, no turn (its "
            "correlations are 0 by definition)."
        ),
    ]
    if len(runs) > 1:
        lines.append(
            f"{', '.join(runs[:-1])}: trained on an earlier split; frames now in "
            "validation may have been in its training."
        )
    lines += ["", markdown_table(["signal", *metrics], table_rows(metrics)), ""]
    lines += [f"## {run} per session", ""]
    rows = []
    for name, m in per_session.items():
        s = m["summary"]
        rows.append(
            (
                name,
                [
                    str(m["frames"]),
                    f"{s['button_f1']:.2f}",
                    f"{s['onset_f1']:.2f}",
                    f"{s['gyro_corr_pitch']:.2f}",
                    f"{s['gyro_corr_yaw']:.2f}",
                    f"{s['right_stick_x_corr']:.2f}",
                    f"{s.get('turn_corr_x', 0.0):.2f}",
                    f"{s.get('turn_corr_y', 0.0):.2f}",
                ],
            )
        )
    header = ["session", "counted", "button F1", "onset F1", "pitch r", "yaw r"]
    header += ["right stick x r", "turn x r", "turn y r"]
    lines += [markdown_table(header, rows), ""]
    text = "\n".join(lines)
    (out_dir / run).mkdir(parents=True, exist_ok=True)
    (out_dir / run / "eval.md").write_text(text)
    (out_dir / run / "eval.json").write_text(
        json.dumps(
            {"splits_version": splits["version"], "pooled": metrics}
            | {"per_session": per_session},
            indent=2,
        )
        + "\n"
    )
    for line in text.splitlines():
        log("  " + line)
    log(f"written {out_dir / run / 'eval.md'} and eval.json")


def train_step(
    args: argparse.Namespace,
    sessions: list[Session],
    splits: dict,
    recording: list[Path],
    log: Log,
) -> None:
    """Step 5: train, label every session, write the eval table."""
    log.step(f"Training {args.run}")
    run_dir = args.runs_dir / args.run
    train_frames = sum(len(r) for r in splits["train"])
    steps = args.steps or training_steps(train_frames)
    command = [sys.executable, "-m", "agentzero.idm.train"]
    command += ["--splits", str(SPLITS_FILE), "--out", str(run_dir)]
    command += ["--steps", str(steps), *RECIPE]
    log(
        f"{train_frames} training frames ({train_frames / 30 / 60:.1f} min): "
        f"{steps} steps ({EPOCHS} passes, within {MIN_STEPS} and {MAX_STEPS})"
        + (" from --steps" if args.steps else "")
    )
    if (run_dir / "best.pt").is_file():
        log(
            f"{run_dir}/best.pt exists: training skipped (name a new --run to train again)"
        )
    elif args.dry_run:
        log("  would run: " + shlex.join(command))
    else:
        guard_gpu(recording, log)
        run_dir.mkdir(parents=True, exist_ok=True)
        started = time.time()
        run_logged(command, log, run_dir / "train.log")
        log(f"trained in {(time.time() - started) / 60:.0f} min; {run_dir}")
        (run_dir / "refresh.json").write_text(
            json.dumps({"splits_version": splits["version"], "steps": steps}, indent=2)
            + "\n"
        )

    log.step("Predictions")
    runs = []
    baseline = args.runs_dir / args.baseline / "best.pt"
    if args.baseline and baseline.is_file():
        runs.append((args.baseline, baseline))
    elif args.baseline:
        log(f"no baseline checkpoint {baseline}; comparing with the constant only")
    runs.append((args.run, run_dir / "best.pt"))
    if not args.dry_run and not (run_dir / "best.pt").is_file():
        raise SystemExit(f"no checkpoint {run_dir / 'best.pt'}")
    predict_step(sessions, runs, args.out_dir, recording, log, args.dry_run)

    log.step("Evaluation")
    if args.dry_run:
        log(f"would write {args.out_dir / args.run}/eval.md and eval.json")
        return
    eval_step(
        {s.name: s for s in sessions},
        splits,
        [run for run, _ in runs],
        args.out_dir,
        args.runs_dir,
        log,
    )


def main() -> None:
    """Command line entry point."""
    parser = argparse.ArgumentParser(
        description="Take new recordings through calibration, masks, tags and "
        "splits, and optionally train."
    )
    parser.add_argument("--root", type=Path, default=DATASET, help="session folders")
    parser.add_argument(
        "--dry-run", action="store_true", help="say what would be done, change nothing"
    )
    parser.add_argument("--train", action="store_true", help="also train and evaluate")
    parser.add_argument("--run", default=RUN, help="name of the run to train")
    parser.add_argument("--steps", type=int, help="training steps (default: by data)")
    parser.add_argument(
        "--baseline", default=BASELINE, help="run to compare with ('' for none)"
    )
    parser.add_argument("--runs-dir", type=Path, default=ROOT / "runs")
    parser.add_argument("--out-dir", type=Path, default=ROOT / "out")
    parser.add_argument(
        "--gameplay-vision", type=Path, default=GAMEPLAY_VISION, help="HUD reader"
    )
    parser.add_argument(
        "--no-proxy",
        action="store_true",
        help="no 360p proxies of larger recordings (decode them at source size)",
    )
    args = parser.parse_args()
    if not args.dry_run:
        yield_to_desktop()
    log = Log(None if args.dry_run else LOG_FILE)
    log(
        ("DRY RUN: " if args.dry_run else "")
        + f"agentzero-refresh over {args.root}"
        + (f", training {args.run}" if args.train else "")
    )

    paths = find_sessions(args.root)
    lines = fresh_lines(args.root, paths)
    log(
        f"{len(lines)} of {len(paths)} sessions as the lab's {INDEX_FILE} "
        f"(version {INDEX_VERSION}) has them; the others' session.json read"
    )
    recording = [p for p in paths if is_recording(p, lines.get(p.name))]
    bots = [p for p in paths if p not in recording and is_bot_run(p, lines.get(p.name))]
    consoles = [
        p
        for p in paths
        if p not in recording and p not in bots and is_emulator(p, lines.get(p.name))
    ]
    paths = [p for p in paths if p not in recording and p not in bots and p not in consoles]
    entries = read_sessions()
    # Only sessions not refreshed yet are read: a controller file is tens of MB
    idle = [
        p
        for p in paths
        if entries.get(p.name, {}).get("idle_controller")
        or ("refreshed" not in entries.get(p.name, {}) and is_idle_controller(p))
    ]
    paths = [p for p in paths if p not in idle]
    new = [p.name for p in paths if "refreshed" not in entries.get(p.name, {})]
    log(f"{len(paths)} sessions, {len(new)} new: {' '.join(new) or 'none'}")
    for path in recording:
        log(f"  {path.name} is still recording: left alone")
    for path in bots:
        log(f"  {path.name} is a run of the policy: tagged bot, left out")
        entries.setdefault(path.name, {})["bot"] = True
    for path in consoles:
        log(f"  {path.name} was recorded on the software console: tagged emulator, left out")
        entries.setdefault(path.name, {})["emulator"] = True
    for path in idle:
        log(
            f"  {path.name}: its controller lay idle (played with another one): "
            "tagged idle_controller, left out"
        )
        entries.setdefault(path.name, {})["idle_controller"] = True
    if (bots or consoles or idle) and not args.dry_run:
        write_json(SESSIONS_FILE, entries)
    if not paths:
        raise SystemExit("no finished sessions")

    proxy_step(paths, lines, log, args.dry_run, not args.no_proxy)
    calibration_step(paths, lines, log, args.dry_run)
    # Loaded after calibration so the delays apply
    sessions = [
        load_session(p, info=lines[p.name].info if p.name in lines else None)
        for p in paths
    ]
    mask_step(sessions, log, args.dry_run)
    hud_step(sessions, entries, args.gameplay_vision, log, args.dry_run)
    turn_step(sessions, entries, log, args.dry_run)
    stamp_step(sessions, entries, args.gameplay_vision.is_file(), log, args.dry_run)
    splits = split_step(sessions, entries, args.root, log, args.dry_run)
    if args.train:
        train_step(args, sessions, splits, recording, log)
    log("done")


if __name__ == "__main__":
    main()
