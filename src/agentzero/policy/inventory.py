"""What data the policy has to learn from: hours, not guesses.

Two sources are counted:

- **The player's own sessions** under the dataset root, which carry the
  true controller input: their length, the frames the game follows the
  controller in (``controllable.json``), the time spent inside waves (the HUD
  reader's wave table in ``sessions.json``), whether each is a job or the
  lobby's practice area, and which part of ``splits.json`` it belongs to.
  Only job sessions teach a policy; practice sessions train the IDM alone.
  With ``--presses``, also each button's presses and held frames, per kind
  of session, over the frames that count (it reads every controller log):
  how rare the special (the right stick's click) and the d-pad signals are.
- **Videos of other players on disk**: the #vod-review corpus
  (``<knowledge>/corpus/vod-review.jsonl``, one reviewed VOD per line) and
  every video file under ``<knowledge>/media`` (YouTube downloads and
  Discord attachments), by count, hours, resolution, frame rate and game era.
  These are *not* policy data (most of those players are weaker than the
  user); they are counted to show what the IDM could label and to size the
  labelling pipeline for the top-player corpus that does not exist yet.

Nothing is written; ``--json`` saves the numbers.

Usage::

    uv run agentzero-inventory [--root DATASET] [--knowledge KNOWLEDGE]
        [--splits splits.json] [--presses] [--json inventory.json]
"""

import argparse
import json
import subprocess
from collections import Counter
from pathlib import Path

import numpy as np

from agentzero.data.controllable import controllable_mask, read_controllable
from agentzero.data.controller import BUTTON_NAMES
from agentzero.data.dataset import decodable_frames
from agentzero.data.session import (
    find_sessions,
    header_frame_count,
    load_session,
    read_sessions,
)
from agentzero.refresh import DATASET, is_recording

KNOWLEDGE = DATASET.parent / "Knowledge"
"""Cuttlefish's knowledge folder, next to the dataset."""

VIDEO_SUFFIXES = {".mp4", ".webm", ".mkv", ".mov"}
"""File types counted as videos under ``<knowledge>/media``."""


def probe(path: Path) -> dict:
    """Duration (s), height, width and frame rate of a video file's first
    video stream; zeros when ffprobe cannot read it."""
    try:
        result = subprocess.run(
            ["ffprobe", "-v", "error", "-select_streams", "v:0"]
            + ["-show_entries", "stream=width,height,r_frame_rate:format=duration"]
            + ["-of", "json", str(path)],
            capture_output=True,
            text=True,
            check=True,
        )
        info = json.loads(result.stdout)
        stream = info["streams"][0]
        num, den = stream["r_frame_rate"].split("/")
        return {
            "duration_s": float(info["format"].get("duration", 0.0)),
            "height": int(stream["height"]),
            "width": int(stream["width"]),
            "fps": int(num) / int(den) if int(den) else 0.0,
        }
    except OSError, subprocess.CalledProcessError, KeyError, IndexError, ValueError:
        return {"duration_s": 0.0, "height": 0, "width": 0, "fps": 0.0}


def session_rows(root: Path, splits: dict | None) -> list[dict]:
    """One row per finished session under ``root``: frames, seconds,
    controllable seconds, seconds inside waves, kind (``job``, ``practice``
    or ``untagged``) and split part."""
    tags = read_sessions()
    masks = read_controllable()
    parts = {}
    for part in ("train", "val", "test"):
        for r in (splits or {}).get(part, []):
            parts[r["session"]] = part
    rows = []
    for path in find_sessions(root):
        if is_recording(path):
            continue
        info = json.loads((path / "session.json").read_text())
        fps = info["video"].get("fps") or 30.0
        entry = tags.get(path.name, {})
        frames = controllable = 0
        for segment in info["video"]["segments"]:
            if segment.get("start_unix_ms") is None:
                continue
            mask = masks.get(path.name, {}).get(segment["file"], {})
            count = mask.get("frames") or header_frame_count(
                path / segment["file"], fps
            )
            count = count or 0
            ignored = sum(stop - start for start, stop in mask.get("ignored", []))
            frames += count
            controllable += count - ignored
        waves = entry.get("hud", {}).get("waves", {})
        wave_s = sum(w["end_s"] - w["start_s"] for ws in waves.values() for w in ws)
        kind = "untagged"
        if "practice" in entry:
            kind = "practice" if entry["practice"] else "job"
        rows.append(
            {
                "session": path.name,
                "kind": kind,
                "part": parts.get(path.name),
                "frames": frames,
                "seconds": frames / fps,
                "controllable_s": controllable / fps,
                "wave_s": wave_s,
                "waves": sum(len(ws) for ws in waves.values()),
                "settings": entry.get("game_settings"),
            }
        )
    return rows


def media_rows(knowledge: Path) -> list[dict]:
    """One row per video file under ``<knowledge>/media``, probed, with its
    game era from the corpus when a reviewed VOD points at it."""
    eras = {}
    corpus = knowledge / "corpus" / "vod-review.jsonl"
    if corpus.is_file():
        for line in corpus.read_text().splitlines():
            row = json.loads(line)
            if local := row.get("video", {}).get("local"):
                eras[local] = row.get("game")
    rows = []
    for path in sorted((knowledge / "media").rglob("*")):
        if path.suffix.lower() not in VIDEO_SUFFIXES or not path.is_file():
            continue
        relative = str(path.relative_to(knowledge))
        rows.append(
            {
                "file": relative,
                "source": path.relative_to(knowledge / "media").parts[0],
                "era": eras.get(relative),
            }
            | probe(path)
        )
    return rows


def corpus_summary(knowledge: Path) -> dict:
    """Counts of the #vod-review corpus: VODs, by era and kind, and how many
    have their video on disk."""
    corpus = knowledge / "corpus" / "vod-review.jsonl"
    if not corpus.is_file():
        return {"vods": 0}
    rows = [json.loads(line) for line in corpus.read_text().splitlines() if line]
    on_disk = [
        r
        for r in rows
        if (local := r.get("video", {}).get("local")) and (knowledge / local).is_file()
    ]
    return {
        "vods": len(rows),
        "by_era": dict(Counter(r.get("game") for r in rows)),
        "by_kind": dict(Counter(r.get("video", {}).get("kind") for r in rows)),
        "on_disk": len(on_disk),
        "on_disk_by_era": dict(Counter(r.get("game") for r in on_disk)),
    }


def hours(seconds: float) -> str:
    return f"{seconds / 3600:.2f} h"


def press_counts(
    buttons: np.ndarray, mask: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Presses (the first frame of each press) and held frames of each
    button, over the frames in ``mask``.

    Args:
        buttons: bool ``[F, 22]``.
        mask: bool ``[F]``, frames that count.

    Returns:
        int ``[22]`` presses and int ``[22]`` held frames.
    """
    before = np.zeros_like(buttons)
    before[1:] = buttons[:-1]
    onsets = buttons & ~before
    return onsets[mask].sum(0), buttons[mask].sum(0)


def press_summary(root: Path, rows: list[dict]) -> dict:
    """Presses and held frames of each button per kind of session, over the
    frames with a controller report where the game follows the controller.

    Args:
        root: the dataset root.
        rows: :func:`session_rows`' rows (their ``session`` and ``kind``).

    Returns:
        ``{kind: {"frames": n, "buttons": {name: {"presses", "held"}}}}``,
        buttons never held left out.
    """
    masks = read_controllable()
    totals = {}
    for row in rows:
        total = totals.setdefault(
            row["kind"],
            {"frames": 0, "presses": np.zeros(len(BUTTON_NAMES), int), "held": 0},
        )
        for segment in load_session(root / row["session"]).segments:
            frames = decodable_frames(segment)
            actions = segment.actions
            mask = actions.mask[:frames] & controllable_mask(
                row["session"], segment.video.name, frames, masks
            )
            presses, held = press_counts(actions.buttons[:frames], mask)
            total["frames"] += int(mask.sum())
            total["presses"] = total["presses"] + presses
            total["held"] = total["held"] + held
    return {
        kind: {
            "frames": total["frames"],
            "buttons": {
                name: {"presses": int(p), "held": int(h)}
                for name, p, h in zip(BUTTON_NAMES, total["presses"], total["held"])
                if h
            },
        }
        for kind, total in totals.items()
    }


def summarize(sessions: list[dict], media: list[dict], corpus: dict) -> dict:
    """Totals of :func:`session_rows` and :func:`media_rows`."""
    by_kind = {}
    for row in sessions:
        total = by_kind.setdefault(
            row["kind"],
            {"sessions": 0, "seconds": 0.0, "controllable_s": 0.0, "wave_s": 0.0},
        )
        total["sessions"] += 1
        for key in ("seconds", "controllable_s", "wave_s"):
            total[key] += row[key]
    job_parts = {}
    for row in sessions:
        if row["kind"] == "job":
            part = job_parts.setdefault(
                row["part"] or "none", {"sessions": 0, "wave_s": 0.0, "seconds": 0.0}
            )
            part["sessions"] += 1
            part["wave_s"] += row["wave_s"]
            part["seconds"] += row["seconds"]
    by_source = {}
    for row in media:
        total = by_source.setdefault(row["source"], {"files": 0, "seconds": 0.0})
        total["files"] += 1
        total["seconds"] += row["duration_s"]
    return {
        "own_by_kind": by_kind,
        "own_jobs_by_part": job_parts,
        "media_by_source": by_source,
        "media_by_era": {
            str(era): sum(r["duration_s"] for r in media if r["era"] == era)
            for era in sorted({r["era"] for r in media}, key=str)
        },
        "media_by_height": dict(Counter(r["height"] for r in media)),
        "media_by_fps": dict(Counter(round(r["fps"]) for r in media)),
        "media_below_360p": sum(1 for r in media if 0 < r["height"] < 360),
        "media_unreadable": sum(1 for r in media if r["duration_s"] == 0),
        "corpus": corpus,
    }


def print_report(sessions: list[dict], summary: dict) -> None:
    """Print the tables."""
    print("Own sessions (true controller input)")
    print(
        f"{'session':22} {'kind':9} {'part':5} {'length':>8} "
        f"{'control.':>8} {'in waves':>8} {'waves':>5}"
    )
    for row in sessions:
        print(
            f"{row['session']:22} {row['kind']:9} {row['part'] or '-':5} "
            f"{row['seconds'] / 60:7.1f}m {row['controllable_s'] / 60:7.1f}m "
            f"{row['wave_s'] / 60:7.1f}m {row['waves']:5}"
        )
    print()
    for kind, total in summary["own_by_kind"].items():
        print(
            f"{kind:9} {total['sessions']:3} sessions  {hours(total['seconds'])} "
            f"recorded, {hours(total['controllable_s'])} controllable, "
            f"{hours(total['wave_s'])} inside waves"
        )
    for part, total in summary["own_jobs_by_part"].items():
        print(
            f"jobs in {part:5} {total['sessions']:3} sessions  "
            f"{hours(total['seconds'])} recorded, {hours(total['wave_s'])} in waves"
        )
    print("\nOther players' videos on disk (no controller input)")
    for source, total in summary["media_by_source"].items():
        print(f"{source:9} {total['files']:4} files  {hours(total['seconds'])}")
    print(
        "by era: "
        + ", ".join(f"{era} {hours(s)}" for era, s in summary["media_by_era"].items())
    )
    print(f"by height: {summary['media_by_height']}")
    print(f"by frame rate: {summary['media_by_fps']}")
    print(
        f"below 360p (the IDM refuses them): {summary['media_below_360p']}, "
        f"unreadable: {summary['media_unreadable']}"
    )
    corpus = summary["corpus"]
    print(
        f"#vod-review corpus: {corpus['vods']} VODs {corpus.get('by_era')}, "
        f"{corpus.get('on_disk', 0)} with the video on disk "
        f"{corpus.get('on_disk_by_era')}"
    )
    print("\nTop players' videos: none yet (sources to be named by the user)")
    for kind, total in summary.get("presses", {}).items():
        minutes = total["frames"] / 30 / 60
        print(f"\nPresses in {kind} sessions ({minutes:.1f} minutes that count)")
        buttons = sorted(total["buttons"].items(), key=lambda kv: -kv[1]["held"])
        for name, counts in buttons:
            print(
                f"{name:8} {counts['presses']:6} presses "
                f"({counts['presses'] / minutes:5.2f} a minute), held "
                f"{counts['held'] / total['frames']:6.2%} of frames"
            )


def main() -> None:
    """Command line entry point."""
    parser = argparse.ArgumentParser(description="Count the policy's data.")
    parser.add_argument("--root", type=Path, default=DATASET, help="sessions")
    parser.add_argument("--knowledge", type=Path, default=KNOWLEDGE)
    parser.add_argument("--splits", type=Path, default=Path("splits.json"))
    parser.add_argument(
        "--presses", action="store_true", help="count presses (reads every log)"
    )
    parser.add_argument("--json", type=Path, help="also write the numbers here")
    args = parser.parse_args()
    splits = json.loads(args.splits.read_text()) if args.splits.is_file() else None
    sessions = session_rows(args.root, splits)
    media = media_rows(args.knowledge) if args.knowledge.is_dir() else []
    corpus = corpus_summary(args.knowledge)
    summary = summarize(sessions, media, corpus)
    if args.presses:
        summary["presses"] = press_summary(args.root, sessions)
    print_report(sessions, summary)
    if args.json:
        args.json.write_text(
            json.dumps(
                {"summary": summary, "sessions": sessions, "media": media}, indent=2
            )
            + "\n"
        )


if __name__ == "__main__":
    main()
