"""Gate 1's detection half (G1a, ``src/agentone/perception.md``) scored on
boxes people made or checked only: the held-out sessions' boxes of the
annotations (:func:`agentzero.detect.data.split_frames` with
:data:`HELD_OUT`) and the verified frames (:mod:`agentzero.detect.verified`).

Per class: the recall at precision 0.8 and AP50 against its target
(:data:`TARGETS`), the held-out boxes and how many sources (sessions,
videos) they come from. A class is measured with at least
:data:`MIN_BOXES` boxes from :data:`MIN_SOURCES` sources; it passes when
both numbers reach their targets, fails when one does not, and is
unmeasured otherwise (no evidence is not a pass). Beside them, the
precision and recall at the score a detector would ship with
(``--threshold``, :data:`SHIP_SCORE`), and with ``--speed`` the frames a
second it runs at (:func:`speed`).

Usage::

    uv run python -m agentzero.detect.gate --checkpoint runs/agentone/perception/det-a/last
"""

import argparse
import dataclasses
import json
import time
from collections import defaultdict
from pathlib import Path

import torch

from agentzero.detect import data
from agentzero.detect.metrics import evaluate
from agentzero.detect.model import (
    SIZE,
    load_model,
    model_classes,
    postprocess,
    prepare,
    use_tf32,
)
from agentzero.detect.pseudo import USER_HELD_OUT
from agentzero.detect.train import detect_all, make_loader
from agentzero.detect.verified import OUT as VERIFIED

HELD_OUT = list(USER_HELD_OUT)

MIN_BOXES = 20
MIN_SOURCES = 3

SHIP_SCORE = 0.5
"""The score from which a detection counts as found, for the precision and
recall a detector ships with."""

TARGETS = {
    "steelhead": (0.7, 0.6),
    "flyfish": (0.7, 0.6),
    "stinger": (0.7, 0.6),
    "drizzler": (0.7, 0.6),
    "drizzler_torpedo": (0.7, 0.6),
    "scrapper": (0.7, 0.6),
    "maws": (0.6, 0.5),
    "steel_eel": (0.7, 0.6),
    "big_shot": (0.6, 0.5),
    "big_shot_cannon": (0.8, 0.7),
    "fish_stick": (0.6, 0.5),
    "flipper_flopper": (0.6, 0.5),
    "slammin_lid": (0.6, 0.5),
    "griller": (0.6, 0.5),
    "mudmouth": (0.6, 0.5),
    "gold_mudmouth": (0.6, 0.5),
    "goldie": (0.7, 0.6),
    "golden_egg": (0.7, 0.6),
    "basket": (0.9, 0.8),
    "player": (0.7, 0.6),
    "dead_player": (0.7, 0.6),
    "snatcher": (0.6, 0.5),
    "smallfry": (0.5, 0.4),
    "chum": (0.5, 0.4),
    "cohock": (0.5, 0.4),
    "steelhead_bomb": (0.7, 0.6),
    "scrapper_driver": (0.7, 0.6),
    "steel_eel_driver": (0.7, 0.6),
    "drizzler_inside": (0.7, 0.6),
    "stinger_pot": (0.7, 0.6),
    "flyfish_hatch": (0.7, 0.6),
    "maws_mouth": (0.6, 0.5),
}
"""Recall at precision 0.8 and AP50 each class needs (perception.md)."""


def frames_of(annotations: Path, verified: Path) -> list[data.LabeledFrame]:
    """The held-out frames with boxes people made or checked; a frame of
    the annotations is labeled only for the classes boxed on it
    (:func:`boxed_only`)."""
    frames = data.labeled_frames(annotations)
    _, held, _ = data.split_frames(frames, HELD_OUT)
    held = [boxed_only(f) for f in held]
    if (verified / "verified.jsonl").is_file():
        held += data.verified_frames(verified)
    return held


def boxed_only(frame: data.LabeledFrame) -> data.LabeledFrame:
    """``frame`` with every class it holds no box of unlabeled. The held-out
    sessions were boxed an object at a time: a person boxes a few things on
    one frame and Follow carries them on, so the frames after hold the
    followed objects and nothing else (2026-09-25_13-06-16's frames 2251 to
    2280 box its Stinger alone, with eggs, players and a Slammin' Lid in
    the picture). A detection of another class there is neither right nor
    wrong; one of a boxed class still counts."""
    boxed = {box.cls for box in frame.boxes}
    return dataclasses.replace(
        frame, unlabeled=sorted(set(TARGETS) - boxed | set(frame.unlabeled))
    )


def score(
    checkpoint: Path,
    annotations: Path,
    cache: Path,
    verified: Path,
    device: str,
    threshold: float = SHIP_SCORE,
) -> list[dict]:
    """Each target class's row: numbers, boxes, sources and verdict, and the
    precision and recall at ``threshold``."""
    model = load_model(checkpoint).to(device)
    classes = model_classes(model)
    frames = frames_of(annotations, verified)
    use_tf32()
    loader = make_loader(data.DetectionDataset(frames, classes, cache), 8, False, 4)
    found, truths, ignores = detect_all(model, loader, classes, device, 0.01)
    results = evaluate(found, truths, classes, ignores, threshold)
    sources: dict[str, set] = defaultdict(set)
    for frame in frames:
        for box in frame.boxes:
            sources[box.cls].add(frame.session)
    rows = []
    by_name = {r.name: r for r in results}
    for cls, (recall_target, ap_target) in TARGETS.items():
        r = by_name.get(cls)
        truths = r.truths if r else 0
        measured = truths >= MIN_BOXES and len(sources[cls]) >= MIN_SOURCES
        verdict = "unmeasured"
        if measured:
            ok = r.recall_p80 >= recall_target and r.ap50 >= ap_target
            verdict = "pass" if ok else "fail"
        rows.append(
            {
                "class": cls,
                "target": [recall_target, ap_target],
                "recall_p80": None if not truths else round(r.recall_p80, 3),
                "ap50": None if not truths else round(r.ap50, 3),
                "boxes": truths,
                "sources": len(sources[cls]),
                "detections": r.detections if r else 0,
                "verdict": verdict,
                "threshold": threshold,
                "tp": r.tp if r else 0,
                "fp": r.fp if r else 0,
                "precision": None
                if not r or not r.tp + r.fp
                else round(r.precision, 3),
                "recall": None if not truths else round(r.recall, 3),
            }
        )
    return rows


@torch.no_grad()
def speed(checkpoint: Path, device: str, frames: int = 200, bf16: bool = False) -> dict:
    """Milliseconds a frame of the detector on ``device``, one 720p frame at
    a time as the policy would call it at 10 Hz: the frame moved to the
    device, shrunk to the network's size, the network, the boxes; after a
    warm-up of 20 frames, the median and the 95th percentile."""
    model = load_model(checkpoint).to(device).eval()
    classes = model_classes(model)
    use_tf32()
    frame = torch.randint(0, 256, (1, 3, 720, 1280), dtype=torch.uint8)
    times = []
    for n in range(20 + frames):
        if device == "cuda":
            torch.cuda.synchronize()
        began = time.perf_counter()
        pixels = prepare(frame.to(device), SIZE)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=bf16):
            out = model(pixel_values=pixels)
        postprocess(out.logits.float(), out.pred_boxes.float(), classes, 0.5)
        if device == "cuda":
            torch.cuda.synchronize()
        if n >= 20:
            times.append((time.perf_counter() - began) * 1000)
    times.sort()
    median = times[len(times) // 2]
    return {
        "device": torch.cuda.get_device_name(0) if device == "cuda" else "cpu",
        "bf16": bf16,
        "ms_median": round(median, 1),
        "ms_p95": round(times[int(len(times) * 0.95)], 1),
        "hz": round(1000 / median, 1),
        "parameters_m": round(sum(p.numel() for p in model.parameters()) / 1e6, 1),
    }


def table(rows: list[dict]) -> str:
    threshold = rows[0]["threshold"] if rows else SHIP_SCORE
    lines = [
        (
            "| Class | Target R@P80 / AP50 | R@P80 / AP50 | "
            f"P / R at {threshold} | Boxes (sources) | Verdict |"
        ),
        "|---|---|---|---|---|---|",
    ]
    for row in rows:
        got = (
            "–"
            if row["ap50"] is None
            else f"{row['recall_p80']:.2f} / {row['ap50']:.2f}"
        )
        shipped = "–"
        if row["precision"] is not None or row["recall"] is not None:
            p = "–" if row["precision"] is None else f"{row['precision']:.2f}"
            r = "–" if row["recall"] is None else f"{row['recall']:.2f}"
            shipped = f"{p} / {r} ({row['tp']} right, {row['fp']} wrong)"
        verdict = (
            f"**{row['verdict']}**" if row["verdict"] == "pass" else row["verdict"]
        )
        lines.append(
            f"| {row['class']} | {row['target'][0]} / {row['target'][1]} | {got} "
            f"| {shipped} | {row['boxes']} ({row['sources']}) | {verdict} |"
        )
    tp = sum(r["tp"] for r in rows)
    fp = sum(r["fp"] for r in rows)
    truths = sum(r["boxes"] for r in rows)
    if truths:
        lines.append(
            f"\nAll classes at {threshold}: precision {tp / max(1, tp + fp):.2f} "
            f"({tp} of {tp + fp}), recall {tp / truths:.2f} ({tp} of {truths})"
        )
    counts = {
        v: sum(1 for r in rows if r["verdict"] == v)
        for v in ("pass", "fail", "unmeasured")
    }
    lines.append(
        f"\n{counts['pass']} pass, {counts['fail']} fail, {counts['unmeasured']} unmeasured "
        f"of {len(rows)} classes"
    )
    return "\n".join(lines)


def main() -> None:
    """Command line entry point."""
    parser = argparse.ArgumentParser(description="Gate 1a on checked boxes.")
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument(
        "--annotations", type=Path, default=Path("runs/detect-data/annotations")
    )
    parser.add_argument("--cache", type=Path, default=Path("runs/detect-data/cache"))
    parser.add_argument("--verified", type=Path, default=VERIFIED)
    parser.add_argument("--json", type=Path, help="write the rows here too")
    parser.add_argument(
        "--threshold",
        type=float,
        default=SHIP_SCORE,
        help="the score the precision and recall are read at",
    )
    parser.add_argument(
        "--speed", action="store_true", help="also time the detector frame by frame"
    )
    parser.add_argument("--cpu", action="store_true")
    args = parser.parse_args()
    device = "cuda" if torch.cuda.is_available() and not args.cpu else "cpu"
    rows = score(
        args.checkpoint,
        args.annotations,
        args.cache,
        args.verified,
        device,
        args.threshold,
    )
    print(table(rows))
    report = {"checkpoint": str(args.checkpoint), "rows": rows}
    if args.speed:
        report["speed"] = [
            speed(args.checkpoint, device, bf16=b) for b in (False, True)
        ]
        for row in report["speed"]:
            print(
                f"{row['device']}{' bf16' if row['bf16'] else ''}: "
                f"{row['ms_median']} ms a frame (p95 {row['ms_p95']}), {row['hz']} Hz"
            )
    if args.json:
        args.json.write_text(json.dumps(report, indent=1) + "\n")


if __name__ == "__main__":
    main()
