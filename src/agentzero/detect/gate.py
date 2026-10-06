"""Gate 1's detection half (G1a, ``src/agentone/perception.md``) scored on
boxes people made or checked only: the held-out sessions' boxes of the
annotations (:func:`agentzero.detect.data.split_frames` with
:data:`HELD_OUT`) and the verified frames (:mod:`agentzero.detect.verified`).

Per class: the recall at precision 0.8 and AP50 against its target
(:data:`TARGETS`), the held-out boxes and how many sources (sessions,
videos) they come from. A class is measured with at least
:data:`MIN_BOXES` boxes from :data:`MIN_SOURCES` sources; it passes when
both numbers reach their targets, fails when one does not, and is
unmeasured otherwise (no evidence is not a pass).

Usage::

    uv run python -m agentzero.detect.gate --checkpoint runs/agentone/perception/det-a/last
"""

import argparse
import json
from collections import defaultdict
from pathlib import Path

import torch

from agentzero.detect import data
from agentzero.detect.model import load_model, model_classes, use_tf32
from agentzero.detect.pseudo import USER_HELD_OUT
from agentzero.detect.train import make_loader, run_eval
from agentzero.detect.verified import OUT as VERIFIED

HELD_OUT = list(USER_HELD_OUT)

MIN_BOXES = 20
MIN_SOURCES = 3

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
    """The held-out frames with boxes people made or checked."""
    frames = data.labeled_frames(annotations)
    _, held, _ = data.split_frames(frames, HELD_OUT)
    if (verified / "verified.jsonl").is_file():
        held += data.verified_frames(verified)
    return held


def score(
    checkpoint: Path, annotations: Path, cache: Path, verified: Path, device: str
) -> list[dict]:
    """Each target class's row: numbers, boxes, sources and verdict."""
    model = load_model(checkpoint).to(device)
    classes = model_classes(model)
    frames = frames_of(annotations, verified)
    use_tf32()
    loader = make_loader(data.DetectionDataset(frames, classes, cache), 8, False, 4)
    results = run_eval(model, loader, classes, device)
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
            }
        )
    return rows


def table(rows: list[dict]) -> str:
    lines = [
        "| Class | Target R@P80 / AP50 | R@P80 / AP50 | Boxes (sources) | Verdict |",
        "|---|---|---|---|---|",
    ]
    for row in rows:
        got = (
            "–"
            if row["ap50"] is None
            else f"{row['recall_p80']:.2f} / {row['ap50']:.2f}"
        )
        verdict = (
            f"**{row['verdict']}**" if row["verdict"] == "pass" else row["verdict"]
        )
        lines.append(
            f"| {row['class']} | {row['target'][0]} / {row['target'][1]} | {got} "
            f"| {row['boxes']} ({row['sources']}) | {verdict} |"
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
    parser.add_argument("--cpu", action="store_true")
    args = parser.parse_args()
    device = "cuda" if torch.cuda.is_available() and not args.cpu else "cpu"
    rows = score(args.checkpoint, args.annotations, args.cache, args.verified, device)
    print(table(rows))
    if args.json:
        args.json.write_text(
            json.dumps({"checkpoint": str(args.checkpoint), "rows": rows}, indent=1)
            + "\n"
        )


if __name__ == "__main__":
    main()
