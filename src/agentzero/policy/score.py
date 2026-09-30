"""Which differences between policies noise cannot explain.

A scoring run (the night's ``freeze_test.py``) scores every policy on the
held-out targets in blocks of 30 s (:data:`BLOCK` targets, :func:`blocks`),
each block as a whole, and keeps them as ``per_wave`` rows: ``{"track",
"range": [first, end), <score>: value, ...}``. Against a reference policy
(f12-yes), each score's paired difference per block, resampled
(:data:`RESAMPLES` times, blocks as the units), gives a 95% interval
(:func:`compare`). A difference counts as real only where that interval
excludes zero and the difference also passes the largest gap between the
seeds of one recipe (:func:`seed_spread`, :func:`verdict`): two seeds of the
same recipe differ by chance alone.

Usage::

    agentzero-policy-score DECODE.json [DECODE.json ...] [--reference f12-yes]
        [--json OUT.json]
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

BLOCK = 900
"""Targets a block: 30 s at 30 fps, long enough that neighbouring blocks
are nearly independent, short enough that a held-out job gives several."""

RESAMPLES = 2000
"""Bootstrap resamples of the blocks."""

KEYS = (
    "frame_f1_tolerant",
    "press_f1",
    "keyframe_button_acc",
    "anticipation_left_x",
    "anticipation_left_y",
    "turn_corr_x_500ms",
)
"""The scores compared: buttons within 2 frames, whole presses, the
buttons at keyframes, how far the left stick is foreseen beyond the present
(x, y), and the camera turn summed over 0.5 s."""

SHORT = {
    "frame_f1_tolerant": "F1±2",
    "press_f1": "presses",
    "keyframe_button_acc": "keyframes",
    "anticipation_left_x": "ant x",
    "anticipation_left_y": "ant y",
    "turn_corr_x_500ms": "turn0.5s",
}

SEED_GROUPS = (
    ("f12-yes", "f12-yes-s1", "f12-yes-s2"),
    ("pd25", "pd25-s1"),
    ("adv3", "adv3-s1"),
    ("advbs", "advbs-s1"),
)
"""Policies trained alike but for the seed: their spread is chance."""

PARTS = {"player": "yours", "azu": "his"}
"""The held-out sets: your jobs (true input) and his held-out stream."""


def blocks(n: int, size: int = BLOCK) -> list[slice]:
    """Consecutive blocks of ``size`` over ``n`` targets; a last block
    shorter than a third of ``size`` is left out."""
    return [
        slice(a, min(a + size, n))
        for a in range(0, n, size)
        if min(a + size, n) - a >= size // 3
    ]


def read_blocks(paths: list[Path]) -> dict:
    """``{part: {policy: {(track, first, end): row}}}`` from scoring JSONs
    (``{part: {policy: {"mean": {"per_wave": [row, ...]}}}}``), later files
    replacing a policy's rows."""
    rows: dict = {}
    for path in paths:
        data = json.loads(Path(path).read_text())
        for part in PARTS:
            for run, entry in data.get(part, {}).items():
                per_block = (entry.get("mean") or {}).get("per_wave")
                if per_block:
                    rows.setdefault(part, {})[run] = {
                        (w["track"], *w["range"]): w for w in per_block
                    }
    return rows


def compare(
    rows: dict,
    reference: str = "f12-yes",
    keys: tuple[str, ...] = KEYS,
    resamples: int = RESAMPLES,
    seed: int = 0,
) -> dict:
    """Each policy's mean per score over its blocks with a 95% bootstrap
    interval, and, on the blocks it shares with ``reference``, the mean
    paired difference with its interval: ``{part: {policy: {key: {"mean",
    "ci", "diff", "diff_ci"}, "waves": blocks}}}``. One generator, seeded,
    draws every resample in turn, so a rerun gives the same intervals."""
    rng = np.random.default_rng(seed)
    out: dict = {}
    for part, runs in rows.items():
        base = runs.get(reference)
        for run, by_block in runs.items():
            names = sorted(by_block)
            res: dict = {}
            for key in keys:
                values = np.array([by_block[b].get(key, np.nan) for b in names], float)
                if np.isnan(values).all():  # a score this scoring did not keep
                    continue
                boots = [
                    np.nanmean(values[rng.integers(0, len(values), len(values))])
                    for _ in range(resamples)
                ]
                res[key] = {
                    "mean": float(np.nanmean(values)),
                    "ci": [
                        float(np.nanpercentile(boots, 2.5)),
                        float(np.nanpercentile(boots, 97.5)),
                    ],
                }
                if base and run != reference:
                    shared = [b for b in names if b in base]
                    diffs = np.array(
                        [
                            by_block[b].get(key, np.nan) - base[b].get(key, np.nan)
                            for b in shared
                        ],
                        float,
                    )
                    diffs = diffs[~np.isnan(diffs)]
                    if len(diffs):
                        draws = [
                            diffs[rng.integers(0, len(diffs), len(diffs))].mean()
                            for _ in range(resamples)
                        ]
                        res[key]["diff"] = float(diffs.mean())
                        res[key]["diff_ci"] = [
                            float(np.percentile(draws, 2.5)),
                            float(np.percentile(draws, 97.5)),
                        ]
            res["waves"] = len(names)
            out.setdefault(part, {})[run] = res
    return out


def seed_spread(
    results: dict, groups=SEED_GROUPS, keys: tuple[str, ...] = KEYS
) -> dict:
    """Per set and score, the largest gap between the means of two seeds of
    one recipe (None where no recipe has two seeds scored)."""
    spread: dict = {}
    for part, runs in results.items():
        for key in keys:
            gaps = []
            for group in groups:
                means = [runs[r][key]["mean"] for r in group if key in runs.get(r, {})]
                if len(means) > 1:
                    gaps.append(max(means) - min(means))
            spread.setdefault(part, {})[key] = max(gaps) if gaps else None
    return spread


def verdict(entry: dict, spread: float | None) -> str:
    """``+`` or ``-`` where a difference is real (its interval excludes zero
    and it passes the seed spread), ``=`` where it is within noise, ``""``
    without a difference."""
    if "diff_ci" not in entry:
        return ""
    low, high = entry["diff_ci"]
    diff, spread = entry["diff"], spread or 0.0
    if low > 0 and diff > spread:
        return "+"
    if high < 0 and -diff > spread:
        return "-"
    return "="


def summary(results: dict, spread: dict, reference: str = "f12-yes") -> str:
    """One line: every policy's differences with their verdicts."""
    cells = []
    for part, name in PARTS.items():
        for run, res in results.get(part, {}).items():
            if run.startswith(reference):
                continue
            marks = [
                f"{SHORT[k]} {res[k]['diff']:+.3f}{verdict(res[k], spread[part][k])}"
                for k in KEYS
                if k in res and "diff" in res[k]
            ]
            cells.append(f"{run} ({name}, {res['waves']} blocks): " + " ".join(marks))
    return (
        f"against {reference}, per 30 s block (+/-: past both the 95% bootstrap "
        "interval and the seed spread): " + "; ".join(cells)
    )


def main() -> None:
    """Command line entry point."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("decodes", nargs="+", type=Path, help="scoring JSONs")
    parser.add_argument("--reference", default="f12-yes")
    parser.add_argument("--json", type=Path, help="write the intervals here")
    args = parser.parse_args()
    results = compare(read_blocks(args.decodes), args.reference)
    spread = seed_spread(results)
    if args.json:
        args.json.write_text(
            json.dumps(results | {"seed_spread": spread}, indent=1) + "\n"
        )
    print(summary(results, spread, args.reference))


if __name__ == "__main__":
    main()
