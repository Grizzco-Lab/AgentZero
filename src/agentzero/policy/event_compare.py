"""Event policies against a reference, from :mod:`agentzero.policy.event_eval`'s
scores: AgentOne's first gate, the copycat test, judged on the starts.

Reads each run's ``out.json`` rows and ``<set>-<run>.npz`` frames from the
score folders given (``--scores``, the first holding a run wins) and writes
``compare.txt`` into ``--out``, ending with one ``result:`` line for the
queue:

- **Teacher-forced AUC** of each hazard on each set, and for every run at
  the reference's lead the difference from it with a 90% interval from
  30 s blocks drawn again (:data:`BLOCK`, :data:`DRAWS`; the same blocks for
  both, so paired). ``--seed-pairs`` names runs that differ only in their
  seed: their differences are the seed spread, the noise a difference
  must clear too.
- **Free running** (the draws as scored, with the scales fitted on
  validation when the scores were made with ``--calibrate``): ZR's and the
  movement's share held, starts a minute and mean hold, Azu's beside them,
  and the start and stop F1 within 4 frames, a start F1's difference from
  the reference with its block interval.
- **Shots by the crosshair**: ZR's starts per released frame with a
  Salmonid's slot within 0.35 of the crosshair over those with none on
  screen, the truth's and each run's, with block intervals (the slots'
  conditions kept beside each event policy's frames, ``cond_*``, the same
  for every run read at the same lead).
- **The standstill replayed**: each run's share of frames moving and its
  first start over the bot's standing run (``replays`` in ``out.json``).
- **Lead** (``--lead-runs``): every run's AUC and start F1 by its lead, a
  lead sweep's table, each with its own interval (the frames differ).

Usage::

    uv run python -m agentzero.policy.event_compare --out runs/scores/agentone/noact
        --scores runs/scores/agentone/noact runs/scores/events/cal runs/scores/events/ev1
        --reference ev1 --runs ev-noact ev-noact-s1 ev1-s1
        [--seed-pairs ev-noact:ev-noact-s1 ev1:ev1-s1] [--lead-runs ev-noact-ld0 ...]
"""

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.stats import rankdata

from agentzero.policy.event_eval import TOLERANCE

BLOCK = 900
"""Frames of a resampled block (30 s)."""

DRAWS = 300
"""Block resamplings for an interval."""

STATES = {
    "zr_on": ("zr", True, 0),
    "zr_off": ("zr", False, 1),
    "move_on": ("moving", True, 2),
    "move_off": ("moving", False, 3),
}
"""Each hazard's state, whether it starts it, and its column."""

SETS = {"azu_test": "Azu's test video", "val": "your held-out sessions"}

STANDSTILL = "bot-2026-09-30_20-51-18"
"""The bot's live run that never walked (the standstill of doc/event-policy.md)."""


def auc(scores: np.ndarray, labels: np.ndarray) -> float:
    """The area under the ROC curve (ties shared), NaN without both."""
    p, n = int(labels.sum()), int((~labels).sum())
    if not p or not n:
        return float("nan")
    r = rankdata(scores)
    return float((r[labels].sum() - p * (p + 1) / 2) / (p * n))


def blocks_of(mask: np.ndarray) -> np.ndarray:
    """int ``[B, T]``: each frame's block, stream by stream."""
    b, t = mask.shape
    return np.arange(b)[:, None] * (t // BLOCK + 1) + np.arange(t)[None] // BLOCK


class Run:
    """A run's rows and frames on one set."""

    def __init__(self, name: str, row: dict, frames: dict | None):
        self.name = name
        self.row = row
        self.frames = frames
        self.lead = row.get("lead", 4)

    def teacher(self, hazard: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Scores, labels and the frames counted ``[B, T]`` of a hazard."""
        state, on, k = STATES[hazard]
        d = self.frames
        before = d[f"truth_{state}_before"]
        counted = d["truth_mask"] & (~before if on else before)
        label = d[f"truth_{state}"] if on else ~d[f"truth_{state}"]
        return d["teacher"][..., k].astype(np.float32), label, counted

    def draws(self) -> tuple[np.ndarray, np.ndarray]:
        """The free draws' ZR and moving, ``[seeds, B, T]``."""
        d = self.frames
        b = d["truth_mask"].shape[0]
        seeds = len(d["free_zr"]) // b
        zr = d["free_zr"].reshape(b, seeds, -1).transpose(1, 0, 2)
        moving = d["free_moving"].reshape(b, seeds, -1).transpose(1, 0, 2)
        return zr, moving


def load_runs(folders: list[Path], set_name: str, names: list[str]) -> dict:
    """Each named run's :class:`Run` on a set, from the first folder that
    scored it (a folder without scores yet is passed over)."""
    out = {}
    for name in names:
        for folder in folders:
            if not (folder / "out.json").is_file():
                continue
            rows = json.loads((folder / "out.json").read_text()).get(set_name, {})
            path = folder / f"{set_name}-{name}.npz"
            if name in rows:
                frames = dict(np.load(path)) if path.is_file() else None
                out[name] = Run(name, rows[name], frames)
                break
    return out


def members(ids: np.ndarray) -> list[np.ndarray]:
    """The positions of each distinct block id."""
    uniq, inv = np.unique(ids, return_inverse=True)
    order = np.argsort(inv, kind="stable")
    return np.split(order, np.searchsorted(inv[order], np.arange(len(uniq)))[1:])


def teacher_table(runs: dict, reference: str, rng) -> tuple[dict, dict]:
    """Each run's AUC per hazard, and for the runs at the reference's lead
    the difference from it with its 90% interval (paired blocks)."""
    aucs, diffs = {}, {}
    ref = runs.get(reference)
    for hazard in STATES:
        for name, run in runs.items():
            if run.frames is not None:
                s, y, c = run.teacher(hazard)
                aucs[(name, hazard)] = auc(s[c], y[c])
            else:
                aucs[(name, hazard)] = run.row["teacher"][hazard]["auc"]
        if ref is None or ref.frames is None:
            continue
        _, y, counted = ref.teacher(hazard)
        groups = members(blocks_of(counted)[counted])
        picks = [
            np.concatenate(
                [groups[i] for i in rng.integers(0, len(groups), len(groups))]
            )
            for _ in range(DRAWS)
        ]
        yy = y[counted]
        base = ref.teacher(hazard)[0][counted]
        boot_ref = np.array([auc(base[i], yy[i]) for i in picks])
        for name, run in runs.items():
            same = (
                run.frames is not None
                and run.frames["truth_mask"].shape == counted.shape
            )
            if name == reference or not same or run.lead != ref.lead:
                continue
            s = run.teacher(hazard)[0][counted]
            boot = np.array([auc(s[i], yy[i]) for i in picks]) - boot_ref
            q = np.quantile(boot, [0.05, 0.95])
            diffs[(name, hazard)] = (
                aucs[(name, hazard)] - aucs[(reference, hazard)],
                *q,
            )
    return aucs, diffs


def near(events: np.ndarray, tolerance: int = TOLERANCE) -> np.ndarray:
    """Frames within ``tolerance`` of an event, along the last axis."""
    out = events.copy()
    for k in range(1, tolerance + 1):
        out[..., k:] |= events[..., :-k]
        out[..., :-k] |= events[..., k:]
    return out


def edges(state: np.ndarray, mask: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Starts and stops of ``state`` ``[..., B, T]`` inside the mask's runs."""
    ok = mask[:, 1:] & mask[:, :-1]
    on = np.zeros_like(state)
    off = np.zeros_like(state)
    on[..., 1:] = state[..., 1:] & ~state[..., :-1] & ok
    off[..., 1:] = ~state[..., 1:] & state[..., :-1] & ok
    return on, off


def f1_counts(
    guess: np.ndarray, truth: np.ndarray, blocks: np.ndarray, n: int
) -> np.ndarray:
    """``[n, 4]`` per block, summed over the draws ``guess`` ``[S, B, T]``:
    guesses, guesses matched, truths, truths matched (each per draw)."""
    out = np.zeros((n, 4))
    for g in guess:
        for k, a in enumerate((g, g & near(truth), truth, truth & near(g))):
            out[:, k] += np.bincount(blocks[a], minlength=n)
    return out / len(guess)


def f1(c: np.ndarray) -> float:
    p = c[1] / max(c[0], 1e-9)
    r = c[3] / max(c[2], 1e-9)
    return float(2 * p * r / max(p + r, 1e-9))


def start_f1s(runs: dict, rng) -> dict:
    """Each run's free start and stop F1 for ZR and the movement, with the
    per-block counts for intervals: ``{(run, state, kind): counts}``."""
    out = {}
    for name, run in runs.items():
        if run.frames is None or "free_zr" not in run.frames:
            continue
        d = run.frames
        mask = d["truth_mask"]
        blocks = blocks_of(mask)
        n = int(blocks.max()) + 1
        zr, moving = run.draws()
        for state, guess in (("zr", zr), ("moving", moving)):
            t_on, t_off = edges(d[f"truth_{state}"], mask)
            g_on, g_off = edges(guess, mask)
            out[(name, state, "start")] = f1_counts(g_on, t_on, blocks, n)
            out[(name, state, "stop")] = f1_counts(g_off, t_off, blocks, n)
    return out


def interval(c: np.ndarray, rng, base: np.ndarray | None = None) -> tuple:
    """An F1 from per-block counts with its 90% interval (of the
    difference from ``base``'s, on the same blocks, when given)."""
    picks = [rng.integers(0, len(c), len(c)) for _ in range(DRAWS)]
    boot = np.array([f1(c[i].sum(0)) for i in picks])
    value = f1(c.sum(0))
    if base is not None:
        boot = boot - np.array([f1(base[i].sum(0)) for i in picks])
        value = value - f1(base.sum(0))
    return (value, *np.quantile(boot, [0.05, 0.95]))


def shot_ratio(runs: dict, rng) -> dict:
    """ZR's start rate with a Salmonid near the crosshair over the rate
    with none on screen, ``{who: (ratio, low, high)}``: the truth (Azu or
    you) and each run, on the frames of the first run that kept the
    slots' conditions."""
    keep = [
        r
        for r in runs.values()
        if r.frames is not None and "cond_salmonid_near" in r.frames
    ]
    if not keep:
        return {}
    first = keep[0]
    mask = first.frames["truth_mask"]
    near_s = mask & first.frames["cond_salmonid_near"]
    none_s = mask & first.frames["cond_no_salmonid"]
    blocks = blocks_of(mask)
    n = int(blocks.max()) + 1
    picks = [rng.integers(0, n, n) for _ in range(DRAWS)]

    def per_block(zr: np.ndarray, frames: np.ndarray) -> np.ndarray:
        before, now = zr[..., :-1], zr[..., 1:]
        ok = frames[:, 1:] & frames[:, :-1]
        c = np.zeros((n, 2))
        for z_before, z_now in zip(before, now):
            base = ok & ~z_before
            c[:, 0] += np.bincount(blocks[:, 1:][base & z_now], minlength=n)
            c[:, 1] += np.bincount(blocks[:, 1:][base], minlength=n)
        return c

    def ratio(a, z, i=slice(None)):
        return (a[i, 0].sum() / max(a[i, 1].sum(), 1)) / max(
            z[i, 0].sum() / max(z[i, 1].sum(), 1), 1e-9
        )

    rows = {"truth": first.frames["truth_zr"][None]}
    for name, run in runs.items():
        same = run.frames is not None and run.frames["truth_mask"].shape == mask.shape
        if same and "free_zr" in run.frames and run.lead == first.lead:
            rows[name] = run.draws()[0]
    out = {}
    for name, zr in rows.items():
        a, z = per_block(zr, near_s), per_block(zr, none_s)
        boot = np.array([ratio(a, z, i) for i in picks])
        out[name] = (ratio(a, z), *np.quantile(boot, [0.05, 0.95]))
    return out


def seconds(x: float | None) -> str:
    """A replay's first start, or "never"."""
    return "never" if x is None else f"{x:.1f} s"


def fmt(x: float) -> str:
    return "nan" if np.isnan(x) else f"{x:.3f}"


def main() -> None:
    """Command line entry point."""
    parser = argparse.ArgumentParser(description="Event policies against a reference.")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--scores", type=Path, nargs="+", required=True)
    parser.add_argument("--reference", default="ev1")
    parser.add_argument("--runs", nargs="*", default=[])
    parser.add_argument("--seed-pairs", nargs="*", default=[], metavar="A:B")
    parser.add_argument("--lead-runs", nargs="*", default=[])
    parser.add_argument(
        "--replays",
        type=Path,
        nargs="*",
        default=[],
        help="more out.json files whose replays to show (the reference's)",
    )
    args = parser.parse_args()
    rng = np.random.default_rng(0)
    lines: list[str] = []

    def say(line: str = "") -> None:
        lines.append(line)
        print(line, flush=True)

    names = [args.reference, *args.runs]
    summary: dict = {}
    for set_name, title in SETS.items():
        runs = load_runs(args.scores, set_name, names)
        if not runs:
            continue
        say(f"== {title} ({set_name})")
        aucs, diffs = teacher_table(runs, args.reference, rng)
        say("teacher-forced AUC, zr_on / zr_off / move_on / move_off:")
        for name in runs:
            say(f"  {name:14s} " + " / ".join(fmt(aucs[(name, h)]) for h in STATES))
        for name in runs:
            if (name, "zr_on") in diffs:
                say(
                    f"  {name} - {args.reference}: "
                    + " / ".join(
                        "{:+.3f} [{:+.3f}, {:+.3f}]".format(*diffs[(name, h)])
                        for h in STATES
                    )
                )
        for pair in args.seed_pairs:
            a, b = pair.split(":")
            if (a, "zr_on") in aucs and (b, "zr_on") in aucs:
                say(
                    f"  seed spread {a} - {b}: "
                    + " / ".join(f"{aucs[(a, h)] - aucs[(b, h)]:+.3f}" for h in STATES)
                )
        summary[set_name] = {"auc": aucs, "diffs": diffs}
        counts = start_f1s(runs, rng)
        any_row = next(iter(runs.values())).row
        truth = any_row["free"]
        say(
            "free running (ZR held, starts/min, mean hold; moving likewise; "
            "F1 +-4 of starts/stops):"
        )
        say(
            f"  {'truth':14s} ZR {truth['zr']['truth']['held']:.2f}, "
            f"{truth['zr']['truth']['per_min']:.1f}/min, {truth['zr']['truth']['mean_hold']:.0f} f; "
            f"moving {truth['move']['truth']['held']:.2f}, "
            f"{truth['move']['truth']['per_min']:.1f}/min, {truth['move']['truth']['mean_hold']:.0f} f"
        )
        for name, run in runs.items():
            fr = run.row["free"]
            f1s = "ZR {:.3f}/{:.3f}, move {:.3f}/{:.3f}".format(
                fr["zr"]["start_f1"],
                fr["zr"]["stop_f1"],
                fr["move"]["start_f1"],
                fr["move"]["stop_f1"],
            )
            say(
                f"  {name:14s} ZR {fr['zr']['policy']['held']:.2f}, "
                f"{fr['zr']['policy']['per_min']:.1f}/min, {fr['zr']['policy']['mean_hold']:.0f} f; "
                f"moving {fr['move']['policy']['held']:.2f}, "
                f"{fr['move']['policy']['per_min']:.1f}/min, {fr['move']['policy']['mean_hold']:.0f} f; "
                f"F1 {f1s}"
            )
        ref_lead = runs[args.reference].lead if args.reference in runs else 4
        for name, run in runs.items():
            if name == args.reference or run.lead != ref_lead:
                continue
            parts = []
            for state in ("zr", "moving"):
                key, base = (name, state, "start"), (args.reference, state, "start")
                if (
                    key in counts
                    and base in counts
                    and counts[key].shape == counts[base].shape
                ):
                    parts.append(
                        f"{state} "
                        + "{:+.3f} [{:+.3f}, {:+.3f}]".format(
                            *interval(counts[key], rng, counts[base])
                        )
                    )
            if parts:
                say(f"  start F1 {name} - {args.reference}: " + ", ".join(parts))
        summary[set_name]["free"] = {n: r.row["free"] for n, r in runs.items()}
        ratios = shot_ratio(runs, rng)
        if ratios:
            say(
                "ZR starts with a Salmonid within 0.35 of the crosshair over none on "
                "screen (the slots'; 90% intervals):"
            )
            for name, (r, lo, hi) in ratios.items():
                say(f"  {name:14s} {r:.2f} [{lo:.2f}, {hi:.2f}]")
        summary[set_name]["ratio"] = ratios
    replays = {}
    for path in [*(s / "out.json" for s in args.scores), *args.replays]:
        if path.is_file():
            for name, row in (
                json.loads(path.read_text())
                .get("replays", {})
                .get(STANDSTILL, {})
                .items()
            ):
                if name in names:
                    replays.setdefault(name, row)
    if replays:
        say(f"== the bot's standstill ({STANDSTILL}) replayed from rest, raw scales:")
        for name, r in replays.items():
            say(
                f"  {name:14s} moving {r['moving']['held']:.0%} "
                f"({r['moving']['per_min']:.1f} starts/min, first {seconds(r['moving']['first_s'])}), "
                f"ZR {r['zr']['held']:.0%} ({r['zr']['per_min']:.1f}/min)"
            )
    lead_rows = []
    if args.lead_runs:
        say(
            "== lead sweep (Azu's test video): AUC zr_on / zr_off / move_on / move_off, "
            "free start F1 ZR / move, each with its own 90% interval"
        )
        runs = load_runs(args.scores, "azu_test", args.lead_runs)
        for name in sorted(runs, key=lambda n: runs[n].lead):
            run = runs[name]
            cells = []
            for hazard in STATES:
                s, y, c = run.teacher(hazard)
                groups = members(blocks_of(c)[c])
                ss, yy = s[c], y[c]
                boot = []
                for _ in range(DRAWS // 3):
                    i = np.concatenate(
                        [groups[k] for k in rng.integers(0, len(groups), len(groups))]
                    )
                    boot.append(auc(ss[i], yy[i]))
                lo, hi = np.quantile(boot, [0.05, 0.95])
                cells.append((auc(ss, yy), lo, hi))
            counts = start_f1s({name: run}, rng)
            starts = [
                interval(counts[(name, st, "start")], rng) for st in ("zr", "moving")
            ]
            lead_rows.append((run.lead, name, cells, starts))
            say(
                f"  lead {run.lead} ({name}): "
                + " / ".join("{:.3f} [{:.3f}, {:.3f}]".format(*c) for c in cells)
                + "; start F1 "
                + " / ".join("{:.3f} [{:.3f}, {:.3f}]".format(*c) for c in starts)
            )
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "compare.txt").write_text("\n".join(lines) + "\n")
    print(result_line(args, summary, replays, lead_rows), flush=True)


def result_line(args, summary: dict, replays: dict, lead_rows: list) -> str:
    """The queue's one line: the runs' start AUCs against the reference's
    on Azu's test video, their free start F1s, the shot ratio, the
    standstill, the lead sweep's start AUCs."""
    parts = []
    test = summary.get("azu_test")
    if test:
        aucs, diffs = test["auc"], test["diffs"]
        ref = args.reference
        for name in args.runs:
            if (name, "zr_on") not in aucs:
                continue
            d = [diffs.get((name, h)) for h in ("zr_on", "move_on")]
            parts.append(
                f"{name} start AUC ZR/move {aucs[(name, 'zr_on')]:.3f}/{aucs[(name, 'move_on')]:.3f}"
                + (
                    " ({:+.3f} [{:+.3f}, {:+.3f}] / {:+.3f} [{:+.3f}, {:+.3f}] vs {})".format(
                        *d[0], *d[1], ref
                    )
                    if all(d)
                    else ""
                )
            )
        if (ref, "zr_on") in aucs:
            parts.append(
                f"{ref} {aucs[(ref, 'zr_on')]:.3f}/{aucs[(ref, 'move_on')]:.3f}"
            )
        free = test.get("free", {})
        if free:
            parts.append(
                "free start F1 ZR/move "
                + ", ".join(
                    f"{n} {r['zr']['start_f1']:.2f}/{r['move']['start_f1']:.2f}"
                    for n, r in free.items()
                )
            )
        ratio = test.get("ratio", {})
        if ratio:
            parts.append(
                "near-Salmonid shot ratio "
                + ", ".join(f"{n} {r[0]:.2f}" for n, r in ratio.items())
            )
    if replays:
        parts.append(
            "standstill moving "
            + ", ".join(f"{n} {r['moving']['held']:.0%}" for n, r in replays.items())
        )
    if lead_rows:
        parts.append(
            "start AUC ZR/move by lead "
            + ", ".join(
                f"{lead}: {c[0][0]:.3f}/{c[2][0]:.3f}" for lead, _, c, _ in lead_rows
            )
        )
    return "result: " + "; ".join(parts) + f" (details in {args.out / 'compare.txt'})"


if __name__ == "__main__":
    main()
