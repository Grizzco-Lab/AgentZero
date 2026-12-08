"""A run's replays and critics to a table with other groups (``python -m agentzero.rl.regroup``), the run
stopped: each position's reward by group again from its job's rows, and new groups' outputs from zero
in the critics, the old ones kept. Positions with no job keep their numbers."""

import argparse
import json
from bisect import bisect_right
from pathlib import Path

import numpy as np
import torch

from agentzero.rl import jobs as J
from agentzero.rl import reward as W
from agentzero.rl import train as T
from agentzero.rl import vision as V
from agentzero.rl.driver2 import BUTTONS, COMBOS
from agentzero.rl.replay2 import Replay2
from agentzero.rl.sac3 import GROUPS, SCALES
from agentzero.rl.small import Y_BIAS


def table_of(version: int) -> W.Table:
    """What a job's own ``reward`` was made with, as far as the numbers go."""
    if version <= 8:
        return W.Table(
            close_kill_factor=2.0, zr_no_ink_per_s=-0.1, ink_refill_low_per_tank=W.Table().ink_refill_per_tank
        )
    return W.Table(close_kill_factor=2.0) if version <= 10 else W.Table()


def added_since(version: int) -> tuple[str, ...]:
    """Events not in a job's own ``reward``, by which positions find their looks."""
    newer = ()
    if version <= 13:
        newer += ("danger_escaped",)
    if version <= 12:
        newer += ("ink_used",)
    if version <= 11:
        newer += ("ink_wasted",)
    if version <= 10:
        newer += ("view_", "scrapper_rear", "danger_eel")
    if version <= 9:
        newer += ("danger_", "flyfish_launcher", "maws_bombed", "flipper_down")
    return newer


def grow_column(folder: Path, name: str, dtype: str, capacity: int, shape: tuple) -> None:
    """A replay's column to one more of its last axis, the new ones zero."""
    path = folder / f"{name}.bin"
    if not path.exists():
        return
    size = np.dtype(dtype).itemsize
    old_last = path.stat().st_size // size // capacity // int(np.prod(shape[:-1]))
    if old_last == shape[-1]:
        return
    old = np.memmap(path, dtype, "r", shape=(capacity, *shape[:-1], old_last))
    grown = np.zeros((capacity, *shape), dtype)
    grown[..., :old_last] = old
    del old
    path.rename(folder / f"{name}-{old_last}.bin")
    grown.tofile(path)


def looks(job: Path, table: W.Table, added: tuple) -> tuple[np.ndarray, np.ndarray]:
    """Per row of the job, the reward as the job's table had it, and the parts as they are now."""
    rows = J.read_rows(job)
    actions = [json.loads(line) for line in (job / "actions.jsonl").read_text().splitlines()]
    fs = [a["f"] for a in actions]
    volley, ink, escapes = W.Volley(), W.InkLedger(), W.Escapes()
    old, new, before, last_throw = [], [], None, None
    for row in rows:
        then, now = {}, {}
        if before is not None:
            i = bisect_right(fs, before.f) - 1
            action = actions[i] if i >= 0 else None
            zr = action is not None and "zr" in action["buttons"]
            stick = 0.0
            if action is not None and action["left_stick"]:
                push = (np.array(action["left_stick"]) - np.array(T.STICK_REST[0])) / T.STICK_FULL
                stick = float(np.hypot(*push))
            if action is not None and "r" in action["buttons"]:
                last_throw = before.f
            threw = last_throw is not None and row.f - last_throw <= W.TABLE.threw_within_frames
            then = W.step(before, row, zr=zr, stick=stick, table=table)
            now = W.step(before, row, zr=zr, stick=stick, threw=threw)
            paid = volley.update(row)
            if paid:
                then["volley_survived"] = now["volley_survived"] = paid
            wasted = ink.update(before, row)
            if wasted:
                now["ink_wasted"] = then["ink_wasted"] = wasted
            escaped = escapes.update(before, row)
            if escaped:
                now["danger_escaped"] = then["danger_escaped"] = escaped
        before = row
        old.append(sum(v for k, v in then.items() if not k.startswith(added)))
        new.append(W.parts_of(now))
    return np.array(old), np.array(new)


def regroup_replay(folder: Path, capacity: int, mode: str, jobs: list, context: int) -> dict:
    grow_column(folder, "buttons", "u1", capacity, (len(BUTTONS),))
    grow_column(folder, "ev13_buttons", "f2", capacity, (3, len(BUTTONS)))
    parts = folder / "parts.bin"
    width = len(W.GROUP_NAMES)
    old_width = parts.stat().st_size // capacity // 4
    if old_width != width:
        old = np.memmap(parts, "f4", "r", shape=(capacity, old_width))
        grown = np.zeros((capacity, width), np.float32)
        grown[:, : min(old_width, width)] = old[:, : min(old_width, width)]
        del old
        parts.rename(folder / f"parts-{old_width}.bin")
        grown.tofile(parts)
    r = Replay2(folder, capacity, 512, (V.TOKENS, 64), context)
    seen = np.array(r.columns["seen"][: r.size])
    reward = np.array(r.columns["reward"][: r.size], np.float64)
    starts = np.flatnonzero(seen == 0)
    ends = np.append(starts[1:], r.size)
    ours = [x for x in jobs if x[1].get("mode") == mode]
    done, errors, at_job = 0, [], 0
    for a, b in zip(starts, ends):
        found = None
        for k in range(at_job, min(at_job + 20, len(ours))):
            rl = ours[k][1]
            raw = rl.get("raw_reward", rl.get("reward", 1e9))
            if abs(rl.get("steps", -9) + 1 - (b - a)) <= 1 and abs(raw - reward[a:b].sum()) < 0.05:
                found = k
                break
        if found is None:
            continue
        at_job = found + 1
        version = ours[found][1].get("reward_table", W.TABLE_VERSION)
        old, new = looks(ours[found][0], table_of(version), added_since(version))
        cum, cum_new = np.cumsum(old), np.cumsum(new, 0)
        at, c, last = 0, 0.0, np.zeros(width)
        for p in range(b - a - 1):
            c += reward[a + p]
            lo, hi = at + 1, min(at + 7, len(cum))
            if lo >= hi:
                continue
            window = np.abs(cum[lo:hi] - c) + 1e-4 * np.abs(np.arange(lo, hi) - (at + 3))
            at = lo + int(window.argmin())
            errors.append(abs(cum[at] - c))
            r.columns["parts"][a + p] = cum_new[at] - last
            last = cum_new[at]
        done += 1
    r.save()
    means = np.array(r.columns["parts"][: r.size]).mean(0)
    return {
        "jobs": done,
        "of": len(starts),
        "positions": r.size,
        "boundary_error": round(float(np.mean(errors)), 4) if errors else None,
        "mean": dict(zip(GROUPS, means.round(5).tolist())),
    }


def rescale(critic: dict) -> list[str]:
    """A critic's state to :data:`SCALES`: a group whose scale changed keeps its values, its outputs being in
    units of the scale. The groups it changed."""
    new_scale = torch.from_numpy(SCALES.copy())
    old_scale = critic.get("scale", new_scale)
    changed = []
    for g in range(old_scale.shape[0]):
        if old_scale[g] != new_scale[g]:
            for head in ("head_a.2", "head_b.2"):
                for part in ("weight", "bias"):
                    critic[f"{head}.{part}"][g * COMBOS : (g + 1) * COMBOS] *= old_scale[g] / new_scale[g]
            changed.append(GROUPS[g])
    critic["scale"] = new_scale
    return changed


def grow_critics(path: Path, old_combos: int) -> list[str]:
    """A save's critics: each kept output in every new combination of buttons that has its old one,
    and from zero those of new groups. A new button's chance in an actor starts low. The optimizers
    of what grew start again, whose state no longer fits. Its partial evaluation row goes: its jobs
    were of another table."""
    state = torch.load(path, map_location="cpu", weights_only=False)
    groups, combos = len(GROUPS), COMBOS
    grown = []
    for name in ("critic", "target"):
        critic = state["sac"][name]
        for head in ("head_a.2", "head_b.2"):
            w, b = critic[f"{head}.weight"], critic[f"{head}.bias"]
            if w.shape[0] == groups * combos:
                continue
            old_groups = w.shape[0] // old_combos
            new_w, new_b = torch.zeros(groups * combos, w.shape[1]), torch.zeros(groups * combos)
            for g in range(old_groups):
                for c in range(combos):
                    new_w[g * combos + c] = w[g * old_combos + c % old_combos]
                    new_b[g * combos + c] = b[g * old_combos + c % old_combos]
            critic[f"{head}.weight"], critic[f"{head}.bias"] = new_w, new_b
            grown.append(f"{name}.{head}")
        grown += [f"{name}.scale.{group}" for group in rescale(critic)]
    if grown:
        state["sac"].pop("opt_critic", None)
    actor = state["sac"].get("actor")
    if actor is not None and actor["press.bias"].shape[0] != len(BUTTONS):
        extra = len(BUTTONS) - actor["press.bias"].shape[0]
        actor["press.weight"] = torch.cat([actor["press.weight"], torch.zeros(extra, actor["press.weight"].shape[1])])
        actor["press.bias"] = torch.cat([actor["press.bias"], torch.full((extra,), Y_BIAS)])
        state["sac"].pop("opt_actor", None)
        grown.append("actor.press")
    if grown:
        state["row_jobs"] = []
        path.rename(path.with_suffix(f".before-regroup-{W.TABLE_VERSION}.pt"))
        torch.save(state, path)
    return grown


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--resume", type=Path, required=True, help="the run's resume.pt")
    parser.add_argument("--jobs", type=Path, nargs="+", required=True, help="the job folders, oldest first")
    parser.add_argument("--replay", type=Path, required=True)
    parser.add_argument("--capacity", type=int, default=200_000)
    parser.add_argument("--rule-replay", type=Path, required=True)
    parser.add_argument("--rule-capacity", type=int, default=80_000)
    parser.add_argument("--context", type=int, default=1)
    parser.add_argument("--old-combos", type=int, default=32)
    args = parser.parse_args()
    jobs = []
    for root in args.jobs:
        for folder in sorted(root.iterdir()):
            try:
                jobs.append((folder, json.loads((folder / "session.json").read_text()).get("rl") or {}))
            except OSError, ValueError:
                pass
    print(args.replay.name, regroup_replay(args.replay, args.capacity, "train", jobs, args.context), flush=True)
    print(
        args.rule_replay.name,
        regroup_replay(args.rule_replay, args.rule_capacity, "rule", jobs, args.context),
        flush=True,
    )
    print("grown:", grow_critics(args.resume, args.old_combos))


if __name__ == "__main__":
    main()
