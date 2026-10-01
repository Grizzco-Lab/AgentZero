"""The gate: does the state encoder's state foretell the player's next
action better than the policy's own state does?

The same examples and protocol as the night agent's ``onset_probe.py``
(``doc/agentzero-whiteboard.html``, section 11): on the player's job
sessions, every third counted frame ``t`` (the newest frame seen); fitted
on the :data:`FIT_JOBS` longest training jobs (ridge regression, its
strength picked on one of them held back), scored on the held-out jobs;
AUC for the yes/no targets, Pearson's r for the turn. The policy's own
reading of a shot's start scored 0.65 there, its state 0.71, and no
frozen encoder did better: the state encoder must beat 0.71 clearly.

Targets from what the player did next (``t + 1 .. t + AHEAD`` frames):

- ``shot_start``: a ZR press begins within 0.5 s, after :data:`QUIET`
  frames without one (NaN where ZR was held in that second);
- ``throw_start``: the same for A;
- ``swim_start``: the same for ZL (the refill: the player swims);
- ``shot_stop``: ZR, held for the last :data:`HELD` frames, is let go
  within 0.5 s (NaN where it was not held);
- ``turn_next_left`` and ``turn_next``: where the camera turns next (the
  sum of the true turn over the next 0.5 s: its sign and its value).

Three steps, so that the GPU part can run on either GPU:

1. ``--targets``: on the Linux host, where the controller logs are: the
   examples ``t`` and targets of each job, ``<out>/targets.npz``;
2. ``--features CHECKPOINT``: the encoder's outputs at each ``t`` from the
   store's frames (the window of 16 store frames ending at the newest
   store frame at or before ``t``, as the policy's scene features lag):
   ``state`` (the temporal output at the state slot), ``cells`` (its 16
   cells, flattened) and ``frame`` (the frame encoder's class token at
   that frame); with ``--control`` the pretrained backbone before any
   training (``dino``), the reference every frozen encoder scored at.
   Each frame goes through the frame encoder once; the windows share
   the tokens. ``<out>/features-<name>.npz``;
3. ``--score``: the probes, ``<out>/scores.json``, and a summary line.

Usage::

    uv run python -m agentzero.state.probe --targets --out runs/state/probe
    uv run python -m agentzero.state.probe --features runs/state/v1/best.pt --name v1 --out runs/state/probe [--control]
    uv run python -m agentzero.state.probe --score --out runs/state/probe
"""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torchcodec.decoders import VideoDecoder

from agentzero.data.controller import BUTTON_NAMES
from agentzero.data.session import load_session
from agentzero.idm.actions import turn
from agentzero.idm.split import read_splits
from agentzero.policy.data import session_tracks
from agentzero.state.audio import load_frames_audio
from agentzero.state.model import (
    CONTEXT,
    WEAPON_CLASSES,
    StateEncoder,
    load_checkpoint,
)
from agentzero.state.store import EVERY, STORE, read_index, session_entry
from agentzero.state.weapons import OUT as WEAPONS_STORE
from agentzero.state.weapons import frame_weapons

EVERY_T = 3
"""Frames between examples."""

AHEAD = 15
"""Frames the targets look ahead (0.5 s)."""

QUIET = 30
"""Frames without a press before a start counts (1 s)."""

HELD = 15
"""Frames a hold must have lasted before a stop counts."""

FIRST_T = 13
"""First example frame (the earlier probe's: after the policy's first
token and lag)."""

FIT_JOBS = 6
"""Training jobs the probes are fitted on: the longest ones."""

LAMBDAS = (0.1, 1.0, 10.0, 100.0, 1000.0)

POLICY_REFERENCE = {
    "shot_start": {"policy_own": 0.65, "policy_state": 0.71},
    "throw_start": {"policy_own": 0.93, "policy_state": 0.93},
    "turn_next_left": {"policy_state": 0.75},
    "turn_next": {"policy_state": 0.46},
}
"""The earlier probe's scores on the same held-out jobs (the whiteboard,
section 11), for the summary."""

BINARY = ("shot_start", "throw_start", "swim_start", "shot_stop", "turn_next_left")

ZR, A, ZL = (BUTTON_NAMES.index(name) for name in ("zr", "a", "zl"))


def starts(pressed: np.ndarray, t: np.ndarray) -> np.ndarray:
    """1 where a press begins in ``t + 1 .. t + AHEAD`` after :data:`QUIET`
    frames without one, 0 where none begins, NaN where it was held in the
    :data:`QUIET` frames up to ``t``."""
    cum = np.concatenate([[0], np.cumsum(pressed)])
    held = cum[t + 1] - cum[np.maximum(t + 1 - QUIET, 0)] > 0
    onset = pressed & ~np.concatenate([[False], pressed[:-1]])
    ocum = np.concatenate([[0], np.cumsum(onset)])
    soon = ocum[np.minimum(t + AHEAD + 1, len(pressed))] - ocum[t + 1] > 0
    return np.where(held, np.nan, soon.astype(float))


def stops(pressed: np.ndarray, t: np.ndarray) -> np.ndarray:
    """1 where a hold of at least :data:`HELD` frames up to ``t`` ends in
    ``t + 1 .. t + AHEAD``, 0 where it goes on, NaN where it was not
    held that long."""
    cum = np.concatenate([[0], np.cumsum(pressed)])
    held = cum[t + 1] - cum[np.maximum(t + 1 - HELD, 0)] == np.minimum(HELD, t + 1)
    ahead = cum[np.minimum(t + AHEAD + 1, len(pressed))] - cum[t + 1]
    released = ahead < np.minimum(AHEAD, len(pressed) - t - 1)
    return np.where(held, released.astype(float), np.nan)


def job_targets(track) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    """The examples ``t`` of a track (:class:`agentzero.policy.data.Track`)
    and its targets."""
    frames = len(track.mask)
    t = np.arange(FIRST_T, frames - AHEAD - 5, EVERY_T)
    t = t[track.mask[t]]
    buttons = np.asarray(track.buttons, bool)
    coef = np.tile(track.turn_coef, (frames, 1))
    true_turn = turn(track.gyro, track.sticks, coef)[:, 0]
    tcum = np.concatenate([[0], np.cumsum(true_turn)])
    turn_next = tcum[t + AHEAD + 1] - tcum[t + 1]
    return t, {
        "shot_start": starts(buttons[:, ZR], t),
        "throw_start": starts(buttons[:, A], t),
        "swim_start": starts(buttons[:, ZL], t),
        "shot_stop": stops(buttons[:, ZR], t),
        "turn_next_left": (turn_next < 0).astype(float),
        "turn_next": turn_next.astype(float),
    }


def write_targets(out: Path, splits_path: Path) -> dict:
    """Step 1: ``targets.npz`` with, per job session, ``t``, each target,
    the part (``fit`` or ``test``) and the fit group."""
    splits = read_splits(splits_path)
    root = Path(splits["root"])
    parts = {}
    for part in ("train", "val"):
        names = sorted({r.session for r in splits[part]})
        tracks = session_tracks([load_session(root / name) for name in names])
        parts[part] = tracks
    fit = sorted(parts["train"], key=lambda tr: -int(tr.mask.sum()))[:FIT_JOBS]
    arrays: dict[str, np.ndarray] = {}
    record = {"fit": [], "test": []}
    for part, tracks in (("fit", fit), ("test", parts["val"])):
        for group, track in enumerate(tracks):
            t, targets = job_targets(track)
            key = track.name.replace("/", "__")
            arrays[f"{key}__t"] = t
            for name, value in targets.items():
                arrays[f"{key}__{name}"] = value.astype(np.float32)
            record[part].append(
                {"name": track.name, "examples": len(t), "group": group}
            )
    np.savez(out / "targets.npz", **arrays, meta=np.array(json.dumps(record)))
    return record


AZU_FIT_JOBS = 12
"""Azu's jobs from the training videos the probes are fitted on."""

AZU_TEST_JOBS = 30
"""Azu's jobs of the held-out videos they are scored on (at most)."""


def entry_of(name: str) -> str:
    """The store entry of a probe job: ``<session>/<file>.mkv`` for the
    player's sessions, ``<video id>/job-NN`` for Azu's jobs."""
    first, second = name.split("/")
    return session_entry(first, second) if second.endswith(".mkv") else name


def label_targets(path: Path) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    """The examples and targets of one of Azu's jobs from the IDM's labels
    (``<video id>/job-NN.pred.jsonl``: buttons and ``camera_turn`` per
    frame of the 30 fps grid, the store's frame ``k`` its frame ``3 k``),
    as :func:`job_targets` makes them from the player's input."""
    rows = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    frames = len(rows)
    valid = np.array([r.get("valid", True) for r in rows], bool)
    pressed = {
        b: np.array([b in r["buttons"] for r in rows], bool) for b in ("zr", "a", "zl")
    }
    turn_x = np.array(
        [(r.get("camera_turn") or [0.0, 0.0])[0] for r in rows], np.float64
    )
    t = np.arange(FIRST_T, frames - AHEAD - 5, EVERY_T)
    t = t[valid[t]]
    tcum = np.concatenate([[0], np.cumsum(turn_x)])
    turn_next = tcum[t + AHEAD + 1] - tcum[t + 1]
    return t, {
        "shot_start": starts(pressed["zr"], t),
        "throw_start": starts(pressed["a"], t),
        "swim_start": starts(pressed["zl"], t),
        "shot_stop": stops(pressed["zr"], t),
        "turn_next_left": (turn_next < 0).astype(float),
        "turn_next": turn_next.astype(float),
    }


def write_targets_azu(
    out: Path, store: Path, hold_out: int = 13, seed: int = 0
) -> dict:
    """Step 1 for Azu's jobs (``<out>/targets.npz``, the same layout): the
    jobs of the store whose IDM labels exist, fitted on
    :data:`AZU_FIT_JOBS` of the training videos' and scored on up to
    :data:`AZU_TEST_JOBS` of the held-out videos' (every ``hold_out``-th
    video, as training holds them out: ``val_azu``)."""
    from agentzero.state.targets import LABELS

    index = read_index(store)
    jobs = [r["name"] for r in index if r["kind"] == "job"]
    jobs = [n for n in jobs if (LABELS / f"{n}.pred.jsonl").is_file()]
    videos = sorted({n.split("/")[0] for n in jobs})
    held = set(videos[hold_out - 1 :: hold_out])
    rng = np.random.default_rng(seed)
    train = [n for n in jobs if n.split("/")[0] not in held]
    test = [n for n in jobs if n.split("/")[0] in held]
    fit = sorted(
        rng.choice(train, min(AZU_FIT_JOBS, len(train)), replace=False).tolist()
    )
    test = sorted(
        rng.choice(test, min(AZU_TEST_JOBS, len(test)), replace=False).tolist()
    )
    arrays: dict[str, np.ndarray] = {}
    record = {"fit": [], "test": []}
    for part, names in (("fit", fit), ("test", test)):
        for group, name in enumerate(names):
            t, targets = label_targets(LABELS / f"{name}.pred.jsonl")
            key = name.replace("/", "__")
            arrays[f"{key}__t"] = t
            for target, value in targets.items():
                arrays[f"{key}__{target}"] = value.astype(np.float32)
            record[part].append({"name": name, "examples": len(t), "group": group})
    out.mkdir(parents=True, exist_ok=True)
    np.savez(out / "targets.npz", **arrays, meta=np.array(json.dumps(record)))
    return record


def read_targets(out: Path) -> tuple[dict, dict[str, np.ndarray]]:
    data = np.load(out / "targets.npz")
    return json.loads(str(data["meta"])), {
        k: data[k] for k in data.files if k != "meta"
    }


@torch.no_grad()
def job_features(
    model: StateEncoder,
    video: Path,
    t: np.ndarray,
    device: torch.device,
    batch: int = 64,
    audio: np.ndarray | None = None,
    weapon: np.ndarray | None = None,
) -> dict[str, np.ndarray]:
    """The encoder's outputs at each example ``t`` (video frames) from a
    store entry's frames: ``state``, ``cells`` and ``frame`` (see the
    module); ``audio``: the store frames' sound for a model that hears
    (:func:`agentzero.state.audio.load_frames_audio`); ``weapon``: the
    store frames' weapon class for a model that takes it (-1 unknown)."""
    decoder = VideoDecoder(str(video), seek_mode="exact", num_ffmpeg_threads=2)
    count = min(decoder.metadata.num_frames, t.max() // EVERY + 1)
    tokens, cls = [], []
    for start in range(0, count, batch):
        stop = min(count, start + batch)
        frames = decoder.get_frames_in_range(start, stop).data.to(device)[None]
        sound = ok = None
        if audio is not None:
            sound = torch.from_numpy(audio[start:stop]).float().to(device)[None]
            ok = torch.ones(1, stop - start, dtype=torch.bool, device=device)
        held = None
        if weapon is not None:
            w = weapon[start:stop]
            held = torch.from_numpy(np.where(w >= 0, w, len(WEAPON_CLASSES)))
            held = held.to(device)[None]
        with torch.autocast(device.type, torch.bfloat16, enabled=device.type == "cuda"):
            tok, _ = model.encode_frames(frames, sound, ok, held)
        tokens.append(tok[0].float())
        cls.append(tok[0, :, 0].float())
    tokens = torch.cat(tokens)
    cls = torch.cat(cls)
    store_frame = np.minimum(t // EVERY, count - 1)
    states, cells = [], []
    for start in range(0, len(store_frame), batch):
        windows = []
        for k in store_frame[start : start + batch]:
            w = tokens[max(0, k - CONTEXT + 1) : k + 1]
            if len(w) < CONTEXT:  # the first windows are short: the first frame repeats
                w = torch.cat([w[:1].expand(CONTEXT - len(w), *w.shape[1:]), w])
            windows.append(w)
        with torch.autocast(device.type, torch.bfloat16, enabled=device.type == "cuda"):
            out = model.temporal(torch.stack(windows))[:, -1].float()
        states.append(out[:, 0].cpu())
        cells.append(model.cells_of(out).flatten(1).cpu())
    return {
        "state": torch.cat(states).numpy().astype(np.float16),
        "cells": torch.cat(cells).numpy().astype(np.float16),
        "frame": cls[torch.from_numpy(store_frame).to(cls.device)]
        .cpu()
        .numpy()
        .astype(np.float16),
    }


def write_features(
    out: Path,
    store: Path,
    checkpoint: Path | None,
    name: str,
    device: torch.device,
    mute: bool = False,
) -> None:
    """Step 2: ``features-<name>.npz`` for every job of ``targets.npz``
    (``mute``: a model that hears gets no sound, what the sound adds)."""
    record, arrays = read_targets(out)
    if checkpoint is None:
        model = StateEncoder(pretrained=True).to(device).eval()
    else:
        model, _ = load_checkpoint(checkpoint, device)
        model.eval()
    features: dict[str, np.ndarray] = {}
    jobs = record["fit"] + record["test"]
    for i, job in enumerate(jobs):
        entry = store / entry_of(job["name"])
        key = job["name"].replace("/", "__")
        t = arrays[f"{key}__t"]
        audio = None
        if model.config.audio and not mute:
            t_s = np.load(entry / "signals.npz")["t_s"]
            audio = load_frames_audio(entry, t_s)
        weapon = None
        if model.config.weapon_input and WEAPONS_STORE.is_file():
            meta = json.loads((entry / "meta.json").read_text())
            read = json.loads(WEAPONS_STORE.read_text()).get(entry_of(job["name"]), {})
            weapon = frame_weapons(
                read, meta.get("waves", []), np.load(entry / "signals.npz")["t_s"]
            )
        got = job_features(
            model, entry / "frames.mp4", t, device, audio=audio, weapon=weapon
        )
        for feat, value in got.items():
            features[f"{key}__{feat}"] = value
        print(f"step {i + 1}/{len(jobs)} {job['name']} ({len(t)} examples)", flush=True)
    np.savez(out / f"features-{name}.npz", **features)


def auc(score: np.ndarray, y: np.ndarray) -> float | None:
    pos, neg = score[y > 0.5], np.sort(score[y <= 0.5])
    if not len(pos) or not len(neg):
        return None
    below = np.searchsorted(neg, pos, "left")
    equal = np.searchsorted(neg, pos, "right") - below
    return float(((below + 0.5 * equal) / len(neg)).mean())


def score_of(pred: np.ndarray, y: np.ndarray, binary: bool) -> float | None:
    if binary:
        return auc(pred, y)
    if len(y) < 3 or y.std() == 0 or pred.std() == 0:
        return None
    return float(np.corrcoef(pred, y)[0, 1])


def ridge(
    x_fit: np.ndarray,
    y_fit: np.ndarray,
    groups: np.ndarray,
    x_test: np.ndarray,
    binary: bool,
) -> np.ndarray:
    """Ridge on features standardised over the fit rows; the strength
    picked on the last fit group held back, then fitted on all."""
    mu, sd = x_fit.mean(0), x_fit.std(0) + 1e-6
    a = ((x_fit - mu) / sd).astype(np.float32)
    b = ((x_test - mu) / sd).astype(np.float32)
    ym = float(y_fit.mean())
    yc = (y_fit - ym).astype(np.float32)
    p = a.shape[1]
    back = groups == groups.max()
    gram, cross = a[~back].T @ a[~back], a[~back].T @ yc[~back]

    def solve(g, c, lam):
        g = g.copy()
        g.flat[:: p + 1] += lam * p / 100
        return np.linalg.solve(g, c)

    best, best_s = LAMBDAS[2], -np.inf
    for lam in LAMBDAS:
        v = score_of(a[back] @ solve(gram, cross, lam) + ym, y_fit[back], binary)
        if v is not None and v > best_s:
            best, best_s = lam, v
    gram += a[back].T @ a[back]
    cross += a[back].T @ yc[back]
    return b @ solve(gram, cross, best) + ym


MIN_WEAPON_EXAMPLES = 100
"""Held-out examples a weapon class needs to count in the mean over
classes."""


def weapon_classes(
    keys: list[str], arrays: dict, store: Path, path: Path = WEAPONS_STORE
) -> np.ndarray | None:
    """The weapon class in hand at each held-out example (the banner
    reader's, :mod:`agentzero.state.weapons`: Shooter, Roller, Charger, ...;
    ``-`` outside the waves, ``?`` where the banner was not read), None
    without the weapons file."""
    if not path.is_file():
        return None
    weapons = json.loads(path.read_text())
    out = []
    for key in keys:
        name = entry_of(key.replace("__", "/"))
        meta = json.loads((store / name / "meta.json").read_text())
        t_s = np.load(store / name / "signals.npz")["t_s"]
        t = t_s[np.minimum(arrays[f"{key}__t"] // EVERY, len(t_s) - 1)]
        cls = np.full(len(t), "-", dtype=object)
        for wave in meta.get("waves", []):
            info = weapons.get(name, {}).get(str(wave["wave"])) or {}
            inside = (t >= wave["start_s"]) & (t <= wave["end_s"])
            cls[inside] = info.get("class") or "?"
        out.append(cls)
    return np.concatenate(out)


def per_weapon(
    pred: np.ndarray, y: np.ndarray, classes: np.ndarray, binary: bool = True
) -> dict:
    """The score (AUC, or Pearson's r for the turn) within each weapon class
    and their mean over the classes in the waves with
    :data:`MIN_WEAPON_EXAMPLES` examples: the gate's number. A single ridge
    ranks frames badly across weapons whose shots start at rates from 3 to
    27%, which the pooled score mixes in."""
    each = {}
    for c in sorted(set(classes)):
        m = classes == c
        value = score_of(pred[m], y[m], binary)
        each[c] = None if value is None else round(value, 4)
    counted = [
        v
        for c, v in each.items()
        if v is not None
        and c not in ("-", "?")
        and (classes == c).sum() >= MIN_WEAPON_EXAMPLES
    ]
    return {"mean": float(np.mean(counted)) if counted else None, "classes": each}


def score(out: Path, names: list[str], store: Path = STORE) -> dict:
    """Step 3: every feature set of every ``features-<name>.npz`` probed
    for every target; ``scores.json`` (with, per yes/no target and set,
    score within each weapon class and their mean, ``per_weapon``: the
    gate reads the mean, the pooled score is a footnote)."""
    record, arrays = read_targets(out)
    results: dict = {"examples": {}, "targets": {}}
    sets = {}
    for name in names:
        data = np.load(out / f"features-{name}.npz")
        for feat in ("state", "cells", "frame"):
            got = {
                k[: -len(feat) - 2]: data[k]
                for k in data.files
                if k.endswith(f"__{feat}")
            }
            if got:  # a feature file may hold fewer sets (the policy's on Azu's jobs)
                sets[f"{name}:{feat}"] = got
    fit_keys = [j["name"].replace("/", "__") for j in record["fit"]]
    test_keys = [j["name"].replace("/", "__") for j in record["test"]]
    groups = np.concatenate(
        [np.full(len(arrays[f"{k}__t"]), i) for i, k in enumerate(fit_keys)]
    )
    classes = weapon_classes(test_keys, arrays, store)
    for target in (
        "shot_start",
        "throw_start",
        "swim_start",
        "shot_stop",
        "turn_next_left",
        "turn_next",
    ):
        binary = target in BINARY
        y_fit = np.concatenate([arrays[f"{k}__{target}"] for k in fit_keys]).astype(
            np.float64
        )
        y_test = np.concatenate([arrays[f"{k}__{target}"] for k in test_keys]).astype(
            np.float64
        )
        ok_fit, ok_test = ~np.isnan(y_fit), ~np.isnan(y_test)
        entry = {
            "examples": {
                "fit": int(ok_fit.sum()),
                "test": int(ok_test.sum()),
                "rate": float(np.nanmean(y_test)) if binary else None,
            },
            "reference": POLICY_REFERENCE.get(target, {}),
        }
        for set_name, by_job in sets.items():
            x_fit = np.concatenate([by_job[k] for k in fit_keys]).astype(np.float32)
            x_test = np.concatenate([by_job[k] for k in test_keys]).astype(np.float32)
            pred = ridge(
                x_fit[ok_fit], y_fit[ok_fit], groups[ok_fit], x_test[ok_test], binary
            )
            entry[set_name] = score_of(pred, y_test[ok_test], binary)
            if classes is not None:
                entry.setdefault("per_weapon", {})[set_name] = per_weapon(
                    pred, y_test[ok_test], classes[ok_test], binary
                )
            per_job = {}
            offset = 0
            for k in test_keys:
                n = len(arrays[f"{k}__{target}"])
                mask = ok_test[offset : offset + n]
                sub_pred = pred[
                    ok_test[:offset].sum() : ok_test[:offset].sum() + mask.sum()
                ]
                per_job[k.replace("__", "/")] = score_of(
                    sub_pred, y_test[offset : offset + n][mask], binary
                )
                offset += n
            entry[f"{set_name}:per_job"] = per_job
        results["targets"][target] = entry
        print(
            f"probed {target}: "
            + " ".join(
                f"{k} {v:.2f}" for k, v in entry.items() if isinstance(v, float)
            ),
            flush=True,
        )
    (out / "scores.json").write_text(json.dumps(results, indent=1) + "\n")
    return results


def summary(results: dict) -> str:
    """One line per target: the best set by its mean within the weapon
    classes (the gate), and pooled (a footnote)."""
    lines = []
    for target, entry in results["targets"].items():
        pooled = [(k, v) for k, v in entry.items() if isinstance(v, float)]
        within = [
            (k, v["mean"])
            for k, v in entry.get("per_weapon", {}).items()
            if v["mean"] is not None
        ]
        best = max(within or pooled, key=lambda kv: kv[1], default=(None, None))
        if best[0] is None:
            continue
        ref = entry.get("reference", {})
        kind = "within weapons" if within else "pooled"
        lines.append(
            f"{target}: best {best[0]} {best[1]:.2f} {kind} (pooled {entry.get(best[0], float('nan')):.2f})"
            + (
                f", the policy's state {ref['policy_state']:.2f} pooled"
                if "policy_state" in ref
                else ""
            )
        )
    return "; ".join(lines)


def main() -> None:
    """Command line entry point."""
    parser = argparse.ArgumentParser(description="The state encoder's gate probes.")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--targets", action="store_true")
    parser.add_argument(
        "--azu",
        action="store_true",
        help="with --targets: Azu's jobs (the IDM's labels) instead of your sessions",
    )
    parser.add_argument("--splits", type=Path, default=Path("splits.json"))
    parser.add_argument(
        "--features", type=Path, help="a checkpoint whose features to write"
    )
    parser.add_argument("--name", default="v1", help="the feature file's name")
    parser.add_argument(
        "--control",
        action="store_true",
        help="also the pretrained backbone before training (dino)",
    )
    parser.add_argument(
        "--mute",
        action="store_true",
        help="also the checkpoint without sound (<name>-mute), for a model that hears",
    )
    parser.add_argument("--store", type=Path, default=STORE)
    parser.add_argument(
        "--score",
        nargs="*",
        help="score these feature names (default: every features-*.npz)",
    )
    parser.add_argument("--cpu", action="store_true")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    device = torch.device(
        "cuda" if torch.cuda.is_available() and not args.cpu else "cpu"
    )
    if args.targets and args.azu:
        record = write_targets_azu(args.out, args.store)
        print(json.dumps({part: len(jobs) for part, jobs in record.items()}))
    elif args.targets:
        record = write_targets(args.out, args.splits)
        print(json.dumps(record, indent=1))
    if args.features:
        write_features(args.out, args.store, args.features, args.name, device)
        if args.mute:
            write_features(
                args.out, args.store, args.features, f"{args.name}-mute", device, True
            )
    if args.control:
        write_features(args.out, args.store, None, "dino", device)
    if args.score is not None:
        names = args.score or sorted(
            p.stem[len("features-") :] for p in args.out.glob("features-*.npz")
        )
        results = score(args.out, names, args.store)
        print("done; " + summary(results), flush=True)


if __name__ == "__main__":
    main()
