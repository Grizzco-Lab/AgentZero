"""The value of a moment in a wave, and advantage weights for the policy
(AWR, ``doc/agentzero-whiteboard.html`` section 12).

The reward is a golden egg delivered by the team: a rise of the HUD's
counter as ``agentzero-corpus eggs`` reads it (``<channel>/eggs/<video
id>/job-NN.jsonl``, ten samples a second, cleaned per wave). The return of
a moment runs to its wave's end with no discount: the eggs the team will
still deliver in that wave. V estimates it :data:`HZ` times a second
inside each wave with a counter (the King Salmonid's has none) from what a
player sees then:

- the screen: the scene features of the newest sample (SigLIP 2,
  :mod:`agentzero.policy.scene`) and the IDM's tokens averaged over the
  last half second (:mod:`agentzero.policy.corpus`);
- the count (:data:`FEATURES`): eggs so far, the quota, their ratio, the
  pace so far, the seconds into the wave, the wave, the players standing,
  and the team: fixed or random teammates (``<video id>.teams.json``).

V (:class:`ValueNet`) is a small causal transformer over the wave's
samples so far, trained with a Huber loss on Azu's regular jobs (no
Eggstra Work: its waves repeat one scenario; no dives). It is cross-fitted:
the videos are split in two halves, each half's values come from the V
fitted on the other, so no wave is valued by a V that saw it; held-out
videos (``--hold-out``) get the mean of both.

The advantage of a sample is GAE(λ) over those values with γ = 1 within
the wave (:func:`gae`: λ = 0.9 at 2 Hz looks about 5 s ahead). The
policy's frames then weigh ``exp(A / β)`` in its loss, clipped and scaled
to a mean of 1 (:func:`frame_weights`; ``agentzero-policy-tokens
--frame-weights``), the King Salmonid's wave 0.

Usage::

    uv run agentzero-value build --out .cache/value [--hold-out FILE]
    uv run agentzero-value fit --data .cache/value --out runs/value
    uv run agentzero-value weights --data .cache/value --out runs/value
"""

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from agentzero.corpus.eggs import eggs_path, read_eggs, wave_windows
from agentzero.corpus.store import read_segments
from agentzero.idm.train import lr_factor, yield_to_desktop
from agentzero.policy.corpus import CACHE, CORPUS
from agentzero.policy.model import RotaryTransformer
from agentzero.policy.scene import EVERY, SCENE, SCENE_DIM, load_scene
from agentzero.policy.tokens import held_out

HZ = 2
"""Samples a second: a moment's value changes over seconds, not frames."""

FPS = 30

EGGSTRA = {
    "m7M4Bv6DH-g",
    "Oq2dqmuCVDM",
    "KD6OO2oZyxA",
    "esWGd5CFoQM",
    "H60rLLxwIik",
    "hyOZwfmZWBU",
}
"""Azu's Eggstra Work streams (found by eye on 2026-09-29, section 12)."""

TEAMS = ("fixed", "random", "unknown")

FEATURES = 14
"""Numbers a sample of the count: seconds into the wave / 100, eggs / 100,
quota / 50, eggs / quota (at most 3), the pace so far (eggs per 100 s /
100), players standing / 4, standing unknown, quota met, the wave (3), the
team (3)."""

CHECKS = (15, 30, 45, 60, 75)
"""Seconds into a wave at which the final count's forecast is scored."""

TOKEN_DIM = 512


def fill(values: list, first=0) -> np.ndarray:
    """Values with each None the last known one (``first`` before any)."""
    out, last = [], first
    for v in values:
        last = last if v is None else v
        out.append(last)
    return np.array(out, np.float32)


def job_waves(job: dict, rows: list[dict], team: str) -> list[dict]:
    """The counted waves of a job at :data:`HZ` samples a second from its
    countdown's start: the count so far, the quota, the players standing
    and the wave's final count (the last cleaned count in its window)."""
    t = np.array([r["t"] for r in rows])
    out = []
    for wave, (start, end) in zip(job["waves"], wave_windows(job)):
        if wave.get("extra"):
            continue
        inside = [r for r in rows if start <= r["t"] < end]
        counted = [r["delivered"] for r in inside if r["delivered"] is not None]
        if not counted:
            continue
        times = np.arange(wave["start_s"], wave["end_s"], 1 / HZ)
        if len(times) < 2:
            continue
        near = np.clip(np.searchsorted(t, times - 0.05), 0, len(rows) - 1)
        chosen = [rows[i] for i in near]
        quotas = [r["quota"] for r in inside if r["quota"] is not None]
        alive = [r["alive"] for r in chosen]
        out.append(
            {
                "wave": int(wave["wave"]),
                "start_s": float(wave["start_s"]),
                "end_s": float(wave["end_s"]),
                "to_zero": bool(wave.get("to_zero")),
                "team": team,
                "times": times,
                "delivered": fill([r["delivered"] for r in chosen]),
                "quota": fill([r["quota"] for r in chosen], quotas[0] if quotas else 0),
                "alive": fill(alive, 4),
                "alive_known": np.array([a is not None for a in alive]),
                "final": float(counted[-1]),
            }
        )
    return out


def count_features(wave: dict) -> np.ndarray:
    """float32 ``[samples, FEATURES]``: the count a player sees (see
    :data:`FEATURES`)."""
    n = len(wave["times"])
    elapsed = wave["times"] - wave["start_s"]
    d, q = wave["delivered"], np.maximum(wave["quota"], 1)
    x = np.zeros((n, FEATURES), np.float32)
    x[:, 0] = elapsed / 100
    x[:, 1] = d / 100
    x[:, 2] = q / 50
    x[:, 3] = np.minimum(d / q, 3)
    x[:, 4] = d / np.maximum(elapsed, 5)
    x[:, 5] = wave["alive"] / 4
    x[:, 6] = ~wave["alive_known"]
    x[:, 7] = d >= q
    x[:, 8 + min(wave["wave"], 3) - 1] = 1
    x[:, 11 + TEAMS.index(wave["team"])] = 1
    return x


def job_team(corpus: Path, job: dict) -> str:
    path = corpus / Path(job["video"]).with_suffix(".teams.json")
    if not path.exists():
        return "unknown"
    team = json.loads(path.read_text())["jobs"].get(str(job["job"]), {})
    return team.get("team", "unknown") if team.get("team") in TEAMS else "unknown"


def regular_jobs(corpus: Path, channel: str = "Azu") -> list[dict]:
    """A channel's jobs in the index (no dives), Eggstra Work left out."""
    return [
        j
        for j in read_segments(corpus / "segments.jsonl")
        if j["channel"] == channel and j["id"] not in EGGSTRA
    ]


def build(out: Path, corpus: Path, cache: Path, scene_root: Path, held: set) -> None:
    """Every counted wave of Azu's regular jobs as samples: ``scene.npy``
    (float16 ``[N, SCENE_DIM]``), ``tokens.npy`` (float16 ``[N, 512]``),
    ``count.npy`` (float32 ``[N, FEATURES]``), ``delivered.npy`` and
    ``remaining.npy`` (float32 ``[N]``: the eggs so far and still to
    come), and ``waves.json`` (each wave's job, rows and final count)."""
    jobs = regular_jobs(corpus)
    waves, total = [], 0
    for job in jobs:
        name = f"{job['id']}/job-{job['job']:02d}"
        path = eggs_path(corpus, job)
        if not path.exists() or not (cache / f"{name}.npz").exists():
            continue
        for wave in job_waves(job, read_eggs(path), job_team(corpus, job)):
            wave |= {"job": name, "job_start_s": float(job["start_s"])}
            wave["held"] = job["id"] in held or name in held
            waves.append(wave)
            total += len(wave["times"])
    out.mkdir(parents=True, exist_ok=True)

    def array(name, shape, dtype):
        return np.lib.format.open_memmap(
            out / f"{name}.npy", "w+", dtype, (total, *shape)
        )

    scene = array("scene", (SCENE_DIM,), np.float16)
    tokens = array("tokens", (TOKEN_DIM,), np.float16)
    count = array("count", (FEATURES,), np.float32)
    delivered = array("delivered", (), np.float32)
    remaining = array("remaining", (), np.float32)
    row, index, loaded = 0, [], None
    started = time.time()
    for k, wave in enumerate(waves):
        if loaded is None or loaded[0] != wave["job"]:
            z = np.load(cache / f"{wave['job']}.npz")
            job_tokens, valid = z["tokens"], z["valid"]
            job_scene = load_scene(scene_root, wave["job"], len(job_tokens))
            loaded = (wave["job"], job_tokens, valid, job_scene)
        _, job_tokens, valid, job_scene = loaded
        n = len(wave["times"])
        frames = np.round((wave["times"] - wave["job_start_s"]) * FPS).astype(int)
        frames = np.clip(frames, 0, len(job_tokens) - 1)
        rows = slice(row, row + n)
        scene[rows] = job_scene[np.minimum(frames // EVERY, len(job_scene) - 1)]
        for i, f in enumerate(frames):  # the last half second's valid tokens
            lo = max(0, f - FPS // HZ + 1)
            ok = valid[lo : f + 1]
            if ok.any():
                tokens[row + i] = job_tokens[lo : f + 1][ok].astype(np.float32).mean(0)
            else:
                tokens[row + i] = 0
        count[rows] = count_features(wave)
        delivered[rows] = wave["delivered"]
        remaining[rows] = np.maximum(wave["final"] - wave["delivered"], 0)
        index.append(
            {
                key: wave[key]
                for key in (
                    "job",
                    "job_start_s",
                    "wave",
                    "start_s",
                    "end_s",
                    "to_zero",
                    "team",
                    "final",
                    "held",
                )
            }
            | {"row": row, "samples": n, "quota": float(wave["quota"][-1])}
        )
        row += n
        if (k + 1) % 500 == 0:
            print(f"{k + 1} of {len(waves)} waves, {time.time() - started:.0f} s")
    for a in (scene, tokens, count, delivered, remaining):
        a.flush()
    (out / "waves.json").write_text(json.dumps(index) + "\n")
    print(f"{len(waves)} waves, {total} samples in {out}")


class ValueNet(nn.Module):
    """V: the eggs a wave will still bring, at each of its samples, from
    the samples up to it (causal)."""

    def __init__(self, width: int = 256, layers: int = 4, heads: int = 4, dropout=0.1):
        super().__init__()
        self.scene = nn.Sequential(nn.LayerNorm(SCENE_DIM), nn.Linear(SCENE_DIM, width))
        self.tokens = nn.Sequential(
            nn.LayerNorm(TOKEN_DIM), nn.Linear(TOKEN_DIM, width)
        )
        self.count = nn.Linear(FEATURES, width)
        self.drop = nn.Dropout(dropout)
        self.transformer = RotaryTransformer(width, heads, 4, dropout, layers)
        self.head = nn.Linear(width, 1)

    def forward(self, scene, tokens, count) -> torch.Tensor:
        """``[B, T, ...]`` each -> ``[B, T]`` eggs still to come."""
        x = self.scene(scene.float()) + self.tokens(tokens.float())
        x = self.drop(x + self.count(count))
        return self.head(self.transformer(x)).squeeze(-1) * 10


class Waves:
    """The dataset on the GPU, cut into waves."""

    def __init__(self, data: Path, device: torch.device):
        self.index = json.loads((data / "waves.json").read_text())

        def load(name):  # a chunk at a time: little RAM
            array = np.load(data / f"{name}.npy", mmap_mode="r")
            out = torch.empty(
                array.shape, dtype=getattr(torch, array.dtype.name), device=device
            )
            for i in range(0, len(array), 65536):
                chunk = np.ascontiguousarray(array[i : i + 65536])
                out[i : i + len(chunk)] = torch.from_numpy(chunk)
            return out

        self.scene, self.tokens = load("scene"), load("tokens")
        self.count, self.remaining = load("count"), load("remaining")
        self.delivered = load("delivered")
        self.device = device

    def batch(self, waves: list[int]):
        """Padded ``scene, tokens, count, remaining, mask`` of some waves."""
        rows = [self.index[w] for w in waves]
        t = max(r["samples"] for r in rows)
        index = torch.zeros(len(rows), t, dtype=torch.long)
        mask = torch.zeros(len(rows), t, dtype=torch.bool)
        for i, r in enumerate(rows):
            index[i, : r["samples"]] = torch.arange(r["row"], r["row"] + r["samples"])
            mask[i, : r["samples"]] = True
        index, mask = index.to(self.device), mask.to(self.device)
        return (
            self.scene[index],
            self.tokens[index],
            self.count[index],
            self.remaining[index],
            mask,
        )


def predict(model: ValueNet, data: Waves, waves: list[int]) -> dict[int, np.ndarray]:
    """V at every sample of the given waves."""
    model.eval()
    out = {}
    with torch.no_grad(), torch.autocast(data.device.type, torch.bfloat16):
        for i in range(0, len(waves), 64):
            chunk = waves[i : i + 64]
            scene, tokens, count, _, _ = data.batch(chunk)
            values = model(scene, tokens, count).float()
            for k, w in enumerate(chunk):
                out[w] = values[k, : data.index[w]["samples"]].cpu().numpy()
    return out


def fit(
    data: Waves, train: list[int], val: list[int], steps: int, seed: int
) -> tuple[ValueNet, list[dict]]:
    """V fitted on ``train`` waves, the step with the lowest Huber loss on
    ``val`` kept."""
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    model = ValueNet().to(data.device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=0.05)
    best, best_state, log = math.inf, None, []
    remaining = data.remaining.cpu().numpy()
    truth = {
        w: remaining[data.index[w]["row"] :][: data.index[w]["samples"]] for w in val
    }
    for step in range(1, steps + 1):
        model.train()
        for group in optimizer.param_groups:
            group["lr"] = 3e-4 * lr_factor(step - 1, steps, 100)
        scene, tokens, count, remaining, mask = data.batch(
            rng.choice(train, 32).tolist()
        )
        with torch.autocast(data.device.type, torch.bfloat16):
            values = model(scene, tokens, count).float()
        loss = F.huber_loss(values[mask], remaining[mask], delta=5.0)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        if step % 100 == 0 or step == steps:
            got = predict(model, data, val)
            errors = np.concatenate([got[w] - truth[w] for w in val])
            val_loss = float(
                F.huber_loss(
                    torch.from_numpy(errors), torch.zeros(len(errors)), delta=5.0
                )
            )
            log.append({"step": step, "train": loss.item(), "val": val_loss})
            print(
                f"  step {step}: train {loss.item():.2f} val {val_loss:.2f}", flush=True
            )
            if val_loss < best:
                best = val_loss
                best_state = {
                    k: v.detach().clone() for k, v in model.state_dict().items()
                }
    model.load_state_dict(best_state)
    return model, log


def rules(index: list[dict], delivered: np.ndarray, checks=CHECKS) -> dict:
    """The simple rules of section 12 at each check, for every wave
    (``(b)``: the pace so far plus the stream's mean miss over its other
    jobs; ``(d)``: linear in the eggs so far and the quota, fitted on the
    other streams), as forecasts of the final count ``[waves, checks]``."""
    video = np.array([w["job"].split("/")[0] for w in index])
    job = np.array([w["job"] for w in index])
    final = np.array([w["final"] for w in index])
    out = {
        "b": np.zeros((len(index), len(checks))),
        "d": np.zeros((len(index), len(checks))),
    }
    for c, s in enumerate(checks):
        rows = np.array([w["row"] + s * HZ for w in index])
        d = delivered[rows]
        quota = np.array([w["quota"] for w in index])
        pace = d * 100.0 / s
        miss = final - pace
        for i in range(len(index)):
            other = job != job[i]
            same = other & (video == video[i])
            base = miss[same].mean() if same.sum() >= 5 else miss[other].mean()
            out["b"][i, c] = pace[i] + base
            fit_on = video != video[i]
            x = np.stack([np.ones(fit_on.sum()), d[fit_on], quota[fit_on]], 1)
            coef, *_ = np.linalg.lstsq(x, final[fit_on], rcond=None)
            out["d"][i, c] = coef @ [1.0, d[i], quota[i]]
    return out


def gae(delivered: np.ndarray, final: float, values: np.ndarray, lam: float):
    """Advantages of a wave's samples with γ = 1: the reward of sample
    ``k`` is the eggs delivered until the next one (the last one's until
    the wave ends), the value after the wave 0."""
    rewards = np.diff(np.append(delivered, final))
    after = np.append(values[1:], 0.0)
    delta = rewards + after - values
    advantages = np.zeros_like(delta)
    running = 0.0
    for k in range(len(delta) - 1, -1, -1):
        running = delta[k] + lam * running
        advantages[k] = running
    return advantages


def frame_weights(
    index: list[dict],
    advantages: dict[int, np.ndarray],
    cache: Path,
    corpus: Path,
    beta: float,
    clip: float,
) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:
    """Each chosen job's frames' weights: ``exp(A / beta)`` of the sample
    each frame lies in (clipped at ``clip``, scaled to a mean of 1 over the
    weighted frames), 0 in waves without a counter (the King Salmonid's),
    1 elsewhere (outside waves, which training leaves out anyway); and the
    control's: 1 in counted waves, 0 in the others."""
    jobs = {
        f"{j['id']}/job-{j['job']:02d}": j
        for j in read_segments(corpus / "segments.jsonl")
    }
    by_job: dict[str, list[int]] = {}
    for w in advantages:
        by_job.setdefault(index[w]["job"], []).append(w)
    weights, control, counted = {}, {}, []
    for name, waves in by_job.items():
        job = jobs[name]
        frames = len(np.load(cache / f"{name}.npz")["valid"])
        t = job["start_s"] + np.arange(frames) / FPS
        w_job, c_job = np.ones(frames, np.float32), np.ones(frames, np.float32)
        for wave in job["waves"]:  # the King Salmonid's and uncounted waves
            inside = (t >= wave["start_s"]) & (t < wave["end_s"])
            w_job[inside], c_job[inside] = 0, 0
        for w in waves:
            row = index[w]
            inside = np.flatnonzero((t >= row["start_s"]) & (t < row["end_s"]))
            k = np.minimum(
                ((t[inside] - row["start_s"]) * HZ).astype(int), len(advantages[w]) - 1
            )
            w_job[inside] = np.minimum(np.exp(advantages[w][k] / beta), clip)
            c_job[inside] = 1
            counted.append(w_job[inside])
        weights[name], control[name] = w_job, c_job
    mean = np.concatenate(counted).mean()
    for name, w_job in weights.items():
        w_job[control[name] > 0] /= mean
    return weights, control


def main() -> None:
    """Command line entry point."""
    parser = argparse.ArgumentParser(description="V and advantage weights (AWR).")
    sub = parser.add_subparsers(dest="command", required=True)
    b = sub.add_parser("build", help="the samples of every counted wave")
    b.add_argument("--out", type=Path, required=True)
    b.add_argument("--hold-out", type=Path, help="videos or jobs V is not fitted on")
    f = sub.add_parser("fit", help="V cross-fitted, scored against the rules")
    f.add_argument("--steps", type=int, default=3000)
    f.add_argument("--seed", type=int, default=0)
    w = sub.add_parser("weights", help="the policy's frame weights from V")
    w.add_argument("--lam", type=float, default=0.9)
    w.add_argument(
        "--beta", type=float, default=1.0, help="times the advantages' spread"
    )
    w.add_argument("--clip", type=float, default=5.0)
    w.add_argument(
        "--team", default="fixed", help="the jobs weighted: fixed, random or all"
    )
    for p in (f, w):
        p.add_argument("--data", type=Path, required=True)
        p.add_argument("--out", type=Path, required=True)
    for p in (b, w):
        p.add_argument("--corpus", type=Path, default=CORPUS)
        p.add_argument("--cache", type=Path, default=CACHE / "v4")
    b.add_argument("--scene", type=Path, default=SCENE)
    args = parser.parse_args()
    if args.command == "build":
        build(
            args.out,
            args.corpus,
            args.cache,
            args.scene,
            held_out(args.hold_out) if args.hold_out else set(),
        )
        return
    yield_to_desktop()
    if args.command == "fit":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        data = Waves(args.data, device)
        index = data.index
        videos = sorted({w["job"].split("/")[0] for w in index if not w["held"]})
        half = {v: i % 2 for i, v in enumerate(videos)}
        held = [i for i, w in enumerate(index) if w["held"]]
        values: dict[int, list[np.ndarray]] = {}
        logs = {}
        for fold in (0, 1):
            train = [
                i
                for i, w in enumerate(index)
                if not w["held"] and half[w["job"].split("/")[0]] != fold
            ]
            tvids = sorted({index[i]["job"].split("/")[0] for i in train})
            if len(tvids) >= 10:  # every 10th video stops the fit
                val = [i for i in train if index[i]["job"].split("/")[0] in tvids[::10]]
            else:
                val = train[::10]
            train = [i for i in train if i not in set(val)]
            print(
                f"fold {fold}: {len(train)} waves to fit, {len(val)} to stop on",
                flush=True,
            )
            model, logs[fold] = fit(data, train, val, args.steps, args.seed + fold)
            scored = [
                i
                for i, w in enumerate(index)
                if not w["held"] and half[w["job"].split("/")[0]] == fold
            ] + held
            for i, v in predict(model, data, scored).items():
                values.setdefault(i, []).append(v)
            args.out.mkdir(parents=True, exist_ok=True)
            torch.save(model.state_dict(), args.out / f"value-{fold}.pt")
        flat = np.zeros(len(data.remaining), np.float32)
        for i, parts in values.items():
            r = index[i]
            flat[r["row"] : r["row"] + r["samples"]] = np.mean(parts, 0)
        np.save(args.out / "values.npy", flat)
        delivered = data.delivered.cpu().numpy()
        report = score(index, flat, delivered)
        report["log"] = logs
        (args.out / "report.json").write_text(json.dumps(report, indent=1) + "\n")
        return
    index = json.loads((args.data / "waves.json").read_text())
    flat = np.load(args.out / "values.npy")
    delivered = np.load(args.data / "delivered.npy")
    chosen = [
        i
        for i, w in enumerate(index)
        if not w["held"] and (args.team == "all" or w["team"] == args.team)
    ]
    advantages = {}
    for i in chosen:
        r = index[i]
        rows = slice(r["row"], r["row"] + r["samples"])
        advantages[i] = gae(delivered[rows], r["final"], flat[rows], args.lam)
    spread = np.concatenate(list(advantages.values())).std()
    weights, control = frame_weights(
        index, advantages, args.cache, args.corpus, args.beta * spread, args.clip
    )
    np.savez(
        args.out / f"weights-{args.team}.npz",
        **{k.replace("/", "__"): v.astype(np.float16) for k, v in weights.items()},
    )
    np.savez(
        args.out / f"control-{args.team}.npz",
        **{k.replace("/", "__"): v.astype(np.float16) for k, v in control.items()},
    )
    (args.out / f"subset-{args.team}.txt").write_text(
        "".join(f"{k}\n" for k in sorted(weights))
    )
    counted = np.concatenate(
        [w[c > 0] for w, c in zip(weights.values(), control.values())]
    )
    summary = {
        "jobs": len(weights),
        "waves": len(chosen),
        "advantage_spread": float(spread),
        "weight_quantiles": {
            q: float(np.quantile(counted, q / 100)) for q in (1, 10, 50, 90, 99)
        },
        "clipped_share": float((counted >= counted.max() - 1e-6).mean()),
        "effective_share": float(
            counted.sum() ** 2 / (counted**2).sum() / len(counted)
        ),
    }
    (args.out / f"weights-{args.team}.json").write_text(
        json.dumps(summary, indent=1) + "\n"
    )
    print(json.dumps(summary, indent=1))


def score(index: list[dict], values: np.ndarray, delivered: np.ndarray) -> dict:
    """V's forecast of the final count (the eggs so far plus V) against the
    rules', at :data:`CHECKS`, on the waves that ran to 0: mean miss in eggs
    and the share within 5, all waves out of fold, by team, and the held-out
    videos."""
    kept = [
        i
        for i, w in enumerate(index)
        if w["to_zero"] and w["end_s"] - w["start_s"] >= 99
    ]
    sub = [index[i] for i in kept]
    final = np.array([w["final"] for w in sub])
    rows = np.array([[w["row"] + s * HZ for s in CHECKS] for w in sub])
    forecasts = {"V": delivered[rows] + values[rows]} | rules(sub, delivered)
    groups = {
        "all": np.array([not w["held"] for w in sub]),
        "fixed": np.array([not w["held"] and w["team"] == "fixed" for w in sub]),
        "random": np.array([not w["held"] and w["team"] == "random" for w in sub]),
        "held": np.array([w["held"] for w in sub]),
    }
    report = {}
    for group, mask in groups.items():
        if not mask.any():
            continue
        report[group] = {
            "waves": int(mask.sum()),
            "final_mean": float(final[mask].mean()),
        }
        for name, guess in forecasts.items():
            miss = np.abs(guess[mask] - final[mask, None])
            report[group][name] = {
                "mae": [round(float(m), 2) for m in miss.mean(0)],
                "within5": [round(float(m), 3) for m in (miss <= 5).mean(0)],
            }
        print(group, json.dumps(report[group]))
    return report


if __name__ == "__main__":
    main()
