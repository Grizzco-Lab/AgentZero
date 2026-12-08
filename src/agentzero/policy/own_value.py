"""The value of a moment for the player's own events, and advantage weights
for the event policy (AWR on the player's own rewards).

The reward is what the player did himself: the own events of a job as the
rewards labelling gives them (:func:`job_events`; ``runs/rewards/top``,
:mod:`agentzero.rewards.events`): a golden egg of his delivered (1) or
picked up (0.3), a death (-2), and whatever else it labels with a value,
each at its frame (the team's deliveries, a teammate down and the like at
0, as context). The team's eggs
(:mod:`agentzero.policy.value`) gave a V that a simple rule beat at every
horizon: a wave's count is mostly the teammates' and the spawns'. The own
events follow the player's own decisions, a few seconds after them.

The return of store frame ``k`` (ten a second, every
:data:`~agentzero.state.store.EVERY`-th frame) is the discounted sum of the
rewards from it to its wave's end, ``G_k = sum_j gamma^(j - k) r_j`` over
the store frames ``j >= k`` of the same wave (:func:`returns`): ``gamma``
:data:`GAMMA` looks about ten seconds ahead, the time from a decision (to go
for an egg, to turn on a boss) to the event it brings, and short enough
that the rest of the wave (spawns, teammates) does not drown it; a return
to the wave's end without a discount would be mostly the time left. V
(:class:`OwnValueNet`) estimates ``G_k`` from what the player has seen up to
store frame ``k`` (causal over :data:`WINDOW` store frames): the state
encoder's features (its state, its signals, the groups' shares of the
screen, the slots: :mod:`agentzero.policy.objects`), the wave's clock (the
wave, seconds into it, the timer) and the player's own record in the wave
so far (:data:`CLOCK`).

It is cross-fitted as :mod:`agentzero.policy.value` is: the training videos
in two halves, each half valued by the V fitted on the other (10% of its
videos stopping the fit), the held-out videos (``--hold-out``: Azu's
validation and test videos, which the policy never trains on) by the mean
of both, so no frame is valued by a V that saw it.

``check`` scores V out of fold before anything uses it (:func:`check`):
against simple baselines fitted the same way (a constant, the clock alone,
the clock with the player's record so far, and a ridge regression on
everything V reads at that moment, no history), on the return (R², mean
error) and on the moments before the own events (the area under the ROC
curve for a positive event within :data:`SOON` store frames); and around
the events, V's mean at each offset (:func:`event_curves`): it should rise
over the seconds before a defeat, a pickup or a delivery, and drop at a
death.

``weights`` makes the event policy's frame weights from a value (V, a
baseline's, or the mean of V and the ridge's, which on a stand-in reward
forecast better than either: ``--baseline``): the advantage of every store frame by GAE(λ)
over it (:func:`gae`), every frame weighted ``exp(A / (beta std A))``
clipped at ``clip`` and scaled to a mean of 1 over the counted frames
(:func:`frame_weights`), into an npz (``<video>__job-NN``: float16 per
frame) that ``event_train --frame-weights`` reads; jobs it lacks weigh 1.

``goals`` writes each training job's own return to come per frame, the
hindsight goal of ``event_train --goal`` (return-conditioned imitation), and
``set-goal`` copies a checkpoint so that its live play and scorings ask for
another return (none: the unconditioned policy).

Usage::

    uv run python -m agentzero.policy.own_value build --rewards runs/rewards
        --out runs/reward-policy/value-data [--hold-out FILE]
    uv run python -m agentzero.policy.own_value fit --data runs/reward-policy/value-data
        --out runs/reward-policy/value
    uv run python -m agentzero.policy.own_value check --data ... --out ...
    uv run python -m agentzero.policy.own_value weights --data ... --out ...
        [--baseline v] [--beta 1] [--clip 5] [--lam 0.97]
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

from agentzero.corpus.store import read_segments
from agentzero.idm.train import lr_factor, yield_to_desktop
from agentzero.policy.corpus import CACHE, CORPUS
from agentzero.policy.model import RotaryTransformer
from agentzero.policy.objects import EVERY, load_features
from agentzero.policy.tokens import held_out
from agentzero.policy.value import EGGSTRA

FPS = 30

HZ = FPS / EVERY
"""Store frames a second (10)."""

GAMMA = 0.99
"""The discount per store frame: a horizon of about 100 store frames (10 s)."""

LAMBDA = 0.97
"""GAE's λ per store frame: γλ ≈ 0.96, credit about 2.5 s back from an event."""

WINDOW = 128
"""Store frames V reads at most (12.8 s), causal."""

MIN_CONTEXT = 8
"""Store frames of context a training target needs (0.8 s)."""

SOON = 30
"""Store frames (3 s) within which a positive event makes a moment one
"before an event" for the check's AUC."""

CURVE = (-80, 31)
"""Offsets (store frames) of the event curves: 8 s before to 3 s after."""

POSITIVE_KINDS = None
"""The event kinds counted positive in the checks: every kind whose rewards
are positive (None: from the rewards themselves)."""

CLOCK = 14
"""Numbers a store frame of the clock and the player's record: in a wave,
seconds into it / 100, the timer's seconds left / 100, the wave (1-5, five
columns), the extra wave, an Eggstra Work job, the own rewards so far in
the wave / 10, seconds since the last positive own event in the wave / 30
(capped at 1; 1 without one), seconds since the last negative one / 30
(alike), and whether the player has had a negative one in the last 10 s."""


MIN_CONFIDENCE = 0.0
"""Least ``confidence`` of a labelled event for its reward to count
(``build --min-confidence``)."""


def job_events(
    root: Path, name: str, start_s: float, min_confidence: float = MIN_CONFIDENCE
) -> list[tuple[int, str, float]] | None:
    """A job's own events (``name``: ``<video>/job-NN``, starting at
    ``start_s`` in its video) as ``(frame, kind, reward)``, ``frame`` at 30
    fps from the job's start (the token cache's frames), from the rewards
    labelling's ``<root>/<video>/job-NN.jsonl`` (:mod:`agentzero.rewards.events`:
    a first line about the job, then a row per event with its time ``t`` in
    the video, its ``type`` and ``value``, and its ``confidence``; or rows of
    ``frame``, ``kind`` and ``reward``), those under ``min_confidence`` and
    those of another player than the recorder (``who``) with no reward; None
    when the job is not labelled."""
    path = Path(root) / f"{name}.jsonl"
    if not path.is_file():
        return None
    out = []
    for line in path.read_text().splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        if "frame" in row:
            out.append((int(row["frame"]), str(row["kind"]), float(row["reward"])))
            continue
        if "type" not in row:  # the first line: the job itself
            continue
        frame = round((float(row["t"]) - start_s) * FPS)
        sure = float(row.get("confidence", 1.0)) >= min_confidence
        own = row.get("who", "own") == "own"  # a teammate's events: context
        value = float(row["value"]) if sure and own else 0.0
        out.append((frame, str(row["type"]), value))
    return sorted(out)


def wave_clock(job: dict, frames: int) -> tuple[np.ndarray, np.ndarray]:
    """Each store frame's wave (``int16 [K]``: its index in the job's waves,
    -1 outside them) and seconds into it (``float32 [K]``), from the
    segment's waves (``start_s`` and ``end_s`` in the video; frame 0 at the
    job's ``start_s``)."""
    k_frames = (frames + EVERY - 1) // EVERY
    t = job["start_s"] + np.arange(k_frames) * EVERY / FPS
    wave = np.full(k_frames, -1, np.int16)
    into = np.zeros(k_frames, np.float32)
    for i, w in enumerate(job["waves"]):
        inside = (t >= w["start_s"]) & (t < w["end_s"])
        wave[inside] = i
        into[inside] = t[inside] - w["start_s"]
    return wave, into


def store_rewards(events, k_frames: int) -> np.ndarray:
    """float32 ``[K]``: the rewards of the events in each store frame."""
    r = np.zeros(k_frames, np.float32)
    for frame, _, reward in events:
        k = frame // EVERY
        if 0 <= k < k_frames:
            r[k] += reward
    return r


def clock_features(job: dict, wave: np.ndarray, into: np.ndarray, r: np.ndarray):
    """float32 ``[K, CLOCK]``: the clock and the player's record (see
    :data:`CLOCK`), each store frame's from the rewards before it."""
    k_frames = len(wave)
    x = np.zeros((k_frames, CLOCK), np.float32)
    inside = wave >= 0
    x[:, 0] = inside
    x[:, 1] = into / 100
    for i, w in enumerate(job["waves"]):
        here = wave == i
        x[here, 2] = np.maximum(w["end_s"] - w["start_s"] - into[here], 0) / 100
        x[here, 3 + min(int(w["wave"]), 5) - 1] = 1
        x[here, 8] = bool(w.get("extra"))
    x[:, 9] = job["id"] in EGGSTRA
    so_far, since_good, since_bad = 0.0, None, None
    for k in range(k_frames):
        if k == 0 or wave[k] != wave[k - 1]:
            so_far, since_good, since_bad = 0.0, None, None
        x[k, 10] = so_far / 10
        x[k, 11] = 1.0 if since_good is None else min((k - since_good) / HZ / 30, 1)
        x[k, 12] = 1.0 if since_bad is None else min((k - since_bad) / HZ / 30, 1)
        x[k, 13] = since_bad is not None and (k - since_bad) < 10 * HZ
        if wave[k] >= 0:  # what this store frame brings counts from the next
            so_far += r[k]
            if r[k] > 0:
                since_good = k
            elif r[k] < 0:
                since_bad = k
    x[~inside, 10:] = 0
    return x


def returns(r: np.ndarray, wave: np.ndarray, gamma: float = GAMMA) -> np.ndarray:
    """float32 ``[K]``: the discounted return of each store frame to its
    wave's end (0 outside the waves)."""
    g = np.zeros(len(r), np.float32)
    running = 0.0
    for k in range(len(r) - 1, -1, -1):
        if wave[k] < 0:
            running = 0.0
            continue
        if k + 1 >= len(r) or wave[k + 1] != wave[k]:
            running = 0.0  # the wave ends after this store frame
        running = r[k] + gamma * running
        g[k] = running
    return g


def gae(
    r: np.ndarray,
    values: np.ndarray,
    wave: np.ndarray,
    gamma: float = GAMMA,
    lam: float = LAMBDA,
) -> np.ndarray:
    """float32 ``[K]``: GAE(λ) advantages of each store frame over
    ``values``, each wave on its own (the value after its last store frame
    0); 0 outside the waves."""
    a = np.zeros(len(r), np.float32)
    running = 0.0
    for k in range(len(r) - 1, -1, -1):
        if wave[k] < 0:
            running = 0.0
            continue
        last = k + 1 >= len(r) or wave[k + 1] != wave[k]
        after = 0.0 if last else values[k + 1]
        if last:
            running = 0.0
        delta = r[k] + gamma * after - values[k]
        running = delta + gamma * lam * running
        a[k] = running
    return a


def corpus_jobs(corpus_dirs: list[Path]) -> list[dict]:
    """Every job of the corpora's segment indexes (no dives)."""
    return [
        j for root in corpus_dirs for j in read_segments(Path(root) / "segments.jsonl")
    ]


def holder(where: list[Path], name: str) -> Path | None:
    """The first folder of ``where`` holding ``name``."""
    for folder in where:
        if (Path(folder) / name).is_file():
            return Path(folder)
    return None


def cache_frames(path: Path) -> int:
    """A token cache entry's frames (its ``valid`` member alone read)."""
    with np.load(path) as z:
        return len(z["valid"])


def build(
    out: Path,
    rewards: Path,
    features: list[Path],
    cache: list[Path],
    corpus_dirs: list[Path],
    held: set,
    min_confidence: float = MIN_CONFIDENCE,
) -> None:
    """Every labelled job with features as store frames: ``state.npy``,
    ``shares.npy``, ``signals.npy``, ``slot_group.npy``, ``slot_box.npy``
    (the encoder's, :func:`~agentzero.policy.objects.load_features`),
    ``clock.npy`` (:func:`clock_features`), ``reward.npy`` (:func:`store_rewards`),
    ``wave.npy`` (:func:`wave_clock`), and ``jobs.json``: each job's name,
    rows, frames, whether held out, and its events at their store frames."""
    rows, total = [], 0
    for job in corpus_jobs(corpus_dirs):
        name = f"{job['id']}/job-{job['job']:02d}"
        events = job_events(rewards, name, job["start_s"], min_confidence)
        if events is None:
            continue
        f_root, c_root = holder(features, f"{name}.npz"), holder(cache, f"{name}.npz")
        if f_root is None or c_root is None:
            continue
        frames = cache_frames(c_root / f"{name}.npz")
        k_frames = (frames + EVERY - 1) // EVERY
        rows.append((job, name, f_root, frames, events))
        total += k_frames
    if not rows:
        raise SystemExit(f"no labelled job with features under {rewards}")
    out.mkdir(parents=True, exist_ok=True)
    probe = load_features(rows[0][2], rows[0][1], rows[0][3])
    shapes = {k: v.shape[1:] for k, v in probe.items()}

    def array(name, shape, dtype):
        return np.lib.format.open_memmap(
            out / f"{name}.npy", "w+", dtype, (total, *shape)
        )

    arrays = {
        "state": array("state", shapes["state"], np.float16),
        "shares": array("shares", shapes["shares"], np.float16),
        "signals": array("signals", shapes.get("signals", (0,)), np.float16),
        "slot_group": array("slot_group", shapes["slot_group"], np.int8),
        "slot_box": array("slot_box", shapes["slot_box"], np.float16),
    }
    clock = array("clock", (CLOCK,), np.float32)
    reward = array("reward", (), np.float32)
    waves = array("wave", (), np.int16)
    index, row, started = [], 0, time.time()
    for i, (job, name, f_root, frames, events) in enumerate(rows):
        feats = load_features(f_root, name, frames)
        k_frames = (frames + EVERY - 1) // EVERY
        part = slice(row, row + k_frames)
        for key, a in arrays.items():
            if key in feats:
                a[part] = feats[key][:k_frames]
        wave, into = wave_clock(job, frames)
        r = store_rewards(events, k_frames)
        clock[part] = clock_features(job, wave, into, r)
        reward[part] = r
        waves[part] = wave
        index.append(
            {
                "name": name,
                "video": job["id"],
                "channel": job.get("channel"),
                "row": row,
                "samples": k_frames,
                "frames": frames,
                "held": job["id"] in held or name in held,
                "events": [[f // EVERY, kind, value] for f, kind, value in events],
            }
        )
        row += k_frames
        if (i + 1) % 100 == 0:
            print(f"{i + 1} of {len(rows)} jobs, {time.time() - started:.0f} s")
    for a in (*arrays.values(), clock, reward, waves):
        a.flush()
    (out / "jobs.json").write_text(json.dumps(index) + "\n")
    held_jobs = sum(j["held"] for j in index)
    print(f"{len(index)} jobs ({held_jobs} held out), {total} store frames in {out}")


class OwnValueNet(nn.Module):
    """V: the discounted own return at each store frame of a window, from the
    store frames up to it (causal)."""

    def __init__(
        self,
        state: int,
        shares: int,
        signals: int,
        groups: int,
        width: int = 256,
        layers: int = 4,
        heads: int = 4,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.state = nn.Sequential(nn.LayerNorm(state), nn.Linear(state, width))
        self.shares = nn.Linear(shares, width)
        self.signals = nn.Linear(signals, width) if signals else None
        self.group = nn.Embedding(groups + 1, width)
        self.box = nn.Linear(5, width)
        self.clock = nn.Linear(CLOCK, width)
        self.drop = nn.Dropout(dropout)
        self.transformer = RotaryTransformer(width, heads, 4, dropout, layers)
        self.head = nn.Linear(width, 1)
        self.groups = groups

    def forward(self, x: dict) -> torch.Tensor:
        """``[B, T, ...]`` inputs (:meth:`Samples.window`) -> ``[B, T]``."""
        h = self.state(x["state"].float()) + self.shares(x["shares"].float() * 10)
        if self.signals is not None:
            h = h + self.signals(x["signals"].float())
        group = x["slot_group"].long()
        empty = group < 0
        slots = self.group(torch.where(empty, self.groups, group))
        slots = slots + self.box(x["slot_box"].float())
        slots = slots.masked_fill(empty[..., None], 0.0)
        h = h + slots.sum(-2) / (~empty).sum(-1, keepdim=True).clamp(min=1)
        h = self.drop(h + self.clock(x["clock"]))
        return self.head(self.transformer(h)).squeeze(-1)


INPUTS = ("state", "shares", "signals", "slot_group", "slot_box", "clock")


class Samples:
    """The built store frames (:func:`build`) on ``device``, read by windows."""

    def __init__(self, data: Path, device: torch.device, gamma: float = GAMMA):
        self.jobs = json.loads((data / "jobs.json").read_text())
        self.device = device

        def load(name):  # a chunk at a time: little RAM
            array = np.load(data / f"{name}.npy", mmap_mode="r")
            out = torch.empty(
                array.shape, dtype=getattr(torch, array.dtype.name), device=device
            )
            for i in range(0, len(array), 1 << 16):
                chunk = np.ascontiguousarray(array[i : i + (1 << 16)])
                out[i : i + len(chunk)] = torch.from_numpy(chunk.copy())
            return out

        self.inputs = {k: load(k) for k in INPUTS}
        self.reward = np.load(data / "reward.npy")
        self.wave = np.load(data / "wave.npy")
        self.gamma = gamma
        self.g = returns(self.reward, self.wave, gamma)
        self.target = torch.from_numpy(self.g).to(device)
        self.counted = torch.from_numpy(self.wave >= 0).to(device)

    def sizes(self) -> dict:
        return {
            "state": self.inputs["state"].shape[1],
            "shares": self.inputs["shares"].shape[1],
            "signals": self.inputs["signals"].shape[1],
        }

    def window(self, rows: torch.Tensor) -> dict:
        """The inputs at ``rows`` (long ``[B, T]``)."""
        return {k: v[rows] for k, v in self.inputs.items()}

    def job_rows(self, j: int) -> slice:
        job = self.jobs[j]
        return slice(job["row"], job["row"] + job["samples"])


def window_rows(samples: int, length: int = WINDOW) -> list[tuple[int, int, int]]:
    """``(start, keep_from, keep_to)`` of the windows that value a job of
    ``samples`` store frames: each store frame once, from a window giving it
    at least ``length // 2`` store frames of context (but the job's first
    ``length``, from its first window)."""
    if samples <= length:
        return [(0, 0, samples)]
    half = length // 2
    out, covered, i = [(0, 0, length)], length, 1
    while covered < samples:
        start = min(i * half, samples - length)
        out.append((start, covered - start, length))
        covered, i = start + length, i + 1
    return out


@torch.no_grad()
def predict(
    model: OwnValueNet, data: Samples, jobs: list[int]
) -> dict[int, np.ndarray]:
    """V at every store frame of the given jobs."""
    model.eval()
    pieces = []
    for j in jobs:
        a = data.jobs[j]["row"]
        for start, lo, hi in window_rows(data.jobs[j]["samples"]):
            pieces.append((j, a + start, lo, hi))
    out = {j: np.zeros(data.jobs[j]["samples"], np.float32) for j in jobs}
    for i in range(0, len(pieces), 128):
        chunk = pieces[i : i + 128]
        length = max(
            min(WINDOW, data.jobs[j]["samples"]) for j, _, _, _ in chunk
        )  # a short job alone pads
        rows = torch.stack(
            [
                torch.clamp(
                    torch.arange(a, a + length, device=data.device),
                    max=data.jobs[j]["row"] + data.jobs[j]["samples"] - 1,
                )
                for j, a, _, _ in chunk
            ]
        )
        with torch.autocast(data.device.type, torch.bfloat16):
            values = model(data.window(rows)).float().cpu().numpy()
        for (j, a, lo, hi), v in zip(chunk, values):
            first = a - data.jobs[j]["row"]
            out[j][first + lo : first + hi] = v[lo:hi]
    model.train()
    return out


def fit(
    data: Samples,
    train: list[int],
    val: list[int],
    steps: int,
    seed: int,
    size: dict | None = None,
) -> tuple[OwnValueNet, list[dict]]:
    """V fitted on ``train`` jobs (windows drawn at random, every target with
    :data:`MIN_CONTEXT` store frames before it), the step with the lowest
    Huber loss on ``val``'s counted store frames kept; ``size``: the net's
    ``width``, ``layers`` and ``dropout`` (:class:`OwnValueNet`'s defaults)."""
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    groups = int(data.inputs["slot_group"].max().item()) + 1
    model = OwnValueNet(**data.sizes(), groups=max(groups, 1), **(size or {}))
    model = model.to(data.device)
    with torch.no_grad():  # start at the mean return
        rows = np.concatenate([np.arange(len(data.g))[data.job_rows(j)] for j in train])
        model.head.bias.fill_(float(data.g[rows][data.wave[rows] >= 0].mean()))
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=0.05)
    sizes = np.array([data.jobs[j]["samples"] for j in train])
    chance = sizes / sizes.sum()
    pos = torch.arange(WINDOW, device=data.device)
    truth = {j: data.g[data.job_rows(j)] for j in val}
    inside = {j: data.wave[data.job_rows(j)] >= 0 for j in val}
    best, best_state, log = math.inf, None, []
    for step in range(1, steps + 1):
        for group in optimizer.param_groups:
            group["lr"] = 3e-4 * lr_factor(step - 1, steps, 100)
        picked = rng.choice(len(train), 64, p=chance)
        starts = []
        for p in picked:
            job = data.jobs[train[p]]
            first = rng.integers(0, max(job["samples"] - WINDOW, 0) + 1)
            starts.append(job["row"] + first)
        rows = torch.tensor(starts, device=data.device)[:, None] + pos
        ends = torch.tensor(
            [
                data.jobs[train[p]]["row"] + data.jobs[train[p]]["samples"]
                for p in picked
            ],
            device=data.device,
        )
        valid = rows < ends[:, None]
        rows = torch.minimum(rows, ends[:, None] - 1)
        with torch.autocast(data.device.type, torch.bfloat16):
            values = model(data.window(rows)).float()
        mask = valid & data.counted[rows] & (pos >= MIN_CONTEXT)
        loss = F.huber_loss(values[mask], data.target[rows][mask], delta=1.0)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        if step % 200 == 0 or step == steps:
            got = predict(model, data, val)
            errors = np.concatenate([(got[j] - truth[j])[inside[j]] for j in val])
            val_loss = float(
                F.huber_loss(
                    torch.from_numpy(errors), torch.zeros(len(errors)), delta=1.0
                )
            )
            log.append({"step": step, "train": loss.item(), "val": val_loss})
            print(
                f"  step {step}: train {loss.item():.4f} val {val_loss:.4f}", flush=True
            )
            if val_loss < best:
                best = val_loss
                best_state = {
                    k: v.detach().clone() for k, v in model.state_dict().items()
                }
    model.load_state_dict(best_state)
    return model, log


def folds(jobs: list[dict]) -> tuple[dict[str, int], list[int]]:
    """Each training video's half (alternating in id order) and the held-out
    jobs' indices."""
    videos = sorted({j["video"] for j in jobs if not j["held"]})
    return {v: i % 2 for i, v in enumerate(videos)}, [
        i for i, j in enumerate(jobs) if j["held"]
    ]


def stopping_split(jobs: list[dict], chosen: list[int]) -> tuple[list[int], list[int]]:
    """``chosen`` (job indices) less every 10th of their videos, which stop
    the fit (every 10th job with fewer than 10 videos)."""
    videos = sorted({jobs[i]["video"] for i in chosen})
    if len(videos) >= 10:
        stop = set(videos[::10])
        val = [i for i in chosen if jobs[i]["video"] in stop]
    else:
        val = chosen[::10]
    picked = set(val)
    return [i for i in chosen if i not in picked], val


LEFT_BIN_S = 2.0
"""Seconds of the timer a bin of the clock baseline spans."""


def slot_summary(slot_group: np.ndarray, slot_box: np.ndarray) -> np.ndarray:
    """float32 ``[N, 7]``: the slots in use, the nearest one's distance to the
    crosshair, and their boxes' mean (x, y, size, distance, confidence)."""
    used = slot_group >= 0
    n = used.sum(-1, keepdims=True)
    box = slot_box.astype(np.float32)
    mean = (box * used[..., None]).sum(1) / np.maximum(n, 1)
    nearest = np.where(used, box[..., 3], np.inf).min(-1, keepdims=True)
    nearest = np.where(np.isfinite(nearest), nearest, 2.0)
    return np.concatenate([n / used.shape[1], nearest, mean], 1).astype(np.float32)


def baseline_inputs(data: Path, rows: np.ndarray, kind: str) -> np.ndarray:
    """The design matrix of a baseline (:func:`baselines`) at ``rows``: the
    clock's bins of seconds left (``clock``), with the clock and the player's
    record (``record``), with everything V reads at that moment
    (``ridge``)."""
    clock = np.load(data / "clock.npy", mmap_mode="r")[rows]
    left = clock[:, 2] * 100
    bins = np.zeros((len(rows), int(100 / LEFT_BIN_S) + 1), np.float32)
    bins[
        np.arange(len(rows)),
        np.clip((left / LEFT_BIN_S).astype(int), 0, bins.shape[1] - 1),
    ] = 1
    parts = [bins]
    if kind in ("record", "ridge"):
        parts.append(clock)
    if kind == "ridge":
        for name in ("state", "shares", "signals"):
            parts.append(
                np.load(data / f"{name}.npy", mmap_mode="r")[rows].astype(np.float32)
            )
        group = np.load(data / "slot_group.npy", mmap_mode="r")[rows]
        box = np.load(data / "slot_box.npy", mmap_mode="r")[rows]
        parts.append(slot_summary(group, box))
    return np.concatenate(parts, 1)


BASELINES = ("const", "clock", "record", "ridge")


CHUNK = 1 << 17
"""Rows a baseline reads at once (little RAM)."""


def ridge_fit(design, rows: np.ndarray, y: np.ndarray, alpha: float = 1.0):
    """Ridge regression's coefficients (the last the intercept, not
    penalised) on the rows ``design(rows)`` gives, read :data:`CHUNK` at a
    time: the normal equations summed in float64, each column penalised by
    ``alpha`` times its variance (a ridge on the standardised columns)."""
    zz = zy = total = square = None
    for i in range(0, len(rows), CHUNK):
        x = design(rows[i : i + CHUNK]).astype(np.float64)
        z = np.concatenate([x, np.ones((len(x), 1))], 1)
        part = (z.T @ z, z.T @ y[i : i + CHUNK], x.sum(0), (x**2).sum(0))
        if zz is None:
            zz, zy, total, square = part
        else:
            zz, zy = zz + part[0], zy + part[1]
            total, square = total + part[2], square + part[3]
    n = len(rows)
    var = square / n - (total / n) ** 2
    var = np.maximum(var, 1e-4 * square / n + 1e-8)  # constant columns too
    penalty = np.diag(np.append(alpha * var, 0.0))
    return np.linalg.solve(zz + penalty, zy)


def baselines(
    data: Path, jobs: list[dict], g: np.ndarray, wave: np.ndarray
) -> dict[str, np.ndarray]:
    """Each baseline's value at every store frame, cross-fitted as V is
    (:func:`folds`): a constant (``const``), the clock's bins of seconds left
    (``clock``), with the clock and the player's record (``record``), and a
    ridge regression on everything V reads at that moment, no history
    (``ridge``); the held-out jobs the mean of both halves'."""
    half, held = folds(jobs)
    out = {k: np.zeros(len(g), np.float32) for k in BASELINES}
    counts = np.zeros(len(g), np.float32)

    def rows_of(chosen):
        return np.concatenate(
            [
                np.arange(jobs[i]["row"], jobs[i]["row"] + jobs[i]["samples"])
                for i in chosen
            ]
        )

    for fold in (0, 1):
        fit_on = [
            i for i, j in enumerate(jobs) if not j["held"] and half[j["video"]] != fold
        ]
        scored = [
            i for i, j in enumerate(jobs) if not j["held"] and half[j["video"]] == fold
        ]
        a, b = rows_of(fit_on), rows_of(scored + held)
        a = a[wave[a] >= 0]
        out["const"][b] += g[a].mean()
        for kind in BASELINES[1:]:
            coef = ridge_fit(
                lambda rows, kind=kind: baseline_inputs(data, rows, kind), a, g[a]
            )
            got = np.zeros(len(b), np.float32)
            for i in range(0, len(b), CHUNK):
                part = b[i : i + CHUNK]
                got[i : i + len(part)] = (
                    baseline_inputs(data, part, kind) @ coef[:-1] + coef[-1]
                )
            out[kind][b] += got
        counts[b] += 1
    for v in out.values():
        v /= np.maximum(counts, 1)
    return out


def auc(scores: np.ndarray, labels: np.ndarray) -> float:
    """The area under the ROC curve (ties shared), NaN without both classes."""
    from scipy.stats import rankdata

    labels = labels.astype(bool)
    pos, neg = labels.sum(), (~labels).sum()
    if not pos or not neg:
        return float("nan")
    ranks = rankdata(scores)
    return float((ranks[labels].sum() - pos * (pos + 1) / 2) / (pos * neg))


def soon(jobs: list[dict], n: int, positive: bool, within: int = SOON) -> np.ndarray:
    """bool ``[N]``: store frames with an own event of that sign at or
    within ``within`` store frames after them, in the same job."""
    out = np.zeros(n, bool)
    for job in jobs:
        for k, _, value in job["events"]:
            if (value > 0) == positive and value != 0:
                a = job["row"] + max(k - within, 0)
                out[a : job["row"] + min(k, job["samples"] - 1) + 1] = True
    return out


def event_curves(
    jobs: list[dict], values: dict[str, np.ndarray], wave: np.ndarray
) -> dict:
    """Each value's mean around the own events of each kind (and the
    positive and negative ones together), relative to its value at the first
    offset (:data:`CURVE`), over the events whose offsets all lie in their
    wave: ``rise`` (0.5 s before against 5 s before), ``step`` (1 s after
    against 1 s before) and the curve every 0.5 s."""
    lo, hi = CURVE
    offsets = np.arange(lo, hi)
    by_kind: dict[str, list[int]] = {}
    for job in jobs:
        for k, kind, value in job["events"]:
            if not (0 <= k + lo and k + hi <= job["samples"]):
                continue
            rows = job["row"] + k + offsets
            if (
                not (wave[rows] == wave[job["row"] + k]).all()
                or wave[job["row"] + k] < 0
            ):
                continue
            by_kind.setdefault(kind, []).append(job["row"] + k)
            if value:
                sign = "positive" if value > 0 else "negative"
                by_kind.setdefault(sign, []).append(job["row"] + k)
    out = {}
    for kind, at in sorted(by_kind.items()):
        at = np.array(at)
        rows = at[:, None] + offsets
        out[kind] = {"events": len(at)}
        for name, v in values.items():
            curve = v[rows].mean(0) - v[rows[:, 0]].mean()
            at = {o: float(curve[o - lo]) for o in (-50, -10, -5, 10)}
            out[kind][name] = {
                "rise": round(at[-5] - at[-50], 4),
                "step": round(at[10] - at[-10], 4),
                "curve": [round(float(c), 4) for c in curve[:: int(HZ // 2)]],
            }
    return out


def check(data: Path, values: np.ndarray, base: dict[str, np.ndarray]) -> dict:
    """V against the baselines out of fold (:func:`baselines`), on the
    training videos' jobs and the held-out ones: R² and mean absolute error
    on the return, AUC for a positive event within :data:`SOON` store frames
    (and for a negative one, ranked low), on every counted store frame and
    mid-wave (10 s in, 10 s left), and the event curves
    (:func:`event_curves`)."""
    jobs = json.loads((data / "jobs.json").read_text())
    reward = np.load(data / "reward.npy")
    wave = np.load(data / "wave.npy")
    gamma = (
        float(json.loads((data / "fit.json").read_text())["gamma"])
        if (data / "fit.json").exists()
        else GAMMA
    )
    g = returns(reward, wave, gamma)
    clock = np.load(data / "clock.npy", mmap_mode="r")
    counted = wave >= 0
    mid = counted & (clock[:, 1] * 100 >= 10) & (clock[:, 2] * 100 >= 10)
    good, bad = soon(jobs, len(g), True), soon(jobs, len(g), False)
    held = np.zeros(len(g), bool)
    for job in jobs:
        if job["held"]:
            held[job["row"] : job["row"] + job["samples"]] = True
    every = {"V": values, "V+ridge": (values + base["ridge"]) / 2} | base
    report = {"gamma": gamma, "store_frames": int(counted.sum())}
    for group, chosen in (("out_of_fold", counted & ~held), ("held", counted & held)):
        if not chosen.any():
            continue
        y = g[chosen]
        part = {
            "store_frames": int(chosen.sum()),
            "return_mean": round(float(y.mean()), 4),
            "return_std": round(float(y.std()), 4),
            "positive_soon": round(float(good[chosen].mean()), 4),
            "negative_soon": round(float(bad[chosen].mean()), 4),
        }
        for name, v in every.items():
            err = v[chosen] - y
            m = chosen & mid
            part[name] = {
                "r2": round(float(1 - (err**2).mean() / y.var()), 4),
                "mae": round(float(np.abs(err).mean()), 4),
                "auc_positive": round(auc(v[chosen], good[chosen]), 4),
                "auc_positive_mid": round(auc(v[m], good[m]), 4),
                "auc_negative": round(auc(-v[chosen], bad[chosen]), 4),
            }
        report[group] = part
        print(group, json.dumps(part), flush=True)
    report["events"] = event_curves(jobs, every | {"return": g}, wave)
    for kind, row in report["events"].items():
        print(
            f"{kind} ({row['events']}): "
            + ", ".join(
                f"{name} rise {row[name]['rise']:+.3f} step {row[name]['step']:+.3f}"
                for name in ("return", "V", "V+ridge", "ridge", "clock")
            ),
            flush=True,
        )
    return report


def frame_weights(
    jobs: list[dict],
    reward: np.ndarray,
    wave: np.ndarray,
    values: np.ndarray,
    beta: float,
    clip: float,
    gamma: float = GAMMA,
    lam: float = LAMBDA,
) -> tuple[dict[str, np.ndarray], dict]:
    """Each training job's frame weights (``float32 [frames]``, the held-out
    jobs left out): ``exp(A / (beta std A))`` of the store frame each frame
    lies in (GAE over ``values``, :func:`gae`), clipped at ``clip`` and scaled
    to a mean of 1 over the counted store frames (those in a wave), 1
    outside the waves; and a summary (the advantages' spread, the weights'
    quantiles, the share clipped, the effective share of the frames, and the
    mean weight over the :data:`SOON` store frames before each kind of event
    against the rest)."""
    chosen = [j for j in jobs if not j["held"]]
    adv = {}
    for job in chosen:
        rows = slice(job["row"], job["row"] + job["samples"])
        adv[job["name"]] = gae(reward[rows], values[rows], wave[rows], gamma, lam)
    inside = {
        job["name"]: wave[job["row"] : job["row"] + job["samples"]] >= 0
        for job in chosen
    }
    flat = np.concatenate([adv[n][inside[n]] for n in adv])
    spread = float(flat.std())
    store_w = {
        n: np.where(inside[n], np.minimum(np.exp(a / (beta * spread)), clip), 1.0)
        for n, a in adv.items()
    }
    counted = np.concatenate([store_w[n][inside[n]] for n in store_w])
    mean = float(counted.mean())
    out = {}
    for job in chosen:
        n = job["name"]
        w = np.where(inside[n], store_w[n] / mean, 1.0).astype(np.float32)
        out[n] = np.repeat(w, EVERY)[: job["frames"]]
    counted = counted / mean
    before: dict[str, list[np.ndarray]] = {}
    for job in chosen:
        w = store_w[job["name"]] / mean
        for k, kind, _ in job["events"]:
            span = w[max(k - SOON, 0) : k + 1][
                inside[job["name"]][max(k - SOON, 0) : k + 1]
            ]
            before.setdefault(kind, []).append(span)
    summary = {
        "jobs": len(out),
        "beta": beta,
        "clip": clip,
        "gamma": gamma,
        "lam": lam,
        "advantage_spread": spread,
        "weight_quantiles": {
            q: round(float(np.quantile(counted, q / 100)), 4)
            for q in (1, 10, 50, 90, 99)
        },
        "clipped_share": float((counted >= clip / mean - 1e-6).mean()),
        "effective_share": float(
            counted.sum() ** 2 / (counted**2).sum() / len(counted)
        ),
        "before_events": {
            kind: round(float(np.concatenate(spans).mean()), 4)
            for kind, spans in sorted(before.items())
            if spans
        },
    }
    return out, summary


def job_returns(jobs: list[dict], reward: np.ndarray, wave: np.ndarray, gamma: float):
    """Each training job's own return to come at each frame (``float32
    [frames]``, the store frame's :func:`returns`; 0 outside the waves), the
    held-out jobs left out: the hindsight goal of ``event_train --goal``."""
    out = {}
    for job in jobs:
        if job["held"]:
            continue
        rows = slice(job["row"], job["row"] + job["samples"])
        g = returns(reward[rows], wave[rows], gamma)
        out[job["name"]] = np.repeat(g, EVERY)[: job["frames"]]
    return out


def set_goal(path: Path, out: Path, value: float | None) -> None:
    """A copy of an event checkpoint (``path``) whose live play and scorings
    ask for the own return ``value`` (None: no goal, the unconditioned
    policy), with the goal it asks for in its ``goal`` field."""
    from agentzero.policy.events import CHECKPOINT_PICKLE, goal_features

    saved = torch.load(
        path, map_location="cpu", weights_only=False, pickle_module=CHECKPOINT_PICKLE
    )
    if "goal_default" not in saved["model"]:
        raise SystemExit(f"{path} reads no goal (event_train --goal)")
    saved["model"]["goal_default"] = torch.from_numpy(goal_features(value))
    saved["goal"] = value
    out.parent.mkdir(parents=True, exist_ok=True)
    torch.save(saved, out)
    args = path.parent / "args.json"
    if args.is_file() and not (out.parent / "args.json").exists():
        (out.parent / "args.json").write_text(args.read_text())


def main() -> None:
    """Command line entry point."""
    parser = argparse.ArgumentParser(description="V on the own events, and weights.")
    sub = parser.add_subparsers(dest="command", required=True)
    b = sub.add_parser("build", help="the store frames of every labelled job")
    b.add_argument("--rewards", type=Path, required=True)
    b.add_argument("--out", type=Path, required=True)
    b.add_argument(
        "--features",
        type=Path,
        nargs="+",
        default=[
            Path("runs/events/features/v6"),
            Path("runs/events/features/v6-others"),
        ],
    )
    b.add_argument(
        "--cache",
        type=Path,
        nargs="+",
        default=[CACHE / "v4", CACHE.parent / "corpus-others" / "v4"],
    )
    b.add_argument("--corpus-dir", type=Path, nargs="+", default=[CORPUS])
    b.add_argument(
        "--hold-out",
        type=Path,
        nargs="*",
        default=[Path("runs/events/val-azu-videos.txt")],
        help="files of videos or jobs V is not fitted on (the policy's held-out)",
    )
    b.add_argument(
        "--test-videos", nargs="*", default=["KD6OO2oZyxA"], help="held out too"
    )
    b.add_argument("--min-confidence", type=float, default=MIN_CONFIDENCE)
    f = sub.add_parser("fit", help="V cross-fitted, then checked")
    f.add_argument("--steps", type=int, default=3000)
    f.add_argument("--seed", type=int, default=0)
    f.add_argument("--gamma", type=float, default=GAMMA)
    f.add_argument("--width", type=int, default=256)
    f.add_argument("--layers", type=int, default=4)
    f.add_argument("--dropout", type=float, default=0.1)
    c = sub.add_parser("check", help="V against the baselines (after fit)")
    r = sub.add_parser("goals", help="the own return to come per frame (--goal)")
    r.add_argument("--name", default="goals")
    s_ = sub.add_parser("set-goal", help="a checkpoint asking for another goal")
    s_.add_argument("checkpoint", type=Path)
    s_.add_argument(
        "--value", type=float, help="the own return asked for (none: no goal)"
    )
    s_.add_argument("--to", type=Path, required=True, help="the new checkpoint")
    w = sub.add_parser("weights", help="the event policy's frame weights")
    w.add_argument(
        "--baseline",
        default="V",
        choices=("V", "V+ridge", *BASELINES),
        help="the value the advantages are taken over (V+ridge: their mean)",
    )
    w.add_argument(
        "--beta", type=float, default=1.0, help="times the advantages' spread"
    )
    w.add_argument("--clip", type=float, default=5.0)
    w.add_argument("--lam", type=float, default=LAMBDA)
    w.add_argument("--name", help="the npz's stem (default weights-<baseline>-b<beta>)")
    for p in (f, c, w, r):
        p.add_argument("--data", type=Path, required=True)
        p.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(4)
    if args.command == "build":
        held = set(args.test_videos)
        for path in args.hold_out or []:
            held |= held_out(path)
        build(
            args.out,
            args.rewards,
            args.features,
            args.cache,
            args.corpus_dir,
            held,
            args.min_confidence,
        )
        return
    if args.command == "set-goal":
        set_goal(args.checkpoint, args.to, args.value)
        print(f"{args.to}: asks for an own return of {args.value}")
        return
    if args.command == "goals":
        jobs = json.loads((args.data / "jobs.json").read_text())
        reward, wave = (
            np.load(args.data / "reward.npy"),
            np.load(args.data / "wave.npy"),
        )
        fit_json = args.data / "fit.json"
        gamma = (
            json.loads(fit_json.read_text())["gamma"] if fit_json.exists() else GAMMA
        )
        goals = job_returns(jobs, reward, wave, gamma)
        args.out.mkdir(parents=True, exist_ok=True)
        np.savez(
            args.out / f"{args.name}.npz",
            **{k.replace("/", "__"): v.astype(np.float16) for k, v in goals.items()},
        )
        flat = np.concatenate([g[g > 0] for g in goals.values()])
        quantiles = {
            q: round(float(np.quantile(flat, q / 100)), 3) for q in (10, 50, 75, 90, 95)
        }
        summary = {"jobs": len(goals), "gamma": gamma, "quantiles_in_waves": quantiles}
        (args.out / f"{args.name}.json").write_text(
            json.dumps(summary, indent=1) + "\n"
        )
        print(json.dumps(summary))
        return
    if args.command == "fit":
        yield_to_desktop()
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        data = Samples(args.data, device, args.gamma)
        jobs = data.jobs
        half, held = folds(jobs)
        values = np.zeros(len(data.g), np.float32)
        counts = np.zeros(len(data.g), np.float32)
        logs = {}
        args.out.mkdir(parents=True, exist_ok=True)
        for fold in (0, 1):
            train = [
                i
                for i, j in enumerate(jobs)
                if not j["held"] and half[j["video"]] != fold
            ]
            train, val = stopping_split(jobs, train)
            print(
                f"fold {fold}: {len(train)} jobs to fit, {len(val)} to stop on",
                flush=True,
            )
            size = {"width": args.width, "layers": args.layers, "dropout": args.dropout}
            model, logs[fold] = fit(
                data, train, val, args.steps, args.seed + fold, size
            )
            scored = [
                i
                for i, j in enumerate(jobs)
                if not j["held"] and half[j["video"]] == fold
            ]
            for i, v in predict(model, data, scored + held).items():
                rows = data.job_rows(i)
                values[rows] += v
                counts[rows] += 1
            torch.save(
                {
                    "model": model.state_dict(),
                    "sizes": data.sizes() | size,
                    "gamma": args.gamma,
                },
                args.out / f"value-{fold}.pt",
            )
        values /= np.maximum(counts, 1)
        np.save(args.out / "values.npy", values)
        (args.data / "fit.json").write_text(json.dumps({"gamma": args.gamma}) + "\n")
        (args.out / "fit-log.json").write_text(json.dumps(logs) + "\n")
        del data
    if args.command in ("fit", "check"):
        jobs = json.loads((args.data / "jobs.json").read_text())
        reward, wave = (
            np.load(args.data / "reward.npy"),
            np.load(args.data / "wave.npy"),
        )
        gamma = json.loads((args.data / "fit.json").read_text())["gamma"]
        base = baselines(args.data, jobs, returns(reward, wave, gamma), wave)
        np.savez(args.out / "baselines.npz", **base)
        report = check(args.data, np.load(args.out / "values.npy"), base)
        (args.out / "check.json").write_text(json.dumps(report, indent=1) + "\n")
        return
    jobs = json.loads((args.data / "jobs.json").read_text())
    reward, wave = np.load(args.data / "reward.npy"), np.load(args.data / "wave.npy")
    gamma = json.loads((args.data / "fit.json").read_text())["gamma"]
    base = np.load(args.out / "baselines.npz")
    if args.baseline == "V":
        values = np.load(args.out / "values.npy")
    elif args.baseline == "V+ridge":
        values = (np.load(args.out / "values.npy") + base["ridge"]) / 2
    else:
        values = base[args.baseline]
    weights, summary = frame_weights(
        jobs, reward, wave, values, args.beta, args.clip, gamma, args.lam
    )
    name = args.name or f"weights-{args.baseline.lower()}-b{args.beta:g}"
    np.savez(
        args.out / f"{name}.npz",
        **{k.replace("/", "__"): v.astype(np.float16) for k, v in weights.items()},
    )
    summary["baseline"] = args.baseline
    (args.out / f"{name}.json").write_text(json.dumps(summary, indent=1) + "\n")
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
