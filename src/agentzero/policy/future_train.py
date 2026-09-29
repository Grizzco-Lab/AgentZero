"""Training v2 (:mod:`agentzero.policy.future`) on the IDM's cached features.

``agentzero-label-corpus`` keeps, for every labelled corpus job and (with
``--sessions``) every job session of the player, each frame's policy token
and cell motion (:func:`agentzero.policy.corpus.save_job`). From them
:class:`FeatureStore` recovers what v2 needs, the IDM's own frame vectors
(a policy token is the frame vector :data:`~agentzero.policy.future.LAG`
frames earlier plus the cell motion's token, which the IDM's flow encoder
recomputes from the motion), and holds them for all tracks in one tensor
on the GPU, so windows are gathered by indexing, without decoding or
loader processes (45 h of video take about 5 GB in float16).

Two stages:

- ``--stage predictor``: the :class:`~agentzero.policy.future.FuturePredictor`
  on every labelled corpus job the index still lists (dives left out) and
  the player's own training jobs (``--own-share`` of the windows), no
  controller input needed: the loss is the squared error of the predicted
  IDM tokens, each dimension in units of its spread (``feature_std``),
  averaged over the frames ``t - 1`` to ``t + horizon``, plus the cell
  motion's (smooth L1, :data:`MOTION_WEIGHT`). Validated on the player's
  held-out jobs, stopped early on that loss.
- ``--stage readout``: the :class:`~agentzero.policy.future.Readout` (the
  IDM's time model) adapted to windows whose newest tokens are
  predicted, the predictor frozen. ``--targets labels`` trains on the
  player's own training jobs and their controller input (the IDM's loss);
  ``--targets distill`` on the same data as the predictor with no labels:
  the targets are the frozen IDM's outputs for the same frame from a
  window of measured tokens centred on it. ``--future noise`` shows it
  measured future tokens with Gaussian noise the size of the predictor's
  error at each frame ahead instead of the predictor's (the fix that does
  not depend on the predictor). ``--end-to-end`` trains the predictor with
  it, through the predicted tokens the readout reads (Seer's end-to-end
  predict-then-act), its own loss kept at ``--future-weight``.

Usage::

    uv run agentzero-future-train --stage predictor --idm runs/v4/best.pt
        --out runs/policy/v2-predictor [--steps N]
    uv run agentzero-future-train --stage readout --init runs/policy/v2-predictor/best.pt
        --targets distill|labels [--future predicted|noise] [--end-to-end]
        --out runs/policy/v2
"""

import argparse
import copy
import json
import math
import random
import time
from dataclasses import dataclass
from functools import partial
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from agentzero.corpus.store import read_segments
from agentzero.data.session import find_sessions, load_session, skipped_sessions
from agentzero.idm.actions import TRAINED_GYRO, targets
from agentzero.idm.model import (
    COMPONENT_WEIGHT,
    LOSS_WEIGHTS,
    button_pos_weight,
    idm_loss,
)
from agentzero.idm.split import read_splits
from agentzero.idm.train import GIB, PATIENCE, lr_factor, yield_to_desktop
from agentzero.policy.corpus import CACHE, CORPUS
from agentzero.policy.data import Track, button_rates, session_tracks
from agentzero.policy.future import (
    LAG,
    MOTION,
    READ_WINDOW,
    FutureConfig,
    PredictThenAct,
    init_from_idm,
    load_v2,
    read_position,
    save_v2,
)
from agentzero.policy.scene import SCENE_DIM, load_scene, scene_file, scene_index
from agentzero.policy.train import MIN_CONTEXT
from agentzero.refresh import is_recording

FIRST_VECTOR = 3
"""First frame of a cached video with an IDM frame vector (its first
policy token is at frame 5, :data:`~agentzero.policy.future.LAG` later)."""

MOTION_WEIGHT = 0.1
"""Weight of the cell motion's own loss next to the tokens'."""

TEACHER_HALF = READ_WINDOW // 2
"""The distillation teacher reads each action from a window of measured
tokens with the action at this position (the middle), where the IDM sees
the most on both sides."""


@dataclass
class FeatureTrack:
    """A video's frames in a :class:`FeatureStore`."""

    name: str
    offset: int
    """Index of its frame 0 in the store."""
    frames: int
    ranges: list[tuple[int, int]]
    """Frame ranges (local) whose frames count; windows stay inside one."""
    labelled: Track | None = None
    """The player's session track (controller input), None for the corpus."""


class FeatureStore:
    """The IDM frame vectors, cell motion and counted frames of many videos,
    each in one tensor (see the module docs)."""

    def __init__(
        self,
        paths: list[tuple[str, Path, np.ndarray | None]],
        model,
        device,
        scene: Path | None = None,
    ):
        """
        Args:
            paths: ``(name, npz, count)`` per video: its cached arrays
                (``tokens``, ``motion``, and ``in_wave`` for corpus jobs) and
                which frames count (None: ``in_wave``).
            model: a :class:`~agentzero.policy.future.PredictThenAct`, whose
                flow encoder turns motion into tokens.
            device: where the tensors live.
            scene: the scene features' cache (:mod:`agentzero.policy.scene`):
                each frame's in :attr:`scene` (zeros for videos without).
        """
        lengths = [len(np.load(path)["valid"]) for _, path, _ in paths]
        total = sum(lengths)
        d = model.config.d_model
        self.frame = torch.zeros(total, d, dtype=torch.float16, device=device)
        self.motion = torch.zeros(total, MOTION, dtype=torch.float16, device=device)
        self.count = torch.zeros(total, dtype=torch.bool, device=device)
        self.scene = None
        if scene is not None:
            self.scene = torch.zeros(
                total, SCENE_DIM, dtype=torch.float16, device=device
            )
        self.tracks: list[FeatureTrack] = []
        offset = 0
        for (name, path, count), n in zip(paths, lengths):
            data = np.load(path)
            tokens = torch.from_numpy(data["tokens"]).to(device)
            motion = torch.from_numpy(data["motion"]).to(device)
            with torch.no_grad(), torch.autocast(device.type, torch.bfloat16):
                flow = model.flow_tokens(motion[FIRST_VECTOR + LAG :].float())
            # Frame s's vector: the policy token at s + LAG less its motion's
            vectors = tokens[FIRST_VECTOR + LAG :].float() - flow.float()
            self.frame[offset + FIRST_VECTOR : offset + n - LAG] = vectors.half()
            self.motion[offset : offset + n] = motion
            counted = np.zeros(n, bool)
            given = data["in_wave"] if count is None else count
            counted[: min(n, len(given))] = given[:n]
            self.count[offset : offset + n] = torch.from_numpy(counted).to(device)
            self.count[offset : offset + FIRST_VECTOR + LAG] = False
            if scene is not None and scene_file(scene, name).is_file():
                features = load_scene(scene, name, n)[scene_index(np.arange(n))]
                self.scene[offset : offset + n] = torch.from_numpy(features).to(device)
            self.tracks.append(FeatureTrack(name, offset, n, [(0, n)]))
            offset += n
        self.device = device

    def __len__(self) -> int:
        return len(self.frame)

    def tokens(self, model, index: torch.Tensor) -> torch.Tensor:
        """The IDM tokens of frames ``index`` (any shape) -> ``[..., d]``."""
        return self.frame[index].float() + model.flow_tokens(self.motion[index].float())

    def policy_tokens(self, model, index: torch.Tensor) -> torch.Tensor:
        """The policy tokens of frames ``index``: frame vector ``LAG`` frames
        earlier plus the frame's own motion token."""
        vector = self.frame[index - LAG].float()
        return vector + model.flow_tokens(self.motion[index].float())

    def positions(self, low: int, high: int, tracks=None) -> torch.Tensor:
        """Global indices of frames ``s`` of each track (``tracks``, default
        all) with ``low <= s - start`` and ``s <= stop - high`` for each of
        its ranges ``[start, stop)`` counted from the video's first frame
        vector and last one: the frames a sample around ``s`` can use."""
        chosen = []
        for track in self.tracks if tracks is None else tracks:
            for start, stop in track.ranges:
                first = track.offset + max(start, FIRST_VECTOR)
                last = track.offset + min(stop, track.frames - LAG) - 1
                if last - high >= first + low:
                    chosen.append(torch.arange(first + low, last - high + 1))
        if not chosen:
            return torch.zeros(0, dtype=torch.long)
        return torch.cat(chosen).to(self.device)


def own_tracks(splits: dict, part: str, cache: Path) -> list[tuple]:
    """``(name, npz, count, Track)`` of the player's job sessions in a split
    part (practice sessions and the bot's own runs left out), with their
    controller input."""
    root = Path(splits["root"])
    names = sorted({r.session for r in splits[part]} - skipped_sessions())
    sessions = [load_session(root / name) for name in names]
    rows = []
    for track in session_tracks(sessions, splits[part]):
        session, video = track.name.split("/")
        path = cache / "sessions" / session / f"{Path(video).stem}.npz"
        counted = np.zeros(len(track.mask), bool)
        for start, stop in track.ranges:
            counted[start:stop] = track.mask[start:stop]
        rows.append((track.name, path, counted, track))
    return rows


def held_out_tracks(
    cache: Path,
    corpus: Path,
    names: set[str],
    thresholds: np.ndarray,
    coef: np.ndarray,
    bias: np.ndarray,
) -> list[tuple]:
    """``(name, npz, count, Track)`` of the corpus jobs the index lists that
    ``names`` holds out (videos or ``<video>/job-NN``, see
    :func:`agentzero.policy.tokens.held_out`), with the labelling IDM's
    actions as their truth: a button pressed where its probability passes
    the IDM's threshold (``thresholds``), its sticks and gyro, and the
    player's camera turn fit ``coef`` and gyro bias ``bias`` (the IDM's
    actions are in the player's units); frames inside waves count."""
    rows = []
    for name, path, _ in corpus_paths(cache, corpus):
        if name not in names and name.split("/")[0] not in names:
            continue
        data = np.load(path)
        counted = data["in_wave"] & data["valid"]
        track = Track(
            name=name,
            video=None,
            constant_rate=False,
            mask=counted,
            buttons=data["button_probs"].astype(np.float32) > thresholds,
            sticks=data["sticks"],
            gyro=data["gyro"],
            bias=bias,
            turn_coef=coef,
            ranges=[(int(np.argmax(data["valid"])), len(counted))],
        )
        rows.append((name, path, counted, track))
    return rows


def corpus_paths(cache: Path, corpus: Path) -> list[tuple]:
    """``(name, npz, None)`` of the labelled corpus jobs the index lists
    (dives left out)."""
    jobs = {
        f"{job['id']}/job-{job['job']:02d}"
        for job in read_segments(corpus / "segments.jsonl")
    }
    rows = []
    for path in sorted(cache.glob("*/job-*.npz")):
        name = f"{path.parent.name}/{path.stem}"
        if path.parent.name != "sessions" and name in jobs:
            rows.append((name, path, None))
    return rows


def build_store(rows: list[tuple], model, device, scene=None) -> FeatureStore:
    """A :class:`FeatureStore` of ``rows`` (``(name, npz, count[, Track])``),
    the player's tracks keeping their :class:`~agentzero.policy.data.Track`
    and split ranges; ``scene``, the scene features' cache."""
    store = FeatureStore([row[:3] for row in rows], model, device, scene)
    for track, row in zip(store.tracks, rows):
        if len(row) > 3:
            track.labelled = row[3]
            track.ranges = row[3].ranges
    return store


@torch.no_grad()
def feature_stats(store: FeatureStore, model, samples: int = 200_000, seed: int = 0):
    """Mean and spread (per dimension) of the IDM tokens of counted frames."""
    g = torch.Generator(device="cpu").manual_seed(seed)
    frames = store.positions(0, 0)
    frames = frames[store.count[frames]]
    pick = frames[torch.randint(len(frames), (samples,), generator=g).to(frames)]
    x = store.tokens(model, pick)
    return x.mean(0), x.std(0).clamp(min=1e-3)


def measured_frames(seen: torch.Tensor, ahead: int) -> torch.Tensor:
    """The frames of a readout window's measured tokens, ``[B, READ_WINDOW -
    LAG - ahead]``, for newest frames seen ``seen`` ``[B]`` or ``[B, 1]``:
    the frames up to ``t - LAG``, before the predicted ones."""
    count = READ_WINDOW - LAG - ahead
    first = seen.reshape(-1, 1) - LAG - count + 1
    return first + torch.arange(count, device=seen.device)


def predictor_batch(
    store: FeatureStore,
    model,
    starts: torch.Tensor,
    context: int,
    readout: bool = False,
):
    """Windows of ``context`` positions starting at ``starts`` (global
    indices of their first frames seen): the predictor's inputs and
    targets, see :func:`predictor_loss`. With ``readout``, also, for each
    window's last position, the measured tokens of the readout's window
    (``measured``) and the teacher's window of measured tokens centred on
    the action (``teacher``)."""
    c = model.config
    arange = partial(torch.arange, device=starts.device)
    seen = starts[:, None] + arange(context)  # [B, T]
    ahead = seen[..., None] + arange(-1, c.horizon + 1)
    batch = {
        "tokens": store.policy_tokens(model, seen),
        "last_token": store.tokens(model, seen - LAG),
        "last_frame": store.frame[seen - LAG].float(),
        "last_motion": store.motion[seen].float(),
        "frames": store.frame[ahead].float(),  # [B, T, LAG + K, d]
        "motion": store.motion[ahead].float(),  # [B, T, LAG + K, M]
        "count": store.count[seen],
    }
    if readout:
        last = seen[:, -1:]
        teacher = last + c.lead - TEACHER_HALF + arange(READ_WINDOW)
        batch["measured"] = store.tokens(model, measured_frames(last, c.ahead))
        batch["teacher"] = store.tokens(model, teacher)
    return batch


def predictor_loss(
    model, batch: dict, min_context: int = MIN_CONTEXT, readout_weight: float = 0.0
):
    """The predictor's loss (see the module docs), its parts (``tokens``
    ``[LAG + K]``, the squared error per dimension in units of
    ``feature_std`` per frame ahead, and ``motion``), the predicted and the
    measured IDM tokens ``[B, T, LAG + K, d]`` and the counted positions.

    With the batch's ``measured`` and ``teacher`` windows
    (:func:`predictor_batch`), ``readout_weight`` times ``readout`` joins
    the loss: the readout (the IDM's time model, frozen) over the measured
    tokens and the last position's predicted ones, distilled
    (:func:`distill_loss`) towards what it reads from measured tokens
    around the action, so that the predictor learns the part of the future
    the IDM reads actions from."""
    predictor = model.predictor
    frames, motion = predictor(
        batch["tokens"], batch["last_frame"], batch["last_motion"]
    )
    known = batch["motion"][..., :LAG, :]
    x_hat = frames.float() + model.flow_tokens(torch.cat([known, motion], -2)).float()
    x = batch["frames"] + model.flow_tokens(batch["motion"]).float()
    error = (((x_hat - x) / predictor.feature_std) ** 2).mean(-1)  # [B, T, LAG + K]
    count = batch["count"].clone()
    count[:, : max(0, min_context - 1)] = False
    weight = count.float()
    frames_counted = weight.sum().clamp(min=1.0)
    per_ahead = (error * weight[..., None]).sum((0, 1)) / frames_counted
    shift = F.smooth_l1_loss(
        motion.float() / 5, batch["motion"][..., LAG:, :] / 5, reduction="none"
    ).mean(-1)
    motion_loss = (shift.mean(-1) * weight).sum() / frames_counted
    total = per_ahead.mean() + MOTION_WEIGHT * motion_loss
    parts = {"tokens": per_ahead.detach(), "motion": motion_loss.detach()}
    if "measured" in batch:
        # What the (frozen) readout reads off the last position's predicted
        # future, against what it reads off the measured one
        c = model.config
        future = x_hat[:, -1, : LAG + c.ahead]
        read = read_position(c.ahead, c.lead)
        student = model.readout.temporal(torch.cat([batch["measured"], future], 1))
        student = {key: v[:, read : read + 1] for key, v in student.items()}
        with torch.no_grad():
            taught = model.readout.temporal(batch["teacher"])
        taught = {k: v[:, TEACHER_HALF : TEACHER_HALF + 1] for k, v in taught.items()}
        parts["readout"] = distill_loss(student, taught, COMPONENT_WEIGHT)
        total = total + readout_weight * parts["readout"]
        parts["readout"] = parts["readout"].detach()
    return total, parts, x_hat, x, count


@torch.no_grad()
def predictor_validation(
    store: FeatureStore, model, tracks, context: int, batch: int = 64
) -> dict:
    """The predictor's loss over windows every ``context`` frames of
    ``tracks``, and per frame ahead (``t - 1`` to ``t + horizon``) the
    squared error (``*_mse``, per dimension in units of its spread) and
    the cosine similarity, raw (``*_cos``) and of the tokens less the mean
    token (``*_ccos``), of the prediction next to two guesses: the newest
    measured token (``copy``, frame ``t - 2``'s) and the mean token
    (``mean``, error only); and ``spread``, how much the predictions vary
    against the measured tokens (per dimension, their standard deviations'
    ratio, averaged): a prediction that averages the possible futures
    varies less, 1 where it is as lively as what comes."""
    model.eval()
    k = model.config.horizon
    starts = store.positions(LAG, context - 1 + k, tracks)[::context]
    sums: dict[str, torch.Tensor] = {}
    moments: dict[str, torch.Tensor] = {}
    counted = 0
    mean = model.predictor.feature_mean
    std = model.predictor.feature_std
    for i in range(0, len(starts), batch):
        b = predictor_batch(store, model, starts[i : i + batch], context)
        with torch.autocast(store.device.type, torch.bfloat16):
            _, parts, x_hat, x, count = predictor_loss(model, b)
        guesses = {
            "predicted": x_hat,
            "copy": b["last_token"][:, :, None].expand_as(x),
            "mean": mean.expand_as(x),
        }
        n = int(count.sum())
        counted += n
        for name, guess in guesses.items():
            values = {"mse": (((guess - x) / std) ** 2).mean(-1)}
            if name != "mean":
                values["cos"] = F.cosine_similarity(guess, x, dim=-1)
                values["ccos"] = F.cosine_similarity(guess - mean, x - mean, dim=-1)
            for key, value in values.items():
                sums[f"{name}_{key}"] = sums.get(f"{name}_{key}", 0) + value[count].sum(
                    0
                )
        sums["motion"] = sums.get("motion", 0) + parts["motion"] * n
        for name, value in (("predicted", x_hat), ("measured", x)):
            chosen = value[count].double()  # [n, LAG + K, d]
            moments[name] = moments.get(name, 0) + torch.stack(
                [chosen.sum(0), (chosen**2).sum(0)]
            )
    model.train()
    out = {key: (value / max(counted, 1)).tolist() for key, value in sums.items()}
    out["loss"] = float(np.mean(out["predicted_mse"]))
    out["frames"] = counted
    spread = {}
    for name, (total, squares) in moments.items():
        spread[name] = squares / counted - (total / counted) ** 2
    out["spread"] = (
        (spread["predicted"].clamp(min=0) / spread["measured"].clamp(min=1e-9))
        .sqrt()
        .mean(-1)
        .tolist()
    )
    return out


def make_optimizer(parameters, lr: float, weight_decay: float = 0.05):
    """AdamW with weight decay on matrices only."""
    parameters = [p for p in parameters if p.requires_grad]
    groups = [
        {
            "params": [p for p in parameters if p.ndim >= 2],
            "weight_decay": weight_decay,
        },
        {"params": [p for p in parameters if p.ndim < 2], "weight_decay": 0.0},
    ]
    for group in groups:
        group["lr"] = group["base_lr"] = lr
    return torch.optim.AdamW(groups, fused=torch.cuda.is_available())


def sample(positions: torch.Tensor, count: int, generator) -> torch.Tensor:
    """``count`` random entries of ``positions``."""
    if count == 0:
        return positions[:0]
    pick = torch.randint(len(positions), (count,), generator=generator)
    return positions[pick.to(positions.device)]


def train_predictor(args, model: PredictThenAct, store: FeatureStore, device) -> None:
    """Stage ``predictor`` (see the module docs)."""
    context, k = model.config.context, model.config.horizon
    own = [t for t in store.tracks if t.labelled is not None and t.name in args.own]
    val = [t for t in store.tracks if t.labelled is not None and t.name in args.val]
    corpus = [t for t in store.tracks if t.labelled is None]
    reach = context - 1 + k  # frames after a window's first one it uses
    readout = args.readout_weight > 0
    if readout:  # the teacher's window around the last position's action
        reach = context - 1 + max(k, model.config.lead + READ_WINDOW - TEACHER_HALF)
        model.readout.requires_grad_(False)
    starts = {
        "corpus": store.positions(LAG, reach, corpus),
        "own": store.positions(LAG, reach, own),
    }
    mean, std = feature_stats(store, model)
    model.predictor.feature_mean.copy_(mean)
    model.predictor.feature_std.copy_(std)
    print(
        f"windows: {len(starts['corpus'])} corpus, {len(starts['own'])} own "
        f"({args.own_share:.0%} of each batch); {len(val)} validation tracks",
        flush=True,
    )
    optimizer = make_optimizer(model.predictor.parameters(), args.lr)
    generator = torch.Generator().manual_seed(args.seed)
    log = (args.out / "metrics.jsonl").open("a")
    best, stale, started, sums, timed = math.inf, 0, time.time(), {}, 0
    own_count = round(args.batch * args.own_share) if len(starts["own"]) else 0
    if not len(starts["corpus"]):
        own_count = args.batch
    model.train()
    model.readout.eval()
    for step in range(1, args.steps + 1):
        chosen = torch.cat(
            [
                sample(starts["corpus"], args.batch - own_count, generator),
                sample(starts["own"], own_count, generator),
            ]
        )
        for group in optimizer.param_groups:
            group["lr"] = group["base_lr"] * lr_factor(
                step - 1, args.steps, args.warmup
            )
        batch = predictor_batch(store, model, chosen, context, readout)
        with torch.autocast(device.type, torch.bfloat16):
            loss, parts, *_ = predictor_loss(
                model, batch, readout_weight=args.readout_weight
            )
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.predictor.parameters(), 1.0)
        optimizer.step()
        timed += 1
        sums["loss"] = sums.get("loss", 0.0) + loss.item()
        for key in ("motion", "readout"):
            if key in parts:
                sums[key] = sums.get(key, 0.0) + parts[key].item()
        if step % 100 == 0:
            record = {
                "step": step,
                "split": "train",
                "lr": optimizer.param_groups[0]["lr"],
                "s_per_step": (time.time() - started) / timed,
                "gpu_gib": torch.cuda.max_memory_reserved() / GIB
                if device.type == "cuda"
                else 0.0,
            } | {k_: v / timed for k_, v in sums.items()}
            log.write(json.dumps(record) + "\n")
            log.flush()
            if step % 500 == 0:
                print(
                    f"step {step:6}/{args.steps}  loss {record['loss']:.4f} (motion "
                    f"{record['motion']:.3f}"
                    + (f", readout {record['readout']:.3f}" if readout else "")
                    + f")  {record['s_per_step'] * 1000:.0f} ms/step",
                    flush=True,
                )
            started, sums, timed = time.time(), {}, 0
        if step % args.val_every == 0 or step == args.steps:
            result = predictor_validation(store, model, val, context)
            improved = result["loss"] < best
            best = min(best, result["loss"])
            stale = 0 if improved else stale + 1
            log.write(json.dumps({"step": step, "split": "val"} | result) + "\n")
            log.flush()
            ahead = result["predicted_mse"]
            print(
                f"  val {step:6}: loss {result['loss']:.4f}  t+1 {ahead[LAG]:.3f} "
                f"t+4 {ahead[LAG + 3]:.3f} t+8 {ahead[LAG + 7]:.3f} (copy "
                f"{result['copy_mse'][LAG + 3]:.3f} at t+4)"
                + ("  (best)" if improved else ""),
                flush=True,
            )
            save_v2(args.out / "last.pt", model, step=step, best=best, args=vars_(args))
            if improved:
                save_v2(
                    args.out / "best.pt", model, step=step, best=best, args=vars_(args)
                )
            if args.patience and stale >= args.patience:
                print(f"no better loss in {stale} validations; stopping", flush=True)
                break
            started = time.time()
    log.close()


def readout_batch(
    store: FeatureStore,
    model: PredictThenAct,
    seen: torch.Tensor,
    future: str = "predicted",
    noise: torch.Tensor | None = None,
    generator: torch.Generator | None = None,
) -> torch.Tensor:
    """Readout windows for newest frames seen ``seen`` ``[B]``: the measured
    IDM tokens up to ``t - LAG`` and, after them, the predictor's tokens of
    ``t - 1`` to ``t + ahead`` from its last ``context`` positions
    (``future`` ``"predicted"``), or the measured ones with Gaussian noise
    of ``noise`` ``[LAG + ahead, d]`` spread (``"noise"``) or none
    (``"measured"``, the oracle)."""
    c = model.config
    measured = store.tokens(model, measured_frames(seen, c.ahead))
    if future == "predicted":
        tokens = model.config.context
        window = seen[:, None] - tokens + 1 + torch.arange(tokens, device=seen.device)
        with torch.no_grad():
            frames, motion = model.predictor(
                store.policy_tokens(model, window[:, -tokens:]),
                store.frame[window - LAG].float(),
                store.motion[window].float(),
            )
            known = store.motion[
                seen[:, None] + torch.arange(-1, 1, device=seen.device)
            ]
            ahead = model.future_tokens(frames[:, -1], motion[:, -1], known.float())
    else:
        index = seen[:, None] + torch.arange(-1, c.ahead + 1, device=seen.device)
        ahead = store.tokens(model, index)
        if future == "noise":
            ahead = ahead + noise * torch.randn(
                ahead.shape, generator=generator, device=ahead.device
            )
    return torch.cat([measured, ahead.to(measured.dtype)], 1)


def distill_loss(outputs: dict, teacher: dict, component_weight: float) -> torch.Tensor:
    """Soft targets from the teacher's logits: binary cross-entropy per
    button against its probability, cross-entropy per stick, gyro (pitch
    and yaw) and turn axis against its distribution, weighted as the IDM's
    loss (:data:`~agentzero.idm.model.LOSS_WEIGHTS`)."""
    total = LOSS_WEIGHTS["buttons"] * F.binary_cross_entropy_with_logits(
        outputs["buttons"].float(), torch.sigmoid(teacher["buttons"].float())
    )
    axes = {
        "sticks": ([0, 1, 2, 3], [1.0, 1.0, component_weight, 1.0]),
        "gyro": (list(TRAINED_GYRO), [1.0, component_weight]),
        "turn": ([0, 1], [1.0, 1.0]),
    }
    for group, (index, weights) in axes.items():
        if group not in outputs:
            continue
        p = torch.softmax(teacher[group][..., index, :].float(), -1)
        log_q = torch.log_softmax(outputs[group][..., index, :].float(), -1)
        ce = -(p * log_q).sum(-1)  # [B, 1, axes]
        w = ce.new_tensor(weights)
        total = total + LOSS_WEIGHTS[group] * ((ce * w).sum(-1) / w.sum()).mean()
    return total


def label_batch(store: FeatureStore, targets_at: torch.Tensor, tracks_of, device):
    """The player's controller input at global frames ``targets_at`` as a
    batch for :func:`~agentzero.idm.actions.targets` (one position per
    window)."""
    rows = {"buttons": [], "sticks": [], "gyro": [], "turn_coef": [], "mask": []}
    for index in targets_at.tolist():
        track = tracks_of(index)
        n = index - track.offset
        t = track.labelled
        rows["buttons"].append(t.buttons[n])
        rows["sticks"].append(t.sticks[n])
        rows["gyro"].append(t.gyro[n])
        rows["turn_coef"].append(t.turn_coef)
        rows["mask"].append(t.mask[n])
    batch = {k: torch.from_numpy(np.stack(v)).to(device) for k, v in rows.items()}
    for key in ("buttons", "sticks", "gyro", "mask"):
        batch[key] = batch[key][:, None]
    return batch


def track_lookup(store: FeatureStore):
    """A function from a global frame index to its :class:`FeatureTrack`."""
    offsets = np.array([t.offset for t in store.tracks])

    def find(index: int) -> FeatureTrack:
        return store.tracks[int(np.searchsorted(offsets, index, "right")) - 1]

    return find


def train_readout(args, model: PredictThenAct, store: FeatureStore, device) -> None:
    """Stage ``readout`` (see the module docs)."""
    c = model.config
    lead, read = c.lead, read_position(c.ahead, c.lead)
    labelled = args.targets == "labels"
    own = [t for t in store.tracks if t.labelled is not None and t.name in args.own]
    val = [t for t in store.tracks if t.labelled is not None and t.name in args.val]
    corpus = [t for t in store.tracks if t.labelled is None]
    # Frames seen whose predictor context, readout window, target and
    # teacher window are inside the video
    low = max(c.context - 1 + LAG, READ_WINDOW - 1 - c.ahead)
    high = lead + READ_WINDOW - TEACHER_HALF
    pools = {"own": store.positions(low, high, own)}
    if not labelled:
        pools["corpus"] = store.positions(low, high, corpus)
    for name, pool in pools.items():
        pools[name] = pool[store.count[pool + lead]]
    val_seen = store.positions(low, high, val)
    val_seen = val_seen[store.count[val_seen + lead]]
    find = track_lookup(store)
    teacher = copy.deepcopy(model.readout).eval().requires_grad_(False)
    noise = None
    if args.future == "noise":
        saved = torch.load(args.init, map_location="cpu", weights_only=False)
        mse = torch.tensor(saved["validation"]["predicted_mse"][: LAG + c.ahead])
        noise = (mse.sqrt()[:, None] * model.predictor.feature_std.cpu()).to(device)
    rates = button_rates([t.labelled for t in own])
    pos_weight = button_pos_weight(rates, args.pos_weight_cap).to(device)
    trained = list(model.readout.parameters())
    if args.end_to_end:
        model.predictor.requires_grad_(True)
        trained += list(model.predictor.parameters())
    optimizer = make_optimizer(trained, args.lr)
    generator = torch.Generator().manual_seed(args.seed)
    cuda_generator = torch.Generator(device=device).manual_seed(args.seed)
    log = (args.out / "metrics.jsonl").open("a")
    print(
        f"readout: targets {args.targets}, future {args.future}"
        + (", end to end" if args.end_to_end else "")
        + "; "
        + ", ".join(f"{len(v)} {k}" for k, v in pools.items())
        + f" frames; {len(val_seen)} validation frames",
        flush=True,
    )

    def loss_of(seen: torch.Tensor, train: bool) -> torch.Tensor:
        if train and args.end_to_end:
            # The predictor over the context up to each frame seen, with
            # gradient: its own loss, and its newest position's tokens
            batch = predictor_batch(store, model, seen - c.context + 1, c.context)
            with torch.autocast(device.type, torch.bfloat16):
                own_loss, _, x_hat, _, _ = predictor_loss(model, batch)
            measured = store.tokens(model, measured_frames(seen, c.ahead))
            future = x_hat[:, -1, : LAG + c.ahead].to(measured.dtype)
            window = torch.cat([measured, future], 1)
            return args.future_weight * own_loss + action_loss(window, seen, train)
        window = readout_batch(
            store,
            model,
            seen,
            args.future if train else "predicted",
            noise,
            cuda_generator,
        )
        return action_loss(window, seen, train)

    def action_loss(window: torch.Tensor, seen: torch.Tensor, train: bool):
        with torch.autocast(device.type, torch.bfloat16):
            outputs = model.readout.temporal(window)
            outputs = {key: v[:, read : read + 1] for key, v in outputs.items()}
            if labelled or not train:
                batch = label_batch(store, seen + lead, find, device)
                return idm_loss(
                    outputs,
                    targets(batch),
                    batch["mask"],
                    pos_weight,
                    COMPONENT_WEIGHT,
                )["total"]
            centre = seen + lead
            index = (
                centre[:, None]
                - TEACHER_HALF
                + torch.arange(READ_WINDOW, device=device)
            )
            with torch.no_grad():
                taught = teacher.temporal(store.tokens(model, index))
            taught = {
                key: v[:, TEACHER_HALF : TEACHER_HALF + 1] for key, v in taught.items()
            }
            return distill_loss(outputs, taught, COMPONENT_WEIGHT)

    def set_mode(train: bool) -> None:
        model.readout.train(train)
        model.predictor.train(train and args.end_to_end)

    @torch.no_grad()
    def validation() -> float:
        set_mode(False)
        total, n = 0.0, 0
        for i in range(0, len(val_seen), 512):
            seen = val_seen[i : i + 512]
            total += loss_of(seen, False).item() * len(seen)
            n += len(seen)
        set_mode(True)
        return total / max(n, 1)

    best = validation()
    print(f"  val before: {best:.4f} (the IDM's readout as it is)", flush=True)
    save_v2(args.out / "best.pt", model, step=0, best=best, args=vars_(args))
    stale, training = 0, 0.0
    own_count = round(args.batch * args.own_share) if not labelled else args.batch
    if not labelled and not len(pools["corpus"]):
        own_count = args.batch
    set_mode(True)
    for step in range(1, args.steps + 1):
        parts = [sample(pools["own"], own_count, generator)]
        if own_count < args.batch:
            parts.append(sample(pools["corpus"], args.batch - own_count, generator))
        seen = torch.cat(parts)
        for group in optimizer.param_groups:
            group["lr"] = group["base_lr"] * lr_factor(
                step - 1, args.steps, args.warmup
            )
        tick = time.time()
        loss = loss_of(seen, True)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(trained, 1.0)
        optimizer.step()
        training += time.time() - tick
        if step % 100 == 0:
            log.write(
                json.dumps({"step": step, "split": "train", "loss": loss.item()}) + "\n"
            )
        if step % args.val_every == 0 or step == args.steps:
            value = validation()
            improved = value < best
            best = min(best, value)
            stale = 0 if improved else stale + 1
            log.write(json.dumps({"step": step, "split": "val", "loss": value}) + "\n")
            log.flush()
            print(
                f"  val {step:5}: {value:.4f}  ({training / step * 1000:.0f} ms/step)"
                + ("  (best)" if improved else ""),
                flush=True,
            )
            save_v2(args.out / "last.pt", model, step=step, best=best, args=vars_(args))
            if improved:
                save_v2(
                    args.out / "best.pt", model, step=step, best=best, args=vars_(args)
                )
            if args.patience and stale >= args.patience:
                print(f"no better loss in {stale} validations; stopping", flush=True)
                break
    log.close()


def vars_(args) -> dict:
    """``args`` as JSON-friendly values."""
    return {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()}


def main() -> None:
    """Command line entry point."""
    parser = argparse.ArgumentParser(description="Train v2 on cached IDM features.")
    parser.add_argument("--stage", choices=("predictor", "readout"), required=True)
    parser.add_argument("--idm", type=Path, help="IDM checkpoint to start from")
    parser.add_argument("--init", type=Path, help="v2 checkpoint to continue")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--splits", type=Path, default=Path("splits.json"))
    parser.add_argument("--cache", type=Path, help="default .cache/corpus/<idm run>")
    parser.add_argument("--corpus-dir", type=Path, default=CORPUS)
    parser.add_argument("--no-corpus", action="store_true", help="own jobs only")
    parser.add_argument("--steps", type=int, default=12000)
    parser.add_argument("--batch", type=int, default=32)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--warmup", type=int, default=200)
    parser.add_argument("--horizon", type=int, default=FutureConfig.horizon)
    parser.add_argument("--ahead", type=int, default=FutureConfig.ahead)
    parser.add_argument("--own-share", type=float, default=0.1)
    parser.add_argument(
        "--readout-weight",
        type=float,
        default=0.0,
        help="predictor: also distil what the IDM reads off the predicted future",
    )
    parser.add_argument("--targets", choices=("labels", "distill"), default="distill")
    parser.add_argument("--future", choices=("predicted", "noise"), default="predicted")
    parser.add_argument(
        "--end-to-end",
        action="store_true",
        help="readout: train the predictor with it, through its predictions",
    )
    parser.add_argument(
        "--future-weight",
        type=float,
        default=1.0,
        help="--end-to-end: the weight of the predictor's own loss",
    )
    parser.add_argument("--pos-weight-cap", type=float, default=10.0)
    parser.add_argument("--val-every", type=int, default=500)
    parser.add_argument("--patience", type=int, default=PATIENCE)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    yield_to_desktop()
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    splits = read_splits(args.splits)
    if any(is_recording(p) for p in find_sessions(Path(splits["root"]))):
        raise SystemExit("the studio is recording; no GPU work")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if args.stage == "predictor":
        if args.idm is None:
            parser.error("--stage predictor needs --idm")
        idm = torch.load(args.idm, map_location="cpu", weights_only=False)
        sizes = ("d_model", "layers", "heads", "mlp_ratio", "height", "width")
        sizes += ("motion", "pool", "turn")
        config = FutureConfig(
            horizon=args.horizon,
            ahead=args.ahead,
            **{k: v for k, v in idm["config"].items() if k in sizes},
        )
        model = PredictThenAct(config)
        counts = init_from_idm(model, idm)
        print(f"from {args.idm}: {counts['copied']} tensors copied", flush=True)
        run = args.idm.resolve().parent.name
    else:
        if args.init is None:
            parser.error("--stage readout needs --init")
        model = load_v2(args.init)
        model.config.ahead = args.ahead
        saved = torch.load(args.init, map_location="cpu", weights_only=False)
        run = Path(saved["args"]["idm"]).resolve().parent.name
        args.idm = saved["args"]["idm"]
    args.cache = args.cache or CACHE / run
    args.out.mkdir(parents=True, exist_ok=True)
    model.to(device)
    own_rows = own_tracks(splits, "train", args.cache)
    val_rows = own_tracks(splits, "val", args.cache)
    args.own = [row[0] for row in own_rows]
    args.val = [row[0] for row in val_rows]
    rows = own_rows + val_rows
    if not args.no_corpus:
        rows = corpus_paths(args.cache, args.corpus_dir) + rows
    started = time.time()
    store = build_store(rows, model, device)
    print(
        f"{len(store.tracks)} videos, {len(store) / 30 / 3600:.1f} h "
        f"({int(store.count.sum()) / 30 / 3600:.1f} h counted) in "
        f"{time.time() - started:.0f} s on {device}",
        flush=True,
    )
    (args.out / "args.json").write_text(json.dumps(vars_(args), indent=2))
    # The player's sessions' gyro bias and camera turn fit, as the policies
    own_labelled = [row[3] for row in own_rows]
    model.gyro_bias.copy_(
        torch.from_numpy(np.mean([t.bias for t in own_labelled], 0).astype(np.float32))
    )
    coefs = [t.turn_coef for t in own_labelled if not np.isnan(t.turn_coef).any()]
    model.turn_coef.copy_(torch.from_numpy(np.mean(coefs, 0).astype(np.float32)))
    if args.stage == "predictor":
        train_predictor(args, model, store, device)
        best = load_v2(args.out / "best.pt", device)
        result = predictor_validation(
            store,
            best,
            [t for t in store.tracks if t.name in args.val],
            best.config.context,
        )
        saved = torch.load(args.out / "best.pt", map_location="cpu", weights_only=False)
        saved["validation"] = result
        torch.save(saved, args.out / "best.pt")
        print(json.dumps({k: v for k, v in result.items() if k != "motion"}))
    else:
        train_readout(args, model, store, device)
    print(f"done: {args.out}", flush=True)


if __name__ == "__main__":
    main()
