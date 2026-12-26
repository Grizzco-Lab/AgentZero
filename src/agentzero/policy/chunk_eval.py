"""The 60-frame measure, the policies' headline from 10-08 (the user's): every
frame of the next two seconds a policy predicts, its raw keys against the
player's labels on Azu's held-out jobs, beside persistence, the prior and a
next-frame policy's prediction held. Plain scores a frame; no starts, stops
or hazards.

Each target ``u`` is read once, with a whole context as live play reads
every frame (the last ``context`` frames: windows of ``--span`` frames,
twice the context by default, every ``span - context + 1`` frames, the
attention banded at the context for every policy, the positions from
``context - 1`` on), and only the targets whose ``--frames`` frames all
count. Each row gives each frame of the chunk ``u ... u + frames - 1`` as
the raw keys (:func:`event_keys`, :func:`direct_keys`): each button's chance
of being held, the left stick's axes' bins (lx, ly) and the chance it
rests, and the camera's motion in the frame (pixels at 640 x 360; summed
over the chunk, where the camera is). The rows:

- ``<run>``: a direct policy's chunk (``EventConfig.direct``: its outputs
  as they are); a per-frame event chunk's (``EventConfig.ahead``): its
  buttons and its turn heads' mean, ZR and the left stick through the
  held-state chain from the player's state at ``u - 1`` (:func:`chain`; a
  push's direction from its direction head); a 1 s chunk read over 2 s
  holds its last frame;
- ``<run>:held``: the next frame's prediction (the target's) held over the
  chunk, what a next-frame policy foresees of the next seconds;
- ``persistence``: the player's keys at ``u - 1`` held;
- ``prior``: each key's frequencies over the set, the camera still.

The measures (:class:`Tally`), over the chunk's frames and each of its
stretches (:data:`STRETCHES`): ``loss``, the direct policies' training
loss (:func:`~agentzero.policy.chunks.direct_loss`'s weights: the buttons'
mean cross-entropy against the labels' probabilities, the left stick's
axes' bin cross-entropy, the camera's place along the chunk); each button's
agreement at 0.5 (the 22's mean; ZR, ZL, R, B and A apart, with their F1 a
frame of being held); the left stick pushed (its agreement and F1 a frame)
and its axes' most likely bins; and the camera by where it ends up after
0.5, 1 and 2 s (no frame by frame turn: two paths that end at the same
place are both right): its distance in pixels from the player's, the
summed turn's r per axis and how far it goes toward where the player's
ends. The player's camera is the IDM's turn label (the camera's motion,
whatever mix of stick and gyro turned it).

Usage::

    uv run python -m agentzero.policy.chunk_eval --events runs/policy/ev9-direct60/best.pt
        runs/policy/ev6-still8-s1/step18000.pt --features runs/events/features/v6
        --val-videos runs/events/val-azu-videos.txt --out runs/scores/chunks/measure
"""

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import torch

from agentzero.data.controller import BUTTON_NAMES
from agentzero.idm.actions import STICK, STICK_RANGE, STICK_REST_BINS, TURN, stick_rest
from agentzero.policy.actions import LEAD_FRAMES
from agentzero.policy.chunks import (
    DIRECT_WEIGHTS,
    camera_loss,
    strip_windows,
)
from agentzero.policy.corpus import CACHE, CORPUS, OWN_ARCHIVE
from agentzero.policy.event_eval import load_sets
from agentzero.policy.event_train import INPUT_KEYS, EventData, model_inputs
from agentzero.policy.events import (
    MOVE_FROM,
    PUSH_GRID,
    ZR,
    EventPolicy,
    load_event_policy,
    split_ahead,
    split_direct,
)
from agentzero.policy.pixels import wave_window_read
from agentzero.policy.totals import (
    GROUP_WEIGHTS,
    PATH_UNITS,
    TECHNIQUE_SCALES,
    TECHNIQUES,
    TOTAL_BUTTONS,
    TOTAL_INDEX,
    TOTAL_SCALES,
    TOTALS,
    VARIANTS,
    button_series,
    distance,
    hits,
    label_series,
    path_distance,
    soft_techniques,
    stick_vectors,
    techniques,
    time_weights,
)

MAIN = ("zr", "zl", "r", "b", "a")
"""The buttons scored apart: shooting, swimming, the sub weapon, jumping,
A."""

STRETCHES = ((0, 15), (15, 30), (30, 60))

QUARTERS = ((0, 15), (15, 30), (30, 45), (45, 60))
"""The chunk's half seconds (frames), each scored on its own
(:meth:`Tally.quarters`): whether the far ones are less foreseeable."""
"""Parts of the chunk scored apart (frames from the target)."""

MARKS = tuple(range(6, 61, 6))
"""Frames after which the camera's distance from the player's is read: every
200 ms through the 2 s (the user's points: 0.2, 0.4, ... 2.0 s)."""

R_MARKS = (15, 30, 60)
"""Frames after which the summed turn's correlation with the player's is
read."""

EPS = 1e-4


def chain(on: torch.Tensor, off: torch.Tensor, start: torch.Tensor) -> torch.Tensor:
    """float ``[N, H]``: the chance a held state is held at each frame, from
    the hazards of each frame ``on`` and ``off`` ``[N, H]`` (starting while
    released, stopping while held) and the state of the frame before
    ``start`` ``[N]``."""
    p = start.float()
    out = []
    for j in range(on.shape[1]):
        p = p * (1 - off[:, j]) + (1 - p) * on[:, j]
        out.append(p)
    return torch.stack(out, 1)


def extend(x: torch.Tensor, frames: int) -> torch.Tensor:
    """``[N, h, ...]`` -> ``[N, frames, ...]``: the last frame repeated (or
    the first ``frames``)."""
    if x.shape[1] >= frames:
        return x[:, :frames]
    tail = x[:, -1:].expand(-1, frames - x.shape[1], *x.shape[2:])
    return torch.cat([x, tail], 1)


def rest_pair(bins: int) -> torch.Tensor:
    """float ``[bins, bins]``: the left stick's rest pair of bins, one-hot."""
    out = torch.zeros(bins, bins)
    out[STICK_REST_BINS] = 1.0
    return out


def event_keys(outputs: dict, before: dict, frames: int, ahead: bool) -> dict:
    """An event policy's raw keys a frame (see the module docs): ``outputs``
    each ``[N, ...]`` at the target (and ``ahead`` ``[N, H - 1, ...]`` for a
    per-frame chunk, read when ``ahead``), ``before`` the player's states at
    ``u - 1``."""
    first = {
        "hazards": outputs["hazards"][:, None].float(),
        "direction": outputs["direction"][:, None].float(),
        "buttons": outputs["buttons"][:, None].float(),
        "turn": outputs["turn"][:, None].float(),
    }
    if ahead:
        later = split_ahead(outputs["ahead"].float())
        parts = {k: torch.cat([first[k], later[k]], 1) for k in first}
    else:
        parts = first
    parts = {k: extend(v, frames) for k, v in parts.items()}
    h = torch.sigmoid(parts["hazards"])
    if ahead:
        zr = chain(h[..., 0], h[..., 1], before["zr"])
        move = chain(h[..., 2], h[..., 3], before["move"])
    else:  # the target's state held
        zr = extend(chain(h[:, :1, 0], h[:, :1, 1], before["zr"]), frames)
        move = extend(chain(h[:, :1, 2], h[:, :1, 3], before["move"]), frames)
    buttons = torch.sigmoid(parts["buttons"])
    buttons = torch.cat([buttons[..., :ZR], zr[..., None], buttons[..., ZR + 1 :]], -1)
    grid = torch.as_tensor(PUSH_GRID, dtype=torch.float32, device=h.device)
    pairs = torch.einsum("nhc,cxy->nhxy", torch.softmax(parts["direction"], -1), grid)
    rest = rest_pair(grid.shape[-1]).to(h.device)
    joint = move[..., None, None] * pairs + (1 - move)[..., None, None] * rest
    centers = torch.as_tensor(TURN.centers(), dtype=torch.float32, device=h.device)
    return {
        "buttons": buttons,
        "sticks": torch.stack([joint.sum(-1), joint.sum(-2)], -2),
        "camera": torch.softmax(parts["turn"], -1) @ centers,
        "rest": (joint * rest).sum((-1, -2)),
    }


def direct_keys(logits: torch.Tensor, frames: int, totals: bool = False) -> dict:
    """A direct policy's raw keys a frame from its ``[N, H, width]``
    outputs; a running totals policy's (``totals``) stick vector read as its
    bins (one-hot) and resting where it is shorter than a push."""
    parts = split_direct(logits.float(), totals=totals)
    if totals:
        v = parts["stick"]
        raw = torch.as_tensor(stick_rest(), dtype=torch.float32, device=v.device)
        raw = raw + v.clamp(-1, 1) * STICK_RANGE
        sticks = one_hot(STICK.encode(raw), len(STICK.centers()))
        rest = (v.norm(dim=-1) < MOVE_FROM / STICK_RANGE).float()
    else:
        sticks = torch.softmax(parts["sticks"], -1)
        x, y = STICK_REST_BINS
        rest = sticks[..., 0, x] * sticks[..., 1, y]
    out = {
        "buttons": extend(torch.sigmoid(parts["buttons"]), frames),
        "sticks": extend(sticks, frames),
        "camera": extend(parts["camera"], frames),
        "rest": extend(rest, frames),
    }
    if totals:  # its stick as it is, for the paths
        out["vector"] = extend(parts["stick"], frames)
    return out


def plan_keys(outputs: dict, frames: int, plan: torch.Tensor | None = None) -> dict:
    """A policy with plans' (``EventConfig.plans``) raw keys a frame, as
    :func:`direct_keys` gives them, from its ``[N, ...]`` outputs: the
    buttons, the stick pushed with its own chance (``rest`` its complement)
    and one plan's stick vector and camera motion, ``plan`` (long ``[N]``)
    or else the best scored; the stick's bins its vector's where it is more
    likely pushed than not, else at rest
    (:func:`~agentzero.policy.commit.chunk_keys`)."""
    from agentzero.policy.commit import chunk_keys, chunk_of

    if plan is None:
        plan = outputs["scores"].float().argmax(-1)
    keys = chunk_keys(chunk_of(outputs, plan))
    return {k: extend(x, frames) for k, x in keys.items()}


def nearest_plans(plans: torch.Tensor, truth: dict) -> torch.Tensor:
    """long ``[N]``: each chunk's plan nearest the player's paths (``plans``
    ``[N, K, H, 4]``; the truth's stick ``vector`` and ``camera``), as the
    loss picks it (the forward weighting): the best of the ``K``."""
    h = plans.shape[2]
    weights = time_weights(h, "forward", plans.device)
    each = plans[..., :2].shape
    stick = truth["vector"][:, None, :h].expand(each).float()
    camera = truth["camera"][:, None, :h].expand(each).float()
    d = GROUP_WEIGHTS["stick"] * path_distance(
        plans[..., :2].float(), stick, PATH_UNITS["stick"], weights, False
    ) + GROUP_WEIGHTS["camera"] * path_distance(
        plans[..., 2:].float(), camera, PATH_UNITS["camera"], weights, False
    )
    return d.argmin(-1)


def stick_vector(keys: dict) -> torch.Tensor:
    """A row's left stick vector a frame (its offset over the range, at most
    1 long, :func:`~agentzero.policy.totals.stick_vectors`) from its axes'
    bins' expectation."""
    centers = torch.as_tensor(STICK.centers(), dtype=torch.float32)
    raw = keys["sticks"].float() @ centers.to(keys["sticks"].device)  # [N, H, 2]
    return stick_vectors(raw)


def one_hot(bins: torch.Tensor, count: int) -> torch.Tensor:
    return torch.nn.functional.one_hot(bins.long(), count).float()


def truth_chunk(batch: dict, frames: int, first: int, chosen: torch.Tensor):
    """The player's raw keys at the chosen targets (bool ``[B, T']`` of the
    positions from ``first`` on): ``[N, frames, ...]`` (the buttons' label
    probabilities, the stick and turn bins, the turn in pixels a frame, the
    left stick resting), the same at ``u - 1`` (``[N, ...]``) and the event
    states there (``zr``, ``move``), which the event policies' chains start
    from."""
    t = batch["mask"].shape[1] - first

    def take(x):
        return strip_windows(x[:, first:], frames, t)[chosen]  # [N, frames + 1, ...]

    buttons = take(batch["ahead_buttons"]).float()
    sticks = STICK.encode(take(batch["ahead_sticks"])[..., :2].float())
    held, run = take(batch["ahead_held"]), take(batch["ahead_run"])
    out = {
        "buttons": buttons,
        "sticks": sticks,
        "camera": take(batch["ahead_turn"]).float(),
        "rest": (sticks[..., 0] == STICK_REST_BINS[0])
        & (sticks[..., 1] == STICK_REST_BINS[1]),
    }
    out["vector"] = stick_vectors(take(batch["ahead_sticks"]))
    now = {k: v[:, 1:] for k, v in out.items()}
    before = {k: v[:, 0] for k, v in out.items()}
    now["held"], now["run"] = held, run.long()  # the frame before kept first
    before["zr"] = take(batch["ahead_zr"])[:, 0]
    before["move"] = take(batch["ahead_move"])[:, 0]
    return now, before


def persistence_keys(before: dict, frames: int) -> dict:
    """The player's keys at ``u - 1`` held, as distributions."""
    keys = {
        "buttons": before["buttons"],
        "sticks": one_hot(before["sticks"], len(STICK.centers())),
        "camera": before["camera"],
        "rest": before["rest"].float(),
        "vector": before["vector"],
    }
    return {k: v[:, None].expand(-1, frames, *v.shape[1:]) for k, v in keys.items()}


def set_prior(data: EventData) -> dict[str, torch.Tensor]:
    """Each key's frequencies over the set's counted frames (``prior``), the
    camera still."""
    count = data.count
    sticks = STICK.encode(data.sticks[count][:, :2].float())
    bins = len(STICK.centers())
    rest = (sticks[:, 0] == STICK_REST_BINS[0]) & (sticks[:, 1] == STICK_REST_BINS[1])
    return {
        "buttons": data.buttons[count].float().mean(0),
        "sticks": torch.stack(
            [torch.bincount(sticks[:, k], minlength=bins) for k in range(2)]
        ).float()
        / len(sticks),
        "camera": torch.zeros(2, device=count.device),
        "rest": rest.float().mean(),
    }


class Tally:
    """The measures of one row over a set (see the module docs), added up
    batch by batch."""

    def __init__(self, frames: int):
        self.frames = frames
        self.sums: dict[str, float] = {}
        self.counts: dict[str, float] = {}
        self.ends: dict[int, torch.Tensor | None] = {
            m: None for m in sorted({*MARKS, *R_MARKS}) if m <= frames
        }
        """Each mark's sums of the camera's ends (:meth:`end_sums`), float64,
        added batch by batch (sums rather than the ends themselves: a long
        set's ends were gigabytes)."""

    def mean(self, key: str, values: torch.Tensor) -> None:
        self.sums[key] = self.sums.get(key, 0.0) + float(values.sum())
        self.counts[key] = self.counts.get(key, 0.0) + values.numel()

    def f1(self, key: str, got: torch.Tensor, want: torch.Tensor) -> None:
        for name, x in (("tp", got & want), ("fp", got & ~want), ("fn", ~got & want)):
            self.sums[f"{key}_{name}"] = self.sums.get(f"{key}_{name}", 0.0) + float(
                x.sum()
            )

    def add(self, pred: dict, truth: dict) -> None:
        h = self.frames
        p = pred["buttons"][:, :h].float().clamp(EPS, 1 - EPS)
        y = truth["buttons"][:, :h].float()
        bce = -(y * p.log() + (1 - y) * (1 - p).log())  # [N, h, 22]
        agree = ((p > 0.5) == (y > 0.5)).float()
        stick_p = pred["sticks"][:, :h].float().clamp(min=EPS)
        stick_ce = -stick_p.gather(-1, truth["sticks"][:, :h, :, None].long())[
            ..., 0
        ].log()
        stick_ok = (stick_p.argmax(-1) == truth["sticks"][:, :h]).float()
        motion = pred["camera"][:, :h].float()
        ok = torch.ones(motion.shape[:2], dtype=torch.bool, device=motion.device)
        camera, _ = camera_loss(motion, truth["camera"][:, :h], ok)
        loss = DIRECT_WEIGHTS["buttons"] * bce.mean(-1) + DIRECT_WEIGHTS[
            "sticks"
        ] * stick_ce.mean(-1)
        self.mean("loss", loss + DIRECT_WEIGHTS["camera"] * float(camera))
        self.mean("camera_loss", torch.tensor([float(camera)]))
        self.mean("buttons_ce", bce)
        self.mean("buttons_acc", agree)
        self.quarters(pred, truth, agree, bce)
        for a, b in STRETCHES:
            if b <= h:
                self.mean(f"keys_loss_{a}_{b}", loss[:, a:b])
        for name in MAIN:
            k = BUTTON_NAMES.index(name)
            self.mean(f"{name}_acc", agree[..., k])
            self.mean(f"{name}_ce", bce[..., k])
            self.f1(name, p[..., k] > 0.5, y[..., k] > 0.5)
        pushed_p = 1 - pred["rest"][:, :h].float()
        pushed_y = ~truth["rest"][:, :h]
        self.mean("pushed_acc", ((pushed_p > 0.5) == pushed_y).float())
        self.f1("pushed", pushed_p > 0.5, pushed_y)
        # Time held: each key's share of the frames, at the 0.5 cut and as the
        # mean probability (live draws from it), against the player's
        for k, name in enumerate(BUTTON_NAMES):
            self.mean(f"held_{name}_cut", (p[..., k] > 0.5).float())
            self.mean(f"held_{name}_mean", p[..., k])
            self.mean(f"held_{name}_player", (y[..., k] > 0.5).float())
        self.mean("held_pushed_cut", (pushed_p > 0.5).float())
        self.mean("held_pushed_mean", pushed_p)
        self.mean("held_pushed_player", pushed_y.float())
        zl = BUTTON_NAMES.index("zl")  # swimming: squid form with the stick pushed
        self.mean("held_swim_cut", ((p[..., zl] > 0.5) & (pushed_p > 0.5)).float())
        self.mean("held_swim_mean", p[..., zl] * pushed_p)
        self.mean("held_swim_player", ((y[..., zl] > 0.5) & pushed_y).float())
        for k, axis in enumerate(("lx", "ly")):
            self.mean(f"{axis}_acc", stick_ok[..., k])
            self.mean(f"{axis}_ce", stick_ce[..., k])
        for m, sums in self.ends.items():
            got = motion[:, :m].sum(1).double()
            want = truth["camera"][:, :m].sum(1).double()
            more = self.end_sums(got, want)
            self.ends[m] = more if sums is None else sums + more
        self.totals(pred, truth)

    @staticmethod
    def end_sums(got: torch.Tensor, want: torch.Tensor) -> torch.Tensor:
        """float64 ``[14]``: the sums of a batch's camera ends (``got`` and
        ``want`` ``[N, 2]``, pixels) that :meth:`result` reads: their count;
        per axis the sums of the row's, the player's, their squares and
        their product (the correlation); the distances between them, their
        absolute gaps, and the row's along the player's."""
        axes = []
        for k in range(2):
            x, y = got[:, k], want[:, k]
            axes += [x.sum(), y.sum(), (x * x).sum(), (y * y).sum(), (x * y).sum()]
        norm = want.norm(dim=-1).clamp(min=1e-6)
        return torch.stack(
            [
                got.new_tensor(float(len(got))),
                *axes,
                (got - want).norm(dim=-1).sum(),
                (got - want).abs().sum(-1).sum(),
                ((got * want).sum(-1) / norm).sum(),
            ]
        )

    def quarters(self, pred: dict, truth: dict, agree, bce) -> None:
        """Each half second of the chunk (:data:`QUARTERS`) on its own: the
        totals' buttons' per-frame agreement and cross-entropy, and the
        error of the stick's and the camera's motion within it (the sum of
        its frames' stick vectors, frames of a full push, and of its camera
        motions, pixels; the gap between the row's and the player's, its
        length), so that the half seconds compare apart from where the
        earlier ones left off."""
        h = self.frames
        vector = pred.get("vector")
        if vector is None:
            vector = stick_vector(pred)
        vector = vector[:, :h].float()
        want_vector = truth["vector"][:, :h].float()
        motion = pred["camera"][:, :h].float()
        want_motion = truth["camera"][:, :h].float()
        for i, (a, b) in enumerate(QUARTERS):
            if b > h:
                continue
            self.mean(f"q{i}_buttons_acc", agree[:, a:b, TOTAL_INDEX])
            self.mean(f"q{i}_buttons_ce", bce[:, a:b, TOTAL_INDEX])
            gap = vector[:, a:b].sum(1) - want_vector[:, a:b].sum(1)
            self.mean(f"q{i}_stick_err", gap.norm(dim=-1))
            gap = motion[:, a:b].sum(1) - want_motion[:, a:b].sum(1)
            self.mean(f"q{i}_camera_err", gap.norm(dim=-1))

    def totals(self, pred: dict, truth: dict) -> None:
        """The running totals' distances (:mod:`agentzero.policy.totals`, each
        key, total and time weighting), the press starts' hits within 3
        frames, the paths' distances and the techniques' counts."""
        h = self.frames
        q = pred["buttons"][:, :h, TOTAL_INDEX].float()
        held, run = truth["held"][:, : h + 1], truth["run"][:, : h + 1]
        vector = pred.get("vector")
        if vector is None:
            vector = stick_vector(pred)
        vector = vector[:, :h].float()
        want_vector = truth["vector"][:, :h].float()
        motion = pred["camera"][:, :h].float()
        device = q.device
        # every button's series at once (the frames last: [N, 8, H]), as the loss
        want = label_series(held.movedim(-1, -2), run.movedim(-1, -2))
        got = button_series(q.movedim(-1, -2), held[:, 0], run[:, 0])
        for variant in VARIANTS:
            w = time_weights(h, variant, device)
            both = variant == "both"
            for total in TOTALS:
                d = distance(got[total], want[total], w, both) / TOTAL_SCALES[total]
                for j, name in enumerate(TOTAL_BUTTONS):
                    self.mean(f"rt_{variant}_{name}_{total}", d[:, j])
            d = path_distance(vector, want_vector, PATH_UNITS["stick"], w, both)
            self.mean(f"rt_{variant}_stick", d)
            d = path_distance(
                motion, truth["camera"][:, :h], PATH_UNITS["camera"], w, both
            )
            self.mean(f"rt_{variant}_camera", d)
        for j, name in enumerate(TOTAL_BUTTONS):  # starts within 3 frames
            was = held[:, :1, j]
            got = torch.cat([was, q[..., j] > 0.5], 1)
            got = got[:, 1:] & ~got[:, :-1]
            want = held[:, 1:, j] & ~held[:, :-1, j]
            a, b, c, d = hits(got, want)
            for key, value in (("hit", a), ("label", b), ("found", c), ("model", d)):
                self.sums[f"press_{name}_{key}"] = (
                    self.sums.get(f"press_{name}_{key}", 0.0) + value
                )
        names = {n: held[:, 1:, j] for j, n in enumerate(TOTAL_BUTTONS)}
        events = techniques(names, want_vector)
        guess = {n: q[..., j] > 0.5 for j, n in enumerate(TOTAL_BUTTONS)}
        decoded = techniques(guess, vector)
        soft = soft_techniques(
            {n: q[..., j] for j, n in enumerate(TOTAL_BUTTONS)},
            vector,
            {n: held[:, 0, j] for j, n in enumerate(TOTAL_BUTTONS)},
        )
        w = time_weights(h, "forward", device)
        for name in TECHNIQUES:
            self.mean(f"tech_{name}_label", events[name].float().sum(-1))
            self.mean(f"tech_{name}_model", decoded[name].float().sum(-1))
            self.mean(f"tech_{name}_expected", soft[name].sum(-1))
            d = distance(soft[name], events[name].float(), w, False)
            self.mean(f"rt_forward_tech_{name}", d / TECHNIQUE_SCALES[name])

    def result(self) -> dict:
        out = {
            k: self.sums[k] / max(self.counts[k], 1)
            for k in self.sums
            if k in self.counts
        }
        for name in (*MAIN, "pushed"):
            tp, fp, fn = (self.sums.get(f"{name}_{k}", 0.0) for k in ("tp", "fp", "fn"))
            out[f"{name}_f1"] = 2 * tp / max(2 * tp + fp + fn, 1e-9)
        for name in TOTAL_BUTTONS:  # the starts matched within 3 frames
            hit, label, found, model = (
                self.sums.get(f"press_{name}_{k}", 0.0)
                for k in ("hit", "label", "found", "model")
            )
            out[f"press_{name}_recall3"] = hit / max(label, 1)
            out[f"press_{name}_precision3"] = found / max(model, 1)
            for k in ("hit", "label", "found", "model"):
                out.pop(f"press_{name}_{k}", None)
        for variant in VARIANTS:  # each weighting's mean over the buttons' totals
            parts = [
                out[f"rt_{variant}_{n}_{t}"] for n in TOTAL_BUTTONS for t in TOTALS
            ]
            out[f"rt_{variant}_buttons"] = float(np.mean(parts))
        dist = []
        for m, sums in self.ends.items():
            if sums is None:
                continue
            out |= end_measures(m, sums)
            if m in MARKS:
                dist.append(out[f"camera_dist_{m}"])
        if dist:  # the mean over the points every 200 ms
            out["camera_dist_mean"] = float(np.mean(dist))
        out["chunks"] = int(self.counts.get("pushed_acc", 0) // max(self.frames, 1))
        return out


def end_measures(m: int, sums: torch.Tensor) -> dict[str, float]:
    """The camera's measures after ``m`` frames from its ends' sums
    (:meth:`Tally.end_sums`): per axis the correlation of the row's end with
    the player's (0 where the row's never moves), the mean distance between
    the two ends (pixels), their mean absolute gap and how far the row's goes
    along the player's."""
    v = sums.cpu().tolist()
    n = max(v[0], 1.0)
    out = {}
    for k, axis in enumerate("xy"):
        sx, sy, sxx, syy, sxy = (x / n for x in v[1 + 5 * k : 6 + 5 * k])
        var_x, var_y = sxx - sx * sx, syy - sy * sy
        r = 0.0
        if var_x > 1e-12:
            r = (sxy - sx * sy) / math.sqrt(var_x * var_y) if var_y > 0 else math.nan
        out[f"turn_end_r_{axis}_{m}"] = float(r)
    out[f"camera_dist_{m}"] = v[11] / n
    out[f"turn_end_err_{m}"] = v[12] / n
    out[f"turn_end_toward_{m}"] = v[13] / n
    return out


def seen_frames(config) -> int:
    """Frames (30 a second) a policy's window reads: its context, a pixel
    policy's positions times their spacing (``EventConfig.pixel_every``)."""
    return config.context * (config.pixel_every if getattr(config, "pixels", "") else 1)


def pixel_outputs(
    model: EventPolicy,
    tokens,
    data: EventData,
    windows: np.ndarray,
    chosen: torch.Tensor,
    first: int,
    lead: int,
) -> dict:
    """A pixel policy's chunks of the chosen targets, as :func:`window_outputs`
    gives a window policy's: each read from its ``context`` frames every
    ``pixel_every`` up to the frame ``model.config.lead`` before the target,
    their fused tokens from ``tokens`` (:func:`~agentzero.policy.pixels.wave_tokens`
    of the set's validation waves); with the weapon head, ``weapon`` ``[2]``:
    its right frames and the frames whose class the banner gives, over the
    windows' frames."""
    c = model.config
    device = next(model.parameters()).device
    b, p = (x.cpu().numpy() for x in torch.nonzero(chosen, as_tuple=True))
    newest = windows[b, 1] + first + p + lead - c.lead
    frames = newest[:, None] - c.pixel_every * np.arange(c.context - 1, -1, -1)
    tracks = windows[b, 0]
    rows = torch.from_numpy(tokens.rows(tracks, frames))
    out: dict[str, list] = {}
    weapon = torch.zeros(2)
    for a in range(0, len(rows), 256):
        with torch.no_grad(), torch.autocast(device.type, torch.bfloat16):
            states, said = wave_window_read(model, tokens, rows[a : a + 256], device)
            for k, v in model.direct_outputs(states, said).items():
                out.setdefault(k, []).append(v.float())
    if model.weapon_head is not None and data.weapon is not None:
        index = data.offsets[tracks][:, None] + frames
        truth = data.weapon[torch.from_numpy(index).to(data.weapon.device)].cpu()
        guess = tokens.weapon[rows]
        known = truth >= 0
        weapon = torch.stack([((guess == truth) & known).sum(), known.sum()]).float()
    outputs = {k: torch.cat(v) for k, v in out.items()}
    if model.weapon_head is not None:
        outputs["weapon"] = weapon
    return outputs


WINDOW_BATCH = 64
"""Windows a window policy reads at once (:func:`window_outputs`;
``--window-batch``: fewer beside a training on the GPU)."""


def window_outputs(
    model: EventPolicy,
    data: EventData,
    windows: np.ndarray,
    chosen: torch.Tensor,
    first: int,
    lead: int,
) -> torch.Tensor:
    """A window policy's chunks of the chosen targets (bool ``[B, T']`` of
    the positions from ``first`` of the scoring ``windows``, whose targets are
    ``lead`` frames after the frame seen): each read from the window of the
    policy's ``context`` frames that ends ``model.config.lead`` frames before
    the target (its chunk's first frame the target): its outputs
    (:meth:`~agentzero.policy.events.EventPolicy.direct_outputs`, ``[N,
    ...]`` each) and with the weapon head, ``weapon`` ``[2]``, its right
    frames and the frames whose class the banner gives, over the windows."""
    c = model.config
    b, p = (x.cpu().numpy() for x in torch.nonzero(chosen, as_tuple=True))
    target = windows[b, 1] + first + p + lead
    starts = np.stack([windows[b, 0], target - c.lead - (c.context - 1)], 1)
    out: dict[str, list] = {}
    weapon = torch.zeros(2)
    for a in range(0, len(starts), WINDOW_BATCH):
        batch = data.batch(starts[a : a + WINDOW_BATCH], c.context, c.lead, c.context)
        with torch.no_grad(), torch.autocast(data.device.type, torch.bfloat16):
            tokens = model.input_tokens(batch["tokens"], batch.get("motion"))
            states = model.event_states(tokens, model_inputs(batch))[:, -1]
            for k, v in model.direct_outputs(states).items():
                out.setdefault(k, []).append(v.float())
            if model.weapon_head is not None and "weapon" in batch:
                guess = model.weapon_logits(tokens, model_inputs(batch)).argmax(-1)
                known = batch["weapon"] >= 0
                right = ((guess == batch["weapon"]) & known).sum()
                weapon += torch.stack([right, known.sum()]).float().cpu()
    outputs = {k: torch.cat(v) for k, v in out.items()}
    if model.weapon_head is not None:
        outputs["weapon"] = weapon
    return outputs


def val_wave_set(
    args, device, storage=None, lean: bool = False
) -> tuple[EventData, dict[str, str]]:
    """The tracks of a validation waves file (``--val-waves``) that have
    tokens and features (with ``args.features`` None, every track the token
    caches hold: what a pixel policy needs), with their waves' frames marked
    (``val``), and each track's source; the set on ``storage`` (default
    ``device``), its tokens left in the caches' memory maps with ``lean``."""
    from agentzero.data.session import load_session
    from agentzero.idm.split import read_splits
    from agentzero.policy.chunks import read_val_waves, track_sources
    from agentzero.policy.data import session_tracks
    from agentzero.policy.event_train import (
        IDM,
        corpus_track,
        holder,
        session_event_tracks,
        wave_frames,
        wave_weapons,
    )
    from agentzero.policy.tokens import idm_pos_weight

    waves = read_val_waves(args.val_waves)
    splits = read_splits(args.splits)
    root = Path(splits["root"])
    train_rows = [r for r in splits["train"] if True]
    from agentzero.data.session import skipped_sessions

    own = session_tracks(
        [
            load_session(root / n)
            for n in sorted({r.session for r in train_rows} - skipped_sessions())
        ],
        train_rows,
    )
    coefs = [t.turn_coef for t in own if not np.isnan(t.turn_coef).any()]
    coef = np.mean(coefs, 0).astype(np.float32)
    pos_weight = idm_pos_weight(IDM.parent)
    rows = splits["train"] + splits["val"] + splits.get("test", [])
    weapons = wave_weapons()  # the banner's classes: a policy that reads them has them
    tracks = []
    for name in sorted(waves):
        if name.endswith((".mkv", ".mp4")):  # a session's segment
            session, segment = name.split("/")
            found = session_event_tracks(
                [load_session(root / session)],
                [r for r in rows if r.session == session and r.segment == segment],
                args.cache,
                args.features,
                waves=weapons,
            )
            track = found[0] if found else None
        elif holder(args.cache, f"{name}.npz") is None:
            track = None  # not labelled
        else:
            track = corpus_track(
                args.cache, name, args.features, coef, pos_weight, waves=weapons
            )
        if track is None:
            continue
        track.val = wave_frames(len(track.count), waves[name])
        tracks.append(track)
    data = EventData(tracks, device, storage, lean=lean)
    sources = track_sources(args.val_waves)
    print(
        f"validation waves: {len(tracks)} of {len(waves)} tracks with tokens"
        + ("" if args.features is None else " and features")
        + f", {float(data.val.sum()) / 30 / 3600:.2f} h of waves",
        flush=True,
    )
    return data, {t.name: sources[t.name] for t in tracks}


class SetScore:
    """A set's rows' tallies (:func:`score_set`), added a part of the set at a
    time (a reader policy's tokens are encoded a group of tracks at a time),
    and the targets scored (``targets``: ``[N, 2]`` arrays of track and target
    frame, in order: the committed plans' chains,
    :func:`~agentzero.policy.commit.chains_of`)."""

    def __init__(self):
        self.tallies: dict[str, Tally] = {}
        self.extra: dict[str, dict[str, list]] = {}  # plan picks, weapon hits
        self.targets: list[np.ndarray] = []

    def scored(self) -> np.ndarray:
        """int64 ``[N, 2]``: every target scored so far, in order."""
        if not self.targets:
            return np.zeros((0, 2), np.int64)
        return np.concatenate(self.targets)

    def result(self) -> dict:
        """Every row's measures so far."""
        results = {row: tally.result() for row, tally in self.tallies.items()}
        for name, counts in self.extra.items():  # the best scored plan's share
            for key, label in (
                ("pick", "plan_pick_acc"),
                ("pick2", "plan_pick_top2"),
                ("pick3", "plan_pick_top3"),
                ("weapon", "weapon_acc"),
            ):
                if key in counts and name in results:
                    right, total = counts[key]
                    results[name][label] = right / total if total else float("nan")
        return results


def scored_targets(data: EventData, args, context: int) -> np.ndarray:
    """int64 ``[N, 2]``: the targets :func:`score_set` scores on a set's
    validation waves (track, target frame, in order) for policies that read
    ``context`` frames, without reading any policy (``chunk_eval
    --commit-only``: the committed plans' chains alone)."""
    lead = LEAD_FRAMES
    frames, span = args.frames, args.span or 2 * context
    first = context - 1
    windows = data.windows(span, lead, span - first)
    out = []
    for a in range(0, len(windows), args.batch):
        part = windows[a : a + args.batch]
        batch = data.batch(part, span, lead, context, frames)
        t = batch["mask"].shape[1] - first
        ok = strip_windows(batch["ahead_valid"][:, first:], frames, t)[:, :, 1:].all(-1)
        ok &= batch["mask"][:, first:]
        camera = strip_windows(batch["ahead_turn"][:, first:], frames, t)[:, :, 1:]
        ok &= torch.isfinite(camera).all(-1).all(-1)
        extent = context + lead + frames
        seen = part[:, 1][:, None] + first + np.arange(t)[None]
        flat = np.stack([np.repeat(part[:, 0], t), (seen - context).reshape(-1)], 1)
        inside = np.zeros(len(flat), bool)
        fine = flat[:, 1] >= 0
        inside[fine] = data.val_hits(flat[fine].astype(np.int64), extent) == extent
        ok &= torch.from_numpy(inside.reshape(len(part), t)).to(ok.device)
        b, p = (x.cpu().numpy() for x in torch.nonzero(ok, as_tuple=True))
        out.append(np.stack([part[b, 0], part[b, 1] + first + p + lead], 1))
    return np.concatenate(out) if out else np.zeros((0, 2), np.int64)


def score_set(
    models: dict,
    data: EventData,
    args,
    sources: dict[str, str] | None = None,
    pixel_tokens: dict | None = None,
    into: SetScore | None = None,
    tracks=None,
) -> dict:
    """Every row's measures over one set; with ``sources`` (the tracks'), only
    the targets whose window (the ``context`` frames before, from the lead
    on) and chunk lie wholly inside the set's validation waves, also by
    source. A pixel policy's chunks come from its tokens of the set's waves
    (``pixel_tokens[name]``, :func:`~agentzero.policy.pixels.wave_tokens`).
    With ``tracks``, those tracks alone; with ``into``, added to its
    tallies (the measures returned are all of its so far)."""
    into = SetScore() if into is None else into
    context = seen_frames(next(iter(models.values())).config)
    lead = LEAD_FRAMES  # the targets: lead frames after the frames seen
    frames, span = args.frames, args.span or 2 * context
    first = context - 1
    for model in models.values():  # each frame read with the last context frames
        if model.transformer.causal:
            model.transformer.span = model.config.context
    windows = data.windows(span, lead, span - first)
    if tracks is not None:
        windows = windows[np.isin(windows[:, 0], list(tracks))]
    # the set's frequencies where the truth is (a set kept in host memory: its device)
    prior = {k: v.to(data.device) for k, v in set_prior(data).items()}
    tallies, extra = into.tallies, into.extra
    began = time.time()
    for a in range(0, len(windows), args.batch):
        batch = data.batch(windows[a : a + args.batch], span, lead, context, frames)
        t = batch["mask"].shape[1] - first
        ok = strip_windows(batch["ahead_valid"][:, first:], frames, t)[:, :, 1:].all(-1)
        ok &= batch["mask"][:, first:]
        camera = strip_windows(batch["ahead_turn"][:, first:], frames, t)[:, :, 1:]
        ok &= torch.isfinite(camera).all(-1).all(-1)
        part = windows[a : a + args.batch]
        if sources is not None:  # wholly inside the validation waves
            extent = context + lead + frames  # the window's frames, then its chunk
            seen = part[:, 1][:, None] + first + np.arange(t)[None]
            starts = seen - context  # the target u = seen + lead
            flat = np.stack([np.repeat(part[:, 0], t), starts.reshape(-1)], 1).astype(
                np.int64
            )
            inside = np.zeros(len(flat), bool)
            fine = flat[:, 1] >= 0
            inside[fine] = data.val_hits(flat[fine], extent) == extent
            ok &= torch.from_numpy(inside.reshape(len(part), t)).to(ok.device)
        if not ok.any():
            continue
        b_at, p_at = (x.cpu().numpy() for x in torch.nonzero(ok, as_tuple=True))
        into.targets.append(
            np.stack([part[b_at, 0], part[b_at, 1] + first + p_at + lead], 1)
        )
        truth, before = truth_chunk(batch, frames, first, ok)
        n = len(truth["buttons"])
        rows = {
            "persistence": persistence_keys(before, frames),
            "prior": {k: v.expand(n, frames, *v.shape) for k, v in prior.items()},
        }
        for name, model in models.items():
            if model.config.window and getattr(model.config, "pixels", ""):
                chunk = pixel_outputs(
                    model,
                    pixel_tokens[name],
                    data,
                    windows[a : a + args.batch],
                    ok,
                    first,
                    lead,
                )
            elif model.config.window:  # its own window before each target
                chunk = window_outputs(
                    model, data, windows[a : a + args.batch], ok, first, lead
                )
            if model.config.window:
                if "weapon" in chunk:
                    counts = extra.setdefault(name, {}).setdefault("weapon", [0, 0])
                    counts[0] += float(chunk["weapon"][0])
                    counts[1] += float(chunk["weapon"][1])
                if "plans" not in chunk:
                    rows[name] = direct_keys(
                        chunk["direct"], frames, bool(model.config.totals)
                    )
                    continue
                rows[name] = plan_keys(chunk, frames)  # the best scored plan
                best = nearest_plans(chunk["plans"], truth)
                rows[f"{name}:best{model.config.plans}"] = plan_keys(
                    chunk, frames, best
                )
                order = chunk["scores"].float().argsort(-1, descending=True)
                for k in (1, 2, 3):
                    key = "pick" if k == 1 else f"pick{k}"
                    counts = extra.setdefault(name, {}).setdefault(key, [0, 0])
                    counts[0] += float((order[:, :k] == best[:, None]).any(-1).sum())
                    counts[1] += len(best)
                continue
            with torch.no_grad(), torch.autocast(data.device.type, torch.bfloat16):
                tokens = model.input_tokens(batch["tokens"], batch.get("motion"))
                states = model.event_states(tokens, model_inputs(batch))[:, first:]
                if model.config.direct:
                    outputs = {"direct": model.direct(states)}
                else:
                    outputs = model.read(states)
            picked = {k: v[ok] for k, v in outputs.items()}
            if "direct" in picked:
                rows[name] = direct_keys(
                    picked["direct"], frames, bool(model.config.totals)
                )
            else:
                rows[f"{name}:held"] = event_keys(picked, before, frames, False)
                if "ahead" in picked:
                    rows[name] = event_keys(picked, before, frames, True)
        groups = {"all": None}
        if sources is not None:  # each chunk's track's source
            b_idx = torch.nonzero(ok, as_tuple=True)[0].cpu().numpy()
            of = np.array([sources.get(data.names[k], "") for k in part[b_idx, 0]])
            groups |= {src: torch.from_numpy(of == src) for src in sorted(set(of))}
        for row, pred in rows.items():
            for group, pick in groups.items():
                key = row if group == "all" else f"{row}|{group}"
                if pick is None:
                    tallies.setdefault(key, Tally(frames)).add(pred, truth)
                elif bool(pick.any()):
                    pick = pick.to(truth["buttons"].device)
                    tallies.setdefault(key, Tally(frames)).add(
                        {k: v[pick] for k, v in pred.items()},
                        {k: v[pick] for k, v in truth.items()},
                    )
    print(f"  {len(windows)} windows in {time.time() - began:.0f} s", flush=True)
    return into.result()


def pixel_forward(model: EventPolicy, tokens):
    """:func:`~agentzero.policy.commit.run_chains`' ``forward`` of a pixel
    policy: the outputs (``[N, ...]``, float) of its windows before targets of
    a set's waves, from its wave tokens (``tokens``), each window given a
    prefix and delay when they are given."""
    c = model.config
    device = next(model.parameters()).device

    @torch.no_grad()
    def forward(tracks, targets, prefix=None, delay=None) -> dict:
        newest = targets - c.lead
        frames = newest[:, None] - c.pixel_every * np.arange(c.context - 1, -1, -1)
        rows = torch.from_numpy(tokens.rows(tracks, frames))
        out: dict[str, list] = {}
        for a in range(0, len(rows), WINDOW_BATCH):
            given = {}
            if prefix is not None:
                take = slice(a, a + WINDOW_BATCH)
                given = {
                    "prefix": prefix[take].to(device),
                    "delay": delay[take].to(device),
                }
            with torch.autocast(device.type, torch.bfloat16):
                states, said = wave_window_read(
                    model, tokens, rows[a : a + WINDOW_BATCH], device, **given
                )
                for k, v in model.direct_outputs(states, said).items():
                    out.setdefault(k, []).append(v.float())
        return {k: torch.cat(v) for k, v in out.items()}

    return forward


class ChainInputs:
    """A token policy's window inputs along chains of targets
    (:func:`~agentzero.policy.commit.chains_of`), each chain's stretch
    gathered once (the frames its windows read, on the host), each step's
    windows sliced from them: consecutive windows share all but a frame,
    and a set kept in memory maps (``val_wave_set``'s ``lean``) is slow to
    gather from window by window."""

    KEYS = ("tokens", "motion", *INPUT_KEYS)

    def __init__(self, data: EventData, chains: np.ndarray, context: int, lead: int):
        self.context, self.device = context, data.device
        self.firsts: dict[int, np.ndarray] = {}
        self.stretches: dict[tuple[int, int], dict] = {}
        for track, first, length in chains:
            start = first - lead - (context - 1)
            batch = data.batch(
                np.array([[track, start]], np.int64),
                length + context - 1,
                lead,
                context,
            )
            self.stretches[(int(track), int(first))] = {
                k: batch[k][0].cpu() for k in self.KEYS if k in batch
            }
        for track, first in self.stretches:
            self.firsts.setdefault(track, []).append(first)
        self.firsts = {k: np.sort(v) for k, v in self.firsts.items()}

    def windows(self, tracks: np.ndarray, targets: np.ndarray) -> dict:
        """The windows before ``targets`` (each in a chain), ``[N, context,
        ...]`` on the set's device."""
        rows = []
        for track, target in zip(tracks, targets):
            firsts = self.firsts[int(track)]
            first = int(firsts[np.searchsorted(firsts, target, side="right") - 1])
            at = int(target) - first
            stretch = self.stretches[(int(track), first)]
            rows.append({k: v[at : at + self.context] for k, v in stretch.items()})
        return {
            k: torch.stack([r[k] for r in rows]).to(self.device, non_blocking=True)
            for k in rows[0]
        }


def token_forward(
    model: EventPolicy, data: EventData, inputs: ChainInputs | None = None
):
    """:func:`~agentzero.policy.commit.run_chains`' ``forward`` of a window
    policy on the frozen tokens and features (ev11's), as
    :func:`window_outputs` reads it; with ``inputs``, its windows sliced
    from them."""
    c = model.config

    @torch.no_grad()
    def part(tracks, targets) -> dict:
        if inputs is not None:
            batch = inputs.windows(tracks, targets)
        else:
            starts = np.stack([tracks, targets - c.lead - (c.context - 1)], 1)
            batch = data.batch(starts.astype(np.int64), c.context, c.lead, c.context)
        with torch.autocast(data.device.type, torch.bfloat16):
            tokens = model.input_tokens(batch["tokens"], batch.get("motion"))
            states = model.event_states(tokens, model_inputs(batch))[:, -1]
            out = model.direct_outputs(states)
        return {k: v.float() for k, v in out.items()}

    def forward(tracks, targets, prefix=None, delay=None) -> dict:
        parts = [
            part(tracks[a : a + WINDOW_BATCH], targets[a : a + WINDOW_BATCH])
            for a in range(0, len(tracks), WINDOW_BATCH)
        ]
        return {k: torch.cat([p[k] for p in parts]) for k in parts[0]}

    return forward


def chain_truth(data: EventData, frames: int):
    """:func:`~agentzero.policy.commit.run_chains`' ``truth_of``: the player's
    chunks of targets (:func:`truth_chunk`'s, ``[N, frames, ...]``)."""

    @torch.no_grad()
    def truth_of(tracks, targets) -> dict:
        windows = np.stack([tracks, targets - 1], 1).astype(np.int64)
        batch = data.batch(windows, 1, 1, 0, frames)
        ok = torch.ones(len(windows), 1, dtype=torch.bool, device=batch["mask"].device)
        return truth_chunk(batch, frames, 0, ok)[0]

    return truth_of


def commit_rows(
    name: str,
    model: EventPolicy,
    data: EventData,
    targets: np.ndarray,
    modes: list,
    frames: int,
    sources: dict[str, str] | None = None,
    tokens=None,
    weak: EventPolicy | None = None,
    weak_tokens=None,
    into: dict | None = None,
) -> dict:
    """A plan policy's committed plans' rows (:mod:`agentzero.policy.commit`)
    along the scored ``targets`` (:attr:`SetScore.targets`), each mode's as
    ``<name>:<mode>`` (and ``|<source>``): a pixel policy from its wave
    ``tokens``, a token policy from ``data``; ``weak`` (and its tokens), the
    forward contrast's weaker policy; ``into``, the modes' tallies so far."""
    from agentzero.policy.commit import chains_of, run_chains

    chains = chains_of(targets)
    groups = None
    if sources is not None:
        of = np.array([sources.get(data.names[k], "") for k in chains[:, 0]])
        groups = {src: of == src for src in sorted(set(of)) if src}

    inputs = {}  # the token policies' chains' inputs, by context (shared)

    def forward_of(policy, its_tokens):
        if getattr(policy.config, "pixels", ""):
            return pixel_forward(policy, its_tokens)
        c = policy.config
        if (c.context, c.lead) not in inputs:
            inputs[(c.context, c.lead)] = ChainInputs(data, chains, c.context, c.lead)
        return token_forward(policy, data, inputs[(c.context, c.lead)])

    weak_forward = None if weak is None else forward_of(weak, weak_tokens)
    began = time.time()
    rows = run_chains(
        chains,
        modes,
        forward_of(model, tokens),
        chain_truth(data, frames),
        frames,
        groups,
        weak_forward,
        getattr(model.config, "prefix", 0),
        into,
    )
    print(
        f"  {name}: {len(modes)} ways to commit along {len(chains)} chains "
        f"({len(targets)} targets) in {time.time() - began:.0f} s",
        flush=True,
    )
    return {f"{name}:{k}": v for k, v in rows.items()}


def wave_set_tokens(model: EventPolicy, data: EventData, args, stretches=None):
    """A pixel policy's tokens of every frame of a set's validation waves
    (:func:`~agentzero.policy.pixels.wave_tokens`; ``stretches``, those of
    some of its tracks), decoded from the videos of ``args.videos`` and the
    sessions of ``args.splits``."""
    from agentzero.idm.split import read_splits
    from agentzero.policy.pixels import (
        clip_source,
        track_videos,
        val_stretches,
        wave_tokens,
    )

    began = time.time()
    root = Path(read_splits(args.splits)["root"])
    videos = track_videos(data.names, args.videos, root)
    stretches = val_stretches(data) if stretches is None else stretches
    piece = getattr(args, "wave_piece", 300)
    out = wave_tokens(
        model, data, clip_source(videos), stretches, 1, args.decoders, piece
    )
    print(
        f"  {len(out.tokens)} frames of {len(stretches)} tracks decoded and encoded in "
        f"{time.time() - began:.0f} s",
        flush=True,
    )
    return out


def table(result: dict, frames: int) -> list[str]:
    """The headline measures as a Markdown table (row names with ``|``, a
    source's, written with ``/``, so that the table keeps its columns)."""
    cols = [
        ("loss", "loss", 3),
        ("buttons CE", "buttons_ce", 4),
        ("ZR acc / F1", ("zr_acc", "zr_f1"), 3),
        ("ZL acc / F1", ("zl_acc", "zl_f1"), 3),
        ("R/B F1", ("r_f1", "b_f1"), 2),
        ("pushed acc / F1", ("pushed_acc", "pushed_f1"), 3),
        ("lx/ly acc", ("lx_acc", "ly_acc"), 3),
    ]
    held = [("shooting (ZR)", "zr"), ("squid (ZL)", "zl"), ("swimming", "swim")]
    running = [
        ("buttons' totals fwd/both/early", [f"rt_{v}_buttons" for v in VARIANTS]),
        ("stick path fwd/both/early", [f"rt_{v}_stick" for v in VARIANTS]),
        ("camera path fwd/both/early", [f"rt_{v}_camera" for v in VARIANTS]),
        ("first 0.5 s stick / camera", ["q0_stick_err", "q0_camera_err"]),
        ("ZR/ZL starts found ±3", ["press_zr_recall3", "press_zl_recall3"]),
        (
            "plan picked = best top 1/2/3",
            ["plan_pick_acc", "plan_pick_top2", "plan_pick_top3"],
        ),
        ("weapon acc", ["weapon_acc"]),
        (
            "switch mean / share / index",
            ["switch_mean", "switch_share", "switch_index"],
        ),
    ]
    tech = [
        (f"{n} model/label a chunk", [f"tech_{n}_model", f"tech_{n}_label"])
        for n in TECHNIQUES
    ]
    shown = [m for m in (12, 30, 60) if m <= frames]
    rs = [m for m in (30, 60) if m <= frames]
    head = [c for c, _, _ in cols]
    head += ["camera off px, mean every 0.2 s"]
    head += [f"camera off {m / 30:g} s px" for m in shown]
    head += [f"camera r_x/r_y {m / 30:g} s" for m in rs]
    head += [f"{label} held: cut / mean / player" for label, _ in held]
    head += [label for label, _ in running] + [label for label, _ in tech]
    lines = ["| row | " + " | ".join(head) + " |", "|" + "---|" * (len(head) + 1)]
    for row, r in result.items():
        cells = []
        for _, key, d in cols:
            keys = key if isinstance(key, tuple) else (key,)
            cells.append(" / ".join(f"{r[k]:.{d}f}" for k in keys))
        cells.append(f"{r.get('camera_dist_mean', float('nan')):.1f}")
        cells += [f"{r[f'camera_dist_{m}']:.0f}" for m in shown]
        cells += [
            f"{r[f'turn_end_r_x_{m}']:.2f}/{r[f'turn_end_r_y_{m}']:.2f}" for m in rs
        ]
        cells += [
            " / ".join(
                f"{r.get(f'held_{key}_{w}', float('nan')):.2f}"
                for w in ("cut", "mean", "player")
            )
            for _, key in held
        ]
        cells += [
            " / ".join(f"{r.get(k, float('nan')):.2f}" for k in keys)
            for _, keys in running + tech
        ]
        lines.append(f"| {row.replace('|', '/')} | " + " | ".join(cells) + " |")
    return lines


def main() -> None:
    """Command line entry point."""
    global WINDOW_BATCH
    parser = argparse.ArgumentParser(description="The next 60 frames, key by key.")
    parser.add_argument("--events", type=Path, nargs="+", required=True)
    parser.add_argument(
        "--names", nargs="*", help="the rows' names (default: the runs')"
    )
    parser.add_argument(
        "--features",
        type=Path,
        nargs="*",
        help="the state encoder's feature caches, which the token policies read and "
        "whose tracks alone are scored (none: every track the token caches hold, "
        "for pixel policies alone)",
    )
    parser.add_argument("--cache", type=Path, nargs="+", default=[CACHE / "v4"])
    parser.add_argument("--splits", type=Path, default=Path("splits.json"))
    parser.add_argument("--corpus-dir", type=Path, default=CORPUS)
    parser.add_argument("--sets", nargs="+", default=["azu_test", "azu_val"])
    parser.add_argument("--test-videos", nargs="*", default=["KD6OO2oZyxA"])
    parser.add_argument("--val-videos", type=Path)
    parser.add_argument(
        "--val-waves",
        type=Path,
        help="score the validation waves of this file (every source's, wholly "
        "inside them) instead of --sets",
    )
    parser.add_argument("--frames", type=int, default=60)
    parser.add_argument(
        "--span", type=int, default=0, help="window frames (default twice the context)"
    )
    parser.add_argument("--batch", type=int, default=16, help="windows at once")
    parser.add_argument(
        "--videos",
        type=Path,
        nargs="+",
        default=[CORPUS, OWN_ARCHIVE],
        help="the corpora whose videos a pixel policy's frames are decoded from",
    )
    parser.add_argument(
        "--decoders",
        type=int,
        default=4,
        help="a pixel policy's frames: ffmpegs at once, a core each",
    )
    parser.add_argument(
        "--modes",
        nargs="*",
        default=[],
        help="the committed plans' rows of each plan policy (agentzero.policy.commit): "
        "'study' (its grid of modes), or modes as NAME:SELECT[:KEY=VALUE...] (e.g. "
        "bid:bid:rho=0.9:lam=1:mask=1); none: no such rows",
    )
    parser.add_argument(
        "--commit-only",
        action="store_true",
        help="the committed plans' rows alone (--modes): the targets found without "
        "the policies' own rows (a scored checkpoint's rows are already there)",
    )
    parser.add_argument(
        "--weak",
        nargs="*",
        default=[],
        help="a weaker checkpoint of each --events run, in order ('-' none), for the "
        "forward contrast's modes",
    )
    parser.add_argument(
        "--delay",
        type=int,
        default=0,
        help="the study's frames frozen before each new plan takes over",
    )
    parser.add_argument(
        "--score-group",
        type=int,
        default=60000,
        help="frames of validation waves encoded and scored at once when a policy "
        "reads its newest frame's cells (32 tokens a frame)",
    )
    parser.add_argument(
        "--encode-chunk",
        type=int,
        default=0,
        help="frames a pixel policy encodes at once (default pixels.CHECKPOINT_FRAMES, "
        "32; fewer beside a training)",
    )
    parser.add_argument(
        "--wave-piece",
        type=int,
        default=300,
        help="frames of a pixel policy's validation waves decoded and encoded at once "
        "(fewer beside a training)",
    )
    parser.add_argument(
        "--window-batch",
        type=int,
        default=WINDOW_BATCH,
        help="windows a window policy reads at once (fewer beside a training)",
    )
    parser.add_argument(
        "--gpu-cap-gib",
        type=float,
        default=0.0,
        help="the most of the GPU's memory this run may hold (beside a training; 0: no cap)",
    )
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    WINDOW_BATCH = args.window_batch
    if args.encode_chunk:
        from agentzero.policy import pixels

        pixels.CHECKPOINT_FRAMES = args.encode_chunk
    torch.set_num_threads(4)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if args.gpu_cap_gib and device.type == "cuda":  # out of memory before more
        total = torch.cuda.get_device_properties(device).total_memory
        torch.cuda.set_per_process_memory_fraction(args.gpu_cap_gib * 2**30 / total)
    names = args.names or [
        p.parent.name + ("" if p.stem in ("best", "step18000") else f"@{p.stem}")
        for p in args.events
    ]
    models: dict[str, EventPolicy] = {
        n: load_event_policy(p, device) for n, p in zip(names, args.events)
    }
    weak = {
        n: load_event_policy(p, device)
        for n, p in zip(names, args.weak)
        if str(p) != "-"
    }
    args.out.mkdir(parents=True, exist_ok=True)
    result_path = args.out / "out.json"
    result = json.loads(result_path.read_text()) if result_path.is_file() else {}
    args.features = args.features or None
    pixel = {n: m for n, m in models.items() if getattr(m.config, "pixels", "")}
    if pixel and not args.val_waves:
        parser.error("pixel policies are scored on --val-waves")
    if args.val_waves:  # the validation waves of every source
        lean = bool(
            pixel or args.modes
        )  # tokens left in the caches, the set on the host
        host = torch.device("cpu") if lean else None
        data, sources = val_wave_set(args, device, host, lean=lean)
        sets = {"val_waves": (data, sources)}
    else:
        sets = {k: (v, None) for k, v in load_sets(args, args.sets, device).items()}
    from agentzero.policy.commit import parse_mode, study2_modes, study_modes
    from agentzero.policy.pixels import stretch_groups, val_stretches

    def modes_of(name: str) -> list:
        """The modes of ``--modes``: ``study`` and ``study2`` (their lists), or
        each spelled out; once a name."""
        found = []
        for text in args.modes:
            if text == "study":
                found += study_modes(name in weak, args.delay)
            elif text == "study2":
                found += study2_modes(name in weak, args.delay)
            else:
                found.append(parse_mode(text))
        return list({m.name: m for m in found}.values())

    for set_name, (data, sources) in sets.items():
        print(f"{set_name}:", flush=True)
        groups = [None]
        if any(getattr(m.config, "pixel_reader", 0) for m in models.values()):
            groups = stretch_groups(val_stretches(data), args.score_group)
        into, committed = SetScore(), {n: {} for n in models}
        rows = {}
        for group in groups:  # a reader policy's tokens a group of tracks at a time
            tokens = {
                n: wave_set_tokens(m, data, args, group) for n, m in pixel.items()
            }
            weak_tokens = {
                n: wave_set_tokens(m, data, args, group)
                for n, m in weak.items()
                if getattr(m.config, "pixels", "")
            }
            before = len(into.targets)
            tracks = None if group is None else set(group)
            if args.commit_only:  # the targets alone, every policy's context the same
                context = seen_frames(next(iter(models.values())).config)
                targets = scored_targets(data, args, context)
                if tracks is not None:
                    targets = targets[np.isin(targets[:, 0], list(tracks))]
            else:
                rows = score_set(models, data, args, sources, tokens, into, tracks)
                targets = np.concatenate(
                    into.targets[before:] or [np.zeros((0, 2), int)]
                )
            for name, model in models.items():
                if not args.modes or not model.config.plans:
                    continue
                rows |= commit_rows(
                    name,
                    model,
                    data,
                    targets,
                    modes_of(name),
                    args.frames,
                    None if args.commit_only else sources,  # the study: the whole set
                    tokens.get(name),
                    weak.get(name),
                    weak_tokens.get(name),
                    committed[name],
                )
            del tokens, weak_tokens
        result.setdefault(set_name, {}).update(rows)
        lines = table(result[set_name], args.frames)
        print("\n".join(lines), flush=True)
        (args.out / f"{set_name}.md").write_text("\n".join(lines) + "\n")
        result_path.write_text(json.dumps(result, indent=1) + "\n")
    print(f"done; {args.out}", flush=True)


if __name__ == "__main__":
    main()
