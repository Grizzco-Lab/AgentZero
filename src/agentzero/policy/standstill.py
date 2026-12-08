"""The standstill probe: does an event policy decide to move and turn from
what is on screen when its screen is still?

Live, the bot stands still, so its screen is still, so it keeps standing.
Scored open loop on Azu's footage, where the screen moves when he moves,
the policies move at his rhythm; the still-screen probe
(:mod:`agentzero.policy.stillness`) takes their starts down by half or more
with the last 4 to 15 frames before a true start made a still screen. Azu's
own stops are short (0.7 s on average), so his footage holds almost none of
the bot's state: seconds of a still screen.

At sampled moments of held-out play (:func:`moments`; ``azu_test``, Azu's
test video against the IDM's labels, and ``val``, the player's held-out
sessions, true input), each policy reads the window that ends at the frame
seen ``t`` (its target ``u = t + lead``), teacher forced, in each of the
:data:`CONTEXTS`:

- ``real``: the true frames;
- ``frozen_1s``: the last :data:`HORIZON` frames (1 s) show frame ``t``,
  still;
- ``frozen_all``: the whole window (240 frames, 8 s; a policy's own
  window, :data:`MOMENT_CONTEXT`) shows frame ``t``, still, as when the bot
  has stood for a while;

every other input as it is (the encoder's state and HUD heads, the slots
and shares, the grid; the own actions, which the policies of ``--no-actions``
do not read); and one more, the bot's own view:

- ``held``: ``frozen_all`` with the inputs of :data:`HELD` held at frame
  ``t``'s through the window too, a still world, objects and all.

A still frame's token is the policy's per-frame parts on
:data:`~agentzero.policy.model.HISTORY` + 1 copies of the picture
(:func:`still_tokens`), as a still screen gives them live (no cell motion).

The moments are stratified by cell (:func:`cells`): what the player does
(``start``: at rest from ``t`` to ``u - 1``, moving within :data:`HORIZON`
frames from ``u``; ``stay``: at rest and not moving within them;
``moving``: moving from ``t`` to ``u - 1``), the target nearest the
crosshair at ``t`` (:data:`TARGETS`: a golden egg, the basket, a Salmonid;
or none) and, with one within :data:`~agentzero.policy.event_eval.AIM` of
the crosshair, whether the player's crosshair goes at least :data:`TOWARD`
of the way to it over the :data:`TURN_FRAMES` frames from ``u``
(``toward``) or not (``other``). A cell gives at most ``--per-cell``
moments, each weighted by its cell's candidates over those drawn, so that a
group's means are the set's.

The readings (:func:`policy_readings`, :func:`group_readings`), the
player's beside each policy's:

- ``move``: P(a movement start within :data:`HORIZON` frames) at rest, from
  the ``move_on`` hazard at ``u`` held for the second and drawn as play
  draws it (the checkpoint's hazard scales, :func:`within`); the player's,
  his share of starts; ``move_auc``, how well it tells ``start`` from
  ``stay``; ``stop`` (moving, ``move_off``) and ``zr`` (ZR released,
  ``zr_on``) likewise;
- ``cos``: the cosine of the push a start would draw from the direction
  head as play draws it (:func:`draw_cosines`) with the way the player
  pushed the stick over the :data:`HORIZON` frames from ``u`` (his mean push
  from rest), where he moved; the player's, the cosine a push always in the
  group's mean direction gets (what a policy that reads nothing reaches);
- ``r_x``, ``r_y``: the turn head's expected turn at ``u`` against the
  player's mean turn over the :data:`TURN_FRAMES` frames from ``u``
  (Pearson's r); ``toward``, the turn along the direction of the target
  (pixels a frame at 640 x 360, positive toward it) and ``toward_share``,
  the share of moments turning toward it rather than away; ``size``, the
  turn's length.

Usage::

    uv run python -m agentzero.policy.standstill --events runs/policy/ev3/best.pt ...
        --features runs/events/features/v6 --out runs/scores/standstill
        [--spatial PACK] [--per-cell 150] [--val-videos runs/events/val-azu-videos.txt]

``--rescore`` reads the readings again from the heads a run kept
(``<out>/<set>.npz``), without the policies.
"""

import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import torch
from scipy.special import expit, logit

from agentzero.corpus.store import read_segments
from agentzero.idm.actions import TURN, stick_rest, turn
from agentzero.idm.split import read_splits
from agentzero.policy.actions import STICK_AIM, StickSampler
from agentzero.policy.corpus import CACHE, CORPUS
from agentzero.policy.event_eval import AIM, calibrated_scales, load_sets
from agentzero.policy.event_train import EventData, model_inputs
from agentzero.policy.events import (
    HAZARD_SCALES,
    HAZARDS,
    PUSH_GRID,
    EventPolicy,
    load_event_policy,
)
from agentzero.policy.model import HISTORY
from agentzero.policy.objects import EVERY, group_kind
from agentzero.policy.spatial import SCREEN
from agentzero.policy.stillness import frame_reader

HORIZON = 30
"""Frames (1 s) within which a start counts, and the frames ``frozen_1s``
shows still."""

TURN_FRAMES = 15
"""Frames (0.5 s) over which the player's turn is read."""

TOWARD = 0.25
"""The share of the way to the target (along its direction) the player's
crosshair goes over :data:`TURN_FRAMES` frames for him to be turning toward
it."""

TARGETS = ("egg", "basket", "salmonid")
"""The targets (the golden eggs alone of the eggs; every Salmonid, lesser or
threat); 0 in a target array is none, ``k`` the ``k - 1``-th."""

MOTIONS = ("start", "stay", "moving")
"""What the player does at a moment (see the module docs)."""

TURNS = ("toward", "other", "-")
"""Where the player's crosshair goes (``-``: no target within
:data:`~agentzero.policy.event_eval.AIM`, or the turn unknown)."""

CONTEXTS = ("real", "frozen_1s", "frozen_all", "held")
"""What each policy is shown at a moment (see the module docs)."""

MOMENT_CONTEXT = 240
"""The window (frames) the moments are drawn for, or a probed policy's
longer one: every run of shorter policies (``--context 60``) probes the
same moments as the 8 s ones, its ``frozen_all`` its own whole window."""

HELD = ("state", "signals", "slot_group", "slot_box", "shares", "spatial")
"""The inputs ``held`` holds at frame ``t``'s (those stillness augmentation
freezes beside the tokens)."""


# ----------------------------------------------------------------- moments


def target_table(groups: list[str]) -> np.ndarray:
    """int64 ``[groups + 1]``: each group's target (1 + its index in
    :data:`TARGETS`, 0 none), the last for an empty slot."""

    def target(name: str) -> int:
        kind = group_kind(name)
        if name == "golden egg":
            return 1
        if kind == "basket":
            return 2
        return 3 if kind in ("lesser", "threat") else 0

    return np.array([target(n) for n in groups] + [0], np.int64)


def nearest_targets(features: dict, table: np.ndarray) -> tuple:
    """Per store frame, the target slot nearest the crosshair (the slots
    come nearest first): its target (int64 ``[K]``, 0 none) and its centre
    and distance (float32 ``[K, 3]``, half screens right and down of the
    crosshair, as :data:`~agentzero.policy.objects.SLOT_FEATURES`)."""
    group = features["slot_group"].astype(np.int64)
    box = features["slot_box"].astype(np.float32)
    kind = table[np.where(group >= 0, group, len(table) - 1)]
    first = np.argmax(kind > 0, 1)
    rows = np.arange(len(kind))
    return kind[rows, first], box[rows, first][:, [0, 1, 3]]


def sums(x: np.ndarray, a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """``x``'s sums over the frames ``[a, b)`` (each pair of ``a``, ``b``)."""
    c = np.concatenate([np.zeros((1, *x.shape[1:])), np.cumsum(x, 0)])
    return c[b] - c[a]


def candidates(
    data: EventData, groups: list[str], lead: int, context: int
) -> dict[str, np.ndarray]:
    """Every moment a policy can be read at (its window inside a track's
    range, the second after its target counted, the player at rest or
    moving from ``t`` to ``u - 1``), with its cell's parts and the player's
    readings (see :func:`moments`)."""
    table = target_table(groups)
    half = np.array([SCREEN[1] / 2, SCREEN[0] / 2])
    rest = stick_rest()
    rows: dict[str, list] = {}
    ahead = max(HORIZON, TURN_FRAMES)
    for k, t in enumerate(data.tracks):
        move = t.events.move.astype(np.int64)
        zr = t.events.zr.astype(np.int64)
        missing = (~t.count).astype(np.int64)
        target, box = nearest_targets(t.features, table)
        turns = turn(
            t.gyro.astype(np.float64),
            t.sticks.astype(np.float64),
            t.turn_coef.astype(np.float64),
        )
        unknown = (~np.isfinite(turns).all(-1)).astype(np.int64)
        turns = np.where(unknown[:, None] > 0, 0.0, turns)
        pushed = (t.sticks[:, :2].astype(np.float64) - rest) * move[:, None]
        for a, b in t.ranges:
            seen = np.arange(max(a, 0) + context - 1, b - lead - ahead + 1)
            if not len(seen):
                continue
            u = seen + lead
            end = u + HORIZON
            before, after = sums(move, seen, u), sums(move, u, end)
            motion = np.select(
                [(before == 0) & (after > 0), before == 0, before == lead],
                [0, 1, 2],
                -1,
            )
            ok = (sums(missing, seen, end) == 0) & (motion >= 0)
            store = seen // EVERY
            where = box[store, :2] * half
            aim = (target[store] > 0) & (box[store, 2] >= AIM[0])
            aim &= box[store, 2] <= AIM[1]
            known = sums(unknown, u, u + TURN_FRAMES) == 0
            mean_turn = sums(turns, u, u + TURN_FRAMES) / TURN_FRAMES
            mean_turn[~known] = np.nan
            # how far the crosshair goes along the target's direction
            unit = where / np.maximum(
                np.linalg.norm(where, axis=1, keepdims=True), 1e-6
            )
            along = -(mean_turn * TURN_FRAMES * unit).sum(-1)
            toward = along >= TOWARD * np.linalg.norm(where, axis=1)
            label = np.where(aim & known, np.where(toward, 0, 1), 2)
            zr_free = sums(zr, seen, u) == 0
            push = sums(pushed, u, end) / np.maximum(after, 1)[:, None]
            found = {
                "track": np.full(len(seen), k),
                "seen": seen,
                "motion": motion,
                "target": target[store],
                "turn_label": label,
                "start": motion == 0,
                "stop": (motion == 2) & (after < HORIZON),
                "zr_free": zr_free,
                "zr_start": zr_free & (sums(zr, u, end) > 0),
                "where": where,
                "aim": aim,
                "turn": mean_turn,
                "push": np.where((after > 0)[:, None], push, np.nan),
            }
            for key, value in found.items():
                rows.setdefault(key, []).append(value[ok])
    return {k: np.concatenate(v) for k, v in rows.items()}


def cells(found: dict) -> np.ndarray:
    """int64 ``[N]``: each moment's cell, ``motion * 100 + target * 10 +
    turn label`` (:data:`MOTIONS`, :data:`TARGETS` from 1, :data:`TURNS`)."""
    return found["motion"] * 100 + found["target"] * 10 + found["turn_label"]


def cell_name(cell: int) -> str:
    """A cell's name, ``start|egg|toward``."""
    motion, target, label = cell // 100, cell // 10 % 10, cell % 10
    names = ("none", *TARGETS)
    return f"{MOTIONS[motion]}|{names[target]}|{TURNS[label]}"


def moments(
    data: EventData,
    groups: list[str],
    lead: int,
    context: int,
    per_cell: int,
    seed: int = 0,
) -> dict[str, np.ndarray]:
    """At most ``per_cell`` moments of every cell (:func:`cells`) drawn at
    random, ordered by track and frame: per moment ``track``, ``seen``
    (frame ``t`` in its track), ``motion``, ``target``, ``turn_label``,
    ``weight`` (its cell's candidates over those drawn), and the player's
    own readings: ``start``, ``stop``, ``zr_free`` (ZR released from ``t``
    to ``u - 1``), ``zr_start``, ``where`` (float ``[2]``, the nearest
    target's centre in pixels right and down of the crosshair at 640 x
    360), ``aim`` (it lies within
    :data:`~agentzero.policy.event_eval.AIM`), ``turn`` (float ``[2]``, the
    camera's mean turn over the :data:`TURN_FRAMES` frames from ``u``, NaN
    unknown) and ``push`` (float ``[2]``, the mean push from rest over the
    :data:`HORIZON` frames from ``u`` where moving, NaN where never);
    ``population`` (int64 ``[cells]``) with ``cell_ids`` the candidates of
    each cell."""
    found = candidates(data, groups, lead, context)
    cell = cells(found)
    rng = np.random.default_rng(seed)
    chosen, weight = [], []
    ids, population = np.unique(cell, return_counts=True)
    for c, n in zip(ids, population):
        pool = np.flatnonzero(cell == c)
        pick = rng.choice(pool, min(per_cell, len(pool)), replace=False)
        chosen.append(pick)
        weight.append(np.full(len(pick), n / len(pick)))
    chosen, weight = np.concatenate(chosen), np.concatenate(weight)
    order = np.lexsort((found["seen"][chosen], found["track"][chosen]))
    out = {k: v[chosen][order] for k, v in found.items()}
    out["weight"] = weight[order]
    out["cell_ids"], out["population"] = ids, population
    return out


# ---------------------------------------------------------------- contexts


def fingerprint(model: EventPolicy) -> str:
    """A hash of the per-frame parts' weights (the IDM's frozen encoder and
    cell motion): policies alike in it make alike tokens."""
    h = hashlib.sha1()
    for part in (model.encoder, model.flow, model.cell_proj):
        if part is not None:
            for key, value in part.state_dict().items():
                h.update(key.encode())
                h.update(value.detach().cpu().float().numpy().tobytes())
    return h.hexdigest()


CHECKED = 32
"""Moments whose true frames' token is made again and checked against the
token cache's (:func:`still_tokens`)."""


@torch.no_grad()
def still_tokens(
    model: EventPolicy, data: EventData, m: dict, batch: int = 8
) -> tuple[torch.Tensor, np.ndarray]:
    """float16 ``[N, d_model]`` on the CPU: each moment's still token (the
    per-frame parts on ``HISTORY + 1`` copies of frame ``t``'s picture, made
    ``batch`` moments at a time), and for the first :data:`CHECKED` moments
    the cosine between the token the parts make of the true frames ``t -
    HISTORY .. t`` and the token cache's (a check that the pictures are the
    ones the cache was made of)."""
    device = next(model.parameters()).device
    height, width = model.config.height, model.config.width
    out = torch.zeros(len(m["seen"]), model.config.d_model, dtype=torch.float16)
    checks: list[float] = []
    for k in np.unique(m["track"]):
        rows = np.flatnonzero(m["track"] == k)
        read = frame_reader(data, data.tracks[k].name, height, width)
        for a in range(0, len(rows), batch):
            part = rows[a : a + batch]
            pictures = read(m["seen"][part]).to(device)
            clips = pictures[:, None].expand(-1, HISTORY + 1, -1, -1, -1)
            out[part] = model.tokens(clips.contiguous(), HISTORY)[:, -1].half().cpu()
        if len(checks) < CHECKED:  # the true frames' token against the cache's
            for i in rows[: CHECKED - len(checks)]:
                t = int(m["seen"][i])
                clip = read(np.arange(t - HISTORY, t + 1)).to(device)[None]
                made = model.tokens(clip, HISTORY)[0, -1].float()
                cached = data.tokens[int(data.offsets[k]) + t].float().to(device)
                if data.motion is not None:
                    motion = data.motion[int(data.offsets[k]) + t].to(device)
                    cached = model.input_tokens(cached, motion).float()
                cos = torch.nn.functional.cosine_similarity(made, cached, 0)
                checks.append(float(cos))
    return out, np.array(checks)


def context_inputs(
    model: EventPolicy, batch: dict, still: torch.Tensor, context: str
) -> tuple[torch.Tensor, dict]:
    """A batch's tokens and inputs (``[B, T, ...]``) as ``context`` shows them
    (:data:`CONTEXTS`; ``still`` ``[B, d_model]``, each window's still
    token)."""
    inputs = model_inputs(batch)
    tokens = model.input_tokens(batch["tokens"], batch.get("motion"))
    if context == "real":
        return tokens, inputs
    tokens = tokens.clone()
    n = HORIZON if context == "frozen_1s" else tokens.shape[1]
    tokens[:, -n:] = still[:, None].to(tokens.device, tokens.dtype)
    if context == "held":
        for name in HELD:
            if name in inputs:
                x = inputs[name]
                inputs[name] = x[:, -1:].expand_as(x).contiguous()
    return tokens, inputs


@torch.no_grad()
def context_heads(
    model: EventPolicy,
    data: EventData,
    m: dict,
    still: torch.Tensor,
    context: str,
    batch: int = 64,
) -> dict[str, np.ndarray]:
    """The heads at each moment's target in ``context``, teacher forced:
    ``hazards`` (float32 ``[N, 4]``, :data:`~agentzero.policy.events.HAZARDS`'
    sigmoids), ``direction`` (float32 ``[N, 32]``, softmax) and ``turn``
    (float32 ``[N, 2]``, the expected turn, pixels a frame)."""
    device = data.device
    c = model.config
    windows = np.stack([m["track"], m["seen"] - c.context + 1], 1)
    centers = torch.from_numpy(TURN.centers()).float().to(device)
    out = {"hazards": [], "direction": [], "turn": []}
    for a in range(0, len(windows), batch):
        rows = windows[a : a + batch]
        tokens, inputs = context_inputs(
            model, data.batch(rows, c.context, c.lead), still[a : a + batch], context
        )
        with torch.autocast(device.type, torch.bfloat16):
            states = model.event_states(tokens, inputs)[:, -1:]
            grid = inputs.get("spatial")
            logits = model.read(states, grid=None if grid is None else grid[:, -1:])
        out["hazards"].append(torch.sigmoid(logits["hazards"][:, 0].float()))
        out["direction"].append(torch.softmax(logits["direction"][:, 0].float(), -1))
        out["turn"].append(torch.softmax(logits["turn"][:, 0].float(), -1) @ centers)
    return {k: torch.cat(v).cpu().numpy() for k, v in out.items()}


# ---------------------------------------------------------------- readings


def within(hazard: np.ndarray, scale: float, frames: int = HORIZON) -> np.ndarray:
    """P(the state changes within ``frames`` frames) were ``hazard`` held:
    each frame drawn as play draws it, its odds times ``scale`` (the
    checkpoint's hazard scale; :class:`~agentzero.policy.events.EventDecoder`
    at temperature 1)."""
    h = np.clip(np.asarray(hazard, np.float64), 1e-6, 1 - 1e-6)
    drawn = expit(np.log(scale) + logit(h))
    return 1 - (1 - drawn) ** frames


def draw_cosines(direction: np.ndarray, push: np.ndarray) -> np.ndarray:
    """float ``[N]``: the expected cosine with ``push`` (``[N, 2]``, from rest)
    of the direction a push starting now takes, drawn from the direction
    head's probabilities (``[N, 32]``) as play draws it
    (:class:`~agentzero.policy.actions.StickSampler`): a sector at
    temperature :data:`~agentzero.policy.actions.STICK_AIM`, then the push
    mass's circular mean within the cone around it; NaN without a push."""
    sampler = StickSampler()
    pairs = direction @ PUSH_GRID.reshape(len(PUSH_GRID), -1)  # [N, pairs]
    mass = pairs @ np.eye(len(sampler.cones))[sampler.sector]  # [N, sectors]
    odds = np.where(mass > 0, np.maximum(mass, 1e-30) ** (1 / STICK_AIM), 0.0)
    odds /= odds.sum(1, keepdims=True)
    ways = np.stack([np.cos(sampler.angle), np.sin(sampler.angle)], 1)
    mean = (pairs[:, None] * sampler.cones[None]) @ ways  # [N, sectors, 2]
    mean /= np.maximum(np.linalg.norm(mean, axis=-1, keepdims=True), 1e-12)
    unit = push / np.maximum(np.linalg.norm(push, axis=1, keepdims=True), 1e-9)
    return (odds * (mean * unit[:, None]).sum(-1)).sum(1)


def policy_readings(heads: dict, m: dict, scales: dict) -> dict[str, np.ndarray]:
    """Per moment, from :func:`context_heads`: ``move``, ``stop`` and ``zr``
    (:func:`within`), ``cos`` (:func:`draw_cosines`) and ``turn``."""
    h = heads["hazards"].astype(np.float64)
    column = {name: k for k, name in enumerate(HAZARDS)}
    return {
        "move": within(h[:, column["move_on"]], scales["move_on"]),
        "stop": within(h[:, column["move_off"]], scales["move_off"]),
        "zr": within(h[:, column["zr_on"]], scales["zr_on"]),
        "cos": draw_cosines(heads["direction"].astype(np.float64), m["push"]),
        "turn": heads["turn"].astype(np.float64),
    }


def wmean(x: np.ndarray, w: np.ndarray, mask: np.ndarray) -> float:
    """The ``w``-weighted mean of ``x`` over ``mask`` (and finite ``x``)."""
    keep = mask & np.isfinite(x)
    return float((x[keep] * w[keep]).sum() / w[keep].sum()) if keep.any() else np.nan


def wpearson(x: np.ndarray, y: np.ndarray, w: np.ndarray, mask: np.ndarray) -> float:
    """The ``w``-weighted Pearson's r of ``x`` and ``y`` over ``mask``."""
    keep = mask & np.isfinite(x) & np.isfinite(y)
    if keep.sum() < 3:
        return np.nan
    p = w[keep] / w[keep].sum()
    dx, dy = x[keep] - p @ x[keep], y[keep] - p @ y[keep]
    vx, vy = p @ (dx * dx), p @ (dy * dy)
    return float(p @ (dx * dy) / np.sqrt(vx * vy)) if vx > 0 and vy > 0 else np.nan


def wauc(
    score: np.ndarray, label: np.ndarray, w: np.ndarray, mask: np.ndarray
) -> float:
    """The ``w``-weighted area under the ROC curve over ``mask``: the chance
    a positive scores above a negative (ties half)."""
    pos, neg = mask & label, mask & ~label
    if not pos.any() or not neg.any():
        return np.nan
    order = np.argsort(score[neg])
    s, wn = score[neg][order], w[neg][order]
    cum = np.r_[0.0, np.cumsum(wn)]
    lo = np.searchsorted(s, score[pos], "left")
    hi = np.searchsorted(s, score[pos], "right")
    below = cum[lo] + 0.5 * (cum[hi] - cum[lo])
    return float(w[pos] @ below / (w[pos].sum() * wn.sum()))


def groups_of(m: dict) -> dict[str, np.ndarray]:
    """The groups the readings are kept for, bool ``[N]`` each: ``still``
    (``start`` and ``stay``), each motion, ``still|<target>``, ``aim`` (a
    target within :data:`~agentzero.policy.event_eval.AIM`), ``aim|toward``
    and ``aim|other`` (where the player's crosshair goes), ``still|aim``,
    ``still|toward`` and ``still|other``, and ``still|aim|<target>`` (the
    turn toward each kind of target: toward a Salmonid it aims, a golden
    egg lies on the ground ahead, which one walks to)."""
    motion, target, label = m["motion"], m["target"], m["turn_label"]
    still = motion <= 1
    out = {"still": still}
    out |= {name: motion == k for k, name in enumerate(MOTIONS)}
    for k, name in enumerate(("none", *TARGETS)):
        out[f"still|{name}"] = still & (target == k)
    out |= {"aim": m["aim"], "aim|toward": label == 0, "aim|other": label == 1}
    out |= {
        "still|aim": still & m["aim"],
        "still|toward": still & (label == 0),
        "still|other": still & (label == 1),
    }
    for k, name in enumerate(TARGETS, 1):
        out[f"still|aim|{name}"] = still & m["aim"] & (target == k)
    return out


def group_readings(m: dict, mask: np.ndarray, policy: dict | None = None) -> dict:
    """The readings of one group (see the module docs): the player's
    (``policy`` None) or a policy's (:func:`policy_readings`)."""
    w = m["weight"]
    still = mask & (m["motion"] <= 1)
    known = mask & np.isfinite(m["turn"]).all(-1)
    norm = np.linalg.norm(m["where"], axis=1, keepdims=True)
    unit = m["where"] / np.maximum(norm, 1e-6)
    row: dict = {"n": int(mask.sum())}
    if policy is None:
        row["move"] = wmean(m["start"].astype(float), w, still)
        row["stop"] = wmean(m["stop"].astype(float), w, mask & (m["motion"] == 2))
        row["zr"] = wmean(m["zr_start"].astype(float), w, mask & m["zr_free"])
        pushed = mask & np.isfinite(m["push"]).all(-1)
        if pushed.any():  # a push always the group's mean way
            ways = m["push"][pushed]
            ways = ways / np.maximum(np.linalg.norm(ways, axis=1, keepdims=True), 1e-9)
            mean = w[pushed] @ ways
            cos = ways @ (mean / max(np.linalg.norm(mean), 1e-12))
            row["cos"] = float(w[pushed] @ cos / w[pushed].sum())
        turned = m["turn"]
    else:
        row["move"] = wmean(policy["move"], w, still)
        row["move_auc"] = wauc(policy["move"], m["start"], w, still)
        row["stop"] = wmean(policy["stop"], w, mask & (m["motion"] == 2))
        row["zr"] = wmean(policy["zr"], w, mask & m["zr_free"])
        row["zr_auc"] = wauc(policy["zr"], m["zr_start"], w, mask & m["zr_free"])
        row["cos"] = wmean(policy["cos"], w, mask)
        turned = policy["turn"]
        for axis, name in enumerate(("r_x", "r_y")):
            row[name] = wpearson(turned[:, axis], m["turn"][:, axis], w, known)
    along = -(turned * unit).sum(-1)
    aimed = known & m["aim"]
    row["toward"] = wmean(along, w, aimed)
    row["toward_share"] = wmean((along > 0).astype(float), w, aimed)
    row["size"] = wmean(np.linalg.norm(turned, axis=1), w, known)
    return row


def readings(m: dict, policy: dict | None = None) -> dict:
    """Every group's readings (:func:`groups_of`, :func:`group_readings`)."""
    return {g: group_readings(m, mask, policy) for g, mask in groups_of(m).items()}


# ------------------------------------------------------------------ report


def fmt(x: float, digits: int = 2) -> str:
    return "  -  " if x is None or not np.isfinite(x) else f"{x:.{digits}f}"


def table(result: dict, set_name: str) -> list[str]:
    """The set's two tables, a line per policy and context beside the
    player's, at rest (``still``): the movement and ZR (P within 1 s; at
    ``start`` and ``stay`` moments and by the nearest target; the
    direction's cosine at ``start``), then the turn (r per axis, its size,
    the turn toward the nearest Salmonid, egg and basket within
    :data:`~agentzero.policy.event_eval.AIM`, and where the player turned
    toward a target or not)."""
    rows = result[set_name]
    entries = [("player", rows["player"])]
    for model, contexts in rows.items():
        if not model.startswith("_") and model != "player":
            entries += [(f"{model} {c}", r) for c, r in contexts.items()]
    names = " ".join(f"{k[:5]:>5s}" for k in (*TARGETS, "none"))
    lines = [
        (
            f"{set_name}: at rest, P(a start within 1 s) (move; at start and stay "
            "moments, AUC between them, by the nearest target), P(ZR within 1 s), "
            "the direction's cosine at starts"
        ),
        (
            f"{'':30s} {'move':>5s} {'start':>5s} {'stay':>5s} {'AUC':>5s} {names} "
            f"{'zr':>5s} {'cos':>5s}"
        ),
    ]
    for name, r in entries:
        still = r["still"]
        kinds = " ".join(fmt(r[f"still|{k}"]["move"]) for k in (*TARGETS, "none"))
        lines.append(
            f"{name:30s} {fmt(still['move'])} {fmt(r['start']['move'])} "
            f"{fmt(r['stay']['move'])} {fmt(still.get('move_auc'))} {kinds} "
            f"{fmt(still['zr'])} {fmt(r['start'].get('cos'))}"
        )
    lines += [
        "",
        (
            f"{set_name}: at rest, the turn (r with the player's next 0.5 s, size "
            "and toward in px a frame, share turning toward; by the nearest "
            "target; where the player turned toward one and where not)"
        ),
        (
            f"{'':30s} {'r_x':>5s} {'r_y':>5s} {'size':>5s} {'salm':>5s} "
            f"{'share':>5s} {'egg':>5s} {'bskt':>5s} {'tow|T':>5s} {'shr|T':>5s} "
            f"{'tow|O':>5s}"
        ),
    ]
    for name, r in entries:
        still, salmonid = r["still"], r["still|aim|salmonid"]
        toward, other = r["still|toward"], r["still|other"]
        lines.append(
            f"{name:30s} {fmt(still.get('r_x'))} {fmt(still.get('r_y'))} "
            f"{fmt(still['size'])} {fmt(salmonid['toward'])} "
            f"{fmt(salmonid['toward_share'])} {fmt(r['still|aim|egg']['toward'])} "
            f"{fmt(r['still|aim|basket']['toward'])} {fmt(toward['toward'])} "
            f"{fmt(toward['toward_share'])} {fmt(other['toward'])}"
        )
    lines += [
        "",
        (
            f"{set_name}: while moving, P(a stop within 1 s), the direction's "
            "cosine, P(ZR within 1 s), the turn's r and size"
        ),
        (
            f"{'':30s} {'stop':>5s} {'cos':>5s} {'zr':>5s} {'r_x':>5s} "
            f"{'r_y':>5s} {'size':>5s}"
        ),
    ]
    for name, r in entries:
        moving = r["moving"]
        lines.append(
            f"{name:30s} {fmt(moving['stop'])} {fmt(moving.get('cos'))} "
            f"{fmt(moving['zr'])} {fmt(moving.get('r_x'))} {fmt(moving.get('r_y'))} "
            f"{fmt(moving['size'])}"
        )
    return lines


def kept_heads(path: Path, m: dict) -> dict[str, np.ndarray]:
    """The heads an earlier run kept in ``path`` (a set's ``.npz``), to keep
    beside this run's when its moments are these (``m``); none when they
    differ (another sample) or there is no file."""
    if not path.is_file():
        return {}
    kept = np.load(path)
    same = all(
        f"moment_{k}" in kept.files and np.array_equal(kept[f"moment_{k}"], m[k])
        for k in ("track", "seen", "weight")
    )
    if not same:
        print(f"{path}: other moments; the heads it kept are left out", flush=True)
        return {}
    return {k: kept[k] for k in kept.files if not k.startswith("moment_")}


def rescore(out: Path, set_name: str, result: dict) -> None:
    """A set's readings (``result[set_name]``) made again from the moments and
    heads a run kept in ``<out>/<set_name>.npz``, with the hazard scales it
    used (``_scales``)."""
    kept = np.load(out / f"{set_name}.npz")
    m = {k[len("moment_") :]: kept[k] for k in kept.files if k.startswith("moment_")}
    rows = result[set_name]
    rows["player"] = readings(m)
    heads: dict = {}
    for key in kept.files:
        if key.count(":") == 2:  # <policy>:<context>:<head>
            name, context, head = key.split(":")
            heads.setdefault(name, {}).setdefault(context, {})[head] = kept[key]
    for name, contexts in heads.items():
        scales = rows["_scales"][name]
        rows[name] = {
            c: readings(m, policy_readings(h, m, scales)) for c, h in contexts.items()
        }


def main() -> None:
    """Command line entry point."""
    parser = argparse.ArgumentParser(description="The standstill probe.")
    parser.add_argument("--events", type=Path, nargs="*", default=[])
    parser.add_argument("--features", type=Path, nargs="+")
    parser.add_argument("--cache", type=Path, nargs="+", default=[CACHE / "v4"])
    parser.add_argument(
        "--spatial",
        type=Path,
        nargs="+",
        help="the grid pack the sets carry (for the policies that read it)",
    )
    parser.add_argument("--splits", type=Path, default=Path("splits.json"))
    parser.add_argument("--corpus-dir", type=Path, default=CORPUS)
    parser.add_argument("--sets", nargs="+", default=["azu_test", "val"])
    parser.add_argument("--test-videos", nargs="*", default=["KD6OO2oZyxA"])
    parser.add_argument(
        "--val-videos",
        type=Path,
        help="azu_val's videos, which a checkpoint without fitted hazard "
        "scales is fitted on (event_eval's --calibrate azu_val)",
    )
    parser.add_argument("--per-cell", type=int, default=150)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument(
        "--rescore",
        action="store_true",
        help="read the readings again from the heads kept in <out>/<set>.npz",
    )
    args = parser.parse_args()
    if not args.rescore and not (args.events and args.features):
        parser.error("--events and --features are needed (or --rescore)")
    args.calibrate = "azu_val"
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    args.out.mkdir(parents=True, exist_ok=True)
    result_path = args.out / "out.json"
    result = json.loads(result_path.read_text()) if result_path.is_file() else {}
    if args.rescore:
        for set_name in args.sets:
            rescore(args.out, set_name, result)
            lines = table(result, set_name)
            print("\n".join(lines), flush=True)
            (args.out / f"{set_name}.txt").write_text("\n".join(lines) + "\n")
        result_path.write_text(json.dumps(result, indent=1) + "\n")
        return
    groups = json.loads((args.features[0] / "groups.json").read_text())["groups"]
    names = [g["name"] for g in groups]
    root = Path(read_splits(args.splits)["root"])
    jobs = {
        f"{j['id']}/job-{j['job']:02d}": j
        for j in read_segments(args.corpus_dir / "segments.jsonl")
    }
    configs = [load_event_policy(p, "cpu").config for p in args.events]
    if len({c.lead for c in configs}) != 1:
        raise SystemExit("the policies' leads differ; probe them apart")
    lead = configs[0].lead
    context = max(MOMENT_CONTEXT, *(c.context for c in configs))
    # the sets in host memory, each batch on the device (the grid read from
    # the pack's memory map), so that the probe holds little beside other runs
    sets = load_sets(args, args.sets, torch.device("cpu"))
    for data in sets.values():  # where each set's videos are
        data.root, data.corpus, data.jobs = root, args.corpus_dir, jobs
        data.device = device
    for set_name, data in sets.items():
        m = moments(data, names, lead, context, args.per_cell)
        print(
            f"{set_name}: {len(m['seen'])} moments of "
            f"{int(m['population'].sum())} in {len(m['cell_ids'])} cells: "
            + ", ".join(
                f"{cell_name(c)} {n}" for c, n in zip(m["cell_ids"], m["population"])
            ),
            flush=True,
        )
        rows = result.setdefault(set_name, {})
        rows["player"] = readings(m)
        rows["_cells"] = {
            cell_name(c): int(n) for c, n in zip(m["cell_ids"], m["population"])
        }
        arrays = kept_heads(args.out / f"{set_name}.npz", m)
        arrays |= {f"moment_{k}": v for k, v in m.items()}
        stills: dict[str, torch.Tensor] = {}
        for path in args.events:
            began = time.time()
            model = load_event_policy(path, device)
            name = path.parent.name + ("" if path.stem == "best" else f"@{path.stem}")
            if model.spatial_net is not None and data.spatial_rows is None:
                print(f"{set_name}: no grid for {name}; left out (--spatial)")
                continue
            scales = model.hazard_scales or HAZARD_SCALES
            if all(v == 1.0 for v in scales.values()):  # never fitted: on azu_val
                scales = calibrated_scales(args, path, model, device)
            key = fingerprint(model)
            if key not in stills:
                stills[key], check = still_tokens(model, data, m)
                rows["_token_check"] = {
                    "cosine_mean": float(check.mean()),
                    "cosine_min": float(check.min()),
                    "moments": len(check),
                }
                print(
                    f"{set_name}: still tokens of {len(m['seen'])} moments; the true "
                    f"frames' tokens remade at cosine {check.mean():.4f} "
                    f"(least {check.min():.4f}) with the cache's",
                    flush=True,
                )
            row = {}
            for context_name in CONTEXTS:
                heads = context_heads(model, data, m, stills[key], context_name)
                row[context_name] = readings(m, policy_readings(heads, m, scales))
                for k, v in heads.items():
                    arrays[f"{name}:{context_name}:{k}"] = v.astype(np.float16)
            rows[name] = row
            rows.setdefault("_scales", {})[name] = scales
            result_path.write_text(json.dumps(result, indent=1) + "\n")
            np.savez_compressed(args.out / f"{set_name}.npz", **arrays)
            r = row["frozen_all"]["still"]
            print(
                f"{set_name} {name} ({time.time() - began:.0f} s): P(start within 1 s) "
                "at rest real/frozen_1s/frozen_all/held "
                + "/".join(fmt(row[c]["still"]["move"]) for c in CONTEXTS)
                + f" (player {fmt(rows['player']['still']['move'])}); frozen_all "
                f"AUC {fmt(r['move_auc'])}, toward {fmt(row['frozen_all']['still|aim']['toward'])}",
                flush=True,
            )
        lines = table(result, set_name)
        print("\n".join(lines), flush=True)
        (args.out / f"{set_name}.txt").write_text("\n".join(lines) + "\n")
    print(f"done; {result_path}", flush=True)


if __name__ == "__main__":
    main()
