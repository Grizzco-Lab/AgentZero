"""Committed plans (ev13; the user, 10-11: planning lacks commitment, which
robotics hit too): choosing among a window policy's plans with the last
chosen one in mind, and blending them, as live play would run them, and the
scorer's rows of it.

A plan policy (``EventConfig.plans``) gives each window 8 plans of the next
60 frames (the left stick's vector and the camera's motion) and a score
each; live play took the best scored afresh every step
(:func:`~agentzero.policy.chunks.direct_probs`), so plans one frame apart
may waver between ways. Along a chain of windows one frame apart (a stretch
of a validation wave; live play's steps), each :class:`Mode`:

- **selects** a plan (``select``): ``argmax``, the best scored, as before;
  ``bid``, Bidirectional Decoding's backward coherence (Liu et al. 2024,
  arXiv 2408.17355): each plan's distance from the rest of the last
  committed chunk over their overlap, frame ``tau`` weighed ``rho ** tau``
  (normalised), plus ``lam`` times the plan's ``-log softmax(score)``
  (:func:`bid_costs`); ``fc``, with its forward contrast as well: the plan's
  mean distance from this policy's own plans (weighed by their scores'
  softmax) less that from a weaker checkpoint's (:func:`forward_contrast`);
  the least wins. Distances a frame are in the loss's units
  (:func:`step_distance`).
- **commits** it: the first ``delay`` frames, which run before the new plan
  takes over, stay the last committed chunk's; with ``mask``, real-time
  chunking's soft mask (Black, Galliker and Levine 2025, arXiv 2506.07339)
  blends the last chunk into the chosen plan over their overlap
  (:func:`soft_weights`), always after the selection picked one plan, never
  between two plans.
- **closed** (a policy with a prefix, ``EventConfig.prefix``): each window
  is given those ``delay`` frames of its last committed chunk as done, as
  live play gives them; open (``closed`` False): the window as training's at
  delay 0.

The committed chunk (its buttons, the chosen plan's stick and camera, the
stick pushed by the policy's own chance) is scored over its 60 frames
against the player's, as the scorer scores a chosen plan
(:class:`~agentzero.policy.chunk_eval.Tally`), and its distance from the
last committed chunk's rest (:func:`switch_distance`) is the switching
rate: its mean, and the share over :data:`SWITCH_FROM`; ``raw`` the same for
the chosen plan before the blend, ``index`` how often the chosen plan is
another than the one before.
"""

import math
import time
from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
import torch

from agentzero.policy.totals import (
    GROUP_WEIGHTS,
    PATH_UNITS,
    TOTAL_INDEX,
    path_distance,
    time_weights,
)

SWITCH_FROM = 1.0
"""A switch's distance (the loss's units: half the stick's path distance
plus the camera's, as the stop score weighs them) from which the plan counts
as changed (:func:`switch_distance`): about a camera 20 pixels off along the
whole overlap."""

FLUSH_STEPS = 32
"""Steps of chains whose committed chunks are tallied at once (a tally's
work is mostly its operations' own cost, not their size)."""

PROGRESS_STEPS = 100
"""Steps between :func:`run_chains`' progress lines."""


@dataclass(frozen=True)
class Mode:
    """A way to choose and commit plans along a chain (see the module docs)."""

    name: str
    select: str = "argmax"
    """``argmax``, ``bid`` or ``fc``."""
    rho: float = 0.95
    """The backward coherence's weight a frame further into the overlap."""
    lam: float = 1.0
    """The weight of a plan's ``-log softmax(score)`` beside it."""
    delay: int = 0
    """Frames of the last committed chunk that run before the new plan takes
    over (frozen; a closed loop's prefix)."""
    mask: bool = False
    """The soft mask's blend over the overlap."""
    horizon: int = 0
    """The soft mask's horizon (frames; 0: the chunk's)."""
    closed: bool = False
    """Each window given its ``delay`` frames of the last committed chunk."""
    fc_weight: float = 1.0
    """The forward contrast's weight (``fc``)."""
    blend: str = "all"
    """What the soft mask blends: ``all`` (the plan and the buttons' and
    push's chances, as real-time chunking blends a whole action) or
    ``plan`` (the stick and the camera alone; the chances are the new
    chunk's past its frozen frames: blending them moved holds' ends, and the
    buttons' totals were the worse for it on ev11-top)."""


def parse_mode(text: str) -> Mode:
    """A :class:`Mode` from ``NAME:SELECT[:KEY=VALUE...]`` (``chunk_eval
    --modes``), e.g. ``bid95:bid:rho=0.95:lam=1:mask=1:horizon=30``."""
    name, select, *rest = text.split(":")
    fields: dict = {"select": select}
    for item in rest:
        key, value = item.split("=", 1)
        if key in ("mask", "closed"):
            fields[key] = value.lower() in ("1", "true", "yes")
        elif key in ("delay", "horizon"):
            fields[key] = int(value)
        else:
            fields[key] = float(value)
    return Mode(name, **fields)


def study_modes(weak: bool = False, delay: int = 0) -> list[Mode]:
    """The commitment study's modes (``chunk_eval --modes study``): the best
    scored; Bidirectional Decoding over a grid of ``rho`` (a frame) and
    ``lam``; with real-time chunking's soft mask over 60, 30 and 15 frames
    at a middle setting; and with ``weak`` the forward contrast too; all
    with ``delay`` frames frozen."""
    tag = f"-d{delay}" if delay else ""
    modes = [Mode(f"argmax{tag}", delay=delay)]
    for rho in (0.8, 0.9, 0.97, 1.0):
        for lam in (0.1, 0.3, 1.0, 3.0):
            name = f"bid-r{rho:g}-l{lam:g}{tag}"
            modes.append(Mode(name, "bid", rho, lam, delay))
    for horizon in (60, 30, 15):
        modes.append(
            Mode(f"argmax-mask{horizon}{tag}", delay=delay, mask=True, horizon=horizon)
        )
        name = f"bid-r0.9-l1-mask{horizon}{tag}"
        modes.append(Mode(name, "bid", 0.9, 1.0, delay, True, horizon))
    if weak:
        for weight in (0.5, 1.0):
            modes.append(
                Mode(
                    f"fc-r0.9-l1-w{weight:g}{tag}",
                    "fc",
                    0.9,
                    1.0,
                    delay,
                    fc_weight=weight,
                )
            )
            modes.append(
                Mode(
                    f"fc-r0.9-l1-w{weight:g}-mask30{tag}",
                    "fc",
                    0.9,
                    1.0,
                    delay,
                    True,
                    30,
                    fc_weight=weight,
                )
            )
    return modes


def study2_modes(weak: bool = False, delay: int = 0) -> list[Mode]:
    """The commitment study's second pass (``chunk_eval --modes study2``),
    around the first's best (ev11-top: BID at ``rho`` 0.97 and ``lam`` 0.3):
    the best scored; BID at ``lam`` 0.2 to 0.5; the soft mask on the plan
    alone over 60, 30 and 15 frames, after the best scored plan and after
    BID's; and with ``weak`` the forward contrast at that setting."""
    tag = f"-d{delay}" if delay else ""
    modes = [Mode(f"argmax{tag}", delay=delay)]
    for rho, lam in ((0.97, 0.2), (0.97, 0.3), (0.97, 0.5), (0.9, 0.3), (1.0, 0.3)):
        modes.append(Mode(f"bid-r{rho:g}-l{lam:g}{tag}", "bid", rho, lam, delay))
    for horizon in (60, 30, 15):
        modes.append(
            Mode(
                f"argmax-pmask{horizon}{tag}",
                delay=delay,
                mask=True,
                horizon=horizon,
                blend="plan",
            )
        )
        modes.append(
            Mode(
                f"bid-r0.97-l0.3-pmask{horizon}{tag}",
                "bid",
                0.97,
                0.3,
                delay,
                True,
                horizon,
                blend="plan",
            )
        )
    if weak:
        modes.append(
            Mode(f"fc-r0.97-l0.3-w0.5{tag}", "fc", 0.97, 0.3, delay, fc_weight=0.5)
        )
    return modes


def step_distance(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """``[...]``: two plans' frames' (``[..., 4]``: the stick's vector, the
    camera's motion) distance in the loss's units: the stick's over its path
    unit times its group weight, the camera's likewise (a frame of a full
    push 0.17, a pixel of the camera 0.05)."""
    stick = (a[..., :2] - b[..., :2]).norm(dim=-1)
    camera = (a[..., 2:] - b[..., 2:]).norm(dim=-1)
    return stick * (GROUP_WEIGHTS["stick"] / PATH_UNITS["stick"]) + camera * (
        GROUP_WEIGHTS["camera"] / PATH_UNITS["camera"]
    )


def bid_costs(
    plans: torch.Tensor, previous: torch.Tensor, elapsed: int, rho: float
) -> torch.Tensor:
    """``[N, K]``: each plan's (``plans`` ``[N, K, H, 4]``) backward
    coherence with the last committed chunk (``previous`` ``[N, H, 4]``, made
    ``elapsed`` frames before): the mean over their overlap of
    :func:`step_distance` between plan frame ``tau`` and the chunk's frame
    ``tau + elapsed``, frame ``tau`` weighed ``rho ** tau``."""
    h = plans.shape[2]
    overlap = h - elapsed
    e = step_distance(plans[:, :, :overlap], previous[:, None, elapsed:])
    w = rho ** torch.arange(overlap, device=plans.device, dtype=torch.float32)
    return (e * (w / w.sum())).sum(-1)


def forward_contrast(
    plans: torch.Tensor,
    scores: torch.Tensor,
    weak_plans: torch.Tensor,
    weak_scores: torch.Tensor,
) -> torch.Tensor:
    """``[N, K]``: Bidirectional Decoding's forward contrast of each plan:
    its mean distance a frame (:func:`step_distance`) from this policy's
    plans, weighed by their scores' softmax, less that from a weaker
    policy's (``weak_plans`` and ``weak_scores``)."""

    def mean_distance(a, b, weights):  # a [N, K, H, 4], b [N, J, H, 4]
        d = step_distance(a[:, :, None], b[:, None]).mean(-1)  # [N, K, J]
        return (d * weights[:, None]).sum(-1)

    strong = torch.softmax(scores.float(), -1)
    weak = torch.softmax(weak_scores.float(), -1)
    return mean_distance(plans, plans, strong) - mean_distance(plans, weak_plans, weak)


def soft_weights(
    frames: int, elapsed: int, delay: int, horizon: int = 0, device=None
) -> torch.Tensor:
    """float ``[frames]``: real-time chunking's soft mask, the weight of the
    last committed chunk at each frame of the new one: 1 for the ``delay``
    frames that run before it takes over, then ``c_i (e^{c_i} - 1) / (e -
    1)`` with ``c_i = (H - s - i) / (H - s - d + 1)`` (``H`` the horizon, the
    chunk's by default; ``s`` the frames ``elapsed`` since the last one; ``d``
    the delay), 0 from ``H - s`` on, where the last chunk has nothing."""
    h = horizon or frames
    i = torch.arange(frames, dtype=torch.float32, device=device)
    c = (h - elapsed - i) / max(h - elapsed - delay + 1, 1)
    w = c * (torch.exp(c) - 1) / (math.e - 1)
    w = torch.where(i < h - elapsed, w, torch.zeros_like(w))
    w = torch.where(i < delay, torch.ones_like(w), w)
    return w.clamp(0, 1)


def chunk_of(outputs: dict, plan: torch.Tensor) -> dict[str, torch.Tensor]:
    """A window's chunk with one plan (long ``[N]``) from a plan policy's
    outputs (``[N, ...]`` each): ``move`` ``[N, H, 4]`` (the plan's stick
    vector and camera motion), ``buttons`` ``[N, H, 22]`` and ``pushed``
    ``[N, H]`` (the chances held and pushed)."""
    from agentzero.policy.events import split_direct

    parts = split_direct(outputs["direct"].float(), totals=True, plans=True)
    plans = outputs["plans"].float()
    return {
        "move": plans[torch.arange(len(plans), device=plans.device), plan],
        "buttons": torch.sigmoid(parts["buttons"]),
        "pushed": torch.sigmoid(parts["pushed"][..., 0]),
    }


def commit(
    new: dict,
    previous: dict | None,
    elapsed: int,
    delay: int,
    weights=None,
    blend: str = "all",
) -> dict:
    """The committed chunk: ``new`` (:func:`chunk_of`) with its first
    ``delay`` frames the last committed chunk's (``previous``, made
    ``elapsed`` frames before; None: nothing to keep), and with ``weights``
    (:func:`soft_weights`) the last chunk blended in over the overlap: every
    part, or with ``blend`` ``plan`` the plan's (``move``) alone
    (:attr:`Mode.blend`)."""
    if previous is None or (delay == 0 and weights is None):
        return new
    h = new["move"].shape[1]
    overlap = h - elapsed
    frozen = (torch.arange(h, device=new["move"].device) < delay).float()
    out = {}
    for k, x in new.items():
        w = frozen if weights is None or (blend == "plan" and k != "move") else weights
        w = w[:overlap]
        old = previous[k][:, elapsed:]
        shape = (1, overlap) + (1,) * (x.dim() - 2)
        mixed = w.view(shape) * old + (1 - w.view(shape)) * x[:, :overlap]
        out[k] = torch.cat([mixed, x[:, overlap:]], 1)
    return out


def switch_distance(chunk: dict, previous: dict, elapsed: int) -> torch.Tensor:
    """``[N]``: how far a chunk (``move`` ``[N, H, 4]``) strays from the rest
    of the last committed one (made ``elapsed`` frames before) over their
    overlap: their paths' distance from the overlap's start (Huber's places
    a frame, :func:`~agentzero.policy.totals.path_distance`), half the
    stick's plus the camera's, as the stop score weighs them."""
    h = chunk["move"].shape[1]
    overlap = h - elapsed
    a, b = chunk["move"][:, :overlap], previous["move"][:, elapsed:]
    w = time_weights(overlap, "forward", a.device)
    stick = path_distance(a[..., :2], b[..., :2], PATH_UNITS["stick"], w, False)
    camera = path_distance(a[..., 2:], b[..., 2:], PATH_UNITS["camera"], w, False)
    return GROUP_WEIGHTS["stick"] * stick + GROUP_WEIGHTS["camera"] * camera


def chunk_keys(chunk: dict) -> dict:
    """A committed chunk's raw keys a frame as the scorer reads a plan
    (:func:`~agentzero.policy.chunk_eval.plan_keys`): the buttons' chances,
    the stick pushed with its chance along the plan's vector, the plan's
    camera."""
    from agentzero.idm.actions import STICK, STICK_RANGE, stick_rest
    from agentzero.policy.chunk_eval import one_hot

    v = chunk["move"][..., :2]
    pushed = chunk["pushed"]
    rest = torch.as_tensor(stick_rest(), dtype=torch.float32, device=v.device)
    raw = torch.where(
        (pushed > 0.5)[..., None], rest + v.clamp(-1, 1) * STICK_RANGE, rest
    )
    return {
        "buttons": chunk["buttons"],
        "sticks": one_hot(STICK.encode(raw), len(STICK.centers())),
        "camera": chunk["move"][..., 2:],
        "rest": 1 - pushed,
        "vector": v,
    }


def chunk_prefix(chunk: dict, elapsed: int, delay: int, size: int) -> torch.Tensor:
    """``[N, size, PREFIX_WIDTH]``: the frames of a committed chunk (made
    ``elapsed`` frames before) that run before the next plan takes over, its
    frames ``elapsed`` to ``elapsed + delay - 1``, as a prefix reads them:
    the running totals' buttons held where more likely than not, the stick's
    vector where pushed, the camera's motion
    (:func:`~agentzero.policy.events.prefix_features`), zero after."""
    from agentzero.policy.events import prefix_features

    take = slice(elapsed, elapsed + size)
    held = chunk["buttons"][:, take][..., TOTAL_INDEX] > 0.5
    pushed = (chunk["pushed"][:, take] > 0.5)[..., None]
    stick = chunk["move"][:, take, :2] * pushed
    features = prefix_features(held, stick, chunk["move"][:, take, 2:])
    keep = torch.arange(size, device=features.device) < delay
    return features * keep.to(features.dtype)[None, :, None]


def select(
    mode: Mode,
    outputs: dict,
    previous: dict | None,
    elapsed: int,
    weak: dict | None = None,
) -> torch.Tensor:
    """long ``[N]``: each window's plan by ``mode`` (see the module docs);
    without a last committed chunk (``previous`` None), the best scored."""
    scores = outputs["scores"].float()
    if mode.select == "argmax" or previous is None:
        return scores.argmax(-1)
    cost = mode.lam * -torch.log_softmax(scores, -1)
    cost = cost + bid_costs(
        outputs["plans"].float(), previous["move"], elapsed, mode.rho
    )
    if mode.select == "fc":
        if weak is None:
            raise ValueError("a forward contrast needs a weaker policy's plans")
        cost = cost + mode.fc_weight * forward_contrast(
            outputs["plans"].float(), scores, weak["plans"].float(), weak["scores"]
        )
    return cost.argmin(-1)


class Committer:
    """A plan policy's committed plans live (``agentzero-play``): each
    step's plan chosen by :attr:`mode` (:func:`select`) and committed into
    the last committed chunk (made ``elapsed`` frames before, by the frame
    numbers given; its first ``delay`` frames frozen, the soft mask), the
    outputs handed on with the committed chunk as their only plan (its
    buttons' and push's chances in ``direct``), so that play decodes and
    fills from it as from any plan policy's best scored plan; and, for a
    policy with a prefix, the frames of it that run before the next plan
    takes over (:meth:`given`)."""

    def __init__(self, mode: Mode | None = None):
        self.mode = mode or Mode("argmax")
        self.previous: dict | None = None  # the last committed chunk, [1, H, ...]
        self.made_at: int | None = None  # the number of the frame it was made at
        self.chosen: int | None = None  # the plan it chose

    def elapsed(self, index: int | None) -> int:
        """Frames since the last committed chunk was made (1 when unknown)."""
        if index is None or self.made_at is None:
            return 1
        return max(1, index - self.made_at)

    def given(self, index: int | None, config, device) -> dict:
        """A prefix policy's ``prefix`` and ``delay`` for the next window
        (:meth:`~agentzero.policy.events.EventPolicy.window_read`): the last
        committed chunk's frames that run before the new plan takes over;
        nothing for another policy or before a first chunk."""
        size, frames = getattr(config, "prefix", 0), config.direct
        elapsed = self.elapsed(index)
        if (
            not size
            or self.previous is None
            or not self.mode.delay
            or elapsed >= frames
        ):
            return {}
        delay = min(self.mode.delay, frames - elapsed, size)
        prefix = chunk_prefix(self.previous, elapsed, delay, size)
        if prefix.shape[1] < size:  # past the chunk's end: nothing
            pad = prefix.new_zeros(1, size - prefix.shape[1], prefix.shape[2])
            prefix = torch.cat([prefix, pad], 1)
        return {"prefix": prefix, "delay": torch.tensor([delay], device=device)}

    def __call__(self, outputs: dict, index: int | None = None) -> dict:
        """A plan policy's outputs ``[1, ...]`` with the committed chunk in
        place of its plans (see the class docs)."""
        mode = self.mode
        elapsed = self.elapsed(index)
        outputs = {k: v.float() for k, v in outputs.items()}
        frames = outputs["plans"].shape[2]
        if self.previous is not None and elapsed >= frames:
            self.previous = None  # nothing of it is left to commit to
        plan = select(mode, outputs, self.previous, elapsed)
        chunk = chunk_of(outputs, plan)
        if self.previous is not None:
            weights = None
            if mode.mask:
                weights = soft_weights(
                    frames, elapsed, mode.delay, mode.horizon, chunk["move"].device
                )
            chunk = commit(
                chunk, self.previous, elapsed, mode.delay, weights, mode.blend
            )
        self.previous, self.chosen = chunk, int(plan[0])
        if index is not None:
            self.made_at = index
        direct = outputs["direct"].clone()
        width = direct.shape[-1]
        direct[..., : width - 1] = torch.logit(chunk["buttons"].clamp(1e-6, 1 - 1e-6))
        direct[..., width - 1] = torch.logit(chunk["pushed"].clamp(1e-6, 1 - 1e-6))
        return outputs | {
            "direct": direct,
            "plans": chunk["move"][:, None],
            "scores": direct.new_zeros(1, 1),
        }


def chains_of(targets: np.ndarray) -> np.ndarray:
    """int64 ``[C, 3]``: the runs of consecutive targets (``[N, 2]`` rows of
    track and target frame, in order) as chains: track, first target,
    length."""
    if not len(targets):
        return np.zeros((0, 3), np.int64)
    breaks = np.flatnonzero(
        (np.diff(targets[:, 0]) != 0) | (np.diff(targets[:, 1]) != 1)
    )
    starts = np.r_[0, breaks + 1]
    stops = np.r_[breaks + 1, len(targets)]
    return np.stack([targets[starts, 0], targets[starts, 1], stops - starts], 1)


class ChainTallies:
    """A mode's measures over chains, added a run of chains at a time
    (:func:`run_chains`; a reader policy's tracks a group at a time): a
    ``Tally`` and the switching rate's sums for each group of rows."""

    def __init__(self, frames: int):
        self.frames = frames
        self.sums: dict[str, dict[str, float]] = {}
        self.tallies: dict = {}

    def results(self) -> dict[str, dict]:
        """Each group's measures (``Tally``'s and the switching rates)."""
        out = {}
        for name, tally in self.tallies.items():
            row = tally.result()
            got = self.sums.get(name, {})
            n = max(got.get("count", 0.0), 1.0)
            row |= {
                "switch_mean": got.get("switch_sum", 0.0) / n,
                "switch_share": got.get("switch_over", 0.0) / n,
                "switch_raw_mean": got.get("raw_sum", 0.0) / n,
                "switch_raw_share": got.get("raw_over", 0.0) / n,
                "switch_index": got.get("index_sum", 0.0) / n,
                "switch_steps": got.get("count", 0.0),
            }
            out[name] = row
        return out


class ChainRun:
    """One mode's chains' committed chunks (see the module docs), step by
    step: :meth:`step` takes each active chain's outputs and gives what it
    commits, tallying it against the truth (``into``'s ``Tally`` of each
    group of chains: the whole set and each source) and its switching
    rate."""

    def __init__(
        self, mode: Mode, chains: int, frames: int, groups: dict, into: ChainTallies
    ):
        self.mode = mode
        self.frames = frames
        self.previous: dict | None = None  # [chains, H, ...] the last committed
        self.seen = torch.zeros(chains, dtype=torch.bool)
        self.index: torch.Tensor | None = None  # the plan chosen last
        self.groups = groups  # name -> bool [chains] (None: every chain)
        self.pending: list[tuple] = []
        self.device = None
        self.sums = into.sums
        self.tallies = into.tallies

    def prefix(self, active: int, size: int) -> tuple[torch.Tensor, torch.Tensor]:
        """The closed loop's prefix of the first ``active`` chains and their
        delays (none before a chain's first committed chunk)."""
        delay = torch.where(self.seen[:active], self.mode.delay, 0)
        if self.previous is None:
            raise ValueError("no chunk committed yet")
        part = {k: v[:active] for k, v in self.previous.items()}
        features = chunk_prefix(part, 1, self.mode.delay, size)
        device = features.device
        keep = self.seen[:active].to(device)[:, None, None]
        return features * keep.to(features.dtype), delay.to(device)

    def step(self, outputs: dict, truth: dict, active: int, weak=None) -> None:
        """One step of the first ``active`` chains (one frame on from the
        last): ``outputs`` and ``truth`` ``[active, ...]``."""
        mode = self.mode
        device = outputs["scores"].device
        seen = self.seen[:active].to(device)
        previous = None
        if self.previous is not None:
            previous = {k: v[:active] for k, v in self.previous.items()}
        plan = select(mode, outputs, previous, 1, weak)
        if previous is not None and mode.select != "argmax":  # first steps: argmax
            plan = torch.where(seen, plan, outputs["scores"].float().argmax(-1))
        new = chunk_of(outputs, plan)
        chunk = new
        if previous is not None:
            weights = None
            if mode.mask:
                weights = soft_weights(self.frames, 1, mode.delay, mode.horizon, device)
            kept = commit(new, previous, 1, mode.delay, weights, mode.blend)
            chunk = {k: torch.where(_rows(seen, v), kept[k], v) for k, v in new.items()}
            switch = switch_distance(chunk, previous, 1)
            raw = switch_distance(new, previous, 1)
            changed = (plan != self.index[:active].to(device)).float()
            self.pending.append(("switch", seen, switch, raw, changed))
        # kept on the host until the flush (the truth already is), keys made then
        self.device = device
        host = {k: v.cpu() for k, v in chunk.items()}
        self.pending.append(("keys", active, host, truth))
        if self.previous is None:  # the chains' places, the first step's size
            self.previous = {
                k: v.new_zeros(len(self.seen), *v.shape[1:]) for k, v in chunk.items()
            }
            self.index = torch.zeros(len(self.seen), dtype=torch.long, device=device)
        for k, v in chunk.items():
            self.previous[k][:active] = v
        self.index[:active] = plan
        self.seen[:active] = True
        if len(self.pending) >= 2 * FLUSH_STEPS:
            self.flush()

    def flush(self) -> None:
        """Tally the steps kept so far."""
        from agentzero.policy.chunk_eval import Tally

        keys = [p for p in self.pending if p[0] == "keys"]
        switches = [p for p in self.pending if p[0] == "switch"]
        self.pending = []
        if keys:
            device = self.device
            rows = torch.cat([torch.arange(p[1]) for p in keys])
            chunks = {
                k: torch.cat([p[2][k] for p in keys]).to(device) for k in keys[0][2]
            }
            pred = chunk_keys(chunks)
            truth = {
                k: torch.cat([p[3][k] for p in keys]).to(device) for k in keys[0][3]
            }
            for name, member in self.groups.items():
                pick = None if member is None else member[rows]
                if pick is not None and not bool(pick.any()):
                    continue
                tally = self.tallies.setdefault(name, Tally(self.frames))
                if pick is None:
                    tally.add(pred, truth)
                else:
                    pick = pick.to(truth["buttons"].device)
                    tally.add(
                        {k: v[pick] for k, v in pred.items()},
                        {k: v[pick] for k, v in truth.items()},
                    )
        for _, seen, switch, raw, changed in switches:
            for name, member in self.groups.items():
                keep = seen
                if member is not None:
                    keep = seen & member[: len(seen)].to(seen.device)
                if not bool(keep.any()):
                    continue
                got = self.sums.setdefault(name, {})
                for key, x in (("switch", switch), ("raw", raw), ("index", changed)):
                    x = x[keep].float()
                    got[f"{key}_sum"] = got.get(f"{key}_sum", 0.0) + float(x.sum())
                    if key != "index":
                        over = float((x > SWITCH_FROM).sum())
                        got[f"{key}_over"] = got.get(f"{key}_over", 0.0) + over
                got["count"] = got.get("count", 0.0) + float(keep.sum())


def on_host(tensors: dict) -> dict:
    """A dict of tensors on the host, float32 where floating."""
    return {
        k: (v.float() if v.is_floating_point() else v).cpu() for k, v in tensors.items()
    }


def _rows(seen: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
    """``seen`` (bool ``[N]``) shaped to broadcast over ``x`` ``[N, ...]``."""
    return seen.view(-1, *([1] * (x.dim() - 1)))


def run_chains(
    chains: np.ndarray,
    modes: list[Mode],
    forward: Callable,
    truth_of: Callable,
    frames: int,
    groups: dict | None = None,
    weak_forward: Callable | None = None,
    prefix_size: int = 0,
    into: dict | None = None,
) -> dict[str, dict]:
    """Every mode's measures along ``chains`` (:func:`chains_of`), all of them
    a step at a time (the longest first, so that the chains still under way
    are the first ``active``): ``forward(tracks, targets, prefix, delay)``
    gives a window policy's outputs of those targets (the prefix and delay
    None: open), ``truth_of(tracks, targets)`` the player's chunks
    (:func:`~agentzero.policy.chunk_eval.truth_chunk`'s), ``weak_forward`` a
    weaker policy's outputs (``fc`` modes). ``groups``: name -> bool
    ``[chains]`` (None: all) of the chains each group of rows tallies; the
    results ``"<mode>"`` and ``"<mode>|<group>"`` for the others. ``into``:
    each mode's :class:`ChainTallies` by name, added to (the results are all
    of theirs so far)."""
    into = {} if into is None else into
    order = np.argsort(-chains[:, 2], kind="stable")
    chains = chains[order]
    groups = {"all": None} | {
        k: torch.from_numpy(np.asarray(v)[order]) for k, v in (groups or {}).items()
    }
    runs = [
        ChainRun(
            m,
            len(chains),
            frames,
            groups,
            into.setdefault(m.name, ChainTallies(frames)),
        )
        for m in modes
    ]
    open_needed = any(not (m.closed and m.delay) for m in modes)
    weak_needed = any(m.select == "fc" for m in modes)
    steps = int(chains[:, 2].max()) if len(chains) else 0
    began = time.time()
    for t in range(steps):
        if t and t % PROGRESS_STEPS == 0:
            took = time.time() - began
            print(
                f"    chains: step {t} of {steps} ({int((chains[:, 2] > t).sum())} of "
                f"{len(chains)} under way), {took:.0f} s, about "
                f"{took / t * (steps - t):.0f} s left",
                flush=True,
            )
        active = int((chains[:, 2] > t).sum())
        tracks = chains[:active, 0]
        targets = chains[:active, 1] + t
        # the forwards on the policy's device, all the rest on the host: a step's
        # thousands of small operations wait for their turn on a shared GPU
        truth = on_host(truth_of(tracks, targets))
        shared = on_host(forward(tracks, targets, None, None)) if open_needed else None
        weak = (
            on_host(weak_forward(tracks, targets, None, None)) if weak_needed else None
        )
        for run in runs:
            outputs = shared
            if run.mode.closed and run.mode.delay:
                prefix = delay = None
                if run.previous is not None:
                    prefix, delay = run.prefix(active, prefix_size)
                outputs = on_host(forward(tracks, targets, prefix, delay))
            run.step(outputs, truth, active, weak)
    out = {}
    for run in runs:
        run.flush()
    for name, tallies in into.items():
        for group, row in tallies.results().items():
            out[name if group == "all" else f"{name}|{group}"] = row
    return out
