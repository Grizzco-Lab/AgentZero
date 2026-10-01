"""Per-frame targets of the state encoder, derived from a store entry's
signals (:mod:`agentzero.state.store`).

Every target is a float array over the entry's frames, NaN where it is
not known (the loss and the metrics leave those frames out):

**What is on screen now** (the state heads)

- ``timer``: the wave's seconds left over 100, from the wave table's
  physics (the countdown runs 100 to 0; NaN outside waves);
- ``eggs``: golden eggs delivered over the quota (the cleaned counter;
  above 1 once the quota is met);
- ``alive``: players standing, 0 to 4;
- ``wave``: the wave number 1 to 5 (the extra wave as 4 after a 3-wave
  job: the number the HUD shows), NaN between waves;
- ``egg_in_hand``: the recorder carries a golden egg (their icon's badge;
  NaN while the icons are not read or the own icon is unknown);
- ``near_basket``: the deliver prompt shows;
- ``own_down``: the recorder is down (their icon crossed out);
- ``ink_level``: the ink tank's level 0..1 from the experiment agent's
  reader (:data:`INK`, the player's sessions only), with
  ``ink_level_weight``: :data:`GAUGE_WEIGHT` at a frame the squid-form
  gauge was read on, :data:`MODEL_WEIGHT` where its input-only counter
  estimated it (off by about 0.2 when the gauge comes back), 0 without.

**What happens next** (the predictive heads, each 1 when the event starts
within the horizon, in store frames at 10 Hz)

- ``pickup_2s``: ``egg_in_hand`` goes on within 2 s (:data:`PICKUP_H`);
- ``delivery_5s``: the team's count rises within 5 s (:data:`DELIVERY_H`);
- ``death_3s``: ``own_down`` goes on within 3 s (:data:`DEATH_H`);
- ``crew_down_3s``: one of the crew goes down within 3 s (the HUD's
  players standing fall, :func:`crew_drops`; the recorder among them):
  danger near the player or the team.

The own icon (:func:`own_icon_of`) comes from the player's throws: the
controller's A presses for a session, the IDM's labels for a corpus job
(:data:`LABELS`), through :func:`agentzero.state.signals.own_icon`.
"""

import json
from pathlib import Path

import numpy as np

from agentzero.data.controller import BUTTON_NAMES
from agentzero.data.session import load_session
from agentzero.policy.corpus import CORPUS
from agentzero.state import signals
from agentzero.state.store import EVERY, FPS

INK = Path(__file__).resolve().parents[3] / "runs" / "scores" / "ink"
"""The ink level per video frame of the player's sessions
(``<session>.jsonl``: ``frame``, ``ink`` 0..1, ``source`` gauge or model;
its README says how far to trust it)."""

GAUGE_WEIGHT = 1.0
MODEL_WEIGHT = 0.3

LABELS = CORPUS / "labels" / "v4"
"""The IDM's labels of the corpus (``<video id>/job-NN.pred.jsonl``), for
the top players' throws."""

PICKUP_H = 2 * FPS
DELIVERY_H = 5 * FPS
DEATH_H = 3 * FPS

CONFIRM = 5
"""A down icon counts once it is down in at least this many of the next
:data:`CONFIRM_WINDOW` samples (the icons flicker as the HUD flashes)."""

CONFIRM_WINDOW = 10

STATE_KEYS = (
    "timer",
    "eggs",
    "alive",
    "wave",
    "egg_in_hand",
    "near_basket",
    "own_down",
    "ink_level",
)
WEIGHT_KEYS = ("ink_level_weight",)
EVENT_KEYS = ("pickup_2s", "delivery_5s", "death_3s", "crew_down_3s")
BINARY_KEYS = ("egg_in_hand", "near_basket", "own_down", *EVENT_KEYS)

A = BUTTON_NAMES.index("a")


DELIVERED_WITHIN = 15
"""Store frames (1.5 s) within which the team's count must rise after an A
press for the press to count as a throw: the IDM's A labels start more
presses than the player makes, and only a delivered egg tells the own
badge apart."""


def delivered_throws(throws: np.ndarray, delivered: np.ndarray) -> np.ndarray:
    """The throws (store frames) that a rise of the cleaned count follows
    within :data:`DELIVERED_WITHIN` frames."""
    rises = np.flatnonzero(
        np.concatenate(
            [[False], (delivered[1:] > delivered[:-1]) & (delivered[:-1] >= 0)]
        )
    )
    keep = [
        t
        for t in throws
        if len(rises) and np.any((rises > t) & (rises <= t + DELIVERED_WITHIN))
    ]
    return np.array(keep, int)


def throw_frames(store: Path, entry: Path, meta: dict) -> np.ndarray | None:
    """Store frames where the recorder's deliveries start: the first A
    press of a burst that a rise of the team's count follows
    (:func:`delivered_throws`); None without the input (a corpus job the
    IDM has not labelled)."""
    if meta.get("kind") == "session":
        session = load_session(Path(meta["video"]).parent)
        segment = next(s for s in session.segments if s.video.name == meta["segment"])
        pressed = np.asarray(segment.actions.buttons[:, A], bool)
    else:
        name = entry.relative_to(store)
        path = LABELS / name.parent / f"{name.name}.pred.jsonl"
        if not path.is_file():
            return None
        pressed = np.array(
            [
                "a" in json.loads(line)["buttons"]
                for line in path.read_text().splitlines()
            ],
            bool,
        )
    delivered = np.load(entry / "signals.npz")["delivered"]
    return delivered_throws(signals.throws_of(pressed) // EVERY, delivered)


def own_icon_of(
    store: Path, entry: Path, meta: dict
) -> tuple[int | None, np.ndarray, int]:
    """The recorder's icon in an entry, the drop rate per icon and the
    throws used (:func:`agentzero.state.signals.own_icon`)."""
    throws = throw_frames(store, entry, meta)
    if throws is None:
        return None, np.zeros(4, np.float32), 0
    badge = np.load(entry / "signals.npz")["badge"].astype(np.float32)
    own, drop = signals.own_icon(badge, throws)
    return own, drop, len(throws)


def ink_level(
    session: str, frames: int, ink_dir: Path = INK
) -> tuple[np.ndarray, np.ndarray]:
    """float32 ``[frames]`` ink level per store frame and its weight (NaN
    and 0 where the session's file has no line for the frame)."""
    level = np.full(frames, np.nan, np.float32)
    weight = np.zeros(frames, np.float32)
    path = ink_dir / f"{session}.jsonl"
    if not path.is_file():
        return level, weight
    for line in path.read_text().splitlines():
        row = json.loads(line)
        frame = row["frame"]
        if frame % EVERY:
            continue
        k = frame // EVERY
        if k >= frames:
            break
        level[k] = row["ink"]
        weight[k] = GAUGE_WEIGHT if row.get("source") == "gauge" else MODEL_WEIGHT
    return level, weight


def confirmed_down(state: np.ndarray) -> np.ndarray:
    """bool ``[K]``: down (0) and down in :data:`CONFIRM` of the next
    :data:`CONFIRM_WINDOW` samples, from icon states (-1 not read)."""
    down = (state == 0).astype(np.int32)
    cum = np.concatenate([[0], np.cumsum(down)])
    k = np.arange(len(state))
    ahead = cum[np.minimum(k + CONFIRM_WINDOW, len(state))] - cum[k]
    return (state == 0) & (ahead >= CONFIRM)


def crew_drops(alive: np.ndarray) -> np.ndarray:
    """bool ``[K]``: where the players standing (float, NaN unread) fall
    below the last count read before, and stay below it in
    :data:`CONFIRM` of the next :data:`CONFIRM_WINDOW` readings (the HUD
    flickers)."""
    known = ~np.isnan(alive)
    if not known.any():
        return np.zeros(len(alive), bool)
    index = np.where(known, np.arange(len(alive)), 0)
    np.maximum.accumulate(index, out=index)
    filled = np.where(np.arange(len(alive)) >= np.argmax(known), alive[index], np.nan)
    before = np.concatenate([[np.nan], filled[:-1]])
    out = np.zeros(len(alive), bool)
    for k in np.flatnonzero(known & (alive < before)):
        ahead = alive[k : k + CONFIRM_WINDOW]
        ahead = ahead[~np.isnan(ahead)]
        out[k] = (ahead < before[k]).sum() >= CONFIRM
    return out


def within(event: np.ndarray, horizon: int) -> np.ndarray:
    """float ``[K]``: 1 where an event (bool per frame) falls in the next
    ``horizon`` frames, NaN where the horizon runs past the end."""
    cum = np.concatenate([[0], np.cumsum(event.astype(np.int32))])
    k = np.arange(len(event))
    soon = (cum[np.minimum(k + horizon + 1, len(event))] - cum[k + 1]) > 0
    out = soon.astype(np.float32)
    out[len(event) - horizon :] = np.nan
    return out


def onsets(flag: np.ndarray) -> np.ndarray:
    """bool ``[K]``: where a float flag (1, 0 or NaN) turns 1 after a 0."""
    on = flag == 1
    before = np.concatenate([[False], flag[:-1] == 0])
    return on & before


def entry_targets(
    entry: Path, own: int | None, ink_dir: Path = INK
) -> dict[str, np.ndarray]:
    """Every target of an entry (see the module), float32 ``[K]`` each."""
    sig = np.load(entry / "signals.npz")
    meta = json.loads((entry / "meta.json").read_text())
    t = sig["t_s"].astype(np.float64)
    k = len(t)
    nan = np.full(k, np.nan, np.float32)
    timer, wave = nan.copy(), nan.copy()
    for w in meta.get("waves", []):
        inside = (t >= w["start_s"]) & (t <= w["end_s"])
        timer[inside] = np.clip(100 - (t[inside] - w["start_s"]), 0, 100) / 100
        wave[inside] = w["wave"]
    delivered, quota = (
        sig["delivered"].astype(np.float32),
        sig["quota"].astype(np.float32),
    )
    eggs = np.where(
        (delivered >= 0) & (quota > 0), delivered / np.maximum(quota, 1), np.nan
    ).astype(np.float32)
    alive = np.where(sig["alive"] >= 0, sig["alive"], np.nan).astype(np.float32)
    seen = sig["hud_seen"]
    icon = sig["icon"]
    if own is None:
        egg_in_hand, own_down = nan.copy(), nan.copy()
    else:
        read = seen & (icon[:, own] >= 0)
        egg_in_hand = np.where(
            read, sig["badge"][:, own].astype(np.float32) > signals.BADGE_ON, np.nan
        ).astype(np.float32)
        state = np.where(seen, icon[:, own], -1)
        own_down = np.where(read, confirmed_down(state), np.nan).astype(np.float32)
    near_basket = (sig["prompt"].astype(np.float32) > signals.PROMPT_ON).astype(
        np.float32
    )
    rises = np.concatenate(
        [[False], (delivered[1:] > delivered[:-1]) & (delivered[:-1] >= 0)]
    )
    if meta.get("kind") == "session":
        level, level_weight = ink_level(meta["session"], k, ink_dir)
    else:
        level, level_weight = nan.copy(), np.zeros(k, np.float32)
    out = {
        "timer": timer,
        "eggs": eggs,
        "alive": alive,
        "wave": wave,
        "egg_in_hand": egg_in_hand,
        "near_basket": near_basket,
        "own_down": own_down,
        "ink_level": level,
        "ink_level_weight": level_weight,
        "pickup_2s": within(onsets(egg_in_hand), PICKUP_H),
        "delivery_5s": within(rises, DELIVERY_H),
        "death_3s": within(onsets(own_down), DEATH_H),
        "crew_down_3s": within(crew_drops(alive), DEATH_H),
    }
    # An event target is unknown where its base signal is
    out["pickup_2s"][np.isnan(egg_in_hand)] = np.nan
    out["death_3s"][np.isnan(own_down)] = np.nan
    out["crew_down_3s"][np.isnan(alive)] = np.nan
    out["delivery_5s"][delivered < 0] = np.nan
    return {key: value.astype(np.float32) for key, value in out.items()}


def summary(targets: dict[str, np.ndarray]) -> dict[str, dict]:
    """Per target: known frames and the mean (the rate of a binary one)."""
    out = {}
    for key, value in targets.items():
        known = ~np.isnan(value)
        out[key] = {
            "known": int(known.sum()),
            "mean": None if not known.any() else round(float(value[known].mean()), 3),
        }
    return out
