"""The player's own events through a job, with their rewards: the labels.

The bot should move on its own initiative, hit the Salmonids' weak points
and recover golden eggs. Rewards for that come from the recorder's own
doing, so that an advantage reflects the player's decisions and not the
team's: the team's eggs (the HUD counter) are kept beside them as context
only. An earlier value head on the team's eggs alone lost to a simple rule
(``g-value-head``, ``g-awr``).

**Sources**, per job:

- the crew's icons at the video's frame rate (:mod:`agentzero.rewards.hud`):
  each player's golden egg badge and whether they are down, and the
  deliver prompt on the recorder's screen;
- the team's egg counter at 10 Hz, cleaned per wave
  (:mod:`agentzero.corpus.eggs`): the state store's (:mod:`agentzero.state.store`),
  or for a job the store lacks the same reading made in the icon pass;
- the job's waves (the corpus index, a session's wave table);
- the recorder's own icon (``own``): the results screen's arrow
  (:mod:`agentzero.rewards.results`), else the weapon banner's slot
  (:mod:`agentzero.state.intros`, ``slots.json``), else the throws
  (``index.json``'s ``own_icon``). The arrow and the banner agreed on all
  28 jobs first read.

**Events** (``type``), each with its time ``t`` in the job's video (seconds;
``k``, the state store's frame, ``round((t - start_s) * 10)``) and the wave:

- ``delivery``: one golden egg of the recorder's into the basket. Each rise
  of the team's counter is one egg (or more) in, given to the trace that
  went out nearest its typical lag (:data:`CARRY_LAG`, :data:`THROW_LAG`):
  the recorder's deliver prompt (carried in: a grab-and-dunk at a pile
  beside the basket is over before the badge pops in, while the prompt
  shows for a moment) within :data:`PROMPT_LAG`, or any player's badge
  within :data:`BADGE_LAG` (carried, or thrown in from afar). ``evidence``:
  ``by`` (``prompt``, ``carry`` or ``throw``) and the ``lag``.
- ``team_delivery``: an egg of the counter that is not the recorder's (a
  teammate's throw, or a carry-in the recorder's screen does not show).
- ``pickup``: the recorder's badge comes on (the egg was picked up about
  :data:`BADGE_DELAY` before; ``t`` is set back by it).
- ``pass``: the recorder's badge goes out while standing and none of the
  counter's eggs follows it as theirs (thrown to a teammate, missed the
  basket or dropped).
- ``death``: the recorder's icon goes down during a wave (``evidence``:
  ``carrying`` when the badge was on, the egg is lost). A downed icon
  flashes and reads down in only some frames, unread in most
  (:func:`downs`).
- ``rescued``: the recorder's icon comes back before the wave's end (a
  teammate revived them; the results screen's "times rescued").
- ``crew_down``, ``crew_revived``: the same for a teammate's icon (the
  results' rescues are the sum of the four players' revivals; who revived
  is not on the HUD).
- ``wave_end``: a wave's countdown ended (``evidence``: ``cleared`` or not,
  the counter against the quota), as context.

**Constrained to the results screen** (:func:`constrain`): where the job's
results screen was read whole, the recorder's deliveries are made to
number its golden eggs, moving the least sure ones either way; the header
keeps how many the reading gave (``deliveries``: ``read``, ``golden``,
``moved``), which is what the check scores.

``value`` is the reward in golden eggs (:data:`VALUES`); ``confidence`` in
0..1 says how sure the reading is (the source's agreement, the signal's
margin). The values:

- ``delivery`` 1: the objective, one egg in the basket.
- ``pickup`` 0.3: the recovery the user asked for, so that an egg picked
  up is worth something before it is in (a pass that a teammate delivers
  keeps it).
- ``death`` -3.3: what a player going down costs the team at the wave's
  end. Over 3,281 waves of 1,082 stored jobs (Azu's and the other
  players'), the wave's final eggs against its quota and the players who
  went down in it (the HUD's players standing falling,
  :func:`agentzero.state.targets.crew_drops`), within each job (so that a
  hard stage or a weak team does not count as the deaths' doing): -3.27
  eggs a death, 90% interval -3.65 to -2.93 (by jobs resampled); across
  jobs -4.5 (Azu's -4.49, the others' -4.44).
- ``boss_kill`` 1: a Boss Salmonid splatted by the recorder (when the
  detector's kills are read, :mod:`agentzero.rewards.kills`): it drops
  three golden eggs, which the deliveries then count; the kill itself is
  the weak point hit.
- ``rescued`` 0: being revived is the teammate's doing. Reviving a
  teammate is not an event: the HUD shows a teammate come back, not who
  revived them (``crew_revived``; the header's ``results.rescues`` is the
  recorder's count per job), and within jobs a wave's revivals add nothing
  measurable to its eggs beyond its deaths (-0.04 eggs a revival, 90%
  interval -1.6 to 1.6, over 2,068 of Azu's waves; a death -3.21, -4.69 to
  -1.87, as the store's -3.27).
- the rest 0 (context).

**Output**: ``<rewards>/<corpus>/<video id>/job-NN.jsonl`` (``corpus``
``top`` for the top players, ``own`` for the own archive; the player's
sessions as ``<rewards>/sessions/<session>/<segment stem>.jsonl``):
a first line, the header::

    {"job": "1_vU1a0dwgI/job-00", "corpus": "top", "channel": "Azu",
     "video": "AzuJETMAN/1_vU1a0dwgI.mp4", "start_s": 58.0, "end_s": 426.0,
     "own": 3, "own_source": "arrow", "own_readings": {"arrow": 3, ...},
     "waves": [...], "kills": "det-x" or null, "counts": {"delivery": 60, ...},
     "values": {...}}

(``counts`` the recorder's events by type; ``kills`` whether the
detector's kills were read for the job; ``deliveries`` how the recorder's
deliveries were constrained, :func:`constrain`; ``results`` the results
screen's numbers for the recorder, when read: ``golden``, ``rescues`` (the
teammates they revived, which the HUD cannot tell apart from the others'
revivals: per job only), ``rescued`` and the team's ``team_golden``), then
one line per event in time order::

    {"t": 249.0, "k": 1910, "wave": 2, "type": "delivery", "value": 1.0,
     "who": "own", "confidence": 0.9, "evidence": {"by": "prompt", "lag": 0.07}}

``who`` is ``own`` (the recorder), ``slot<i>`` (the teammate of the HUD's
icon ``i``) or ``team`` (not told).

:func:`dense` turns a job's events into a reward per frame at any rate.
"""

import json
from pathlib import Path

import numpy as np

from agentzero.corpus.store import write_atomic

BADGE_ON = 0.6
"""The badge template's correlation from which a badge shows
(:data:`agentzero.rewards.hud.BADGE_ON`)."""

BADGE_DELAY = 0.25
"""Seconds from a pickup to its badge (it pops in)."""

MIN_RUN = 3
"""Frames a badge must stay on (or off) to count: shorter runs are flicker
(the counter's flash after the quota is met covers the icons)."""

PROMPT_ON = 0.7
"""The deliver prompt's correlation (:mod:`agentzero.rewards.hud`, the A
button) from which it shows (no prompt: 0.4 median, 0.63 at the 95th
percentile; the prompt 0.9 and more)."""

PROMPT_LAG = (-0.1, 0.5)
"""Seconds from a counter rise to the recorder's prompt going out for the
egg to be theirs: the count goes up as the egg goes in and the prompt
fades after it (of 127 prompt ends in Azu's first three jobs, 95 came 0
to 0.5 s after a rise)."""

BADGE_LAG = (-1.2, 0.5)
"""Seconds from a counter rise to a badge going out for the egg to be that
player's: thrown eggs fly up to about a second, a carried one's badge goes
out with the prompt."""

CARRY_LAG = 0.15
THROW_LAG = -0.6
"""The typical lags of a carried egg's traces and of a thrown egg's badge;
each egg goes to the trace nearest its typical lag."""

DOWN_CONFIRM = (4, 45)
"""A player goes down when their icon reads down in at least the first
number of the next second number of frames (:func:`downs`)."""

DOWN_ONES = 6
"""... and reads standing in at most this many of them."""

UP_CONFIRM = (20, 30)

WAVE_END_MARGIN = 1.0
"""A revival this close to a wave's end is the wave's end reviving every
player, not a rescue."""

VALUES = {
    "delivery": 1.0,
    "pickup": 0.3,
    "death": -3.3,
    "boss_kill": 1.0,
    "rescued": 0.0,
    "pass": 0.0,
    "team_delivery": 0.0,
    "crew_down": 0.0,
    "crew_revived": 0.0,
    "wave_end": 0.0,
}
"""Reward per event in golden eggs (see the module)."""


def runs(flags: np.ndarray) -> list[tuple[int, int]]:
    """``(start, stop)`` of each run of True."""
    padded = np.concatenate([[False], np.asarray(flags, bool), [False]]).astype(np.int8)
    edges = np.flatnonzero(np.diff(padded))
    return list(zip(edges[::2].tolist(), edges[1::2].tolist()))


def steady(flags: np.ndarray, min_run: int = MIN_RUN) -> np.ndarray:
    """``flags`` with runs (on or off) shorter than ``min_run`` frames
    flipped to their surroundings, shortest first."""
    out = np.asarray(flags, bool).copy()
    for _ in range(3):
        changed = False
        for value in (False, True):
            for a, b in runs(out == value):
                if b - a < min_run and a > 0 and b < len(out):
                    out[a:b] = not value
                    changed = True
        if not changed:
            break
    return out


def state_runs(icon: np.ndarray) -> np.ndarray:
    """int8 ``[N]``: an icon's state held through unread frames (-1), from
    the last read frame (-1 before any)."""
    out = np.asarray(icon, np.int8).copy()
    last = -1
    for i, v in enumerate(out):
        if v >= 0:
            last = v
        else:
            out[i] = last
    return out


def downs(icon: np.ndarray) -> list[tuple[int, int]]:
    """``(went down, came back)`` frame pairs of one icon (``came back``
    the length when it never did). A player down reads down (a grey cross)
    in some frames and unread in most: the downed icon flashes, on an
    orange row. So a down is a standing icon reading down, then in the
    next :data:`DOWN_CONFIRM` frames at least ``DOWN_ZEROS`` read down and at
    most ``DOWN_ONES`` standing; it ends where :data:`UP_CONFIRM` frames
    read standing in the most part."""
    state = state_runs(icon)
    n = len(state)
    out = []
    k = 0
    zeros_need, window = DOWN_CONFIRM
    up_need, up_window = UP_CONFIRM
    while k < n:
        if state[k] == 0 and (k == 0 or state[k - 1] == 1):
            ahead = icon[k : k + window]
            if (ahead == 0).sum() >= min(zeros_need, len(ahead)) and (
                ahead == 1
            ).sum() <= DOWN_ONES:
                j = k + 1
                while j < n:
                    after = icon[j : j + up_window]
                    if icon[j] == 1 and (after == 1).sum() >= min(up_need, len(after)):
                        break
                    j += 1
                out.append((k, j))
                k = j
                continue
        k += 1
    return out


def wave_of(t: float, waves: list[dict], before: float = 0.0) -> dict | None:
    """The wave whose countdown runs at ``t`` (from ``before`` seconds
    before its start)."""
    for w in waves:
        if w["start_s"] - before <= t <= w["end_s"]:
            return w
    return None


def counter_rises(signals: dict) -> list[tuple[float, int, int]]:
    """``(t, eggs, wave)`` of every rise of the cleaned counter (the store's
    10 Hz samples)."""
    d = signals["delivered"].astype(np.int64)
    t = signals["t_s"].astype(np.float64)
    wave = signals["wave"].astype(np.int64)
    out = []
    for k in np.flatnonzero((d[1:] > d[:-1]) & (d[:-1] >= 0)) + 1:
        out.append((float(t[k]), int(d[k] - d[k - 1]), int(wave[k])))
    return out


def label(hud: dict, signals: dict, meta: dict, own: int) -> list[dict]:
    """The events of one job (see the module), in time order."""
    t = hud["t_s"].astype(np.float64)
    badge = hud["badge"].astype(np.float32) > BADGE_ON
    icon = hud["icon"]
    prompt = hud["prompt"].astype(np.float32)
    waves = meta.get("waves", [])
    start = float(meta.get("start_s", 0.0))
    events: list[dict] = []

    def add(time: float, kind: str, who: str, confidence: float, **evidence):
        w = wave_of(time, waves, before=12.0)
        events.append(
            {
                "t": round(time, 3),
                "k": round((time - start) * 10),
                "wave": None if w is None else w["wave"],
                "type": kind,
                "value": VALUES[kind],
                "who": who,
                "confidence": round(confidence, 2),
                "evidence": evidence,
            }
        )

    on = np.stack([steady(badge[:, s]) for s in range(4)], 1)
    standing = np.stack([state_runs(icon[:, s]) for s in range(4)], 1)
    rises_on = [np.flatnonzero(on[1:, s] & ~on[:-1, s]) + 1 for s in range(4)]
    falls = [
        [
            int(k)
            for k in np.flatnonzero(on[:-1, s] & ~on[1:, s]) + 1
            if standing[k, s] != 0
        ]
        for s in range(4)
    ]
    shown = steady(prompt > PROMPT_ON, 2)
    prompt_out = [int(k) for k in np.flatnonzero(shown[:-1] & ~shown[1:]) + 1]

    # deliveries: each egg of the counter, the recorder's or the team's
    used: set[tuple[str, int]] = set()
    own_falls_delivered: set[int] = set()
    for time, eggs, _wave in counter_rises(signals):
        for _ in range(eggs):
            candidates = []  # (cost, trace, slot, frame, lag)
            for k in prompt_out:
                lag = t[k] - time
                if PROMPT_LAG[0] <= lag <= PROMPT_LAG[1] and ("p", k) not in used:
                    candidates.append((abs(lag - CARRY_LAG), "p", own, k, lag))
            for slot in range(4):
                for k in falls[slot]:
                    lag = t[k] - time
                    if (
                        BADGE_LAG[0] <= lag <= BADGE_LAG[1]
                        and (str(slot), k) not in used
                    ):
                        mode = CARRY_LAG if lag > -0.2 else THROW_LAG
                        candidates.append((abs(lag - mode), str(slot), slot, k, lag))
            if not candidates:
                add(time, "team_delivery", "team", 0.5, by="unseen")
                continue
            candidates.sort(key=lambda c: c[0])
            cost, trace, slot, k, lag = candidates[0]
            used.add((trace, k))
            rivals = [c for c in candidates[1:] if c[2] != slot and c[0] < cost + 0.2]
            by = "prompt" if trace == "p" else ("carry" if lag > -0.2 else "throw")
            if slot == own:
                # the same carry's other trace (prompt and badge go out together)
                for j in prompt_out:
                    if abs(t[j] - t[k]) < 0.3:
                        used.add(("p", j))
                for j in falls[own]:
                    if abs(t[j] - t[k]) < 0.3:
                        used.add((str(own), j))
                        own_falls_delivered.add(j)
                confidence = (0.9 if trace == "p" else 0.75) - (0.2 if rivals else 0.0)
                add(time, "delivery", "own", confidence, by=by, lag=round(lag, 2))
            else:
                add(time, "team_delivery", f"slot{slot}", 0.7, by=by, lag=round(lag, 2))

    # pickups and passes of the recorder's eggs
    for k in rises_on[own]:
        if standing[k, own] == 1 and wave_of(t[k], waves, before=12.0):
            add(
                t[k] - BADGE_DELAY,
                "pickup",
                "own",
                0.85,
                badge=round(float(hud["badge"][k, own]), 2),
            )
    for k in falls[own]:
        if k in own_falls_delivered or not wave_of(t[k], waves, before=12.0):
            continue
        # a prompt going out at the same moment is a delivery counted above
        if any(trace == "p" and abs(t[k] - t[j]) <= 0.3 for trace, j in used):
            continue
        add(t[k], "pass", "own", 0.6)

    # downs and revivals
    for s in range(4):
        who = "own" if s == own else f"slot{s}"
        for k, back in downs(icon[:, s]):
            w = wave_of(t[k], waves)
            if w is None:
                continue
            carrying = bool(on[max(0, k - 15) : k, s].any())
            add(
                t[k],
                "death" if s == own else "crew_down",
                who,
                0.85,
                carrying=carrying,
            )
            if back < len(t) and t[back] < w["end_s"] - WAVE_END_MARGIN:
                add(
                    t[back],
                    "rescued" if s == own else "crew_revived",
                    who,
                    0.8,
                    down_s=round(t[back] - t[k], 1),
                )

    # the waves' ends, as context
    d = signals["delivered"].astype(np.int64)
    q = signals["quota"].astype(np.int64)
    ts = signals["t_s"].astype(np.float64)
    for w in waves:
        inside = (ts >= w["start_s"]) & (ts <= w["end_s"] + 6)
        eggs = int(d[inside].max()) if inside.any() and (d[inside] >= 0).any() else None
        quotas = q[inside][q[inside] > 0]
        quota = int(np.median(quotas)) if len(quotas) else None
        cleared = bool(w.get("to_zero")) and (
            eggs is None or quota is None or eggs >= quota
        )
        add(
            w["end_s"],
            "wave_end",
            "team",
            0.8,
            cleared=cleared,
            eggs=eggs,
            quota=quota,
            extra=bool(w.get("extra")),
        )

    events.sort(key=lambda e: e["t"])
    return events


def own_score(hud: dict, own: int, time: float) -> float:
    """How much a counter rise at ``time`` looks like the recorder's: their
    prompt's best correlation from :data:`PROMPT_LAG` around it, raised by
    0.5 when their badge was on in the :data:`THROW_LAG` second before."""
    t = hud["t_s"].astype(np.float64)
    near = (t >= time + PROMPT_LAG[0]) & (t <= time + PROMPT_LAG[1])
    prompt = float(hud["prompt"][near].astype(np.float32).max()) if near.any() else 0.0
    before = (t >= time + 2 * THROW_LAG) & (t <= time)
    carrying = bool((hud["badge"][before, own].astype(np.float32) > BADGE_ON).any())
    return prompt + (0.5 if carrying else 0.0)


def constrain(events: list[dict], hud: dict, own: int, golden: int) -> dict:
    """Make the recorder's deliveries number the results screen's golden
    eggs (``golden``): when the reading gave them more, their least sure
    ones go back to the team (``team_delivery``, ``evidence.demoted``);
    when fewer, the team's eggs that look most like theirs
    (:func:`own_score`; the unseen ones first, then the teammates' throws)
    become theirs (``evidence.promoted``, confidence 0.4). Changes
    ``events`` in place; returns what it did."""
    own_d = [e for e in events if e["type"] == "delivery" and e["who"] == "own"]
    read = len(own_d)
    if golden < read:
        for e in sorted(own_d, key=lambda e: e["confidence"])[: read - golden]:
            e.update(type="team_delivery", who="team", value=VALUES["team_delivery"])
            e["evidence"] = {**e["evidence"], "demoted": True}
    elif golden > read:
        team = [e for e in events if e["type"] == "team_delivery"]
        ranked = sorted(
            team,
            key=lambda e: (e["who"] != "team", -own_score(hud, own, e["t"])),
        )
        for e in ranked[: golden - read]:
            e.update(
                type="delivery", who="own", value=VALUES["delivery"], confidence=0.4
            )
            e["evidence"] = {
                **e["evidence"],
                "promoted": True,
                "own_score": round(own_score(hud, own, e["t"]), 2),
            }
    return {"golden": golden, "read": read, "moved": golden - read}


def counts(events: list[dict]) -> dict:
    """Events per type (the recorder's and the team's)."""
    out: dict[str, int] = {}
    for e in events:
        out[e["type"]] = out.get(e["type"], 0) + 1
    return out


def write(path: Path, header: dict, events: list[dict]) -> None:
    """The header line, then the events (see the module)."""
    lines = [json.dumps(header)] + [json.dumps(e) for e in events]
    path.parent.mkdir(parents=True, exist_ok=True)
    write_atomic(path, ("\n".join(lines) + "\n").encode())


def read(path: Path) -> tuple[dict, list[dict]]:
    """A labels file's header and events."""
    lines = Path(path).read_text().splitlines()
    return json.loads(lines[0]), [json.loads(line) for line in lines[1:]]


def dense(
    events: list[dict],
    start_s: float,
    end_s: float,
    fps: float = 10.0,
    who: str = "own",
) -> np.ndarray:
    """float32 reward per frame at ``fps`` from ``start_s`` to ``end_s``:
    each event of ``who`` (``"own"``, or None for all) adds its value at
    its frame."""
    count = int(np.ceil((end_s - start_s) * fps))
    out = np.zeros(max(count, 0), np.float32)
    for e in events:
        if who is not None and e["who"] != who:
            continue
        k = int((e["t"] - start_s) * fps)
        if 0 <= k < count:
            out[k] += e["value"]
    return out
