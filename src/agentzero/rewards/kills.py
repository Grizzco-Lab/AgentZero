"""The recorder's Boss Salmonid kills, from the detector's boxes: the
outcome of hitting a weak point, which the HUD does not show.

Neither the HUD nor the results screen counts a player's kills (the game
keeps them for SplatNet), so they come from perception:
:func:`agentzero.detect.weakpoints.kills` on the detector's boxes of a
job's store frames (``weakpoints detect --azu --step 2``: D-FINE-X, every
other store frame, 5 Hz). A kill is a boss's track of a second or more
that ends away from the screen's edge and from a wave's end, with the
crosshair on or near it while the recorder fired (the IDM's ZR or R) in
its last second, and no box of its class back near its place for 1.5 s;
golden eggs detected near its place in the 3 s after confirm it
(``eggs``). Fish Sticks cannot be splatted: their tracks are left out
(:data:`NOT_KILLABLE`).

The detector sees a boss in a minority of the frames it is on (D-FINE-X's
recall at score 0.5 was 0.25 over its checked boxes,
``src/agentone/perception.md``), so many kills are missed: a job with
detections carries ``"kills": "det-x"`` in its header and its
``boss_kill`` events are a lower bound of the recorder's kills; a job
without detections carries none and says nothing about them. Tracks are
linked loosely (:data:`LOOSE`) and the ones the strict linking also finds
are marked (``strict``); the confidence (:data:`CONFIDENCE`) says which,
and whether golden eggs were seen after.
"""

import json
from pathlib import Path

from agentzero.rewards import REWARDS
from agentzero.rewards import events as E

DETECTIONS = REWARDS / "det" / "aim-detections-azu.jsonl"
"""The detector's boxes of Azu's stored jobs (``rw-det-azu`` on win11)."""

KILLS = REWARDS / "det" / "kills.json"
"""The kills found in :data:`DETECTIONS`, by job."""

NOT_KILLABLE = ("fish_stick",)

STRICT = (3, 10)
"""The detector module's own linking (``GAP`` store frames, a track of 10):
at the 5 Hz of these detections one missed frame ends a track, so it
found 1.6 kills a job (195 in 120 of Azu's jobs), 63% with golden eggs
seen after."""

LOOSE = (6, 6)
"""Tracks linked across two missed detections and lasting 0.6 s: 7.8 kills
a job (942), 64% with golden eggs seen after; of 8 of the added ones by
eye about half were kills (a boss bursting, its eggs popping), the rest a
box on the basket or a boss still standing."""

CONFIDENCE = {
    (True, True): 0.75,
    (True, False): 0.55,
    (False, True): 0.5,
    (False, False): 0.35,
}
"""A kill's confidence by (strict, golden eggs seen)."""

AFTER_S = 0.2
"""A kill's time after its track's last box (the next detected frame, at
5 Hz, no longer has it)."""


def kills_with(path: Path, gap: int, min_length: int) -> list[dict]:
    """:func:`agentzero.detect.weakpoints.kills` with tracks linked across
    ``gap`` store frames and lasting ``min_length``."""
    from agentzero.detect import weakpoints as W

    saved = W.GAP
    W.GAP = gap
    try:
        return W.kills(path, min_length=min_length)
    finally:
        W.GAP = saved


def find(
    detections: Path = DETECTIONS, out: Path = KILLS, finished: bool = False
) -> dict[str, list[dict]]:
    """Every job's kills in ``detections`` (the last job left out unless the
    run has ``finished``: it may still be being detected), written to
    ``out``: the tracks :data:`STRICT` links, and those only :data:`LOOSE`
    links (``strict`` false)."""
    lines = detections.read_text().splitlines()
    entries: dict[str, list[str]] = {}
    for line in lines:
        entries.setdefault(json.loads(line)["entry"], []).append(line)
    complete = list(entries) if finished else list(entries)[:-1]
    part = out.with_name(".complete-detections.jsonl")
    part.write_text("\n".join(x for name in complete for x in entries[name]) + "\n")
    strict = {(k["entry"], k["end"], k["class"]) for k in kills_with(part, *STRICT)}
    found: dict[str, list[dict]] = {name: [] for name in complete}
    for kill in kills_with(part, *LOOSE):
        if kill["class"] in NOT_KILLABLE:
            continue
        found[kill["entry"]].append(
            {
                "class": kill["class"],
                "t_s": kill["t_s"],
                "eggs": kill["eggs"],
                "strict": (kill["entry"], kill["end"], kill["class"]) in strict,
                "length": kill["length"],
                "box": kill["box"],
            }
        )
    part.unlink()
    out.write_text(json.dumps(found) + "\n")
    return found


def load(path: Path = KILLS) -> dict[str, list[dict]]:
    return json.loads(path.read_text()) if path.is_file() else {}


def events_of(kills: list[dict], start_s: float, waves: list[dict]) -> list[dict]:
    """The ``boss_kill`` events of one job's kills."""
    out = []
    for kill in kills:
        t = kill["t_s"] + AFTER_S
        wave = E.wave_of(t, waves)
        out.append(
            {
                "t": round(t, 3),
                "k": round((t - start_s) * 10),
                "wave": None if wave is None else wave["wave"],
                "type": "boss_kill",
                "value": E.VALUES["boss_kill"],
                "who": "own",
                "confidence": CONFIDENCE[(kill.get("strict", True), kill["eggs"])],
                "evidence": {
                    "boss": kill["class"],
                    "eggs_seen": kill["eggs"],
                    "strict": kill.get("strict", True),
                    "track_frames": kill["length"],
                },
            }
        )
    return out
