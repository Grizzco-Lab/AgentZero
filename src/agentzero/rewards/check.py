"""The labels against the results screens: per event type, how the counts
per job agree with what the game counted.

For each labelled job with a results screen read (four cards, the own card
known, the cards' golden eggs summing to the team's counter):

- ``delivery``: the recorder's deliveries as read (before they are
  constrained to the screen, :func:`agentzero.rewards.events.constrain`)
  against their card's golden eggs;
- ``rescued``: the recorder's revivals by a teammate against their card's
  times rescued;
- ``revivals``: every player's revivals (``rescued`` and ``crew_revived``)
  against the sum of the four cards' rescues (each revival is one
  player's rescue);
- ``team``: the counter's eggs against the cards' golden eggs summed.

The per-player kinds count only jobs whose cards sum to the counter
(:func:`consistent`): a results screen of another job is no truth.

Per type: the jobs compared, exact, within one, the mean difference (bias,
labels minus truth) and the mean absolute difference. The table is written
to ``<rewards>/check-<corpus>.json`` and printed.
"""

import json
from pathlib import Path

import numpy as np

from agentzero.rewards import RESULTS, REWARDS
from agentzero.rewards import events as E


def truth_of(corpus: str, name: str) -> dict | None:
    """The results screen's numbers of a job, None when it was not read
    whole (four cards, the own card known, every number read)."""
    path = RESULTS / corpus / f"{name}.json"
    if not path.is_file():
        return None
    record = json.loads(path.read_text())
    cards = record.get("cards") or []
    if len(cards) != 4 or record.get("own") is None:
        return None
    keys = ("golden", "rescues", "rescued")
    if any(card.get(key) is None for card in cards for key in keys):
        return None
    own = cards[record["own"]]
    return {
        "own": record["own"],
        "golden": own["golden"],
        "rescued": own["rescued"],
        "rescues": own["rescues"],
        "team_golden": sum(c["golden"] for c in cards),
        "team_rescues": sum(c["rescues"] for c in cards),
        "cards": [{k: c[k] for k in keys} for c in cards],
    }


def compare(corpus: str, channel: str | None = None) -> list[dict]:
    """One row per labelled job with a whole results screen."""
    rows = []
    for path in sorted((REWARDS / corpus).glob("**/*.jsonl")):
        header, events = E.read(path)
        if channel and header.get("channel") != channel:
            continue
        truth = truth_of(corpus, header["job"])
        if truth is None:
            continue
        own = [e for e in events if e["who"] == "own"]
        delivered = sum(e["type"] == "delivery" for e in own)
        if header.get("deliveries"):  # constrained: score what was read
            delivered = header["deliveries"]["read"]
        row = {
            "job": header["job"],
            "channel": header.get("channel"),
            "own_source": header["own_source"],
            "own_matches_arrow": header["own"] == truth["own"],
            "delivery": (delivered, truth["golden"]),
            "rescued": (sum(e["type"] == "rescued" for e in own), truth["rescued"]),
            "revivals": (
                sum(e["type"] in ("rescued", "crew_revived") for e in events),
                truth["team_rescues"],
            ),
            "team": (
                sum(e["type"] in ("delivery", "team_delivery") for e in events),
                truth["team_golden"],
            ),
            "deaths": sum(e["type"] == "death" for e in own),
            "pickups": sum(e["type"] == "pickup" for e in own),
        }
        rows.append(row)
    return rows


KINDS = ("delivery", "rescued", "revivals", "team")


def consistent(row: dict) -> bool:
    """Whether a job's results screen is its own: the cards' golden eggs
    sum to the HUD counter's (within an egg or 2%). A screen of another job
    (a stream's cut, a player who left and the screen of the next job) is
    left out of the per-player rows."""
    labels, truth = row["team"]
    return abs(labels - truth) <= max(1, 0.02 * truth)


def table(rows: list[dict]) -> dict:
    """Per kind: jobs, exact, within one, bias and mean absolute
    difference, and the totals; the per-player kinds over the jobs whose
    screen is :func:`consistent` with the counter."""
    out = {}
    for kind in KINDS:
        use = rows if kind == "team" else [r for r in rows if consistent(r)]
        pairs = np.array([r[kind] for r in use], float).reshape(-1, 2)
        if not len(pairs):
            continue
        diff = pairs[:, 0] - pairs[:, 1]
        out[kind] = {
            "jobs": len(pairs),
            "exact": round(float((diff == 0).mean()), 3),
            "within_1": round(float((np.abs(diff) <= 1).mean()), 3),
            "within_10pct": round(
                float((np.abs(diff) <= np.maximum(1, 0.1 * pairs[:, 1])).mean()), 3
            ),
            "bias": round(float(diff.mean()), 2),
            "mae": round(float(np.abs(diff).mean()), 2),
            "labels_total": int(pairs[:, 0].sum()),
            "truth_total": int(pairs[:, 1].sum()),
            "r": round(float(np.corrcoef(pairs.T)[0, 1]), 3)
            if len(pairs) > 2
            else None,
        }
    return out


def report(corpus: str, channel: str | None = None) -> dict:
    rows = compare(corpus, channel)
    result = {"corpus": corpus, "channel": channel, "table": table(rows), "rows": rows}
    name = f"check-{corpus}" + (f"-{channel}" if channel else "") + ".json"
    path = REWARDS / name
    path.write_text(json.dumps(result, indent=1) + "\n")
    return result


def session_timing(folder=None) -> dict:
    """The recorder's deliveries in the player's sessions against the
    controller's true A presses (a delivery or a throw starts with one):
    per delivery the lag from the last fresh A press before it (within
    :data:`A_WINDOW`), its share with such a press, and the quartiles of
    the lag by how the delivery was read (``prompt``, ``carry``,
    ``throw``)."""
    from agentzero.data.controller import BUTTON_NAMES
    from agentzero.data.session import load_session
    from agentzero.detect.data import DATASET

    folder = folder or (REWARDS / "sessions")
    a = BUTTON_NAMES.index("a")
    lags: dict[str, list[float]] = {}
    missing: dict[str, int] = {}
    for path in sorted(folder.glob("*/*.jsonl")):
        header, events = E.read(path)
        session = header["job"].split("/")[0]
        segment = load_session(DATASET / session).segment(Path(header["video"]).name)
        pressed = np.asarray(segment.actions.buttons[:, a], bool)
        onsets = np.flatnonzero(pressed & ~np.concatenate([[False], pressed[:-1]]))
        times = onsets / segment.fps
        for e in events:
            if e["type"] != "delivery" or e["who"] != "own":
                continue
            by = e["evidence"].get("by", "?")
            before = times[(times <= e["t"] + 0.05) & (times >= e["t"] - A_WINDOW)]
            if len(before):
                lags.setdefault(by, []).append(float(e["t"] - before[-1]))
            else:
                missing[by] = missing.get(by, 0) + 1
    out = {}
    for by in sorted(set(lags) | set(missing)):
        values = np.array(lags.get(by, []))
        n = len(values) + missing.get(by, 0)
        out[by] = {
            "deliveries": n,
            "with_a_press": round(len(values) / max(n, 1), 3),
            "lag_quartiles_s": [
                round(float(q), 2) for q in np.percentile(values, [25, 50, 75])
            ]
            if len(values)
            else None,
        }
    return out


A_WINDOW = 2.0
"""Seconds before a delivery searched for its A press."""


def format_table(result: dict) -> str:
    lines = [
        "kind      jobs  exact  within1  within10%  bias   mae    r     labels/truth"
    ]
    for kind, t in result["table"].items():
        lines.append(
            f"{kind:9s} {t['jobs']:4d}  {t['exact']:.2f}   {t['within_1']:.2f}     "
            f"{t['within_10pct']:.2f}      {t['bias']:+.2f}  {t['mae']:.2f}  "
            f"{t['r'] if t['r'] is not None else '-'}  {t['labels_total']}/{t['truth_total']}"
        )
    return "\n".join(lines)
