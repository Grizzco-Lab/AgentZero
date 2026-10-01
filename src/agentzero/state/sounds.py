"""Sound discovery: the game's sound effects found as onsets in the
player's sessions, grouped by how they sound, and lined up with what
happens around them, so that a person names groups of sounds (a
Steelhead's charge, a Flyfish's lock-on) and the encoder's targets can
use them.

1. Onsets (:func:`onsets`): peaks of the spectral flux of each session's
   log-mel spectrogram (:mod:`agentzero.state.audio`, both channels'
   power averaged), the rise over the column before with a 3-band max
   filter (so a held note's wobble is no onset), above the local median
   by :data:`ONSET_DELTA` and at least :data:`MIN_GAP` columns apart.
2. Each onset's shape (:func:`shapes`): what it adds over the sound
   before it, the log-mel from :data:`BEFORE` columns before to
   :data:`AFTER` after the onset minus the median of the
   :data:`BACKGROUND` columns before that, its positive part pooled to
   :data:`POOL` columns, and the share of the added power in the left
   channel (``balance``: 0 right, 1 left). Grouped by spherical k-means
   (:func:`agentzero.state.discover.kmeans`, PCA first).
3. What happens around each group (:func:`events_of`,
   :func:`correlograms`): the player's own presses (the controller), the
   recorder's deaths, golden egg pickups and the team's deliveries (the
   state targets), the waves' starts and ends; per group and event, the
   rate of the event at each lag from -3 to +3 s after the group's
   onsets over its rate at any onset (the lift). A peak at a positive
   lag means the event follows the sound (the sound warns of it); a
   negative one, that the sound follows the event (its own sound).
4. The sheet (``sounds.html``): per group, clips of its most typical
   onsets (from the session's own sound), its mean shape, its
   correlogram peaks, a name field; the names save as JSON.

Usage::

    uv run python -m agentzero.state.sounds --out runs/state/sounds [--k 48]
"""

import argparse
import base64
import html
import io
import json
import subprocess
from pathlib import Path

import numpy as np
from PIL import Image

from agentzero.data.controller import BUTTON_NAMES
from agentzero.data.session import load_session
from agentzero.state import targets as T
from agentzero.state.audio import HOPS_PER_S
from agentzero.state.discover import kmeans, pca, pick_examples, project
from agentzero.state.store import FPS, STORE, entries, entry_name

OUT = STORE.parent / "state" / "sounds"

ONSET_DELTA = 60.0
"""Least flux above the local median (decibels summed over the bands):
about four onsets a second in a wave (the music's beats and the player's
own shots among them)."""

MEDIAN_SPAN = 100
"""Columns (1 s) of the local median."""

MIN_GAP = 8
"""Least columns between onsets (80 ms)."""

BEFORE = 3
AFTER = 47
"""Columns of an onset's shape before and after it (0.5 s in all)."""

BACKGROUND = 30
"""Columns before the shape whose median is the sound already there."""

POOL = 5
"""Columns averaged into one in the shape (10 steps of 50 ms)."""

PCA_DIMS = 64

LAGS = np.arange(-30, 31)
"""Lags of the correlograms in store frames (0.1 s), -3 to +3 s."""

BUTTONS = ("zr", "zl", "a", "b", "r", "r_stick", "x", "up", "down", "left", "right")
"""The presses whose onsets count as events (``press:<name>``)."""


def mid_db(mel: np.ndarray) -> np.ndarray:
    """float32 ``[T, BANDS]``: both channels' power averaged, in decibels."""
    power = 10 ** (mel.astype(np.float32) / 10)
    return 10 * np.log10(power.mean(1) + 1e-10)


def flux(mid: np.ndarray) -> np.ndarray:
    """float32 ``[T]``: the rise of each column over the column before
    (max-filtered over 3 bands), summed over the bands."""
    prev = np.concatenate([mid[:1], mid[:-1]])
    widened = np.maximum(prev, np.maximum(np.roll(prev, 1, 1), np.roll(prev, -1, 1)))
    widened[:, 0] = np.maximum(prev[:, 0], prev[:, 1])
    widened[:, -1] = np.maximum(prev[:, -1], prev[:, -2])
    return np.clip(mid - widened, 0, None).sum(1)


def onsets(mid: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The onset columns and their flux (see the module)."""
    from scipy.ndimage import maximum_filter1d, median_filter

    f = flux(mid)
    base = median_filter(f, MEDIAN_SPAN + 1, mode="nearest")
    peak = f == maximum_filter1d(f, 2 * (MIN_GAP // 2) + 1, mode="nearest")
    index = np.flatnonzero(peak & (f > base + ONSET_DELTA))
    index = index[(index >= BACKGROUND + BEFORE) & (index < len(f) - AFTER)]
    blocked = np.zeros(len(f) + MIN_GAP, bool)
    kept: list[int] = []
    for j in index[np.argsort(-f[index])]:
        if not blocked[j]:
            kept.append(int(j))
            blocked[max(0, j - MIN_GAP + 1) : j + MIN_GAP] = True
    kept_arr = np.array(sorted(kept), int)
    return kept_arr, f[kept_arr]


def shapes(mel: np.ndarray, index: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """float32 ``[N, (BEFORE + AFTER) / POOL, BANDS]`` shapes of onsets
    and their left share (see the module)."""
    power = 10 ** (mel.astype(np.float32) / 10)  # [T, 2, B]
    mid = 10 * np.log10(power.mean(1) + 1e-10)
    out, balance = [], []
    for j in index:
        patch = mid[j - BEFORE : j + AFTER]
        back = np.median(mid[j - BEFORE - BACKGROUND : j - BEFORE], 0)
        added = np.clip(patch - back, 0, None)
        out.append(added.reshape(-1, POOL, added.shape[1]).mean(1))
        left = power[j - BEFORE : j + AFTER, 0]
        right = power[j - BEFORE : j + AFTER, 1]
        lb = np.median(power[j - BEFORE - BACKGROUND : j - BEFORE, 0], 0)
        rb = np.median(power[j - BEFORE - BACKGROUND : j - BEFORE, 1], 0)
        el = np.clip(left - lb, 0, None).sum()
        er = np.clip(right - rb, 0, None).sum()
        balance.append(el / (el + er + 1e-12))
    return np.array(out, np.float32), np.array(balance, np.float32)


def events_of(store: Path, entry: Path) -> dict[str, np.ndarray]:
    """Event times (store frames) of a session entry: ``press:<button>``
    onsets, ``death``, ``pickup``, ``delivery``, ``wave_start``,
    ``wave_end``."""
    meta = json.loads((entry / "meta.json").read_text())
    session = load_session(Path(meta["video"]).parent)
    segment = next(s for s in session.segments if s.video.name == meta["segment"])
    buttons = np.asarray(segment.actions.buttons, bool)
    out: dict[str, np.ndarray] = {}
    for name in BUTTONS:
        pressed = buttons[:, BUTTON_NAMES.index(name)]
        onset = np.flatnonzero(pressed & ~np.concatenate([[False], pressed[:-1]]))
        out[f"press:{name}"] = onset // 3  # video frames at 30 fps to store frames
    own, _, _ = T.own_icon_of(store, entry, meta)
    targets = T.entry_targets(entry, own)
    out["death"] = np.flatnonzero(T.onsets(targets["own_down"]))
    out["pickup"] = np.flatnonzero(T.onsets(targets["egg_in_hand"]))
    delivered = np.load(entry / "signals.npz")["delivered"]
    out["delivery"] = np.flatnonzero(
        np.concatenate(
            [[False], (delivered[1:] > delivered[:-1]) & (delivered[:-1] >= 0)]
        )
    )
    out["wave_start"] = np.array(
        [round(w["start_s"] * FPS) for w in meta.get("waves", [])], int
    )
    out["wave_end"] = np.array(
        [round(w["end_s"] * FPS) for w in meta.get("waves", [])], int
    )
    return out


def correlograms(
    onset_frame: np.ndarray,
    onset_entry: np.ndarray,
    label: np.ndarray,
    k: int,
    events: list[dict[str, np.ndarray]],
    frames: list[int],
) -> tuple[list[str], np.ndarray, np.ndarray]:
    """Per event kind, cluster and lag, the lift of the event's rate
    ``lag`` store frames after the cluster's onsets over its rate after
    any onset, and the counts behind it.

    Returns:
        the event kinds, the lift ``[kinds, k, lags]`` and the counts
        ``[kinds, k, lags]``.
    """
    kinds = sorted({name for e in events for name in e})
    count = np.zeros((len(kinds), k, len(LAGS)))
    for e, ev in enumerate(events):
        here = onset_entry == e
        f, lab = onset_frame[here], label[here]
        for i, kind in enumerate(kinds):
            flags = np.zeros(frames[e] + 2 * len(LAGS), bool)
            times = ev.get(kind, np.zeros(0, int))
            times = times[(times >= 0) & (times < frames[e])]
            flags[times + len(LAGS)] = True
            for j, lag in enumerate(LAGS):
                hit = flags[f + lag + len(LAGS)]
                np.add.at(count[i, :, j], lab, hit)
    sizes = np.bincount(label, minlength=k).astype(float)
    rate = count / np.maximum(sizes[None, :, None], 1)
    base = count.sum(1, keepdims=True) / max(len(label), 1)
    lift = rate / np.maximum(base, 1e-9)
    return kinds, lift, count


def ogg_clip(video: Path, t_s: float, before: float = 0.5, after: float = 1.5) -> str:
    """A data URI of the sound around a time as Ogg Opus (stereo)."""
    start = max(0.0, t_s - before)
    raw = subprocess.run(
        ["ffmpeg", "-v", "error", "-nostdin", "-ss", f"{start:.3f}", "-i", str(video),
         "-t", f"{before + after:.3f}", "-vn", "-c:a", "libopus", "-b:a", "64k",
         "-f", "ogg", "pipe:1"],
        capture_output=True, check=True,
    ).stdout  # fmt: skip
    return "data:audio/ogg;base64," + base64.b64encode(raw).decode()


def shape_png(shape: np.ndarray) -> str:
    """A data URI of a mean shape as a small heat image (time across, low
    bands at the bottom)."""
    x = shape.T[::-1]
    x = x / (x.max() + 1e-6)
    rgb = np.stack(
        [np.clip(x * 2.2, 0, 1), np.clip(x * 1.6 - 0.3, 0, 1), np.clip(0.35 - x, 0, 1)],
        -1,
    )
    image = Image.fromarray((rgb * 255).astype(np.uint8)).resize(
        (shape.shape[0] * 12, shape.shape[1] * 2), Image.NEAREST
    )
    buf = io.BytesIO()
    image.save(buf, "PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()


def peaks(
    kinds: list[str], lift: np.ndarray, count: np.ndarray, c: int, least: int = 8
) -> list[dict]:
    """The strongest associations of cluster ``c``: per event kind, the lag
    of the highest lift where at least ``least`` onsets saw the event."""
    out = []
    for i, kind in enumerate(kinds):
        ok = count[i, c] >= least
        if not ok.any():
            continue
        j = int(np.argmax(np.where(ok, lift[i, c], 0)))
        out.append(
            {
                "event": kind,
                "lag_s": round(float(LAGS[j]) / FPS, 1),
                "lift": round(float(lift[i, c, j]), 2),
                "count": int(count[i, c, j]),
            }
        )
    return sorted(out, key=lambda p: -p["lift"])


SHEET_STYLE = """
:root { --bg: #f6f5f2; --card: #fff; --fg: #1d1d1f; --muted: #6b6b70; --line: #dcdad4;
  --accent: #7a3cff; --warn: #b3261e; color-scheme: light dark; }
@media (prefers-color-scheme: dark) { :root { --bg: #151517; --card: #1f1f22; --fg: #ececee;
  --muted: #9a9aa2; --line: #333338; --accent: #a98bff; --warn: #ff8a80; } }
* { box-sizing: border-box; }
body { margin: 0; background: var(--bg); color: var(--fg);
  font: 14px/1.45 system-ui, -apple-system, "Segoe UI", sans-serif; }
header { position: sticky; top: 0; z-index: 2; background: var(--bg); border-bottom: 1px solid var(--line);
  padding: 10px 16px; display: flex; gap: 12px; align-items: center; flex-wrap: wrap; }
header h1 { font-size: 17px; margin: 0 8px 0 0; }
header .note { color: var(--muted); flex: 1 1 320px; }
button { font: inherit; padding: 6px 12px; border-radius: 6px; border: 1px solid var(--line);
  background: var(--card); color: var(--fg); cursor: pointer; }
button.primary { background: var(--accent); border-color: var(--accent); color: #fff; }
main { padding: 12px 16px 40px; display: grid; gap: 12px; }
.card { background: var(--card); border: 1px solid var(--line); border-radius: 8px; padding: 10px 12px; }
.head { display: flex; gap: 10px; align-items: center; flex-wrap: wrap; margin-bottom: 8px; }
.head .id { font-weight: 600; font-variant-numeric: tabular-nums; }
.head .meta { color: var(--muted); font-size: 12.5px; }
.head input[type=text] { font: inherit; padding: 5px 8px; border-radius: 6px; border: 1px solid var(--line);
  background: var(--bg); color: var(--fg); width: min(260px, 100%); }
.head label { color: var(--muted); font-size: 12.5px; display: flex; gap: 4px; align-items: center; }
.body { display: flex; flex-wrap: wrap; gap: 12px; align-items: flex-start; }
.clips { display: grid; grid-template-columns: repeat(auto-fill, minmax(220px, 1fr)); gap: 6px; flex: 1 1 460px; }
.clips figure { margin: 0; font-size: 12px; color: var(--muted); }
.clips audio { width: 100%; height: 32px; }
.shape img { border-radius: 4px; display: block; }
table { border-collapse: collapse; font-size: 12.5px; font-variant-numeric: tabular-nums; }
td, th { padding: 2px 8px 2px 0; text-align: left; }
th { color: var(--muted); font-weight: 500; }
.before { color: var(--warn); font-weight: 600; }
.named { border-color: var(--accent); }
"""


def write_sheet(out: Path, store: Path, kinds, lift, count, examples: int = 6) -> Path:
    """The sound naming sheet (see the module)."""
    from agentzero.state.discover import SHEET_SCRIPT

    data = np.load(out / "sounds.npz")
    names = json.loads((out / "sounds.json").read_text())["entries"]
    label, sim = data["label"].astype(int), data["similarity"]
    k = int(label.max()) + 1
    sizes = np.bincount(label, minlength=k)
    cards = []
    for c in np.argsort(-sizes):
        members = np.flatnonzero(label == c)
        picked = pick_examples(members, sim, data["entry"], examples)
        clips = []
        for i in picked:
            entry = store / names[data["entry"][i]]
            meta = json.loads((entry / "meta.json").read_text())
            t = float(data["column"][i]) / HOPS_PER_S + float(data["start_s"][i])
            src = ogg_clip(Path(meta["video"]), t)
            clips.append(
                f'<figure><audio controls preload="none" src="{src}"></audio><figcaption>{html.escape(names[data["entry"][i]].split("/")[1])} at {t:.1f} s (onset at 0.5 s)</figcaption></figure>'
            )
        mean_shape = data["shape"][members].astype(np.float32).mean(0)
        rows = []
        for p in peaks(kinds, lift, count, int(c))[:5]:
            if p["lag_s"] > 0:
                when = f'<span class="before">{p["lag_s"]:.1f} s before it</span>'
            elif p["lag_s"] < 0:
                when = f"{-p['lag_s']:.1f} s after it"
            else:
                when = "with it"
            rows.append(
                f"<tr><td>{html.escape(p['event'])}</td><td>{when}</td><td>x{p['lift']:.1f}</td><td>{p['count']}</td></tr>"
            )
        balance = float(np.mean(data["balance"][members]))
        entries_n = len(set(data["entry"][members].tolist()))
        cards.append(
            f"""<section class="card" data-cluster="{c}">
<div class="head"><span class="id">#{c}</span>
<input type="text" placeholder="name" aria-label="name of sound {c}">
<label><input type="checkbox"> mixed</label>
<span class="meta">{len(members)} onsets in {entries_n} sessions, {len(members) / max(sizes.sum(), 1) * 1000:.1f} per mille; left share {balance:.2f}</span></div>
<div class="body"><div class="shape"><img alt="mean shape" title="what the sound adds over 0.5 s (time across, pitch up)" src="{shape_png(mean_shape)}">
<table><tr><th>event</th><th>the sound comes</th><th>lift</th><th>n</th></tr>{"".join(rows)}</table></div>
<div class="clips">{"".join(clips)}</div></div></section>"""
        )
    page = f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Name the sounds</title><style>{SHEET_STYLE}</style></head>
<body data-run="{html.escape(out.name)}-sounds">
<header><h1>Name the sounds</h1>
<span class="note">{len(label)} sound onsets in your sessions, grouped into {k} kinds by their spectrum (most frequent first). Each clip starts 0.5 s before the onset. The table says which events come with the sound and when, as the event's rate over its rate at any onset (red: the sound comes first, a warning). Name what you recognise, tick "mixed" when a group holds several sounds, then save.</span>
<button class="primary" id="save">Save names.json</button></header>
<main>{"".join(cards)}</main>
<script>{SHEET_SCRIPT}</script></body></html>
"""
    path = out / "sounds.html"
    path.write_text(page)
    print(f"sheet: {path} ({path.stat().st_size / 1e6:.1f} MB)", flush=True)
    return path


def discover(store: Path, out: Path, k: int, sheet: bool = True) -> dict:
    """Steps 1 to 4 (see the module) over every session entry with sound."""
    out.mkdir(parents=True, exist_ok=True)
    names, rows = (
        [],
        {
            "entry": [],
            "column": [],
            "strength": [],
            "shape": [],
            "balance": [],
            "start_s": [],
        },
    )
    events, frames = [], []
    for entry in entries(store):
        name = entry_name(store, entry)
        if not name.startswith("sessions/") or not (entry / "audio.npz").is_file():
            continue
        audio = np.load(entry / "audio.npz")
        mel = audio["mel"]
        index, strength = onsets(mid_db(mel))
        shape, balance = shapes(mel, index)
        e = len(names)
        names.append(name)
        rows["entry"].append(np.full(len(index), e, np.int16))
        rows["column"].append(index.astype(np.int32))
        rows["strength"].append(strength.astype(np.float32))
        rows["shape"].append(shape.astype(np.float16))
        rows["balance"].append(balance)
        rows["start_s"].append(np.full(len(index), float(audio["start_s"]), np.float32))
        events.append(events_of(store, entry))
        frames.append(len(np.load(entry / "signals.npz")["t_s"]))
        print(
            f"{name}: {len(index)} onsets ({len(index) / (len(mel) / HOPS_PER_S):.1f} a second)",
            flush=True,
        )
    arrays = {key: np.concatenate(value) for key, value in rows.items()}
    x = arrays["shape"].astype(np.float32).reshape(len(arrays["shape"]), -1)
    x = np.sqrt(x)  # tame the loudest bands
    x /= np.linalg.norm(x, axis=1, keepdims=True) + 1e-6
    mean, axes = pca(x, PCA_DIMS)
    y = project(x, mean, axes).astype(np.float32)
    best = None
    for seed in range(3):
        centres, label, fit = kmeans(y, k, seed)
        if best is None or fit > best[2]:
            best = (centres, label, fit)
    centres, label, fit = best
    similarity = (y * centres[label]).sum(1)
    onset_frame = np.round(
        (arrays["column"] / HOPS_PER_S + arrays["start_s"]) * FPS
    ).astype(int)
    kinds, lift, count = correlograms(
        onset_frame, arrays["entry"].astype(int), label, k, events, frames
    )
    np.savez(
        out / "sounds.npz",
        **arrays,
        label=label.astype(np.int16),
        similarity=similarity.astype(np.float32),
        centres=centres,
        mean=mean,
        axes=axes,
        lift=lift.astype(np.float32),
        count=count.astype(np.int32),
    )
    summary = {
        "entries": names,
        "onsets": len(label),
        "k": k,
        "kinds": kinds,
        "lags_s": (LAGS / FPS).tolist(),
        "clusters": {
            str(c): {
                "size": int((label == c).sum()),
                "peaks": peaks(kinds, lift, count, c)[:6],
            }
            for c in range(k)
        },
    }
    (out / "sounds.json").write_text(json.dumps(summary, indent=1) + "\n")
    if sheet:
        write_sheet(out, store, kinds, lift, count)
    print(
        f"done; {len(label)} onsets in {len(names)} sessions, {k} clusters", flush=True
    )
    return summary


def main() -> None:
    """Command line entry point."""
    parser = argparse.ArgumentParser(description="Sound discovery for naming.")
    parser.add_argument("--store", type=Path, default=STORE)
    parser.add_argument("--out", type=Path, default=OUT)
    parser.add_argument("--k", type=int, default=48)
    parser.add_argument("--no-sheet", action="store_true")
    args = parser.parse_args()
    discover(args.store, args.out, args.k, not args.no_sheet)


if __name__ == "__main__":
    main()
