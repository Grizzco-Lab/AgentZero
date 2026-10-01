"""The seeded search: the player's own boxes find more of their kind.

The strict discovery keeps few Salmonids (the audit of the labelled frames:
4 to 19% of the Chums, Cohocks, Goldies, Stingers and Snatchers), so the
kinds the player boxed in the Inkspector's labeling mode
(``<annotations>/<session>/<segment>.objects.jsonl``) are looked for among
the relaxed pass's masks (:func:`agentzero.state.discover.write_pass` with
``RELAXED``): each box's crop is embedded as the masks are
(:func:`agentzero.state.discover.embed_masks`, the box as the mask), in the
same PCA space, and every candidate mask is scored by its mean cosine
similarity to the :data:`TOP` most alike boxes of a kind
(:func:`rank`). The best :data:`PER_KIND` candidates of each kind, at most
:data:`PER_ENTRY` from a segment and none within :data:`NEAR_S` of a box
of that kind (the same object), go on a yes/no sheet (``seeds.html``):
a click on a picture says yes, a second no, a third undecided; the page
saves ``seed-answers.json`` (kind -> candidate id -> true or false) and
keeps the answers in the browser meanwhile. A candidate's id is
``<entry>#<row>``, its row in that entry's ``masks.npz`` of the relaxed
pass. Kinds without boxes are listed on the sheet, with what to do.

Usage::

    uv run python -m agentzero.state.seeds --embed [--cpu]    # the boxes' embeddings
    uv run python -m agentzero.state.seeds --sheet            # the yes/no sheet
"""

import argparse
import html
import json
from pathlib import Path

import numpy as np
import torch
from torchcodec.decoders import VideoDecoder

from agentzero.state import discover as D
from agentzero.state.signals import FRAME
from agentzero.state.store import STORE, session_entry

ANNOTATIONS = Path("/home/cjr/DropboxRemote/SalmonRun/Annotations")
"""The Inkspector's object labels (the lab's ``[inspect] annotations``)."""

RELAXED = STORE.parent / "state-masks-relaxed"
OUT = STORE.parent / "state" / "seeds"

TOP = 5
"""Boxes of a kind a candidate is compared with (its most alike)."""

PER_KIND = 48
PER_ENTRY = 4
NEAR_S = 3.0


def seed_boxes(annotations: Path = ANNOTATIONS, store: Path = STORE) -> list[dict]:
    """Every box the player labelled (``by`` user or model), on a session
    segment in the store: ``class``, ``entry``, ``frame`` (the store frame
    nearest its video frame), ``box`` (store pixels), ``by``."""
    rows = []
    height, width = FRAME
    for path in sorted(annotations.glob("*/*.objects.jsonl")):
        session, stem = path.parent.name, path.name.split(".")[0]
        entry = session_entry(session, stem + ".mkv")
        if not (store / entry / "frames.mp4").is_file():
            continue
        for line in path.read_text().splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            for b in row.get("boxes", []):
                rows.append(
                    {
                        "class": b["class"],
                        "entry": entry,
                        "frame": round(row["frame"] / 3),
                        "box": [
                            b["x"] * width,
                            b["y"] * height,
                            (b["x"] + b["w"]) * width,
                            (b["y"] + b["h"]) * height,
                        ],
                        "by": b.get("by"),
                    }
                )
    return rows


@torch.no_grad()
def embed_boxes(rows: list[dict], store: Path, clusters: dict, device) -> np.ndarray:
    """float32 ``[N, PCA_DIMS]``: each box's embedding in the clusters' PCA
    space, unit length."""
    model = D.Discoverer(device)
    out = np.zeros((len(rows), len(clusters["axes"])), np.float32)
    height, width = FRAME
    by_entry: dict[str, list[int]] = {}
    for i, row in enumerate(rows):
        by_entry.setdefault(row["entry"], []).append(i)
    for name, index in by_entry.items():
        decoder = VideoDecoder(
            str(store / name / "frames.mp4"), dimension_order="NHWC", seek_mode="exact"
        )
        count = decoder.metadata.num_frames
        frames = sorted({min(rows[i]["frame"], count - 1) for i in index})
        pictures = dict(zip(frames, decoder.get_frames_at(frames).data))
        for i in index:
            picture = pictures[min(rows[i]["frame"], count - 1)].to(device)[None]
            x0, y0, x1, y1 = (round(float(v)) for v in rows[i]["box"])
            mask = torch.zeros((1, height, width), dtype=torch.bool, device=device)
            mask[
                0,
                max(0, y0) : max(y0 + 1, min(height, y1)),
                max(0, x0) : max(x0 + 1, min(width, x1)),
            ] = True
            emb = D.embed_masks(
                model, picture, mask, torch.zeros(1, dtype=torch.long, device=device)
            )
            y = (D.features(emb.cpu().numpy()) - clusters["mean"]) @ clusters["axes"].T
            out[i] = y / (np.linalg.norm(y, axis=1, keepdims=True) + 1e-6)
    return out


def rank(seeds: np.ndarray, candidates: np.ndarray, top: int = TOP) -> np.ndarray:
    """Each candidate's mean cosine similarity to its ``top`` most alike
    seeds (rows unit length)."""
    sim = torch.from_numpy(candidates) @ torch.from_numpy(seeds).T
    k = min(top, sim.shape[1])
    return sim.topk(k, dim=1).values.mean(1).numpy()


def pick(
    score: np.ndarray,
    entry: np.ndarray,
    frame: np.ndarray,
    taken: dict[int, np.ndarray],
    count: int = PER_KIND,
) -> list[int]:
    """The best scored candidates, at most :data:`PER_ENTRY` from an entry
    and none within :data:`NEAR_S` of a seed's frame in the same entry
    (``taken``: entry -> the seeds' store frames)."""
    out: list[int] = []
    per: dict[int, int] = {}
    near = round(NEAR_S * 10)
    for i in np.argsort(-score):
        e = int(entry[i])
        if per.get(e, 0) >= PER_ENTRY:
            continue
        seen = taken.get(e)
        if seen is not None and np.any(np.abs(seen - frame[i]) <= near):
            continue
        out.append(int(i))
        per[e] = per.get(e, 0) + 1
        if len(out) >= count:
            break
    return out


SHEET_SCRIPT = """
const KEY = "agentzero-seed-answers-" + document.body.dataset.run;
const STATES = ["", "yes", "no"];
let answers = {};
try { answers = JSON.parse(localStorage.getItem(KEY) || "{}"); } catch (e) {}
function show(img) {
  const got = (answers[img.dataset.kind] || {})[img.dataset.id];
  img.dataset.answer = got === true ? "yes" : got === false ? "no" : "";
}
for (const img of document.querySelectorAll("img[data-id]")) {
  show(img);
  img.addEventListener("click", () => {
    const next = STATES[(STATES.indexOf(img.dataset.answer) + 1) % 3];
    const kind = (answers[img.dataset.kind] ||= {});
    if (next === "") delete kind[img.dataset.id]; else kind[img.dataset.id] = next === "yes";
    show(img);
    try { localStorage.setItem(KEY, JSON.stringify(answers)); } catch (e) {}
  });
}
document.querySelector("#save").addEventListener("click", () => {
  const doc = { run: document.body.dataset.run, answers };
  const blob = new Blob([JSON.stringify(doc, null, 1) + "\\n"], { type: "application/json" });
  const a = document.createElement("a");
  a.href = URL.createObjectURL(blob); a.download = "seed-answers.json"; a.click();
  URL.revokeObjectURL(a.href);
});
"""

SHEET_EXTRA = """
img[data-id] { cursor: pointer; outline: 3px solid transparent; outline-offset: -3px; }
img[data-answer="yes"] { outline-color: #1f9d55; }
img[data-answer="no"] { outline-color: #c0392b; opacity: 0.45; }
.seeds img { width: 64px; height: 64px; border-radius: 4px; }
.missing { color: var(--muted); }
"""


def write_sheet(out: Path, store: Path, relaxed: Path, kinds_order: list[str]) -> Path:
    """The yes/no sheet (see the module) from ``seed-boxes.json`` and
    ``seed-embeddings.npy`` in ``out`` and the relaxed pass's masks."""
    rows = json.loads((out / "seed-boxes.json").read_text())
    seeds = np.load(out / "seed-embeddings.npy")
    masks, entry_names = D.load_pass(relaxed, store)
    y = masks["pca"].astype(np.float32)
    y /= np.linalg.norm(y, axis=1, keepdims=True) + 1e-6
    entry_index = {n: i for i, n in enumerate(entry_names)}
    kinds = sorted({r["class"] for r in rows})
    first_row = np.concatenate(
        [[0], np.cumsum(np.bincount(masks["entry"], minlength=len(entry_names)))]
    )
    cards, needed = [], {}
    chosen: dict[str, list[int]] = {}
    for kind in kinds:
        index = [i for i, r in enumerate(rows) if r["class"] == kind]
        taken: dict[int, list[int]] = {}
        for i in index:
            e = entry_index.get(rows[i]["entry"])
            if e is not None:
                taken.setdefault(e, []).append(rows[i]["frame"])
        score = rank(seeds[index], y)
        chosen[kind] = pick(
            score,
            masks["entry"],
            masks["frame"],
            {e: np.array(f) for e, f in taken.items()},
        )
        for i in chosen[kind]:
            needed.setdefault(int(masks["entry"][i]), set()).add(int(masks["frame"][i]))
        for i in index[:12]:
            e = entry_index.get(rows[i]["entry"])
            if e is not None:
                needed.setdefault(e, set()).add(rows[i]["frame"])
    pictures: dict[tuple[int, int], np.ndarray] = {}
    for e, ks in needed.items():
        decoder = VideoDecoder(
            str(store / entry_names[e] / "frames.mp4"),
            dimension_order="NHWC",
            seek_mode="exact",
        )
        count = decoder.metadata.num_frames
        ks = sorted(min(k, count - 1) for k in ks)
        for k, picture in zip(ks, decoder.get_frames_at(ks).data.numpy()):
            pictures[(e, k)] = picture
    full = np.packbits(np.ones(D.THUMB * D.THUMB, bool))
    for kind in kinds:
        index = [i for i, r in enumerate(rows) if r["class"] == kind]
        seed_html = []
        for i in index[:12]:
            e = entry_index.get(rows[i]["entry"])
            if e is None:
                continue
            k = rows[i]["frame"]
            picture = pictures.get((e, k)) if (e, k) in pictures else None
            if picture is None:
                continue
            seed_html.append(
                f'<img alt="" title="your box" src="{D.jpeg(D.crop_picture(picture, np.array(rows[i]["box"]), full, 64))}">'
            )
        crops = []
        for i in chosen[kind]:
            e, k = int(masks["entry"][i]), int(masks["frame"][i])
            picture = pictures[(e, k)]
            cid = f"{entry_names[e]}#{i - first_row[e]}"
            title = html.escape(f"{entry_names[e]}, store frame {k}")
            crops.append(
                f'<img alt="" data-kind="{html.escape(kind)}" data-id="{html.escape(cid)}" title="{title}" '
                f'src="{D.jpeg(D.crop_picture(picture, masks["box"][i], masks["thumb"][i]))}">'
            )
        cards.append(
            f"""<section class="card"><div class="head"><span class="id">{html.escape(kind)}</span>
<span class="meta">{len(index)} of your boxes (a few below); the {len(crops)} most alike things of the relaxed pass: click once for yes, twice for no</span></div>
<div class="crops seeds">{"".join(seed_html)}</div>
<div class="crops">{"".join(crops)}</div></section>"""
        )
    missing = [k for k in kinds_order if k not in kinds]
    missing_html = (
        f'<section class="card missing"><div class="head"><span class="id">No boxes yet</span></div>'
        f"<p>{html.escape(', '.join(missing))}: box a few of each in the Inkspector's labeling mode (L), "
        "then the search runs again with them.</p></section>"
        if missing
        else ""
    )
    page = f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Confirm the finds</title><style>{D.SHEET_STYLE}{SHEET_EXTRA}</style></head>
<body data-run="seeds-1">
<header><h1>Confirm the finds</h1>
<span class="note">For each kind you boxed in the Inkspector, the things of your sessions most like your boxes. Click a picture once if it is that kind (green), twice if it is not (red), a third time to leave it undecided; then save. Hover a picture for its source.</span>
<button class="primary" id="save">Save seed-answers.json</button></header>
<main>{missing_html}{"".join(cards)}</main>
<script>{SHEET_SCRIPT}</script></body></html>
"""
    path = out / "seeds.html"
    path.write_text(page)
    print(f"sheet: {path} ({path.stat().st_size / 1e6:.1f} MB)", flush=True)
    return path


KINDS = (
    "smallfry", "chum", "cohock", "snatcher", "steelhead", "flyfish", "steel_eel",
    "stinger", "maws", "scrapper", "drizzler", "fish_stick", "flipper_flopper",
    "big_shot", "slammin_lid", "goldie", "griller", "mudmouth", "gold_mudmouth",
    "chinook", "mothership", "cohozuna", "horrorboros", "megalodontia",
)  # fmt: skip
"""Every Salmonid class of the labeling mode (its classes.json names)."""


def main() -> None:
    """Command line entry point."""
    parser = argparse.ArgumentParser(
        description="The seeded search for more of a kind."
    )
    parser.add_argument("--store", type=Path, default=STORE)
    parser.add_argument("--annotations", type=Path, default=ANNOTATIONS)
    parser.add_argument("--relaxed", type=Path, default=RELAXED)
    parser.add_argument("--clusters", type=Path, default=D.OUT / "clusters.npz")
    parser.add_argument("--out", type=Path, default=OUT)
    parser.add_argument("--embed", action="store_true")
    parser.add_argument("--sheet", action="store_true")
    parser.add_argument("--cpu", action="store_true")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    if args.embed:
        device = torch.device(
            "cuda" if torch.cuda.is_available() and not args.cpu else "cpu"
        )
        rows = seed_boxes(args.annotations, args.store)
        emb = embed_boxes(rows, args.store, dict(np.load(args.clusters)), device)
        (args.out / "seed-boxes.json").write_text(json.dumps(rows) + "\n")
        np.save(args.out / "seed-embeddings.npy", emb)
        print(f"done; {len(rows)} boxes embedded", flush=True)
    if args.sheet:
        write_sheet(args.out, args.store, args.relaxed, list(KINDS))


if __name__ == "__main__":
    main()
