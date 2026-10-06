"""The detector's own boxes of the lesser Salmonids, golden eggs, Goldies
and players, grouped by how they look, for a yes/no sheet (AgentOne's gate
1, ``src/agentone/perception.md``).

Your boxes of these classes come from 15 seconds of one Smokeyard job, and
the named masks hold only their parts. The detector, trained on those boxes,
still finds some of them on other stages: its boxes at :data:`MIN_SCORE` or
more on the store frames of your training sessions and Azu's training jobs
(the held-out ones stay out: what trains is never what scores), at most
:data:`PER_ENTRY` of a class a job, 2 s apart, embedded as round 5b embeds
(DINOv2-B on the crop) and clustered per class. The tightest groups spread
over the most jobs go on a sheet of at most 30 cards
(``selfcheck.html``): yes when every picture of a group is the class, no
when not; Save writes ``selfcheck.json``. A group you say yes to becomes
labels of its class on every frame its members are on.

Usage::

    uv run python -m agentzero.detect.selfcheck --out runs/agentone/perception/selfcheck
"""

import argparse
import base64
import html
import io
import json
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw

from agentzero.detect import pseudo
from agentzero.detect import weakpoints as W
from agentzero.state.store import STORE

OUT = pseudo.OUT.parent / "selfcheck"

QUOTA = {
    "chum": 5,
    "cohock": 5,
    "snatcher": 4,
    "golden_egg": 5,
    "goldie": 4,
    "player": 5,
    "smallfry": 2,
}
"""Cards a class on the sheet (30 in all)."""

MIN_SCORE = 0.5
PER_ENTRY = 12
GAP = 20
"""Least store frames (2 s) between two boxes of a class kept from a job."""

PER_CLUSTER = 25
SHOW = 12
"""Pictures a card."""


def boxes_of(detections: list[Path]) -> list[dict]:
    """The boxes the sheet groups (see the module), each ``{"entry",
    "frame", "class", "x", "y", "w", "h", "score"}``."""
    held = pseudo.held_out_sources()
    kept: list[dict] = []
    last: dict[tuple[str, str], int] = {}
    count: dict[tuple[str, str], int] = {}
    for path in detections:
        if not path.is_file():
            continue
        for line in path.open():
            row = json.loads(line)
            entry = row["entry"]
            source = (
                f"session:{entry.split('/')[1]}"
                if entry.startswith("sessions/")
                else f"video:{entry.split('/')[0]}"
            )
            if source in held:
                continue
            for box in row["boxes"]:
                cls = box["class"]
                if cls not in QUOTA or box["score"] < MIN_SCORE:
                    continue
                key = (entry, cls)
                if (
                    row["frame"] - last.get(key, -GAP) < GAP
                    or count.get(key, 0) >= PER_ENTRY
                ):
                    continue
                last[key] = row["frame"]
                count[key] = count.get(key, 0) + 1
                kept.append({"entry": entry, "frame": row["frame"], **box})
    return kept


@torch.no_grad()
def embed(boxes: list[dict], device: torch.device) -> np.ndarray:
    """Round 5b's features of every box's crop on its store frame."""
    from torchcodec.decoders import VideoDecoder

    from agentzero.state.discover import THUMB, Fine
    from agentzero.state.signals import FRAME

    model = Fine(device)
    height, width = FRAME
    tight = np.zeros((len(boxes), 1536), np.float16)
    by_entry: dict[str, list[int]] = {}
    for i, box in enumerate(boxes):
        by_entry.setdefault(box["entry"], []).append(i)
    full = torch.ones((1, THUMB, THUMB), device=device)
    for n, (entry, rows) in enumerate(sorted(by_entry.items()), 1):
        decoder = VideoDecoder(
            str(STORE / entry / "frames.mp4"), dimension_order="NHWC", seek_mode="exact"
        )
        frames = sorted({boxes[i]["frame"] for i in rows})
        at = {k: j for j, k in enumerate(frames)}
        pictures = decoder.get_frames_at(frames).data
        xyxy = torch.tensor(
            [
                [
                    boxes[i]["x"] * width,
                    boxes[i]["y"] * height,
                    (boxes[i]["x"] + boxes[i]["w"]) * width,
                    (boxes[i]["y"] + boxes[i]["h"]) * height,
                ]
                for i in rows
            ],
            device=device,
        )
        index = torch.tensor([at[boxes[i]["frame"]] for i in rows], device=device)
        for start in range(0, len(rows), 64):
            sl = slice(start, start + 64)
            features, _ = model.embed(
                pictures.to(device),
                xyxy[sl],
                full.expand(len(xyxy[sl]), -1, -1),
                index[sl],
                1.0,
            )
            tight[rows[sl]] = features.cpu().numpy()
        if n % 20 == 0:
            print(f"embedded {n}/{len(by_entry)} jobs", file=sys.stderr, flush=True)
    return tight


def crop(picture: np.ndarray, box: dict, size: int = 160) -> Image.Image:
    """The box on its frame, a square 2.5 times its larger side (at least
    an eighth of the frame's height), outlined."""
    height, width = picture.shape[:2]
    x0, y0 = box["x"] * width, box["y"] * height
    x1, y1 = x0 + box["w"] * width, y0 + box["h"] * height
    side = max(max(x1 - x0, y1 - y0) * 2.5, 0.125 * height)
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    left, top = cx - side / 2, cy - side / 2
    image = Image.fromarray(picture).crop(
        (round(left), round(top), round(left + side), round(top + side))
    )
    image = image.resize((size, size), Image.BICUBIC)
    s = size / side
    ImageDraw.Draw(image).rectangle(
        [(x0 - left) * s, (y0 - top) * s, (x1 - left) * s, (y1 - top) * s],
        outline=(255, 40, 40),
        width=2,
    )
    return image


def crops_720(
    boxes: list[dict], rows: list[int], cache: Path | None = None
) -> dict[int, Image.Image]:
    """The crops (:func:`crop`) of the given boxes on their frames at the
    source's size (720p), the frames kept under ``cache``
    (:func:`agentzero.detect.dense.pictures_720`)."""
    from agentzero.detect.dense import pictures_720

    keys = [(boxes[i]["entry"], int(boxes[i]["frame"])) for i in rows]
    pictures = pictures_720(keys, cache, rows)
    return {i: crop(np.asarray(pictures[i]), boxes[i]) for i in rows}


def groups(boxes: list[dict], tight: np.ndarray, seed: int = 0) -> list[dict]:
    """Per class, spherical k-means of the boxes' features (the class token
    and the pooled tokens, unit length); the shown groups: the tightest of
    each class with members in 4 jobs or more, up to its :data:`QUOTA`."""
    from agentzero.state.discover import kmeans

    x = tight.astype(np.float32)
    x /= np.linalg.norm(x, axis=1, keepdims=True) + 1e-6
    classes = np.array([b["class"] for b in boxes])
    entries = np.array([b["entry"] for b in boxes])
    shown = []
    for cls, quota in QUOTA.items():
        rows = np.flatnonzero(classes == cls)
        if len(rows) < 8:
            continue
        k = max(1, round(len(rows) / PER_CLUSTER))
        centres, label, _ = kmeans(x[rows], k, seed)
        similarity = (x[rows] * centres[label]).sum(1)
        ranked = []
        for j in range(len(centres)):
            members = np.flatnonzero(label == j)
            jobs = len(set(entries[rows[members]].tolist()))
            if len(members) < 8 or jobs < 4:
                continue
            order = members[np.argsort(-similarity[members])]
            ranked.append(
                (
                    float(similarity[members].mean()),
                    {
                        "class": cls,
                        "members": rows[order].tolist(),
                        "jobs": jobs,
                        "tightness": round(float(similarity[members].mean()), 3),
                    },
                )
            )
        shown += [g for _, g in sorted(ranked, key=lambda r: -r[0])[:quota]]
    return shown


def examples(group: dict, boxes: list[dict]) -> list[int]:
    """Up to :data:`SHOW` members, the most typical first, one a job until
    every job had its turn."""
    chosen, seen = [], set()
    for limit in (1, 2, 1 << 30):
        for i in group["members"]:
            if len(chosen) >= SHOW:
                break
            entry = boxes[i]["entry"]
            if (
                i in chosen
                or sum(1 for c in chosen if boxes[c]["entry"] == entry) >= limit
            ):
                continue
            chosen.append(i)
            seen.add(entry)
    return chosen


def sheet(out: Path, boxes: list[dict], shown: list[dict]) -> Path:
    """The yes/no sheet (see the module), its pictures from the 720p
    source."""
    from agentzero.detect.check import STYLE

    picks = [examples(group, boxes) for group in shown]
    crops = crops_720(boxes, sorted({i for p in picks for i in p}), out / "pictures")
    cards_html, cards = [], []
    for k, (group, picked) in enumerate(zip(shown, picks, strict=True)):
        tiles = []
        for i in picked:
            buf = io.BytesIO()
            crops[i].save(buf, "JPEG", quality=88)
            tiles.append(
                f'<img alt="" src="data:image/jpeg;base64,{base64.b64encode(buf.getvalue()).decode()}">'
            )
        name = group["class"].replace("_", " ")
        cards.append(
            {
                "id": k,
                "class": group["class"],
                "members": len(group["members"]),
                "jobs": group["jobs"],
                "boxes": [
                    {
                        key: boxes[i][key]
                        for key in (
                            "entry",
                            "frame",
                            "class",
                            "x",
                            "y",
                            "w",
                            "h",
                            "score",
                        )
                    }
                    for i in group["members"]
                ],
            }
        )
        cards_html.append(
            f"""<section class="card" data-id="{k}">
  <div class="head"><span class="id">#{k + 1}</span><span class="tag you">{html.escape(name)}</span>
    <span class="meta">{len(group["members"])} boxes in {group["jobs"]} jobs, these {len(picked)} the most typical</span></div>
  <div class="tiles">{"".join(tiles)}</div>
  <div class="answer"><span>Is every red box a {html.escape(name)}?</span>
    <label class="wrong"><input type="radio" name="answer-{k}" value="yes"> Yes</label>
    <label class="wrong"><input type="radio" name="answer-{k}" value="no"> No</label>
    <input type="text" name="note" placeholder="What they are instead (optional)"></div>
</section>"""
        )
    note = (
        f"{len(cards)} groups of boxes the detector drew on your training sessions and Azu's training "
        "jobs, each a class it learned from your 15-second Smokeyard clip, grouped by how they look. "
        "Yes when every red box of a card is the class written on it, no when any is not (say what in "
        "the note). A yes makes all the group's boxes labels, on many stages. Your answers stay in "
        "this browser; Save writes selfcheck.json."
    )
    script = W.YES_NO_SCRIPT.replace("%CARDS%", json.dumps(cards)).replace(
        "agentone-weak-aim-", "agentone-selfcheck-"
    )
    page = f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Detector's boxes</title><style>{STYLE}
.tiles {{ display: flex; flex-wrap: wrap; gap: 4px; }}
.tiles img {{ width: 160px; height: 160px; border-radius: 4px; }}
.answer {{ display: flex; gap: 14px; align-items: center; flex-wrap: wrap; margin-top: 8px; }}
.answer input[type=text] {{ max-width: 360px; }}</style></head>
<body data-file="selfcheck.json" data-run="selfcheck-0">
<header><h1>Detector's boxes</h1><span class="note">{html.escape(note)}</span>
<span class="count" id="count"></span>
<button class="primary" id="save">Save selfcheck.json</button></header>
<main>{"".join(cards_html)}
</main>
<script>{script}</script></body></html>
"""
    path = out / "selfcheck.html"
    path.write_text(page)
    return path


def main() -> None:
    """Command line entry point."""
    parser = argparse.ArgumentParser(
        description="The detector's own boxes, grouped, for a yes/no sheet."
    )
    parser.add_argument("--out", type=Path, default=OUT)
    parser.add_argument(
        "--detections",
        type=Path,
        nargs="+",
        default=[W.OUT / "aim-detections.jsonl", W.OUT / "aim-detections-azu.jsonl"],
    )
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    boxes = boxes_of(args.detections)
    print(
        "boxes:",
        {c: sum(1 for b in boxes if b["class"] == c) for c in QUOTA},
        file=sys.stderr,
    )
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cache = args.out / "features.npy"
    if cache.is_file() and len(np.load(cache)) == len(boxes):
        tight = np.load(cache)
    else:
        tight = embed(boxes, device)
        np.save(cache, tight)
    shown = groups(boxes, tight)
    path = sheet(args.out, boxes, shown)
    print(f"done; {len(shown)} cards: {path}")


if __name__ == "__main__":
    main()
