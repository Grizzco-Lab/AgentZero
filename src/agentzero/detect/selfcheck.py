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
labels of its class on every frame its members are on (:func:`labels`,
``--answers``): the frame decoded once at the source's size, each yes
box a label (``by: selfcheck``) and the other things a detector finds there
(``--checkpoint``, score :data:`IGNORE_SCORE` or more) ignore regions of
their class, as the pseudo-boxes' frames have them
(:mod:`agentzero.detect.pseudo`), in a folder training takes with
``--pseudo``. Every such frame trains: the sheet's boxes come from training
sessions and jobs only.

Usage::

    uv run python -m agentzero.detect.selfcheck --out runs/agentone/perception/selfcheck
    uv run python -m agentzero.detect.selfcheck --answers ~/Downloads/selfcheck.json \
        --checkpoint runs/agentone/perception/det-b/last \
        --out runs/agentone/perception/selfcheck-labels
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

IGNORE_SCORE = 0.2
"""Least score of a detector's box that makes an ignore region on a
labelled frame."""


def boxes_of(
    detections: list[Path],
    quota: dict[str, int] = QUOTA,
    min_score: float = MIN_SCORE,
    exclude: set[tuple[str, str]] | None = None,
) -> list[dict]:
    """The boxes the sheet groups (see the module), each ``{"entry",
    "frame", "class", "x", "y", "w", "h", "score"}``: of ``quota``'s
    classes, at ``min_score`` or more, none of a class in a job ``exclude``
    holds (an earlier sheet showed that class there)."""
    held = pseudo.held_out_sources()
    exclude = exclude or set()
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
                if cls not in quota or box["score"] < min_score:
                    continue
                key = (entry, cls)
                if key in exclude:
                    continue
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


def groups(
    boxes: list[dict], tight: np.ndarray, seed: int = 0, quota: dict[str, int] = QUOTA
) -> list[dict]:
    """Per class, spherical k-means of the boxes' features (the class token
    and the pooled tokens, unit length); the shown groups: the tightest of
    each class with members in 4 jobs or more, up to its ``quota``."""
    from agentzero.state.discover import kmeans

    x = tight.astype(np.float32)
    x /= np.linalg.norm(x, axis=1, keepdims=True) + 1e-6
    classes = np.array([b["class"] for b in boxes])
    entries = np.array([b["entry"] for b in boxes])
    shown = []
    for cls, wanted in quota.items():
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
        shown += [g for _, g in sorted(ranked, key=lambda r: -r[0])[:wanted]]
    return shown


def answered(paths: list[Path]) -> set[tuple[str, str]]:
    """``(entry, class)`` of every box earlier sheets showed in a card: their
    saved answers, or the pages themselves while unanswered."""
    import re

    found = set()
    for path in paths:
        text = path.read_text()
        if path.suffix == ".html":
            cards = json.loads(
                re.search(r"const CARDS = (\[.*?\]);\n", text, re.DOTALL).group(1)
            )
        else:
            cards = json.loads(text)["cards"]
        for card in cards:
            found |= {(b["entry"], b["class"]) for b in card["boxes"]}
    return found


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


TICK_SCRIPT = """
document.querySelectorAll(".tiles img").forEach((tile) => tile.addEventListener("click", () => {
  tile.classList.toggle("off");
  document.dispatchEvent(new Event("change"));
}));
const plainCollect = collect;
collect = function () {
  const got = plainCollect();
  for (const card of got.cards) {
    const el = document.querySelector(`.card[data-id="${card.id}"]`);
    card.wrong = [...el.querySelectorAll(".tiles img.off")].map((t) => Number(t.dataset.k));
  }
  return got;
};
try {
  const saved = JSON.parse(localStorage.getItem(KEY) || "null");
  if (saved) for (const card of saved.cards) for (const k of card.wrong || [])
    document.querySelector(`.card[data-id="${card.id}"] img[data-k="${k}"]`)?.classList.add("off");
} catch (e) {}
"""
"""With ``ticks``: a click on a picture marks it wrong (``wrong``: the
card's box indexes), so a group with a few wrong pictures still gives the
rest."""


def sheet(
    out: Path,
    boxes: list[dict],
    shown: list[dict],
    file: str = "selfcheck.json",
    ticks: bool = False,
    note: str | None = None,
) -> Path:
    """The yes/no sheet (see the module), its pictures from the 720p
    source; with ``ticks`` each picture can be marked wrong
    (:data:`TICK_SCRIPT`)."""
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
                f'<img alt="" data-k="{group["members"].index(i)}" '
                f'src="data:image/jpeg;base64,{base64.b64encode(buf.getvalue()).decode()}">'
            )
        name = group["class"].replace("_", " ")
        cards.append(
            {
                "id": k,
                "class": group["class"],
                "members": len(group["members"]),
                "jobs": group["jobs"],
                "shown": [group["members"].index(i) for i in picked],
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
    if ticks and note is None:
        note = (
            f"{len(cards)} groups of boxes the detector drew on your training sessions and Azu's "
            "training jobs, grouped by how they look. Yes when every red box of a card is the class "
            "written on it (or the part its boxes hold: a Scrapper's front plate, a Steel Eel's head). "
            "Click a picture whose box is wrong to mark it: a yes then keeps the rest of the group, a "
            "no keeps the pictures you left unmarked. Your answers stay in this browser; Save writes "
            f"{file}."
        )
    note = note or (
        f"{len(cards)} groups of boxes the detector drew on your training sessions and Azu's training "
        "jobs, each a class it learned from your 15-second Smokeyard clip, grouped by how they look. "
        "Yes when every red box of a card is the class written on it, no when any is not (say what in "
        "the note). A yes makes all the group's boxes labels, on many stages. Your answers stay in "
        f"this browser; Save writes {file}."
    )
    script = W.YES_NO_SCRIPT.replace("%CARDS%", json.dumps(cards)).replace(
        "agentone-weak-aim-", "agentone-selfcheck-"
    )
    if ticks:
        script = script.replace("function collect()", "let collect = function ()", 1)
        script += TICK_SCRIPT
    page = f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Detector's boxes</title><style>{STYLE}
.tiles {{ display: flex; flex-wrap: wrap; gap: 4px; }}
.tiles img {{ width: 160px; height: 160px; border-radius: 4px; }}
.answer {{ display: flex; gap: 14px; align-items: center; flex-wrap: wrap; margin-top: 8px; }}
.answer input[type=text] {{ max-width: 360px; }}
.tiles img.off {{ opacity: 0.35; outline: 3px solid var(--bad); }}</style></head>
<body data-file="{file}" data-run="{Path(file).stem}-0">
<header><h1>Detector's boxes</h1><span class="note">{html.escape(note)}</span>
<span class="count" id="count"></span>
<button class="primary" id="save">Save {file}</button></header>
<main>{"".join(cards_html)}
</main>
<script>{script}</script></body></html>
"""
    path = out / f"{Path(file).stem}.html"
    path.write_text(page)
    return path


def kept_boxes(card: dict) -> list[dict]:
    """The boxes of an answered card that become labels: a yes keeps every
    box but the pictures marked wrong; a no with pictures marked wrong keeps
    the other pictures shown (each looked at), a plain no nothing."""
    wrong = set(card.get("wrong") or [])
    if card.get("answer") == "yes":
        return [b for i, b in enumerate(card["boxes"]) if i not in wrong]
    if card.get("answer") == "no" and wrong:
        shown = set(card.get("shown") or []) - wrong
        return [b for i, b in enumerate(card["boxes"]) if i in shown]
    return []


def wrong_boxes(card: dict) -> list[dict]:
    """The boxes of an answered card's pictures marked wrong: not its class
    (what they are, nobody said)."""
    wrong = set(card.get("wrong") or [])
    return [b for i, b in enumerate(card["boxes"]) if i in wrong]


def labels(answers: list[dict], out: Path, checkpoint: Path) -> list[dict]:
    """The training frames of the answered cards of saved sheets (``cards``
    with ``answer`` and ``boxes``; :func:`kept_boxes`, and
    :func:`wrong_boxes` as negatives), their pictures under ``out``, in the
    pseudo-boxes' manifest format
    (:func:`agentzero.detect.pseudo.write_manifest`)."""
    return frames_of_boxes(
        [box | {"by": "selfcheck"} for card in answers for box in kept_boxes(card)],
        out,
        checkpoint,
        [box for card in answers for box in wrong_boxes(card)],
    )


@torch.no_grad()
def frames_of_boxes(
    boxes: list[dict],
    out: Path,
    checkpoint: Path,
    negatives: list[dict] | None = None,
) -> list[dict]:
    """Training frames of labels on store frames (``entry``, ``frame``,
    ``class``, ``x``, ``y``, ``w``, ``h``, ``by``): each frame decoded once
    at the source's size under ``out``, its labels, and the other things a
    detector finds there (``checkpoint``, :data:`IGNORE_SCORE` or more) as
    ignore regions of their class; frames of held-out sources left out.
    ``negatives`` (boxes a person said are not their class) make ignore
    regions of every class but theirs, so their class learns them as
    background there."""
    from torchvision.ops import box_iou

    from agentzero.detect.check import one_a_place
    from agentzero.detect.data import SMALL
    from agentzero.detect.dense import pictures_720
    from agentzero.detect.model import Detector

    by_frame: dict[tuple[str, int], list[dict]] = {}
    for box in boxes:
        by_frame.setdefault((box["entry"], int(box["frame"])), []).append(box)
    not_this: dict[tuple[str, int], list[dict]] = {}
    for box in negatives or []:
        key = (box["entry"], int(box["frame"]))
        not_this.setdefault(key, []).append(box)
        by_frame.setdefault(key, [])
    keys = sorted(by_frame)
    rows = list(range(len(keys)))
    pictures = pictures_720(keys, out / "frames", rows)
    detector = Detector(checkpoint)
    detector.load("cuda" if torch.cuda.is_available() else "cpu")
    held = pseudo.held_out_sources()
    frames = []
    for row, (entry, frame) in zip(rows, keys, strict=True):
        source = (
            f"session:{entry.split('/')[1]}"
            if entry.startswith("sessions/")
            else f"video:{entry.split('/')[0]}"
        )
        if source in held:
            continue
        image = pictures[row]
        found = one_a_place(
            detector.detect(
                torch.from_numpy(np.asarray(image).copy()).permute(2, 0, 1)[None],
                IGNORE_SCORE,
            )[0]
        )

        def xyxy(b: dict) -> list[float]:
            return [b["x"], b["y"], b["x"] + b["w"], b["y"] + b["h"]]

        mine = [
            {k: b[k] for k in ("class", "x", "y", "w", "h", "by")}
            for b in by_frame[(entry, frame)]
        ]
        have = torch.tensor([xyxy(b) for b in mine]).reshape(-1, 4)
        nots = not_this.get((entry, frame), [])
        ignore, spare = [], []
        for box in found:
            here = torch.tensor([xyxy(box)])
            if len(have) and box_iou(here, have).max() >= 0.5:
                continue
            if any(
                n["class"] == box["class"]
                and box_iou(here, torch.tensor([xyxy(n)]))[0, 0] >= 0.5
                for n in nots
            ):
                continue
            ignore.append([box["x"], box["y"], box["w"], box["h"]])
            spare.append("small" if box["class"] in SMALL else [box["class"]])
        for n in nots:
            ignore.append([n["x"], n["y"], n["w"], n["h"]])
            spare.append([c for c in detector.classes if c != n["class"]])
        frames.append(
            {
                "entry": entry,
                "frame": frame,
                "source": source,
                "split": "train",
                "size": list(image.size),
                "picture": f"frames/{entry}/{frame:05d}.jpg",
                "boxes": mine,
                "ignore": ignore,
                "spare": spare,
            }
        )
    return frames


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
    parser.add_argument(
        "--quota",
        nargs="+",
        default=[],
        help="CLASS=CARDS for each class to show (default: the lesser Salmonids, eggs, players)",
    )
    parser.add_argument("--min-score", type=float, default=MIN_SCORE)
    parser.add_argument(
        "--exclude",
        type=Path,
        nargs="*",
        default=[],
        help="answered sheets: no class is shown again in a job where they showed it",
    )
    parser.add_argument(
        "--file", default="selfcheck.json", help="what the page saves (and its name)"
    )
    parser.add_argument(
        "--ticks", action="store_true", help="each picture can be marked wrong"
    )
    parser.add_argument(
        "--answers",
        type=Path,
        nargs="+",
        help="saved sheets (selfcheck.json): write their yes cards as labels",
    )
    parser.add_argument(
        "--checkpoint",
        type=Path,
        help="with --answers: the detector whose other boxes are ignore regions",
    )
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    if args.answers:
        cards = [
            c for path in args.answers for c in json.loads(path.read_text())["cards"]
        ]
        frames = labels(cards, args.out, args.checkpoint)
        pseudo.write_manifest(frames, args.out / "pseudo.jsonl")
        count = sum(len(f["boxes"]) for f in frames)
        print(
            f"done; {count} labels on {len(frames)} frames: {args.out / 'pseudo.jsonl'}"
        )
        return
    quota = (
        {c: int(n) for c, n in (q.split("=") for q in args.quota)}
        if args.quota
        else QUOTA
    )
    boxes = boxes_of(args.detections, quota, args.min_score, answered(args.exclude))
    print(
        "boxes:",
        {c: sum(1 for b in boxes if b["class"] == c) for c in quota},
        file=sys.stderr,
    )
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cache = args.out / f"{Path(args.file).stem}-features.npy"
    if cache.is_file() and len(np.load(cache)) == len(boxes):
        tight = np.load(cache)
    else:
        tight = embed(boxes, device)
        np.save(cache, tight)
    shown = groups(boxes, tight, quota=quota)
    path = sheet(args.out, boxes, shown, args.file, args.ticks)
    print(f"done; {len(shown)} cards: {path}")


if __name__ == "__main__":
    main()
