"""Pseudo-boxes: the masks the player named on the naming sheets, as weak
labels for the detector beside his own boxes.

The store-wide pass (:func:`agentzero.state.discover.write_pass`, relaxed
filters) found SAM 2's masks on the store's frames (every 2 s of the
player's sessions, every few seconds of Azu's store jobs), and the naming
rounds gave them names (:func:`agentzero.state.classes.relaxed_mask_groups`).
A mask's box is a free label, but looking at real crops (AgentOne's
``perception.md``) showed what it is worth:

- rounds 1 to 3 named whole clusters seen at 448 x 252: their lesser
  Salmonids, eggs, baskets and own character are mostly *parts* (a Cohock's
  hat, the egg on a back, a basket's base, a Brella's canopy), and some
  names are wrong as a whole (round 1's "Fish Stick" is the stages' wooden
  posts, "golden egg" holds the stream overlays' player icons);
- round 5b named sub-groups of about 30 masks re-cropped from the 720p
  video: right for most masks of a group, wrong for some, and a mask's
  similarity to its sub-group's centre in round 5b's features tells them
  apart: wrong masks lie lower.

So the labels are round 5b's masks of :data:`PSEUDO_CLASSES` at round 5b
similarity :data:`MIN_FINE_SIMILARITY` or more. Every other mask that may
be one of the detector's things (:data:`SPARE`: a Chum, an egg, a player,
a boss under the similarity, a mask nobody named) is an **ignore region**,
a thing the frame holds without a label.
Training does not push a prediction that covers one towards background for
the classes it may be (:data:`SPARE`, :mod:`agentzero.detect.loss`), and
evaluation does not count it as a false detection
(:func:`agentzero.detect.metrics.evaluate`); the background around them
(and the frames' objects SAM 2 never found) stays background.

**Frames.** Every pass frame with a label (one of :data:`ALONGSIDE` only
beside another), decoded once from the source
video at its own size (720p, the early sessions 360p; a stream's game region
cut out) and kept as JPEG under ``<cache>/<entry>/<store frame>.jpg``
(:func:`decode`). A box is a fraction of that picture, as in the studio's
label files.

**Split.** By session and by video, as the policies are held out: the
sessions of ``splits.json``'s ``val``, Azu's held-out videos
(``runs/events/val-azu-videos.txt``) and the sessions whose people's boxes
the detector holds out (:data:`USER_HELD_OUT`) are held out (``val``), the
rest trains. The policies' test video (KD6OO2oZyxA) is not in the store: the
perception check page shows it.

``pseudo.jsonl`` (:func:`write_manifest`): per frame ``{"entry", "frame",
"source", "split", "size", "picture", "boxes": [{"class", "x", "y", "w",
"h", "by": "pseudo", "score"}], "ignore": [[x, y, w, h], ...]}``, ``score``
the round 5b similarity.

Usage::

    uv run python -m agentzero.detect.pseudo manifest   # runs/agentone/perception/data
    uv run python -m agentzero.detect.pseudo decode     # (--out another folder)
"""

import argparse
import json
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np

from agentzero.state.store import STORE

RUNS = STORE.parent
RELAXED = RUNS / "state-masks-relaxed"
DISCOVER = RUNS / "state" / "discover"
OUT = RUNS / "agentone" / "perception" / "data"

PSEUDO_CLASSES = {
    "Scrapper": "scrapper",
    "Steelhead": "steelhead",
    "Steel Eel": "steel_eel",
    "Flyfish": "flyfish",
    "Big Shot cannon": "big_shot_cannon",
    "Drizzler": "drizzler",
    "Stinger": "stinger",
    "Flipper-Flopper": "flipper_flopper",
    "Slammin' Lid": "slammin_lid",
    "Griller": "griller",
    "Mudmouth": "mudmouth",
    "Fish Stick": "fish_stick",
    "basket": "basket",
    "own character": "player",
    "own character with a roller": "player",
    "character with hydra": "player",
}
"""Round 5b's groups that label a detector class (``classes.json``'s
names). Not the Maws: you found the detector's Maws were none (the
weak-point aim sheet, 2 October), and of the nine labels only five were a
rising mouth; its labels are rebuilt from the frames around bomb throws
(:mod:`agentzero.detect.weakpoints`). What their boxes hold, from the crops: a Scrapper's front plate, a
Steelhead's body, a Steel Eel's head and driver, a Flyfish's launchers, a
Stinger's stack of pots, the Fish Stick's pillar, a Slammin' Lid's lid, a
basket from any side, the player's own character (or a teammate)."""

SPARE = {
    "Chum": ["chum"],
    "Cohock": ["cohock"],
    "cohock's pan (enemies weapon)": ["cohock"],
    "hair of cohock": ["cohock"],
    "Snatcher": ["snatcher"],
    "golden egg": ["golden_egg"],
    "basket": ["basket"],
    "own character": ["player", "dead_player"],
    "own character carrying an egg": ["player", "dead_player"],
    "own character with a roller": ["player", "dead_player"],
    "character with hydra": ["player", "dead_player"],
    "Maws": "small",
}
"""The classes an unlabeled mask of a named group may be (an ignore region
spares only those, :mod:`agentzero.detect.loss`): its own class for the
lesser Salmonids, eggs, the basket and the players (their masks are mostly
parts, so no labels), the boss's for a boss's mask under
:data:`MIN_FINE_SIMILARITY`. A mask nobody named (mixed, junk, or alike to
no group) may be anything small (``"small"``,
:data:`agentzero.detect.data.SMALL`), or any class (None) when it is in
round 5b's pool, among the bosses. Every other named group, the stage's
things, power eggs, names and shadows included, is background: when every
thing was an ignore region of every class, the detector called stage
crates Scrappers and Chums Steelheads (the check page: 16 of 21 Scrapper
boxes and 6 of 8 Steelhead boxes wrong)."""

ALONGSIDE = {"player"}
"""Classes that bring a frame in only beside another class: the own
character is in every frame, always at the same place, and each frame read
costs about 6 MB of Dropbox reads (the pool's churn)."""

MIN_FINE_SIMILARITY = 0.74
"""Least similarity of a mask to its round 5b sub-group's centre for it to
be a label. On the crops checked by eye (Steelhead, Scrapper, Drizzler,
Maws), the 29 wrong masks lay at 0.51 to 0.90 (median 0.70), the 49 right
ones at 0.60 to 0.89 (median 0.78): 0.74 keeps 84% of the right and 21% of
the wrong ones."""

JPEG_QUALITY = 93


USER_HELD_OUT = ("2026-09-25_13-06-16", "2026-09-25_11-26-22")
"""The sessions whose people's boxes the detector holds out
(:func:`agentzero.detect.data.split_frames` picks them too): the only ones
off the 15-second Smokeyard clip the rest come from. Their pseudo-boxes are
held out with them."""


def held_out_sources(root: Path = STORE.parents[1]) -> set[str]:
    """``session:<id>`` and ``video:<id>`` of what the policies hold out
    (``splits.json``'s ``val`` sessions and
    ``runs/events/val-azu-videos.txt``) and :data:`USER_HELD_OUT`."""
    held = {f"session:{s}" for s in USER_HELD_OUT}
    splits = root / "splits.json"
    if splits.is_file():
        held |= {
            f"session:{part['session']}"
            for part in json.loads(splits.read_text()).get("val", [])
        }
    videos = RUNS / "events" / "val-azu-videos.txt"
    if videos.is_file():
        held |= {
            f"video:{line.strip()}"
            for line in videos.read_text().splitlines()
            if line.strip()
        }
    return held


def source_of(meta: dict, name: str) -> str:
    """``session:<id>`` or ``video:<YouTube id>`` of a store entry."""
    if meta.get("kind") == "session":
        return f"session:{meta['session']}"
    return f"video:{Path(meta['video']).stem or name.split('/')[0]}"


def five_b_similarity(
    relaxed: Path = RELAXED, out: Path = DISCOVER
) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """Per entry of the relaxed pass, the rows of its masks in round 5b's
    pool and their similarity to their sub-group's centre."""
    from agentzero.state.discover import round_four_pool

    five = np.load(out / "clusters-5b.npz")
    pool, names = round_four_pool(relaxed, relaxed, out)
    count = len(pool["frame"])
    similarity = np.full(count, np.nan, np.float32)
    inside = five["rows"] < count
    similarity[five["rows"][inside]] = five["similarity"][inside]
    found = {}
    for e in np.unique(pool["entry"]):
        rows = np.flatnonzero(pool["entry"] == e)
        found[names[e]] = (pool["row"][rows], similarity[rows])
    return found


def fraction(box: np.ndarray, width: float, height: float) -> list[float]:
    """A store box ``x0, y0, x1, y1`` as ``x, y, w, h`` fractions."""
    x0, y0, x1, y1 = (float(v) for v in box)
    return [
        round(x0 / width, 5),
        round(y0 / height, 5),
        round((x1 - x0) / width, 5),
        round((y1 - y0) / height, 5),
    ]


def build(
    relaxed: Path = RELAXED,
    out: Path = DISCOVER,
    store: Path = STORE,
    min_similarity: float = MIN_FINE_SIMILARITY,
) -> list[dict]:
    """The manifest's frames (see the module), without ``picture`` and
    ``size``, which :func:`decode` adds."""
    from agentzero.state.classes import relaxed_mask_groups
    from agentzero.state.signals import FRAME

    found, groups = relaxed_mask_groups(
        relaxed,
        out,
        out / "object-names-3.json",
        names4_path=out / "object-names-4.json",
        names5b_path=out / "object-names-5b.json",
    )
    names = [g["name"] for g in groups]
    label = np.array([PSEUDO_CLASSES.get(n, "") for n in names] + [""], dtype=object)
    similarity = five_b_similarity(relaxed, out)
    held = held_out_sources()
    height, width = FRAME
    frames = []
    for path, data, group in found:
        name = path.parent.relative_to(relaxed).as_posix()
        if not len(data["frame"]):
            continue
        meta = json.loads((store / name / "meta.json").read_text())
        source = source_of(meta, name)
        score = np.full(len(group), np.nan, np.float32)
        rows, sims = similarity.get(name, ((), ()))
        score[np.asarray(rows, np.int64)] = sims
        cls = label[group]  # group -1 indexes the "" at the end
        positive = (cls != "") & (score >= min_similarity)
        in_pool = ~np.isnan(score)
        spare = [
            spare_of(names[g] if g >= 0 else None, cls[i], bool(in_pool[i]))
            for i, g in enumerate(group)
        ]
        alone = np.isin(cls, list(ALONGSIDE))
        for k in np.unique(data["frame"][positive & ~alone]):
            at = data["frame"] == k
            regions = [
                i for i in np.flatnonzero(at & ~positive) if spare[i] is not False
            ]
            boxes = [
                {
                    "class": cls[i],
                    **dict(
                        zip(
                            "xywh", fraction(data["box"][i], width, height), strict=True
                        )
                    ),
                    "by": "pseudo",
                    "score": round(float(score[i]), 3),
                }
                for i in np.flatnonzero(at & positive)
            ]
            frames.append(
                {
                    "entry": name,
                    "frame": int(k),
                    "source": source,
                    "split": "val" if source in held else "train",
                    "boxes": boxes,
                    "ignore": [
                        fraction(data["box"][i], width, height) for i in regions
                    ],
                    "spare": [spare[i] for i in regions],
                }
            )
    return frames


def spare_of(
    group: str | None, cls: str, in_pool: bool
) -> list[str] | str | None | bool:
    """What an unlabeled mask may be (:data:`SPARE`): a list of classes,
    ``"small"``, None for any class, or False when it is background."""
    if group is None:
        return None if in_pool else "small"
    if group in SPARE:
        return SPARE[group]
    if cls and in_pool:
        return [cls]
    return False


def picture_path(cache: Path, entry: str, frame: int) -> Path:
    return cache / "frames" / entry / f"{frame:05d}.jpg"


def decode(frames: list[dict], cache: Path, store: Path = STORE, log=print) -> int:
    """Decode the frames not yet cached, at the source's size, and fill in
    each frame's ``picture`` (relative to ``cache``) and ``size``
    (``[width, height]``). Returns how many were decoded."""
    from PIL import Image

    from agentzero.state.discover import source_frames

    by_entry: dict[str, list[dict]] = {}
    for frame in frames:
        by_entry.setdefault(frame["entry"], []).append(frame)
    done, started = 0, time.time()
    for n, (entry, group) in enumerate(sorted(by_entry.items()), 1):
        group.sort(key=lambda f: f["frame"])
        missing = [
            f for f in group if not picture_path(cache, entry, f["frame"]).is_file()
        ]
        if missing:
            pictures = source_frames(store, entry, [f["frame"] for f in missing])
            for frame, picture in zip(missing, pictures, strict=True):
                path = picture_path(cache, entry, frame["frame"])
                path.parent.mkdir(parents=True, exist_ok=True)
                part = path.with_suffix(".part.jpg")
                Image.fromarray(picture).save(part, "JPEG", quality=JPEG_QUALITY)
                part.replace(path)
                done += 1
        for frame in group:
            path = picture_path(cache, entry, frame["frame"])
            with Image.open(path) as image:
                frame["size"] = list(image.size)
            frame["picture"] = path.relative_to(cache).as_posix()
        log(
            f"step {n}/{len(by_entry)} {entry}: {len(missing)} decoded, "
            f"{done} in {time.time() - started:.0f} s"
        )
    return done


def write_manifest(frames: list[dict], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    part = path.with_suffix(".part")
    with part.open("w") as file:
        for frame in frames:
            file.write(json.dumps(frame, ensure_ascii=False) + "\n")
    part.replace(path)


def read_manifest(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def counts(frames: list[dict]) -> dict[str, Counter]:
    """Boxes per class and split."""
    found: dict[str, Counter] = {"train": Counter(), "val": Counter()}
    for frame in frames:
        found[frame["split"]].update(box["class"] for box in frame["boxes"])
    return found


SELF_CLASSES = (
    "smallfry",
    "chum",
    "cohock",
    "snatcher",
    "golden_egg",
    "goldie",
    "player",
)
"""The classes the detector labels itself on the pseudo-boxes' training
frames (:func:`add_detections`): your boxes of them come from 15 seconds of
one Smokeyard job, the masks hold only their parts."""

SELF_SCORE = 0.6
"""Least score of a detection that becomes a label; one from
:data:`SELF_LOW` up stays an ignore region of its class."""

SELF_LOW = 0.2


def detect_frames(frames: list[dict], cache: Path, checkpoint: Path) -> list[dict]:
    """A detector's boxes (score :data:`SELF_LOW` or more, one a place) on
    the manifest's training frames: ``{"entry", "frame", "boxes"}`` each."""
    import torch
    from PIL import Image

    from agentzero.detect.check import one_a_place
    from agentzero.detect.model import Detector

    detector = Detector(checkpoint)
    detector.load("cuda" if torch.cuda.is_available() else "cpu")
    torch.set_grad_enabled(False)
    found = []
    for frame in frames:
        if frame["split"] != "train":
            continue
        with Image.open(cache / frame["picture"]) as image:
            picture = torch.from_numpy(np.asarray(image.convert("RGB")).copy())
        boxes = detector.detect(picture.permute(2, 0, 1)[None], SELF_LOW)[0]
        found.append(
            {
                "entry": frame["entry"],
                "frame": frame["frame"],
                "boxes": one_a_place(boxes),
            }
        )
    return found


def add_detections(frames: list[dict], detections: list[dict]) -> int:
    """Merge a detector's boxes of :data:`SELF_CLASSES` into the training
    frames: from :data:`SELF_SCORE` a label (``by: detector``, its score),
    below it an ignore region of its class; none where a label already
    lies (IoU 0.5). Returns the labels added."""
    import torch
    from torchvision.ops import box_iou

    by_key = {(d["entry"], d["frame"]): d["boxes"] for d in detections}
    added = 0
    for frame in frames:
        found = by_key.get((frame["entry"], frame["frame"]))
        if not found:
            continue

        def xyxy(b):
            return [b["x"], b["y"], b["x"] + b["w"], b["y"] + b["h"]]

        have = torch.tensor([xyxy(b) for b in frame["boxes"]]).reshape(-1, 4)
        for box in found:
            if box["class"] not in SELF_CLASSES:
                continue
            here = torch.tensor([xyxy(box)])
            if len(have) and box_iou(here, have).max() >= 0.5:
                continue
            if box["score"] >= SELF_SCORE:
                frame["boxes"].append({**box, "by": "detector"})
                have = torch.cat([have, here])
                added += 1
            else:
                frame["ignore"].append([box["x"], box["y"], box["w"], box["h"]])
                frame.setdefault("spare", []).append([box["class"]])
    return added


NAMED_CLASSES = ("golden_egg", "basket")
"""Classes whose detections become labels on a training frame where they
cover a mask you named so (:func:`add_named`). Checked by eye on 24 random
crops each of det-b's boxes (score 0.2 or more) on the training frames:
golden eggs 20 right (the others two eggs in one box, or an egg on a
back), baskets 22; Chums, Cohocks and players about half (the names of
rounds 1 to 3 hold their parts, ink and the HUD), so they stay out."""

NAMED_LOW = 0.3
"""Least score of a detection :func:`add_named` takes."""

EGG_ASPECT = (0.7, 1.4)
"""A golden egg's box is about square in pixels: wider or taller holds two."""


def add_named(
    frames: list[dict],
    detections: list[dict],
    classes: tuple[str, ...] = NAMED_CLASSES,
    low: float = NAMED_LOW,
) -> int:
    """Labels from a detector's boxes on the training frames (``by:
    named``, its score): a box of ``classes`` at ``low`` or more that covers
    a mask you named its class (an ignore region sparing that class,
    :data:`SPARE`), a golden egg only about square (:data:`EGG_ASPECT`),
    none where a label already lies (IoU 0.5). Returns the labels added."""
    import torch
    from torchvision.ops import box_iou

    from agentzero.detect.metrics import covers

    def xyxy(b):
        return [b[0], b[1], b[0] + b[2], b[1] + b[3]]

    by_key = {(d["entry"], d["frame"]): d["boxes"] for d in detections}
    added = 0
    for frame in frames:
        found = by_key.get((frame["entry"], frame["frame"]))
        if frame["split"] != "train" or not found:
            continue
        width, height = frame["size"]
        spare = frame.get("spare", [])
        have = torch.tensor(
            [xyxy([b["x"], b["y"], b["w"], b["h"]]) for b in frame["boxes"]]
        ).reshape(-1, 4)
        for box in found:
            cls = box["class"]
            if cls not in classes or box["score"] < low:
                continue
            here = torch.tensor([xyxy([box["x"], box["y"], box["w"], box["h"]])])
            if len(have) and box_iou(here, have).max() >= 0.5:
                continue
            aspect = box["w"] * width / max(1e-6, box["h"] * height)
            if cls == "golden_egg" and not EGG_ASPECT[0] <= aspect <= EGG_ASPECT[1]:
                continue
            named = [
                xyxy(region)
                for k, region in enumerate(frame["ignore"])
                if isinstance(spare[k] if k < len(spare) else None, list)
                and cls in spare[k]
            ]
            if not named or not covers(here, torch.tensor(named))[0]:
                continue
            frame["boxes"].append({**box, "by": "named"})
            have = torch.cat([have, here])
            added += 1
    return added


def main() -> None:
    """Command line entry point."""
    parser = argparse.ArgumentParser(description="Pseudo-boxes from the named masks.")
    parser.add_argument("command", choices=["manifest", "decode", "detect", "named"])
    parser.add_argument("--out", type=Path, default=OUT)
    parser.add_argument("--min-similarity", type=float, default=MIN_FINE_SIMILARITY)
    parser.add_argument(
        "--checkpoint",
        type=Path,
        help="detect: the detector whose confident boxes of the lesser Salmonids, eggs "
        "and players join the training frames",
    )
    parser.add_argument(
        "--source",
        type=Path,
        default=OUT,
        help="named: the manifest's folder whose frames get the labels",
    )
    args = parser.parse_args()
    manifest = args.out / "pseudo.jsonl"
    if args.command == "named":
        frames = read_manifest(args.source / "pseudo.jsonl")
        found = detect_frames(frames, args.source, args.checkpoint)
        added = add_named(frames, found)
        back = Path("..") / args.source.name
        for frame in frames:
            frame["picture"] = (back / frame["picture"]).as_posix()
        args.out.mkdir(parents=True, exist_ok=True)
        write_manifest(frames, manifest)
        print(f"done; {added} labels of {', '.join(NAMED_CLASSES)}: {manifest}")
        return
    if args.command == "detect":
        frames = read_manifest(manifest)
        found = detect_frames(frames, args.out, args.checkpoint)
        path = args.out / "detections.jsonl"
        write_manifest(found, path)
        print(f"done; {len(found)} training frames detected: {path}")
        return
    if args.command == "manifest":
        frames = build(min_similarity=args.min_similarity)
        detections = args.out / "detections.jsonl"
        if detections.is_file():
            added = add_detections(frames, read_manifest(detections))
            print(f"{added} labels from the detector's boxes ({detections})")
        write_manifest(frames, manifest)
        found = counts(frames)
        print(f"{len(frames)} frames: {manifest}")
        for cls in sorted(set(found["train"]) | set(found["val"])):
            print(
                f"  {cls:<18}{found['train'][cls]:>6} train {found['val'][cls]:>5} val"
            )
        return
    frames = read_manifest(manifest)
    decoded = decode(frames, args.out, log=lambda m: print(m, file=sys.stderr))
    write_manifest(frames, manifest)
    print(f"done; {decoded} decoded, {len(frames)} frames in {manifest}")


if __name__ == "__main__":
    main()
