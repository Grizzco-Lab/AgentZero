"""The labeled frames: reading the annotations, caching the pictures,
splitting them and serving them to the trainer.

**Annotations.** The studio's labeling mode writes
``<annotations>/<session>/<segment stem>.objects.jsonl``: one JSON line per
frame, ``{"frame": n, "boxes": [{"class", "x", "y", "w", "h", "by", "score",
"id"}]}`` with boxes as fractions of the frame (top-left corner and size).
``by`` is ``user`` for a box a person drew or accepted and ``model`` for a
prelabel (a detector's or Follow's) still waiting for review; a missing
``by`` counts as ``user``, like in the studio. Class names are those of
``<annotations>/classes.json``.

A frame is **labeled** when it holds a user box, or no box at all (the
tool's "nothing here", a negative). Only its user boxes are truth; model
boxes still on it (*unreviewed*, ``status`` counts them as pending) are
neither truth nor background: training paints them over in gray (the
zoom-out's fill), so an object Follow found but nobody accepted is not
learned as background, and evaluation ignores a detection that matches one
(:func:`agentzero.detect.metrics.evaluate`).

**Cache.** Labeled frames are decoded once from the session's video at its
recorded size and kept as PNG under ``<cache>/frames/<session>/<stem>/
<frame>.png``; the boxes are re-read from the annotations every time, so
correcting a label needs no rebuild. Frame ``n`` is the one at ``n / fps``,
the studio's rule (recordings are constant-rate), so the decoder seeks by the
container's index and reads only the stretches it needs from the Dropbox
mount (the same pictures, bit for bit, as decoding every frame in order).

**Split.** Held-out frames come from whole sessions once two are labeled
(:func:`split_frames`, ``session`` mode): consecutive frames of one session
are near copies, so frames held out of a session the model trained on
measure memory, not detection. With one session the last
:data:`VAL_FRACTION` of each segment's labeled frames, in frame order, is
held out (``tail`` mode), which is optimistic for that reason.
"""

import json
import math
import random
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

import torch
from torchcodec.decoders import VideoDecoder
from torchvision import tv_tensors
from torchvision.io import decode_image, write_png
from torchvision.ops import box_iou
from torchvision.transforms import v2

from agentzero.detect import augment

ANNOTATIONS = Path("/home/cjr/DropboxRemote/SalmonRun/Annotations")
"""The studio's annotations folder (``[inspect] annotations``)."""

DATASET = Path("/home/cjr/DropboxRemote/SalmonRun/Dataset")
"""The recorded sessions, whose videos the labels refer to."""

CACHE = Path("~/.cache/agentzero/detect").expanduser()
"""Where the labeled frames are cached as PNG."""

OBJECTS_EXT = ".objects.jsonl"
CLASSES_FILE = "classes.json"

TARGET_FRAMES = 200
"""Labeled frames the first real training round waits for."""

PRIORITY = [
    "stinger",
    "steelhead",
    "big_shot",
    "flyfish",
    "steel_eel",
    "smallfry",
    "chum",
    "cohock",
    "golden_egg",
    "basket",
    "dead_player",
]
"""Classes the reviewers of the VOD comments name most: the bosses that
decide a wave, the lessers, eggs, the basket and teammates to rescue."""

IGNORE = -1
"""Class index of an ignore region of any class in ``meta["ignore"]``; in
augmentation an ignore region travels as a box of class ``-1 - k``, ``k``
its spare set (:attr:`DetectionDataset.spare_sets`)."""

SMALL = (
    "smallfry",
    "chum",
    "cohock",
    "snatcher",
    "golden_egg",
    "goldie",
    "player",
    "dead_player",
)
"""The things a frame most often holds without a box: an ignore region
spared as ``"small"`` may be any of them."""

VAL_FRACTION = 0.2
"""Share of the labeled frames held out for evaluation."""

MIN_VAL_FRAMES = 10
"""Fewest held-out frames a session split must give, else the tail split."""

MIN_SPLIT_SESSIONS = 2
"""Fewest labeled sessions for a session split."""


@dataclass
class Box:
    """A labeled object, as fractions of the frame."""

    cls: str
    x: float
    y: float
    w: float
    h: float
    by: str = "user"
    score: float | None = None
    id: int | None = None

    @classmethod
    def from_json(cls, value: dict) -> Box:
        return cls(
            value["class"],
            float(value["x"]),
            float(value["y"]),
            float(value["w"]),
            float(value["h"]),
            value.get("by", "user"),
            value.get("score"),
            value.get("id"),
        )

    def to_json(self) -> dict:
        value = {
            "class": self.cls,
            "x": self.x,
            "y": self.y,
            "w": self.w,
            "h": self.h,
        }
        if self.id is not None:
            value["id"] = self.id
        value["by"] = self.by
        if self.score is not None:
            value["score"] = self.score
        return value

    def xyxy(self, width: float = 1.0, height: float = 1.0) -> list[float]:
        """Corners, scaled to ``width`` x ``height``."""
        return [
            self.x * width,
            self.y * height,
            (self.x + self.w) * width,
            (self.y + self.h) * height,
        ]


@dataclass
class LabeledFrame:
    """A frame a person has labeled: its user boxes, and the model boxes
    still waiting on it for review; or a frame of pseudo-boxes
    (:func:`pseudo_frames`) or of boxes a person checked
    (:func:`verified_frames`), whose ``session`` is its source
    (``session:<id>`` or ``video:<id>``), ``stem`` its store entry (or what
    else names the frame) and ``frame`` the store frame, with its own
    ``picture``, ``ignore`` regions (``x, y, w, h`` fractions) and the
    classes each region may be (``spare``, parallel to ``ignore``: a list
    of class names, ``"small"`` for :data:`SMALL`, or None for any class),
    and ``unlabeled``: the classes the frame may hold anywhere without a
    box (a person said one was missed), whose detections the evaluation
    does not count against the detector."""

    session: str
    stem: str
    frame: int
    boxes: list[Box] = field(default_factory=list)
    unreviewed: list[Box] = field(default_factory=list)
    picture: Path | None = None
    ignore: list[list[float]] = field(default_factory=list)
    spare: list[list[str] | str | None] = field(default_factory=list)
    unlabeled: list[str] = field(default_factory=list)
    origin: str = "user"
    """Where its boxes come from: ``user`` (the annotations), ``pseudo``
    or ``verified``."""

    def spare_of(self, k: int) -> list[str] | str | None:
        """Region ``k``'s classes (None: any; regions without an entry are
        of any class)."""
        return self.spare[k] if k < len(self.spare) else None

    @property
    def key(self) -> tuple[str, str, int]:
        return (self.session, self.stem, self.frame)

    @property
    def pending(self) -> int:
        """How many model boxes wait for review."""
        return len(self.unreviewed)


def read_classes(annotations: Path = ANNOTATIONS) -> list[str]:
    """Class names of ``classes.json``, in its order."""
    entries = json.loads((annotations / CLASSES_FILE).read_text())
    return [entry["name"] for entry in entries]


def read_objects(path: Path) -> list[dict]:
    """The lines of an objects file, sorted by frame; a missing file has
    none."""
    if not path.is_file():
        return []
    lines = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    lines.sort(key=lambda line: line["frame"])
    return lines


def write_objects(path: Path, lines: list[dict]) -> None:
    """Write an objects file, sorted by frame, through a temporary file."""
    lines = sorted(lines, key=lambda line: line["frame"])
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w") as file:
        for line in lines:
            file.write(json.dumps(line, separators=(",", ":")) + "\n")
    tmp.replace(path)


def is_reviewed(line: dict) -> bool:
    """Whether a person has looked at the frame: it holds a box that is not
    a model's, or no box at all (the studio's rule)."""
    boxes = line.get("boxes") or []
    return not boxes or any(box.get("by", "user") != "model" for box in boxes)


def merge_model_boxes(existing: list[dict], predicted: list[dict]) -> dict[str, int]:
    """Merge model boxes into ``existing`` lines in place, by the studio's
    prelabel rule: a reviewed frame is never changed, a frame with only model
    boxes gets the new ones instead, a frame without a line gets one.
    Predicted frames without boxes add nothing.

    Returns:
        ``{"added", "replaced", "kept"}`` counts.
    """
    stats = {"added": 0, "replaced": 0, "kept": 0}
    by_frame = {line["frame"]: line for line in existing}
    for new in predicted:
        boxes = [box for box in new.get("boxes") or [] if box.get("by") == "model"]
        if not boxes:
            continue
        old = by_frame.get(new["frame"])
        if old is None:
            line = {**new, "boxes": boxes}
            by_frame[new["frame"]] = line
            existing.append(line)
            stats["added"] += 1
        elif is_reviewed(old):
            stats["kept"] += 1
        else:
            old["boxes"] = boxes
            stats["replaced"] += 1
    return stats


def labeled_frames(annotations: Path = ANNOTATIONS) -> list[LabeledFrame]:
    """Every labeled frame of the annotations folder, by session, segment
    and frame."""
    frames = []
    for path in sorted(annotations.glob(f"*/*{OBJECTS_EXT}")):
        session = path.parent.name
        stem = path.name[: -len(OBJECTS_EXT)]
        for line in read_objects(path):
            if not is_reviewed(line):
                continue
            boxes = [Box.from_json(b) for b in line.get("boxes") or []]
            frames.append(
                LabeledFrame(
                    session,
                    stem,
                    int(line["frame"]),
                    [b for b in boxes if b.by != "model"],
                    [b for b in boxes if b.by == "model"],
                )
            )
    return frames


def pseudo_frames(folder: Path) -> tuple[list[LabeledFrame], list[LabeledFrame]]:
    """The training and held-out frames of the pseudo-boxes in ``folder``
    (``pseudo.jsonl`` and the pictures :mod:`agentzero.detect.pseudo`
    decoded beside it)."""
    from agentzero.detect.pseudo import read_manifest

    split: dict[str, list[LabeledFrame]] = {"train": [], "val": []}
    for line in read_manifest(folder / "pseudo.jsonl"):
        split[line["split"]].append(
            LabeledFrame(
                line["source"],
                line["entry"],
                int(line["frame"]),
                [Box.from_json(b) for b in line["boxes"]],
                picture=folder / line["picture"],
                ignore=line["ignore"],
                spare=line.get("spare", []),
                unlabeled=line.get("unlabeled", []),
                origin="pseudo",
            )
        )
    return split["train"], split["val"]


def verified_frames(folder: Path) -> list[LabeledFrame]:
    """The frames of ``folder/verified.jsonl``: boxes a person checked
    (:mod:`agentzero.detect.verified`), all of them held out."""
    from agentzero.detect.pseudo import read_manifest

    return [
        LabeledFrame(
            line["source"],
            line["entry"],
            int(line["frame"]),
            [Box.from_json(b) for b in line["boxes"]],
            picture=folder / line["picture"],
            unlabeled=line.get("unlabeled", []),
            origin="verified",
        )
        for line in read_manifest(folder / "verified.jsonl")
    ]


def count_boxes(frames: list[LabeledFrame]) -> tuple[Counter, Counter]:
    """Boxes and frames per class over ``frames``."""
    boxes, with_class = Counter(), Counter()
    for frame in frames:
        classes = Counter(box.cls for box in frame.boxes)
        boxes.update(classes)
        with_class.update(classes.keys())
    return boxes, with_class


def split_frames(
    frames: list[LabeledFrame],
    val_sessions: list[str] | None = None,
    val_fraction: float = VAL_FRACTION,
) -> tuple[list[LabeledFrame], list[LabeledFrame], str]:
    """Training and held-out frames, and the mode used (``session``,
    ``tail`` or ``none``).

    Named ``val_sessions`` are held out whole (an empty list holds none
    out: ``none``). Otherwise, with at least :data:`MIN_SPLIT_SESSIONS`
    labeled sessions, the smallest sessions are held out until they make
    ``val_fraction`` of the frames, keeping the largest for training, if
    that gives :data:`MIN_VAL_FRAMES`; else each segment's last
    ``val_fraction`` of labeled frames, in frame order.
    """
    if val_sessions is not None:
        val = [f for f in frames if f.session in val_sessions]
        train = [f for f in frames if f.session not in val_sessions]
        return train, val, "session" if val_sessions else "none"
    per_session = Counter(f.session for f in frames)
    if len(per_session) >= MIN_SPLIT_SESSIONS:
        chosen, held = set(), 0
        for session, count in sorted(
            per_session.items(), key=lambda kv: (kv[1], kv[0])
        )[:-1]:
            if held >= val_fraction * len(frames):
                break
            chosen.add(session)
            held += count
        if held >= MIN_VAL_FRAMES and len(frames) - held >= MIN_VAL_FRAMES:
            val = [f for f in frames if f.session in chosen]
            return [f for f in frames if f.session not in chosen], val, "session"
    train, val = [], []
    segments: dict[tuple[str, str], list[LabeledFrame]] = {}
    for frame in frames:
        segments.setdefault((frame.session, frame.stem), []).append(frame)
    for group in segments.values():
        group.sort(key=lambda f: f.frame)
        held = int(len(group) * val_fraction)
        train.extend(group[: len(group) - held])
        val.extend(group[len(group) - held :])
    return train, val, "tail"


def cache_path(cache: Path, frame: LabeledFrame) -> Path:
    """A frame's picture: its own (pseudo-boxes), else the cached PNG."""
    if frame.picture is not None:
        return frame.picture
    return cache / "frames" / frame.session / frame.stem / f"{frame.frame:06d}.png"


def video_path(dataset: Path, session: str, stem: str) -> Path:
    """The segment video of a session; recordings are ``.mkv``."""
    folder = dataset / session
    for candidate in (folder / f"{stem}.mkv", folder / f"{stem}.mp4"):
        if candidate.is_file():
            return candidate
    raise FileNotFoundError(f"no video {stem}.mkv in {folder}")


def build_cache(
    frames: list[LabeledFrame],
    dataset: Path = DATASET,
    cache: Path = CACHE,
    log=print,
) -> int:
    """Decode the frames not yet in the cache, at the video's own size.

    Returns:
        How many were decoded.
    """
    missing: dict[tuple[str, str], list[LabeledFrame]] = {}
    for frame in frames:
        if frame.picture is None and not cache_path(cache, frame).is_file():
            missing.setdefault((frame.session, frame.stem), []).append(frame)
    done = 0
    for (session, stem), group in sorted(missing.items()):
        video = video_path(dataset, session, stem)
        decoder = VideoDecoder(video, seek_mode="approximate")
        group.sort(key=lambda f: f.frame)
        log(f"decoding {len(group)} frame(s) of {session}/{video.name}")
        for start in range(0, len(group), 16):
            chunk = group[start : start + 16]
            batch = decoder.get_frames_at([f.frame for f in chunk])
            for frame, picture in zip(chunk, batch.data, strict=True):
                path = cache_path(cache, frame)
                path.parent.mkdir(parents=True, exist_ok=True)
                write_png(picture, str(path))
                done += 1
    return done


class DetectionDataset(torch.utils.data.Dataset):
    """Labeled frames as ``(pixel_values, target, meta)``.

    ``pixel_values`` is a float ``[3, size, size]`` in ``[0, 1]`` (D-FINE
    takes no mean/std normalization), ``target`` has ``class_labels``
    (``[N]``), ``boxes`` (``[N, 4]``, center and size as fractions of the
    picture), ``ignore`` (``[K, 4]`` the same way: a frame's ignore
    regions, which follow every augmentation as boxes of a class under 0
    do) and ``ignore_spare`` (bool ``[K, classes]``: the classes each may
    be), for :mod:`agentzero.detect.loss`; and ``meta`` the frame's key,
    its original size and ``ignore`` for the evaluation
    (:func:`agentzero.detect.metrics.evaluate`, right for pictures that are
    not augmented): its unreviewed model boxes as ``(class index, xyxy
    fractions, "iou")``, its ignore regions as ``(class index or -1, xyxy
    fractions, "cover")`` and its unlabeled classes as ``(class index,
    None, "frame")``. With ``paint``, the training's, unreviewed boxes are painted
    over in the zoom-out's gray (:data:`agentzero.detect.augment.FILL`),
    unless one overlaps a person's box (IoU above 0.3, as the studio's
    Follow counts a box covered); with ``degrade``, a frame is read at a
    lower resolution with that probability
    (:func:`agentzero.detect.augment.degrade`).
    """

    def __init__(
        self,
        frames: list[LabeledFrame],
        classes: list[str],
        cache: Path = CACHE,
        size: int = 640,
        transform: v2.Transform | None = None,
        mosaic: float = 0.0,
        paint: bool = False,
        degrade: float = 0.0,
    ):
        self.frames = frames
        self.classes = classes
        self.index = {name: i for i, name in enumerate(classes)}
        self.spare_sets: list[str | None] = [None, "small", *classes]
        """What an ignore region of class ``-1 - k`` may be: any class
        (``k`` 0), :data:`SMALL` (1) or one class."""
        self.cache = cache
        self.size = size
        self.transform = transform
        self.mosaic = mosaic
        self.paint = paint
        self.degrade = degrade
        self.finish = v2.Compose(
            [
                v2.Resize((size, size), antialias=True),
                v2.SanitizeBoundingBoxes(min_size=1),
                v2.ToDtype(torch.float32, scale=True),
            ]
        )

    def __len__(self) -> int:
        return len(self.frames)

    def load(
        self, index: int
    ) -> tuple[tv_tensors.Image, tv_tensors.BoundingBoxes, torch.Tensor]:
        """A frame's picture (uint8), its boxes (XYXY in pixels) and class
        indices, before augmentation."""
        frame = self.frames[index]
        image = decode_image(str(cache_path(self.cache, frame)), mode="RGB")
        _, height, width = image.shape
        boxes = [box for box in frame.boxes if box.cls in self.index]
        xyxy = torch.tensor(
            [box.xyxy(width, height) for box in boxes], dtype=torch.float32
        ).reshape(-1, 4)
        ignore = torch.tensor(
            [
                [x * width, y * height, (x + w) * width, (y + h) * height]
                for x, y, w, h in frame.ignore
            ],
            dtype=torch.float32,
        ).reshape(-1, 4)
        if self.paint and frame.unreviewed:
            unreviewed = torch.tensor(
                [box.xyxy(width, height) for box in frame.unreviewed]
            )
            covered = (box_iou(unreviewed, xyxy) > 0.3).any(dim=1)
            for x0, y0, x1, y1 in unreviewed[~covered].tolist():
                x0, y0 = max(0, math.floor(x0)), max(0, math.floor(y0))
                image[:, y0 : math.ceil(y1), x0 : math.ceil(x1)] = augment.FILL
        if self.degrade and random.random() < self.degrade:
            image = augment.degrade(image)
        codes, regions = [], []
        for k, region in enumerate(ignore):
            spare = frame.spare_of(k)
            for name in [spare] if spare is None or spare == "small" else spare:
                if name is None or name == "small" or name in self.index:
                    codes.append(-1 - self.spare_sets.index(name))
                    regions.append(region)
        ignore = torch.stack(regions) if regions else ignore[:0]
        labels = torch.tensor(
            [self.index[box.cls] for box in boxes] + codes, dtype=torch.long
        )
        return (
            tv_tensors.Image(image),
            tv_tensors.BoundingBoxes(
                torch.cat([xyxy, ignore]), format="XYXY", canvas_size=(height, width)
            ),
            labels,
        )

    def __getitem__(self, index: int) -> tuple[torch.Tensor, dict, dict]:
        frame = self.frames[index]
        image, boxes, labels = self.load(index)
        meta = {
            "key": frame.key,
            "height": image.shape[1],
            "width": image.shape[2],
            "ignore": [
                (self.index[box.cls], box.xyxy(), "iou")
                for box in frame.unreviewed
                if box.cls in self.index
            ]
            + [
                (c, [x, y, x + w, y + h], "cover")
                for k, (x, y, w, h) in enumerate(frame.ignore)
                for c in self.spare_indices(frame.spare_of(k))
            ]
            + [
                (self.index[name], None, "frame")
                for name in frame.unlabeled
                if name in self.index
            ],
        }
        if self.mosaic and random.random() < self.mosaic:
            others = [self.load(random.randrange(len(self))) for _ in range(3)]
            image, boxes, labels = augment.mosaic(
                [(image, boxes, labels), *others], self.size
            )
        sample = {"image": image, "boxes": boxes, "labels": labels}
        if self.transform is not None:
            sample = self.transform(sample)
        sample = self.finish(sample)
        image, boxes, labels = sample["image"], sample["boxes"], sample["labels"]
        height, width = boxes.canvas_size
        xyxy = boxes.as_subclass(torch.Tensor)
        cxcywh = torch.stack(
            [
                (xyxy[:, 0] + xyxy[:, 2]) / 2 / width,
                (xyxy[:, 1] + xyxy[:, 3]) / 2 / height,
                (xyxy[:, 2] - xyxy[:, 0]) / width,
                (xyxy[:, 3] - xyxy[:, 1]) / height,
            ],
            dim=1,
        ).reshape(-1, 4)
        kept = labels >= 0
        spare = torch.zeros((int((~kept).sum()), len(self.classes)), dtype=torch.bool)
        for row, code in enumerate(labels[~kept].tolist()):
            which = self.spare_sets[-1 - code]
            if which is None:
                spare[row] = True
            else:
                spare[row, self.spare_indices(which)] = True
        target = {
            "class_labels": labels[kept],
            "boxes": cxcywh[kept],
            "ignore": cxcywh[~kept],
            "ignore_spare": spare,
        }
        return image.as_subclass(torch.Tensor), target, meta

    def spare_indices(self, spare: list[str] | str | None) -> list[int]:
        """The class indices an ignore region's ``spare`` stands for
        (``[-1]``, any class, for None)."""
        if spare is None:
            return [IGNORE]
        names = (
            SMALL if spare == "small" else [spare] if isinstance(spare, str) else spare
        )
        return [self.index[n] for n in names if n in self.index]


def collate(batch: list[tuple]) -> tuple[torch.Tensor, list[dict], list[dict]]:
    """Stack the pictures; targets and metas stay lists."""
    images, targets, metas = zip(*batch, strict=True)
    return torch.stack(images), list(targets), list(metas)


def recording_in_progress(dataset: Path = DATASET) -> str | None:
    """The session being recorded right now (its ``session.json`` has no
    ``stopped_at_unix_ms``), if any: the studio needs the GPU then."""
    for path in sorted(dataset.glob("*/session.json")):
        try:
            info = json.loads(path.read_text())
        except OSError, ValueError:
            continue
        if info.get("stopped_at_unix_ms") is None:
            return path.parent.name
    return None


def batches_per_epoch(frames: int, batch_size: int) -> int:
    return max(1, math.ceil(frames / batch_size))
