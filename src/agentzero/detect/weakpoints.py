"""Weak points: each boss's weak point as a class of its own, a box only
while it shows (AgentOne's gate 1, ``src/agentone/perception.md``). Two
cheap sources of candidates, each checked by the player on a sheet of at
most 30 cards:

1. **Masks near bosses** (:func:`near_masks`, :func:`naming_sheet`). On the
   pseudo-boxes' frames (:mod:`agentzero.detect.pseudo`, decoded at 720p),
   the relaxed pass's masks inside a boss's pseudo-box or just above it
   (:data:`WINDOWS`, in the box's own units: up to a box height above a
   Steelhead, for the bomb over its head), at most half the box and not the
   box itself, not of a group already named as that boss, nor the stage,
   the HUD, eggs, the basket or the players (:data:`NOT_WEAK`). Each is embedded as round 5b embedded its masks (DINOv2-B on the
   720p crop, :class:`agentzero.state.discover.Fine`), with where it sits
   in the boss's box beside it, and clustered per boss; the tightest
   clusters, the likeliest pure, go on a naming sheet in the naming
   rounds' format (``object-names-6w.json``), a quota a boss
   (:data:`QUOTA`).
2. **Expert aim** (:func:`detect_store`, :func:`aim_offsets`,
   :func:`yes_no_sheet`). The detector runs on the store's frames of the
   player's sessions in their waves (10 Hz); its boss boxes are linked
   into tracks. A track that ends away from the frame's edge while the
   player fired (ZR, or R for a bomb) in its last second, with the
   crosshair on or near the box, is taken as a kill; the crosshair's place
   in the box while firing then is where the player aims at that boss. Its
   median per boss proposes a weak-point box; the sheet shows each on a
   kill's last frames, yes or no.

The crosshair is not drawn by the pass: its place is the median of the
masks the player named "crosshair" in his sessions, x 0.508 and y 0.484 of
the game picture (half of them within y 0.437 to 0.504: it moves up and
down with the aim), :data:`CROSSHAIR`.

Usage::

    uv run python -m agentzero.detect.weakpoints near --out runs/agentone/perception/weak
    uv run python -m agentzero.detect.weakpoints detect --checkpoint runs/agentone/perception/det-a/last
    uv run python -m agentzero.detect.weakpoints aim --out runs/agentone/perception/weak
"""

import argparse
import base64
import html
import io
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw

from agentzero.detect import pseudo
from agentzero.state.store import STORE

OUT = pseudo.OUT.parent / "weak"

ANCHORS = (
    "steelhead",
    "scrapper",
    "steel_eel",
    "drizzler",
    "flyfish",
    "stinger",
    "maws",
)
"""The bosses whose weak points the player named: the Steelhead's bomb, the
Scrapper's driver at its back, the Salmonid at the Steel Eel's tail, the
Drizzler's torpedo and the Salmonid inside its open umbrella, the Stinger's
pots, the Flyfish's hatches, the Maws' mouth."""

QUOTA = {
    "steelhead": 6,
    "scrapper": 5,
    "steel_eel": 5,
    "drizzler": 5,
    "flyfish": 4,
    "stinger": 3,
    "maws": 2,
}
"""Cards a boss on the naming sheet (30 in all)."""

WINDOWS = {
    "steelhead": (-0.1, -1.0, 1.1, 0.6),
    "scrapper": (0.0, 0.0, 1.0, 1.0),
    "steel_eel": (-0.25, -0.25, 1.25, 1.1),
    "drizzler": (-0.1, -1.0, 1.1, 1.0),
    "flyfish": (0.0, -0.5, 1.0, 0.6),
    "stinger": (0.0, 0.0, 1.0, 1.0),
    "maws": (-0.25, -1.0, 1.25, 1.0),
}
"""Where a candidate's centre may lie, per boss, in its box's units (``x0,
y0, x1, y1``: 0 to 1 is the box, y grows down): above or on the top of a
Steelhead (its bomb), inside a Scrapper and a Stinger (the driver, the
pots), on or above a Drizzler (the Salmonid inside, the torpedo), on the
top of a Flyfish's launchers (the hatches), around the rest."""

MAX_SHARE = 0.5
"""Largest candidate, as a share of its boss box's area: a weak point is a
part."""

NOT_WEAK = {
    "HUD",
    "HUD （受到的伤害 indicator）",
    "background",
    "terrain",
    "terrain edge",
    "Wall",
    "unpaintable wall",
    "paintable wall",
    "stick like obstacle",
    "tide indicator",
    "ink indicator",
    "crosshair",
    "countdown",
    "fan (drivers the moving platform)",
    "平台边缘",
    "some special terrain where geyser and mudmouth can spawn",
    "obstacles",
    "pipe",
    "geyser",
    "platform far away",
    "teammate name",
    "objects in the background",
    "golden egg",
    "power egg",
    "basket",
    "own character",
    "own character carrying an egg",
    "own character with a roller",
    "character with hydra",
    "shadow of teammate",
    "hair of cohock",
    "cohock's pan (enemies weapon)",
    "terrain over fish stick",
    "decav",
}
"""Named groups no weak point is in: the stage, the HUD, names, eggs, the
basket, the players, a Cohock's parts. The inks and effects stay (a
Steelhead's green bomb may have been named one), and so do the lesser
Salmonids (a Scrapper's or a Steel Eel's driver is one)."""

SUGGESTED = {
    "steelhead": ("Steelhead's bomb",),
    "scrapper": ("Scrapper's driver (back)",),
    "steel_eel": ("Steel Eel's driver (tail)",),
    "drizzler": ("Drizzler's torpedo", "Drizzler's inside (open)"),
    "flyfish": ("Flyfish's hatch (open)", "Flyfish's hatch (closed)"),
    "stinger": ("Stinger's pot",),
    "maws": ("Maws' mouth",),
}
"""The names a boss's cards suggest (a click fills the field)."""

CROSSHAIR = (0.508, 0.484)
"""The crosshair's place in the game picture (see the module)."""

NAMES = (
    "Steelhead's bomb",
    "Scrapper's driver (back)",
    "Steel Eel's driver (tail)",
    "Drizzler's torpedo",
    "Drizzler's inside (open)",
    "Stinger's pot",
    "Flyfish's hatch (open)",
    "Flyfish's hatch (closed)",
    "Maws' mouth",
    "Big Shot",
)
"""Names offered on the sheet beside the Salmonids'."""


def relative(box: np.ndarray, anchor: np.ndarray) -> np.ndarray:
    """``[N, 3]``: the centres of ``box`` (``[N, 4]`` xyxy) in ``anchor``'s
    units (0 to 1 across it) and their area as a share of its area."""
    w = max(anchor[2] - anchor[0], 1e-6)
    h = max(anchor[3] - anchor[1], 1e-6)
    cx = ((box[:, 0] + box[:, 2]) / 2 - anchor[0]) / w
    cy = ((box[:, 1] + box[:, 3]) / 2 - anchor[1]) / h
    area = (box[:, 2] - box[:, 0]) * (box[:, 3] - box[:, 1]) / (w * h)
    return np.stack([cx, cy, area], 1)


def iou_with(box: np.ndarray, anchor: np.ndarray) -> np.ndarray:
    x0 = np.maximum(box[:, 0], anchor[0])
    y0 = np.maximum(box[:, 1], anchor[1])
    x1 = np.minimum(box[:, 2], anchor[2])
    y1 = np.minimum(box[:, 3], anchor[3])
    inter = np.clip(x1 - x0, 0, None) * np.clip(y1 - y0, 0, None)
    a = (box[:, 2] - box[:, 0]) * (box[:, 3] - box[:, 1])
    b = (anchor[2] - anchor[0]) * (anchor[3] - anchor[1])
    return inter / np.maximum(a + b - inter, 1e-9)


def near_masks(folder: Path = pseudo.OUT) -> dict[str, np.ndarray]:
    """The candidates (see the module) of every pseudo-boxes' frame: per
    candidate its entry name, store frame, box (store pixels), thumb, area,
    the anchor's class and box, its place in the anchor's box (``rel``) and
    its frame's picture."""
    from agentzero.state.classes import relaxed_mask_groups
    from agentzero.state.discover import hud_cells
    from agentzero.state.signals import FRAME, PATCH

    found, groups = relaxed_mask_groups(
        pseudo.RELAXED,
        pseudo.DISCOVER,
        pseudo.DISCOVER / "object-names-3.json",
        names4_path=pseudo.DISCOVER / "object-names-4.json",
        names5b_path=pseudo.DISCOVER / "object-names-5b.json",
    )
    by_entry = {
        p.parent.relative_to(pseudo.RELAXED).as_posix(): (d, g) for p, d, g in found
    }
    names = [g["name"] for g in groups] + [""]
    own_class = np.array(
        [pseudo.PSEUDO_CLASSES.get(n, "") for n in names], dtype=object
    )
    skip = np.array([n in NOT_WEAK for n in names])
    hud = hud_cells()
    height, width = FRAME
    rows: dict[str, list] = {
        k: []
        for k in (
            "entry",
            "frame",
            "box",
            "thumb",
            "area",
            "anchor",
            "anchor_box",
            "rel",
            "picture",
        )
    }
    for line in pseudo.read_manifest(folder / "pseudo.jsonl"):
        anchors = [
            b
            for b in line["boxes"]
            if b["class"] in ANCHORS
            and b.get("score", 1.0) >= pseudo.MIN_FINE_SIMILARITY
        ]
        if not anchors:
            continue
        data, group = by_entry[line["entry"]]
        at = np.flatnonzero(data["frame"] == line["frame"])
        box = data["box"][at].astype(np.float32)
        centre_r = (
            ((box[:, 1] + box[:, 3]) / 2 // PATCH).astype(int).clip(0, hud.shape[0] - 1)
        )
        centre_c = (
            ((box[:, 0] + box[:, 2]) / 2 // PATCH).astype(int).clip(0, hud.shape[1] - 1)
        )
        usable = ~skip[group[at]] & ~hud[centre_r, centre_c]
        best = np.full(len(at), np.inf)
        choice: dict[int, tuple[str, np.ndarray, np.ndarray]] = {}
        for a in anchors:
            anchor = np.array(
                [
                    a["x"] * width,
                    a["y"] * height,
                    (a["x"] + a["w"]) * width,
                    (a["y"] + a["h"]) * height,
                ],
                np.float32,
            )
            rel = relative(box, anchor)
            window = WINDOWS[a["class"]]
            inside = (
                (rel[:, 0] >= window[0])
                & (rel[:, 0] <= window[2])
                & (rel[:, 1] >= window[1])
                & (rel[:, 1] <= window[3])
                & (rel[:, 2] >= 0.01)
                & (rel[:, 2] <= MAX_SHARE)
                & (iou_with(box, anchor) < 0.6)
                & (own_class[group[at]] != a["class"])
                & usable
            )
            distance = (rel[:, 0] - 0.5) ** 2 + (rel[:, 1] - 0.5) ** 2
            for i in np.flatnonzero(inside & (distance < best)):
                best[i] = distance[i]
                choice[int(i)] = (a["class"], anchor, rel[i])
        for i, (cls, anchor, rel) in choice.items():
            rows["entry"].append(line["entry"])
            rows["frame"].append(line["frame"])
            rows["box"].append(box[i])
            rows["thumb"].append(data["thumb"][at[i]])
            rows["area"].append(float(data["area"][at[i]]))
            rows["anchor"].append(cls)
            rows["anchor_box"].append(anchor)
            rows["rel"].append(rel)
            rows["picture"].append(str(folder / line["picture"]))
    return {k: np.array(v) for k, v in rows.items()}


PICTURE = 176
"""Side of a candidate's picture on the sheet."""


def together(box: np.ndarray, anchor: np.ndarray, scale: float) -> list[float]:
    """The square (in the frame's pixels) holding a candidate and its boss
    box, 10% wider, so the sheet shows where on the boss the thing is."""
    x0, y0 = min(box[0], anchor[0]), min(box[1], anchor[1])
    x1, y1 = max(box[2], anchor[2]), max(box[3], anchor[3])
    side = max(x1 - x0, y1 - y0) * 1.1
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    return [
        (cx - side / 2) * scale,
        (cy - side / 2) * scale,
        (cx + side / 2) * scale,
        (cy + side / 2) * scale,
    ]


def embed(
    candidates: dict[str, np.ndarray], device: torch.device
) -> tuple[np.ndarray, list[bytes]]:
    """Round 5b's features of every candidate (``[N, 1536]``) and its
    picture for the sheet (JPEG): the 720p crop, the mask outlined in
    magenta and its boss's box in cyan."""
    from agentzero.state.discover import THUMB, Fine, outline

    model = Fine(device)
    count = len(candidates["entry"])
    tight = np.zeros((count, 1536), np.float16)
    shown: list[bytes] = [b""] * count
    by_picture: dict[str, list[int]] = {}
    for i, path in enumerate(candidates["picture"]):
        by_picture.setdefault(str(path), []).append(i)
    done = 0
    for path, rows in by_picture.items():
        image = np.asarray(Image.open(path).convert("RGB"))
        scale = image.shape[1] / 448
        frames = torch.from_numpy(image.copy())[None].to(device)
        boxes = torch.from_numpy(candidates["box"][rows] * scale).float().to(device)
        bits = np.unpackbits(candidates["thumb"][rows], axis=1)[:, : THUMB * THUMB]
        bits_t = torch.from_numpy(bits.reshape(-1, THUMB, THUMB).astype(np.float32)).to(
            device
        )
        index = torch.zeros(len(rows), dtype=torch.long, device=device)
        features, _ = model.embed(frames, boxes, bits_t, index, scale)
        tight[rows] = features.cpu().numpy()
        picture = Image.fromarray(image)
        for i in rows:
            left, top, right, bottom = together(
                candidates["box"][i], candidates["anchor_box"][i], scale
            )
            crop = picture.crop((round(left), round(top), round(right), round(bottom)))
            crop = crop.resize((PICTURE, PICTURE), Image.BILINEAR)
            s = PICTURE / max(right - left, 1e-6)
            draw = ImageDraw.Draw(crop)
            ax0, ay0, ax1, ay1 = candidates["anchor_box"][i] * scale
            draw.rectangle(
                [(ax0 - left) * s, (ay0 - top) * s, (ax1 - left) * s, (ay1 - top) * s],
                outline=(0, 230, 255),
                width=2,
            )
            x0, y0, x1, y1 = candidates["box"][i] * scale
            bits_i = bits[rows.index(i)].reshape(THUMB, THUMB)
            for y, x in zip(*np.nonzero(outline(bits_i)), strict=True):
                px = (x0 + (x + 0.5) / THUMB * (x1 - x0) - left) * s
                py = (y0 + (y + 0.5) / THUMB * (y1 - y0) - top) * s
                draw.rectangle(
                    [px - 0.5, py - 0.5, px + 0.5, py + 0.5], fill=(255, 0, 255)
                )
            buf = io.BytesIO()
            crop.save(buf, "JPEG", quality=88)
            shown[i] = buf.getvalue()
        done += len(rows)
    print(f"embedded {done} candidates", file=sys.stderr)
    return tight, shown


PLACE_WEIGHT = 1.0
"""Weight of a candidate's place on its boss beside its look (unit length)
when clustering: a weak point sits at one place on its boss."""

PER_CLUSTER = 20
"""Candidates a cluster, about."""


def place_words(rel: np.ndarray) -> str:
    """Where a cluster sits on its boss, in words, from the median place."""
    cx, cy = float(np.median(rel[:, 0])), float(np.median(rel[:, 1]))
    if cy < 0:
        vertical = "above it"
    elif cy < 0.33:
        vertical = "its top"
    elif cy < 0.67:
        vertical = "its middle"
    else:
        vertical = "its bottom"
    side = "left" if cx < 0.3 else "right" if cx > 0.7 else ""
    return f"{vertical}{', ' + side if side else ''}"


def cluster(
    candidates: dict[str, np.ndarray], tight: np.ndarray, seed: int = 0
) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[int], dict[int, str]]:
    """Per boss, spherical k-means of the candidates' round 5b features
    (the pooled half, unit length) with their place on the boss beside
    them (:data:`PLACE_WEIGHT`), one cluster a :data:`PER_CLUSTER`
    candidates; the clusters shown are the tightest of each boss with
    members in 4 entries or more, up to its
    :data:`QUOTA`. Returns each candidate's cluster, its similarity to the
    centre, the centres, the clusters shown and each one's hint (the boss
    and where on it)."""
    from agentzero.state.discover import kmeans

    pooled = tight[:, 768:].astype(np.float32)
    pooled /= np.linalg.norm(pooled, axis=1, keepdims=True) + 1e-6
    place = candidates["rel"][:, :2].astype(np.float32).clip(-1.5, 1.5) - 0.5
    features = np.concatenate([pooled, PLACE_WEIGHT * place], 1)
    features /= np.linalg.norm(features, axis=1, keepdims=True) + 1e-6
    label = np.full(len(features), -1)
    similarity = np.zeros(len(features), np.float32)
    centres, shown, hints = [], [], {}
    for boss in ANCHORS:
        rows = np.flatnonzero(candidates["anchor"] == boss)
        if len(rows) < 6:
            continue
        k = max(1, round(len(rows) / PER_CLUSTER))
        c, lab, _ = kmeans(features[rows], k, seed)
        base = len(centres)
        centres.extend(c)
        label[rows] = lab + base
        similarity[rows] = (features[rows] * c[lab]).sum(1)
        ranked = []
        for j in range(len(c)):
            members = rows[lab == j]
            entries = len(set(candidates["entry"][members].tolist()))
            if len(members) < 6 or entries < 4:
                continue
            ranked.append((float(similarity[members].mean()), base + j))
            hints[base + j] = f"{boss}: {place_words(candidates['rel'][members])}"
        shown += [j for _, j in sorted(ranked, reverse=True)[: QUOTA[boss]]]
    return label, similarity, np.array(centres), shown, hints


def naming_sheet(out: Path, seed: int = 0) -> Path:
    """Source 1, end to end: the candidates, their features and pictures,
    the clusters and the sheet ``<out>/sheet-6w.html`` (saves
    ``object-names-6w.json``); the candidates and clusters in
    ``<out>/near-6w.npz``."""
    from agentzero.state.discover import SALMONIDS, write_sheet

    out.mkdir(parents=True, exist_ok=True)
    candidates = near_masks()
    print(
        "candidates:",
        {b: int((candidates["anchor"] == b).sum()) for b in ANCHORS},
        file=sys.stderr,
    )
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tight, shown_jpeg = embed(candidates, device)
    label, similarity, centres, shown, hints = cluster(candidates, tight, seed)
    entry_names = sorted(set(candidates["entry"].tolist()))
    index = {n: i for i, n in enumerate(entry_names)}
    masks = {
        "entry": np.array([index[n] for n in candidates["entry"]]),
        "frame": candidates["frame"].astype(int),
        "box": candidates["box"],
        "thumb": candidates["thumb"],
        "area": candidates["area"],
    }
    keep = label >= 0
    np.savez(
        out / "near-6w.npz",
        **{k: v for k, v in candidates.items() if k != "picture"},
        picture=candidates["picture"].astype(str),
        tight=tight,
        label=label,
        similarity=similarity,
        centres=centres,
        shown=np.array(shown),
    )
    note = (
        "Weak points, round 6w: things on or just above a boss (each picture shows the boss's "
        "box in cyan and the thing outlined in magenta), from the masks of the frames your named bosses are on, grouped "
        "by how they look and where they sit on the boss. Only the tightest groups of each boss "
        f"are here ({len(shown)} cards). Name the weak point a group shows (the Steelhead's "
        "bomb, the Scrapper's driver at its back, the Salmonid at the Steel Eel's tail, the "
        "Drizzler's torpedo or the Salmonid inside it, a Stinger's pot, a Flyfish's hatch, the "
        'Maws\' mouth), tick "mixed" when a group holds several kinds, "junk" drops one. '
        "Each card says the boss and where on it the group sits; a suggestion fills the name."
    )

    kept = np.flatnonzero(keep)

    def picture(j: int) -> Image.Image:
        return Image.open(io.BytesIO(shown_jpeg[kept[j]])).convert("RGB")

    tightness = {
        c: float(similarity[label == c].mean()) for c in shown if (label == c).any()
    }
    path = write_sheet(
        out / "sheet-6w.html",
        STORE,
        {k: v[keep] for k, v in masks.items()},
        entry_names,
        label[keep],
        similarity[keep],
        centres,
        "weak-6w",
        "object-names-6w.json",
        note,
        options=NAMES + tuple(SALMONIDS),
        examples=12,
        contexts=2,
        suggestions={
            c: [(n, tightness[c]) for n in SUGGESTED[hints[c].split(":")[0]]]
            for c in shown
        },
        shown=shown,
        picture=picture,
        picture_px=PICTURE,
    )
    page = path.read_text()
    for c in shown:
        page = page.replace(
            f'<section class="card" data-cluster="{c}">\n<div class="head"><span class="id">#{c}</span>',
            f'<section class="card" data-cluster="{c}">\n<div class="head"><span class="id">#{c}</span>'
            f'<span class="meta"><b>{html.escape(hints[c])}</b></span>',
        )
    path.write_text(page)
    return path


# Source 2: expert aim


def in_wave_frames(entry: Path) -> np.ndarray:
    """The store frames of an entry inside its waves."""
    meta = json.loads((entry / "meta.json").read_text())
    t = np.load(entry / "signals.npz")["t_s"]
    inside = np.zeros(len(t), bool)
    for wave in meta.get("waves") or []:
        inside |= (t >= wave["start_s"]) & (t <= wave["end_s"])
    return np.flatnonzero(inside)


def detect_store(
    checkpoint: Path,
    out: Path,
    entries: list[Path],
    min_score: float = 0.3,
    step: int = 1,
    name: str = "aim-detections.jsonl",
    batch: int = 32,
) -> Path:
    """The detector on the store frames (448 x 252, 10 Hz; every ``step``-th)
    of ``entries`` inside their waves, ``batch`` at a time: ``<out>/<name>``,
    a line a frame (``entry``, ``frame``, ``boxes`` at ``min_score`` or more,
    one a place). Entries already there are skipped, so a stopped run goes
    on."""
    from torchcodec.decoders import VideoDecoder

    from agentzero.detect.check import one_a_place
    from agentzero.detect.model import Detector

    path = out / name
    out.mkdir(parents=True, exist_ok=True)
    done = set()
    if path.is_file():
        done = {json.loads(line)["entry"] for line in path.open()}
    detector = Detector(checkpoint)
    detector.load("cuda" if torch.cuda.is_available() else "cpu")
    started = time.time()
    with path.open("a") as file:
        for n, entry in enumerate(entries, 1):
            name = entry.relative_to(STORE).as_posix()
            if name in done:
                continue
            frames = in_wave_frames(entry)[::step]
            decoder = VideoDecoder(str(entry / "frames.mp4"), seek_mode="exact")
            lines = []
            for start in range(0, len(frames), 64):
                chunk = frames[start : start + 64].tolist()
                pictures = decoder.get_frames_at(chunk).data
                for part in range(0, len(chunk), batch):
                    found = detector.detect(pictures[part : part + batch], min_score)
                    for k, boxes in zip(chunk[part : part + batch], found, strict=True):
                        lines.append(
                            {"entry": name, "frame": k, "boxes": one_a_place(boxes)}
                        )
            for line in lines:
                file.write(json.dumps(line) + "\n")
            file.flush()
            print(
                f"step {n}/{len(entries)} {name}: {len(frames)} frames, "
                f"{time.time() - started:.0f} s",
                flush=True,
            )
    return path


def jpeg_data(image: Image.Image, width: int = 960) -> str:
    small = image.resize(
        (width, round(image.height * width / image.width)), Image.BICUBIC
    )
    buf = io.BytesIO()
    small.save(buf, "JPEG", quality=85)
    return base64.b64encode(buf.getvalue()).decode()


BOSSES = (
    "steelhead",
    "scrapper",
    "steel_eel",
    "drizzler",
    "flyfish",
    "stinger",
    "maws",
    "griller",
    "flipper_flopper",
    "slammin_lid",
    "mudmouth",
    "fish_stick",
    "big_shot",
)
"""The bosses whose kills :func:`kills` looks for."""

LINK_IOU = 0.2
"""Least IoU of a box with its track's last box to continue it."""

GAP = 3
"""Most store frames (0.3 s) a track may miss and go on."""

LAST = 10
"""Store frames (1 s) before a track's end read for the aim."""


def tracks(lines: list[dict]) -> list[dict]:
    """An entry's boss boxes linked into tracks, per class: each
    ``{"class", "frames", "boxes" (xyxy fractions), "scores"}``."""
    found: list[dict] = []
    open_tracks: dict[str, list[dict]] = {}
    for line in sorted(lines, key=lambda x: x["frame"]):
        k = line["frame"]
        for cls in BOSSES:
            boxes = [b for b in line["boxes"] if b["class"] == cls]
            alive = [t for t in open_tracks.get(cls, []) if k - t["frames"][-1] <= GAP]
            for t in open_tracks.get(cls, []):
                if t not in alive:
                    found.append(t)
            taken = set()
            for t in alive:
                last = np.array(t["boxes"][-1])
                best, best_iou = None, LINK_IOU
                for j, b in enumerate(boxes):
                    if j in taken:
                        continue
                    xyxy = np.array([b["x"], b["y"], b["x"] + b["w"], b["y"] + b["h"]])
                    iou = float(iou_with(xyxy[None], last)[0])
                    if iou >= best_iou:
                        best, best_iou = j, iou
                if best is not None:
                    taken.add(best)
                    b = boxes[best]
                    t["frames"].append(k)
                    t["boxes"].append(
                        [b["x"], b["y"], b["x"] + b["w"], b["y"] + b["h"]]
                    )
                    t["scores"].append(b["score"])
            for j, b in enumerate(boxes):
                if j not in taken:
                    alive.append(
                        {
                            "class": cls,
                            "frames": [k],
                            "boxes": [
                                [b["x"], b["y"], b["x"] + b["w"], b["y"] + b["h"]]
                            ],
                            "scores": [b["score"]],
                        }
                    )
            open_tracks[cls] = alive
    for alive in open_tracks.values():
        found += alive
    return found


def job_firing(entry: str) -> np.ndarray:
    """bool per store frame of a corpus job: the IDM's ZR or R probability
    0.5 or more in one of its three video frames (the corpus cache's
    ``button_probs``, frame ``3 k`` at store frame ``k``)."""
    from agentzero.data.controller import BUTTON_NAMES
    from agentzero.policy.corpus import CACHE

    probs = np.load(CACHE / "v4" / f"{entry}.npz")["button_probs"].astype(np.float32)
    pressed = (
        probs[:, [BUTTON_NAMES.index("zr"), BUTTON_NAMES.index("r")]].max(1) >= 0.5
    )
    frames = len(pressed) // 3
    return pressed[: frames * 3].reshape(frames, 3).any(1)


def fire_of(entry: str) -> np.ndarray:
    """Firing per store frame: a session's true input, a job's IDM labels."""
    if entry.startswith("sessions/"):
        return firing(entry.split("/")[1])
    return job_firing(entry)


def firing(session: str) -> np.ndarray:
    """bool per store frame: ZR or R (a bomb) pressed in one of its three
    video frames, from the session's true input."""
    from agentzero.data.controller import BUTTON_NAMES
    from agentzero.data.session import load_session
    from agentzero.detect.data import DATASET

    actions = load_session(DATASET / session).segment().actions
    pressed = actions.buttons[:, [BUTTON_NAMES.index("zr"), BUTTON_NAMES.index("r")]]
    pressed = pressed.any(1) & actions.mask
    frames = len(pressed) // 3
    return pressed[: frames * 3].reshape(frames, 3).any(1)


GONE = 15
"""Store frames (1.5 s) after a track's end in which no box of its class
may come back within half its size of its last place, for a kill: a box
lost for a moment is no kill. (3 s and a whole size kept 32 kills of your
27 jobs, 1.5 s and half 130, of which golden eggs confirm 71%.)"""

EGGS_AFTER = 30
"""Store frames (3 s) after a kill in which golden eggs near its place
confirm it (a boss drops three)."""


def near(box: dict, centre: tuple[float, float], size: float) -> bool:
    """Whether a box (fractions) lies within ``size`` of ``centre``."""
    cx, cy = box["x"] + box["w"] / 2, box["y"] + box["h"] / 2
    return abs(cx - centre[0]) <= size and abs(cy - centre[1]) <= size


def kills(detections: Path, min_length: int = 10) -> list[dict]:
    """The tracks taken as kills (see the module), each with the crosshair's
    place in its box at every firing frame of its last second (``aim``:
    ``[u, v]`` in the box's units, 0 to 1 across it) and whether golden
    eggs were detected near its place in the 3 s after (``eggs``). A kill:
    a track lasting 1 s or more (detections every frame or every few)
    whose class does not come back near its last
    place for :data:`GONE` frames (1.5 s), ended away from the screen's edge and
    from a wave's end, with the crosshair on or near it in two firing
    frames of its last second and firing in half of its frames there."""
    by_entry: dict[str, list[dict]] = {}
    for line in detections.open():
        row = json.loads(line)
        by_entry.setdefault(row["entry"], []).append(row)
    found = []
    for entry, lines in sorted(by_entry.items()):
        fire = fire_of(entry)
        at = {line["frame"]: line["boxes"] for line in lines}
        meta = json.loads((STORE / entry / "meta.json").read_text())
        t = np.load(STORE / entry / "signals.npz")["t_s"]
        ends = [w["end_s"] for w in meta.get("waves") or []]
        for track in tracks(lines):
            if track["frames"][-1] - track["frames"][0] < min_length:
                continue
            last = np.array(track["boxes"][-1])
            cx, cy = (last[0] + last[2]) / 2, (last[1] + last[3]) / 2
            end = track["frames"][-1]
            if not (0.1 <= cx <= 0.9 and 0.1 <= cy <= 0.9):
                continue  # it left the screen
            if any(0 <= e - float(t[end]) < 1.0 for e in ends):
                continue  # the wave ended
            aim = []
            for k, box in zip(track["frames"], track["boxes"], strict=True):
                if k <= end - LAST or k >= len(fire) or not fire[k]:
                    continue
                x0, y0, x1, y1 = box
                u = (CROSSHAIR[0] - x0) / max(x1 - x0, 1e-6)
                v = (CROSSHAIR[1] - y0) / max(y1 - y0, 1e-6)
                aim.append([round(u, 3), round(v, 3)])
            close = [a for a in aim if -0.25 <= a[0] <= 1.25 and -1.0 <= a[1] <= 1.25]
            seen = sum(1 for k in track["frames"] if k > end - LAST)
            if len(aim) < max(2, seen // 2) or len(close) < 2:
                continue
            size = max(last[2] - last[0], last[3] - last[1])
            after = range(end + 1, end + 1 + GONE)
            if any(
                b["class"] == track["class"] and near(b, (cx, cy), 0.5 * size)
                for k in after
                for b in at.get(k, [])
            ):
                continue  # it came back: lost for a moment, not killed
            eggs = any(
                b["class"] == "golden_egg" and near(b, (cx, cy), 1.5 * size)
                for k in range(end + 1, end + 1 + EGGS_AFTER)
                for b in at.get(k, [])
            )
            found.append(
                {
                    "entry": entry,
                    "class": track["class"],
                    "end": end,
                    "t_s": round(float(t[end]), 2),
                    "length": len(track["frames"]),
                    "box": [round(v, 4) for v in last],
                    "aim": close,
                    "eggs": eggs,
                    "window": [
                        [k, [round(v, 4) for v in box]]
                        for k, box in zip(track["frames"], track["boxes"], strict=True)
                        if k > end - LAST
                    ],
                    "track": [
                        [k, [round(v, 4) for v in box]]
                        for k, box in zip(track["frames"], track["boxes"], strict=True)
                    ],
                }
            )
    return found


def offsets(found: list[dict]) -> dict[str, dict]:
    """Per boss with kills: the median of each kill's median aim (over the
    kills golden eggs confirmed when there are 5 or more), the spread
    between kills (quartiles) and the proposed weak-point box in the boss
    box's units (centred on the median, a quarter to 0.6 of the box wide
    and high by the spread)."""
    by_class: dict[str, list] = {}
    confirmed: dict[str, int] = {}
    for kill in found:
        confirmed[kill["class"]] = confirmed.get(kill["class"], 0) + kill["eggs"]
    for kill in found:
        if confirmed[kill["class"]] >= 5 and not kill["eggs"]:
            continue  # enough kills golden eggs confirm: those only
        by_class.setdefault(kill["class"], []).append(
            np.median(np.array(kill["aim"]), 0)
        )
    result = {}
    for cls, aims in by_class.items():
        a = np.array(aims)
        mid = np.median(a, 0)
        q1, q3 = np.percentile(a, [25, 75], axis=0)
        size = np.clip(q3 - q1, 0.25, 0.6)
        result[cls] = {
            "kills": len(a),
            "confirmed": confirmed[cls] >= 5,
            "aim": [round(float(v), 3) for v in mid],
            "quartiles": [
                [round(float(v), 3) for v in q1],
                [round(float(v), 3) for v in q3],
            ],
            "box": [
                round(float(mid[0] - size[0] / 2), 3),
                round(float(mid[1] - size[1] / 2), 3),
                round(float(mid[0] + size[0] / 2), 3),
                round(float(mid[1] + size[1] / 2), 3),
            ],
        }
    return result


def proposed(box: list[float], weak: list[float]) -> list[float]:
    """A weak-point box (``weak``, in the boss box's units) on a boss box
    (xyxy fractions), as xyxy fractions."""
    x0, y0, x1, y1 = box
    w, h = x1 - x0, y1 - y0
    return [x0 + weak[0] * w, y0 + weak[1] * h, x0 + weak[2] * w, y0 + weak[3] * h]


YES_NO_SCRIPT = """
const KEY = "agentone-weak-aim-" + document.body.dataset.run;
const CARDS = %CARDS%;
const cards = [...document.querySelectorAll(".card")];
function collect() {
  let yes = 0, no = 0;
  const out = cards.map((card) => {
    const k = Number(card.dataset.id);
    const pick = card.querySelector("input[type=radio]:checked");
    const answer = pick ? pick.value : null;
    yes += answer === "yes"; no += answer === "no";
    card.classList.toggle("is-wrong", answer === "no");
    return { ...CARDS[k], answer, note: card.querySelector("[name=note]").value.trim() };
  });
  document.querySelector("#count").textContent = `${yes} yes, ${no} no, ${out.length - yes - no} open`;
  return { run: document.body.dataset.run, cards: out };
}
function save() { try { localStorage.setItem(KEY, JSON.stringify(collect())); } catch (e) {} }
try {
  const saved = JSON.parse(localStorage.getItem(KEY) || "null");
  if (saved) for (const card of cards) {
    const got = saved.cards.find((c) => c.id === Number(card.dataset.id));
    if (!got) continue;
    if (got.answer) card.querySelector(`input[value=${got.answer}]`).checked = true;
    card.querySelector("[name=note]").value = got.note || "";
  }
} catch (e) {}
collect();
document.addEventListener("input", save);
document.addEventListener("change", save);
document.querySelector("#save").addEventListener("click", () => {
  const blob = new Blob([JSON.stringify(collect(), null, 1) + "\\n"], { type: "application/json" });
  const a = document.createElement("a");
  a.href = URL.createObjectURL(blob); a.download = document.body.dataset.file; a.click();
  URL.revokeObjectURL(a.href);
});
"""


def rect(b: list[float], colour: str, w: int, h: int) -> str:
    """An SVG rectangle of a box in fractions on a ``w`` x ``h`` picture."""
    return (
        f'<rect x="{b[0] * w:.1f}" y="{b[1] * h:.1f}" width="{(b[2] - b[0]) * w:.1f}" '
        f'height="{(b[3] - b[1]) * h:.1f}" stroke="{colour}"/>'
    )


def grab_session(entry: str, t: float) -> Image.Image | None:
    """The session video's frame at ``t`` s (720p), from the store entry's
    source."""
    from agentzero.detect.check import grab

    meta = json.loads((STORE / entry / "meta.json").read_text())
    return grab(Path(meta["video"]), t, meta.get("region"))


def yes_no_sheet(
    found: list[dict],
    weak: dict[str, dict],
    out: Path,
    per_class: int = 4,
    seed: int = 0,
) -> Path:
    """The sheet of the proposed weak-point boxes: up to ``per_class`` kills
    a boss (30 cards at most), each the frame of the kill's last aimed
    firing with the boss box (cyan), the proposed box (red) and the
    crosshair (white). Yes or no a card; Save writes
    ``weak-aim-check.json``."""
    from agentzero.detect.check import STYLE

    rng = np.random.default_rng(seed)
    items = []
    for cls in sorted(weak, key=lambda c: -weak[c]["kills"]):
        mine = [
            k
            for k in found
            if k["class"] == cls and (k["eggs"] or not weak[cls]["confirmed"])
        ]
        for i in rng.permutation(len(mine))[:per_class]:
            items.append(mine[int(i)])
    items = items[:30]
    cards_html, cards = [], []
    for n, kill in enumerate(items):
        image = grab_session(kill["entry"], kill["t_s"] - 0.1)
        if image is None:
            continue
        w, h = image.size
        box = kill["box"]
        weak_box = proposed(box, weak[kill["class"]]["box"])

        cx, cy = CROSSHAIR[0] * w, CROSSHAIR[1] * h
        svg = (
            rect(box, "#00e6ff", w, h)
            + rect(weak_box, "#ff3b3b", w, h)
            + f'<circle cx="{cx:.1f}" cy="{cy:.1f}" r="9" stroke="#fff" fill="none"/>'
        )
        k = len(cards)
        cards.append(
            {
                "id": k,
                "class": kill["class"],
                "entry": kill["entry"],
                "t_s": kill["t_s"],
                "boss_box": box,
                "weak_box": [round(v, 4) for v in weak_box],
            }
        )
        cards_html.append(
            f"""<section class="card" data-id="{k}">
  <div class="head"><span class="id">#{k + 1}</span><span class="tag you">{html.escape(kill["class"])}</span>
    <span class="meta">{html.escape(kill["entry"])} · {kill["t_s"]:.1f} s · the last second before it went, firing</span></div>
  <div class="body">
    <div class="pic"><img alt="frame" src="data:image/jpeg;base64,{jpeg_data(image)}">
      <svg viewBox="0 0 {w} {h}" preserveAspectRatio="none">{svg}</svg></div>
    <div class="side">
      <p>Is the <b style="color:#ff3b3b">red box</b> on the {html.escape(kill["class"].replace("_", " "))}'s weak point here (the place to shoot)?</p>
      <label class="wrong"><input type="radio" name="answer-{k}" value="yes"> Yes</label>
      <label class="wrong"><input type="radio" name="answer-{k}" value="no"> No</label>
      <input type="text" name="note" placeholder="Where it is instead (optional)">
    </div>
  </div>
</section>"""
        )
    note = (
        f"{len(cards)} kills in your sessions: a boss the detector lost while you fired at it, away "
        "from the screen's edge, inside a wave. The red box is where you aimed at that boss, in "
        "the median of your kills (the white circle: the crosshair; cyan: the boss as the detector "
        "boxed it). Yes when the red box is on the boss's weak point, no when it is not (say where "
        "in the note). Your answers stay in this browser; Save writes weak-aim-check.json."
    )
    script = YES_NO_SCRIPT.replace("%CARDS%", json.dumps(cards))
    page = f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Weak points by aim</title><style>{STYLE}
.pic circle {{ stroke-width: 3; vector-effect: non-scaling-stroke; }}</style></head>
<body data-file="weak-aim-check.json" data-run="aim-{seed}">
<header><h1>Weak points by aim</h1><span class="note">{html.escape(note)}</span>
<span class="count" id="count"></span>
<button class="primary" id="save">Save weak-aim-check.json</button></header>
<main>{"".join(cards_html)}
</main>
<script>{script}</script></body></html>
"""
    path = out / "weak-aim.html"
    path.write_text(page)
    return path


def main() -> None:
    """Command line entry point."""
    parser = argparse.ArgumentParser(description="Weak-point candidates.")
    parser.add_argument("command", choices=["near", "detect", "aim"])
    parser.add_argument("--out", type=Path, default=OUT)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--azu", action="store_true", help="detect: Azu's store jobs")
    parser.add_argument("--step", type=int, default=1, help="detect: every n-th frame")
    parser.add_argument(
        "--batch", type=int, default=32, help="detect: frames run at a time"
    )
    parser.add_argument(
        "--every",
        type=int,
        default=1,
        help="detect --azu: every n-th job (and every job of the held-out videos)",
    )
    args = parser.parse_args()
    if args.command == "near":
        naming_sheet(args.out, args.seed)
    elif args.command == "detect":
        if args.azu:
            jobs = sorted(
                p.parent
                for p in STORE.glob("*/*/meta.json")
                if p.parent.parent.name != "sessions"
            )
            held = pseudo.held_out_sources()
            entries = [
                job
                for i, job in enumerate(jobs)
                if i % args.every == 0 or f"video:{job.parent.name}" in held
            ]
            name = "aim-detections-azu.jsonl"
        else:
            entries = sorted(
                p.parent for p in (STORE / "sessions").glob("*/*/meta.json")
            )
            name = "aim-detections.jsonl"
        detect_store(
            args.checkpoint,
            args.out,
            entries,
            step=args.step,
            name=name,
            batch=args.batch,
        )
        print("done; detections in", args.out / name)
    else:
        found = kills(args.out / "aim-detections.jsonl")
        weak = offsets(found)
        (args.out / "aim-kills.json").write_text(
            json.dumps({"offsets": weak, "kills": found}, indent=1) + "\n"
        )
        for cls, row in sorted(weak.items(), key=lambda kv: -kv[1]["kills"]):
            every = sum(1 for k in found if k["class"] == cls)
            print(
                f"  {cls:<16}{every:>4} kills, {row['kills']:>3} used"
                f"{' (golden eggs seen)' if row['confirmed'] else ''}, aim {row['aim']}, "
                f"quartiles {row['quartiles']}, box {row['box']}"
            )
        path = yes_no_sheet(found, weak, args.out, seed=args.seed)
        print(f"done; {len(found)} kills, sheet {path}")


if __name__ == "__main__":
    main()
