"""Object discovery: the things on screen, found by SAM 2 and grouped by how
they look, so that a person names groups instead of drawing boxes.

1. ``--masks`` (a GPU): :data:`PER_ENTRY` frames of every store entry,
   drawn during its waves at least :data:`MIN_GAP` store frames apart
   (:func:`sample_frames`), go through SAM 2.1 tiny prompted with a grid
   of :data:`DENSE_GRID` points; of each prompt's three masks the best
   scored is kept when SAM 2 scores it :data:`MIN_IOU` or more, it holds
   when its threshold moves (:data:`MIN_STABILITY`), its area lies
   between :data:`MIN_AREA` and :data:`MAX_AREA` of the frame, it touches
   no edge and its centre is not under the HUD's corners
   (:data:`~agentzero.state.objectness.HUD_PATCHES`); overlapping masks
   (IoU above :data:`DEDUP_IOU`) count once (:func:`keep_masks`). Each
   mask gets a DINOv2 embedding (:func:`embed_masks`: the square crop
   around its box, :data:`CROP_MARGIN` wider, at 224 x 224 through
   ViT-S/14; the class token and the patch tokens averaged under the
   mask), its box, area, score and a :data:`THUMB` x :data:`THUMB` bit
   map of the mask in its box. ``<out>/masks.npz`` and ``frames.json``.
2. ``--cluster K``: spherical k-means of the embeddings (PCA to
   :data:`PCA_DIMS` first; the best of :data:`RESTARTS`):
   ``<out>/clusters.npz`` (each mask's cluster and its similarity to
   the centre, the centres in PCA space and the projection, so that new
   masks can be assigned later: :func:`assign`).
3. ``--sheet``: the naming sheet, ``<out>/sheet.html``, one card per
   cluster, largest first: example crops from different entries with
   the mask outlined, frames with the box drawn, where on screen the
   cluster's masks sit, a name field (suggestions from the Salmonids'
   names) and a "mixed" mark; the page saves the names as JSON
   (``object-names.json``: the cluster number to ``{name, mixed}``) and keeps
   them in the browser meanwhile. Clusters given one name merge.

Usage::

    uv run python -m agentzero.state.discover --masks --out runs/state/discover
    uv run python -m agentzero.state.discover --cluster 48 --sheet --out runs/state/discover
"""

import argparse
import base64
import html
import io
import json
import time
from collections.abc import Callable
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw
from torch.nn import functional as F
from torchcodec.decoders import VideoDecoder

from agentzero.state.objectness import HUD_PATCHES, MODEL
from agentzero.state.signals import FRAME, PATCH
from agentzero.state.store import EVERY, STORE, entries, entry_name, save_npz

OUT = STORE.parent / "state" / "discover"

PER_ENTRY = 40
"""Frames drawn per store entry."""

MIN_GAP = 20
"""Least store frames (2 s) between two drawn frames of an entry."""

DENSE_GRID = (12, 21)
"""Rows and columns of the point prompts (denser than the objectness
maps', to find small things)."""

MIN_IOU = 0.8
MIN_STABILITY = 0.85
"""SAM 2's own score a mask must reach, and the least share of the mask
at a logit of -1 still inside it at +1."""

MIN_AREA = 0.0003
MAX_AREA = 0.12
"""A mask's area as a share of the frame (34 to 13,500 store pixels)."""

DEDUP_IOU = 0.6

THUMB = 32
"""Side of the bit map of a mask in its box."""

CROP = 224
"""Side of the crop the embedding is made from."""

CROP_MARGIN = 1.4
"""The crop's side over the box's longer side."""

MIN_CROP = 20.0
"""Least crop side in store pixels."""

EMBED_BATCH = 64

PROMPT_CHUNK = 84
"""Prompts through SAM 2's mask decoder at once (each holds its own copy
of the image's features there)."""

PCA_DIMS = 96
RESTARTS = 3
ITERATIONS = 40

ROUND_FIVE_MIN = 60
"""Round 5 leaves a round 4 group with fewer masks than this."""

SALMONIDS = (
    "Smallfry",
    "Chum",
    "Cohock",
    "Snatcher",
    "Steelhead",
    "Flyfish",
    "Steel Eel",
    "Stinger",
    "Maws",
    "Scrapper",
    "Drizzler",
    "Fish Stick",
    "Flipper-Flopper",
    "Big Shot",
    "Slammin' Lid",
    "Goldie",
    "Griller",
    "Mudmouth",
    "Gold Mudmouth",
    "Chinook",
    "Mothership",
    "Cohozuna",
    "Horrorboros",
    "Megalodontia",
    "Triumvirate",
    "golden egg",
    "power egg",
    "basket",
    "teammate",
    "teammate down (lifebuoy)",
    "own character",
    "own ink",
    "Salmonid ink",
    "terrain",
    "HUD",
    "Flyfish missile",
    "Steelhead bomb",
    "Big Shot cannon",
    "Drizzler storm",
    "Drizzler torpedo",
    "egg cannon",
    "junk",
)
"""Name suggestions for the sheet (any name may be typed)."""


def sample_frames(
    store: Path, per_entry: int = PER_ENTRY, seed: int = 0
) -> list[tuple[str, int, float]]:
    """``(entry name, store frame, time in the source)`` of the frames
    drawn: per entry, ``per_entry`` frames during its waves, at least
    :data:`MIN_GAP` apart, in order."""
    rng = np.random.default_rng(seed)
    out = []
    for entry in entries(store):
        if not (entry / "frames.mp4").is_file():
            continue
        meta = json.loads((entry / "meta.json").read_text())
        t = np.load(entry / "signals.npz")["t_s"].astype(np.float64)
        inside = np.zeros(len(t), bool)
        for w in meta.get("waves", []):
            inside |= (t >= w["start_s"]) & (t <= w["end_s"])
        candidates = np.flatnonzero(inside)
        rng.shuffle(candidates)
        chosen: list[int] = []
        for k in candidates:
            if all(abs(int(k) - c) >= MIN_GAP for c in chosen):
                chosen.append(int(k))
            if len(chosen) >= per_entry:
                break
        name = entry_name(store, entry)
        out += [(name, k, float(t[k])) for k in sorted(chosen)]
    return out


def hud_cells() -> np.ndarray:
    """bool ``[rows, cols]`` of the patches under the HUD's corners."""
    rows, cols = FRAME[0] // PATCH, FRAME[1] // PATCH
    out = np.zeros((rows, cols), bool)
    for r, c in HUD_PATCHES:
        out[r, c] = True
    return out


RELAXED = {"min_iou": 0.5, "min_stability": 0.7, "edge": False}
"""The filters of the relaxed pass (:func:`write_pass`'s ``filters``): the
audit of the player's labelled frames found SAM 2's score below 0.8 for
half to two thirds of the Salmonids, and the edge rule dropping a third
of the Stingers and Steelheads."""


def keep_masks(
    logits: torch.Tensor,
    scores: torch.Tensor,
    hud: torch.Tensor,
    min_iou: float = MIN_IOU,
    min_stability: float = MIN_STABILITY,
    edge: bool = True,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """The kept masks of one frame (see the module).

    Args:
        logits: float ``[P, H, W]``, each prompt's best mask's logits at
            the frame's size.
        scores: float ``[P]``, SAM 2's scores of those masks.
        hud: bool ``[rows, cols]``, the patches whose masks are the HUD's.
        min_iou, min_stability: the least score and stability.
        edge: whether a mask touching the frame's edge is dropped.

    Returns:
        bool masks ``[M, H, W]``, their scores ``[M]`` and stabilities
        ``[M]``, best scored first.
    """
    h, w = logits.shape[-2:]
    masks = logits > 0
    area = masks.flatten(1).float().mean(1)
    inner = (logits > 1).flatten(1).sum(1).float()
    outer = (logits > -1).flatten(1).sum(1).float()
    stability = inner / outer.clamp(min=1)
    touches = (
        masks[:, 0].any(1) | masks[:, -1].any(1) | masks[:, :, 0].any(1)
    ) | masks[:, :, -1].any(1)
    ys = torch.arange(h, device=logits.device, dtype=torch.float32)
    xs = torch.arange(w, device=logits.device, dtype=torch.float32)
    weight = masks.float()
    total = weight.flatten(1).sum(1).clamp(min=1)
    cy = (weight.sum(2) * ys).sum(1) / total
    cx = (weight.sum(1) * xs).sum(1) / total
    under_hud = hud[
        (cy // PATCH).long().clamp(0, hud.shape[0] - 1),
        (cx // PATCH).long().clamp(0, hud.shape[1] - 1),
    ]
    ok = (
        (scores >= min_iou)
        & (stability >= min_stability)
        & (area >= MIN_AREA)
        & (area <= MAX_AREA)
        & ~(touches & edge)
        & ~under_hud
    )
    index = torch.nonzero(ok).flatten()
    index = index[torch.argsort(scores[index], descending=True)]
    flat = masks[index].flatten(1)
    flat = flat.half() if flat.is_cuda else flat.float()
    inter = (flat @ flat.T).float()
    size = flat.float().sum(1)
    iou = (inter / (size[:, None] + size[None, :] - inter).clamp(min=1)).cpu().numpy()
    kept: list[int] = []
    for i in range(len(index)):  # best scored first
        if not kept or iou[i, kept].max() <= DEDUP_IOU:
            kept.append(i)
    chosen = index[torch.tensor(kept, dtype=torch.long, device=logits.device)]
    return masks[chosen], scores[chosen], stability[chosen]


def boxes_of(masks: torch.Tensor) -> torch.Tensor:
    """float ``[M, 4]``: each mask's ``x0, y0, x1, y1`` (pixel edges)."""
    rows = masks.any(2)
    cols = masks.any(1)
    h, w = masks.shape[-2:]
    y = torch.arange(h, device=masks.device)
    x = torch.arange(w, device=masks.device)
    y0 = torch.where(rows, y, h).min(1).values
    y1 = torch.where(rows, y, -1).max(1).values + 1
    x0 = torch.where(cols, x, w).min(1).values
    x1 = torch.where(cols, x, -1).max(1).values + 1
    return torch.stack([x0, y0, x1, y1], 1).float()


def crop_boxes(boxes: torch.Tensor) -> torch.Tensor:
    """Square crops around boxes, :data:`CROP_MARGIN` wider, at least
    :data:`MIN_CROP`: float ``[M, 4]``."""
    cx = (boxes[:, 0] + boxes[:, 2]) / 2
    cy = (boxes[:, 1] + boxes[:, 3]) / 2
    side = (
        torch.maximum(boxes[:, 2] - boxes[:, 0], boxes[:, 3] - boxes[:, 1])
        * CROP_MARGIN
    ).clamp(min=MIN_CROP)
    return torch.stack([cx - side / 2, cy - side / 2, cx + side / 2, cy + side / 2], 1)


class Discoverer:
    """SAM 2 and DINOv2 on one device, the prompts a grid of ``grid``
    points."""

    def __init__(
        self,
        device: torch.device,
        grid: tuple[int, int] = DENSE_GRID,
        filters: dict | None = None,
    ):
        from transformers import Dinov2Model, Sam2Model, Sam2Processor

        from agentzero.state.model import BACKBONE, MEAN, STD

        self.device = device
        dtype = torch.bfloat16 if device.type == "cuda" else torch.float32
        processor = Sam2Processor.from_pretrained(MODEL).image_processor
        self.side = processor.size["height"]
        self.sam = Sam2Model.from_pretrained(MODEL).to(device, dtype=dtype).eval()
        self.dino = Dinov2Model.from_pretrained(BACKBONE).to(device, dtype=dtype).eval()
        self.dtype = dtype
        self.sam_mean = torch.tensor(processor.image_mean, device=device).view(
            1, 3, 1, 1
        )
        self.sam_std = torch.tensor(processor.image_std, device=device).view(1, 3, 1, 1)
        self.mean = torch.tensor(MEAN, device=device).view(1, 3, 1, 1)
        self.std = torch.tensor(STD, device=device).view(1, 3, 1, 1)
        rows, cols = grid
        ys = (np.arange(rows) + 0.5) / rows * self.side
        xs = (np.arange(cols) + 0.5) / cols * self.side
        points = np.array([[[x, y]] for y in ys for x in xs], np.float32)
        self.points = torch.from_numpy(points)[None].to(device, dtype)  # [1, P, 1, 2]
        self.labels = torch.ones(1, len(points), 1, dtype=torch.long, device=device)
        self.hud = torch.from_numpy(hud_cells()).to(device)
        self.filters = filters

    @torch.no_grad()
    def masks_batch(self, frames: torch.Tensor) -> list[tuple[torch.Tensor, ...]]:
        """The kept masks of each RGB frame of uint8 ``[B, H, W, 3]`` on the
        device (:func:`keep_masks`), the image resized and normalised as
        SAM 2's processor does it."""
        x = frames.permute(0, 3, 1, 2).float() / 255
        x = F.interpolate(
            x, (self.side, self.side), mode="bilinear", align_corners=False
        )
        pixels = ((x - self.sam_mean) / self.sam_std).to(self.dtype)
        embeddings = self.sam.get_image_embeddings(pixels)
        out = []
        for b in range(len(frames)):
            mine = [e[b : b + 1] for e in embeddings]
            scores, low = [], []
            for start in range(0, self.points.shape[1], PROMPT_CHUNK):
                result = self.sam(
                    image_embeddings=mine,
                    input_points=self.points[:, start : start + PROMPT_CHUNK],
                    input_labels=self.labels[:, start : start + PROMPT_CHUNK],
                    multimask_output=True,
                )
                iou = result.iou_scores[0].float()  # [p, 3]
                best = iou.argmax(1)
                chosen = torch.arange(len(best), device=iou.device)
                scores.append(iou[chosen, best])
                low.append(result.pred_masks[0][chosen, best].float())
            logits = F.interpolate(
                torch.cat(low)[:, None], FRAME, mode="bilinear", align_corners=False
            )[:, 0]
            out.append(
                keep_masks(logits, torch.cat(scores), self.hud, **(self.filters or {}))
            )
        return out

    def masks(self, frame: np.ndarray) -> tuple[torch.Tensor, ...]:
        """The kept masks of one RGB frame ``[H, W, 3]``."""
        return self.masks_batch(torch.from_numpy(frame).to(self.device)[None])[0]

    @torch.no_grad()
    def embed(self, frame: np.ndarray, masks: torch.Tensor) -> torch.Tensor:
        """float ``[M, 768]``: each mask's crop's class token and its patch
        tokens averaged under the mask (:func:`embed_masks`)."""
        image = torch.from_numpy(frame).to(self.device)[None]
        index = torch.zeros(len(masks), dtype=torch.long, device=self.device)
        return embed_masks(self, image, masks, index)


@torch.no_grad()
def embed_masks(
    model: Discoverer, frames: torch.Tensor, masks: torch.Tensor, index: torch.Tensor
) -> torch.Tensor:
    """float ``[M, 768]`` of masks ``[M, H, W]`` on frames uint8 ``[B, H,
    W, 3]`` (``index``: each mask's frame): the class token of the square
    crop around each mask's box (:func:`crop_boxes`) at :data:`CROP` and
    the crop's patch tokens averaged under the mask."""
    from torchvision.ops import roi_align

    if not len(masks):
        return torch.zeros((0, 768), device=model.device)
    image = frames.permute(0, 3, 1, 2).float()
    boxes = crop_boxes(boxes_of(masks))
    rois = torch.cat([index[:, None].float(), boxes], 1)
    out = []
    for start in range(0, len(rois), EMBED_BATCH):
        part = rois[start : start + EMBED_BATCH]
        crops = roi_align(image, part, (CROP, CROP), aligned=True)
        own = torch.arange(len(part), device=part.device, dtype=part.dtype)[:, None]
        weights = roi_align(
            masks[start : start + EMBED_BATCH, None].float(),
            torch.cat([own, part[:, 1:]], 1),
            (CROP // 14, CROP // 14),
            aligned=True,
        )[:, 0]
        x = ((crops / 255 - model.mean) / model.std).to(model.dtype)
        hidden = model.dino(pixel_values=x).last_hidden_state.float()
        cls, patches = hidden[:, 0], hidden[:, 1:]
        w = weights.flatten(1)
        w = w / w.sum(1, keepdim=True).clamp(min=1e-6)
        pooled = (patches * w[:, :, None]).sum(1)
        out.append(torch.cat([cls, pooled], 1))
    return torch.cat(out)


def thumbs(masks: torch.Tensor) -> np.ndarray:
    """uint8 ``[M, THUMB * THUMB / 8]``: each mask in its box at
    :data:`THUMB` x :data:`THUMB`, packed bits."""
    from torchvision.ops import roi_align

    if not len(masks):
        return np.zeros((0, THUMB * THUMB // 8), np.uint8)
    boxes = boxes_of(masks)
    rois = torch.cat(
        [
            torch.arange(len(boxes), device=boxes.device, dtype=boxes.dtype)[:, None],
            boxes,
        ],
        1,
    )
    small = roi_align(masks[:, None].float(), rois, (THUMB, THUMB), aligned=True)
    bits = (small[:, 0] > 0.5).cpu().numpy().reshape(len(masks), -1)
    return np.packbits(bits, axis=1)


def write_masks(store: Path, out: Path, device: torch.device, per_entry: int) -> None:
    """Step 1 (see the module)."""
    frames = sample_frames(store, per_entry)
    print(
        f"{len(frames)} frames from {len({f[0] for f in frames})} entries", flush=True
    )
    model = Discoverer(device)
    rows: dict[str, list] = {
        "frame": [],
        "box": [],
        "area": [],
        "score": [],
        "stability": [],
        "thumb": [],
        "emb": [],
    }
    started = time.time()
    by_entry: dict[str, list[int]] = {}
    for i, (name, k, _) in enumerate(frames):
        by_entry.setdefault(name, []).append(i)
    done = 0
    for name, index in by_entry.items():
        decoder = VideoDecoder(
            str(store / name / "frames.mp4"), dimension_order="NHWC", seek_mode="exact"
        )
        pictures = decoder.get_frames_at([frames[i][1] for i in index]).data.numpy()
        for i, picture in zip(index, pictures):
            masks, scores, stability = model.masks(picture)
            emb = model.embed(picture, masks)
            boxes = boxes_of(masks)
            rows["frame"].append(np.full(len(masks), i, np.int32))
            rows["box"].append(boxes.cpu().numpy().astype(np.float32))
            rows["area"].append(
                masks.flatten(1).float().mean(1).cpu().numpy().astype(np.float32)
            )
            rows["score"].append(scores.cpu().numpy().astype(np.float32))
            rows["stability"].append(stability.cpu().numpy().astype(np.float32))
            rows["thumb"].append(thumbs(masks))
            rows["emb"].append(emb.cpu().numpy().astype(np.float16))
            done += 1
        count = sum(len(r) for r in rows["frame"])
        print(
            f"step {done}/{len(frames)} {name}: {count} masks so far, {(time.time() - started) / done:.2f} s a frame",
            flush=True,
        )
    out.mkdir(parents=True, exist_ok=True)
    arrays = {key: np.concatenate(value) for key, value in rows.items()}
    np.savez(out / "masks.npz", **arrays)
    (out / "frames.json").write_text(
        json.dumps(
            [{"entry": n, "frame": k, "t_s": round(t, 2)} for n, k, t in frames],
            indent=0,
        )
        + "\n"
    )
    print(
        f"done; {len(arrays['frame'])} masks on {len(frames)} frames, {(time.time() - started) / 60:.1f} min",
        flush=True,
    )


PASS_GRID = (9, 16)
"""The prompts of the pass over the store (:func:`write_pass`)."""

SESSION_EVERY = 10
JOB_EVERY = 20
"""Store frames between the pass's frames: 1 Hz in the player's sessions,
0.5 Hz in the corpus's jobs."""

RELAXED_GRID = (15, 27)
"""The relaxed pass's prompts: a point every 17 store pixels (the audit
found a third of the Snatchers between the 12 x 21 grid's points)."""

PASS_BATCH = 4
"""Frames through SAM 2's image encoder at once in the pass."""

MASKS = STORE.parent / "state-masks"
"""The pass's output, ``<entry name>/masks.npz`` each."""

RELAXED_MASKS = STORE.parent / "state-masks-relaxed"
"""The relaxed pass's output (rounds 3 to 5b)."""

SEEDS = STORE.parent / "state" / "seeds"
"""The player's Inkspector boxes (:mod:`agentzero.state.seeds`)."""


def torch_features(emb: torch.Tensor) -> torch.Tensor:
    """:func:`features` on the device."""
    cls, pooled = emb[:, :384], emb[:, 384:]
    cls = cls / (cls.norm(dim=1, keepdim=True) + 1e-6)
    pooled = pooled / (pooled.norm(dim=1, keepdim=True) + 1e-6)
    return torch.cat([cls, pooled], 1) * 0.5**0.5


@torch.no_grad()
def write_pass(
    store: Path,
    out: Path,
    clusters_path: Path,
    device: torch.device,
    sessions_only: bool = False,
    limit: int = 0,
    job_every: int = JOB_EVERY,
    max_minutes: float = 0.0,
    session_every: int = SESSION_EVERY,
    grid: tuple[int, int] = PASS_GRID,
    filters: dict | None = None,
) -> None:
    """Every entry's masks, the player's sessions first, as
    ``<out>/<entry name>/masks.npz``: each mask's store ``frame``,
    ``box``, ``area``, ``score``, ``stability``, its cluster
    (``cluster``, ``similarity``, :func:`assign`'s rule), its embedding in
    the clusters' PCA space (``pca`` float16, so that names or a new
    clustering need no GPU) and its ``thumb``; ``frames`` lists the
    frames looked at (a frame without masks has none). Stops before an
    entry once ``max_minutes`` have passed (0: never), so that a run fits
    in a slot of the queue; a later run goes on where it stopped."""
    clusters = np.load(clusters_path)
    mean = torch.from_numpy(clusters["mean"]).to(device)
    axes = torch.from_numpy(clusters["axes"]).to(device)
    centres = torch.from_numpy(clusters["centres"]).to(device)
    model = Discoverer(device, grid, filters)
    names = [entry_name(store, e) for e in entries(store)]
    names = sorted(names, key=lambda n: (not n.startswith("sessions/"), n))
    if sessions_only:
        names = [n for n in names if n.startswith("sessions/")]
    done = 0
    begun = time.time()
    for name in names:
        target = out / name / "masks.npz"
        if target.is_file() or not (store / name / "frames.mp4").is_file():
            continue
        if max_minutes and time.time() - begun > max_minutes * 60:
            print(f"stopping: {max_minutes:.0f} min passed", flush=True)
            break
        started = time.time()
        meta = json.loads((store / name / "meta.json").read_text())
        every = session_every if meta.get("kind") == "session" else job_every
        index = np.arange(0, meta["frames"], every)
        decoder = VideoDecoder(
            str(store / name / "frames.mp4"), dimension_order="NHWC", seek_mode="exact"
        )
        rows: dict[str, list] = {
            k: []
            for k in (
                "frame",
                "box",
                "area",
                "score",
                "stability",
                "cluster",
                "similarity",
                "pca",
                "thumb",
            )
        }
        for chunk in range(0, len(index), 32):
            wanted = index[chunk : chunk + 32]
            pictures = decoder.get_frames_at(wanted.tolist()).data.to(device)
            for b in range(0, len(wanted), PASS_BATCH):
                batch = pictures[b : b + PASS_BATCH]
                found = model.masks_batch(batch)
                masks = torch.cat([f[0] for f in found])
                if not len(masks):
                    continue
                which = torch.cat(
                    [
                        torch.full((len(f[0]),), i, dtype=torch.long, device=device)
                        for i, f in enumerate(found)
                    ]
                )
                emb = embed_masks(model, batch, masks, which)
                y = (torch_features(emb) - mean) @ axes.T
                y = y / (y.norm(dim=1, keepdim=True) + 1e-6)
                sim = y @ centres.T
                best = sim.argmax(1)
                rows["frame"].append(wanted[b + which.cpu().numpy()].astype(np.int32))
                rows["box"].append(boxes_of(masks).cpu().numpy().astype(np.float32))
                rows["area"].append(
                    masks.flatten(1).float().mean(1).cpu().numpy().astype(np.float16)
                )
                rows["score"].append(
                    torch.cat([f[1] for f in found]).cpu().numpy().astype(np.float16)
                )
                rows["stability"].append(
                    torch.cat([f[2] for f in found]).cpu().numpy().astype(np.float16)
                )
                rows["cluster"].append(best.cpu().numpy().astype(np.int16))
                rows["similarity"].append(
                    sim.gather(1, best[:, None])[:, 0].cpu().numpy().astype(np.float16)
                )
                rows["pca"].append(y.cpu().numpy().astype(np.float16))
                rows["thumb"].append(thumbs(masks))
        arrays = {k: np.concatenate(v) if v else np.zeros(0) for k, v in rows.items()}
        arrays["frames"] = index.astype(np.int32)
        target.parent.mkdir(parents=True, exist_ok=True)
        save_npz(target, arrays)
        done += 1
        seconds = time.time() - started
        print(
            f"step {done}/{len(names)} {name}: {len(arrays['frames'])} frames, {len(arrays['frame'])} masks, {seconds / max(len(index), 1):.3f} s a frame",
            flush=True,
        )
        if limit and done >= limit:
            break
    print(f"done; {done} entries", flush=True)


def features(emb: np.ndarray) -> np.ndarray:
    """The clustering features of embeddings ``[N, 768]``: the class token
    and the pooled tokens each scaled to unit length, concatenated."""
    x = emb.astype(np.float32)
    cls, pooled = x[:, :384], x[:, 384:]
    cls /= np.linalg.norm(cls, axis=1, keepdims=True) + 1e-6
    pooled /= np.linalg.norm(pooled, axis=1, keepdims=True) + 1e-6
    return np.concatenate([cls * 0.5**0.5, pooled * 0.5**0.5], 1)


def pca(x: np.ndarray, dims: int, sample: int = 50000, seed: int = 0):
    """The mean and the top ``dims`` axes ``[dims, D]`` of ``x``."""
    rng = np.random.default_rng(seed)
    part = x[rng.choice(len(x), min(sample, len(x)), replace=False)]
    mean = part.mean(0)
    _, _, vt = np.linalg.svd(part - mean, full_matrices=False)
    return mean, vt[:dims]


def project(x: np.ndarray, mean: np.ndarray, axes: np.ndarray) -> np.ndarray:
    """Features in PCA space, each scaled to unit length."""
    y = (x - mean) @ axes.T
    return y / (np.linalg.norm(y, axis=1, keepdims=True) + 1e-6)


def kmeans(
    y: np.ndarray, k: int, seed: int, iterations: int = ITERATIONS
) -> tuple[np.ndarray, np.ndarray, float]:
    """Spherical k-means (k-means++ seeding): centres ``[k, D]``, each
    row's cluster and the mean similarity to its centre."""
    rng = np.random.default_rng(seed)
    yt = torch.from_numpy(y)
    centres = [yt[rng.integers(len(yt))]]
    best_sim = (yt @ centres[0]).clone()
    for _ in range(1, k):
        dist = (1 - best_sim).clamp(min=0) ** 2
        p = (dist / dist.sum()).numpy().astype(np.float64)
        p /= p.sum()
        centres.append(yt[rng.choice(len(yt), p=p)])
        best_sim = torch.maximum(best_sim, yt @ centres[-1])
    c = torch.stack(centres)
    for _ in range(iterations):
        sim = yt @ c.T
        label = sim.argmax(1)
        new = torch.zeros_like(c).index_add_(0, label, yt)
        empty = torch.bincount(label, minlength=k) == 0
        if empty.any():  # reseed an empty cluster at the worst-fitting row
            worst = sim.max(1).values.argsort()[: int(empty.sum())]
            new[empty] = yt[worst]
        c = new / new.norm(dim=1, keepdim=True).clamp(min=1e-6)
    sim = yt @ c.T
    label = sim.argmax(1)
    fit = float(sim.max(1).values.mean())
    return c.numpy(), label.numpy(), fit


def cluster(out: Path, k: int) -> dict:
    """Step 2 (see the module)."""
    data = np.load(out / "masks.npz")
    x = features(data["emb"])
    mean, axes = pca(x, PCA_DIMS)
    y = project(x, mean, axes).astype(np.float32)
    best = None
    for seed in range(RESTARTS):
        centres, label, fit = kmeans(y, k, seed)
        print(f"restart {seed}: mean similarity {fit:.4f}", flush=True)
        if best is None or fit > best[2]:
            best = (centres, label, fit)
    centres, label, fit = best
    similarity = (y * centres[label]).sum(1)
    np.savez(
        out / "clusters.npz",
        label=label.astype(np.int16),
        similarity=similarity.astype(np.float32),
        centres=centres.astype(np.float32),
        mean=mean.astype(np.float32),
        axes=axes.astype(np.float32),
    )
    sizes = np.bincount(label, minlength=k)
    print(
        f"done; {k} clusters, sizes {sorted(sizes.tolist(), reverse=True)}, mean similarity {fit:.3f}",
        flush=True,
    )
    return {"k": k, "sizes": sizes.tolist(), "fit": fit}


def assign(emb: np.ndarray, clusters: dict) -> tuple[np.ndarray, np.ndarray]:
    """Each new embedding's cluster and similarity to its centre, with
    ``clusters`` as loaded from ``clusters.npz``."""
    y = project(features(emb), clusters["mean"], clusters["axes"])
    sim = y @ clusters["centres"].T
    label = sim.argmax(1)
    return label, sim[np.arange(len(label)), label]


def jpeg(image: Image.Image, quality: int = 82) -> str:
    """A data URI of an image as JPEG."""
    buf = io.BytesIO()
    image.convert("RGB").save(buf, "JPEG", quality=quality)
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode()


def outline(bits: np.ndarray) -> np.ndarray:
    """bool ``[THUMB, THUMB]``: the edge pixels of a mask's bit map."""
    m = bits.astype(bool)
    pad = np.pad(m, 1)
    inner = pad[:-2, 1:-1] & pad[2:, 1:-1] & pad[1:-1, :-2] & pad[1:-1, 2:] & m
    return m & ~inner


def crop_picture(
    frame: np.ndarray, box: np.ndarray, bits: np.ndarray, size: int = 96
) -> Image.Image:
    """A crop around a mask's box, upscaled to ``size``, the mask's edge
    drawn in magenta."""
    x0, y0, x1, y1 = box
    side = max(x1 - x0, y1 - y0) * CROP_MARGIN
    side = max(side, MIN_CROP)
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    left, top = cx - side / 2, cy - side / 2
    image = Image.fromarray(frame).crop(
        tuple(round(float(v)) for v in (left, top, left + side, top + side))
    )
    image = image.resize((size, size), Image.BICUBIC)
    edge = outline(np.unpackbits(bits)[: THUMB * THUMB].reshape(THUMB, THUMB))
    scale = size / side
    bx0, by0 = (x0 - left) * scale, (y0 - top) * scale
    bw, bh = (x1 - x0) * scale, (y1 - y0) * scale
    draw = ImageDraw.Draw(image)
    ys, xs = np.nonzero(edge)
    for y, x in zip(ys, xs):
        px = bx0 + (x + 0.5) / THUMB * bw
        py = by0 + (y + 0.5) / THUMB * bh
        draw.point((px, py), fill=(255, 0, 255))
    return image


def context_picture(frame: np.ndarray, box: np.ndarray) -> Image.Image:
    """The whole frame with the box drawn."""
    image = Image.fromarray(frame).copy()
    draw = ImageDraw.Draw(image)
    x0, y0, x1, y1 = box
    draw.rectangle((x0 - 2, y0 - 2, x1 + 1, y1 + 1), outline=(255, 0, 255), width=2)
    return image


def pick_examples(
    members: np.ndarray, similarity: np.ndarray, entry_of: np.ndarray, count: int
) -> list[int]:
    """Up to ``count`` members, the most typical first, at most two from
    an entry until every entry had its turn."""
    order = members[np.argsort(-similarity[members])]
    # Typical but not only the core: take from the best 60%
    order = order[: max(count, int(len(order) * 0.6))]
    chosen: list[int] = []
    per: dict[int, int] = {}
    for limit in (2, 4, 1 << 30):
        for i in order:
            if len(chosen) >= count:
                break
            if i in chosen or per.get(int(entry_of[i]), 0) >= limit:
                continue
            chosen.append(int(i))
            per[int(entry_of[i])] = per.get(int(entry_of[i]), 0) + 1
    return chosen


def position_svg(boxes: np.ndarray, rows: int = 9, cols: int = 16) -> str:
    """A small heat map of where a cluster's masks sit on screen, the
    crosshair marked."""
    h, w = FRAME
    cy = ((boxes[:, 1] + boxes[:, 3]) / 2 / h * rows).astype(int).clip(0, rows - 1)
    cx = ((boxes[:, 0] + boxes[:, 2]) / 2 / w * cols).astype(int).clip(0, cols - 1)
    grid = np.zeros((rows, cols))
    np.add.at(grid, (cy, cx), 1)
    grid /= grid.max() or 1
    cell = 8
    parts = [
        f'<svg class="pos" width="{cols * cell}" height="{rows * cell}" viewBox="0 0 {cols * cell} {rows * cell}" role="img" aria-label="where on screen">'
    ]
    for r in range(rows):
        for c in range(cols):
            if grid[r, c] > 0:
                parts.append(
                    f'<rect x="{c * cell}" y="{r * cell}" width="{cell}" height="{cell}" fill="var(--heat)" fill-opacity="{0.15 + 0.85 * grid[r, c]:.2f}"/>'
                )
    mx, my = cols * cell / 2, rows * cell / 2
    parts.append(
        f'<path d="M{mx - 5} {my}H{mx + 5}M{mx} {my - 5}V{my + 5}" stroke="var(--fg)" stroke-width="1"/></svg>'
    )
    return "".join(parts)


SHEET_STYLE = """
:root { --bg: #f6f5f2; --card: #fff; --fg: #1d1d1f; --muted: #6b6b70; --line: #dcdad4;
  --heat: #d94f00; --accent: #7a3cff; color-scheme: light dark; }
@media (prefers-color-scheme: dark) { :root { --bg: #151517; --card: #1f1f22; --fg: #ececee;
  --muted: #9a9aa2; --line: #333338; --heat: #ff8a3d; --accent: #a98bff; } }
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
.crops { display: flex; flex-wrap: wrap; gap: 4px; }
.crops img { width: 96px; height: 96px; border-radius: 4px; image-rendering: auto; }
.ctx { display: flex; flex-wrap: wrap; gap: 6px; margin-top: 6px; align-items: flex-end; }
.ctx img { width: 224px; max-width: 100%; border-radius: 4px; }
.pos { border: 1px solid var(--line); border-radius: 3px; background: var(--bg); }
.named { border-color: var(--accent); }
.chips { margin: 0 0 8px; color: var(--muted); font-size: 12.5px; display: flex; gap: 6px; flex-wrap: wrap; align-items: center; }
.chip { padding: 2px 8px; border-radius: 12px; font-size: 12.5px; }
"""

SHEET_SCRIPT = """
const KEY = "agentzero-discover-names-" + document.body.dataset.run;
const fields = [...document.querySelectorAll("[data-cluster]")];
function collect() {
  const clusters = {};
  for (const card of fields) {
    const name = card.querySelector("input[type=text]").value.trim();
    const mixed = card.querySelector("input[type=checkbox]").checked;
    card.classList.toggle("named", !!name);
    if (name || mixed) clusters[card.dataset.cluster] = { name, mixed };
  }
  return { run: document.body.dataset.run, k: fields.length, clusters };
}
function save() { try { localStorage.setItem(KEY, JSON.stringify(collect())); } catch (e) {} }
try {
  const saved = JSON.parse(localStorage.getItem(KEY) || "null");
  if (saved) for (const card of fields) {
    const got = saved.clusters[card.dataset.cluster];
    if (got) { card.querySelector("input[type=text]").value = got.name || "";
      card.querySelector("input[type=checkbox]").checked = !!got.mixed; }
  }
} catch (e) {}
collect();
document.addEventListener("input", save);
document.addEventListener("click", (event) => {
  const chip = event.target.closest("[data-fill]");
  if (!chip) return;
  const input = chip.closest("[data-cluster]").querySelector("input[type=text]");
  input.value = chip.dataset.fill;
  collect(); save();
});
document.querySelector("#save").addEventListener("click", () => {
  const blob = new Blob([JSON.stringify(collect(), null, 1) + "\\n"], { type: "application/json" });
  const a = document.createElement("a");
  a.href = URL.createObjectURL(blob); a.download = document.body.dataset.file || "names.json"; a.click();
  URL.revokeObjectURL(a.href);
});
"""


def chain_order(centres: np.ndarray, sizes: np.ndarray) -> list[int]:
    """The clusters in an order that keeps alike ones together: from the
    largest, each next the one most like the last that is left."""
    sim = centres @ centres.T
    order = [int(np.argmax(sizes))]
    left = set(range(len(centres))) - set(order)
    while left:
        last = order[-1]
        order.append(max(left, key=lambda c: sim[last, c]))
        left.discard(order[-1])
    return order


def write_sheet(
    path: Path,
    store: Path,
    masks: dict[str, np.ndarray],
    entry_names: list[str],
    label: np.ndarray,
    similarity: np.ndarray,
    centres: np.ndarray,
    run: str,
    file: str,
    note: str,
    hints: dict[int, str] | None = None,
    options: tuple[str, ...] = SALMONIDS,
    examples: int = 24,
    contexts: int = 3,
    suggestions: dict[int, list[tuple[str, float]]] | None = None,
    shown: list[int] | None = None,
    hint_from: str = "round 1",
    picture: Callable[[int], Image.Image] | None = None,
    picture_px: int = 96,
) -> Path:
    """A naming sheet (see the module) of masks: ``entry`` (an index into
    ``entry_names``), ``frame`` (the store frame), ``box``, ``thumb`` and
    ``area`` per mask, each mask's cluster (``label``) and its similarity
    to the cluster's centre. ``hints`` prefill a cluster's name field
    (noted as ``hint_from``'s name);
    the page saves ``file`` and keeps the names in the browser under
    ``run``. ``picture``, when given, makes each mask's picture (an index
    into ``masks``) instead of :func:`crop_picture` on the store's frame,
    shown at ``picture_px``."""
    k = len(centres)
    chosen: dict[int, list[int]] = {}
    for c in range(k):
        members = np.flatnonzero(label == c)
        chosen[c] = pick_examples(members, similarity, masks["entry"], examples)
    needed: dict[int, set[int]] = {}
    for picked in chosen.values():
        for i in picked if picture is None else picked[:contexts]:
            needed.setdefault(int(masks["entry"][i]), set()).add(int(masks["frame"][i]))
    pictures: dict[tuple[int, int], np.ndarray] = {}
    times: dict[int, np.ndarray] = {}
    for e, ks in needed.items():
        name = entry_names[e]
        decoder = VideoDecoder(
            str(store / name / "frames.mp4"), dimension_order="NHWC", seek_mode="exact"
        )
        ks = sorted(ks)
        for kk, frame in zip(ks, decoder.get_frames_at(ks).data.numpy()):
            pictures[(e, kk)] = frame
    for picked in chosen.values():
        for e in {int(masks["entry"][i]) for i in picked} - set(times):
            times[e] = np.load(store / entry_names[e] / "signals.npz")["t_s"]
    sizes = np.bincount(label, minlength=k)
    cards = []
    for c in chain_order(centres, sizes):
        members = np.flatnonzero(label == c)
        if not len(members) or (shown is not None and int(c) not in shown):
            continue
        crops, frames_html = [], []
        for n, i in enumerate(chosen[int(c)]):
            e, kk = int(masks["entry"][i]), int(masks["frame"][i])
            title = html.escape(f"{entry_names[e]} at {float(times[e][kk]):.1f} s")
            crop = (
                crop_picture(pictures[(e, kk)], masks["box"][i], masks["thumb"][i])
                if picture is None
                else picture(i)
            )
            crops.append(f'<img alt="" title="{title}" src="{jpeg(crop)}">')
            if n < contexts:
                frames_html.append(
                    f'<img alt="" title="{title}" src="{jpeg(context_picture(pictures[(e, kk)], masks["box"][i]), 75)}">'
                )
        sessions = np.mean(
            [
                entry_names[int(e)].startswith("sessions/")
                for e in masks["entry"][members]
            ]
        )
        area = float(np.median(masks["area"][members].astype(np.float32))) * 100
        entries_n = len(set(masks["entry"][members].tolist()))
        hint = (hints or {}).get(int(c), "")
        hint_note = f", {hint_from}: {html.escape(hint)}" if hint else ""
        chips = "".join(
            f'<button type="button" class="chip" data-fill="{html.escape(name)}" title="similarity {sim:.2f}">{html.escape(name)} {sim:.2f}</button>'
            for name, sim in (suggestions or {}).get(int(c), [])
        )
        cards.append(
            f"""<section class="card" data-cluster="{c}">
<div class="head"><span class="id">#{c}</span>
<input type="text" list="names" placeholder="name" value="{html.escape(hint)}" aria-label="name of cluster {c}">
<label><input type="checkbox"> mixed</label>
<span class="meta">{len(members)} masks in {entries_n} entries, {sessions:.0%} yours, median area {area:.2f}% of the frame{hint_note}</span>
{position_svg(masks["box"][members])}</div>
{f'<div class="chips">like: {chips}</div>' if chips else ""}
<div class="crops">{"".join(crops)}</div>
<div class="ctx">{"".join(frames_html)}</div></section>"""
        )
    datalist = "".join(f'<option value="{html.escape(n)}">' for n in options)
    page = f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Name the objects</title><style>{SHEET_STYLE}
.crops img {{ width: {picture_px}px; height: {picture_px}px; }}</style></head>
<body data-run="{html.escape(run)}" data-file="{html.escape(file)}">
<header><h1>Name the objects</h1>
<span class="note">{note}</span>
<button class="primary" id="save">Save {html.escape(file)}</button></header>
<datalist id="names">{datalist}</datalist>
<main>{"".join(cards)}</main>
<script>{SHEET_SCRIPT}</script></body></html>
"""
    path.write_text(page)
    print(f"sheet: {path} ({path.stat().st_size / 1e6:.1f} MB)", flush=True)
    return path


def sheet(out: Path, store: Path) -> Path:
    """Step 3 (see the module): the sheet of the discovery's clusters."""
    data = np.load(out / "masks.npz")
    clusters = np.load(out / "clusters.npz")
    frames = json.loads((out / "frames.json").read_text())
    entry_names = sorted({f["entry"] for f in frames})
    entry_index = {n: i for i, n in enumerate(entry_names)}
    masks = {
        "entry": np.array([entry_index[frames[f]["entry"]] for f in data["frame"]]),
        "frame": np.array([frames[f]["frame"] for f in data["frame"]]),
        "box": data["box"],
        "thumb": data["thumb"],
        "area": data["area"],
    }
    k = len(clusters["centres"])
    note = (
        f"{len(data['frame'])} things SAM 2 found on {len(frames)} frames, grouped into {k} "
        "clusters by DINOv2 (alike clusters next to each other). Type a name for each cluster "
        'you recognise (the same name merges clusters, "junk" drops one), tick "mixed" when it '
        "holds several kinds, then save. Hover a picture for its source."
    )
    return write_sheet(
        out / "sheet.html",
        store,
        masks,
        entry_names,
        clusters["label"].astype(int),
        clusters["similarity"],
        clusters["centres"],
        out.name,
        "object-names.json",
        note,
    )


def load_pass(
    masks_dir: Path, store: Path, sessions: bool | None = None
) -> tuple[dict[str, np.ndarray], list[str]]:
    """Every mask of the store-wide pass (:func:`write_pass`): ``entry`` (an
    index into the names returned), ``row`` (its row in the entry's file),
    ``frame``, ``box``, ``thumb``, ``area``, ``cluster`` (round 1's) and
    ``pca``; ``sessions``: only the player's
    sessions (True), only the corpus's jobs (False) or both (None).

    Rounds 3 and 4 numbered the relaxed pass's masks before the corpus's
    jobs joined it: their rows are the masks of ``sessions=True``."""
    names, parts = (
        [],
        {
            k: []
            for k in ("entry", "row", "frame", "box", "thumb", "area", "cluster", "pca")
        },
    )
    for path in sorted(masks_dir.rglob("masks.npz")):
        name = path.parent.relative_to(masks_dir).as_posix()
        if sessions is not None and name.startswith("sessions/") != sessions:
            continue
        data = np.load(path)
        if not len(data["frame"]):
            continue
        e = len(names)
        names.append(name)
        parts["entry"].append(np.full(len(data["frame"]), e, np.int32))
        parts["row"].append(np.arange(len(data["frame"]), dtype=np.int32))
        for key in ("frame", "box", "thumb", "area", "cluster", "pca"):
            parts[key].append(data[key])
    return {k: np.concatenate(v) for k, v in parts.items()}, names


LEFT_OUT = ("junk", "salmonid ink", "own ink", "terrain", "hud", "wall")
"""Round 1's names whose clusters round 2 leaves out (the ground, the inks,
the HUD and what the player called junk, but a junk cluster marked mixed).
"background" stays in: the audit of the labelled frames found most of the
Slammin' Lids SAM 2 kept there."""


def round_two(
    masks_dir: Path,
    store: Path,
    out: Path,
    names_path: Path,
    left_out: tuple[str, ...] = LEFT_OUT,
    per_cluster: int = 1500,
    seed: int = 0,
) -> Path:
    """Round 2 (see the module): the pass's masks of every cluster round 1
    named as a thing, each cluster split again (spherical k-means in the
    same PCA space, about one sub-cluster per ``per_cluster`` masks, two to
    eight, four or more for a cluster marked mixed), a sheet whose name
    fields start with round 1's name (``sheet-2.html``,
    ``object-names-2.json``) and ``clusters-2.npz`` (each sub-cluster's
    centre and round 1's cluster)."""
    named = json.loads(names_path.read_text())["clusters"]
    masks, entry_names = load_pass(masks_dir, store)

    def base(name: str) -> str:
        return name.split("[")[0].strip().lower()

    keep = {
        int(c)
        for c, e in named.items()
        if (e.get("name") or "").strip()
        and (
            base(e["name"]) not in left_out
            or (base(e["name"]) == "junk" and e.get("mixed"))
        )
    }
    rows = np.flatnonzero(np.isin(masks["cluster"].astype(int), sorted(keep)))
    y = masks["pca"][rows].astype(np.float32)
    y /= np.linalg.norm(y, axis=1, keepdims=True) + 1e-6
    label = np.zeros(len(rows), np.int64)
    centres, parent, hints = [], [], {}
    for c in sorted(keep):
        sel = np.flatnonzero(masks["cluster"][rows] == c)
        mixed = bool(named[str(c)].get("mixed"))
        k = int(np.clip(round(len(sel) / per_cluster), 4 if mixed else 2, 8))
        k = min(k, max(1, len(sel) // 20))
        sub_centres, sub_label, _ = kmeans(y[sel], k, seed)
        for j in range(k):
            hints[len(centres)] = named[str(c)]["name"].strip()
            label[sel[sub_label == j]] = len(centres)
            centres.append(sub_centres[j])
            parent.append(c)
    centres = np.stack(centres)
    similarity = (y * centres[label]).sum(1)
    np.savez(
        out / "clusters-2.npz",
        rows=rows,
        label=label,
        similarity=similarity,
        centres=centres,
        parent=np.array(parent),
    )
    sub = {k: v[rows] for k, v in masks.items()}
    options = tuple(
        dict.fromkeys(
            SALMONIDS
            + tuple(e.get("name", "").strip() for e in named.values() if e.get("name"))
        )
    )
    note = (
        f"Round 2: {len(rows)} things of the clusters you named as things in round 1 (the junk, "
        "the inks, terrain, walls and the HUD left out; mixed junk and background kept, where "
        "the labelled frames show Chums, Goldies and Slammin' Lids went), from every second of your "
        f"sessions and every 4 s of Azu's jobs, each cluster split again into {len(centres)} "
        "groups. Each name starts as your round 1 name: change it where a group is something "
        'else (a Salmonid of its own, "Big Shot cannon"), keep it where it is right, "junk" drops '
        "a group. Hover a picture for its source."
    )
    return write_sheet(
        out / "sheet-2.html",
        store,
        sub,
        entry_names,
        label,
        similarity,
        centres,
        f"{out.name}-2",
        "object-names-2.json",
        note,
        hints=hints,
        options=options,
    )


CARRY = 0.85
"""Cosine similarity of a new cluster's centre to a named centre from which
that name carries over and the cluster is not shown again (a round 2
group's centre lies at 0.92 from its round 1 parent's, the median; centres
of different names rarely pass 0.7)."""

UNSURE = 0.05
"""A carried cluster is shown anyway when a centre of another name comes
within this of the best."""


def references(
    out: Path, seeds_dir: Path | None = None
) -> tuple[np.ndarray, list[str]]:
    """Every named centre so far, unit length, and its name: round 1's
    clusters (``object-names.json``), round 2's (``object-names-2.json``),
    round 3's and 4's (``object-names-3.json``, ``object-names-4.json``)
    and the mean of the player's Inkspector boxes of each kind (``boxes:
    <kind>``, :mod:`agentzero.state.seeds`)."""
    vecs, names = [], []
    for clusters, named in (
        ("clusters.npz", "object-names.json"),
        ("clusters-2.npz", "object-names-2.json"),
        ("clusters-3.npz", "object-names-3.json"),
        ("clusters-4.npz", "object-names-4.json"),
    ):
        if not (out / clusters).is_file() or not (out / named).is_file():
            continue
        centres = np.load(out / clusters)["centres"]
        for c, entry in json.loads((out / named).read_text())["clusters"].items():
            name = (entry.get("name") or "").strip()
            if name:
                vecs.append(centres[int(c)])
                names.append(name)
    if seeds_dir is not None and (seeds_dir / "seed-embeddings.npy").is_file():
        rows = json.loads((seeds_dir / "seed-boxes.json").read_text())
        emb = np.load(seeds_dir / "seed-embeddings.npy")
        for kind in sorted({r["class"] for r in rows}):
            mean = emb[[i for i, r in enumerate(rows) if r["class"] == kind]].mean(0)
            vecs.append(mean / (np.linalg.norm(mean) + 1e-6))
            names.append(f"boxes: {kind}")
    return np.stack(vecs).astype(np.float32), names


def round_three(
    relaxed: Path,
    store: Path,
    out: Path,
    seeds_dir: Path | None = None,
    k: int = 128,
    seed: int = 0,
) -> Path:
    """Round 3: the relaxed pass's masks clustered afresh; a cluster whose
    centre lies within :data:`CARRY` of a named centre takes that name and
    is not shown, unless a centre of another name comes within
    :data:`UNSURE`; the rest go on a sheet with the nearest names as
    suggestions (``sheet-3.html``, ``object-names-3.json``), and
    ``clusters-3.npz`` keeps every cluster with the name it carried."""
    masks, entry_names = load_pass(relaxed, store, sessions=True)
    y = masks["pca"].astype(np.float32)
    y /= np.linalg.norm(y, axis=1, keepdims=True) + 1e-6
    centres, label, _ = kmeans(y, k, seed)
    similarity = (y * centres[label]).sum(1)
    ref, ref_names = references(out, seeds_dir)
    sim = centres @ ref.T
    carried, shown, suggestions = {}, [], {}
    for c in range(k):
        order = np.argsort(-sim[c])
        best = order[0]
        rivals = [j for j in order[1:] if ref_names[j] != ref_names[best]]
        unsure = rivals and sim[c, rivals[0]] >= sim[c, best] - UNSURE
        if sim[c, best] >= CARRY and not unsure:
            carried[c] = ref_names[best]
            continue
        shown.append(c)
        seen, chips = set(), []
        for j in order:
            if ref_names[j] not in seen:
                seen.add(ref_names[j])
                chips.append((ref_names[j].removeprefix("boxes: "), float(sim[c, j])))
            if len(chips) >= 4:
                break
        suggestions[c] = chips
    np.savez(
        out / "clusters-3.npz",
        label=label,
        similarity=similarity,
        centres=centres,
        carried=np.array([carried.get(c, "") for c in range(k)]),
    )
    options = tuple(
        dict.fromkeys(
            SALMONIDS + tuple(n for n in ref_names if not n.startswith("boxes: "))
        )
    )
    note = (
        f"Round 3: {len(y)} things of the relaxed pass (SAM 2 kept the ones it was less sure of, "
        f"and the ones at the frame's edge), every 2 s of your sessions, in {k} groups; "
        f"{len(carried)} groups were close to one you already named and keep that name, the "
        f"{len(shown)} below are new or unsure. A click on a suggestion fills the name; "
        '"junk" drops a group. Hover a picture for its source.'
    )
    print(f"{len(carried)} groups carried, {len(shown)} shown", flush=True)
    return write_sheet(
        out / "sheet-3.html",
        store,
        masks,
        entry_names,
        label,
        similarity,
        centres,
        f"{out.name}-3",
        "object-names-3.json",
        note,
        options=options,
        suggestions=suggestions,
        shown=shown,
    )


def round_four(
    relaxed: Path,
    store: Path,
    out: Path,
    split: list[int],
    seeds_dir: Path | None = None,
    k: int = 12,
    seed: int = 0,
) -> Path:
    """Round 4: the relaxed pass's masks nearest round 3's clusters
    ``split`` (the mixed ones the player named after several Salmonids),
    clustered again into ``k`` groups, each shown with the nearest names
    as suggestions (``sheet-4.html``, ``object-names-4.json``;
    ``clusters-4.npz`` keeps the centres and which round 3 clusters were
    split)."""
    masks, entry_names = load_pass(relaxed, store, sessions=True)
    y = masks["pca"].astype(np.float32)
    y /= np.linalg.norm(y, axis=1, keepdims=True) + 1e-6
    centres3 = np.load(out / "clusters-3.npz")["centres"]
    nearest = (y @ centres3.T).argmax(1)
    rows = np.flatnonzero(np.isin(nearest, split))
    sub = {key: value[rows] for key, value in masks.items()}
    centres, label, _ = kmeans(y[rows], k, seed)
    similarity = (y[rows] * centres[label]).sum(1)
    ref, ref_names = references(out, seeds_dir)
    sim = centres @ ref.T
    suggestions = {}
    for c in range(k):
        seen, chips = set(), []
        for j in np.argsort(-sim[c]):
            name = ref_names[j].removeprefix("boxes: ")
            if name not in seen:
                seen.add(name)
                chips.append((name, float(sim[c, j])))
            if len(chips) >= 4:
                break
        suggestions[c] = chips
    np.savez(
        out / "clusters-4.npz",
        rows=rows,
        label=label,
        similarity=similarity,
        centres=centres,
        split=np.array(split),
    )
    options = tuple(
        dict.fromkeys(
            SALMONIDS + tuple(n for n in ref_names if not n.startswith("boxes: "))
        )
    )
    note = (
        f"Round 4: the {len(rows)} things of round 3's mixed group of Salmonids "
        f"(#{', #'.join(str(c) for c in split)}: the player, Steel Eel, Scrapper, Griller, "
        f"Stinger, Steelhead, Mothership) split into {k} groups. Name each; a click on a "
        'suggestion fills the name, "junk" drops a group. Hover a picture for its source.'
    )
    return write_sheet(
        out / "sheet-4.html",
        store,
        sub,
        entry_names,
        label,
        similarity,
        centres,
        f"{out.name}-4",
        "object-names-4.json",
        note,
        options=options,
        suggestions=suggestions,
    )


def round_five(
    relaxed: Path,
    store: Path,
    out: Path,
    split: list[int],
    seeds_dir: Path | None = None,
    per_group: int = 175,
    seed: int = 0,
) -> Path:
    """Round 5: each of round 4's groups ``split`` (the mixed ones, or
    named after several kinds) clustered again as round 4 split round 3's
    #100, into one group per ``per_group`` masks (3 to 12; groups under
    :data:`ROUND_FIVE_MIN` masks are left), each name field starting with
    its parent's name and the nearest names of every round so far as
    suggestions (``sheet-5.html``, ``object-names-5.json``;
    ``clusters-5.npz`` keeps the rows, labels, centres and each
    sub-group's parent)."""
    masks, entry_names = load_pass(relaxed, store, sessions=True)
    y = masks["pca"].astype(np.float32)
    y /= np.linalg.norm(y, axis=1, keepdims=True) + 1e-6
    four = np.load(out / "clusters-4.npz")
    names4 = json.loads((out / "object-names-4.json").read_text())["clusters"]
    rows_all, labels, centres_all, parents, hints, split_into = [], [], [], [], {}, {}
    for g in split:
        rows = four["rows"][four["label"] == g]
        if len(rows) < ROUND_FIVE_MIN:
            continue
        k = int(np.clip(round(len(rows) / per_group), 3, 12))
        centres, label, _ = kmeans(y[rows], k, seed)
        base = len(centres_all)
        rows_all.append(rows)
        labels.append(label + base)
        centres_all.extend(centres)
        parents.extend([g] * k)
        for c in range(base, base + k):
            hints[c] = names4[str(g)]["name"]
        split_into[g] = k
    rows = np.concatenate(rows_all)
    label = np.concatenate(labels)
    centres = np.stack(centres_all).astype(np.float32)
    sub = {key: value[rows] for key, value in masks.items()}
    similarity = (y[rows] * centres[label]).sum(1)
    ref, ref_names = references(out, seeds_dir)
    sim = centres @ ref.T
    suggestions = {}
    for c in range(len(centres)):
        seen, chips = set(), []
        for j in np.argsort(-sim[c]):
            name = ref_names[j].removeprefix("boxes: ")
            if name not in seen:
                seen.add(name)
                chips.append((name, float(sim[c, j])))
            if len(chips) >= 4:
                break
        suggestions[c] = chips
    np.savez(
        out / "clusters-5.npz",
        rows=rows,
        label=label,
        similarity=similarity,
        centres=centres,
        parent=np.array(parents),
    )
    options = tuple(
        dict.fromkeys(
            SALMONIDS + tuple(n for n in ref_names if not n.startswith("boxes: "))
        )
    )
    parts = ", ".join(f"#{g} into {k}" for g, k in split_into.items())
    note = (
        f"Round 5: the {len(rows)} things of round 4's mixed groups split again ({parts}). "
        "Each name starts as its round 4 group's name: keep one kind, a click on a "
        'suggestion fills the name, "junk" drops a group. Hover a picture for its source.'
    )
    print(f"split {parts}", flush=True)
    return write_sheet(
        out / "sheet-5.html",
        store,
        sub,
        entry_names,
        label,
        similarity,
        centres,
        f"{out.name}-5",
        "object-names-5.json",
        note,
        hints=hints,
        options=options,
        suggestions=suggestions,
        hint_from="round 4",
    )


FINE_MODEL = "facebook/dinov2-base"
"""Round 5b's embedding, DINOv2 ViT-B/14 (the passes' is ViT-S/14,
:data:`~agentzero.state.model.BACKBONE`)."""

SHOW = 144
SHOW_MARGIN = 2.0
SHOW_LEAST = 40.0
"""Round 5b's pictures: their side in pixels, the crop's side over the
box's longer side (wider than the embedding's, so that a part shows its
creature) and its least side in store pixels."""

SEEDS_PER_KIND = 80
"""The player's Inkspector boxes of a kind embedded beside round 5b's
masks, the player's own boxes first."""

FINE = "fine-5b.npz"


def round_four_pool(
    relaxed: Path, store: Path, out: Path, min_similarity: float = 0.35
) -> tuple[dict[str, np.ndarray], list[str]]:
    """Every mask of round 4's groups: the player's (round 4's own rows) and
    the corpus's jobs' masks whose nearest round 3 centre is the one round
    4 split, at least ``min_similarity`` alike (the class targets' rule,
    :mod:`agentzero.state.classes`), each in its nearest round 4 group
    (``group``); the other keys as :func:`load_pass`'s."""
    four = np.load(out / "clusters-4.npz")
    centres3 = np.load(out / "clusters-3.npz")["centres"]
    own, own_names = load_pass(relaxed, store, sessions=True)
    parts = [{k: v[four["rows"]] for k, v in own.items()} | {"group": four["label"]}]
    jobs, job_names = load_pass(relaxed, store, sessions=False)
    y = jobs["pca"].astype(np.float32)
    y /= np.linalg.norm(y, axis=1, keepdims=True) + 1e-6
    sim = y @ centres3.T
    best = sim.argmax(1)
    rows = np.flatnonzero(
        np.isin(best, four["split"]) & (sim[np.arange(len(y)), best] >= min_similarity)
    )
    part = {k: v[rows] for k, v in jobs.items()}
    part["entry"] = part["entry"] + len(own_names)
    part["group"] = (y[rows] @ four["centres"].T).argmax(1)
    parts.append(part)
    return {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}, (
        own_names + job_names
    )


def source_frames(store: Path, name: str, frames: list[int]) -> np.ndarray:
    """RGB uint8 ``[N, H, W, 3]``: an entry's store frames ``frames`` from
    its source video at the source's size (a session's frame :data:`EVERY`
    times the store's, a job's at the store frame's time; the game's region
    when the entry has one). A store box times ``W /`` the store's width is
    the box there."""
    meta = json.loads((store / name / "meta.json").read_text())
    decoder = VideoDecoder(
        meta["video"],
        dimension_order="NHWC",
        seek_mode="approximate",
        num_ffmpeg_threads=4,
    )
    if meta["kind"] == "session":
        pictures = decoder.get_frames_at([EVERY * k for k in frames]).data.numpy()
    else:
        t = np.load(store / name / "signals.npz")["t_s"]
        pictures = decoder.get_frames_played_at([float(t[k]) for k in frames])
        pictures = pictures.data.numpy()
    region = meta.get("region")
    if region:
        x, y, w, h = region["x"], region["y"], region["w"], region["h"]
        pictures = pictures[:, y : y + h, x : x + w]
    return pictures


class Fine:
    """Round 5b's embedding (:data:`FINE_MODEL`) of masks on frames at
    their source's size."""

    def __init__(self, device: torch.device):
        from transformers import Dinov2Model

        from agentzero.state.model import MEAN, STD

        self.device = device
        self.dtype = torch.bfloat16 if device.type == "cuda" else torch.float32
        self.dino = Dinov2Model.from_pretrained(FINE_MODEL).to(device, self.dtype)
        self.dino.eval()
        self.mean = torch.tensor(MEAN, device=device).view(1, 3, 1, 1)
        self.std = torch.tensor(STD, device=device).view(1, 3, 1, 1)

    def tokens(self, crops: torch.Tensor) -> torch.Tensor:
        """DINOv2's last hidden state of crops float ``[M, 3, CROP, CROP]``
        (0 to 255)."""
        x = ((crops / 255 - self.mean) / self.std).to(self.dtype)
        return self.dino(pixel_values=x).last_hidden_state.float()

    @torch.no_grad()
    def embed(
        self,
        frames: torch.Tensor,
        boxes: torch.Tensor,
        bits: torch.Tensor,
        index: torch.Tensor,
        scale: float,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Masks on frames uint8 ``[B, H, W, 3]`` on the device, each given
        by its box float ``[M, 4]`` in the frame's pixels, its bit map in
        the box float ``[M, THUMB, THUMB]`` and its frame (``index``);
        ``scale``: the frame's pixels per store pixel.

        Returns:
            ``tight`` ``[M, 2 D]``: the class token of the square crop
            :data:`CROP_MARGIN` wider than the box (at least
            :data:`MIN_CROP` store pixels) at :data:`CROP`, and its patch
            tokens averaged under the mask, as :func:`embed_masks` does;
            ``shown`` uint8 ``[M, SHOW, SHOW, 3]``, the sheet's pictures
            (:data:`SHOW_MARGIN`).
        """
        from torchvision.ops import roi_align

        image = frames.permute(0, 3, 1, 2).float()

        def square(margin: float, least: float) -> torch.Tensor:
            cx = (boxes[:, 0] + boxes[:, 2]) / 2
            cy = (boxes[:, 1] + boxes[:, 3]) / 2
            side = torch.maximum(boxes[:, 2] - boxes[:, 0], boxes[:, 3] - boxes[:, 1])
            side = (side * margin).clamp(min=least * scale)
            return torch.stack(
                [cx - side / 2, cy - side / 2, cx + side / 2, cy + side / 2], 1
            )

        def crops(rois: torch.Tensor, side: int) -> torch.Tensor:
            return roi_align(
                image, torch.cat([index[:, None].float(), rois], 1), side, aligned=True
            )

        tight_rois = square(CROP_MARGIN, MIN_CROP)
        hidden = self.tokens(crops(tight_rois, CROP))
        cells = CROP // 14
        # Each patch's share of the mask: the bit map, placed in its box,
        # sampled 4 x 4 per patch over the crop (zero outside the box)
        steps = (torch.arange(cells * 4, device=boxes.device) + 0.5) / (cells * 4)
        x = tight_rois[:, 0:1] + steps[None] * (tight_rois[:, 2:3] - tight_rois[:, 0:1])
        y = tight_rois[:, 1:2] + steps[None] * (tight_rois[:, 3:4] - tight_rois[:, 1:2])
        u = 2 * (x - boxes[:, 0:1]) / (boxes[:, 2:3] - boxes[:, 0:1]) - 1
        v = 2 * (y - boxes[:, 1:2]) / (boxes[:, 3:4] - boxes[:, 1:2]) - 1
        grid = torch.stack(torch.broadcast_tensors(u[:, None, :], v[:, :, None]), -1)
        weights = F.avg_pool2d(
            F.grid_sample(bits[:, None], grid, align_corners=False), 4
        ).flatten(1)
        weights = weights / weights.sum(1, keepdim=True).clamp(min=1e-6)
        pooled = (hidden[:, 1:] * weights[:, :, None]).sum(1)
        tight = torch.cat([hidden[:, 0], pooled], 1)
        shown = crops(square(SHOW_MARGIN, SHOW_LEAST), SHOW)
        shown = shown.round().clamp(0, 255).to(torch.uint8).permute(0, 2, 3, 1)
        return tight, shown


def show_box(box: np.ndarray, scale: float = 1.0) -> np.ndarray:
    """The square of a round 5b picture (:data:`SHOW_MARGIN`) around a box
    in store pixels: ``x0, y0, x1, y1`` times ``scale``."""
    x0, y0, x1, y1 = box
    side = max(max(x1 - x0, y1 - y0) * SHOW_MARGIN, SHOW_LEAST)
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    return (
        np.array([cx - side / 2, cy - side / 2, cx + side / 2, cy + side / 2]) * scale
    )


OUTSIDE = 0.45
"""Brightness of a round 5b picture outside its mask (busy scenes: what
the mask holds stands out)."""


def fine_picture(fine: dict, i: int) -> Image.Image:
    """Round 5b's picture of mask ``i`` of ``fine`` (``fine-5b.npz``), dimmed
    outside the mask (:data:`OUTSIDE`), its edge drawn in magenta."""
    a, b = fine["offset"][i], fine["offset"][i + 1]
    image = Image.open(io.BytesIO(fine["jpeg"][a:b].tobytes())).convert("RGB")
    left, top, right, _ = show_box(fine["box"][i])
    x0, y0, x1, y1 = fine["box"][i]
    scale = SHOW / (right - left)
    bits = np.unpackbits(fine["thumb"][i])[: THUMB * THUMB].reshape(THUMB, THUMB)
    size = (max(1, round((x1 - x0) * scale)), max(1, round((y1 - y0) * scale)))
    inside = Image.new("L", image.size, round(255 * OUTSIDE))
    inside.paste(
        Image.fromarray(bits * 255)
        .resize(size, Image.BILINEAR)
        .point(lambda v: round(255 * OUTSIDE + v * (1 - OUTSIDE))),
        (round((x0 - left) * scale), round((y0 - top) * scale)),
    )
    pixels = np.asarray(image).astype(np.float32) * (
        np.asarray(inside)[..., None] / 255
    )
    image = Image.fromarray(pixels.round().astype(np.uint8))
    edge = outline(bits)
    draw = ImageDraw.Draw(image)
    for y, x in zip(*np.nonzero(edge)):
        px = (x0 + (x + 0.5) / THUMB * (x1 - x0) - left) * scale
        py = (y0 + (y + 0.5) / THUMB * (y1 - y0) - top) * scale
        draw.point((px, py), fill=(255, 0, 255))
    return image


def write_fine(
    relaxed: Path,
    store: Path,
    out: Path,
    device: torch.device,
    seeds_dir: Path | None = None,
    seed: int = 0,
) -> Path:
    """Round 5b's features (``--fine``, a GPU): every mask of round 4's
    groups (:func:`round_four_pool`, the corpus's jobs too) and up to
    :data:`SEEDS_PER_KIND` of the player's Inkspector boxes of each kind
    (``seed-boxes.json`` of :mod:`agentzero.state.seeds`, the box as the
    mask), cropped from the source video at its own size (720p, a few early
    sessions 360p; the passes crop the store's 448 x 252 frames) and
    embedded by :class:`Fine`. ``<out>/fine-5b.npz``: the pool's keys,
    ``group`` (-1 for a box) and ``kind`` (a box's class), ``names`` (the
    entries), ``tight`` (float16), ``scale`` (source pixels
    per store pixel) and the pictures as JPEG (``jpeg``, each from
    ``offset[i]`` to ``offset[i + 1]``)."""
    pool, names = round_four_pool(relaxed, store, out)
    pool["kind"] = np.full(len(pool["frame"]), "", dtype=object)
    if seeds_dir is not None and (seeds_dir / "seed-boxes.json").is_file():
        rows = json.loads((seeds_dir / "seed-boxes.json").read_text())
        rng = np.random.default_rng(seed)
        picked = []
        for kind in sorted({r["class"] for r in rows}):
            mine = [i for i, r in enumerate(rows) if r["class"] == kind]
            rng.shuffle(mine)
            mine.sort(key=lambda i: rows[i]["by"] != "user")
            picked += mine[:SEEDS_PER_KIND]
        index = {n: i for i, n in enumerate(names)}
        for i in picked:
            if rows[i]["entry"] not in index:
                index[rows[i]["entry"]] = len(names)
                names.append(rows[i]["entry"])
        full = np.packbits(np.ones((len(picked), THUMB * THUMB), bool), axis=1)
        seeds = {
            "entry": np.array([index[rows[i]["entry"]] for i in picked]),
            "frame": np.array([rows[i]["frame"] for i in picked]),
            "box": np.array([rows[i]["box"] for i in picked], np.float32),
            "thumb": full,
            "area": np.array(
                [
                    (rows[i]["box"][2] - rows[i]["box"][0])
                    * (rows[i]["box"][3] - rows[i]["box"][1])
                    / (FRAME[0] * FRAME[1])
                    for i in picked
                ]
            ),
            "group": np.full(len(picked), -1),
            "kind": np.array([rows[i]["class"] for i in picked], dtype=object),
        }
        pool = {k: np.concatenate([pool[k], seeds[k]]) for k in seeds}
    count = len(pool["frame"])
    print(f"{count} masks and boxes on {len(names)} entries", flush=True)
    model = Fine(device)
    tight = np.zeros((count, 2 * 768), np.float16)
    scale = np.zeros(count, np.float32)
    pictures: list[bytes] = [b""] * count
    started = time.time()
    for e in np.unique(pool["entry"]):
        rows_e = np.flatnonzero(pool["entry"] == e)
        frames = sorted(set(pool["frame"][rows_e].tolist()))
        decoded = source_frames(store, names[e], frames)
        s = decoded.shape[2] / FRAME[1]
        at = {k: i for i, k in enumerate(frames)}
        for start in range(0, len(frames), 16):
            part = frames[start : start + 16]
            inside = rows_e[np.isin(pool["frame"][rows_e], part)]
            if not len(inside):
                continue
            batch = torch.from_numpy(decoded[[at[k] for k in part]]).to(device)
            local = {k: i for i, k in enumerate(part)}
            index = torch.tensor(
                [local[int(k)] for k in pool["frame"][inside]], device=device
            )
            boxes = torch.from_numpy(pool["box"][inside].astype(np.float32) * s)
            bits = np.unpackbits(pool["thumb"][inside], axis=1)[:, : THUMB * THUMB]
            bits = torch.from_numpy(bits.reshape(-1, THUMB, THUMB).astype(np.float32))
            for m in range(0, len(inside), EMBED_BATCH):
                sl = slice(m, m + EMBED_BATCH)
                t, shown = model.embed(
                    batch, boxes[sl].to(device), bits[sl].to(device), index[sl], s
                )
                rows_m = inside[sl]
                tight[rows_m] = t.cpu().numpy()
                scale[rows_m] = s
                for i, picture in zip(rows_m, shown.cpu().numpy()):
                    buf = io.BytesIO()
                    Image.fromarray(picture).save(buf, "JPEG", quality=88)
                    pictures[i] = buf.getvalue()
        done = int((scale > 0).sum())
        print(
            f"{names[e]}: {done}/{count} embedded, {time.time() - started:.0f} s",
            flush=True,
        )
    offset = np.cumsum([0] + [len(p) for p in pictures]).astype(np.int64)
    target = out / FINE
    save_npz(
        target,
        {
            **{k: v for k, v in pool.items() if k not in ("kind", "pca", "cluster")},
            "kind": pool["kind"].astype(str),
            "names": np.array(names),
            "tight": tight,
            "scale": scale,
            "jpeg": np.frombuffer(b"".join(pictures), np.uint8),
            "offset": offset,
        },
    )
    print(
        f"done; {count} in {(time.time() - started) / 60:.1f} min: {target}", flush=True
    )
    return target


PER_SUBGROUP = 30
"""Round 5b splits a round 4 group into one sub-group per this many masks
(``ks`` may set a group's k); a sub-group of fewer than :data:`LEAST_SHOWN`
joins its nearest."""

LEAST_SHOWN = 12

CARRY_FINE = 0.90
"""Round 5b's :data:`CARRY` in its own features: the sub-groups of one kind
the player named (Scrappers, Big Shot cannons, Flyfish, Stingers, his own
character) lie at 0.90 to 0.98 from his examples of it; mixed ones reached
0.89."""

SEED_LEAST = 5
"""Boxes of a kind that make it a reference of round 5b."""


def fine_features(fine: dict) -> np.ndarray:
    """Round 5b's clustering features: the patch tokens averaged under each
    mask (the second half of ``tight``), unit length (the class token sorts
    the crops by the ink around them)."""
    pooled = fine["tight"][:, 768:].astype(np.float32)
    return pooled / (np.linalg.norm(pooled, axis=1, keepdims=True) + 1e-6)


def creature_name(name: str) -> str:
    """A name as :data:`SALMONIDS` spells it, when one is alike (the
    player's "flyflish", a box's ``slammin_lid``), else the name."""
    import difflib

    def key(n: str) -> str:
        return "".join(ch for ch in n.lower() if ch.isalpha())

    known = {key(n): n for n in SALMONIDS}
    found = difflib.get_close_matches(key(name), list(known), n=1, cutoff=0.85)
    return known[found[0]] if found else name.strip()


def fine_references(
    fine: dict, y: np.ndarray, out: Path
) -> tuple[np.ndarray, list[str]]:
    """The names the player gave, in round 5b's features: each round 4 group
    he named after one kind (no "+", not mixed), as the mean of the examples
    its sheet showed him, and each kind of his Inkspector boxes with
    :data:`SEED_LEAST` boxes or more; names spelled by
    :func:`creature_name`."""
    four = np.load(out / "clusters-4.npz")
    named = json.loads((out / "object-names-4.json").read_text())["clusters"]
    vecs, names = [], []
    rows = len(four["rows"])  # the pool's first rows are round 4's, in order
    for c, entry in named.items():
        name = (entry.get("name") or "").strip()
        if not name or "+" in name or entry.get("mixed"):
            continue
        shown = pick_examples(
            np.flatnonzero(four["label"] == int(c)),
            four["similarity"],
            fine["entry"][:rows],
            24,
        )
        vecs.append(y[shown].mean(0))
        names.append(creature_name(name))
    for kind in sorted(set(fine["kind"].tolist()) - {""}):
        boxes = np.flatnonzero(fine["kind"] == kind)
        if len(boxes) >= SEED_LEAST:
            vecs.append(y[boxes].mean(0))
            names.append(creature_name(kind))
    vecs = np.stack(vecs)
    return vecs / np.linalg.norm(vecs, axis=1, keepdims=True), names


def split_group(
    y: np.ndarray, k: int, seed: int, least: int = LEAST_SHOWN
) -> tuple[np.ndarray, np.ndarray]:
    """Spherical k-means of one group's rows ``y`` into ``k``, then each
    sub-group of fewer than ``least`` rows given to its rows' nearest other
    centres, smallest first: the centres and each row's sub-group."""
    centres, label, _ = kmeans(y, k, seed)
    while len(centres) > 1:
        sizes = np.bincount(label, minlength=len(centres))
        small = int(np.argmin(sizes))
        if sizes[small] >= least:
            break
        keep = np.arange(len(centres)) != small
        centres = centres[keep]
        label = (y @ centres.T).argmax(1)
        for c in range(len(centres)):
            mean = y[label == c].sum(0)
            centres[c] = mean / (np.linalg.norm(mean) + 1e-6)
        label = (y @ centres.T).argmax(1)
    return centres, label


def round_five_b(
    out: Path,
    store: Path,
    ks: dict[int, int] | None = None,
    seed: int = 0,
) -> Path:
    """Round 5b: each of round 4's groups with the corpus's jobs' masks
    (:func:`write_fine`) split again in round 5b's features
    (:func:`fine_features`), one sub-group per :data:`PER_SUBGROUP` masks
    unless ``ks`` gives the group's k; a sub-group whose centre lies within
    :data:`CARRY_FINE` of a name the player gave (:func:`fine_references`),
    no other name within :data:`UNSURE`, keeps that name and is not shown;
    the rest go on a sheet with the full-size pictures, each name field
    starting with its round 4 group's name and the four nearest names as
    suggestions (``sheet-5b.html``, ``object-names-5b.json``).
    ``clusters-5b.npz``: the pool's rows (``rows``, into ``fine-5b.npz``),
    their sub-group (``label``) and similarity, the centres, each
    sub-group's round 4 group (``parent``) and the name it carried (``carried``,
    "" when shown)."""
    fine = dict(np.load(out / FINE))
    y = fine_features(fine)
    named = json.loads((out / "object-names-4.json").read_text())["clusters"]
    ref, ref_names = fine_references(fine, y, out)
    rows_all, labels, centres_all, parents, hints, split_into = [], [], [], [], {}, {}
    for g in sorted(set(fine["group"].tolist()) - {-1}):
        rows = np.flatnonzero(fine["group"] == g)
        k = (ks or {}).get(g) or max(1, round(len(rows) / PER_SUBGROUP))
        centres, label = split_group(y[rows], k, seed)
        base = len(centres_all)
        rows_all.append(rows)
        labels.append(label + base)
        centres_all.extend(centres)
        parents.extend([g] * len(centres))
        for c in range(base, base + len(centres)):
            hints[c] = (named.get(str(g), {}).get("name") or "").strip()
        split_into[g] = len(centres)
    rows = np.concatenate(rows_all)
    label = np.concatenate(labels)
    centres = np.stack(centres_all).astype(np.float32)
    similarity = (y[rows] * centres[label]).sum(1)
    sim = centres @ ref.T
    carried, shown, suggestions = {}, [], {}
    for c in range(len(centres)):
        order = np.argsort(-sim[c])
        best = order[0]
        rivals = [j for j in order[1:] if ref_names[j] != ref_names[best]]
        unsure = rivals and sim[c, rivals[0]] >= sim[c, best] - UNSURE
        if sim[c, best] >= CARRY_FINE and not unsure:
            carried[c] = ref_names[best]
            continue
        shown.append(c)
        seen, chips = set(), []
        for j in order:
            if ref_names[j] not in seen:
                seen.add(ref_names[j])
                chips.append((ref_names[j], float(sim[c, j])))
            if len(chips) >= 4:
                break
        suggestions[c] = chips
    np.savez(
        out / "clusters-5b.npz",
        rows=rows,
        label=label,
        similarity=similarity,
        centres=centres,
        parent=np.array(parents),
        carried=np.array([carried.get(c, "") for c in range(len(centres))]),
    )
    masks = {key: fine[key][rows] for key in ("entry", "frame", "box", "thumb", "area")}
    kept: dict[str, int] = {}
    for name in carried.values():
        kept[name] = kept.get(name, 0) + 1
    parts = ", ".join(f"#{g} into {k}" for g, k in split_into.items())
    note = (
        f"Round 5b: round 4's {len(rows)} things, yours and Azu's (each of his masks in the round 4 "
        "group nearest it), cropped again from the 720p video and grouped by DINOv2-B on the "
        f"thing itself ({parts}). {len(carried)} groups were like a name you gave and keep it ("
        + ", ".join(f"{n} {k}" for n, k in sorted(kept.items(), key=lambda x: -x[1]))
        + f"); the {len(shown)} below are new (each picture dims what lies outside the "
        "thing). Each name starts as its round 4 group's name: "
        'keep one kind, a click on a suggestion fills the name, tick "mixed" when a group holds '
        'several kinds, "junk" drops one. Hover a picture for its source.'
    )
    print(f"split {parts}; {len(carried)} carried, {len(shown)} shown", flush=True)
    return write_sheet(
        out / "sheet-5b.html",
        store,
        masks,
        [str(n) for n in fine["names"]],
        label,
        similarity,
        centres,
        f"{out.name}-5b",
        "object-names-5b.json",
        note,
        hints=hints,
        options=tuple(dict.fromkeys(SALMONIDS + tuple(ref_names))),
        examples=14,
        contexts=2,
        suggestions=suggestions,
        shown=shown,
        hint_from="round 4",
        picture=lambda i: fine_picture(fine, int(rows[i])),
        picture_px=SHOW,
    )


def main() -> None:
    """Command line entry point."""
    parser = argparse.ArgumentParser(description="Object discovery for naming.")
    parser.add_argument("--store", type=Path, default=STORE)
    parser.add_argument("--out", type=Path, default=OUT)
    parser.add_argument("--masks", action="store_true")
    parser.add_argument("--per-entry", type=int, default=PER_ENTRY)
    parser.add_argument(
        "--cluster", type=int, default=0, help="k-means with K clusters"
    )
    parser.add_argument("--sheet", action="store_true")
    parser.add_argument(
        "--pass",
        dest="run_pass",
        action="store_true",
        help="every entry's masks with their clusters (needs --cluster's output)",
    )
    parser.add_argument("--masks-out", type=Path, default=MASKS)
    parser.add_argument("--sessions-only", action="store_true")
    parser.add_argument(
        "--job-every",
        type=int,
        default=JOB_EVERY,
        help="store frames between a job's pass frames",
    )
    parser.add_argument(
        "--max-minutes",
        type=float,
        default=0,
        help="stop before an entry after this long",
    )
    parser.add_argument(
        "--relaxed",
        action="store_true",
        help="the relaxed filters and a finer grid (RELAXED, RELAXED_GRID)",
    )
    parser.add_argument(
        "--session-every",
        type=int,
        default=SESSION_EVERY,
        help="store frames between a session's pass frames",
    )
    parser.add_argument(
        "--fine",
        action="store_true",
        help="round 5b's features of round 4's groups (write_fine)",
    )
    parser.add_argument(
        "--round-5b",
        dest="round_5b",
        action="store_true",
        help="round 5b's sheet from --fine's features (round_five_b)",
    )
    parser.add_argument("--relaxed-masks", type=Path, default=RELAXED_MASKS)
    parser.add_argument("--seeds", type=Path, default=SEEDS)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--cpu", action="store_true")
    args = parser.parse_args()
    device = torch.device(
        "cuda" if torch.cuda.is_available() and not args.cpu else "cpu"
    )
    if args.masks:
        write_masks(args.store, args.out, device, args.per_entry)
    if args.cluster:
        cluster(args.out, args.cluster)
    if args.sheet:
        sheet(args.out, args.store)
    if args.run_pass:
        write_pass(
            args.store,
            args.masks_out,
            args.out / "clusters.npz",
            device,
            args.sessions_only,
            args.limit,
            args.job_every,
            args.max_minutes,
            args.session_every,
            RELAXED_GRID if args.relaxed else PASS_GRID,
            RELAXED if args.relaxed else None,
        )
    if args.fine:
        write_fine(args.relaxed_masks, args.store, args.out, device, args.seeds)
    if args.round_5b:
        round_five_b(args.out, args.store)


if __name__ == "__main__":
    main()
