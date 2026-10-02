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
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw
from torch.nn import functional as F
from torchcodec.decoders import VideoDecoder

from agentzero.state.objectness import HUD_PATCHES, MODEL
from agentzero.state.signals import FRAME, PATCH
from agentzero.state.store import STORE, entries, entry_name, save_npz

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
) -> Path:
    """A naming sheet (see the module) of masks: ``entry`` (an index into
    ``entry_names``), ``frame`` (the store frame), ``box``, ``thumb`` and
    ``area`` per mask, each mask's cluster (``label``) and its similarity
    to the cluster's centre. ``hints`` prefill a cluster's name field
    (noted as ``hint_from``'s name);
    the page saves ``file`` and keeps the names in the browser under
    ``run``."""
    k = len(centres)
    chosen: dict[int, list[int]] = {}
    for c in range(k):
        members = np.flatnonzero(label == c)
        chosen[c] = pick_examples(members, similarity, masks["entry"], examples)
    needed: dict[int, set[int]] = {}
    for picked in chosen.values():
        for i in picked:
            needed.setdefault(int(masks["entry"][i]), set()).add(int(masks["frame"][i]))
    pictures: dict[tuple[int, int], np.ndarray] = {}
    times: dict[int, np.ndarray] = {}
    for e, ks in needed.items():
        name = entry_names[e]
        decoder = VideoDecoder(
            str(store / name / "frames.mp4"), dimension_order="NHWC", seek_mode="exact"
        )
        ks = sorted(ks)
        for kk, picture in zip(ks, decoder.get_frames_at(ks).data.numpy()):
            pictures[(e, kk)] = picture
        times[e] = np.load(store / name / "signals.npz")["t_s"]
    sizes = np.bincount(label, minlength=k)
    cards = []
    for c in chain_order(centres, sizes):
        members = np.flatnonzero(label == c)
        if not len(members) or (shown is not None and int(c) not in shown):
            continue
        crops, frames_html = [], []
        for n, i in enumerate(chosen[int(c)]):
            e, kk = int(masks["entry"][i]), int(masks["frame"][i])
            picture = pictures[(e, kk)]
            title = html.escape(f"{entry_names[e]} at {float(times[e][kk]):.1f} s")
            crops.append(
                f'<img alt="" title="{title}" src="{jpeg(crop_picture(picture, masks["box"][i], masks["thumb"][i]))}">'
            )
            if n < contexts:
                frames_html.append(
                    f'<img alt="" title="{title}" src="{jpeg(context_picture(picture, masks["box"][i]), 75)}">'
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
<title>Name the objects</title><style>{SHEET_STYLE}</style></head>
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


def load_pass(masks_dir: Path, store: Path) -> tuple[dict[str, np.ndarray], list[str]]:
    """Every mask of the store-wide pass (:func:`write_pass`): ``entry`` (an
    index into the names returned), ``frame``, ``box``, ``thumb``, ``area``,
    ``cluster`` (round 1's) and ``pca``."""
    names, parts = (
        [],
        {k: [] for k in ("entry", "frame", "box", "thumb", "area", "cluster", "pca")},
    )
    for path in sorted(masks_dir.rglob("masks.npz")):
        data = np.load(path)
        if not len(data["frame"]):
            continue
        e = len(names)
        names.append(path.parent.relative_to(masks_dir).as_posix())
        parts["entry"].append(np.full(len(data["frame"]), e, np.int32))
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
    masks, entry_names = load_pass(relaxed, store)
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
    masks, entry_names = load_pass(relaxed, store)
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
    masks, entry_names = load_pass(relaxed, store)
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


if __name__ == "__main__":
    main()
