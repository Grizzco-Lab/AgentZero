"""Objectness maps for the state encoder from SAM 2's masks, no words.

Every :data:`EVERY`-th store frame (2 Hz) goes through SAM 2.1 tiny
(:data:`MODEL`, the tracker's checkpoint) prompted with a grid of
:data:`GRID` points (:func:`grid_points`); of each prompt's three masks
the one SAM 2 scores highest is kept when its score reaches
:data:`MIN_IOU`, its area lies between :data:`MIN_AREA` and
:data:`MAX_AREA` of the frame and it touches no edge of the frame
(things, not the ground, the sky or a wall: with the looser rule of
12% and 0.75 and edge masks kept, a third of the frame counted), and
the map (:func:`cover`) is the share of each 14 x 14 patch covered by
the kept masks' union, uint8 0..255 (``objects.npz`` under
``<out>/<entry name>/``, :data:`OBJECTS` by default, beside the store so
that a run on the win11 VM brings them back: ``objects`` ``[ceil(K /
EVERY), 18, 32]``, ``every``). The model
trains its ``objects`` head on the frames that have a map
(:mod:`agentzero.state.targets` spreads them over the entry with NaN
between). Salmonids, golden eggs, teammates, the basket and Boss parts
come out as objects, and so do some ink splats and props; like the ink
map it is a learning target, not a label.

Usage::

    uv run python -m agentzero.state.objectness [--store DIR] [--out DIR] [--limit N]
"""

import argparse
import time
from pathlib import Path

import numpy as np
import torch
from torchcodec.decoders import VideoDecoder

from agentzero.state.signals import FRAME, PATCH
from agentzero.state.signals import GRID as PATCH_GRID
from agentzero.state.store import STORE, entries, entry_name, save_npz

MODEL = "facebook/sam2.1-hiera-tiny"

OBJECTS = STORE.parent / "state-objects"
"""Default folder of the maps, ``<entry name>/objects.npz`` each."""
EVERY = 5
"""Store frames per objectness map (2 Hz)."""

GRID = (6, 11)
"""Rows and columns of the point prompts."""

MIN_IOU = 0.85
"""SAM 2's own score a mask must reach."""

MIN_AREA = 0.001
MAX_AREA = 0.06
"""A mask's area as a share of the frame: smaller is noise, larger is
the ground or a wall."""

BATCH = 1
"""Frames through the image encoder at once (1.7 GiB of GPU memory at 1; 4
held 8 GiB)."""


def grid_points(
    height: int = FRAME[0], width: int = FRAME[1], grid: tuple[int, int] = GRID
) -> list[list[list[float]]]:
    """The prompts, one point each, spread over the frame away from its
    edges: ``[[x, y]]`` per prompt, in the frame's pixels."""
    rows, cols = grid
    ys = (np.arange(rows) + 0.5) / rows * height
    xs = (np.arange(cols) + 0.5) / cols * width
    return [[[float(x), float(y)]] for y in ys for x in xs]


def keep(masks: np.ndarray, scores: np.ndarray) -> np.ndarray:
    """bool ``[H, W]``: the union of the kept masks of one frame.

    Args:
        masks: bool ``[prompts, 3, H, W]``.
        scores: float ``[prompts, 3]``, SAM 2's scores.
    """
    prompts, _, h, w = masks.shape
    union = np.zeros((h, w), bool)
    best = scores.argmax(1)
    for p in range(prompts):
        mask = masks[p, best[p]]
        area = mask.mean()
        edge = mask[0].any() or mask[-1].any() or mask[:, 0].any() or mask[:, -1].any()
        if scores[p, best[p]] >= MIN_IOU and MIN_AREA <= area <= MAX_AREA and not edge:
            union |= mask
    return union


def cover(union: np.ndarray) -> np.ndarray:
    """uint8 ``[rows, cols]``: the share of each patch under the union."""
    rows, cols = PATCH_GRID
    cells = (
        union[: rows * PATCH, : cols * PATCH]
        .astype(np.float32)
        .reshape(rows, PATCH, cols, PATCH)
    )
    return np.round(cells.mean((1, 3)) * 255).astype(np.uint8)


class Objectness:
    """SAM 2 on ``device``, prompted with the grid."""

    def __init__(self, device: torch.device, name: str = MODEL):
        from transformers import Sam2Model, Sam2Processor

        self.device = device
        self.processor = Sam2Processor.from_pretrained(name)
        dtype = torch.bfloat16 if device.type == "cuda" else torch.float32
        self.model = Sam2Model.from_pretrained(name).to(device, dtype=dtype).eval()
        self.points = grid_points()

    @torch.no_grad()
    def maps(self, frames: np.ndarray) -> np.ndarray:
        """uint8 ``[N, rows, cols]`` of RGB frames ``[N, H, W, 3]``."""
        n = len(frames)
        inputs = self.processor(
            images=list(frames),
            input_points=[self.points] * n,
            input_labels=[[[1]] * len(self.points)] * n,
            return_tensors="pt",
        )
        pixels = inputs["pixel_values"].to(self.device, self.model.dtype)
        embeddings = self.model.get_image_embeddings(pixels)
        out = self.model(
            image_embeddings=embeddings,
            input_points=inputs["input_points"].to(self.device, self.model.dtype),
            input_labels=inputs["input_labels"].to(self.device),
            multimask_output=True,
        )
        masks = self.processor.post_process_masks(
            out.pred_masks.float().cpu(), inputs["original_sizes"]
        )
        scores = out.iou_scores.float().cpu().numpy()
        return np.stack([cover(keep(masks[i].numpy(), scores[i])) for i in range(n)])


def objectness_pass(model: Objectness, entry: Path, out: Path) -> int:
    """``objects.npz`` of an entry into ``out``; returns the maps written."""
    decoder = VideoDecoder(
        str(entry / "frames.mp4"), dimension_order="NHWC", seek_mode="exact"
    )
    count = decoder.metadata.num_frames
    index = np.arange(0, count, EVERY)
    maps = np.zeros((len(index), *PATCH_GRID), np.uint8)
    for start in range(0, len(index), BATCH):
        chosen = index[start : start + BATCH]
        frames = decoder.get_frames_at(chosen.tolist()).data.numpy()
        maps[start : start + len(chosen)] = model.maps(frames)
    out.mkdir(parents=True, exist_ok=True)
    save_npz(out / "objects.npz", {"objects": maps, "every": np.array(EVERY)})
    return len(index)


HUD_PATCHES = ((slice(0, 5), slice(0, 10)), (slice(0, 4), slice(26, 32)))
"""Patches (rows, columns) under the HUD's corners, the crew's panel and
the special gauge, whose masks are the HUD's: NaN in the loaded maps."""


def load_objects(folder: Path, frames: int) -> np.ndarray | None:
    """float32 ``[frames, rows, cols]`` shares in 0..1 with NaN on frames
    without a map and under :data:`HUD_PATCHES`, None without
    ``objects.npz`` in ``folder``."""
    path = folder / "objects.npz"
    if not path.is_file():
        return None
    data = np.load(path)
    maps, every = data["objects"], int(data["every"])
    out = np.full((frames, *maps.shape[1:]), np.nan, np.float32)
    index = np.arange(0, frames, every)
    have = min(len(index), len(maps))
    out[index[:have]] = maps[:have] / 255
    for rows, cols in HUD_PATCHES:
        out[:, rows, cols] = np.nan
    return out


def main() -> None:
    """Command line entry point."""
    parser = argparse.ArgumentParser(
        description="Objectness maps of the store's frames."
    )
    parser.add_argument("--store", type=Path, default=STORE)
    parser.add_argument("--out", type=Path, default=OBJECTS)
    parser.add_argument(
        "--limit", type=int, default=0, help="stop after this many entries"
    )
    parser.add_argument("--cpu", action="store_true")
    args = parser.parse_args()
    device = torch.device(
        "cuda" if torch.cuda.is_available() and not args.cpu else "cpu"
    )
    model = Objectness(device)
    done = 0
    for entry in entries(args.store):
        target = args.out / entry_name(args.store, entry)
        if (target / "objects.npz").is_file():
            continue
        started = time.time()
        count = objectness_pass(model, entry, target)
        done += 1
        print(
            f"{entry_name(args.store, entry)}: {count} maps in {time.time() - started:.0f} s",
            flush=True,
        )
        if args.limit and done >= args.limit:
            break
    print(f"done; {done} entries", flush=True)


if __name__ == "__main__":
    main()
