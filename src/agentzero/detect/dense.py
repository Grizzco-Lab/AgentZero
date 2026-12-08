"""Weak points sampled densely around kills and bomb throws (AgentOne's gate
1, ``src/agentone/perception.md``).

A weak point shows for about a second and is hit almost as soon as it
shows (your words, 6 October): in all your labelling you never saw a frame
with the Steel Eel's or the Scrapper's weak point, and the masks of the
pass (one frame every 2 to 4 s) almost never caught one. So the frames
come from the second before a kill, at the store's 10 Hz, where the player
shoots the weak point; and the thing shot is the one under the crosshair.

**Events.**

- *Kills* (:func:`agentzero.detect.weakpoints.kills`): a boss's track that
  ends while the player fires at it, in your sessions (your true ZR and R)
  and in Azu's jobs (the IDM's). The frames: every store frame of the
  track's last :data:`KILL_FRAMES` (1.2 s) where the player fires.
- *Throws*: a bomb thrown (R pressed, from released) in a wave, for the
  weak points a bomb is for (a Maws' mouth, a Flyfish's open hatch, a
  Mudmouth's mouth). The frames: :data:`THROW_FRAMES` around it, while the
  player aims.

**Candidates.** SAM 2.1 (tiny) prompted at five points on and around the
crosshair (:data:`PROMPTS`) on the store frame, each prompt's three masks;
kept: a mask holding the crosshair's centre, :data:`MIN_AREA` to
:data:`MAX_AREA` of the frame, not the reticle itself, at most
:data:`PER_FRAME` a frame (the smallest first: a weak point is a part).
Embedded as round 5b embedded its masks (DINOv2-B, :class:`Fine`), with
where it sits on its boss's box, clustered per boss (and the throws
together), and the tightest groups spread over the most jobs go on a sheet
of at most 30 cards (``sheet-7d.html``, saves ``object-names-7d.json``),
each picture the 720p frame around the crosshair with the thing outlined
and the boss's box.

Usage::

    uv run python -m agentzero.detect.dense --out runs/agentone/perception/dense
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw
from torch.nn import functional as F

from agentzero.detect import weakpoints as W
from agentzero.state.store import STORE

OUT = W.OUT.parent / "dense"

KILL_FRAMES = 12
"""Store frames (1.2 s) before a kill: where its weak point shows."""

BEFORE = (30, 19)
"""Store frames before a kill read for contrast (3 to 1.9 s before): what
shows there as often as in the last second is no weak point."""

THROW_FRAMES = (-2, 2)
"""Store frames read around a throw (0.2 s before to 0.2 s after)."""

AFTER_THROW = (6, 14, 2)
"""Store frames read after a throw (0.6 to 1.4 s, every other): where a
Maws surfaces on the bomb thrown at its mark, a big thing low in the
picture (:data:`AFTER_REGION`, from :data:`AFTER_AREA` of the frame)."""

AFTER_REGION = (0.25, 0.4, 0.75, 0.97)
AFTER_AREA = 0.015

THROWS_PER_ENTRY = 10
"""Most throws read a session or job (spread over it)."""

GRID = 4
"""Point prompts across a boss's window, a side (beside the reticle's)."""

MIN_AREA = 0.0008
MAX_AREA = 0.35
"""A candidate's area as a share of the frame (a far bomb to a Maws up
close)."""

MAX_SHARE = 0.5
"""Largest candidate on a boss, as a share of its box: a weak point is a
part of it."""

RETICLE_SIZE = 24
"""A mask at most this many store pixels across, centred within
:data:`RETICLE_NEAR` of the reticle, is the reticle itself (a ring with a
dot and four ticks: masks of it, its ring alone, its ticks)."""

RETICLE_NEAR = 7

RETICLE_MIN = 0.55
"""Least match (:class:`Reticle`) for the reticle to count as found."""

PER_FRAME = 4

SAM_BATCH = 4
"""Frames through SAM 2's image encoder at once (beside other GPU work)."""

QUOTA = {
    "steelhead": 6,
    "scrapper": 6,
    "steel_eel": 5,
    "drizzler": 3,
    "flyfish": 2,
    "stinger": 2,
    "griller": 2,
    "slammin_lid": 1,
    "throw": 3,
    "after_throw": 0,
}
"""Cards a group on the sheet (30 in all). The frames after a throw gave
the bomb's burst and the player's own character, no Maws (6 October): none
shown."""

NAMES = (
    "Steelhead's bomb",
    "Scrapper's driver (back)",
    "Steel Eel's driver (tail)",
    "Drizzler's torpedo",
    "Drizzler's inside (open)",
    "Stinger's pot",
    "Flyfish's hatch (open)",
    "Maws' mouth",
    "Maws",
    "Mudmouth's mouth",
    "Griller's meat",
    "Slammin' Lid's driver",
    "the boss's body",
    "junk",
)


def throw_onsets(entry: str) -> np.ndarray:
    """Store frames of an entry where a bomb is thrown (R pressed after at
    least 1 s without), inside its waves."""
    from agentzero.data.controller import BUTTON_NAMES

    if entry.startswith("sessions/"):
        from agentzero.data.session import load_session
        from agentzero.detect.data import DATASET

        actions = load_session(DATASET / entry.split("/")[1]).segment().actions
        r = actions.buttons[:, BUTTON_NAMES.index("r")] & actions.mask
    else:
        from agentzero.policy.corpus import CACHE

        probs = np.load(CACHE / "v4" / f"{entry}.npz")["button_probs"]
        r = probs[:, BUTTON_NAMES.index("r")].astype(np.float32) >= 0.5
    frames = len(r) // 3
    pressed = r[: frames * 3].reshape(frames, 3).any(1)
    inside = np.zeros(frames, bool)
    waves = W.in_wave_frames(STORE / entry)
    inside[waves[waves < frames]] = True
    onsets = []
    last = -100
    for k in np.flatnonzero(pressed & inside):
        if k - last > 10 and not pressed[max(0, k - 10) : k].any():
            onsets.append(int(k))
        last = k
    if len(onsets) > THROWS_PER_ENTRY:
        keep = np.linspace(0, len(onsets) - 1, THROWS_PER_ENTRY).round().astype(int)
        onsets = [onsets[i] for i in keep]
    return np.array(onsets, int)


def events(kills: list[dict], throws: dict[str, np.ndarray]) -> list[dict]:
    """The frames to read (see the module): per event its ``kind`` (the
    boss's class, or ``throw``), entry and frames, each ``(store frame,
    the boss's box or None, "near" | "before" | "throw")``: a kill's last
    :data:`KILL_FRAMES` and, where its track was seen, the frames
    :data:`BEFORE` it; a throw's :data:`THROW_FRAMES`."""
    found = []
    for kill in kills:
        track = {k: box for k, box in kill["track"]}
        known = np.array(sorted(track))
        frames = []
        for start, stop, where in (
            (kill["end"] - KILL_FRAMES + 1, kill["end"] + 1, "near"),
            (kill["end"] - BEFORE[0], kill["end"] - BEFORE[1] + 1, "before"),
        ):
            for k in range(max(start, 0), stop):
                j = known[np.abs(known - k).argmin()]
                if abs(j - k) <= 3:
                    frames.append((k, track[int(j)], where))
        found.append({"kind": kill["class"], "entry": kill["entry"], "frames": frames})
    for entry, onsets in throws.items():
        for k in onsets:
            frames = [
                (int(k) + d, None, "throw")
                for d in range(THROW_FRAMES[0], THROW_FRAMES[1] + 1)
            ]
            found.append({"kind": "throw", "entry": entry, "frames": frames})
    return found


def after_throws(throws: dict[str, np.ndarray]) -> list[dict]:
    """The events of the frames after each throw (:data:`AFTER_THROW`)."""
    return [
        {
            "kind": "after_throw",
            "entry": entry,
            "frames": [(int(k) + d, None, "after") for d in range(*AFTER_THROW)],
        }
        for entry, onsets in throws.items()
        for k in onsets
    ]


class Reticle:
    """Where the reticle is: it moves up and down the screen as the player
    aims (the masks you named "crosshair" lie from 0.31 to 0.63 of the
    height, 5th to 95th percentile, and 0.508 across). A ring with a dot,
    about 9 store pixels across, matched (normalised cross-correlation on
    the luminance) along the screen's middle strip; on the named masks it
    lands within 6 pixels of them 78% of the time where it matches at 0.5
    or more."""

    def __init__(self, device: torch.device):
        yy, xx = np.mgrid[-10:10, -10:10] + 0.5
        r = np.hypot(yy, xx)
        ring = (np.abs(r - 4.5) < 1.0) * 1.0 + (r < 1.5) * 1.0
        ring -= ring.mean()
        ring /= np.linalg.norm(ring)
        self.kernel = torch.from_numpy(ring.astype(np.float32))[None, None].to(device)
        self.ones = torch.ones_like(self.kernel)

    @torch.no_grad()
    def find(self, frames: torch.Tensor) -> list[tuple[float, float, float]]:
        """Per RGB frame (uint8 ``[B, H, W, 3]``) the reticle's centre (store
        pixels) and the match; the screen's default place where it is
        found nowhere (match under :data:`RETICLE_MIN`)."""
        height, width = frames.shape[1:3]
        x0, x1 = int(0.44 * width), int(0.58 * width)
        y0, y1 = int(0.12 * height), int(0.92 * height)
        rgb = frames[:, y0:y1, x0:x1].float()
        gray = (rgb[..., 0] * 0.299 + rgb[..., 1] * 0.587 + rgb[..., 2] * 0.114)[
            :, None
        ]
        n = self.kernel.numel()
        num = F.conv2d(gray, self.kernel)
        s = F.conv2d(gray, self.ones)
        s2 = F.conv2d(gray * gray, self.ones)
        ncc = (num / (s2 - s * s / n).clamp(min=1e-6).sqrt())[:, 0]
        out = []
        for m in ncc:
            best = float(m.max())
            iy, ix = divmod(int(m.argmax()), m.shape[1])
            if best >= RETICLE_MIN:
                out.append((x0 + ix + 10.0, y0 + iy + 10.0, best))
            else:
                out.append((W.CROSSHAIR[0] * width, W.CROSSHAIR[1] * height, best))
        return out


class Prompter:
    """SAM 2.1 tiny prompted at given points of a frame."""

    def __init__(self, device: torch.device):
        from transformers import Sam2Model, Sam2Processor

        from agentzero.state.discover import MODEL

        self.device = device
        self.dtype = torch.bfloat16 if device.type == "cuda" else torch.float32
        processor = Sam2Processor.from_pretrained(MODEL).image_processor
        self.side = processor.size["height"]
        self.sam = Sam2Model.from_pretrained(MODEL).to(device, dtype=self.dtype).eval()
        self.mean = torch.tensor(processor.image_mean, device=device).view(1, 3, 1, 1)
        self.std = torch.tensor(processor.image_std, device=device).view(1, 3, 1, 1)

    @torch.no_grad()
    def masks(
        self, frames: torch.Tensor, points: list[np.ndarray]
    ) -> list[tuple[torch.Tensor, torch.Tensor]]:
        """Per RGB frame (uint8 ``[B, H, W, 3]`` on the device) and its
        points (``[P, 2]`` store pixels), every prompt's three masks (bool
        ``[3 P, H, W]``) and their scores."""
        height, width = frames.shape[1:3]
        x = frames.permute(0, 3, 1, 2).float() / 255
        x = F.interpolate(
            x, (self.side, self.side), mode="bilinear", align_corners=False
        )
        embeddings = self.sam.get_image_embeddings(
            ((x - self.mean) / self.std).to(self.dtype)
        )
        out = []
        for b in range(len(frames)):
            scaled = points[b] * np.array([self.side / width, self.side / height])
            prompts = torch.tensor(
                scaled[:, None], device=self.device, dtype=self.dtype
            )[None]
            labels = torch.ones(
                1, len(points[b]), 1, dtype=torch.long, device=self.device
            )
            result = self.sam(
                image_embeddings=[e[b : b + 1] for e in embeddings],
                input_points=prompts,
                input_labels=labels,
                multimask_output=True,
            )
            scores = result.iou_scores[0].float().flatten()
            low = result.pred_masks[0].float().flatten(0, 1)[:, None]
            masks = (
                F.interpolate(
                    low, (height, width), mode="bilinear", align_corners=False
                )[:, 0]
                > 0
            )
            out.append((masks, scores))
        return out


def window_of(kind: str, box: np.ndarray) -> np.ndarray:
    """A boss's window (store pixels, ``x0, y0, x1, y1``) from its box:
    :data:`agentzero.detect.weakpoints.WINDOWS` where the boss has one."""
    wx0, wy0, wx1, wy1 = W.WINDOWS.get(kind, (-0.25, -1.0, 1.25, 1.1))
    w, h = box[2] - box[0], box[3] - box[1]
    return np.array(
        [box[0] + wx0 * w, box[1] + wy0 * h, box[0] + wx1 * w, box[1] + wy1 * h]
    )


def reticle_like(boxes: torch.Tensor, rx: float, ry: float) -> torch.Tensor:
    """Bool ``[M]``: which boxes (xyxy, store pixels) are the reticle at
    ``rx, ry`` (:data:`RETICLE_SIZE`, :data:`RETICLE_NEAR`)."""
    side = torch.maximum(boxes[:, 2] - boxes[:, 0], boxes[:, 3] - boxes[:, 1])
    cx, cy = (boxes[:, 0] + boxes[:, 2]) / 2, (boxes[:, 1] + boxes[:, 3]) / 2
    near = ((cx - rx) ** 2 + (cy - ry) ** 2).sqrt() <= RETICLE_NEAR
    return (side <= RETICLE_SIZE) & near


def choose(
    masks: torch.Tensor,
    scores: torch.Tensor,
    reticle: tuple[float, float, float],
    window: np.ndarray | None,
    anchor: np.ndarray | None,
    big: bool = False,
) -> tuple[list[int], list[bool]]:
    """The kept masks of a frame (see the module) and whether each holds
    the reticle: those first, then the smallest, at most
    :data:`PER_FRAME`, none alike another (IoU 0.7)."""
    from agentzero.state.discover import boxes_of

    height, width = masks.shape[1:]
    area = masks.flatten(1).float().mean(1)
    boxes = boxes_of(masks).float()
    rx, ry = round(reticle[0]), round(reticle[1])
    under = masks[:, max(ry - 2, 0) : ry + 3, max(rx - 2, 0) : rx + 3].flatten(1).any(1)
    is_reticle = reticle_like(boxes, rx, ry)
    ok = (scores >= 0.5) & (area >= MIN_AREA) & (area <= MAX_AREA) & ~is_reticle
    if window is not None:
        cx, cy = (boxes[:, 0] + boxes[:, 2]) / 2, (boxes[:, 1] + boxes[:, 3]) / 2
        w = torch.tensor(window, device=masks.device, dtype=torch.float32)
        ok &= (cx >= w[0]) & (cx <= w[2]) & (cy >= w[1]) & (cy <= w[3])
        a = torch.tensor(anchor, device=masks.device, dtype=torch.float32)
        anchor_area = max(float((a[2] - a[0]) * (a[3] - a[1])), 1.0)
        ok &= area * height * width <= MAX_SHARE * anchor_area
    elif big:
        cx, cy = (
            (boxes[:, 0] + boxes[:, 2]) / 2 / width,
            (boxes[:, 1] + boxes[:, 3]) / 2 / height,
        )
        x0, y0, x1, y1 = AFTER_REGION
        ok &= (area >= AFTER_AREA) & (cx >= x0) & (cx <= x1) & (cy >= y0) & (cy <= y1)
    else:
        ok &= under
    index = torch.nonzero(ok).flatten().tolist()
    index.sort(key=lambda i: (not bool(under[i]), float(area[i])))
    kept: list[int] = []
    for i in index:
        if len(kept) >= PER_FRAME:
            break
        if kept:
            a = masks[i].flatten().float()
            others = masks[kept].flatten(1).float()
            inter = others @ a
            union = others.sum(1) + a.sum() - inter
            if (inter / union.clamp(min=1)).max() >= 0.7:
                continue
        kept.append(i)
    return kept, [bool(under[i]) for i in kept]


def candidates(found: list[dict], device: torch.device) -> dict[str, np.ndarray]:
    """The candidates of every event's frames (see the module): per
    candidate its event, kind, frame's place (``near``, ``before``,
    ``throw``), entry, store frame, box (store pixels), thumb, area, score,
    whether it holds the reticle and how well the reticle was found, its
    boss's box (store pixels; zeros for a throw) and place on it (``rel``,
    NaN for a throw)."""
    from torchcodec.decoders import VideoDecoder

    from agentzero.state.discover import boxes_of, thumbs
    from agentzero.state.signals import FRAME

    prompter = Prompter(device)
    reticle = Reticle(device)
    height, width = FRAME
    keys = (
        "event",
        "kind",
        "where",
        "entry",
        "frame",
        "box",
        "thumb",
        "area",
        "score",
        "under",
        "reticle",
        "reticle_xy",
        "anchor_box",
        "rel",
    )
    rows: dict[str, list] = {k: [] for k in keys}
    by_entry: dict[str, list[tuple]] = {}
    for e, event in enumerate(found):
        for k, box, where in event["frames"]:
            by_entry.setdefault(event["entry"], []).append((e, k, box, where))
    for n, (entry, wanted) in enumerate(sorted(by_entry.items()), 1):
        decoder = VideoDecoder(
            str(STORE / entry / "frames.mp4"), dimension_order="NHWC", seek_mode="exact"
        )
        count = decoder.metadata.num_frames
        wanted = [w for w in wanted if 0 <= w[1] < count]
        for start in range(0, len(wanted), 16):
            part = wanted[start : start + 16]
            pictures = decoder.get_frames_at([w[1] for w in part]).data.to(device)
            found_reticle = reticle.find(pictures)
            points, anchors, windows = [], [], []
            for (e, k, box, where), ret in zip(part, found_reticle, strict=True):
                here = [np.array(ret[:2])]
                anchor = window = None
                if box is not None:
                    anchor = np.array(
                        [
                            box[0] * width,
                            box[1] * height,
                            box[2] * width,
                            box[3] * height,
                        ],
                        np.float32,
                    )
                    window = window_of(found[e]["kind"], anchor)
                    steps = (np.arange(GRID) + 0.5) / GRID
                    xs = window[0] + steps * (window[2] - window[0])
                    ys = window[1] + steps * (window[3] - window[1])
                    here += [np.array([x, y]) for y in ys for x in xs]
                elif where == "after":
                    x0, y0, x1, y1 = AFTER_REGION
                    here += [
                        np.array(
                            [
                                (x0 + (x1 - x0) * fx) * width,
                                (y0 + (y1 - y0) * fy) * height,
                            ]
                        )
                        for fx in (0.2, 0.5, 0.8)
                        for fy in (0.2, 0.5, 0.8)
                    ]
                else:
                    here += [
                        np.array([ret[0] + dx * width, ret[1] + dy * height])
                        for dx in (-0.04, 0.0, 0.04)
                        for dy in (-0.05, 0.0, 0.05)
                        if dx or dy
                    ]
                pts = np.stack(here).clip([0, 0], [width - 1, height - 1])
                points.append(pts)
                anchors.append(anchor)
                windows.append(window)
            results = []
            for b in range(0, len(part), SAM_BATCH):
                results += prompter.masks(
                    pictures[b : b + SAM_BATCH], points[b : b + SAM_BATCH]
                )
            for (e, k, box, where), ret, anchor, window, (masks, scores) in zip(
                part, found_reticle, anchors, windows, results, strict=True
            ):
                kept, under = choose(
                    masks, scores, ret, window, anchor, big=where == "after"
                )
                if not kept:
                    continue
                boxes = boxes_of(masks[kept]).cpu().numpy().astype(np.float32)
                bits = thumbs(masks[kept])
                area = masks[kept].flatten(1).float().mean(1).cpu().numpy()
                rel = (
                    W.relative(boxes, anchor)
                    if anchor is not None
                    else np.full((len(boxes), 3), np.nan, np.float32)
                )
                for i in range(len(kept)):
                    rows["event"].append(e)
                    rows["kind"].append(found[e]["kind"])
                    rows["where"].append(where)
                    rows["entry"].append(entry)
                    rows["frame"].append(k)
                    rows["box"].append(boxes[i])
                    rows["thumb"].append(bits[i])
                    rows["area"].append(float(area[i]))
                    rows["score"].append(float(scores[kept[i]]))
                    rows["under"].append(under[i])
                    rows["reticle"].append(ret[2])
                    rows["reticle_xy"].append(ret[:2])
                    rows["anchor_box"].append(
                        anchor if anchor is not None else np.zeros(4, np.float32)
                    )
                    rows["rel"].append(rel[i])
        print(
            f"step {n}/{len(by_entry)} {entry}: {len(rows['entry'])} candidates in all",
            file=sys.stderr,
            flush=True,
        )
    return {k: np.array(v) for k, v in rows.items()}


def embed(cand: dict[str, np.ndarray], device: torch.device) -> np.ndarray:
    """Round 5b's features (``[N, 1536]``) of the candidates, on the store
    frames."""
    from torchcodec.decoders import VideoDecoder

    from agentzero.state.discover import THUMB, Fine

    model = Fine(device)
    tight = np.zeros((len(cand["entry"]), 1536), np.float16)
    keys: dict[tuple[str, int], list[int]] = {}
    for i, (entry, k) in enumerate(zip(cand["entry"], cand["frame"], strict=True)):
        keys.setdefault((str(entry), int(k)), []).append(i)
    by_entry: dict[str, list[int]] = {}
    for entry, k in keys:
        by_entry.setdefault(entry, []).append(k)
    for entry, frames in by_entry.items():
        decoder = VideoDecoder(
            str(STORE / entry / "frames.mp4"), dimension_order="NHWC", seek_mode="exact"
        )
        frames = sorted(frames)
        for start in range(0, len(frames), 16):
            part = frames[start : start + 16]
            pictures = decoder.get_frames_at(part).data.to(device)
            index, rows = [], []
            for j, k in enumerate(part):
                for i in keys[(entry, k)]:
                    index.append(j)
                    rows.append(i)
            bits = np.unpackbits(cand["thumb"][rows], axis=1)[:, : THUMB * THUMB]
            features, _ = model.embed(
                pictures,
                torch.from_numpy(cand["box"][rows]).float().to(device),
                torch.from_numpy(bits.reshape(-1, THUMB, THUMB).astype(np.float32)).to(
                    device
                ),
                torch.tensor(index, device=device),
                1.0,
            )
            tight[rows] = features.cpu().numpy()
    return tight


SPARK_SOLIDITY = 0.8
SPARK_AREA = 0.015
"""A cluster whose masks' median solidity is under :data:`SPARK_SOLIDITY`
and median area under :data:`SPARK_AREA` (of the frame) is the hit effect
where the shots land (a spiky white or pink burst: 0.67 to 0.78 on the
first sheet, the Steelhead's bomb 0.87), not shown."""


def solidity(thumbs: np.ndarray) -> np.ndarray:
    """Each mask's area over its convex hull's (its 32 x 32 bit map)."""
    from scipy.spatial import ConvexHull

    from agentzero.state.discover import THUMB

    bits = np.unpackbits(thumbs, axis=1)[:, : THUMB * THUMB].reshape(-1, THUMB, THUMB)
    found = np.ones(len(bits), np.float32)
    corners = np.array([[0, 0], [1, 0], [0, 1], [1, 1]], float)
    for i, b in enumerate(bits):
        ys, xs = np.nonzero(b)
        if len(ys) < 5:
            continue
        points = (np.stack([xs, ys], 1)[:, None] + corners[None]).reshape(-1, 2)
        if np.ptp(points[:, 0]) > 1 and np.ptp(points[:, 1]) > 1:
            found[i] = len(ys) / max(ConvexHull(points).volume, 1.0)
    return found


def cluster(cand: dict[str, np.ndarray], tight: np.ndarray, seed: int = 0):
    """Per group (a kill's boss class, or the throws), spherical k-means of
    the candidates' features (the pooled half, unit length) with their
    place on the boss beside them, one cluster a :data:`PER_CLUSTER`. A
    cluster ranks by how tight it is, how much more of it lies in a kill's
    last second than the group's candidates do (a weak point shows there,
    not seconds before) and how much of it holds the reticle; shown: the
    best of each group with members in 3 events and 3 jobs or more, up to
    its :data:`QUOTA`. Returns each candidate's cluster, its similarity, the
    centres, the shown clusters and each one's group and words."""
    from agentzero.state.discover import kmeans

    pooled = tight[:, 768:].astype(np.float32)
    pooled /= np.linalg.norm(pooled, axis=1, keepdims=True) + 1e-6
    place = (
        np.nan_to_num(cand["rel"][:, :2].astype(np.float32), nan=0.5).clip(-1.5, 1.5)
        - 0.5
    )
    features = np.concatenate([pooled, place], 1)
    features /= np.linalg.norm(features, axis=1, keepdims=True) + 1e-6
    label = np.full(len(features), -1)
    similarity = np.zeros(len(features), np.float32)
    centres, shown, about = [], [], {}
    near = cand["where"] == "near"
    boxes = torch.from_numpy(cand["box"]).float()
    xy = torch.from_numpy(cand["reticle_xy"]).float()
    side = torch.maximum(boxes[:, 2] - boxes[:, 0], boxes[:, 3] - boxes[:, 1])
    centre = torch.stack(
        [(boxes[:, 0] + boxes[:, 2]) / 2, (boxes[:, 1] + boxes[:, 3]) / 2], 1
    )
    reticle = (side <= RETICLE_SIZE) & ((centre - xy).norm(dim=1) <= RETICLE_NEAR)
    kept = ~reticle.numpy()
    solid = solidity(cand["thumb"])
    for group, quota in QUOTA.items():
        rows = np.flatnonzero((cand["kind"] == group) & kept)
        if len(rows) < 6:
            continue
        k = max(1, round(len(rows) / PER_CLUSTER))
        c, lab, _ = kmeans(features[rows], k, seed)
        base = len(centres)
        centres.extend(c)
        label[rows] = lab + base
        similarity[rows] = (features[rows] * c[lab]).sum(1)
        baseline = float(near[rows].mean())
        ranked = []
        for j in range(len(c)):
            members = rows[lab == j]
            jobs = len(set(cand["entry"][members].tolist()))
            events_n = len(set(cand["event"][members].tolist()))
            if len(members) < 6 or jobs < 3 or events_n < 3:
                continue
            if (
                np.median(solid[members]) < SPARK_SOLIDITY
                and np.median(cand["area"][members]) < SPARK_AREA
            ):
                continue  # the hit effect
            share = float(near[members].mean())
            under = float(cand["under"][members].mean())
            tightness = float(similarity[members].mean())
            killed = group not in ("throw", "after_throw")
            rank = tightness + under * 0.5 + (share - baseline if killed else 0.0)
            ranked.append((rank, base + j))
            words = {
                "throw": "bomb thrown",
                "after_throw": "0.6 to 1.4 s after a bomb, big and low in the picture",
            }.get(group, f"{group} killed")
            if killed:
                words += f" · {share:.0%} in its last second (all {baseline:.0%})"
            if group != "after_throw":
                words += f" · {under:.0%} under the crosshair"
            words += f" · {events_n} events"
            about[base + j] = (group, words)
        shown += [j for _, j in sorted(ranked, reverse=True)[:quota]]
    return label, similarity, np.array(centres), shown, about


PER_CLUSTER = 15


def picture(cand: dict[str, np.ndarray], i: int, image: Image.Image) -> Image.Image:
    """A candidate's picture: the frame around the crosshair and the thing
    (a square 3 times the larger of the thing and 15% of the frame's
    height), the thing outlined in magenta, its boss's box in cyan."""
    from agentzero.state.discover import THUMB, outline
    from agentzero.state.signals import FRAME

    scale = image.width / FRAME[1]
    x0, y0, x1, y1 = cand["box"][i] * scale
    side = max(x1 - x0, y1 - y0, 0.15 * image.height) * 3
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    left, top = cx - side / 2, cy - side / 2
    crop = image.crop((round(left), round(top), round(left + side), round(top + side)))
    size = 200
    crop = crop.resize((size, size), Image.BILINEAR)
    s = size / side
    draw = ImageDraw.Draw(crop)
    anchor = cand["anchor_box"][i] * scale
    if anchor.any():
        draw.rectangle(
            [
                (anchor[0] - left) * s,
                (anchor[1] - top) * s,
                (anchor[2] - left) * s,
                (anchor[3] - top) * s,
            ],
            outline=(0, 230, 255),
            width=2,
        )
    bits = np.unpackbits(cand["thumb"][i])[: THUMB * THUMB].reshape(THUMB, THUMB)
    for y, x in zip(*np.nonzero(outline(bits)), strict=True):
        px = (x0 + (x + 0.5) / THUMB * (x1 - x0) - left) * s
        py = (y0 + (y + 0.5) / THUMB * (y1 - y0) - top) * s
        draw.rectangle([px - 0.6, py - 0.6, px + 0.6, py + 0.6], fill=(255, 0, 255))
    return crop


def source_frames_720(
    cand: dict[str, np.ndarray], rows: list[int], cache: Path | None = None
) -> dict[int, Image.Image]:
    """The source video's pictures (720p, the game's region) of the given
    candidates' frames, decoded once a frame and kept as JPEG under
    ``cache`` (a rewrite of the sheet reads no video again: each frame read
    from the Dropbox mount churns the pool)."""
    return pictures_720(
        [(str(cand["entry"][i]), int(cand["frame"][i])) for i in rows], cache, rows
    )


def pictures_720(
    keys: list[tuple[str, int]], cache: Path | None, rows: list[int]
) -> dict[int, Image.Image]:
    """``rows[j]``'s picture: frame ``keys[j]`` (entry, store frame) at the
    source's size, from ``cache`` when it was decoded before."""
    from agentzero.state.discover import source_frames

    def path(entry: str, k: int) -> Path | None:
        return None if cache is None else cache / entry / f"{k:05d}.jpg"

    wanted: dict[str, set[int]] = {}
    for entry, k in keys:
        p = path(entry, k)
        if p is None or not p.is_file():
            wanted.setdefault(entry, set()).add(k)
    decoded: dict[tuple[str, int], Image.Image] = {}
    for entry, frames in wanted.items():
        frames = sorted(frames)
        for k, picture_ in zip(
            frames, source_frames(STORE, entry, frames), strict=True
        ):
            image = Image.fromarray(picture_)
            decoded[(entry, k)] = image
            p = path(entry, k)
            if p is not None:
                p.parent.mkdir(parents=True, exist_ok=True)
                image.save(p, "JPEG", quality=90)
    found = {}
    for row, (entry, k) in zip(rows, keys, strict=True):
        found[row] = decoded.get((entry, k)) or Image.open(path(entry, k)).convert(
            "RGB"
        )
    return found


def write(
    out: Path, cand: dict[str, np.ndarray], tight: np.ndarray, seed: int = 0
) -> Path:
    """The clusters and the naming sheet (``sheet-7d.html``), the
    candidates and clusters in ``dense-7d.npz``."""
    from agentzero.state.discover import SALMONIDS, pick_examples, write_sheet

    label, similarity, centres, shown, about = cluster(cand, tight, seed)
    np.savez(
        out / "dense-7d.npz",
        **cand,
        tight=tight,
        label=label,
        similarity=similarity,
        centres=centres,
        shown=np.array(shown),
    )
    entry_names = sorted(set(cand["entry"].tolist()))
    index = {n: i for i, n in enumerate(entry_names)}
    keep = label >= 0
    kept = np.flatnonzero(keep)
    entry_of = np.array([index[n] for n in cand["entry"]])
    examples = 12
    chosen = []
    for c in shown:
        members = np.flatnonzero(label == c)
        chosen += pick_examples(members, similarity, entry_of, max(examples, 14))
    print(f"decoding {len(set(chosen))} pictures at 720p", file=sys.stderr, flush=True)
    sources = source_frames_720(cand, sorted(set(chosen)), out / "pictures")
    masks = {
        "entry": entry_of[keep],
        "frame": cand["frame"][keep].astype(int),
        "box": cand["box"][keep],
        "thumb": cand["thumb"][keep],
        "area": cand["area"][keep],
    }

    def shown_picture(j: int) -> Image.Image:
        i = int(kept[j])
        if i in sources:
            return picture(cand, i, sources[i])
        return Image.new("RGB", (200, 200), (40, 40, 40))

    labels = label[keep]
    note = (
        "Weak points, round 7d: things on a boss in the second before it went down, while the "
        "player fired (your sessions and Azu's jobs, 10 frames a second), outlined in magenta, the "
        "boss's box in cyan; for bombs, what was under the crosshair as the bomb was thrown. "
        f"{len(shown)} groups, those of each boss found most in its last second (against 2 to 3 s "
        "before) and most under the crosshair. Name what a group shows (a weak "
        'point, the boss\'s body, a lesser Salmonid...), "mixed" when it holds several kinds, '
        '"junk" drops it.'
    )
    path = write_sheet(
        out / "sheet-7d.html",
        STORE,
        masks,
        entry_names,
        labels,
        similarity[keep],
        centres,
        "weak-7d",
        "object-names-7d.json",
        note,
        options=NAMES + tuple(SALMONIDS),
        examples=examples,
        contexts=0,
        suggestions={c: [(n, 1.0) for n in suggest(about[c][0])] for c in shown},
        shown=shown,
        picture=shown_picture,
        picture_px=200,
    )
    page = path.read_text()
    for c in shown:
        words = about[c][1]
        page = page.replace(
            f'<span class="id">#{c}</span>',
            f'<span class="id">#{c}</span><span class="meta"><b>{words}</b></span>',
            1,
        )
    path.write_text(page)
    return path


TYPICAL = 0.6
"""Share of a cluster, the most typical first, the naming sheet drew its
examples from (:func:`agentzero.state.discover.pick_examples`): what a
name speaks for."""


def named_boxes(
    names: dict, cand: dict[str, np.ndarray], classes: dict[str, str]
) -> list[dict]:
    """The candidates of the clusters a saved naming sheet named
    (``names``: ``{"clusters": {id: {"name", "mixed"}}}``) with a name
    ``classes`` maps to a class, not mixed, in each cluster's most typical
    :data:`TYPICAL`: store boxes ``{"entry", "frame", "class", "x", "y",
    "w", "h", "by": "named"}`` as fractions of the store frame, for
    :func:`agentzero.detect.selfcheck.frames_of_boxes`."""
    from agentzero.state.signals import FRAME

    height, width = FRAME
    found = []
    for cluster, answer in names["clusters"].items():
        cls = classes.get(answer.get("name", "").strip().lower())
        if cls is None or answer.get("mixed"):
            continue
        members = np.flatnonzero(cand["label"] == int(cluster))
        if not len(members):
            continue
        cut = np.quantile(cand["similarity"][members], 1 - TYPICAL)
        for i in members[cand["similarity"][members] >= cut]:
            x0, y0, x1, y1 = (float(v) for v in cand["box"][i])
            found.append(
                {
                    "entry": str(cand["entry"][i]),
                    "frame": int(cand["frame"][i]),
                    "class": cls,
                    "x": round(x0 / width, 5),
                    "y": round(y0 / height, 5),
                    "w": round((x1 - x0) / width, 5),
                    "h": round((y1 - y0) / height, 5),
                    "by": "named",
                }
            )
    return found


def suggest(group: str) -> tuple[str, ...]:
    return {
        "steelhead": ("Steelhead's bomb",),
        "scrapper": ("Scrapper's driver (back)",),
        "steel_eel": ("Steel Eel's driver (tail)",),
        "drizzler": ("Drizzler's inside (open)", "Drizzler's torpedo"),
        "flyfish": ("Flyfish's hatch (open)",),
        "stinger": ("Stinger's pot",),
        "griller": ("Griller's meat",),
        "slammin_lid": ("Slammin' Lid's driver",),
        "throw": ("Maws' mouth", "Flyfish's hatch (open)", "Mudmouth's mouth"),
        "after_throw": ("Maws", "Maws' mouth", "Mudmouth"),
    }[group] + ("the boss's body",)


def main() -> None:
    """Command line entry point."""
    parser = argparse.ArgumentParser(description="Weak points around kills and throws.")
    parser.add_argument("--out", type=Path, default=OUT)
    parser.add_argument(
        "--detections",
        type=Path,
        nargs="+",
        default=[W.OUT / "aim-detections.jsonl", W.OUT / "aim-detections-azu.jsonl"],
    )
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--after",
        action="store_true",
        help="add the frames after each throw (a Maws surfacing) to the candidates",
    )
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cache = args.out / "candidates.npz"
    if cache.is_file():
        cand = dict(np.load(cache, allow_pickle=False))
        if args.after and not (cand["kind"] == "after_throw").any():
            throws = {}
            for path in args.detections:
                if path.is_file():
                    for entry in sorted(
                        {json.loads(line)["entry"] for line in path.open()}
                    ):
                        throws[entry] = throw_onsets(entry)
            found = after_throws(throws)
            first = int(cand["event"].max()) + 1
            more = candidates(found, device)
            more["event"] = more["event"] + first
            more["tight"] = embed(more, device)
            cand = {k: np.concatenate([cand[k], more[k]]) for k in cand}
            np.savez(cache, **cand)
    else:
        kills, throws = [], {}
        for path in args.detections:
            if not path.is_file():
                continue
            found = W.kills(path)
            kills += found
            entries = sorted({json.loads(line)["entry"] for line in path.open()})
            for entry in entries:
                throws[entry] = throw_onsets(entry)
            print(
                f"{path.name}: {len(found)} kills, {sum(len(throws[e]) for e in entries)} throws",
                file=sys.stderr,
            )
        found = events(kills, throws)
        (args.out / "events.json").write_text(json.dumps(found) + "\n")
        cand = candidates(found, device)
        cand["tight"] = embed(cand, device)
        np.savez(cache, **cand)
    tight = cand.pop("tight")
    counts = {k: int((cand["kind"] == k).sum()) for k in QUOTA}
    print("candidates:", counts, file=sys.stderr)
    path = write(args.out, cand, tight, args.seed)
    print(f"done; sheet {path}")


if __name__ == "__main__":
    main()
