"""SAM 2.1's sizes on Follow's job: how well each keeps a person's box on
the following frames, against its GPU memory and speed.

**The tracks.** The labeling mode's boxes of a session
(``<annotations>/<session>/<segment>.objects.jsonl``), linked into objects
by their ``id`` (Follow keeps it) or, for boxes without one, by class and
overlap with the box of the frames just before. Each object's first box is
the prompt, drawn by a person, and the boxes after it are of two kinds
(:func:`followed_unchanged`):

- **accepted**: Follow's own box, accepted as it was (its corners lie on
  the 1280 x 720 grid Follow measures its masks on). SAM 2.1 tiny made
  them, so they score agreement with what was accepted, not truth;
- **drawn**: a box a person drew or moved. These are the truth here; most
  are Follow's boxes a person corrected, so they lie where tiny went
  wrong.

**The runs.** Each size follows every object from its prompt as Follow
does (the frame's objects in one request, forward, the tracker's own rules
for losing one), on a copy of the frames kept outside Dropbox
(:func:`clip`, under :data:`CACHE`). Scored per size: IoU with the drawn
boxes and with the accepted ones (a lost object scores 0), the share of
boxes at IoU 0.75 or more, how long objects were kept, milliseconds per
frame and the peak GPU memory of the requests.

Usage::

    uv run python -m agentzero.track.compare --session 2026-09-27_15-20-03 \\
        --session 2026-09-25_13-06-16 --out runs/agentone/perception/track
"""

import argparse
import json
import subprocess
import time
from dataclasses import dataclass, field
from pathlib import Path

import torch
from torchcodec.decoders import VideoDecoder
from torchvision.ops import box_iou

from agentzero.detect import data
from agentzero.track.sam2 import GIB, Prompt, Tracker

MODELS = {
    "tiny": "facebook/sam2.1-hiera-tiny",
    "small": "facebook/sam2.1-hiera-small",
    "base_plus": "facebook/sam2.1-hiera-base-plus",
    "large": "facebook/sam2.1-hiera-large",
}
"""SAM 2.1's checkpoints in transformers' format, smallest first."""

CACHE = Path("~/.cache/nosnap/agentzero-track").expanduser()
"""Where the clips of the labelled stretches are kept."""

MAX_FOLLOW = 90
"""Most frames followed from a prompt (3 s at 30 fps)."""

LINK_GAP = 6
"""Most frames between two boxes without an id linked into one object."""

LINK_IOU = 0.3
"""Least overlap of two boxes without an id linked into one object."""

GOOD_IOU = 0.75
"""IoU at which a followed box needs no correction."""


def followed_unchanged(box: dict, width: int = 1280, height: int = 720) -> bool:
    """Whether a box is Follow's own, accepted unchanged: its corners lie on
    the grid Follow measures its masks on (720 lines,
    :data:`agentzero.track.sam2.MASK_HEIGHT`), up to the label file's
    rounding to 5 decimals."""
    values = (box["x"] * width, box["y"] * height, box["w"] * width, box["h"] * height)
    return all(abs(v - round(v)) < 0.02 for v in values)


@dataclass
class Track:
    """One object's boxes, ``{frame: (x, y, w, h)}``, and which of them a
    person drew (the rest are Follow's, accepted)."""

    key: str
    cls: str
    boxes: dict[int, tuple[float, float, float, float]] = field(default_factory=dict)
    drawn: set[int] = field(default_factory=set)

    @property
    def start(self) -> int:
        return min(self.boxes)

    @property
    def end(self) -> int:
        return max(self.boxes)


def read_tracks(path: Path) -> list[Track]:
    """The objects of an objects file (see the module); people's boxes only,
    objects of one box left out."""
    tracks: dict[str, Track] = {}
    loose: list[Track] = []
    for line in data.read_objects(path):
        if not data.is_reviewed(line):
            continue
        frame = int(line["frame"])
        for box in line.get("boxes") or []:
            if box.get("by", "user") == "model":
                continue
            xywh = (box["x"], box["y"], box["w"], box["h"])
            if box.get("id") is not None:
                key = f"{box['class']}#{box['id']}"
                track = tracks.setdefault(key, Track(key, box["class"]))
            else:
                track = link(loose, box["class"], frame, xywh)
            track.boxes[frame] = xywh
            if not followed_unchanged(box):
                track.drawn.add(frame)
    found = list(tracks.values()) + loose
    return sorted((t for t in found if len(t.boxes) > 1), key=lambda t: t.start)


def link(loose: list[Track], cls: str, frame: int, xywh: tuple[float, ...]) -> Track:
    """The object without an id a box belongs to: the one of its class whose
    last box, at most :data:`LINK_GAP` frames before, overlaps it most
    (IoU :data:`LINK_IOU` or more); else a new one."""
    best, best_iou = None, LINK_IOU
    for track in loose:
        if track.cls != cls or not 0 < frame - track.end <= LINK_GAP:
            continue
        iou = overlap(track.boxes[track.end], xywh)
        if iou >= best_iou:
            best, best_iou = track, iou
    if best is None:
        best = Track(f"{cls}@{frame}#{len(loose)}", cls)
        loose.append(best)
    return best


def overlap(a: tuple[float, ...] | None, b: tuple[float, ...] | None) -> float:
    """IoU of two ``(x, y, w, h)`` boxes; 0 when either is missing."""
    if a is None or b is None:
        return 0.0
    xyxy = torch.tensor([[a[0], a[1], a[0] + a[2], a[1] + a[3]]])
    other = torch.tensor([[b[0], b[1], b[0] + b[2], b[1] + b[3]]])
    return float(box_iou(xyxy, other)[0, 0])


def clip(video: Path, first: int, last: int, out: Path) -> Path:
    """Frames ``first`` to ``last`` of ``video`` as a file of their own
    (x264 CRF 12, a keyframe every 16 frames, no B-frames), decoded once
    from the source by its index; frame ``k`` there is ``first + k`` here."""
    path = out / f"{video.parent.name}-{video.stem}-{first}-{last}.mkv"
    if path.is_file():
        return path
    out.mkdir(parents=True, exist_ok=True)
    decoder = VideoDecoder(str(video), seek_mode="approximate", dimension_order="NHWC")
    height, width = decoder.metadata.height, decoder.metadata.width
    tmp = path.with_suffix(".part.mkv")
    encoder = subprocess.Popen(
        [
            "ffmpeg", "-v", "error", "-nostdin", "-y",
            "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{width}x{height}",
            "-r", "30", "-i", "pipe:0",
            "-c:v", "libx264", "-preset", "medium", "-crf", "12",
            "-g", "16", "-bf", "0", "-pix_fmt", "yuv444p", str(tmp),
        ],
        stdin=subprocess.PIPE,
    )  # fmt: skip
    for start in range(first, last + 1, 32):
        stop = min(last + 1, start + 32)
        batch = decoder.get_frames_in_range(start, stop).data
        encoder.stdin.write(batch.numpy().tobytes())
    encoder.stdin.close()
    if encoder.wait() != 0:
        raise RuntimeError(f"ffmpeg could not write {tmp}")
    tmp.replace(path)
    return path


def follow_all(
    tracker: Tracker, video: Path, offset: int, tracks: list[Track]
) -> tuple[dict[str, dict[int, tuple[float, ...]]], dict]:
    """Every track followed from its first box, the objects starting on one
    frame in one request; the boxes by track and frame, and the runs'
    device, milliseconds per frame and peak GPU memory."""
    by_start: dict[int, list[Track]] = {}
    for track in tracks:
        by_start.setdefault(track.start, []).append(track)
    found: dict[str, dict[int, tuple[float, ...]]] = {t.key: {} for t in tracks}
    times, frames, devices = 0.0, 0, set()
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    for start, group in sorted(by_start.items()):
        count = min(MAX_FOLLOW, max(t.end for t in group) - start)
        prompts = [Prompt(i, *t.boxes[start]) for i, t in enumerate(group)]
        for message in tracker.track(str(video), start - offset, count, prompts):
            if message["type"] == "start":
                devices.add(message["device"])
            elif message["type"] == "frame":
                frames += 1
                times += message["ms"]
                for box in message["boxes"]:
                    found[group[box["id"]].key][message["frame"] + offset] = tuple(
                        box[k] for k in "xywh"
                    )
    peak = torch.cuda.max_memory_allocated() / GIB if torch.cuda.is_available() else 0
    return found, {
        "device": sorted(devices),
        "ms_per_frame": round(times / max(1, frames), 1),
        "frames": frames,
        "peak_gib": round(peak, 2),
    }


def score(tracks: list[Track], found: dict[str, dict[int, tuple[float, ...]]]) -> dict:
    """IoU with the drawn and the accepted boxes after each prompt, the
    share at :data:`GOOD_IOU` or more, and the share of labelled frames on
    which the object was still followed."""
    result = {}
    for kind in ("drawn", "accepted"):
        ious = []
        for track in tracks:
            for frame, box in track.boxes.items():
                if frame == track.start or frame - track.start > MAX_FOLLOW:
                    continue
                if (frame in track.drawn) != (kind == "drawn"):
                    continue
                ious.append(overlap(found[track.key].get(frame), box))
        result[kind] = {
            "boxes": len(ious),
            "mean_iou": round(sum(ious) / max(1, len(ious)), 3),
            "good": round(sum(i >= GOOD_IOU for i in ious) / max(1, len(ious)), 3),
            "hit50": round(sum(i >= 0.5 for i in ious) / max(1, len(ious)), 3),
        }
    kept = [
        frame in found[t.key]
        for t in tracks
        for frame in t.boxes
        if t.start < frame <= t.start + MAX_FOLLOW
    ]
    result["kept"] = round(sum(kept) / max(1, len(kept)), 3)
    return result


def main() -> None:
    """Command line entry point."""
    parser = argparse.ArgumentParser(description="SAM 2.1's sizes on Follow's job.")
    parser.add_argument("--session", action="append", required=True)
    parser.add_argument("--stem", default="video-01")
    parser.add_argument("--annotations", type=Path, default=data.ANNOTATIONS)
    parser.add_argument("--dataset", type=Path, default=data.DATASET)
    parser.add_argument(
        "--models",
        nargs="+",
        default=list(MODELS),
        help="sizes of MODELS, each with :prompt to keep the drawn extent",
    )
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    work = []
    for session in args.session:
        tracks = read_tracks(
            args.annotations / session / f"{args.stem}{data.OBJECTS_EXT}"
        )
        first = min(t.start for t in tracks)
        last = max(min(t.end, t.start + MAX_FOLLOW) for t in tracks)
        video = clip(
            data.video_path(args.dataset, session, args.stem), first, last, CACHE
        )
        drawn = sum(len(t.drawn - {t.start}) for t in tracks)
        print(
            f"{session}: {len(tracks)} objects, frames {first}-{last}, "
            f"{drawn} drawn boxes after the prompts",
            flush=True,
        )
        work.append((session, tracks, video, first))
    report = {"sessions": args.session, "models": {}}
    for name in args.models:
        size, _, fit = name.partition(":")
        tracker = Tracker(MODELS[size], fit or "mask")
        started = time.perf_counter()
        tracker.model("cuda" if torch.cuda.is_available() else "cpu")
        load_s = time.perf_counter() - started
        row = {"load_s": round(load_s, 1), "sessions": {}}
        boxes = {}
        for session, tracks, video, first in work:
            found, stats = follow_all(tracker, video, first, tracks)
            row["sessions"][session] = stats | score(tracks, found)
            boxes[session] = {
                k: {str(f): b for f, b in v.items()} for k, v in found.items()
            }
        report["models"][name] = row
        (args.out / f"boxes-{name.replace(':', '-')}.json").write_text(
            json.dumps(boxes)
        )
        print(name, json.dumps(row), flush=True)
        del tracker
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    path = args.out / f"compare-{'-'.join(args.models).replace(':', '_')}.json"
    path.write_text(json.dumps(report, indent=1) + "\n")


if __name__ == "__main__":
    main()
