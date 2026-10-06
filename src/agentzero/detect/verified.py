"""Boxes a person checked: the held-out truth gate 1 is scored on
(``src/agentone/perception.md``: "G1 is scored on human-verified boxes
only").

**From the check page** (:mod:`agentzero.detect.check`, its
``perception-check.json``). Each of its frames showed a detector's boxes at
a score of 0.4 or more; the player ticked the wrong ones and noted what the
detector missed. A box not ticked is a box of its class there; a ticked one
is nothing (or another class, where the note says so: :data:`NOTES`); a
class the note says was missed is ``unlabeled`` on that frame (its
detections there are not counted against a detector, its misses not
either). The frames are the pseudo-boxes' held-out pictures, and frames of
the test video grabbed again at their times.

``<out>/verified.jsonl``: per frame ``{"entry", "frame", "source", "set",
"split": "val", "picture", "size", "boxes", "unlabeled"}`` (boxes ``by:
user-check``), the pictures under ``<out>/frames/``, and the check's file
beside them for provenance.

Usage::

    uv run python -m agentzero.detect.verified --check ~/Downloads/perception-check.json
"""

import argparse
import json
import shutil
from pathlib import Path

from PIL import Image

from agentzero.detect import pseudo
from agentzero.detect.check import CORPUS, TEST_VIDEO, grab

OUT = pseudo.OUT.parent / "verified"

NOTES = {
    "det-a-seed0": {
        10: {"unlabeled": ["drizzler"]},
        12: {"unlabeled": ["golden_egg"]},
        22: {"unlabeled": ["golden_egg"]},
        24: {"unlabeled": ["golden_egg"]},
        25: {"unlabeled": ["golden_egg"]},
        26: {"unlabeled": ["player"]},
        27: {"unlabeled": ["mudmouth"]},
        28: {"unlabeled": ["golden_egg"]},
        29: {"unlabeled": ["golden_egg"]},
        30: {"unlabeled": ["scrapper"], "relabel": {6: "drizzler"}},
    }
}
"""The player's notes on the check page, read by hand, by the page's run
and frame number (1 = the first): the classes a frame's note says were
missed ("missed a drizzler", "a whole bunch of golden eggs", "the other
player", "mudmouth", "missed one scrapper") and boxes the note gives
another class ("6 is drizzler": box 6, ticked wrong as a Scrapper, is a
Drizzler)."""


def test_picture(out: Path, t: float) -> Path:
    """The test video's frame at ``t`` s, grabbed once into ``out``."""
    path = out / "frames" / TEST_VIDEO / f"{t:09.2f}.jpg"
    if not path.is_file():
        jobs = [json.loads(line) for line in (CORPUS / "segments.jsonl").open()]
        job = next(j for j in jobs if Path(j["video"]).stem == TEST_VIDEO)
        video = CORPUS / job["video"]
        table = video.with_suffix(".wave_starts.json")
        region = (
            json.loads(table.read_text()).get("region") if table.is_file() else None
        )
        image = grab(video, t, region)
        if image is None:
            raise RuntimeError(f"no frame of {video} at {t} s")
        path.parent.mkdir(parents=True, exist_ok=True)
        image.save(path, "JPEG", quality=93)
    return path


def from_check(check: Path, out: Path, pseudo_dir: Path = pseudo.OUT) -> list[dict]:
    """The verified frames of a check page's saved file (see the module)."""
    saved = json.loads(check.read_text())
    notes = NOTES.get(saved["run"], {})
    frames = []
    for frame in saved["frames"]:
        note = notes.get(frame["id"] + 1, {})
        if frame["set"] == "test":
            source_path = test_picture(out, frame["t"])
            entry, number = f"{TEST_VIDEO}/t{frame['t']:.2f}", round(frame["t"] * 30)
        else:
            source_path = pseudo.picture_path(
                pseudo_dir, frame["entry"], frame["frame"]
            )
            entry, number = frame["entry"], frame["frame"]
            target = out / "frames" / entry / source_path.name
            if not target.is_file():
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(source_path, target)
            source_path = target
        boxes = []
        for i, box in enumerate(frame["boxes"], 1):
            cls = note.get("relabel", {}).get(i)
            if box["wrong"] and cls is None:
                continue
            boxes.append(
                {
                    "class": cls or box["class"],
                    "x": box["x"],
                    "y": box["y"],
                    "w": box["w"],
                    "h": box["h"],
                    "by": "user-check",
                }
            )
        with Image.open(source_path) as image:
            size = list(image.size)
        frames.append(
            {
                "entry": entry,
                "frame": number,
                "source": frame["source"],
                "set": frame["set"],
                "split": "val",
                "picture": source_path.relative_to(out).as_posix(),
                "size": size,
                "boxes": boxes,
                "unlabeled": note.get("unlabeled", []),
                "checked": f"{check.name} {saved['run']} #{frame['id'] + 1}",
            }
        )
    return frames


def main() -> None:
    """Command line entry point."""
    parser = argparse.ArgumentParser(description="Boxes a person checked.")
    parser.add_argument("--check", type=Path, nargs="+", required=True)
    parser.add_argument("--out", type=Path, default=OUT)
    args = parser.parse_args()
    frames = []
    for check in args.check:
        frames += from_check(check, args.out)
        kept = args.out / "checks" / check.name
        kept.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(check, kept)
    pseudo.write_manifest(frames, args.out / "verified.jsonl")
    boxes = sum(len(f["boxes"]) for f in frames)
    print(f"done; {len(frames)} frames, {boxes} boxes: {args.out / 'verified.jsonl'}")


if __name__ == "__main__":
    main()
