"""``agentzero-detect``: the detector's commands.

- ``status``: labeled frames and boxes per class, progress towards
  :data:`~agentzero.detect.data.TARGET_FRAMES`, the priority classes and
  the split the trainer would use;
- ``train``: fine-tune (see :mod:`agentzero.detect.train`);
- ``eval``: AP per class of a checkpoint on the held-out frames;
- ``predict VIDEO``: run a checkpoint on a stretch of a video and write the
  boxes in the shared label format as prelabels (``by: model`` with a
  score). They go to ``out/detect/<session>/<stem>.objects.jsonl`` unless
  ``--out`` says otherwise, merged by the studio's rule: frames a person
  has labeled are never touched, so ``--out`` may point straight at the
  annotations file.
"""

import argparse
import sys
from pathlib import Path

from agentzero.detect import data
from agentzero.detect.train import (
    add_eval_arguments,
    add_train_arguments,
    be_nice,
    refuse_while_recording,
)


def status(args) -> None:
    classes = data.read_classes(args.annotations)
    frames = data.labeled_frames(args.annotations)
    boxes, with_class = data.count_boxes(frames)
    total = len(frames)
    share = 100 * total / data.TARGET_FRAMES
    print(
        f"Labeled frames: {total} of {data.TARGET_FRAMES} ({share:.0f}%), {sum(boxes.values())} boxes"
    )
    negatives = sum(1 for f in frames if not f.boxes)
    pending = [f for f in frames if f.pending]
    if negatives:
        print(f"  {negatives} without objects (negatives)")
    if pending:
        print(
            f"  {len(pending)} frame(s) still carry {sum(f.pending for f in pending)} model box(es) "
            "not accepted or removed; until reviewed, training paints them out and "
            "evaluation ignores detections on them"
        )
    segments: dict[tuple[str, str], list[data.LabeledFrame]] = {}
    for frame in frames:
        segments.setdefault((frame.session, frame.stem), []).append(frame)
    for (session, stem), group in sorted(segments.items()):
        first, last = min(f.frame for f in group), max(f.frame for f in group)
        print(
            f"  {session}/{stem}: {len(group)} frame(s), {sum(len(f.boxes) for f in group)} boxes, frames {first}-{last}"
        )
    print()
    print(f"{'class':<18}{'boxes':>6}{'frames':>8}")
    for name in classes:
        mark = " priority" if name in data.PRIORITY and boxes[name] < 20 else ""
        print(f"{name:<18}{boxes[name]:>6}{with_class[name]:>8}{mark}")
    unknown = set(boxes) - set(classes)
    if unknown:
        print(f"  not in classes.json (ignored): {', '.join(sorted(unknown))}")
    print()
    print("Priority classes (named most by reviewers):")
    for name in data.PRIORITY:
        count = boxes[name]
        state = "none yet" if count == 0 else ("few" if count < 20 else "ok")
        print(f"  {name:<14}{count:>5} boxes  {state}")
    print()
    if frames:
        train, val, mode = data.split_frames(frames, args.val_sessions)
        why = (
            ""
            if mode == "session"
            else " (one labeled session: the last fifth of each segment's labeled frames)"
        )
        print(
            f"Split: {mode}{why}: {len(train)} training, {len(val)} held-out frame(s)"
        )
    if total < data.TARGET_FRAMES:
        print(
            f"{data.TARGET_FRAMES - total} more frame(s) to the target; spread them over sessions, stages and waves"
        )


def predict(args) -> None:
    from agentzero.detect.model import Detector

    be_nice()
    refuse_while_recording(args.dataset, args.force)
    video = args.video.resolve()
    if not video.is_file():
        sys.exit(f"no video {video}")
    out = (
        args.out
        or Path("out/detect") / video.parent.name / f"{video.stem}{data.OBJECTS_EXT}"
    )
    detector = Detector(args.checkpoint)
    predicted = []
    for message in detector.detect_video(
        video,
        args.start,
        args.count,
        args.step,
        args.min_score,
        "cpu" if args.cpu else "auto",
    ):
        if message["type"] == "start":
            print(
                f"{args.checkpoint} on {message['device']} ({message['reason']})",
                file=sys.stderr,
            )
        elif message["type"] == "frame":
            predicted.append(
                {
                    "frame": message["frame"],
                    "boxes": message["boxes"],
                    "ms": message["ms"],
                }
            )
        else:
            print(
                f"{message['frames']} frame(s), {message['ms_per_frame']} ms per frame",
                file=sys.stderr,
            )
    existing = data.read_objects(out)
    stats = data.merge_model_boxes(existing, predicted)
    data.write_objects(out, existing)
    found = sum(len(p["boxes"]) for p in predicted)
    print(
        f"{out}: {found} box(es) on {len(predicted)} frame(s); {stats['added']} added, {stats['replaced']} replaced, {stats['kept']} kept (labeled by a person)"
    )


def main() -> None:
    """Command line entry point."""
    parser = argparse.ArgumentParser(
        prog="agentzero-detect", description=__doc__.split("\n\n")[0]
    )
    commands = parser.add_subparsers(dest="command", required=True)

    p = commands.add_parser("status", help="labeled frames and boxes per class")
    p.add_argument("--annotations", type=Path, default=data.ANNOTATIONS)
    p.add_argument("--val-sessions", nargs="*", default=None)
    p.set_defaults(func=status)

    add_train_arguments(commands.add_parser("train", help="fine-tune the detector"))
    add_eval_arguments(
        commands.add_parser("eval", help="AP per class on held-out frames")
    )

    p = commands.add_parser("predict", help="prelabel a stretch of a video")
    p.add_argument("video", type=Path)
    p.add_argument("--checkpoint", type=Path, default=Path("runs/detect/best"))
    p.add_argument("--start", type=int, default=0, help="first frame")
    p.add_argument("--count", type=int, default=100, help="frames to process")
    p.add_argument(
        "--step", type=int, default=1, help="frames between processed frames"
    )
    p.add_argument("--min-score", type=float, default=0.3)
    p.add_argument("--out", type=Path, default=None, help="objects file to merge into")
    p.add_argument("--dataset", type=Path, default=data.DATASET)
    p.add_argument("--cpu", action="store_true")
    p.add_argument("--force", action="store_true", help="run even while recording")
    p.set_defaults(func=predict)

    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
