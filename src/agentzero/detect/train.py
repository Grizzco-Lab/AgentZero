"""Fine-tune D-FINE on the labeled frames, and measure it.

The recipe follows D-FINE's own fine-tuning settings scaled to tiny data:
AdamW (the backbone at a quarter of the learning rate, ``--backbone-lr``,
or frozen; weight decay 1e-4), a linear warm-up then a cosine decay,
gradients clipped at 0.1, float32 with TF32 matrix products (bfloat16
trained no better on a handful of frames, at the same speed, and rounds
box coordinates to 1/256 of the frame), D-FINE's own loss
(:mod:`agentzero.detect.loss`; transformers' leaves the queries inference
reads untrained), and an exponential moving average of the weights (decay
ramping up to ``--ema``), which is what is evaluated and saved: with a few
dozen pictures an epoch is a handful of steps, and the EMA smooths the
noise of the augmented batches. Augmentation is in
:mod:`agentzero.detect.augment`; unreviewed model boxes are painted out of
the training pictures (:class:`agentzero.detect.data.DetectionDataset`).

The held-out frames (whole sessions, :func:`agentzero.detect.data.split_frames`)
are evaluated every ``--eval-every`` epochs; the best epoch by mAP50 is
saved as ``<out>/best`` (transformers format, loadable with
``from_pretrained``), the last as ``<out>/last``, with ``train.json`` (the
arguments, the split, the classes and the best numbers with AP50 per
class), ``args.json`` (``steps``) and ``metrics.jsonl`` (``train`` rows per
epoch, ``val`` rows per evaluation, as the studio's Pipeline reads them)
next to them. ``--all`` holds nothing out, for the model to use once
held-out runs have chosen the recipe and the number of epochs: its last
epoch is ``best``.

The process lowers its own priority (``nice`` 10) so the studio's capture
and encoders come first, and refuses to start while a session is being
recorded.
"""

import argparse
import copy
import dataclasses
import json
import math
import os
import random
import sys
import time
from dataclasses import asdict
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from agentzero.detect import data
from agentzero.detect.augment import train_transform
from agentzero.detect.metrics import ClassResult, evaluate, summary, table
from agentzero.detect.model import MODEL, SIZE, load_model, postprocess, use_tf32

WORKERS = 4
"""Data loader workers: one heavy job at a time on this machine."""

NICE = 10
"""Priority the training and evaluation processes lower themselves to."""


def add_data_arguments(parser: argparse.ArgumentParser) -> None:
    """The folders every command reads."""
    parser.add_argument("--annotations", type=Path, default=data.ANNOTATIONS)
    parser.add_argument("--dataset", type=Path, default=data.DATASET)
    parser.add_argument("--cache", type=Path, default=data.CACHE)
    parser.add_argument(
        "--val-sessions",
        nargs="*",
        default=None,
        help="sessions held out whole (default: see split_frames)",
    )
    parser.add_argument(
        "--pseudo",
        type=Path,
        nargs="+",
        help="folders of pseudo-boxes (pseudo.jsonl and its pictures) to add",
    )
    parser.add_argument(
        "--verified",
        type=Path,
        help="a folder of boxes a person checked (verified.jsonl), held out",
    )


def be_nice() -> None:
    """Lower the process priority; only ever downwards (where there is
    ``nice``: not on the win11 VM, whose GPU is not the studio's)."""
    try:
        if os.nice(0) < NICE:
            os.nice(NICE - os.nice(0))
    except OSError, AttributeError:
        pass


def refuse_while_recording(dataset: Path, force: bool) -> None:
    """Exit when the studio is recording, unless forced."""
    session = data.recording_in_progress(dataset)
    if session and not force:
        sys.exit(
            f"session {session} is being recorded; the GPU is the studio's (--force to ignore)"
        )


def prepare_frames(
    args,
) -> tuple[list[str], list[data.LabeledFrame], list[data.LabeledFrame], str]:
    """Classes, training and held-out frames (cached) and the split mode;
    with ``--pseudo``, each folder's pseudo-boxes' frames join both, split by
    their manifest (:func:`agentzero.detect.data.pseudo_frames`)."""
    classes = data.read_classes(args.annotations)
    frames = data.labeled_frames(args.annotations)
    if not frames:
        sys.exit(f"no labeled frames under {args.annotations}")
    decoded = data.build_cache(
        frames, args.dataset, args.cache, log=lambda m: print(m, file=sys.stderr)
    )
    if decoded:
        print(f"cached {decoded} new frame(s) in {args.cache}", file=sys.stderr)
    held_out = [] if getattr(args, "all", False) else args.val_sessions
    train, val, mode = data.split_frames(frames, held_out)
    for folder in getattr(args, "pseudo", None) or []:
        pseudo_train, pseudo_val = data.pseudo_frames(folder)
        train = train + pseudo_train
        val = val + ([] if getattr(args, "all", False) else pseudo_val)
        mode += f"+{folder.name}"
    if getattr(args, "verified", None):
        val = val + data.verified_frames(args.verified)
        mode += "+verified"
    return classes, train, val, mode


def subset_of(frame: data.LabeledFrame) -> str:
    """The held-out set a frame scores in: ``user`` (a person's boxes),
    ``verified`` (boxes a person checked, :mod:`agentzero.detect.verified`),
    ``sessions`` or ``videos`` (pseudo-boxes on the player's held-out
    sessions or Azu's held-out videos: nobody checked them, so they guide,
    never score, the gate)."""
    if frame.origin in ("user", "verified"):
        return frame.origin
    return "sessions" if frame.session.startswith("session:") else "videos"


@torch.no_grad()
def run_eval(
    model,
    loader: DataLoader,
    classes: list[str],
    device: str,
    min_score: float = 0.01,
    subsets: list[str] | None = None,
) -> list[ClassResult] | tuple[list[ClassResult], dict[str, list[ClassResult]]]:
    """AP per class of ``model`` over ``loader``'s frames, their unreviewed
    model boxes and ignore regions ignored; with ``subsets`` (each frame's,
    in the loader's order), also per subset."""
    detections, truths, ignores = detect_all(model, loader, classes, device, min_score)
    results = evaluate(detections, truths, classes, ignores)
    if subsets is None:
        return results
    parts = {}
    for name in sorted(set(subsets)):
        keep = [i for i, s in enumerate(subsets) if s == name]
        parts[name] = evaluate(
            [detections[i] for i in keep],
            [truths[i] for i in keep],
            classes,
            [ignores[i] for i in keep],
        )
    return results, parts


@torch.no_grad()
def detect_all(
    model, loader: DataLoader, classes: list[str], device: str, min_score: float
) -> tuple[list, list, list]:
    """``model``'s detections over ``loader``'s frames with the frames'
    truths and ignored regions, as :func:`agentzero.detect.metrics.evaluate`
    takes them."""
    model.eval()
    index = {name: i for i, name in enumerate(classes)}
    detections, truths, ignores = [], [], []
    for images, targets, metas in loader:
        ignores.extend(meta["ignore"] for meta in metas)
        outputs = model(pixel_values=images.to(device))
        found = postprocess(outputs.logits, outputs.pred_boxes, classes, min_score)
        for boxes, target in zip(found, targets, strict=True):
            detections.append(
                [
                    (
                        index[b["class"]],
                        b["score"],
                        [b["x"], b["y"], b["x"] + b["w"], b["y"] + b["h"]],
                    )
                    for b in boxes
                ]
            )
            cxcywh = target["boxes"]
            xyxy = torch.cat(
                [cxcywh[:, :2] - cxcywh[:, 2:] / 2, cxcywh[:, :2] + cxcywh[:, 2:] / 2],
                dim=1,
            )
            truths.append(
                [
                    (int(k), box)
                    for k, box in zip(
                        target["class_labels"].tolist(), xyxy.tolist(), strict=True
                    )
                ]
            )
    return detections, truths, ignores


def make_loader(
    dataset: data.DetectionDataset, batch_size: int, shuffle: bool, workers: int
) -> DataLoader:
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=workers,
        collate_fn=data.collate,
        persistent_workers=workers > 0,
        pin_memory=True,
    )


def none_for_nan(value: float) -> float | None:
    return None if math.isnan(value) else value


def ema_update(ema: torch.nn.Module, model: torch.nn.Module, decay: float) -> None:
    """Move the EMA weights towards the model's."""
    with torch.no_grad():
        for e, p in zip(
            ema.state_dict().values(), model.state_dict().values(), strict=True
        ):
            if e.dtype.is_floating_point:
                e.mul_(decay).add_(p.detach(), alpha=1 - decay)
            else:
                e.copy_(p)


def train(args) -> None:
    be_nice()
    refuse_while_recording(args.dataset, args.force)
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    classes, train_frames, val_frames, mode = prepare_frames(args)
    print(
        f"{len(train_frames)} training and {len(val_frames)} held-out frame(s) ({mode} split), "
        f"{len(classes)} classes",
        file=sys.stderr,
    )
    device = "cuda" if torch.cuda.is_available() else "cpu"
    use_tf32()
    if args.no_ignore:
        train_frames = [dataclasses.replace(f, ignore=[]) for f in train_frames]
    train_set = data.DetectionDataset(
        train_frames,
        classes,
        args.cache,
        args.size,
        train_transform(),
        mosaic=args.mosaic,
        paint=True,
        degrade=args.degrade,
    )
    val_set = data.DetectionDataset(val_frames, classes, args.cache, args.size)
    val_subsets = [subset_of(f) for f in val_frames]
    train_loader = make_loader(train_set, args.batch_size, True, args.workers)
    val_loader = (
        make_loader(val_set, args.batch_size, False, args.workers)
        if val_frames
        else None
    )

    model = load_model(args.model, classes).to(device).train()
    ema = copy.deepcopy(model).eval()
    for p in ema.parameters():
        p.requires_grad_(False)
    backbone = [
        p for n, p in model.named_parameters() if ".backbone." in n and p.requires_grad
    ]
    rest = [
        p
        for n, p in model.named_parameters()
        if ".backbone." not in n and p.requires_grad
    ]
    groups = [{"params": rest, "lr": args.lr}]
    if args.backbone_lr > 0:
        groups.append({"params": backbone, "lr": args.lr * args.backbone_lr})
    else:
        for p in backbone:
            p.requires_grad_(False)
    optimizer = torch.optim.AdamW(groups, weight_decay=1e-4)
    total_steps = args.epochs * data.batches_per_epoch(
        len(train_frames), args.batch_size
    )
    warmup = min(args.warmup, total_steps // 4)

    def schedule(step: int) -> float:
        if step < warmup:
            return (step + 1) / warmup
        progress = (step - warmup) / max(1, total_steps - warmup)
        return 0.05 + 0.95 * 0.5 * (1 + math.cos(math.pi * progress))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, schedule)

    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    metrics_path = out / "metrics.jsonl"
    metrics_path.write_text("")
    arguments = {
        k: (
            str(v)
            if isinstance(v, Path)
            else [str(x) for x in v]
            if isinstance(v, list) and any(isinstance(x, Path) for x in v)
            else v
        )
        for k, v in vars(args).items()
        if k != "func"
    }
    (out / "args.json").write_text(
        json.dumps(arguments | {"steps": total_steps}, indent=2) + "\n"
    )
    info = {
        "args": arguments,
        "model": args.model,
        "classes": classes,
        "split": {
            "mode": mode,
            "train": len(train_frames),
            "val": len(val_frames),
            "val_frames": [list(f.key) for f in val_frames],
            "val_subsets": {name: val_subsets.count(name) for name in set(val_subsets)},
        },
        "best": None,
    }
    step, started = 0, time.perf_counter()
    best_score = -math.inf
    for epoch in range(1, args.epochs + 1):
        model.train()
        losses = []
        epoch_started = time.perf_counter()
        for images, targets, _ in train_loader:
            labels = [{k: v.to(device) for k, v in t.items()} for t in targets]
            outputs = model(
                pixel_values=images.to(device, non_blocking=True), labels=labels
            )
            loss = outputs.loss
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 0.1)
            optimizer.step()
            scheduler.step()
            step += 1
            ema_update(ema, model, min(args.ema, (1 + step) / (10 + step)))
            losses.append(loss.item())
        mean_loss = sum(losses) / len(losses)
        elapsed = time.perf_counter() - started
        lr = scheduler.get_last_lr()[0]
        print(
            f"epoch {epoch}/{args.epochs} step {step}/{total_steps} loss {mean_loss:.3f} "
            f"lr {lr:.2e} {elapsed:.0f}s",
            file=sys.stderr,
        )
        row = {
            "step": step,
            "split": "train",
            "epoch": epoch,
            "loss_total": mean_loss,
            "lr": lr,
            "s_per_step": (time.perf_counter() - epoch_started) / len(losses),
        }
        with metrics_path.open("a") as file:
            file.write(json.dumps(row) + "\n")
        last = epoch == args.epochs
        if val_loader is not None and (epoch % args.eval_every == 0 or last):
            results, parts = run_eval(
                ema, val_loader, classes, device, subsets=val_subsets
            )
            # A class without held-out boxes has no AP, and held-out frames
            # without any no mean: NaN, which strict JSON readers (the
            # Pipeline's, the studio's of /health) refuse, so null or left out
            means = {
                k: None if math.isnan(v) else v for k, v in summary(results).items()
            }
            record = {
                "step": step,
                "split": "val",
                "epoch": epoch,
                "loss": mean_loss,
                **means,
                "per_class": {r.name: asdict(r) for r in results if r.truths},
                "subsets": {
                    name: {
                        "frames": val_subsets.count(name),
                        "map50": none_for_nan(summary(part)["map50"]),
                        "ap50": {r.name: round(r.ap50, 4) for r in part if r.truths},
                        "recall_p80": {
                            r.name: round(r.recall_p80, 4) for r in part if r.truths
                        },
                        "truths": {r.name: r.truths for r in part if r.truths},
                    }
                    for name, part in parts.items()
                },
            }
            with metrics_path.open("a") as file:
                file.write(json.dumps(record) + "\n")
            print(table(results), file=sys.stderr)
            for name, part in parts.items():
                print(f"held out, {name}:\n{table(part)}", file=sys.stderr)
            # mAP50, or the loss when no held-out frame holds a box
            score = means["map50"] if means["map50"] is not None else -mean_loss
            if score > best_score:
                best_score = score
                info["best"] = {
                    "epoch": epoch,
                    "step": step,
                    "loss": mean_loss,
                    **means,
                    "ap50": {r.name: round(r.ap50, 4) for r in results if r.truths},
                    "subsets": record["subsets"],
                }
                ema.save_pretrained(out / "best")
                shown = "-" if means["map50"] is None else f"{means['map50']:.3f}"
                print(f"saved {out / 'best'} (mAP50 {shown})", file=sys.stderr)
        elif last:
            info["best"] = {"epoch": epoch, "step": step, "loss": mean_loss}
            ema.save_pretrained(out / "best")
    ema.save_pretrained(out / "last")
    info["seconds"] = round(time.perf_counter() - started)
    (out / "train.json").write_text(json.dumps(info, indent=2) + "\n")
    best = info["best"]
    found = (
        f"best mAP50 {best['map50']:.3f} at epoch {best['epoch']}"
        if best.get("map50") is not None
        else f"no held-out boxes; best epoch {best['epoch']}"
    )
    print(f"done; {found}, {info['seconds']} s", file=sys.stderr)


def evaluate_checkpoint(args) -> None:
    be_nice()
    refuse_while_recording(args.dataset, args.force)
    classes, train_frames, val_frames, mode = prepare_frames(args)
    frames = {
        "val": val_frames,
        "train": train_frames,
        "all": train_frames + val_frames,
    }[args.split]
    if not frames:
        sys.exit(f"no {args.split} frames ({mode} split)")
    device = "cuda" if torch.cuda.is_available() and not args.cpu else "cpu"
    model = load_model(args.checkpoint).to(device)
    model_classes = [
        model.config.id2label[i] for i in range(len(model.config.id2label))
    ]
    if model_classes != classes:
        print(
            "the checkpoint's classes differ from classes.json; using the checkpoint's",
            file=sys.stderr,
        )
        classes = model_classes
    use_tf32()
    loader = make_loader(
        data.DetectionDataset(frames, classes, args.cache, args.size),
        args.batch_size,
        False,
        args.workers,
    )
    results, parts = run_eval(
        model, loader, classes, device, args.min_score, [subset_of(f) for f in frames]
    )
    print(f"{len(frames)} {args.split} frame(s), {mode} split, {args.checkpoint}")
    print(table(results))
    if len(parts) > 1:
        for name, part in parts.items():
            print(f"\n{name}:\n{table(part)}")


def add_train_arguments(parser: argparse.ArgumentParser) -> None:
    add_data_arguments(parser)
    parser.add_argument("--out", type=Path, default=Path("runs/detect"))
    parser.add_argument("--model", default=MODEL, help="checkpoint to start from")
    parser.add_argument("--epochs", type=int, default=60)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument(
        "--backbone-lr",
        type=float,
        default=0.25,
        help="the backbone's learning rate as a share of --lr (0: frozen)",
    )
    parser.add_argument("--warmup", type=int, default=50, help="warm-up steps")
    parser.add_argument(
        "--ema", type=float, default=0.999, help="EMA decay at full speed"
    )
    parser.add_argument("--size", type=int, default=SIZE)
    parser.add_argument("--mosaic", type=float, default=0.5, help="chance of a mosaic")
    parser.add_argument(
        "--degrade",
        type=float,
        default=0.0,
        help="chance of reading a frame at a lower resolution",
    )
    parser.add_argument(
        "--eval-every", type=int, default=5, help="epochs between evaluations"
    )
    parser.add_argument("--workers", type=int, default=WORKERS)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--all",
        action="store_true",
        help="hold nothing out: train on every labeled frame",
    )
    parser.add_argument(
        "--no-ignore",
        action="store_true",
        help="train without the pseudo-boxes' ignore regions (their evaluation keeps them)",
    )
    parser.add_argument("--force", action="store_true", help="run even while recording")
    parser.set_defaults(func=train)


def add_eval_arguments(parser: argparse.ArgumentParser) -> None:
    add_data_arguments(parser)
    parser.add_argument("--checkpoint", type=Path, default=Path("runs/detect/best"))
    parser.add_argument("--split", choices=["val", "train", "all"], default="val")
    parser.add_argument("--min-score", type=float, default=0.01)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--size", type=int, default=SIZE)
    parser.add_argument("--workers", type=int, default=WORKERS)
    parser.add_argument("--cpu", action="store_true")
    parser.add_argument("--force", action="store_true", help="run even while recording")
    parser.set_defaults(func=evaluate_checkpoint)
