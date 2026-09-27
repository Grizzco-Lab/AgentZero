"""Fine-tune D-FINE on the labeled frames, and measure it.

The recipe follows D-FINE's own fine-tuning settings scaled to tiny data:
AdamW (backbone at a quarter of the learning rate, weight decay 1e-4),
a linear warm-up then a cosine decay, gradients clipped at 0.1, bf16
autocast, and an exponential moving average of the weights (decay ramping
up to ``--ema``), which is what is evaluated and saved: with a few dozen
pictures an epoch is a handful of steps, and the EMA smooths the noise of
the augmented batches. Augmentation is in :mod:`agentzero.detect.augment`.

The held-out frames are evaluated every ``--eval-every`` epochs; the best
epoch by mAP50 is saved as ``<out>/best`` (transformers format, loadable
with ``from_pretrained``), the last as ``<out>/last``, with ``train.json``
(the arguments, the split, the classes and the best numbers) and
``metrics.jsonl`` (one line per evaluation) next to them.

The process lowers its own priority (``nice`` 10) so the studio's capture
and encoders come first, and refuses to start while a session is being
recorded.
"""

import argparse
import copy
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
from agentzero.detect.model import MODEL, SIZE, load_model, postprocess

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


def be_nice() -> None:
    """Lower the process priority; only ever downwards."""
    try:
        if os.nice(0) < NICE:
            os.nice(NICE - os.nice(0))
    except OSError:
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
    """Classes, training and held-out frames (cached) and the split mode."""
    classes = data.read_classes(args.annotations)
    frames = data.labeled_frames(args.annotations)
    if not frames:
        sys.exit(f"no labeled frames under {args.annotations}")
    decoded = data.build_cache(
        frames, args.dataset, args.cache, log=lambda m: print(m, file=sys.stderr)
    )
    if decoded:
        print(f"cached {decoded} new frame(s) in {args.cache}", file=sys.stderr)
    train, val, mode = data.split_frames(frames, args.val_sessions)
    return classes, train, val, mode


@torch.no_grad()
def run_eval(
    model, loader: DataLoader, classes: list[str], device: str, min_score: float = 0.01
) -> list[ClassResult]:
    """AP per class of ``model`` over ``loader``'s frames."""
    model.eval()
    index = {name: i for i, name in enumerate(classes)}
    detections, truths = [], []
    for images, targets, _ in loader:
        with torch.autocast(
            device.split(":")[0], dtype=torch.bfloat16, enabled=device != "cpu"
        ):
            outputs = model(pixel_values=images.to(device))
        found = postprocess(
            outputs.logits.float(), outputs.pred_boxes.float(), classes, min_score
        )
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
    return evaluate(detections, truths, classes)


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
    train_set = data.DetectionDataset(
        train_frames,
        classes,
        args.cache,
        args.size,
        train_transform(),
        mosaic=args.mosaic,
    )
    val_set = data.DetectionDataset(val_frames, classes, args.cache, args.size)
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
    optimizer = torch.optim.AdamW(
        [{"params": backbone, "lr": args.lr * 0.25}, {"params": rest, "lr": args.lr}],
        weight_decay=1e-4,
    )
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
    info = {
        "args": {
            k: str(v) if isinstance(v, Path) else v
            for k, v in vars(args).items()
            if k != "func"
        },
        "model": args.model,
        "classes": classes,
        "split": {
            "mode": mode,
            "train": len(train_frames),
            "val": len(val_frames),
            "val_frames": [list(f.key) for f in val_frames],
        },
        "best": None,
    }
    step, started = 0, time.perf_counter()
    best_map50 = -1.0
    for epoch in range(1, args.epochs + 1):
        model.train()
        losses = []
        for images, targets, _ in train_loader:
            labels = [{k: v.to(device) for k, v in t.items()} for t in targets]
            with torch.autocast(device, dtype=torch.bfloat16, enabled=device == "cuda"):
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
        print(
            f"epoch {epoch}/{args.epochs} step {step} loss {mean_loss:.3f} "
            f"lr {scheduler.get_last_lr()[-1]:.2e} {elapsed:.0f}s",
            file=sys.stderr,
        )
        last = epoch == args.epochs
        if val_loader is not None and (epoch % args.eval_every == 0 or last):
            results = run_eval(ema, val_loader, classes, device)
            means = summary(results)
            record = {
                "epoch": epoch,
                "step": step,
                "loss": mean_loss,
                **means,
                "per_class": {r.name: asdict(r) for r in results},
            }
            with metrics_path.open("a") as file:
                file.write(json.dumps(record) + "\n")
            print(table(results), file=sys.stderr)
            score = means["map50"] if not math.isnan(means["map50"]) else -mean_loss
            if score > best_map50:
                best_map50 = score
                info["best"] = {
                    "epoch": epoch,
                    "step": step,
                    "loss": mean_loss,
                    **means,
                }
                ema.save_pretrained(out / "best")
                print(
                    f"saved {out / 'best'} (mAP50 {means['map50']:.3f})",
                    file=sys.stderr,
                )
        elif last:
            info["best"] = {"epoch": epoch, "step": step, "loss": mean_loss}
            ema.save_pretrained(out / "best")
    ema.save_pretrained(out / "last")
    info["seconds"] = round(time.perf_counter() - started)
    (out / "train.json").write_text(json.dumps(info, indent=2) + "\n")
    print(f"done in {info['seconds']} s; best {info['best']}", file=sys.stderr)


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
    loader = make_loader(
        data.DetectionDataset(frames, classes, args.cache, args.size),
        args.batch_size,
        False,
        args.workers,
    )
    results = run_eval(model, loader, classes, device, args.min_score)
    print(f"{len(frames)} {args.split} frame(s), {mode} split, {args.checkpoint}")
    print(table(results))


def add_train_arguments(parser: argparse.ArgumentParser) -> None:
    add_data_arguments(parser)
    parser.add_argument("--out", type=Path, default=Path("runs/detect"))
    parser.add_argument("--model", default=MODEL, help="checkpoint to start from")
    parser.add_argument("--epochs", type=int, default=60)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--warmup", type=int, default=50, help="warm-up steps")
    parser.add_argument(
        "--ema", type=float, default=0.999, help="EMA decay at full speed"
    )
    parser.add_argument("--size", type=int, default=SIZE)
    parser.add_argument("--mosaic", type=float, default=0.5, help="chance of a mosaic")
    parser.add_argument(
        "--eval-every", type=int, default=5, help="epochs between evaluations"
    )
    parser.add_argument("--workers", type=int, default=WORKERS)
    parser.add_argument("--seed", type=int, default=0)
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
