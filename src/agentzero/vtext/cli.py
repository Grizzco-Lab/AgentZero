"""``agentzero-vtext``: build-pairs, features, train and eval.

Everything lives under one work folder (``--work``, default
``runs/vtext``): ``pairs.jsonl``, ``features.pt`` and ``runs/<name>/
results.json``.

The GPU is shared with the desktop and the studio: ``features`` (the only
heavy step) lowers its priority like the IDM's training and refuses to
start while the studio is recording a session.
"""

import argparse
import json
import os
import sys
from pathlib import Path

import torch

from agentzero.idm.train import yield_to_desktop
from agentzero.vtext import evaluate, features, pairs, train

KNOWLEDGE = Path("/home/cjr/DropboxRemote/SalmonRun/Knowledge")
"""The studio's knowledge folder (``[cuttlefish] knowledge``)."""

DATASET = Path(
    os.environ.get("AGENTZERO_DATASET", "/home/cjr/DropboxRemote/SalmonRun/Dataset")
)
"""The recorded sessions, checked for a recording in progress."""

IDM_CHECKPOINT = Path("runs/v2/best.pt")


def recording_in_progress(dataset: Path) -> list[Path]:
    """Session folders whose ``session.json`` has no ``stopped_at_unix_ms``:
    the studio is still recording them."""
    found = []
    if not dataset.is_dir():
        return found
    for entry in sorted(dataset.iterdir()):
        meta = entry / "session.json"
        if not meta.is_file():
            continue
        try:
            with open(meta) as f:
                session = json.load(f)
        except OSError, ValueError:
            continue
        if "stopped_at_unix_ms" not in session:
            found.append(entry)
    return found


def build_pairs_command(args: argparse.Namespace) -> None:
    knowledge = args.knowledge or args.corpus.parent.parent
    found = pairs.build_pairs(args.corpus, knowledge, args.seed)
    pairs.write_pairs(args.pairs, found)
    print(pairs.summary(found))
    print(args.pairs)


def features_command(args: argparse.Namespace) -> None:
    if not args.no_recording_check and (busy := recording_in_progress(args.dataset)):
        sys.exit(f"the studio is recording {busy[0].name}; not starting a GPU job")
    yield_to_desktop()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    found = pairs.read_pairs(args.pairs)
    store = features.compute_features(
        found,
        args.features,
        None if args.no_idm else args.idm,
        args.workers,
        args.refresh,
        device,
    )
    for side in ("video", "text"):
        counts = {k: len(v) for k, v in store[side].items()}
        print(f"{side}: {counts}")
    print(args.features)


def parse_kinds(text: str) -> list[str]:
    kinds = [k.strip() for k in text.split(",") if k.strip()]
    unknown = set(kinds) - set(features.VIDEO_KINDS)
    if unknown:
        raise SystemExit(f"unknown video features {sorted(unknown)}")
    return kinds


def train_command(args: argparse.Namespace) -> None:
    kinds = parse_kinds(args.video)
    name = args.name or f"{'+'.join(kinds)}-{args.text}-{args.pool}"
    data = train.load_data(args.pairs, args.features, kinds, args.text)
    print(
        f"{name}: {len(data.pairs)} pairs on {len(data.videos())} videos, "
        f"{len(data.negatives)} hard negatives",
        file=sys.stderr,
    )
    seeds = list(range(args.seeds))
    results = train.cross_validate(
        data,
        args.pool,
        args.embed,
        args.folds,
        seeds,
        args.epochs,
        args.lr,
        args.weight_decay,
        args.patience,
        dropout=args.dropout,
    )
    results["name"] = name
    results["video"] = kinds
    results["text"] = args.text
    results["pool"] = args.pool
    if args.fractions:
        results["curve"] = []
        for fraction in args.fractions:
            point = train.cross_validate(
                data,
                args.pool,
                args.embed,
                args.folds,
                seeds,
                args.epochs,
                args.lr,
                args.weight_decay,
                args.patience,
                fraction=fraction,
                dropout=args.dropout,
            )
            results["curve"].append(point)
            print(
                f"fraction {fraction}: ~{point['train_pairs']} training pairs, "
                f"comment→clip R@1 {point['mean']['t2v_r1']:.2f} ± "
                f"{point['std']['t2v_r1']:.2f}, median rank "
                f"{point['mean']['t2v_median']:.1f}",
                file=sys.stderr,
            )
    out = args.work / "runs" / name / "results.json"
    train.save_results(out, results)
    print(evaluate.table([(name, results)]))
    print(out)


def eval_command(args: argparse.Namespace) -> None:
    rows = []
    if args.zero_shot:
        for name, results in evaluate.zero_shot(args.pairs, args.features).items():
            results["name"] = f"zero-shot {name}"
            train.save_results(
                args.work / "runs" / f"zero-shot-{name}" / "results.json", results
            )
            rows.append((results["name"], results))
    for run in args.runs:
        path = Path(run)
        if path.is_dir():
            path = path / "results.json"
        elif not path.is_file():
            path = args.work / "runs" / run / "results.json"
        results = train.load_results(path)
        rows.append((results.get("name", run), results))
    text = evaluate.table(rows)
    print(text)
    if args.markdown:
        args.markdown.write_text(text + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Video-text contrastive experiment on the VOD-review corpus."
    )
    parser.add_argument("--work", type=Path, default=Path("runs/vtext"))
    parser.add_argument("--pairs", type=Path, help="default <work>/pairs.jsonl")
    parser.add_argument("--features", type=Path, help="default <work>/features.pt")
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("build-pairs", help="pairs from the corpus file")
    p.add_argument("--corpus", type=Path, default=KNOWLEDGE / "corpus/vod-review.jsonl")
    p.add_argument(
        "--knowledge", type=Path, help="default: the corpus's folder's parent"
    )
    p.add_argument("--seed", type=int, default=0, help="for the hard negatives")
    p.set_defaults(run=build_pairs_command)

    p = sub.add_parser("features", help="frozen features for every clip and comment")
    p.add_argument("--idm", type=Path, default=IDM_CHECKPOINT)
    p.add_argument("--no-idm", action="store_true", help="skip the IDM features")
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--refresh", action="store_true", help="recompute everything")
    p.add_argument("--dataset", type=Path, default=DATASET)
    p.add_argument("--no-recording-check", action="store_true")
    p.set_defaults(run=features_command)

    p = sub.add_parser("train", help="cross-validated projection heads")
    p.add_argument("--video", default="siglip", help="comma-separated: siglip,hud,idm")
    p.add_argument("--text", default="e5", choices=features.TEXT_KINDS)
    p.add_argument("--pool", default="mean", choices=("mean", "attention"))
    p.add_argument("--embed", type=int, default=64)
    p.add_argument("--dropout", type=float)
    p.add_argument("--folds", type=int, default=train.FOLDS)
    p.add_argument("--seeds", type=int, default=train.SEEDS)
    p.add_argument("--epochs", type=int, default=train.EPOCHS)
    p.add_argument("--lr", type=float, default=train.LR)
    p.add_argument("--weight-decay", type=float, default=train.WEIGHT_DECAY)
    p.add_argument("--patience", type=int, default=train.PATIENCE)
    p.add_argument(
        "--fractions",
        type=float,
        nargs="*",
        help="also train on these shares of the training pairs (learning curve)",
    )
    p.add_argument("--name", help="default <video>-<text>-<pool>")
    p.set_defaults(run=train_command)

    p = sub.add_parser("eval", help="the results table; --zero-shot adds SigLIP's own")
    p.add_argument(
        "runs", nargs="*", help="run names under <work>/runs or results files"
    )
    p.add_argument("--zero-shot", action="store_true")
    p.add_argument("--markdown", type=Path, help="also write the table here")
    p.set_defaults(run=eval_command)

    args = parser.parse_args()
    args.pairs = args.pairs or args.work / "pairs.jsonl"
    args.features = args.features or args.work / "features.pt"
    args.run(args)


if __name__ == "__main__":
    main()
