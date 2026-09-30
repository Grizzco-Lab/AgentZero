"""Scores of v2 (:mod:`agentzero.policy.future`) on the player's held-out
jobs, as live, next to v1, the IDM with the true future (the oracle), and
how well the predictor foresees the features.

Every row is scored as ``agentzero-policy-eval --live --tune-latch`` scores
a policy (:func:`agentzero.policy.evaluate.score`: the same targets, the
references, the latch tuned on these jobs and ``latch_cv``), from the IDM's
cached features (:class:`~agentzero.policy.future_train.FeatureStore`)
rather than decoded video: for every frame ``t`` seen, the predictor
over the last ``context`` policy tokens and the readout over the window
live play builds (:class:`~agentzero.policy.future.FutureStream`; a test
checks that the two agree). Rows:

- one per ``--policy`` (named by its run's folder): a v1 policy's causal
  transformer over the same tokens (its frame encoder frozen at the
  IDM's, as v1's), which also checks that this evaluation gives its
  video-based scores;
- ``oracle-K``: the IDM's readout over measured tokens up to ``t + K``,
  what v2 would score with a perfect predictor reaching ``K`` frames past
  the newest one seen; ``oracle-full`` centres the window on the action
  (the IDM as it labels);
- ``v2``: the checkpoint's predictor and readout (``--readout``: other
  checkpoints' readouts over the same predictions);
- ``v2-K`` (``--frozen``): the IDM's readout as trained reading ``K``
  frames of predicted future.

With an IDM checkpoint instead of a v2 one, only the oracle and
``--policy`` rows. ``--azu FILE`` scores every row a second time, under
``azu``, on held-out jobs of the corpus (videos or jobs a file lists, as
``agentzero-policy-tokens --hold-out`` leaves them out of training)
against the labelling IDM's actions: whether a policy imitates the top
player, where the player's own jobs tell whether its controls are sane.
``--effect`` adds the effect-aware scores
(:func:`agentzero.idm.evaluate.effect_metrics`).

Usage::

    uv run agentzero-future-eval --checkpoint runs/policy/v2/best.pt
        [--policy runs/policy/v1/best.pt ...] [--aheads 4 8 16 20] [--json FILE]
        [--frozen 4 8] [--latency] [--preview DIR] [--save-latch]
        [--azu runs/policy/v2-ladder/azu-held-out.txt] [--effect]
    uv run agentzero-future-eval --checkpoint runs/v4/best.pt --aheads 4 8 16 20
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw

from agentzero.corpus.store import read_segments
from agentzero.data.dataset import open_video_file
from agentzero.data.session import load_session
from agentzero.idm.actions import decode_probabilities, probabilities, turn
from agentzero.idm.predict import sample_times
from agentzero.idm.split import read_splits
from agentzero.idm.train import yield_to_desktop
from agentzero.policy.corpus import CACHE, CORPUS, open_decoder, resized
from agentzero.policy.data import action_prior
from agentzero.policy.evaluate import print_scores, save_latch, score
from agentzero.policy.future import (
    LAG,
    READ_WINDOW,
    FutureConfig,
    FutureStream,
    PredictThenAct,
    Readout,
    init_from_idm,
    is_v2,
    load_v2,
)
from agentzero.policy.future_train import (
    FIRST_VECTOR,
    FeatureStore,
    build_store,
    corpus_paths,
    held_out_tracks,
    own_tracks,
)
from agentzero.policy.model import Policy, Stream, button_latch, load_policy
from agentzero.policy.tokens import held_out
from agentzero.policy.train import MIN_CONTEXT

BATCH = 256
"""Windows per pass."""

PREVIEW_JOBS = 4
"""The preview looks for its frames in every this-many-th corpus job (and
the player's training jobs)."""


def seen_frames(track, lead: int, min_context: int = MIN_CONTEXT) -> list:
    """``(first, seen)`` per range of a labelled track: its first frame with
    a policy token and the frames seen (local indices) whose target, ``lead``
    frames later, is in the range, from ``min_context`` frames in (as
    :func:`agentzero.policy.evaluate.predict_track_live`)."""
    out = []
    for start, stop in track.ranges:
        first = max(start, FIRST_VECTOR + LAG)
        last = min(stop, track.frames - LAG) - lead
        if last - first >= min_context:
            out.append((first, np.arange(first + min_context - 1, last)))
    return out


def grouped(lengths: np.ndarray, batch: int = BATCH):
    """Batches of row indices with equal ``lengths``."""
    for length in np.unique(lengths):
        rows = np.flatnonzero(lengths == length)
        for i in range(0, len(rows), batch):
            yield int(length), rows[i : i + batch]


def gather(outputs: dict, rows: torch.Tensor) -> dict:
    """Each window's outputs at its own position ``rows`` ``[B]``."""
    index = torch.arange(len(rows), device=rows.device)
    return {k: v[index, rows] for k, v in outputs.items()}


def to_probs(parts: list[tuple[np.ndarray, dict]], n: int) -> dict:
    """Probabilities ``(rows, outputs)`` batches in row order."""
    probs: dict[str, np.ndarray] = {}
    for rows, outputs in parts:
        for key, value in probabilities(outputs).items():
            if key not in probs:
                probs[key] = np.zeros((n, *value.shape[1:]), np.float32)
            probs[key][rows] = value
    return probs


@torch.no_grad()
def track_rows(
    store: FeatureStore,
    model: PredictThenAct,
    track,
    aheads: list[int],
    readouts: dict[str, tuple[Readout, int]],
    policies: dict[str, Policy],
    oracle: Readout,
    frozen: list[int] = (),
) -> tuple[np.ndarray, dict[str, dict]]:
    """Every row's probabilities for a labelled track's targets.

    Args:
        aheads: ``K`` of the ``oracle-K`` rows.
        readouts: ``v2`` rows: name -> (readout, its ``ahead``).
        policies: v1 policies by row name.
        oracle: the IDM's readout (the IDM's weights as trained).
        frozen: ``K`` of the ``v2-K`` rows, at most the predictor's horizon.

    Returns:
        The targets (local frames) and the probabilities by row name.
    """
    c, lead = model.config, model.config.lead
    device = store.frame.device
    firsts, seen = [], []
    for first, frames in seen_frames(track, lead):
        firsts.append(np.full(len(frames), first))
        seen.append(frames)
    first, seen = np.concatenate(firsts), np.concatenate(seen)
    n = len(seen)
    last_vector = track.frames - LAG - 1
    g_first, g_seen = first + track.offset, seen + track.offset
    # The predictor over the last `context` tokens of each frame seen
    begin = np.maximum(g_first, g_seen - c.context + 1)
    horizon = max([*frozen, *(a for _, a in readouts.values())], default=0)
    future = torch.zeros(n, LAG + horizon, c.d_model, device=device)
    for length, rows in grouped(g_seen - begin + 1) if horizon else ():
        index = torch.from_numpy(begin[rows][:, None] + np.arange(length)).to(device)
        with torch.autocast(device.type, torch.bfloat16):
            frames, motion = model.predictor(
                store.policy_tokens(model, index),
                store.frame[index - LAG].float(),
                store.motion[index].float(),
            )
            last = index[:, -1:] + torch.arange(-1, 1, device=device)
            future[rows] = model.future_tokens(
                frames[:, -1], motion[:, -1], store.motion[last].float(), horizon
            ).float()
    # Each policy over its own context, its newest position
    probs = {}
    for name, policy in policies.items():
        start = np.maximum(g_first, g_seen - policy.config.context + 1)
        parts = []
        for length, rows in grouped(g_seen - start + 1):
            index = torch.from_numpy(start[rows][:, None] + np.arange(length))
            index = index.to(device)
            scene = None
            if policy.scene_proj is not None:
                if store.scene is None:
                    raise SystemExit(f"{name} reads scene features: --scene")
                scene = store.scene[index]
            with torch.autocast(device.type, torch.bfloat16):
                out = policy.temporal(store.policy_tokens(model, index), scene)
            parts.append((rows, {k: v[:, -1] for k, v in out.items()}))
        probs[name] = to_probs(parts, n)

    def run(name, readout, start, stop, read, predicted=None, ahead=0):
        """Readout windows over frames ``[start, stop)`` (measured), then
        ``LAG + ahead`` predicted tokens, read at ``read``."""
        parts = []
        for length, rows in grouped(stop - start):
            index = torch.from_numpy(start[rows][:, None] + np.arange(length))
            with torch.autocast(device.type, torch.bfloat16):
                window = store.tokens(model, index.to(device))
                if predicted is not None:
                    window = torch.cat([window, predicted[rows, : LAG + ahead]], 1)
                out = readout.temporal(window)
                at = torch.from_numpy(read[rows]).to(device)
                parts.append((rows, gather(out, at)))
        probs[name] = to_probs(parts, n)

    target = g_seen + lead
    for k in aheads:
        stop = np.minimum(g_seen + k, last_vector + track.offset) + 1
        start = np.maximum(g_first, stop - READ_WINDOW)
        run(f"oracle-{k}", oracle, start, stop, target - start)
    stop = np.minimum(target + READ_WINDOW // 2, last_vector + track.offset + 1)
    start = np.maximum(g_first, stop - READ_WINDOW)
    run("oracle-full", oracle, start, stop, target - start)
    rows = [(f"v2-{k}", oracle, k) for k in frozen]
    rows += [(name, readout, k) for name, (readout, k) in readouts.items()]
    for name, readout, k in rows:
        stop = g_seen - LAG + 1  # measured up to t - LAG
        start = np.maximum(g_first, stop - (READ_WINDOW - LAG - k))
        read = (stop - start) + LAG + k - 1 - (k - lead)
        run(name, readout, start, stop, read, future, k)
    return seen + lead, probs


def turn_scale(tracks, predictions: list[dict]) -> dict[str, float]:
    """Spread of the predicted camera turn (the turn head) against the
    true one's over the counted targets, per axis: below 1, a camera that
    turns less than the player's."""
    true, guess = [], []
    for track, predicted in zip(tracks, predictions):
        target = predicted["target"]
        mask = track.mask[target]
        coef = np.tile(track.turn_coef, (len(target), 1))
        true.append(turn(track.gyro[target], track.sticks[target], coef)[mask])
        guess.append(predicted["turn"][mask])
    true, guess = np.concatenate(true), np.concatenate(guess)
    return {
        axis: float(guess[:, i].std() / max(true[:, i].std(), 1e-9))
        for i, axis in enumerate("xy")
    }


@torch.no_grad()
def latency(model, frames: torch.Tensor, stream_type, warmup: int = 100) -> dict:
    """Time per frame (ms) of a live stream over ``frames`` on the model's
    device, each step synchronised."""
    stream = stream_type(model)
    device = frames.device
    times = []
    for i, frame in enumerate(frames):
        if device.type == "cuda":
            torch.cuda.synchronize()
        tick = time.perf_counter()
        with torch.autocast(device.type, torch.bfloat16):
            outputs = stream.step(frame)
        probabilities(outputs)  # to the CPU, as play decodes them
        if i >= warmup:
            times.append((time.perf_counter() - tick) * 1000)
    return {
        "median_ms": float(np.median(times)),
        "p95_ms": float(np.percentile(times, 95)),
        "max_ms": float(np.max(times)),
        "frames": len(times),
    }


def video_frames(track, count: int, height: int, width: int) -> torch.Tensor:
    """The first ``count`` frames of a session track's video."""
    decoder = open_video_file(
        track.video, height, width, constant_rate=track.constant_rate
    )
    return decoder.get_frames_in_range(0, count).data


def turning_moments(
    track, count: int = 4, ahead: int = 12, spacing: int = 900
) -> list[int]:
    """Frames of a labelled track after which the camera turns the most over
    the next ``ahead`` frames (the true turn), at least ``spacing`` frames
    apart: moments where what comes next is not the picture as it is."""
    coef = np.tile(track.turn_coef, (len(track.mask), 1))
    speed = np.abs(turn(track.gyro, track.sticks, coef)).sum(-1)
    speed = np.where(track.mask, speed, 0.0)
    coming = np.convolve(speed, np.ones(ahead), "full")[ahead - 1 :][: len(speed)]
    coming[: 2 * READ_WINDOW] = 0
    coming[-2 * ahead :] = 0
    chosen: list[int] = []
    for frame in np.argsort(-coming):
        if all(abs(int(frame) - c) >= spacing for c in chosen):
            chosen.append(int(frame))
        if len(chosen) == count:
            break
    return sorted(chosen)


class FrameSource:
    """Decodes single frames of the store's videos, for the preview: corpus
    jobs (``<video id>/job-NN``) at the times labelling sampled them, the
    player's sessions (``<session>/<file>``) by frame number."""

    def __init__(self, corpus: Path, root: Path):
        self.corpus = corpus
        self.root = root
        self.jobs = {
            f"{job['id']}/job-{job['job']:02d}": job
            for job in read_segments(corpus / "segments.jsonl")
        }

    def get(self, name: str, frame: int) -> Image.Image:
        if name in self.jobs:
            job = self.jobs[name]
            decoder = open_decoder(self.corpus / job["video"], 360, 640, "cpu")
            meta = decoder.metadata
            times = sample_times(
                meta.begin_stream_seconds,
                meta.end_stream_seconds,
                job["start_s"],
                job["end_s"],
            )
            picture = decoder.get_frames_played_at([float(times[frame])]).data
            picture = resized(picture, 360, 640)[0]
        else:
            session, video = name.split("/")
            segment = next(
                s
                for s in load_session(self.root / session).segments
                if s.video.name == video
            )
            decoder = open_video_file(
                segment.video, 360, 640, constant_rate=segment.constant_rate
            )
            picture = decoder.get_frames_at([frame]).data[0]
        return Image.fromarray(picture.permute(1, 2, 0).numpy())


@torch.no_grad()
def preview(
    store: FeatureStore,
    model: PredictThenAct,
    track,
    moments: list[int],
    source: FrameSource,
    out: Path,
    steps: tuple[int, ...] = (2, 4, 8, 12),
    stride: int = 2,
) -> list[Path]:
    """For each moment (a local frame of a held-out track), what the
    predictor expects: the frames ``steps`` after it as they were, and the
    real frames (corpus and training jobs, every ``stride``-th counted one)
    whose IDM features lie nearest the predicted ones, and nearest the true
    ones for comparison. Writes one PNG strip per moment into ``out``."""
    device = store.frame.device
    others = [t for t in store.tracks if t is not track]
    index = torch.cat(
        [
            torch.arange(t.offset + FIRST_VECTOR, t.offset + t.frames - LAG)
            for t in others
        ]
    ).to(device)
    index = index[store.count[index]][::stride]
    mean, std = model.predictor.feature_mean, model.predictor.feature_std

    def unit(x: torch.Tensor) -> torch.Tensor:
        x = (x.float() - mean) / std
        return x / x.norm(dim=-1, keepdim=True)

    bank = torch.cat(
        [
            unit(store.tokens(model, index[i : i + 65536])).half()
            for i in range(0, len(index), 65536)
        ]
    )
    offsets = np.array([t.offset for t in store.tracks])

    def nearest(x: torch.Tensor) -> tuple[str, int, float]:
        sims = bank @ unit(x).half()
        best = int(sims.argmax())
        g = int(index[best])
        owner = store.tracks[int(np.searchsorted(offsets, g, "right")) - 1]
        return owner.name, g - owner.offset, float(sims[best])

    c = model.config
    paths = []
    size = (320, 180)
    for moment in moments:
        g = track.offset + moment
        window = torch.arange(g - c.context + 1, g + 1, device=device)[None]
        with torch.autocast(device.type, torch.bfloat16):
            frames, motion = model.predictor(
                store.policy_tokens(model, window),
                store.frame[window - LAG].float(),
                store.motion[window].float(),
            )
            known = store.motion[g - 1 : g + 1][None].float()
            future = model.future_tokens(
                frames[:, -1], motion[:, -1], known, c.horizon
            )[0].float()
        rows = {"as it was": [], "nearest to predicted": [], "nearest to true": []}
        captions = {key: [] for key in rows}
        for step in (0, *steps):
            rows["as it was"].append(source.get(track.name, moment + step))
            captions["as it was"].append(f"t+{step}" if step else "t (seen)")
            if step == 0:
                for key in ("nearest to predicted", "nearest to true"):
                    rows[key].append(None)
                    captions[key].append("")
                continue
            for key, x in (
                ("nearest to predicted", future[LAG - 1 + step]),
                (
                    "nearest to true",
                    store.tokens(model, torch.tensor([g + step], device=device))[0],
                ),
            ):
                name, frame, sim = nearest(x)
                rows[key].append(source.get(name, frame))
                captions[key].append(f"{name.split('/')[0][:11]} {frame} ({sim:.2f})")
        width = size[0] * (len(steps) + 1)
        sheet = Image.new("RGB", (width, (size[1] + 36) * 3), "white")
        draw = ImageDraw.Draw(sheet)
        for r, key in enumerate(rows):
            y = r * (size[1] + 36)
            draw.text((4, y + 2), key, fill="black")
            for col, (picture, caption) in enumerate(zip(rows[key], captions[key])):
                x = col * size[0]
                if picture is not None:
                    sheet.paste(picture.resize(size), (x, y + 16))
                draw.text((x + 4, y + 18 + size[1]), caption, fill="black")
        path = out / f"{track.name.replace('/', '_')}_{moment:05d}.png"
        sheet.save(path)
        paths.append(path)
    return paths


def main() -> None:
    """Command line entry point."""
    parser = argparse.ArgumentParser(description="Score v2 on the held-out jobs.")
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument(
        "--readout",
        type=Path,
        nargs="*",
        default=[],
        help="more v2 checkpoints whose readouts to score with this predictor",
    )
    parser.add_argument(
        "--policy",
        type=Path,
        nargs="*",
        default=[],
        help="v1 policies (frame encoder frozen at the IDM's) to score alongside",
    )
    parser.add_argument("--aheads", type=int, nargs="*", default=[4, 8, 12, 16, 20])
    parser.add_argument(
        "--frozen",
        type=int,
        nargs="*",
        default=[],
        help="v2-K rows: the IDM's readout as trained reading K predicted frames",
    )
    parser.add_argument("--splits", type=Path, default=Path("splits.json"))
    parser.add_argument("--cache", type=Path, help="default .cache/corpus/<idm run>")
    parser.add_argument("--corpus-dir", type=Path, default=CORPUS)
    parser.add_argument("--json", type=Path, help="write the scores here")
    parser.add_argument("--latency", action="store_true", help="time live steps")
    parser.add_argument("--preview", type=Path, help="write preview strips here")
    parser.add_argument("--moments", type=int, nargs="*", default=[])
    parser.add_argument("--no-score", action="store_true")
    parser.add_argument(
        "--azu",
        type=Path,
        help="held-out corpus videos or jobs (a file) scored against the IDM's labels",
    )
    parser.add_argument("--effect", action="store_true", help="effect-aware scores")
    parser.add_argument(
        "--scene", type=Path, help="scene features' cache, for policies that read them"
    )
    parser.add_argument(
        "--save-latch",
        action="store_true",
        help="save the latch tuned for the v2 row in the checkpoint, as "
        "agentzero-policy-eval --tune-latch does",
    )
    args = parser.parse_args()
    yield_to_desktop()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    saved = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    if is_v2(saved):
        model = load_v2(args.checkpoint, device)
        idm_path = Path(saved["args"]["idm"])
        idm = torch.load(idm_path, map_location="cpu", weights_only=False)
        readouts = {"v2": (model.readout, model.config.ahead)}
    else:  # an IDM: its parts, no predictor rows
        idm_path, idm = args.checkpoint, saved
        sizes = FutureConfig.__dataclass_fields__
        config = FutureConfig(**{k: v for k, v in idm["config"].items() if k in sizes})
        model = PredictThenAct(config)
        init_from_idm(model, idm)
        model.to(device).eval()
        readouts, args.frozen = {}, []
        args.latency = args.preview = None
    args.frozen = [k for k in args.frozen if k <= model.config.horizon]
    oracle = Readout(model.config.idm_config())
    oracle.load_state_dict(
        {k: v for k, v in idm["model"].items() if k in oracle.state_dict()}
    )
    oracle.to(device).eval()
    for path in args.readout:
        other = load_v2(path, device)
        readouts[path.parent.name] = (other.readout, other.config.ahead)
    splits = read_splits(args.splits)
    cache = args.cache or CACHE / idm_path.resolve().parent.name
    val_rows = own_tracks(splits, "val", cache)
    train_rows = own_tracks(splits, "train", cache)
    own = [row[3] for row in train_rows]
    azu_rows = []
    if args.azu:  # the IDM's actions in the player's units, as for training
        coefs = [t.turn_coef for t in own if not np.isnan(t.turn_coef).any()]
        azu_rows = held_out_tracks(
            cache,
            args.corpus_dir,
            held_out(args.azu),
            idm["model"]["button_thresholds"].numpy(),
            np.mean(coefs, 0).astype(np.float32),
            np.mean([t.bias for t in own], 0).astype(np.float32),
        )
    rows = val_rows + azu_rows
    if args.preview:  # the frames to show predictions as: some of the corpus
        rows = corpus_paths(cache, args.corpus_dir)[::PREVIEW_JOBS] + train_rows + rows
    store = build_store(rows, model, device, args.scene)
    parts = {
        part: [t for t in store.tracks if t.name in {r[0] for r in part_rows}]
        for part, part_rows in (("player", val_rows), ("azu", azu_rows))
        if part_rows
    }
    tracks = parts["player"]
    labelled = [t.labelled for t in tracks]
    results: dict = {}
    per_row: dict[str, dict[str, list[dict]]] = {part: {} for part in parts}
    policies = {path.parent.name: load_policy(path, device) for path in args.policy}
    for name, policy in policies.items():  # every row is scored at one lead
        if policy.config.lead != model.config.lead:
            raise SystemExit(
                f"{name} predicts {policy.config.lead} frames ahead, the rows "
                f"here {model.config.lead}: score it with agentzero-policy-eval"
            )
    for part, part_tracks in parts.items() if not args.no_score else ():
        for track in part_tracks:
            target, probs = track_rows(
                store,
                model,
                track,
                args.aheads,
                readouts,
                policies,
                oracle,
                args.frozen,
            )
            for name, p in probs.items():
                source = policies.get(name, model)
                decoded = decode_probabilities(
                    p, source.button_thresholds.cpu().numpy()
                )
                per_row[part].setdefault(name, []).append({"target": target} | decoded)
            print(f"{track.name}: {len(target)} targets", flush=True)
    if args.latency:
        frames = video_frames(labelled[0], 700, 360, 640).to(device)
        results["latency"] = {"v2": latency(model, frames, FutureStream)}
        for name, policy in list(policies.items())[:1]:
            results["latency"][name] = latency(policy, frames, Stream)
        print(json.dumps(results["latency"], indent=1), flush=True)
        del frames
    if args.preview:
        args.preview.mkdir(parents=True, exist_ok=True)
        source = FrameSource(args.corpus_dir, Path(splits["root"]))
        track = tracks[0]
        moments = args.moments or turning_moments(track.labelled)
        for path in preview(store, model, track, moments, source, args.preview):
            print(f"preview: {path}", flush=True)
    del store  # the rest runs on the CPU
    if device.type == "cuda":
        torch.cuda.empty_cache()
    prior = action_prior(own)
    for part, rows_of_part in per_row.items():
        truth = [t.labelled for t in parts[part]]
        for name, predictions in rows_of_part.items():
            source = policies.get(name, model)
            scores, params = score(
                truth,
                predictions,
                model.config.lead,
                prior,
                button_latch(source),
                True,
                args.effect,
            )
            scores["turn_scale"] = turn_scale(truth, predictions)
            scores["latch"] = {k: v.tolist() for k, v in params.items()}
            if part == "player":
                results[name] = scores
            else:
                results.setdefault(part, {})[name] = scores
            if name == "v2" and part == "player" and args.save_latch:
                save_latch(args.checkpoint, params)
                print(f"latch saved in {args.checkpoint}")
            print(f"\n== {name}" + ("" if part == "player" else f" ({part})"))
            print_scores(scores, model.config.lead)
            print(f"turn spread against the truth: {scores['turn_scale']}", flush=True)
    if args.json:
        args.json.write_text(json.dumps(results, indent=1) + "\n")


if __name__ == "__main__":
    main()
