"""IDM labels for the top-player corpus, and the tokens a policy learns from.

Stage 2 of the plan in ``doc/agentzero-whiteboard.html``: the IDM labels
other players' jobs, and the policy imitates the labels. ``agentzero-corpus``
(the downloader) keeps the corpus in one folder: the videos, its
``manifest.jsonl`` (each video's download state) and ``segments.jsonl``
(one job per line: the video file, ``start_s`` and ``end_s``, its waves,
size and frame rate). This command labels every job of every video whose
download is done with an IDM checkpoint, as ``agentzero-predict --video
FILE --start-s S --end-s E`` does (frames at 30 fps from the job's start,
scaled to 640 x 360, each decoded and encoded once), and writes, per video:

- ``<out>/<video id>/job-NN.pred.jsonl``: the labels, in the labels format
  with ``button_probs`` and ``camera_turn`` (frame 0 at ``start_s``), which
  the studio's Predictor shows next to the video;
- ``<out>/<video id>.json``: the record: the video, each job's range,
  frames, waves, the seconds it took, and the checkpoint.

Both go under a temporary name first and are renamed, so a file that
exists is whole. Jobs already labelled are skipped, so the command can run
again as the corpus grows; videos still downloading are left alone, and so
are dives (jobs the corpus marks as thrown on purpose, ``dive``: nothing a
policy should imitate).

With ``--video-url`` the videos are read from an HTTP server of the
corpora's parent folder instead of the corpus folder, as ``pixel_train``
reads them (:func:`~agentzero.corpus.store.video_url`: this host's Dropbox
mount served to win11 through an ssh tunnel, where there is no room for
the videos); the corpus folder then needs only its ``manifest.jsonl`` and
``segments.jsonl``, a video counts as downloaded when the server gives it
the size the manifest records, and a job whose stream is cut short is
tried again (:data:`STREAM_TRIES`).

For training a policy on the labels, each job also gets a local
``<cache>/<video id>/job-NN.npz`` (:func:`save_job`): per frame the
policy's token (:func:`policy_tokens`), the button probabilities, the
decoded sticks, gyro (rest bias removed) and camera turn, whether the
frame lies in a wave, and the picture's shift per cell (the IDM's cell
motion), against which the turn labels can be checked. ``--sessions`` writes the same tokens for the
player's own job sessions (``<cache>/sessions/<session>/<segment>.npz``,
tokens only: their actions come from the controller), which a policy
fine-tunes and validates on (:mod:`agentzero.policy.tokens`).

Usage::

    uv run agentzero-label-corpus --checkpoint runs/v4/best.pt
        [--corpus TopPlayers] [--out TopPlayers/labels/v4] [--cache DIR]
        [--hours H] [--sessions] [--decode cpu|cuda] [--video-url URL]
"""

import argparse
import json
import os
import subprocess
import sys
import time
import urllib.request
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F
from torchcodec.decoders import VideoDecoder

from agentzero.corpus.store import read_segments, video_url
from agentzero.data.dataset import decodable_frames, open_video, open_video_file
from agentzero.data.labels import write_labels
from agentzero.data.session import find_sessions, load_session, skipped_sessions
from agentzero.idm.actions import prediction_labels
from agentzero.idm.model import IDM, STEM_TIME
from agentzero.idm.predict import FPS, edge_positions, predict_frames, sample_times
from agentzero.idm.split import read_splits
from agentzero.idm.train import load_model, yield_to_desktop

CORPUS = Path("/home/cjr/DropboxRemote/SalmonRun/TopPlayers")
"""The folder ``agentzero-corpus`` downloads into."""

OWN_ARCHIVE = Path("/home/cjr/DropboxRemote/SalmonRun/OwnArchive")
"""The player's own old recordings as a corpus of their own (``agentzero-corpus
local``: no controller input, so labelled by the IDM as the top players'
jobs are; every job marked ``player``, ``dataset`` and ``provenance``),
kept apart from the top players' corpus."""

CACHE = Path(__file__).resolve().parents[3] / ".cache" / "corpus"
"""Local folder of the per-job arrays a policy trains on."""

STREAM_TRIES = 5
"""Tries of a job whose video is read over HTTP (``--video-url``): a stream
cut short (the server, or the ssh tunnel to it, restarting) fails a try,
and the next opens the video again :data:`STREAM_PAUSE_S` later."""

STREAM_PAUSE_S = 60.0
"""Seconds between those tries."""

STEM_SHIFT = STEM_TIME // 2
"""Frames between a frame and the IDM frame vector a causal policy sees for
it: the policy's stem covers ``t - 4 .. t``, the IDM's ``p - 2 .. p + 2``,
so with the same weights the policy's frame vector at ``t`` is the IDM's
at ``t - 2``."""


def json_lines(path: Path) -> list[dict]:
    """The objects of a JSON lines file the downloader may be appending to
    (a line cut short is skipped)."""
    rows = []
    for line in path.read_text().splitlines():
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError:
            continue
    return rows


def video_size(corpus: Path, file: str, url: str | None = None) -> int | None:
    """The size in bytes of a corpus video (``file``, relative to ``corpus``):
    its file's, or with ``url`` the one its HTTP server
    (:func:`~agentzero.corpus.store.video_url`) answers a HEAD request with;
    None when there is none."""
    try:
        if url is None:
            return (corpus / file).stat().st_size
        request = urllib.request.Request(video_url(url, corpus, file), method="HEAD")
        with urllib.request.urlopen(request, timeout=20) as response:
            return int(response.headers["Content-Length"])
    except OSError, TypeError, ValueError:
        return None


def done_videos(corpus: Path, url: str | None = None) -> dict[str, dict]:
    """The manifest's entries whose download is done and whose file has the
    size it records (with ``url``, as that server serves it:
    :func:`video_size`), by file (relative to ``corpus``)."""
    videos = {}
    for entry in json_lines(corpus / "manifest.jsonl"):
        download = entry.get("download") or {}
        if download.get("status") != "done" or not download.get("file"):
            continue
        size = video_size(corpus, download["file"], url)
        if size is not None and size == download.get("bytes"):
            videos[download["file"]] = entry
    return videos


def corpus_jobs(corpus: Path, url: str | None = None) -> dict[str, list[dict]]:
    """``segments.jsonl``'s jobs of the videos :func:`done_videos` lists, by
    file, in order; dives (jobs thrown on purpose, ``dive``) left out, as
    :func:`agentzero.corpus.store.read_segments` leaves them."""
    videos = done_videos(corpus, url)
    jobs: dict[str, list[dict]] = {}
    for job in read_segments(corpus / "segments.jsonl"):
        if job["video"] in videos:
            jobs.setdefault(job["video"], []).append(job)
    return jobs


def policy_tokens(
    model: IDM, tokens: dict, frames: int
) -> tuple[np.ndarray, np.ndarray]:
    """The tokens a policy with ``model``'s per-frame layers (frozen) sees,
    from :func:`~agentzero.idm.predict.predict_frames`'s ``tokens``: frame
    ``t``'s is the IDM's frame vector at ``t - 2`` (:data:`STEM_SHIFT`) plus
    the cell motion at ``t``. Returns float16 ``[F, d_model]`` and bool
    ``[F]``, the frames that have one (from frame 5 on)."""
    frame, flow = tokens["frame"], tokens["flow"]
    out = torch.zeros_like(frame)
    first = edge_positions(model)[0] + STEM_SHIFT
    out[first:] = frame[first - STEM_SHIFT : frames - STEM_SHIFT]
    if flow is not None:
        out[first:] = out[first:] + flow[first:]
    valid = np.zeros(frames, bool)
    valid[first:] = True
    return out.float().cpu().numpy().astype(np.float16), valid


def save_job(
    path: Path, decoded: dict, tokens: dict, model: IDM, in_wave: np.ndarray
) -> None:
    """Write a job's arrays (see the module docs) to ``path``, atomically."""
    frames = len(decoded["button_probs"])
    token, valid = policy_tokens(model, tokens, frames)
    bias = model.gyro_bias.cpu().numpy()
    arrays = {
        "tokens": token,
        "valid": valid,
        "in_wave": in_wave,
        "button_probs": decoded["button_probs"].astype(np.float16),
        "sticks": decoded["sticks"].astype(np.float32),
        "gyro": (decoded["gyro"] - bias).astype(np.float32),
        "turn": decoded["turn"].astype(np.float32),
    }
    if tokens.get("motion") is not None:  # to check the turn labels against
        arrays["motion"] = tokens["motion"].cpu().numpy().astype(np.float16)
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_name(path.name + ".part.npz")
    np.savez(partial, **arrays)
    partial.replace(path)


def resized(frames: torch.Tensor, height: int, width: int) -> torch.Tensor:
    """uint8 ``[N, 3, h, w]`` -> ``[N, 3, height, width]``: bilinear with
    antialiasing, as the CPU decoder's resize (torchcodec's ``Resize``)."""
    if frames.shape[-2:] == (height, width):
        return frames
    x = F.interpolate(frames.float(), (height, width), mode="bilinear", antialias=True)
    return x.round_().clamp_(0, 255).byte()


def open_decoder(
    path: Path | str, height: int, width: int, device: str
) -> VideoDecoder:
    """A decoder of ``path`` (a file or a URL) at ``height`` x ``width`` on
    the CPU (FFmpeg's threads, scaled while decoding) or with NVDEC
    (``cuda``, full size; :func:`resized` scales the frames on the GPU)."""
    if device == "cpu":
        return open_video_file(path, height, width, constant_rate=True, threads=0)
    return VideoDecoder(path, device=device, seek_mode="approximate")


def label_job(
    model: IDM,
    decoder: VideoDecoder,
    job: dict,
    out: Path,
    cache: Path | None,
) -> dict:
    """Label one job (see the module docs); returns its record."""
    height, width = model.config.height, model.config.width
    meta = decoder.metadata
    times = sample_times(
        meta.begin_stream_seconds, meta.end_stream_seconds, job["start_s"], job["end_s"]
    )

    def get_frames(start: int, stop: int) -> torch.Tensor:
        clip = decoder.get_frames_played_at(times[start:stop].tolist()).data
        return resized(clip, height, width)

    started = time.time()
    tokens: dict = {}
    decoded = predict_frames(model, get_frames, len(times), tokens=tokens)
    name = f"job-{job['job']:02d}"
    labels = out / f"{name}.pred.jsonl"
    out.mkdir(parents=True, exist_ok=True)
    partial = labels.with_name(labels.name + ".part")
    write_labels(partial, prediction_labels(decoded))
    partial.replace(labels)
    if cache is not None and tokens:
        start = float(times[0]) - meta.begin_stream_seconds
        t = start + np.arange(len(times)) / FPS
        in_wave = np.zeros(len(times), bool)
        for wave in job["waves"]:
            in_wave |= (t >= wave["start_s"]) & (t < wave["end_s"])
        save_job(cache / f"{name}.npz", decoded, tokens, model, in_wave)
    seconds = time.time() - started
    return {
        "job": job["job"],
        "start_s": job["start_s"],
        "end_s": job["end_s"],
        "frames": len(times),
        "waves": job["waves"],
        "labels": labels.name,
        "seconds": round(seconds, 1),
        "x_realtime": round(len(times) / FPS / max(seconds, 1e-6), 1),
    }


def write_json(path: Path, data: dict) -> None:
    """Write JSON under a temporary name, then rename."""
    partial = path.with_name(path.name + ".part")
    partial.write_text(json.dumps(data, indent=1, ensure_ascii=False) + "\n")
    partial.replace(path)


def commit() -> str | None:
    """This repository's commit, for the record."""
    try:
        return subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=Path(__file__).resolve().parent,
            capture_output=True,
            text=True,
            check=True,
        ).stdout.strip()
    except OSError, subprocess.CalledProcessError:
        return None


def label_corpus(args: argparse.Namespace, model: IDM) -> None:
    """Label the corpus's jobs (see the module docs)."""
    run = args.checkpoint.resolve().parent.name
    out_root = args.out or args.corpus / "labels" / run
    cache_root = None if args.no_cache else args.cache / run
    jobs = corpus_jobs(args.corpus, args.video_url)
    budget = None if args.hours is None else args.hours * 3600
    labelled = 0.0
    total = sum(map(len, jobs.values()))
    passed = 0  # the jobs labelled, in this run or before
    print(
        f"{total} jobs in {len(jobs)} downloaded videos; labels in {out_root}",
        flush=True,
    )
    tries = STREAM_TRIES if args.video_url else 1
    for file, video_jobs in jobs.items():
        video = args.corpus / file
        if args.video_url:
            video = video_url(args.video_url, args.corpus, file)
        video_id = Path(file).stem
        record_path = out_root / f"{video_id}.json"
        record = json.loads(record_path.read_text()) if record_path.is_file() else {}
        # A job counts as done while the index keeps its range
        done = {
            entry["job"]: (entry["start_s"], entry["end_s"])
            for entry in record.get("jobs", [])
        }
        todo = [
            job
            for job in video_jobs
            if done.get(job["job"]) != (job["start_s"], job["end_s"])
            or (
                cache_root is not None
                and not (cache_root / video_id / f"job-{job['job']:02d}.npz").is_file()
            )
        ]
        passed += len(video_jobs) - len(todo)
        if not todo:
            continue
        if budget is not None and labelled >= budget:
            print(f"stopping: {labelled / 3600:.2f} h labelled", flush=True)
            break
        decoder = None
        for job in todo:
            for attempt in range(1, tries + 1):
                try:
                    if decoder is None:
                        decoder = open_decoder(
                            video, model.config.height, model.config.width, args.decode
                        )
                    entry = label_job(
                        model,
                        decoder,
                        job,
                        out_root / video_id,
                        None if cache_root is None else cache_root / video_id,
                    )
                    break
                except (RuntimeError, OSError) as error:
                    if attempt == tries:
                        raise
                    print(
                        f"{video_id} job {job['job']:2}: {error}; try {attempt + 1} "
                        f"of {tries} in {STREAM_PAUSE_S:.0f} s",
                        flush=True,
                    )
                    decoder = None
                    time.sleep(STREAM_PAUSE_S)
            record = record or {
                "video": file,
                "id": video_id,
                "channel": video_jobs[0].get("channel"),
                "date": video_jobs[0].get("date"),
                "source": {
                    "width": decoder.metadata.width,
                    "height": decoder.metadata.height,
                    "fps": decoder.metadata.average_fps,
                },
                "jobs": [],
            }
            record["jobs"] = [e for e in record["jobs"] if e["job"] != job["job"]]
            record["jobs"].append(entry)
            record["jobs"].sort(key=lambda e: e["job"])
            record |= {
                "checkpoint": str(args.checkpoint.resolve()),
                "run": run,
                "model": model.config.to_dict(),
                "decode": args.decode,
                "commit": commit(),
                "updated": datetime.now().astimezone().isoformat(timespec="seconds"),
            }
            record["frames"] = sum(e["frames"] for e in record["jobs"])
            record["hours"] = round(record["frames"] / FPS / 3600, 3)
            write_json(record_path, record)
            labelled += entry["frames"] / FPS
            passed += 1
            print(
                f"{video_id} job {job['job']:2}: {entry['frames']} frames in "
                f"{entry['seconds']:.0f} s ({entry['x_realtime']}x real time); "
                f"{labelled / 3600:.2f} h this run, {passed}/{total} jobs",
                flush=True,
            )
            if budget is not None and labelled >= budget:
                break
        del decoder
    print(f"done: {labelled / 3600:.2f} h labelled in this run", flush=True)


def session_tokens(args: argparse.Namespace, model: IDM) -> None:
    """Tokens of the player's own job sessions (the train and val parts of
    ``--splits``) for a policy to fine-tune and validate on."""
    splits = read_splits(args.splits)
    root = Path(splits["root"])
    names = sorted(
        {r.session for part in ("train", "val") for r in splits[part]}
        - skipped_sessions()
    )
    cache_root = args.cache / args.checkpoint.resolve().parent.name / "sessions"
    paths = {p.name: p for p in find_sessions(root)}
    for name in names:
        session = load_session(paths[name])
        for segment in session.segments:
            target = cache_root / name / f"{segment.video.stem}.npz"
            if target.is_file():
                continue
            started = time.time()
            frames = decodable_frames(segment)
            decoder = open_video(
                segment, model.config.height, model.config.width, threads=0
            )
            tokens: dict = {}
            predict_frames(
                model,
                lambda a, b, d=decoder: d.get_frames_in_range(a, b).data,
                frames,
                tokens=tokens,
            )
            token, valid = policy_tokens(model, tokens, frames)
            target.parent.mkdir(parents=True, exist_ok=True)
            partial = target.with_name(target.name + ".part.npz")
            extra = {}
            if tokens.get("motion") is not None:
                extra["motion"] = tokens["motion"].cpu().numpy().astype(np.float16)
            np.savez(partial, tokens=token, valid=valid, **extra)
            partial.replace(target)
            print(
                f"{name}/{segment.video.name}: {frames} frames in "
                f"{time.time() - started:.0f} s",
                flush=True,
            )


def main() -> None:
    """Command line entry point."""
    parser = argparse.ArgumentParser(
        description="Label the top-player corpus's jobs with an IDM."
    )
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--corpus", type=Path, default=CORPUS)
    parser.add_argument("--out", type=Path, help="default <corpus>/labels/<run>")
    parser.add_argument("--cache", type=Path, default=CACHE, help="policy arrays")
    parser.add_argument("--no-cache", action="store_true", help="labels only")
    parser.add_argument("--hours", type=float, help="stop after this much video")
    parser.add_argument(
        "--sessions",
        action="store_true",
        help="also the tokens of the player's own job sessions",
    )
    parser.add_argument("--splits", type=Path, default=Path("splits.json"))
    parser.add_argument("--decode", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument(
        "--video-url",
        help="read the videos from this HTTP server (<URL>/<corpus folder's "
        "name>/<video>, e.g. this host's Dropbox mount served to win11 through "
        "an ssh tunnel) instead of the corpus folder",
    )
    args = parser.parse_args()
    yield_to_desktop()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if args.decode == "cuda" and device.type != "cuda":
        parser.error("--decode cuda needs a GPU")
    model = load_model(args.checkpoint, device)
    if sum(edge_positions(model)) >= model.config.clip_len:
        sys.exit("the model's windows are too short to share tokens")
    if args.sessions:
        session_tokens(args, model)
    label_corpus(args, model)


if __name__ == "__main__":
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    main()
