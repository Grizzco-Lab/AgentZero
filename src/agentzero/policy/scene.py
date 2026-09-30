"""Scene features: what is on screen, next to the IDM's tokens (what moves).

The IDM's tokens hold motion and what the controller did, not the scene:
the real frames nearest a token in their space come from other stages
(``doc/agentzero-whiteboard.html``, section 10). A policy's decisions also
need what is on screen (golden eggs, the basket, bosses, teammates), so a
frozen pretrained image model describes each frame: SigLIP 2's vision tower
(:data:`~agentzero.vtext.features.SIGLIP`, 256 x 256, as ``agentzero-vtext``
uses it), its pooled embedding and its patch tokens averaged over a
:data:`GRID` of cells, :data:`SCENE_DIM` numbers a frame, for every
:data:`EVERY`-th frame (10 Hz): a frame's scene is the newest sampled frame
at or before it (:func:`scene_index`).

The features are cached as the IDM's tokens are
(:mod:`agentzero.policy.corpus`), one file per corpus job
(``<out>/<video id>/job-NN.npz``) or session segment
(``<out>/sessions/<session>/<video stem>.npz``) holding ``scene``
``[ceil(F / EVERY), SCENE_DIM]`` float16, from the frames the labelling
decoded (:func:`~agentzero.idm.predict.sample_times` for jobs), so frame
numbers line up with the IDM's cache.

Usage::

    uv run agentzero-scene --jobs FILE [--sessions] [--out .cache/corpus/scene]
"""

import argparse
import time
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from agentzero.data.dataset import decodable_frames, open_video
from agentzero.data.session import find_sessions, load_session, skipped_sessions
from agentzero.idm.predict import sample_times
from agentzero.idm.split import read_splits
from agentzero.idm.train import yield_to_desktop
from agentzero.policy.corpus import CACHE, CORPUS, corpus_jobs, open_decoder
from agentzero.vtext.features import SIGLIP

EVERY = 3
"""Frames per scene sample (10 Hz at 30 fps)."""

GRID = (2, 2)
"""Cells (rows, columns) the patch tokens are averaged over."""

SIZE = 256
"""SigLIP 2's input (each frame squashed to a square, as its processor does)."""

WIDTH = 768
"""SigLIP 2 base's feature width."""

SCENE_DIM = WIDTH * (1 + GRID[0] * GRID[1])
"""Numbers per sampled frame: the pooled embedding, then the grid's cells."""

SCENE = CACHE / "scene"
"""Default folder of the cached scene features."""

BATCH = 64
"""Frames through the image model at once."""


def scene_index(frames: torch.Tensor | np.ndarray, every: int = EVERY):
    """The scene sample each frame uses: the newest at or before it."""
    return frames // every


def scene_file(root: Path, name: str) -> Path:
    """The cached scene features of a corpus job (``<video id>/job-NN``) or
    a session segment (``<session>/<video file>``)."""
    first, second = name.split("/")
    if second.startswith("job-"):
        return root / first / f"{second}.npz"
    return root / "sessions" / first / f"{Path(second).stem}.npz"


def load_scene(root: Path, name: str, frames: int) -> np.ndarray:
    """float16 ``[ceil(frames / EVERY), SCENE_DIM]``: the cached scene of a
    video, the last sample repeated if the cache is short."""
    scene = np.load(scene_file(root, name))["scene"]
    need = (frames + EVERY - 1) // EVERY
    if len(scene) < need:
        scene = np.concatenate([scene, np.repeat(scene[-1:], need - len(scene), 0)])
    return scene[:need]


class SceneEncoder:
    """SigLIP 2's vision tower, frozen, on ``device``."""

    def __init__(self, device: torch.device):
        from transformers import AutoModel

        model = AutoModel.from_pretrained(SIGLIP, dtype=torch.bfloat16)
        self.vision = model.vision_model.to(device).eval()
        self.device = device

    @torch.no_grad()
    def __call__(self, frames: torch.Tensor) -> torch.Tensor:
        """uint8 ``[N, 3, H, W]`` -> float16 ``[N, SCENE_DIM]`` on the CPU."""
        return self.features(frames).half().cpu()

    @torch.no_grad()
    def features(self, frames: torch.Tensor) -> torch.Tensor:
        """uint8 ``[N, 3, H, W]`` -> float32 ``[N, SCENE_DIM]`` on the
        encoder's device (live play: :class:`~agentzero.policy.model.Stream`)."""
        x = frames.to(self.device).float().div_(255)
        x = F.interpolate(x, (SIZE, SIZE), mode="bilinear", antialias=True)
        x = (x - 0.5) / 0.5  # the processor's mean and spread
        out = self.vision(pixel_values=x.to(torch.bfloat16))
        n, tokens, width = out.last_hidden_state.shape
        side = int(tokens**0.5)
        patches = out.last_hidden_state.transpose(1, 2).reshape(n, width, side, side)
        cells = F.adaptive_avg_pool2d(patches.float(), GRID).flatten(1)
        return torch.cat([out.pooler_output.float(), cells], 1)


def encode(encoder: SceneEncoder, get_frames, count: int) -> np.ndarray:
    """The scene of samples ``0 .. count - 1`` (``get_frames(indices)`` gives
    their frames) as float16 ``[count, SCENE_DIM]``."""
    parts = []
    for start in range(0, count, BATCH):
        index = np.arange(start, min(count, start + BATCH))
        parts.append(encoder(get_frames(index)))
    return torch.cat(parts).numpy()


def job_scene(encoder: SceneEncoder, video: Path, job: dict) -> np.ndarray:
    """A corpus job's scene features, sampled from the frames labelling
    decodes."""
    decoder = open_decoder(video, 360, 640, "cpu")
    meta = decoder.metadata
    times = sample_times(
        meta.begin_stream_seconds, meta.end_stream_seconds, job["start_s"], job["end_s"]
    )[::EVERY]
    return encode(
        encoder,
        lambda index: decoder.get_frames_played_at(times[index].tolist()).data,
        len(times),
    )


def save(path: Path, scene: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_name(path.name + ".part.npz")
    np.savez(partial, scene=scene, every=EVERY)
    partial.replace(path)


def main() -> None:
    """Command line entry point."""
    parser = argparse.ArgumentParser(description="Cache scene features.")
    parser.add_argument(
        "--jobs", type=Path, help="a file of corpus videos or <video>/job-NN"
    )
    parser.add_argument(
        "--sessions", action="store_true", help="the player's job sessions too"
    )
    parser.add_argument("--out", type=Path, default=SCENE)
    parser.add_argument("--corpus", type=Path, default=CORPUS)
    parser.add_argument("--splits", type=Path, default=Path("splits.json"))
    args = parser.parse_args()
    yield_to_desktop()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    encoder = SceneEncoder(device)
    if args.sessions:
        splits = read_splits(args.splits)
        names = sorted(
            {r.session for part in ("train", "val") for r in splits[part]}
            - skipped_sessions()
        )
        paths = {p.name: p for p in find_sessions(Path(splits["root"]))}
        for name in names:
            for segment in load_session(paths[name]).segments:
                target = scene_file(args.out, f"{name}/{segment.video.name}")
                if target.is_file():
                    continue
                started = time.time()
                decoder = open_video(segment, 360, 640, threads=0)
                frames = decodable_frames(segment)
                samples = (frames + EVERY - 1) // EVERY
                scene = encode(
                    encoder,
                    lambda index, d=decoder: (
                        d.get_frames_at((index * EVERY).tolist()).data
                    ),
                    samples,
                )
                save(target, scene)
                print(
                    f"{name}/{segment.video.name}: {frames} frames in "
                    f"{time.time() - started:.0f} s",
                    flush=True,
                )
    if args.jobs:
        wanted = {
            line.strip() for line in args.jobs.read_text().splitlines() if line.strip()
        }
        done = 0.0
        for file, jobs in corpus_jobs(args.corpus).items():
            for job in jobs:
                name = f"{job['id']}/job-{job['job']:02d}"
                if name not in wanted and job["id"] not in wanted:
                    continue
                target = scene_file(args.out, name)
                if target.is_file():
                    continue
                started = time.time()
                save(target, job_scene(encoder, args.corpus / file, job))
                seconds = job["end_s"] - job["start_s"]
                done += seconds
                print(
                    f"{name}: {seconds / 60:.1f} min in {time.time() - started:.0f} s"
                    f" ({seconds / max(time.time() - started, 1e-6):.1f}x real "
                    f"time); {done / 3600:.2f} h this run",
                    flush=True,
                )
    print("done", flush=True)


if __name__ == "__main__":
    main()
