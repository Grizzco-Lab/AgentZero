"""Training windows read from disk a batch at a time, for a corpus whose
tokens and scene features do not fit on the GPU.

``agentzero-policy-tokens --corpus`` keeps the corpus's tokens on the GPU
(``--int8-tokens``: 4.6 GB for Azu's 82 h of jobs) and their scene
features beside them in float16: 22 GB for the same jobs, more than the
card and more than the 10 GB of RAM a run may take. With ``--stream`` it
packs them once (:func:`pack`, into :func:`pack_dir`, next to the cache)
and DataLoader workers read each batch's windows from the pack
(:class:`StreamWindows`):

- ``tokens.i8``: int8 ``[frames, d_model]``, one job after another, each
  dimension of each job in 127 steps of its largest size
  (:func:`~agentzero.policy.tokens.quantized`, as ``--int8-tokens`` keeps
  them);
- ``scene.i8``: int8 ``[samples, SCENE_DIM]``, each job's scene samples
  (:func:`~agentzero.policy.scene.load_scene`) scaled the same way, which
  loses about 1% of a dimension's spread (median over dimensions; 2% at
  the 99th percentile, measured on six jobs);
- ``frames.bin``: the targets, one :data:`FRAME` record a frame (the
  labelling IDM's button probabilities, calibrated, as float16);
- ``scales.npz``: each job's steps; ``tracks.json``, written last: each
  job's name, frames, first frame with a token, counted frames and presses.

The pack holds every labelled job the corpus's index lists (held-out ones
too: a run picks its jobs by name), and is rebuilt when that list changes
or a run wants scene features the pack lacks. A batch's windows are read
with ``os.preadv`` (a seek and ``os.readinto`` on Windows, which has no
positional read) straight into its arrays (no memory map: a worker holds
only the batches it builds, the kernel's page cache what is read often),
pinned by the DataLoader and scaled back to float on the GPU
(:func:`to_float`). The windows, their order and so the sampled batches
are those of :class:`~agentzero.policy.tokens.TokenWindows` over
:func:`~agentzero.policy.tokens.corpus_tracks`.

Usage (``agentzero-policy-tokens --stream`` packs by itself when needed)::

    uv run python -m agentzero.policy.stream [--cache .cache/corpus/v4]
        [--scene .cache/corpus/scene]
"""

import argparse
import json
import os
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset

from agentzero.corpus.store import read_segments
from agentzero.data.controller import BUTTON_NAMES
from agentzero.policy.corpus import CACHE, CORPUS
from agentzero.policy.scene import EVERY, SCENE, SCENE_DIM, load_scene
from agentzero.policy.tokens import calibrated, idm_pos_weight, job_files, quantized
from agentzero.refresh import ROOT

FRAME = np.dtype(
    [
        ("buttons", "<f2", (len(BUTTON_NAMES),)),
        ("sticks", "<f4", (4,)),
        ("gyro", "<f4", (3,)),
        ("mask", "?"),
    ]
)
"""A frame's targets in ``frames.bin``: the button probabilities, the raw
sticks, the gyro (bias removed) and whether the frame counts (in a wave)."""


def pack_dir(cache: Path) -> Path:
    """Where the pack of a token cache (``.cache/corpus/<idm run>``) goes."""
    return cache.parent / f"stream-{cache.name}"


def index_jobs(cache: Path, corpus: Path) -> list[str]:
    """The labelled jobs (``<video id>/job-NN``) the corpus's index lists
    now (dives marked since the labelling left out), in the order
    :func:`~agentzero.policy.tokens.corpus_tracks` reads them."""
    listed = {
        f"{job['id']}/job-{job['job']:02d}"
        for job in read_segments(corpus / "segments.jsonl")
    }
    return [
        name
        for path in job_files(cache)
        if (name := f"{path.parent.name}/{path.stem}") in listed
    ]


def read_into(fd: int, array: np.ndarray, offset: int) -> None:
    """Fill the contiguous ``array`` with the file's bytes from ``offset``."""
    view = memoryview(array.reshape(-1).view(np.uint8))
    while view:
        if hasattr(os, "preadv"):
            count = os.preadv(fd, [view], offset)
        else:  # Windows; each worker owns its descriptors, so seeking is safe
            os.lseek(fd, offset, os.SEEK_SET)
            count = os.readinto(fd, view)
        if count <= 0:
            raise EOFError(f"the pack ends before byte {offset}")
        view, offset = view[count:], offset + count


def pack(
    cache: Path,
    names: list[str],
    pos_weight: np.ndarray,
    out: Path,
    scene: Path | None = None,
) -> None:
    """Write the jobs ``names`` (``<video id>/job-NN``, in this order) of the
    token cache ``cache``, and their scene features from ``scene``, into
    the pack ``out`` (see the module docs); the button probabilities
    :func:`~agentzero.policy.tokens.calibrated` with ``pos_weight``."""
    out.mkdir(parents=True, exist_ok=True)
    (out / "tracks.json").unlink(missing_ok=True)
    files = ["tokens.i8", "frames.bin"] + (["scene.i8"] if scene else [])
    sinks = {name: (out / name).open("wb") for name in files}
    tracks, token_steps, scene_steps = [], [], []
    started = time.time()
    try:
        for n, name in enumerate(names, 1):
            data = np.load(cache / f"{name}.npz")
            first = int(np.argmax(data["valid"]))
            tokens, step = quantized(data["tokens"], first)
            sinks["tokens.i8"].write(tokens.numpy().tobytes())
            token_steps.append(step.numpy())
            record = np.zeros(len(tokens), FRAME)
            record["buttons"] = calibrated(data["button_probs"], pos_weight)
            record["sticks"] = data["sticks"]
            record["gyro"] = data["gyro"]
            record["mask"] = data["in_wave"]
            sinks["frames.bin"].write(record.tobytes())
            if scene:
                features, step = quantized(load_scene(scene, name, len(tokens)), 0)
                sinks["scene.i8"].write(features.numpy().tobytes())
                scene_steps.append(step.numpy())
            counted = record["mask"]
            tracks.append(
                {
                    "name": name,
                    "frames": len(tokens),
                    "first": first,
                    "counted": int(counted.sum()),
                    "pressed": record["buttons"][counted]
                    .astype(np.float64)
                    .sum(0)
                    .tolist(),
                }
            )
            if n % 100 == 0:
                print(
                    f"packed {n}/{len(names)} jobs ({time.time() - started:.0f} s)",
                    flush=True,
                )
    finally:
        for sink in sinks.values():
            sink.close()
    steps = {"tokens": np.stack(token_steps)}
    if scene:
        steps["scene"] = np.stack(scene_steps)
    np.savez(out / "scales.npz", **steps)
    (out / "tracks.json").write_text(
        json.dumps({"scene": scene is not None, "tracks": tracks}) + "\n"
    )
    size = sum((out / name).stat().st_size for name in files)
    print(
        f"packed {len(names)} jobs into {out}: {size / 1e9:.1f} GB in "
        f"{time.time() - started:.0f} s",
        flush=True,
    )


def ensure_pack(cache: Path, corpus: Path, scene: Path | None) -> Path:
    """The pack of every labelled job the index lists, (re)built when
    missing, when that list has changed, or when it lacks the wanted scene
    features. The button probabilities are calibrated for the IDM of
    ``runs/<the cache's name>`` (as ``agentzero-policy-tokens`` does)."""
    out = pack_dir(cache)
    names = index_jobs(cache, corpus)
    meta_file = out / "tracks.json"
    if meta_file.is_file():
        meta = json.loads(meta_file.read_text())
        if [t["name"] for t in meta["tracks"]] == names and (
            meta["scene"] or scene is None
        ):
            return out
    print(f"packing {len(names)} jobs of {cache} into {out}", flush=True)
    pack(cache, names, idm_pos_weight(ROOT / "runs" / cache.name), out, scene)
    return out


CELLS_FILES = ("cells.i8", "cells.json", "cells-scales.npy")
"""The grid cells beside a pack (:func:`pack_cells`)."""


def pack_cells(pack: Path, cells: Path) -> None:
    """Write beside ``pack`` the IDM's grid cells of its jobs that ``cells``
    holds (:func:`~agentzero.policy.tokens.load_cells`: each token's
    frame's cells), int8 with a step per job and number
    (``cells-scales.npy``), and ``cells.json``: those jobs with their first
    row in ``cells.i8``."""
    from agentzero.policy.tokens import load_cells

    meta = json.loads((pack / "tracks.json").read_text())
    jobs, steps, row, width = [], [], 0, 0
    started = time.time()
    partial = pack / "cells.i8.part"
    with partial.open("wb") as sink:
        for t in meta["tracks"]:
            if not (cells / f"{t['name']}.npz").is_file():
                continue
            values = load_cells(cells, t["name"], t["frames"])
            quant, step = quantized(values, t["first"])
            sink.write(quant.numpy().tobytes())
            steps.append(step.numpy())
            jobs.append({"name": t["name"], "row": row, "frames": t["frames"]})
            row += t["frames"]
            width = values.shape[1]
    partial.replace(pack / "cells.i8")
    np.save(pack / "cells-scales.npy", np.stack(steps) if steps else np.zeros((0, 0)))
    (pack / "cells.json").write_text(json.dumps({"width": width, "jobs": jobs}) + "\n")
    print(
        f"packed the cells of {len(jobs)} jobs ({row} frames) in {time.time() - started:.0f} s",
        flush=True,
    )


def ensure_cells(pack: Path, cells: Path) -> None:
    """The pack's cells (:func:`pack_cells`), written again when the jobs
    with cells in ``cells`` are not the ones packed."""
    meta = json.loads((pack / "tracks.json").read_text())
    have = [t["name"] for t in meta["tracks"] if (cells / f"{t['name']}.npz").is_file()]
    done = pack / "cells.json"
    if (
        done.is_file()
        and [j["name"] for j in json.loads(done.read_text())["jobs"]] == have
    ):
        return
    pack_cells(pack, cells)


class StreamWindows(Dataset):
    """Windows of a pack's jobs (those in ``names``, all for None) with the
    actions ``lead`` frames later, as
    :class:`~agentzero.policy.tokens.TokenWindows` gives them, a batch an
    item: indexed with a list of window numbers (a ``BatchSampler`` as the
    DataLoader's sampler, ``batch_size=None``). The tokens stay int8 with
    each window's steps (``token_scale``); with ``extra``, the targets
    (``mask``, ``buttons``, ``sticks``, ``gyro``, ``weight``) run ``extra``
    frames past the window (``--chunk``; none past the job's end); with
    ``scene`` the scene
    samples the window's frames read (``scene``, int8, with
    ``scene_scale``) and which one each frame reads (``scene_index``):
    :func:`to_float` makes them what ``TokenWindows`` gives. With
    ``weights`` (per job, float ``[frames]``, e.g. advantage weights from
    :mod:`agentzero.policy.value`), each target frame's weight in the loss
    (``weight``; 1 for a job without)."""

    def __init__(
        self,
        pack: Path,
        names: set[str] | None,
        length: int,
        lead: int,
        turn_coef: np.ndarray,
        min_context: int = 0,
        scene: bool = False,
        weights: dict[str, np.ndarray] | None = None,
        extra: int = 0,
        cells: bool = False,
    ):
        if lead < 1:
            raise ValueError("lead must be at least 1: the frames would show it")
        meta = json.loads((pack / "tracks.json").read_text())
        if scene and not meta["scene"]:
            raise ValueError(f"{pack} holds no scene features")
        frames = np.array([t["frames"] for t in meta["tracks"]], np.int64)
        samples = (frames + EVERY - 1) // EVERY
        chosen = [
            k
            for k, t in enumerate(meta["tracks"])
            if names is None or t["name"] in names
        ]
        self.pack = pack
        self.names = [meta["tracks"][k]["name"] for k in chosen]
        self.length, self.lead, self.min_context = length, lead, min_context
        self.turn_coef = np.asarray(turn_coef, np.float32)
        self.offset = np.concatenate([[0], np.cumsum(frames)])[chosen]
        self.scene_offset = np.concatenate([[0], np.cumsum(samples)])[chosen]
        self.first = np.array([meta["tracks"][k]["first"] for k in chosen], np.int64)
        self.counts = np.maximum(0, frames[chosen] - self.first - length - lead + 1)
        self.ends = np.cumsum(self.counts)
        steps = np.load(pack / "scales.npz")
        self.token_scale = steps["tokens"][chosen].astype(np.float32)
        self.width = self.token_scale.shape[1]
        self.scene_scale = steps["scene"][chosen].astype(np.float32) if scene else None
        self.counted = sum(meta["tracks"][k]["counted"] for k in chosen)
        self.pressed = np.sum([meta["tracks"][k]["pressed"] for k in chosen], 0)
        self.weights = [weights.get(n) for n in self.names] if weights else None
        self.frames = frames[chosen]
        self.extra = extra
        self.files = None
        self.cell_row = self.cell_scale = None
        if cells:  # (pack_cells)
            packed = json.loads((pack / "cells.json").read_text())
            where = {j["name"]: (k, j["row"]) for k, j in enumerate(packed["jobs"])}
            missing = [n for n in self.names if n not in where]
            if missing:
                raise ValueError(
                    f"{len(missing)} chosen jobs have no cells in {pack} ({missing[0]}, ...)"
                )
            scales = np.load(pack / "cells-scales.npy")
            self.cell_row = np.array([where[n][1] for n in self.names], np.int64)
            self.cell_scale = scales[[where[n][0] for n in self.names]].astype(
                np.float32
            )
            self.cell_width = int(packed["width"])

    def __len__(self) -> int:
        return int(self.ends[-1]) if len(self.ends) else 0

    def rates(self) -> torch.Tensor:
        """float ``[22]``: each button's pressed share (mean probability)
        over the counted frames, as
        :func:`~agentzero.policy.tokens.token_rates` gives it."""
        return torch.as_tensor(self.pressed / max(self.counted, 1), dtype=torch.float32)

    def __getstate__(self) -> dict:
        # Each worker opens the files itself
        return self.__dict__ | {"files": None}

    def __getitem__(self, indices) -> dict[str, torch.Tensor]:
        if self.files is None:
            flags = os.O_RDONLY | getattr(os, "O_BINARY", 0)  # no CRLF on Windows
            self.files = {
                name: os.open(self.pack / name, flags)
                for name in ("tokens.i8", "frames.bin", "scene.i8", "cells.i8")
                if (name != "scene.i8" or self.scene_scale is not None)
                and (name != "cells.i8" or self.cell_row is not None)
            }
        index = np.asarray(indices, np.int64)
        k = np.searchsorted(self.ends, index, side="right")
        start = self.first[k] + index - (self.ends[k] - self.counts[k])
        b, t = len(index), self.length
        tokens = np.empty((b, t, self.width), np.int8)
        record = np.zeros((b, t + self.extra), FRAME)
        for i in range(b):
            frame = int(self.offset[k[i]] + start[i])
            read_into(self.files["tokens.i8"], tokens[i], frame * self.width)
            # (the targets after the window, --chunk's, stop at the job's end)
            count = min(t + self.extra, int(self.frames[k[i]] - start[i] - self.lead))
            read_into(
                self.files["frames.bin"],
                record[i, :count],
                (frame + self.lead) * FRAME.itemsize,
            )
        mask = record["mask"].copy()
        mask[:, : max(0, self.min_context - 1)] = False
        weight = None
        if self.weights is not None:
            weight = np.ones((b, t + self.extra), np.float32)
            for i in range(b):
                if (w := self.weights[k[i]]) is not None:
                    first = start[i] + self.lead
                    part = w[first : first + t + self.extra]
                    weight[i, : len(part)] = part
        batch = {
            "tokens": torch.from_numpy(tokens),
            "token_scale": torch.from_numpy(self.token_scale[k]),
            "mask": torch.from_numpy(mask),
            "buttons": torch.from_numpy(np.ascontiguousarray(record["buttons"])),
            "sticks": torch.from_numpy(np.ascontiguousarray(record["sticks"])),
            "gyro": torch.from_numpy(np.ascontiguousarray(record["gyro"])),
            "turn_coef": torch.from_numpy(np.repeat(self.turn_coef[None], b, 0)),
        }
        if weight is not None:
            batch["weight"] = torch.from_numpy(weight)
        if self.cell_row is not None:
            cells = np.empty((b, t, self.cell_width), np.int8)
            for i in range(b):
                row = int(self.cell_row[k[i]] + start[i])
                read_into(self.files["cells.i8"], cells[i], row * self.cell_width)
            batch["cells"] = torch.from_numpy(cells)
            batch["cell_scale"] = torch.from_numpy(self.cell_scale[k])
        if self.scene_scale is not None:
            first = start // EVERY
            rows = (start + t - 1) // EVERY - first + 1
            scene = np.empty((b, t // EVERY + 2, SCENE_DIM), np.int8)
            for i in range(b):
                read_into(
                    self.files["scene.i8"],
                    scene[i, : rows[i]],
                    int(self.scene_offset[k[i]] + first[i]) * SCENE_DIM,
                )
            batch |= {
                "scene": torch.from_numpy(scene),
                "scene_index": torch.from_numpy(
                    (start[:, None] + np.arange(t)) // EVERY - first[:, None]
                ),
                "scene_scale": torch.from_numpy(self.scene_scale[k]),
            }
        return batch


def to_float(batch: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    """A :class:`StreamWindows` batch (on the GPU) as ``TokenWindows``'
    batches are: float tokens, and each frame's scene features."""
    out = dict(batch)
    out["tokens"] = out.pop("tokens").float() * out.pop("token_scale")[:, None]
    if "cells" in out:
        out["cells"] = out.pop("cells").float() * out.pop("cell_scale")[:, None]
    if "scene" in out:
        scene, index = out.pop("scene"), out.pop("scene_index")
        rows = torch.arange(len(scene), device=scene.device)[:, None]
        out["scene"] = scene[rows, index].float() * out.pop("scene_scale")[:, None]
    return out


def main() -> None:
    """Command line entry point: build the pack (if not current)."""
    parser = argparse.ArgumentParser(description="Pack the corpus's tokens.")
    parser.add_argument("--cache", type=Path, default=CACHE / "v4")
    parser.add_argument("--corpus-dir", type=Path, default=CORPUS)
    parser.add_argument("--scene", type=Path, help=f"scene features, e.g. {SCENE}")
    args = parser.parse_args()
    print(ensure_pack(args.cache, args.corpus_dir, args.scene))


if __name__ == "__main__":
    main()
