"""The state encoder's patch features as a coarse grid: where things are on
screen, for the event policy (``event_train --spatial``).

The event policy reads the state encoder's state, one pooled vector a
frame, and the slots the class map makes (which see few Salmonids). The
Counter-Strike behavioural cloning agent (Pearce and Zhu 2021) instead
keeps a spatial feature map (EfficientNet cut early, 18 x 10 x 112, into
a ConvLSTM), since where things lie in the picture matters. Here, per
store frame (448 x 252 at 10 Hz):

- the frame encoder's 18 x 32 patch tokens (:data:`~agentzero.state.model.WIDTH`
  numbers each) averaged 2 x 2 into a :data:`GRID` of 9 x 16 cells;
- each cell's vector reduced to :data:`CHANNELS` numbers by a PCA fitted
  on the training jobs' cells (:class:`Basis`; centred, each component
  scaled to unit variance);
- kept as int8 (``round(z * SCALE)``, clipped at ±127: ±4 standard
  deviations in steps of 1/32), 4.6 KB a frame, 11 GB for Azu's 627
  stored jobs.

The grid of every entry lives in one file (:class:`Pack`): ``pack.npy``
(int8 ``[frames, 9, 16, CHANNELS]``, memory-mapped), ``index.json`` (each
entry's first row and frame count, as the feature cache names entries:
``<video id>/job-NN``, ``sessions/<session>/<stem>``, ``replay/<session>``
for a replayed session's first segment) and ``basis.npz``. It is filled
entry by entry (``done.txt`` lists those written), so a build stopped
anywhere goes on where it was. Frame ``k`` of an entry is store frame
``k``, as in the feature cache (:mod:`agentzero.policy.objects`).

:class:`SpatialNet` is what the policy reads the grid with: the grid and
three coordinate channels (each cell's centre right and down of the
crosshair, which sits at the screen's centre, and its distance from it),
a 1 x 1 convolution, a 3 x 3 one and a strided 3 x 3 one (to 5 x 8),
flattened, so the last layer's weights are the cells' own, into a linear
map to the transformer's width that starts at zero. The PCA rides in its
buffers, so live play makes the same grid from the encoder's patches.

Usage::

    uv run python -m agentzero.policy.spatial fit --checkpoint runs/state/v6/best.pt
        --names runs/policy/ev3/args.json --out runs/events/spatial/v6
    uv run python -m agentzero.policy.spatial build --checkpoint runs/state/v6/best.pt
        --like runs/events/features/v6 --out runs/events/spatial/v6
        [--replays DATASET/bot-2026-09-30_20-51-18]
"""

import argparse
import json
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

GRID = (9, 16)
"""Cells of the grid (rows, columns): the 18 x 32 patches averaged 2 x 2."""

CHANNELS = 32
"""Numbers a cell keeps (the PCA's components)."""

SCALE = 32.0
"""int8 steps per standard deviation of a component."""

SAMPLE_EVERY = 10
"""Store frames between two the PCA reads (one a second)."""

WIDTH = 64
"""Channels of :class:`SpatialNet`'s convolutions."""


@dataclass
class Basis:
    """A PCA of the cells' vectors: ``z = (cell - mean) @ components.T / std``."""

    mean: np.ndarray
    """float32 ``[features]``."""
    components: np.ndarray
    """float32 ``[channels, features]``, orthonormal rows, largest first."""
    std: np.ndarray
    """float32 ``[channels]``: each component's standard deviation."""
    explained: float = float("nan")
    """The share of the cells' variance the components keep."""

    def save(self, path: Path, **extra) -> None:
        np.savez(
            path,
            mean=self.mean,
            components=self.components,
            std=self.std,
            explained=np.float32(self.explained),
            **extra,
        )

    @classmethod
    def load(cls, path: Path) -> Basis:
        d = np.load(path)
        return cls(d["mean"], d["components"], d["std"], float(d["explained"]))


def pooled(patches: torch.Tensor, grid: tuple[int, int] = GRID) -> torch.Tensor:
    """Patch tokens ``[n, rows, cols, features]`` averaged into ``grid``:
    float32 ``[n, *grid, features]``."""
    x = patches.float().permute(0, 3, 1, 2)
    return F.adaptive_avg_pool2d(x, grid).permute(0, 2, 3, 1)


def quantize(z: torch.Tensor) -> torch.Tensor:
    """Unit-variance values as the pack keeps them: int8 ``round(z *
    SCALE)``, clipped at ±127."""
    return (z * SCALE).round().clamp(-127, 127).to(torch.int8)


def project(cells: torch.Tensor, mean, components, std) -> torch.Tensor:
    """Cells ``[..., features]`` through the PCA (tensors on their
    device): ``[..., channels]``, unit variance."""
    return ((cells - mean) @ components.T) / std


def fit_basis(samples: np.ndarray, channels: int = CHANNELS) -> Basis:
    """The PCA of cell vectors ``[n, features]`` (float64 covariance)."""
    x = samples.astype(np.float64)
    mean = x.mean(0)
    cov = np.cov(x - mean, rowvar=False)
    values, vectors = np.linalg.eigh(cov)
    order = np.argsort(values)[::-1][:channels]
    kept = np.maximum(values[order], 1e-12)
    return Basis(
        mean=mean.astype(np.float32),
        components=vectors[:, order].T.astype(np.float32),
        std=np.sqrt(kept).astype(np.float32),
        explained=float(kept.sum() / max(values.sum(), 1e-12)),
    )


class Pack:
    """The grids of many entries in one memory-mapped file (see the module
    docs): ``rows(name)`` is an entry's first row and frame count."""

    def __init__(self, folder: Path, mode: str = "r"):
        self.folder = Path(folder)
        meta = json.loads((self.folder / "index.json").read_text())
        self.grid = tuple(meta["grid"])
        self.channels = int(meta["channels"])
        self.scale = float(meta["scale"])
        self.checkpoint = meta.get("checkpoint", "")
        self.entries = {k: (int(a), int(n)) for k, (a, n) in meta["entries"].items()}
        self.data = np.load(self.folder / "pack.npy", mmap_mode=mode)
        self.basis = Basis.load(self.folder / "basis.npz")

    def __contains__(self, name: str) -> bool:
        return name in self.entries

    def done(self) -> set[str]:
        """The entries written (``done.txt``)."""
        path = self.folder / "done.txt"
        return set(path.read_text().split()) if path.is_file() else set()

    def rows(self, name: str, need: int) -> np.ndarray:
        """int64 ``[need]``: the pack's row of each of an entry's ``need``
        store frames (the last repeated where the entry is short, as
        :func:`~agentzero.policy.objects.load_features` pads)."""
        first, count = self.entries[name]
        return first + np.minimum(np.arange(need), count - 1)

    def read(self, rows: np.ndarray) -> np.ndarray:
        """int8 ``[len(rows), *grid, channels]``: the grids of ``rows``."""
        return np.ascontiguousarray(self.data[rows])


class Packs:
    """Several packs made with one basis (Azu's jobs' and the other
    players', say) read as one, their rows numbered on from one pack to
    the next."""

    def __init__(self, folders: list[Path]):
        self.packs = [Pack(f) for f in folders]
        first = self.packs[0]
        for other in self.packs[1:]:
            same = other.grid == first.grid and other.channels == first.channels
            if not same or not np.array_equal(
                other.basis.components, first.basis.components
            ):
                raise ValueError(f"{other.folder} was made with another grid or basis")
        self.grid, self.channels, self.basis = first.grid, first.channels, first.basis
        self.starts = np.cumsum([0] + [len(p.data) for p in self.packs])

    def __contains__(self, name: str) -> bool:
        return any(name in p for p in self.packs)

    def rows(self, name: str, need: int) -> np.ndarray:
        for start, pack in zip(self.starts, self.packs):
            if name in pack:
                return start + pack.rows(name, need)
        raise KeyError(name)

    def read(self, rows: np.ndarray) -> np.ndarray:
        out = np.empty((len(rows), *self.grid, self.channels), np.int8)
        for k, pack in enumerate(self.packs):
            a, b = self.starts[k], self.starts[k + 1]
            chosen = (rows >= a) & (rows < b)
            if chosen.any():
                out[chosen] = pack.data[rows[chosen] - a]
        return out


def open_packs(folders) -> Pack | Packs:
    """The pack of a folder, or of several (:class:`Packs`) read as one."""
    folders = [folders] if isinstance(folders, (str, Path)) else list(folders)
    return Pack(folders[0]) if len(folders) == 1 else Packs(folders)


def create_pack(
    folder: Path,
    entries: dict[str, int],
    basis: Basis,
    checkpoint: str,
    grid: tuple[int, int] = GRID,
) -> None:
    """A new pack for ``entries`` (name -> store frames), its file
    allocated (sparse until written) and its index written."""
    folder.mkdir(parents=True, exist_ok=True)
    offsets, total = {}, 0
    for name, frames in entries.items():
        offsets[name] = [total, int(frames)]
        total += int(frames)
    channels = len(basis.std)
    np.lib.format.open_memmap(
        folder / "pack.npy", "w+", np.int8, (total, *grid, channels)
    ).flush()
    basis.save(folder / "basis.npz")
    meta = {
        "grid": list(grid),
        "channels": channels,
        "scale": SCALE,
        "checkpoint": checkpoint,
        "explained": basis.explained,
        "entries": offsets,
    }
    (folder / "index.json").write_text(json.dumps(meta) + "\n")


def coordinates(grid: tuple[int, int]) -> torch.Tensor:
    """float ``[3, rows, cols]``: each cell's centre right and down of the
    crosshair (the screen's centre) in half screens, and its distance."""
    rows, cols = grid
    y = (torch.arange(rows) + 0.5) / rows * 2 - 1
    x = (torch.arange(cols) + 0.5) / cols * 2 - 1
    y, x = torch.meshgrid(y, x, indexing="ij")
    return torch.stack([x, y, torch.hypot(x, y)])


def as_input(grid: torch.Tensor, pool: tuple[int, int] | None) -> torch.Tensor:
    """A grid ``[..., rows, cols, channels]`` (int8 or floats) as unit-variance
    floats ``[n, channels, rows, cols]``, averaged into ``pool`` cells first
    when given (a coarser grid from the same pack)."""
    x = grid.reshape(-1, *grid.shape[-3:])
    x = x.float() / SCALE if grid.dtype == torch.int8 else x.float()
    x = x.permute(0, 3, 1, 2)
    if pool is not None and tuple(x.shape[-2:]) != tuple(pool):
        x = F.adaptive_avg_pool2d(x, pool)
    return x


class SpatialNet(nn.Module):
    """The grid ``[..., rows, cols, channels]`` (int8 as the pack keeps it,
    or unit-variance floats) -> ``[..., d_model]`` (see the module docs);
    zero at first, as the event policy's other inputs. ``pool`` averages the
    grid into fewer cells first (9 x 16 from the full 18 x 32); a grid of
    more than 9 rows is strided once more, so the flattened map is 5 x 8
    either way."""

    def __init__(
        self,
        channels: int,
        grid: tuple[int, int],
        d_model: int,
        width: int = WIDTH,
        features: int = 384,
        pool: tuple[int, int] | None = None,
    ):
        super().__init__()
        self.pool = tuple(pool) if pool else None
        rows, cols = self.pool or grid
        self.register_buffer("coords", coordinates((rows, cols)), persistent=False)
        self.net = nn.Sequential(
            nn.Conv2d(channels + 3, width, 1),
            nn.GELU(),
            nn.Conv2d(width, width, 3, padding=1),
            nn.GELU(),
            nn.Conv2d(width, width, 3, stride=2, padding=1),
            nn.GELU(),
        )
        rows, cols = (rows + 1) // 2, (cols + 1) // 2
        self.down = None
        if rows > 5:  # the full grid: once more, to the 9 x 16 grid's 5 x 8
            self.down = nn.Sequential(
                nn.Conv2d(width, width, 3, stride=2, padding=1), nn.GELU()
            )
            rows, cols = (rows + 1) // 2, (cols + 1) // 2
        flat = width * rows * cols
        self.norm = nn.LayerNorm(flat)
        self.out = nn.Linear(flat, d_model)
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)
        # The PCA the grid is made with (live play applies it to the patches)
        self.register_buffer("mean", torch.zeros(features))
        self.register_buffer("components", torch.zeros(channels, features))
        self.register_buffer("std", torch.ones(channels))

    def set_basis(self, basis: Basis) -> None:
        """Keep the PCA (:class:`Basis`) the grids were made with."""
        for name in ("mean", "components", "std"):
            getattr(self, name).copy_(torch.from_numpy(getattr(basis, name)))

    def grid_of(self, patches: torch.Tensor, grid: tuple[int, int]) -> torch.Tensor:
        """int8 ``[n, *grid, channels]`` from patch tokens ``[n, rows, cols,
        features]``, as the pack holds them."""
        z = project(pooled(patches, grid), self.mean, self.components, self.std)
        return quantize(z)

    def forward(self, grid: torch.Tensor) -> torch.Tensor:
        lead = grid.shape[:-3]
        x = as_input(grid, self.pool)
        x = torch.cat([x, self.coords.to(x.dtype).expand(len(x), -1, -1, -1)], 1)
        h = self.net(x)
        if self.down is not None:
            h = self.down(h)
        return self.out(self.norm(h.flatten(1))).reshape(*lead, -1)


AIM_FRAMES = 12
"""Frames ahead (0.4 s at 30 fps) whose crosshair the aim head places."""

AIM_SIGMA_PX = 20.0
"""The aim target's spread, in pixels at 640 x 360 (a cell of the full
grid)."""

SCREEN = (360.0, 640.0)
"""The picture the camera's turn is measured on (pixels, height and
width)."""


def aim_offsets(turn: np.ndarray, frames: int = AIM_FRAMES) -> np.ndarray:
    """float32 ``[F, 2]``: where the crosshair will be ``frames`` frames
    after each frame, in that frame's picture (pixels right and down of the
    centre at 640 x 360), from the camera's turn ``[F, 2]`` (pixels a frame,
    the picture's shift): minus the turns of the frames after it; NaN where
    the track ends first or a turn is unknown."""
    turn = np.asarray(turn, np.float64)
    total = np.cumsum(np.vstack([np.zeros((1, 2)), turn]), 0)
    out = np.full(turn.shape, np.nan)
    n = len(turn) - frames
    if n > 0:
        out[:n] = -(total[frames + 1 : frames + 1 + n] - total[1 : 1 + n])
    return out.astype(np.float32)


class AimHead(nn.Module):
    """Where the crosshair will be :data:`AIM_FRAMES` frames on, over the
    grid's cells (the spatial aim target): each cell's logit is its
    features (a 1 x 1 and a 3 x 3 convolution of the grid and its
    coordinates) against a query from the transformer's state, plus a prior
    of the cell alone. The expected offset (cells right and down of the
    crosshair) and the features there, read with the cells' probabilities,
    go on to the camera turn's head through a linear map that starts at
    zero (``turn``: ``[..., 2, bins]`` logits to add)."""

    def __init__(
        self,
        channels: int,
        grid: tuple[int, int],
        state: int,
        turn_bins: int,
        width: int = WIDTH,
        pool: tuple[int, int] | None = None,
    ):
        super().__init__()
        self.pool = tuple(pool) if pool else None
        rows, cols = self.grid = self.pool or tuple(grid)
        self.register_buffer("coords", coordinates((rows, cols)), persistent=False)
        y, x = torch.meshgrid(
            torch.arange(rows) + 0.5 - rows / 2,
            torch.arange(cols) + 0.5 - cols / 2,
            indexing="ij",
        )
        self.register_buffer(
            "offsets", torch.stack([x, y], -1).reshape(-1, 2), persistent=False
        )
        self.cell_px = (SCREEN[1] / cols, SCREEN[0] / rows)
        self.cells = nn.Sequential(
            nn.Conv2d(channels + 3, width, 1),
            nn.GELU(),
            nn.Conv2d(width, width, 3, padding=1),
            nn.GELU(),
        )
        self.query = nn.Linear(state, width)
        self.prior = nn.Conv2d(width, 1, 1)
        self.turn = nn.Linear(2 + width, 2 * turn_bins)
        nn.init.zeros_(self.turn.weight)
        nn.init.zeros_(self.turn.bias)
        self.turn_bins = turn_bins

    def forward(self, grid: torch.Tensor, states: torch.Tensor) -> dict:
        """``grid`` ``[..., rows, cols, channels]`` and ``states`` ``[...,
        width]`` -> ``aim`` (logits ``[..., cells]``), ``offset`` (``[...,
        2]``, cells) and ``turn`` (``[..., 2, bins]``)."""
        lead = states.shape[:-1]
        x = as_input(grid, self.pool)
        x = torch.cat([x, self.coords.to(x.dtype).expand(len(x), -1, -1, -1)], 1)
        f = self.cells(x)
        q = self.query(states.reshape(-1, states.shape[-1]).to(f.dtype))
        logits = torch.einsum("nwrc,nw->nrc", f, q) / f.shape[1] ** 0.5
        logits = (logits + self.prior(f)[:, 0]).flatten(1)
        p = torch.softmax(logits.float(), -1)
        offset = p @ self.offsets
        there = torch.einsum("nk,nwk->nw", p.to(f.dtype), f.flatten(2))
        turn = self.turn(torch.cat([offset.to(there.dtype), there], -1))
        return {
            "aim": logits.reshape(*lead, -1),
            "offset": offset.reshape(*lead, 2),
            "turn": turn.reshape(*lead, 2, self.turn_bins),
        }

    def target(self, offset_px: torch.Tensor) -> torch.Tensor:
        """The soft target ``[..., cells]`` of aim offsets ``[..., 2]``
        (pixels; NaN rows give zeros): a Gaussian of :data:`AIM_SIGMA_PX`
        around the point, over the cells, the point held a cell beyond the
        grid's edge."""
        scale = offset_px.new_tensor(self.cell_px)
        rows, cols = self.grid
        bound = offset_px.new_tensor([cols / 2 + 1, rows / 2 + 1])
        point = torch.maximum(torch.minimum(offset_px / scale, bound), -bound)
        sigma = AIM_SIGMA_PX / scale
        d = (self.offsets.to(point.dtype) - point[..., None, :]) / sigma
        w = torch.exp(-0.5 * (d**2).sum(-1))
        w = w / w.sum(-1, keepdim=True).clamp(min=1e-12)
        return torch.nan_to_num(w, nan=0.0)


# ------------------------------------------------------------------ building


def load_encoder(checkpoint: Path, device: torch.device):
    """The state encoder in eval mode."""
    from agentzero.state.model import load_checkpoint

    model, _ = load_checkpoint(checkpoint, device)
    return model.eval()


@torch.no_grad()
def grid_cells(
    model, frames: torch.Tensor, device: torch.device, grid: tuple[int, int] = GRID
) -> torch.Tensor:
    """uint8 frames ``[n, 3, 252, 448]`` -> their cells, float32 ``[n,
    *grid, features]`` on ``device`` (the patches pooled into ``grid``; the
    full 18 x 32 keeps every patch)."""
    x = frames.to(device, non_blocking=True)[None]
    with torch.autocast(device.type, torch.bfloat16):
        _, patches = model.encode_frames(x)
    return pooled(patches[0], grid)


def entry_chunks(name: str, store: Path, corpus: Path, jobs: dict, replays: dict):
    """An entry's store frames in chunks (``uint8 [n, 3, 252, 448]``): from
    the store when it holds the entry, else a corpus job decoded from its
    video, else a replayed session's first segment."""
    from agentzero.policy.objects import job_chunks, store_chunks

    if (store / name / "frames.mp4").is_file():
        return store_chunks(store / name)
    if name in jobs:
        return job_chunks(corpus, jobs[name])
    if name in replays:
        return replay_chunks(replays[name])
    raise FileNotFoundError(f"no frames for {name}")


def replay_chunks(session: Path, chunk: int = 32):
    """A session's first segment at the store's rate, as the event
    evaluation's replays read it (:func:`~agentzero.policy.event_eval.video_inputs`):
    frames ``0, 3, 6, ...`` of the recorded file at 448 x 252."""
    from torchcodec.decoders import VideoDecoder

    from agentzero.data.dataset import decodable_frames
    from agentzero.data.session import load_session
    from agentzero.state.signals import small
    from agentzero.state.store import EVERY

    segment = load_session(session).segments[0]
    samples = (decodable_frames(segment) + EVERY - 1) // EVERY
    full = VideoDecoder(str(segment.source), dimension_order="NHWC", seek_mode="exact")
    for a in range(0, samples, chunk):
        index = (np.arange(a, min(samples, a + chunk)) * EVERY).tolist()
        pictures = np.stack([small(f) for f in full.get_frames_at(index).data.numpy()])
        yield torch.from_numpy(pictures).permute(0, 3, 1, 2).contiguous()


def feature_entries(features: Path) -> dict[str, int]:
    """Every entry of a feature cache and its store frames (its state's
    length), in name order."""
    out = {}
    for path in sorted(features.rglob("*.npz")):
        if path.name.startswith("."):
            continue
        name = path.relative_to(features).with_suffix("").as_posix()
        with np.load(path) as data:
            out[name] = len(data["state"])
    return out


def corpus_index(corpus: Path) -> dict:
    """The corpus's jobs by entry name."""
    from agentzero.corpus.store import read_segments

    return {
        f"{j['id']}/job-{j['job']:02d}": j
        for j in read_segments(corpus / "segments.jsonl", dives=True)
    }


def fit(args) -> None:
    """``fit``: the PCA of the cells of every ``--every``-th training job."""
    from agentzero.policy.objects import ahead, store_chunks

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = load_encoder(args.checkpoint, device)
    names = json.loads(args.names.read_text())["train_jobs"][:: args.every]
    rng = np.random.default_rng(0)
    samples = []
    began = time.time()
    for i, name in enumerate(names, 1):
        rows = []
        for chunk in ahead(store_chunks(args.store / name)):
            cells = grid_cells(model, chunk, device, tuple(args.grid))
            rows.append(cells[:: args.sample_every].reshape(-1, cells.shape[-1]))
        cells = torch.cat(rows).cpu().numpy()
        keep = rng.choice(len(cells), min(len(cells), args.cells), replace=False)
        samples.append(cells[keep])
        print(f"step {i}/{len(names)} {name}: {len(keep)} cells", flush=True)
    samples = np.concatenate(samples)
    count = len(samples)
    for channels in sorted({8, 12, 16, 24, 32, args.channels}):  # what each count keeps
        kept = fit_basis(samples, channels).explained
        print(f"{channels} components keep {kept:.1%} of the variance", flush=True)
    basis = fit_basis(samples, args.channels)
    args.out.mkdir(parents=True, exist_ok=True)
    basis.save(
        args.out / "basis.npz", fitted_on=np.array(names), grid=np.array(args.grid)
    )
    print(
        f"done; PCA of {count} cells of {len(names)} jobs: "
        f"{args.channels} components keep {basis.explained:.1%} of the variance "
        f"({time.time() - began:.0f} s); {args.out / 'basis.npz'}",
        flush=True,
    )


def build(args) -> None:
    """``build``: the pack of every entry of ``--like``'s feature cache and
    of the ``--replays`` sessions, resumed where it stopped."""
    from agentzero.policy.objects import ahead

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = load_encoder(args.checkpoint, device)
    basis = Basis.load(args.out / "basis.npz")
    replays = {f"replay/{Path(s).name}": Path(s) for s in args.replays}
    if not (args.out / "index.json").is_file():
        entries = {}
        for folder in args.like:  # every folder's entries, the first's first
            entries |= {
                k: v for k, v in feature_entries(folder).items() if k not in entries
            }
        for name, session in replays.items():
            cached = args.videos / f"{session.name}.npz"
            if cached.is_file():
                with np.load(cached) as data:
                    entries[name] = len(data["state"])
            else:
                from agentzero.data.dataset import decodable_frames
                from agentzero.data.session import load_session
                from agentzero.state.store import EVERY

                frames = decodable_frames(load_session(session).segments[0])
                entries[name] = (frames + EVERY - 1) // EVERY
        create_pack(args.out, entries, basis, str(args.checkpoint), tuple(args.grid))
        print(f"allocated a pack of {len(entries)} entries in {args.out}", flush=True)
    pack = Pack(args.out, "r+")
    net = SpatialNet(pack.channels, pack.grid, 1).to(device)
    net.set_basis(basis)
    jobs = corpus_index(args.corpus)
    done = pack.done()
    todo = [n for n in pack.entries if n not in done]
    print(f"{len(todo)} of {len(pack.entries)} entries to write", flush=True)
    log = (args.out / "done.txt").open("a")
    for i, name in enumerate(todo, 1):
        began = time.time()
        first, count = pack.entries[name]
        written = 0
        chunks = entry_chunks(name, args.store, args.corpus, jobs, replays)
        for chunk in ahead(chunks):
            cells = grid_cells(model, chunk, device, pack.grid)
            z = project(cells, net.mean, net.components, net.std)
            q = quantize(z).cpu().numpy()[: count - written]
            pack.data[first + written : first + written + len(q)] = q
            written += len(q)
            if written >= count:
                break
        if written < count:  # a short decode: the last frame repeated
            if written == 0:
                raise RuntimeError(f"{name}: no frames decoded")
            pack.data[first + written : first + count] = pack.data[first + written - 1]
        pack.data.flush()
        log.write(name + "\n")
        log.flush()
        seconds = time.time() - began
        print(
            f"step {i}/{len(todo)} {name}: {count} frames ({written} decoded), "
            f"{count / max(seconds, 1e-6):.0f} a second",
            flush=True,
        )
    size = pack.data.nbytes / 1e9
    print(f"done; {len(pack.entries)} entries, {size:.1f} GB in {args.out}", flush=True)


def main() -> None:
    """Command line entry point."""
    from agentzero.policy.corpus import CORPUS
    from agentzero.policy.objects import FEATURES
    from agentzero.state.store import STORE

    parser = argparse.ArgumentParser(description="The spatial grid's pack.")
    commands = parser.add_subparsers(dest="command", required=True)
    for name in ("fit", "build"):
        p = commands.add_parser(name)
        p.add_argument("--checkpoint", type=Path, required=True)
        p.add_argument("--out", type=Path, required=True)
        p.add_argument("--store", type=Path, default=STORE)
        p.add_argument("--corpus", type=Path, default=CORPUS)
        p.add_argument(
            "--grid", type=int, nargs=2, default=list(GRID), help="rows and columns"
        )
    f = commands.choices["fit"]
    f.add_argument(
        "--names", type=Path, required=True, help="an args.json with train_jobs"
    )
    f.add_argument("--every", type=int, default=12, help="every n-th training job")
    f.add_argument("--sample-every", type=int, default=SAMPLE_EVERY)
    f.add_argument("--cells", type=int, default=20000, help="cells kept a job")
    f.add_argument("--channels", type=int, default=CHANNELS)
    b = commands.choices["build"]
    b.add_argument(
        "--like",
        type=Path,
        nargs="+",
        required=True,
        help="the feature caches whose entries the pack holds",
    )
    b.add_argument("--replays", nargs="*", default=[], help="sessions replayed")
    b.add_argument(
        "--videos",
        type=Path,
        default=FEATURES.parent / "videos" / "v6",
        help="the replays' cached inputs (their frame counts)",
    )
    args = parser.parse_args()
    fit(args) if args.command == "fit" else build(args)


if __name__ == "__main__":
    main()
