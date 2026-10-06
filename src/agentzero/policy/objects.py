"""The state encoder's outputs as the event policy reads them: the game
state and the things on screen as slots.

The state encoder (:mod:`agentzero.state`) reads each 448 x 252 frame at
10 Hz. The event policy (:mod:`agentzero.policy.events`) takes two of its
outputs:

- **the state**: the temporal module's output at a frame's state slot
  (``WIDTH`` numbers, the vector its heads read), each frame with the
  frames before it in a window of up to the encoder's context, as live play
  computes it (:class:`~agentzero.state.live.LiveState`);
- **the objects**: its class map (each 14 x 14 patch's class, from the
  patch tokens) read as the player's named groups (:class:`GroupTable`: an
  encoder trained on the discovered clusters, v2d's 64, has them merged by
  ``groups.json``; one trained on the groups, v5, has them as they are),
  then cut into **slots** (:func:`frame_slots`): every connected blob of
  patches of one thing's group (:func:`group_kind`), its centre (``x``
  right and ``y`` down from the screen's centre, the crosshair's place, in
  half screens), the square root of its share of the screen, its distance
  to the crosshair and its mean confidence; the :data:`SLOTS` nearest the
  crosshair, nearest first. Beside them each group's **share** of the
  screen, the things' and the stuff's (inks, terrain) alike.

The class map is a weak object source (the encoder agent measured it right
on 42% of the object patches) and it knows only the groups named so far;
the slots make what the policy gets from it explicit, so that leaving them
out or shuffling them measures how much the policy's decisions rest on it.

Features are cached per store entry (``<out>/<video id>/job-NN.npz``,
``<out>/sessions/<session>/<stem>.npz``) with ``groups.json`` in ``<out>``:
the table used, pinned with the source file's SHA-1 (the named groups grow
as the player names more; a cache's slots never change underneath it). Entries come from the state store's frames
(:mod:`agentzero.state.store`, already at 448 x 252 and 10 Hz); corpus jobs
it lacks (``--jobs``) are decoded from the corpus's video as the store
decodes them (every third frame of the labeller's 30 fps times, the game's
picture, a box filter to 448 x 252). Frame ``k`` of an entry is frame ``3
k`` of the token cache (:func:`agentzero.policy.scene.scene_index`).

Usage::

    uv run python -m agentzero.policy.objects --checkpoint runs/state/v2d/best.pt
        [--out runs/events/features/v2d] [--store runs/state-store]
        [--entries NAME ...] [--jobs FILE] [--slots-only]
"""

import argparse
import hashlib
import json
import queue
import threading
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from scipy import ndimage

from agentzero.corpus import hud
from agentzero.corpus.store import read_segments
from agentzero.idm.predict import sample_times
from agentzero.policy.corpus import CORPUS
from agentzero.state.model import load_checkpoint
from agentzero.state.objectness import HUD_PATCHES
from agentzero.state.signals import FRAME, PATCH, small
from agentzero.state.store import EVERY, STORE

ROWS, COLS = FRAME[0] // PATCH, FRAME[1] // PATCH

FEATURES = STORE.parent / "events" / "features"
"""Default folder of the cached features (one per encoder run)."""

SLOTS = 12
"""Slots a frame keeps (the blobs nearest the crosshair)."""

SLOT_FEATURES = ("x", "y", "size", "distance", "confidence")
"""A slot's numbers after its group: centre (half screens from the
crosshair, right and down), square root of its screen share, distance to
the crosshair (``hypot(x, y)``) and mean confidence."""

MIN_CONFIDENCE = 0.4
"""Least probability of a patch's group for the patch to count as it."""

SIGNALS = ("hit_2s",)
"""The state encoder's heads the policy reads beside its state, as
probabilities, of those the checkpoint has: ``hit_2s``, the damage-taken
indicator coming on screen within 2 s (from v6)."""

THING_WORDS = (
    "salmonid", "smallfry", "chum", "cohock", "steelhead", "flyfish", "scrapper",
    "steel eel", "stinger", "maws", "drizzler", "fish stick", "flipper",
    "big shot", "cannon", "slammin", "lid", "goldie", "griller", "mudmouth",
    "chinook", "mothership", "snatcher", "cohozuna", "horrorboros",
    "megalodontia", "triumvirate", "missile", "bomb", "tower", "circle",
    "egg", "basket", "teammate", "player", "character", "geyser", "pipe",
)  # fmt: skip
"""Words that make a group a thing (slots): every Salmonid of Salmon Run
and their threats, the eggs, the basket, the players, geysers and pipes;
groups named otherwise (the inks, terrain, walls, water, the HUD, effects)
are stuff, which only the shares carry, as is any group named after ink or
terrain ("Salmonid ink", "some special terrain where geyser and mudmouth
can spawn"). A group named later (a relaxed pass's Maws, Big Shot's
cannon) is a thing as soon as its name holds one."""

THREAT_WORDS = (
    "steelhead", "flyfish", "scrapper", "steel eel", "stinger", "maws",
    "drizzler", "fish stick", "flipper", "big shot", "cannon", "slammin",
    "lid", "griller", "mudmouth", "missile", "bomb", "tower", "circle",
    "cohozuna", "horrorboros", "megalodontia", "triumvirate",
)  # fmt: skip
"""Words that make a thing a threat (the Boss and King Salmonids and what
they throw), for the evaluation's conditional readings."""

LESSER_WORDS = ("salmonid", "smallfry", "chum", "cohock", "snatcher", "goldie")
"""Words of the lesser Salmonids."""


def group_kind(name: str) -> str:
    """A group's kind by its name: ``threat``, ``lesser`` (Salmonids),
    ``egg``, ``basket``, ``teammate``, ``self`` (the player's own
    character), ``thing`` (another thing) or ``stuff``."""
    low = name.lower()
    words = low.replace("+", " ").split()
    if "ink" in words or "terrain" in words or not any(w in low for w in THING_WORDS):
        return "stuff"
    if any(w in low for w in THREAT_WORDS):
        return "threat"
    if any(w in low for w in LESSER_WORDS):
        return "lesser"
    if "own character" in low:
        return "self"
    if "egg" in low:
        return "egg"
    if "basket" in low:
        return "basket"
    if "teammate" in low or "player" in low:
        return "teammate"
    return "thing"


@dataclass
class GroupTable:
    """How an encoder's classes read as the named groups."""

    names: list[str]
    """The groups' names, in their order."""
    matrix: np.ndarray
    """float32 ``[classes + 1, groups + 1]``: each class's group (none
    first on both sides; a class in no group reads as none)."""

    @property
    def kinds(self) -> list[str]:
        return [group_kind(n) for n in self.names]

    def things(self) -> np.ndarray:
        """bool ``[groups + 1]``: the groups that make slots (none: no)."""
        return np.array([False] + [k != "stuff" for k in self.kinds])

    def to_json(self) -> dict:
        return {
            "groups": [
                {"name": n, "kind": k, "classes": np.flatnonzero(col[1:]).tolist()}
                for n, k, col in zip(self.names, self.kinds, self.matrix.T[1:])
            ]
        }


def group_table(classes: int, groups: list[dict]) -> GroupTable:
    """The table of an encoder with ``classes`` classes, from the groups of
    ``groups.json`` (``{name, clusters}`` each): the groups themselves when
    there are as many (an encoder trained on them), else the clusters each
    group merges (one trained on the clusters)."""
    matrix = np.zeros((classes + 1, len(groups) + 1), np.float32)
    matrix[0, 0] = 1
    if classes == len(groups):
        matrix[1:, 1:] = np.eye(classes)
    else:
        for g, group in enumerate(groups):
            for c in group["clusters"]:
                if c >= classes:
                    raise ValueError(f"cluster {c} of {group['name']} past {classes}")
                matrix[1 + c, 1 + g] = 1
        matrix[1:, 0] = matrix[1:, 1:].sum(1) == 0
    return GroupTable([g["name"] for g in groups], matrix)


def hud_mask() -> np.ndarray:
    """bool ``[ROWS, COLS]``: the patches under the HUD's corners."""
    out = np.zeros((ROWS, COLS), bool)
    for r, c in HUD_PATCHES:
        out[r, c] = True
    return out


HUD = hud_mask()
"""The patches under the HUD's corners, whose class the encoder never
learnt (its targets leave them unknown)."""


def frame_slots(
    group_map: np.ndarray,
    conf: np.ndarray,
    things: np.ndarray,
    groups: int,
    slots: int = SLOTS,
    min_conf: float = MIN_CONFIDENCE,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """One frame's slots and shares (see the module docs).

    Args:
        group_map: uint8 ``[ROWS, COLS]``, each patch's group (0 none).
        conf: uint8 ``[ROWS, COLS]``, its probability times 255.
        things: bool ``[groups + 1]``, :meth:`GroupTable.things`.
        groups: how many groups.
        slots: slots kept.
        min_conf: a patch's least probability.

    Returns:
        ``slot_group`` int8 ``[slots]`` (the group, -1 for an empty slot),
        ``slot_box`` float32 ``[slots, 5]`` (:data:`SLOT_FEATURES`) and
        ``shares`` float32 ``[groups]``.
    """
    sure = (conf >= round(min_conf * 255)) & ~HUD
    kept = np.where(sure, group_map, 0)
    shares = np.bincount(kept.ravel(), minlength=groups + 1)[1:] / sure.size
    blobs = []
    for g in np.unique(kept):
        if g == 0 or not things[g]:
            continue
        labels, count = ndimage.label(kept == g)
        for k in range(1, count + 1):
            rows, cols = np.nonzero(labels == k)
            w = conf[rows, cols].astype(np.float32) / 255
            x = float(((cols + 0.5) / COLS * 2 - 1) @ w / w.sum())
            y = float(((rows + 0.5) / ROWS * 2 - 1) @ w / w.sum())
            size = float(np.sqrt(len(rows) / (ROWS * COLS)))
            blobs.append((np.hypot(x, y), g - 1, x, y, size, float(w.mean())))
    blobs.sort()
    slot_group = np.full(slots, -1, np.int8)
    slot_box = np.zeros((slots, len(SLOT_FEATURES)), np.float32)
    for i, (distance, g, x, y, size, c) in enumerate(blobs[:slots]):
        slot_group[i] = g
        slot_box[i] = (x, y, size, distance, c)
    return slot_group, slot_box, shares.astype(np.float32)


def entry_slots(
    group_map: np.ndarray, conf: np.ndarray, table: GroupTable, slots: int = SLOTS
) -> dict[str, np.ndarray]:
    """:func:`frame_slots` over an entry's frames: ``slot_group`` int8 ``[K,
    slots]``, ``slot_box`` float16 ``[K, slots, 5]``, ``shares`` float16
    ``[K, groups]``."""
    things, groups = table.things(), len(table.names)
    out = [frame_slots(m, c, things, groups, slots) for m, c in zip(group_map, conf)]
    return {
        "slot_group": np.stack([o[0] for o in out]),
        "slot_box": np.stack([o[1] for o in out]).astype(np.float16),
        "shares": np.stack([o[2] for o in out]).astype(np.float16),
    }


class Encoder:
    """The state encoder in eval mode on a device, read as the policy
    needs it (:meth:`entry`)."""

    def __init__(
        self,
        checkpoint: Path,
        groups: list[dict] | GroupTable,
        device: torch.device,
        signals: tuple[str, ...] | None = None,
    ):
        """
        Args:
            checkpoint: the state encoder's.
            groups: the named groups (``groups.json``'s, :func:`group_table`
                reads them for the encoder's classes) or the table itself
                (as a feature cache or an event policy keeps it).
            device: where it runs.
            signals: the heads read beside the state (None: those of
                :data:`SIGNALS` the checkpoint has).
        """
        self.model, saved = load_checkpoint(checkpoint, device)
        self.model.eval()
        self.device = device
        config = self.model.config
        if not config.classes:
            raise ValueError(f"{checkpoint} has no class map")
        self.table = (
            groups
            if isinstance(groups, GroupTable)
            else group_table(config.classes, groups)
        )
        if len(self.table.matrix) != config.classes + 1:
            raise ValueError(f"the table reads {len(self.table.matrix) - 1} classes")
        self.matrix = torch.from_numpy(self.table.matrix).to(device)
        self.context = config.context
        self.step = saved.get("step")
        self.recent: list[torch.Tensor] = []
        wanted = SIGNALS if signals is None else tuple(signals)
        self.signals = [n for n in wanted if n in self.model.heads]
        if signals is not None and len(self.signals) < len(wanted):
            raise ValueError(f"{checkpoint} has no {set(wanted) - set(self.signals)}")
        self.spatial = None
        """A :class:`~agentzero.policy.spatial.SpatialNet` whose PCA makes
        :meth:`live`'s ``spatial`` grid from the patches (None: none)."""
        self.spatial_grid: tuple[int, int] | None = None

    @torch.no_grad()
    def signal_values(self, state: torch.Tensor) -> torch.Tensor:
        """float ``[..., len(signals)]``: the :attr:`signals` heads'
        probabilities from states ``[..., WIDTH]``."""
        with torch.autocast(self.device.type, torch.bfloat16):
            logits = [self.model.heads[n](state).float() for n in self.signals]
        return torch.sigmoid(torch.cat(logits, -1))

    @torch.no_grad()
    def tokens(self, frames: torch.Tensor, keep_patches: bool = False) -> tuple:
        """uint8 ``[n, 3, 252, 448]`` -> the frame tokens ``[n, per_frame,
        WIDTH]`` (float16, on the device; the "no sound" token for an
        encoder that hears), the group map and its confidence (uint8 ``[n,
        ROWS, COLS]`` each), and with ``keep_patches`` the patch tokens
        ``[n, ROWS, COLS, WIDTH]`` too."""
        x = frames.to(self.device, non_blocking=True)[None]
        with torch.autocast(self.device.type, torch.bfloat16):
            tokens, patches = self.model.encode_frames(x)
            logits = self.model.class_head(patches[0])
        probs = torch.softmax(logits.float(), -1) @ self.matrix
        conf, group = probs.max(-1)
        out = (
            tokens[0].half(),
            group.byte().cpu().numpy(),
            (conf * 255).round().byte().cpu().numpy(),
        )
        return (*out, patches[0]) if keep_patches else out

    @torch.no_grad()
    def states(self, tokens: torch.Tensor, batch: int = 256) -> np.ndarray:
        """float16 ``[K, WIDTH]``: each frame's state from the frame tokens
        ``[K, per_frame, WIDTH]``, read with the frames before it, at most
        the context (the first frames with fewer, as live)."""
        k, c = len(tokens), self.context
        out = torch.empty(k, tokens.shape[-1], dtype=torch.float16, device=self.device)
        with torch.autocast(self.device.type, torch.bfloat16):
            first = min(k, c - 1)
            if first:
                out[:first] = self.model.temporal(tokens[None, :first])[0, :, 0]
            for a in range(c - 1, k, batch):
                b = min(k, a + batch)
                index = torch.arange(a, b, device=self.device)[:, None]
                window = tokens[index + torch.arange(1 - c, 1, device=self.device)]
                out[a:b] = self.model.temporal(window)[:, -1, 0]
        return out.cpu().numpy()

    @torch.no_grad()
    def live(self, frame: torch.Tensor, slots: int = SLOTS) -> dict[str, torch.Tensor]:
        """One frame of a live stream (uint8 ``[3, 252, 448]``), read with
        the frames before it (at most the context) as :meth:`states` reads
        a stored entry's: ``state`` ``[1, WIDTH]``, ``slot_group`` ``[1,
        slots]``, ``slot_box`` ``[1, slots, 5]``, ``shares`` ``[1, groups]``
        with :attr:`signals` ``signals`` ``[1, len(signals)]`` and with
        :attr:`spatial` ``spatial`` (int8 ``[1, *grid, channels]``), on the
        device."""
        tokens, group_map, conf, *patches = self.tokens(
            frame[None], self.spatial is not None
        )
        self.recent = [*self.recent[1 - self.context :], tokens[0]]
        window = torch.stack(self.recent)[None]
        with torch.autocast(self.device.type, torch.bfloat16):
            state = self.model.temporal(window)[:, -1, 0]
        group, box, shares = frame_slots(
            group_map[0], conf[0], self.table.things(), len(self.table.names), slots
        )

        def put(a, dtype=torch.float32):
            return torch.from_numpy(np.asarray(a)).to(self.device, dtype)[None]

        out = {
            "state": state.float(),
            "slot_group": put(group, torch.long),
            "slot_box": put(box),
            "shares": put(shares),
        }
        if self.signals:
            out["signals"] = self.signal_values(state)
        if self.spatial is not None:
            out["spatial"] = self.spatial.grid_of(patches[0], self.spatial_grid)
        return out

    def entry(self, chunks) -> dict[str, np.ndarray]:
        """An entry's features from its frames, given as consecutive uint8
        chunks ``[n, 3, 252, 448]``: ``state``, ``group_map`` and
        ``group_conf``, and with :attr:`signals` ``signals``."""
        tokens, maps, confs = [], [], []
        for chunk in chunks:
            t, m, c = self.tokens(chunk)
            tokens.append(t)
            maps.append(m)
            confs.append(c)
        state = self.states(torch.cat(tokens))
        out = {
            "state": state,
            "group_map": np.concatenate(maps),
            "group_conf": np.concatenate(confs),
        }
        if self.signals:
            values = self.signal_values(torch.from_numpy(state).to(self.device))
            out["signals"] = values.half().cpu().numpy()
        return out


CHUNK = 64
"""Frames through the frame encoder at once."""


def store_chunks(entry: Path, chunk: int = CHUNK):
    """A store entry's frames (``frames.mp4``) in order, ``chunk`` at a
    time, uint8 ``[n, 3, 252, 448]``."""
    from torchcodec.decoders import VideoDecoder

    decoder = VideoDecoder(str(entry / "frames.mp4"), seek_mode="exact")
    count = decoder.metadata.num_frames
    for a in range(0, count, chunk):
        yield decoder.get_frames_in_range(a, min(count, a + chunk)).data


def job_chunks(corpus: Path, job: dict, chunk: int = 32):
    """A corpus job's store frames decoded from its video as the store
    decodes them (:func:`agentzero.state.store.build_job`): every
    :data:`~agentzero.state.store.EVERY`-th of the labeller's times, the
    game's picture box-filtered to 448 x 252."""
    from torchcodec.decoders import VideoDecoder

    decoder = VideoDecoder(
        str(corpus / job["video"]),
        dimension_order="NHWC",
        seek_mode="exact",
        num_ffmpeg_threads=4,
    )
    meta = decoder.metadata
    times = sample_times(
        meta.begin_stream_seconds, meta.end_stream_seconds, job["start_s"], job["end_s"]
    )[::EVERY]
    region = hud.picture(corpus, job)
    if region == {"x": 0, "y": 0, "w": job.get("width"), "h": job.get("height")}:
        region = None
    for a in range(0, len(times), chunk):
        frames = decoder.get_frames_played_at(times[a : a + chunk].tolist()).data
        pictures = np.stack([small(f, region) for f in frames.numpy()])
        yield torch.from_numpy(pictures).permute(0, 3, 1, 2).contiguous()


def ahead(chunks, depth: int = 4):
    """``chunks`` read on a thread, ``depth`` ahead of the caller."""
    items: queue.Queue = queue.Queue(depth)
    error = []

    def read():
        try:
            for chunk in chunks:
                items.put(chunk)
        except Exception as e:  # noqa: BLE001 - raised again by the caller
            error.append(e)
        items.put(None)

    threading.Thread(target=read, daemon=True).start()
    while (item := items.get()) is not None:
        yield item
    if error:
        raise error[0]


def save_entry(path: Path, arrays: dict) -> None:
    """Write an entry's features under a temporary name, then rename."""
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_name("." + path.name + ".part.npz")
    np.savez_compressed(partial, **arrays)
    partial.replace(path)


def store_entries(store: Path) -> list[dict]:
    """The store's index rows (``index.json``)."""
    return json.loads((store / "index.json").read_text())


def load_features(root: Path, name: str, frames: int) -> dict[str, np.ndarray] | None:
    """An entry's cached features (``<root>/<name>.npz``; ``name`` as the
    store names entries) for a video of ``frames`` frames at 30 fps: each
    array over ``ceil(frames / 3)`` store frames, the last repeated if the
    entry is short; None without one."""
    path = root / f"{name}.npz"
    if not path.is_file():
        return None
    data = np.load(path)
    need = (frames + EVERY - 1) // EVERY
    out = {}
    for key in ("state", "slot_group", "slot_box", "shares", "signals"):
        if key not in data.files:  # signals: from v6 on
            continue
        a = data[key]
        if len(a) < need:
            a = np.concatenate([a, np.repeat(a[-1:], need - len(a), 0)])
        out[key] = a[:need]
    return out


def main() -> None:
    """Command line entry point."""
    parser = argparse.ArgumentParser(description="The encoder's state and objects.")
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--out", type=Path, help="default runs/events/features/<run>")
    parser.add_argument("--store", type=Path, default=STORE)
    parser.add_argument(
        "--groups",
        type=Path,
        default=STORE.parent / "state-masks" / "groups.json",
        help="the named groups (the class targets' groups.json)",
    )
    parser.add_argument("--entries", nargs="*", help="store entries (default all)")
    parser.add_argument(
        "--no-index",
        action="store_true",
        help="none of the index's entries: only --entry-list's and --jobs'",
    )
    parser.add_argument(
        "--entry-list",
        type=Path,
        help="a file of more store entries (built ones, whether index.json lists "
        "them or not), beside the index's",
    )
    parser.add_argument(
        "--jobs", type=Path, help="a file of corpus jobs (<video>/job-NN) to decode"
    )
    parser.add_argument("--corpus", type=Path, default=CORPUS)
    parser.add_argument(
        "--slots-only",
        action="store_true",
        help="recompute the slots and shares from the cached maps (no GPU)",
    )
    parser.add_argument("--slots", type=int, default=SLOTS)
    parser.add_argument("--cpu", action="store_true")
    args = parser.parse_args()
    out = args.out or FEATURES / args.checkpoint.resolve().parent.name
    groups = json.loads(args.groups.read_text())["groups"]
    out.mkdir(parents=True, exist_ok=True)
    if args.slots_only:
        table = GroupTable(**_saved_table(out))
        paths = sorted(out.rglob("*.npz"))
        for i, path in enumerate(paths, 1):
            data = dict(np.load(path))
            data |= entry_slots(
                data["group_map"], data["group_conf"], table, args.slots
            )
            save_entry(path, data)
            print(f"step {i}/{len(paths)} {path.relative_to(out)}", flush=True)
        print(f"done; {len(paths)} entries", flush=True)
        return
    device = torch.device(
        "cuda" if torch.cuda.is_available() and not args.cpu else "cpu"
    )
    encoder = Encoder(args.checkpoint, groups, device)
    table = encoder.table
    source = args.groups.read_bytes()
    (out / "groups.json").write_text(
        json.dumps(
            table.to_json()
            | {
                "checkpoint": str(args.checkpoint),
                "step": encoder.step,
                "table": table.matrix.tolist(),
                "groups_json": str(args.groups.resolve()),
                "groups_sha1": hashlib.sha1(source).hexdigest(),
                "signals": encoder.signals,
            },
            ensure_ascii=False,
        )
        + "\n"
    )
    work = []
    rows = store_entries(args.store)
    chosen = set(args.entries) if args.entries else None
    for row in rows:
        if args.no_index:
            break
        if chosen is None or row["name"] in chosen:
            work.append(
                (row["name"], lambda r=row: store_chunks(args.store / r["name"]))
            )
    if args.entry_list:
        listed = set() if args.no_index else {row["name"] for row in rows}
        for name in args.entry_list.read_text().split():
            if name not in listed and (args.store / name / "meta.json").is_file():
                listed.add(name)
                work.append((name, lambda n=name: store_chunks(args.store / n)))
    if args.jobs:
        wanted = {
            line.strip() for line in args.jobs.read_text().splitlines() if line.strip()
        }
        for job in read_segments(args.corpus / "segments.jsonl"):
            name = f"{job['id']}/job-{job['job']:02d}"
            if name in wanted or job["id"] in wanted:
                work.append((name, lambda j=job: job_chunks(args.corpus, j)))
    print(
        f"{len(work)} entries into {out} with {args.checkpoint} on {device}", flush=True
    )
    for i, (name, chunks) in enumerate(work, 1):
        path = out / f"{name}.npz"
        if path.is_file():
            continue
        began = time.time()
        arrays = encoder.entry(ahead(chunks()))
        arrays |= entry_slots(
            arrays["group_map"], arrays["group_conf"], table, args.slots
        )
        save_entry(path, arrays)
        frames = len(arrays["state"])
        seconds = time.time() - began
        print(
            f"step {i}/{len(work)} {name}: {frames} frames, {frames / seconds:.0f} a second",
            flush=True,
        )
    print(f"done; {len(work)} entries in {out}", flush=True)


def _saved_table(out: Path) -> dict:
    """The table a cache was made with (its ``groups.json``)."""
    saved = json.loads((out / "groups.json").read_text())
    return {
        "names": [g["name"] for g in saved["groups"]],
        "matrix": np.array(saved["table"], np.float32),
    }


if __name__ == "__main__":
    main()
