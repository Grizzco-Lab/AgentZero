"""The still-screen probe: does the event policy start moving (or shooting)
because the picture moves?

Live, the bot that stands still sees a still picture and keeps standing:
a fixed point. On Azu's footage, where the picture moves, the policy moves
at his rhythm. If its starts come from the motion the frames show rather
than from what is on screen, taking the motion away just before a start
takes the start away.

At each start of the movement (or ZR) on Azu's test video (``azu_test``,
his IDM labels; its frames decoded from the corpus video) and on your
held-out sessions (``val``, true input; their 360p frames local), the
policy reads its 240-frame window ending at the frame it would decide on,
and its start hazard is read with the last ``N`` frames' inputs replaced:

- ``frozen``: the inputs of frame ``t - N`` copied over the last ``N``
  (tokens, the encoder's state and slots, the grid): time stands still,
  but each copied token still carries the motion frame ``t - N`` showed;
- ``still``: the same, with the tokens of the last ``N`` frames made by
  the policy's own per-frame parts from ``N`` copies of frame ``t - N``'s
  picture: a still screen, as the bot standing still sees one (its first
  few tokens still see the real frames before, the stem's reach).

The same is done at rest frames with no start within a second of their
target (the controls). A start that falls to the rest level under
``still`` comes from motion, not from the scene.

Usage::

    uv run python -m agentzero.policy.stillness --events runs/policy/ev3/best.pt ...
        --features runs/events/features/v6 --out runs/scores/still [--spatial PACK]
"""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from agentzero.corpus.store import read_segments
from agentzero.data.dataset import open_video
from agentzero.data.session import load_session
from agentzero.idm.predict import sample_times
from agentzero.idm.split import read_splits
from agentzero.policy.corpus import CACHE, CORPUS, open_decoder, resized
from agentzero.policy.event_eval import load_sets
from agentzero.policy.event_train import EventData, model_inputs
from agentzero.policy.events import HAZARDS, load_event_policy
from agentzero.policy.model import HISTORY

FRAMES = (4, 8, 15)
"""How many of the last frames are replaced."""

QUIET = 30
"""A control's target has no start of its state within this many frames."""

INPUTS = ("state", "signals", "slot_group", "slot_box", "shares", "spatial")
"""The inputs frozen beside the tokens (per frame in a batch)."""


def events(data: EventData, lead: int, context: int, state: str, limit: int, rng):
    """``(track, first)`` windows whose last frame seen is ``lead`` before a
    start of ``state`` (``zr`` or ``move``), and as many controls: rest
    targets with no start within :data:`QUIET` frames; each at most
    ``limit``."""
    starts, rests = [], []
    for k, t in enumerate(data.tracks):
        on = getattr(t.events, state)
        rise = np.flatnonzero(on[1:] & ~on[:-1]) + 1
        near = np.zeros(len(on), bool)
        for r in rise:
            near[max(0, r - QUIET) : r + QUIET] = True
        for a, b in t.ranges:
            lo = a + context - 1 + lead  # targets whose window fits the range
            for u in rise[(rise >= lo) & (rise < b)]:
                if t.count[u]:
                    starts.append((k, u - lead - context + 1))
            pool = np.arange(lo, b)
            pool = pool[~on[pool - 1] & ~near[pool] & t.count[pool]]
            for u in rng.choice(pool, min(len(pool), 40), replace=False):
                rests.append((k, u - lead - context + 1))

    def pick(rows):
        chosen = [rows[i] for i in rng.permutation(len(rows))[:limit]]
        return np.array(chosen, np.int64).reshape(-1, 2)

    return pick(starts), pick(rests)


MADE: dict = {}
"""Still tokens made so far, by (track name, window, frames): the per-frame
parts are the IDM's frozen layers, alike in every event policy."""

VIDEOS: dict = {}


def frame_reader(data: EventData, name: str, height: int, width: int):
    """A track's frames at the policy's size: ``at(index)`` gives uint8
    ``[len(index), 3, height, width]`` for frame numbers ``index`` (int,
    ascending; a corpus job's from its video at the labeller's times, a
    session's segment from its local 360p video)."""
    if name not in VIDEOS:
        head, tail = name.split("/")
        if tail.startswith("job-"):  # a corpus job: its video at the labeller's times
            job = data.jobs[name]
            decoder = open_decoder(data.corpus / job["video"], height, width, "cpu")
            meta = decoder.metadata
            times = sample_times(
                meta.begin_stream_seconds,
                meta.end_stream_seconds,
                job["start_s"],
                job["end_s"],
            )

            def at(index, decoder=decoder, times=times):
                frames = decoder.get_frames_played_at(times[index].tolist()).data
                return resized(frames, height, width)

        else:  # a session's segment: its local 360p frames
            segment = next(
                s
                for s in load_session(data.root / head).segments
                if s.video.name == tail
            )
            video = open_video(segment, height, width, threads=0)

            def at(index, video=video):
                return video.get_frames_at(np.asarray(index).tolist()).data

        VIDEOS[name] = at
    return VIDEOS[name]


def frames_of(data: EventData, name: str, height: int, width: int):
    """A track's frames at the policy's size: ``get(a, b)`` gives uint8
    ``[b - a, 3, height, width]`` (:func:`frame_reader`)."""
    at = frame_reader(data, name, height, width)
    return lambda a, b: at(np.arange(a, b))


@torch.no_grad()
def still_tokens(model, data: EventData, windows: np.ndarray, n: int, context: int):
    """float16 ``[B, n, d_model]``: the tokens of each window's last ``n``
    frames made from ``n`` copies of frame ``t - n``'s picture (the frames
    before it real, as many as the stem reads)."""
    out = []
    device = next(model.parameters()).device
    height, width = model.config.height, model.config.width
    for k, first in windows:
        name = data.tracks[k].name
        key = (name, int(first), n)
        if key not in MADE:
            held = first + context - 1 - n
            real = frames_of(data, name, height, width)(held - HISTORY, held + 1)
            clip = torch.cat([real, real[-1:].repeat(n, 1, 1, 1)])[None]
            MADE[key] = model.tokens(clip.to(device), HISTORY)[0, -n:].half().cpu()
        out.append(MADE[key])
    return torch.stack(out).to(device)


@torch.no_grad()
def start_hazards(model, data, windows, context, lead, mode, n) -> np.ndarray:
    """float ``[B, 4]``: the hazards at each window's last target, its last
    ``n`` frames ``mode`` (``real``, ``frozen`` or ``still``)."""
    out = []
    for a in range(0, len(windows), 32):
        rows = windows[a : a + 32]
        batch = data.batch(rows, context, lead)
        inputs = model_inputs(batch)
        tokens = model.input_tokens(batch["tokens"], batch.get("motion")).clone()
        if mode in ("frozen", "still"):
            k = context - 1 - n  # the frame held
            tokens[:, k + 1 :] = tokens[:, k : k + 1]
            for name in INPUTS:
                if name in inputs:
                    x = inputs[name].clone()
                    x[:, k + 1 :] = x[:, k : k + 1]
                    inputs[name] = x
            if mode == "still":
                made = still_tokens(model, data, rows, n, context)
                tokens[:, k + 1 :] = made.to(tokens.dtype)
        with torch.autocast(tokens.device.type, torch.bfloat16):
            logits = model.forward_events(tokens, inputs)["hazards"][:, -1]
        out.append(torch.sigmoid(logits.float()).cpu().numpy())
    return np.concatenate(out)


def main() -> None:
    """Command line entry point: the probe, or ``stills`` (the still tokens'
    pack, :func:`build_stills`)."""
    import sys

    if sys.argv[1:2] == ["stills"]:
        from agentzero.state.store import STORE

        stills = argparse.ArgumentParser(description="The still tokens' pack.")
        stills.add_argument(
            "--policy", type=Path, required=True, help="whose per-frame parts"
        )
        stills.add_argument("--like", type=Path, nargs="+", required=True)
        stills.add_argument("--store", type=Path, default=STORE)
        stills.add_argument("--out", type=Path, required=True)
        stills.add_argument(
            "--every", type=int, default=3, help="keep every n-th store frame's"
        )
        build_stills(stills.parse_args(sys.argv[2:]))
        return
    parser = argparse.ArgumentParser(description="The still-screen probe.")
    parser.add_argument("--events", type=Path, nargs="+", required=True)
    parser.add_argument("--features", type=Path, nargs="+", required=True)
    parser.add_argument("--cache", type=Path, nargs="+", default=[CACHE / "v4"])
    parser.add_argument("--spatial", type=Path, nargs="+")
    parser.add_argument("--splits", type=Path, default=Path("splits.json"))
    parser.add_argument("--corpus-dir", type=Path, default=CORPUS)
    parser.add_argument("--sets", nargs="+", default=["azu_test", "val"])
    parser.add_argument("--test-videos", nargs="*", default=["KD6OO2oZyxA"])
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--limit", type=int, default=400)
    args = parser.parse_args()
    args.val_videos = None
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    root = Path(read_splits(args.splits)["root"])
    jobs = {
        f"{j['id']}/job-{j['job']:02d}": j
        for j in read_segments(args.corpus_dir / "segments.jsonl")
    }
    sets = load_sets(args, args.sets, device)
    for data in sets.values():  # where each set's videos are
        data.root, data.corpus, data.jobs = root, args.corpus_dir, jobs
    args.out.mkdir(parents=True, exist_ok=True)
    result_path = args.out / "still.json"
    result = json.loads(result_path.read_text()) if result_path.is_file() else {}
    lines = []
    states = (("move", HAZARDS.index("move_on")), ("zr", HAZARDS.index("zr_on")))
    for path in args.events:
        model = load_event_policy(path, device)
        context, lead = model.config.context, model.config.lead
        name = path.parent.name + ("" if path.stem == "best" else f"@{path.stem}")
        row = {}
        for set_name, data in sets.items():
            for state, column in states:
                rng = np.random.default_rng(0)
                starts, rests = events(data, lead, context, state, args.limit, rng)
                cell = {"starts": len(starts), "rests": len(rests)}
                modes = [("real", 0)] + [
                    (m, n) for m in ("frozen", "still") for n in FRAMES
                ]
                for mode, frames in modes:
                    key = mode if not frames else f"{mode}{frames}"
                    at_start = start_hazards(
                        model, data, starts, context, lead, mode, frames
                    )
                    at_rest = start_hazards(
                        model, data, rests, context, lead, mode, frames
                    )
                    cell[key] = {
                        "start": float(at_start[:, column].mean()),
                        "rest": float(at_rest[:, column].mean()),
                    }
                row[f"{set_name}:{state}"] = cell
                r = cell
                lines.append(
                    f"{name} {set_name} {state}: start hazard at true starts "
                    f"{r['real']['start']:.3f} (rest {r['real']['rest']:.3f}); "
                    "frozen 4/8/15 "
                    + "/".join(f"{r[f'frozen{n}']['start']:.3f}" for n in FRAMES)
                    + "; still screen 4/8/15 "
                    + "/".join(f"{r[f'still{n}']['start']:.3f}" for n in FRAMES)
                    + " (rest "
                    + "/".join(f"{r[f'still{n}']['rest']:.3f}" for n in FRAMES)
                    + ")"
                )
                print(lines[-1], flush=True)
        result[name] = row
        result_path.write_text(json.dumps(result, indent=1) + "\n")
    print("result: " + " | ".join(lines), flush=True)


if __name__ == "__main__":
    main()


# ------------------------------------------------------------- still tokens


class Stills:
    """Every store frame's still token (the policy's per-frame parts on
    copies of that one picture, scaled from the store's 448 x 252 to
    640 x 360: within 0.99 cosine of the same made from the 360p frame),
    for stillness augmentation (``event_train --freeze``): one memory-mapped
    float16 ``[frames, d_model]`` (``stills.npy``) with ``index.json``
    (each entry's first row and count, as the spatial pack's) and
    ``done.txt``."""

    def __init__(self, folder: Path, mode: str = "r"):
        self.folder = Path(folder)
        meta = json.loads((self.folder / "index.json").read_text())
        self.entries = {k: (int(a), int(n)) for k, (a, n) in meta["entries"].items()}
        self.every = int(meta.get("every", 1))
        """Store frames between two kept (a frame reads the newest kept at or
        before it)."""
        self.data = np.load(self.folder / "stills.npy", mmap_mode=mode)

    def __contains__(self, name: str) -> bool:
        return name in self.entries

    def rows(self, name: str, need: int) -> np.ndarray:
        """int64 ``[need]``: each of an entry's ``need`` store frames' row."""
        first, count = self.entries[name]
        return first + np.minimum(np.arange(need) // self.every, count - 1)


def build_stills(args) -> None:
    """``stills``: the still tokens of every entry of ``--like``'s feature
    caches, from the store's frames, resumed where it stopped."""
    import time

    from agentzero.policy.objects import ahead, store_chunks
    from agentzero.policy.spatial import feature_entries

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = load_event_policy(args.policy, device)
    height, width = model.config.height, model.config.width
    out = args.out
    if not (out / "index.json").is_file():
        entries = {}
        for folder in args.like:
            for name, count in feature_entries(folder).items():
                if name not in entries and (args.store / name / "frames.mp4").is_file():
                    entries[name] = count
        offsets, total = {}, 0
        for name, count in entries.items():
            kept = (count + args.every - 1) // args.every
            offsets[name] = [total, kept]
            total += kept
        out.mkdir(parents=True, exist_ok=True)
        np.lib.format.open_memmap(
            out / "stills.npy", "w+", np.float16, (total, model.config.d_model)
        ).flush()
        meta = {"policy": str(args.policy), "every": args.every, "entries": offsets}
        (out / "index.json").write_text(json.dumps(meta) + "\n")
    stills = Stills(out, "r+")
    done_path = out / "done.txt"
    done = set(done_path.read_text().split()) if done_path.is_file() else set()
    todo = [n for n in stills.entries if n not in done]
    log = done_path.open("a")
    print(f"{len(todo)} of {len(stills.entries)} entries to make", flush=True)
    for i, name in enumerate(todo, 1):
        began = time.time()
        first, count = stills.entries[name]
        written = 0
        for chunk in ahead(store_chunks(args.store / name, args.every * 32)):
            chunk = chunk[:: stills.every]  # every n-th store frame
            pictures = resized(chunk.to(device), height, width)
            clips = pictures[:, None].repeat(1, HISTORY + 1, 1, 1, 1)
            with torch.no_grad(), torch.autocast(device.type, torch.bfloat16):
                tokens = model.tokens(clips, HISTORY)[:, -1]
            rows = tokens.half().cpu().numpy()[: count - written]
            stills.data[first + written : first + written + len(rows)] = rows
            written += len(rows)
            if written >= count:
                break
        if written < count:
            stills.data[first + written : first + count] = stills.data[
                first + written - 1
            ]
        stills.data.flush()
        log.write(name + "\n")
        log.flush()
        print(
            f"step {i}/{len(todo)} {name}: {count} frames, "
            f"{count / max(time.time() - began, 1e-6):.0f} a second",
            flush=True,
        )
    size = stills.data.nbytes / 1e9
    print(f"done; {len(stills.entries)} entries, {size:.1f} GB in {out}", flush=True)
