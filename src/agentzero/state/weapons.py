"""The weapon in hand per wave of every store entry, from Grizzco's banner.

Before each wave's countdown, a banner right of the screen's centre draws
the weapon Grizzco hands out with Lean's flat artwork (the lab's cache of
his pictures, :data:`ITEMS` and :data:`ICONS`). As the night agent's reader
of the player's sessions (``runs/night-scripts/weapon_banner.py``,
``runs/scores/weapons-sessions.json``) does: three frames per wave
(:data:`BEFORE_S` before its start), the banner's region (:data:`REGION`)
in grey, every Salmon Run weapon's icon on the box's dark grey at a few
widths, normalised correlation, the best weapon when it scores
:data:`MATCH` with a lead of :data:`MARGIN` over the second, on frames
that show the banner's dark box (:data:`DARK_SHARE`). Here for every entry of the store, the corpus's jobs too
(their frames from the source video, the job's picture region scaled to
720p), into ``weapons-store.json``: entry name -> wave -> ``{key, class,
score, second, second_score}``; ``class`` is the key's first part
(Shooter, Roller, Charger, Slosher, Spinner, Maneuver, Shelter, Blaster,
Brush, Stringer, Saber, ...), what the gate splits by and the encoder's
weapon head learns.

``--corpus`` reads the corpus's jobs instead, every channel's (their waves
from ``segments.jsonl``, their game picture as the store reads it), into
``weapons-corpus.json`` with the same entry names (``<video>/job-NN``),
leaving out the dives and the jobs ``--known`` files have read already
(the store's): the weapon per wave of every top player's job.

Usage::

    uv run python -m agentzero.state.weapons [--store DIR] [--out FILE]
    uv run python -m agentzero.state.weapons --corpus [--known runs/scores/weapons-store.json]
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.nn import functional as F
from torchcodec.decoders import VideoDecoder

from agentzero.corpus import hud
from agentzero.corpus.store import read_segments
from agentzero.policy.corpus import CORPUS
from agentzero.state import signals
from agentzero.state.store import STORE, entries, entry_name

ITEMS = Path.home() / ".cache" / "procon-cuttlefish" / "game-items.json"
ICONS = Path.home() / ".cache" / "procon-cuttlefish" / "leanny"
REGION = (430, 590, 760, 1040)
"""The banner's icon region at 720p: ``y0, y1, x0, x1``."""
BOX_GREY = 36
WIDTHS = (104, 116, 128, 140, 152)
"""The icon's drawn width at 720p to try."""
BEFORE_S = (9.0, 8.0, 7.0)
MATCH = 0.745
MARGIN = 0.03
"""The least score of the best weapon, and its least lead over the second:
by eye, every true read of the player's sessions scores 0.79 or more,
the reads of frames without the banner and of Grizzco's rare weapons and
the "?" of a random weapon 0.60 to 0.70 (the night agent's 0.6 let two of
the player's 81 waves and about a tenth of Azu's through)."""

DARK = 60
DARK_SHARE = 0.6
"""A frame shows the banner when at least this share of the icon's region
is darker than ``DARK`` (the box's grey): every banner of the player's
sessions has 0.64 or more."""
OUT = STORE.parent / "scores" / "weapons-store.json"
CORPUS_OUT = STORE.parent / "scores" / "weapons-corpus.json"


def icons() -> list[tuple[dict, np.ndarray]]:
    """Every weapon of Salmon Run's pool with its icon in grey on the
    banner box's grey."""
    out = []
    for item in json.loads(ITEMS.read_text())["value"]:
        if item["kind"] != "weapon":
            continue
        icon = Image.open(ICONS / item["icon"]).convert("RGBA")
        back = Image.new("RGBA", icon.size, (BOX_GREY, BOX_GREY, BOX_GREY, 255))
        back.alpha_composite(icon)
        out.append((item, np.asarray(back.convert("L")).astype(np.float32)))
    return out


def templates(icon_set: list, width: int) -> torch.Tensor:
    """``[n, 1, h, w]`` grey templates, each zero-mean, unit-norm."""
    out = []
    for _, grey in icon_set:
        h = max(8, round(grey.shape[0] * width / grey.shape[1]))
        t = np.asarray(
            Image.fromarray(grey.astype(np.uint8)).resize((width, h), Image.BILINEAR)
        ).astype(np.float32)
        t = t - t.mean()
        out.append(torch.from_numpy(t / (np.linalg.norm(t) + 1e-6)))
    return torch.stack(out)[:, None]


def ncc_best(image: torch.Tensor, tpl: torch.Tensor) -> torch.Tensor:
    """Each template's best normalised correlation over the image."""
    _, _, h, w = tpl.shape
    x = image[None, None]
    ones = torch.ones(1, 1, h, w)
    s1 = F.conv2d(x, ones)
    s2 = F.conv2d(x * x, ones)
    # a flat patch (its grey within a few levels) correlates with nothing; a
    # vanishing denominator once read 9943
    local = (s2 - s1 * s1 / (h * w)).clamp_min(h * w * 25.0).sqrt()
    return (F.conv2d(x, tpl) / local).flatten(2).max(2).values[0].clamp(max=1.0)


def weapon_class(key: str | None) -> str | None:
    """The class of a weapon's key (``Shooter_QuickMiddle_Coop`` ->
    ``Shooter``)."""
    return None if not key else key.split("_")[0]


def read_waves(
    pictures: list[list[np.ndarray]], icon_set: list, cache: dict
) -> list[dict]:
    """The best weapon of each wave from its banner pictures (720p RGB)."""
    out = []
    y0, y1, x0, x1 = REGION
    for frames in pictures:
        best: dict[str, float] = {}
        for pic in frames:
            grey = torch.from_numpy(pic.astype(np.float32).mean(2)[y0:y1, x0:x1])
            if float((grey < DARK).float().mean()) < DARK_SHARE:
                continue  # no banner on this frame
            for width in WIDTHS:
                if width not in cache:
                    cache[width] = templates(icon_set, width)
                for (item, _), value in zip(
                    icon_set, ncc_best(grey, cache[width]).tolist()
                ):
                    best[item["key"]] = max(best.get(item["key"], -1.0), value)
        if not best:
            out.append({"key": None, "class": None, "score": None, "banner": False})
            continue
        ranked = sorted(best.items(), key=lambda kv: -kv[1])
        (key, score), (second, second_score) = ranked[0], ranked[1]
        found = key if score >= MATCH and score - second_score >= MARGIN else None
        out.append(
            {
                "key": found,
                "class": weapon_class(found),
                "score": round(score, 3),
                "second": second,
                "second_score": round(second_score, 3),
            }
        )
    return out


def entry_pictures(meta: dict) -> list[list[np.ndarray]]:
    """Per wave, the banner frames (720p RGB) of an entry's source video."""
    decoder = VideoDecoder(
        meta["video"],
        dimension_order="NHWC",
        seek_mode="approximate",
        num_ffmpeg_threads=2,
    )
    end = decoder.metadata.end_stream_seconds or float("inf")
    out = []
    for wave in meta.get("waves", []):
        times = [wave["start_s"] - b for b in BEFORE_S]
        times = [t for t in times if 0 <= t < end]
        if not times:
            out.append([])
            continue
        frames = decoder.get_frames_played_at(times).data.numpy()
        out.append([signals.picture(f, meta.get("region")) for f in frames])
    return out


def corpus_meta(corpus: Path, job: dict) -> dict:
    """A corpus job as :func:`entry_pictures` reads it: its source video,
    its waves and its game picture (None: the whole frame), as the store
    builds its entries."""
    region = hud.picture(corpus, job)
    if region == {"x": 0, "y": 0, "w": job.get("width"), "h": job.get("height")}:
        region = None
    return {
        "video": str(corpus / job["video"]),
        "waves": job["waves"],
        "region": region,
    }


def corpus_todo(corpus: Path, done: set[str]) -> list[tuple[str, dict]]:
    """The corpus's jobs not read yet, as (entry name, meta), the dives left
    out, a video's jobs together."""
    out = []
    for job in read_segments(corpus / "segments.jsonl"):
        name = f"{job['id']}/job-{job['job']:02d}"
        if not job.get("dive") and job.get("waves") and name not in done:
            out.append((name, corpus_meta(corpus, job)))
    return sorted(out, key=lambda x: (x[1]["video"], x[0]))


def frame_weapons(read: dict, waves: list[dict], t_s: np.ndarray) -> np.ndarray:
    """int ``[K]``: the weapon class in hand at each store frame (an index
    of :data:`~agentzero.state.model.WEAPON_CLASSES`), -1 outside the
    waves or where the banner was not read.

    Args:
        read: an entry's waves in ``weapons-store.json``.
        waves: the entry's waves (``meta.json``).
        t_s: the store frames' times in the source.
    """
    from agentzero.state.model import WEAPON_CLASSES

    out = np.full(len(t_s), -1, np.int64)
    for wave in waves:
        cls = (read.get(str(wave["wave"])) or {}).get("class")
        if cls in WEAPON_CLASSES:
            inside = (t_s >= wave["start_s"]) & (t_s <= wave["end_s"])
            out[inside] = WEAPON_CLASSES.index(cls)
    return out


def main() -> None:
    """Command line entry point."""
    parser = argparse.ArgumentParser(description="The weapon per wave from the banner.")
    parser.add_argument("--store", type=Path, default=STORE)
    parser.add_argument("--out", type=Path)
    parser.add_argument(
        "--corpus", action="store_true", help="the corpus's jobs, not the store's"
    )
    parser.add_argument("--corpus-dir", type=Path, default=CORPUS)
    parser.add_argument(
        "--known",
        type=Path,
        nargs="*",
        default=[],
        help="reads of entries already made elsewhere (--corpus: not read again)",
    )
    args = parser.parse_args()
    args.out = args.out or (CORPUS_OUT if args.corpus else OUT)
    torch.set_num_threads(2)
    icon_set = icons()
    cache: dict = {}
    result = json.loads(args.out.read_text()) if args.out.is_file() else {}
    if args.corpus:
        done = set(result)
        for path in args.known:
            done |= set(json.loads(path.read_text()))
        todo = corpus_todo(args.corpus_dir, done)
    else:
        todo = [
            (entry_name(args.store, e), json.loads((e / "meta.json").read_text()))
            for e in entries(args.store)
            if entry_name(args.store, e) not in result
        ]
    for i, (name, meta) in enumerate(todo):
        started = time.time()
        try:
            waves = read_waves(entry_pictures(meta), icon_set, cache)
        except (RuntimeError, ValueError) as error:
            print(f"{name}: {error}", flush=True)
            continue
        result[name] = {str(w["wave"]): r for w, r in zip(meta.get("waves", []), waves)}
        if (i + 1) % 10 == 0 or i + 1 == len(todo):
            args.out.write_text(json.dumps(result, indent=1) + "\n")
        print(
            f"step {i + 1}/{len(todo)} {name}: "
            + ", ".join(
                f"w{k} {r['class']} {r['score']}" for k, r in result[name].items()
            )
            + f" ({time.time() - started:.0f} s)",
            flush=True,
        )
    args.out.write_text(json.dumps(result, indent=1) + "\n")
    read = [r for waves in result.values() for r in waves.values()]
    print(
        f"done; {len(result)} entries, {sum(r['key'] is not None for r in read)} of {len(read)} waves read",
        flush=True,
    )


if __name__ == "__main__":
    main()
