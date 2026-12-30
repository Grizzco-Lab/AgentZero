"""The weapon handed out for the King Salmonid's wave, and the crew's in it.

The game gives every player a weapon again at the extra wave's start (in a regular shift the one of the four they have not
had yet): its banner stands from 2 to 6 s after the start, and the four crew tiles change with it.

frames: the banner's and the crew's crops of the extra waves not labelled yet, from their videos (the copy on this machine
where there is one), into the work folder's extrawave/<job>.npz. label: those files into extrawave.json, {job: {"banner":
[key, score, second, its score], "notice": the same, "tiles": [[key, score, second, its score, down], x4]}}, the jobs
labelled before kept.
"""

import json
import multiprocessing as mp
import os
from pathlib import Path

import numpy as np
import torch
from torchcodec.decoders import VideoDecoder

from agentzero.catalog import LOCAL, WORK
from agentzero.state import intros, signals, waves, weapons

KEPT = WORK / "extrawave"
OUT = WORK / "extrawave.json"
AT = (2.5, 3.25, 4.0, 4.75, 5.5)
BANNER = (440, 640, 750, 950)
"""Where the banner's icon stands at 720p, with room about it (it hangs under the Egg Cannon's notice): y0, y1, x0, x1."""


def times(start_s: float) -> list[float]:
    return [round(start_s + s, 3) for s in AT]


def crops(frames: list[np.ndarray]) -> dict[str, np.ndarray]:
    """The parts kept of 720p frames."""
    return {"banner": np.stack([intros.crop(f, BANNER) for f in frames]), "hud": np.stack([intros.crop(f, intros.HUD_BOX) for f in frames])}


def save(name: str, frames: list[np.ndarray]) -> None:
    KEPT.mkdir(parents=True, exist_ok=True)
    path = KEPT / (name.replace("/", "__") + ".npz")
    tmp = path.with_suffix(".part.npz")
    np.savez_compressed(tmp, **crops(frames))
    tmp.rename(path)


def labelled() -> dict:
    return json.loads(OUT.read_text()) if OUT.is_file() else {}


def frames(jobs: list[dict]) -> None:
    """The crops of these jobs' extra waves, but of those labelled or kept already."""
    done, items = labelled(), []
    for job in jobs:
        name = waves.job_name(job)
        if name in done or (KEPT / (name.replace("/", "__") + ".npz")).is_file():
            continue
        here = LOCAL / Path(job["video"]).relative_to(waves.CORPUS)
        items += [{"name": name, "video": str(here if here.exists() else job["video"]), "start_s": w["start_s"]} for w in job["waves"] if w.get("extra")]
    torch.set_num_threads(1)
    video = decoder = None
    for x in sorted(items, key=lambda x: (x["video"], x["start_s"])):
        if x["video"] != video:
            video = x["video"]
            decoder = VideoDecoder(video, dimension_order="NHWC", seek_mode="approximate", num_ffmpeg_threads=1)
        end = decoder.metadata.end_stream_seconds or 0
        wanted = [t for t in times(x["start_s"]) if t < end]
        if not wanted:
            print(x["name"], "outside the video", flush=True)
            continue
        try:
            save(x["name"], [signals.picture(f) for f in decoder.get_frames_played_at(wanted).data.numpy()])
        except (RuntimeError, ValueError) as error:
            print(x["name"], error, flush=True)


def ranked(best: np.ndarray, keys: list[str]) -> list:
    a, b = np.argsort(best)[::-1][:2]
    return [keys[a], round(float(best[a]), 3), keys[b], round(float(best[b]), 3)]


def label_part(paths: list[Path]) -> dict:
    os.nice(19)
    torch.set_num_threads(1)
    icon_set, rare_set = weapons.icons(), waves.rare_icons()
    keys, rare_keys = [i["key"] for i, _ in icon_set], [i["key"] for i, _ in rare_set]
    bank = intros.hud_bank([intros.hud_icon(i) for i, _ in icon_set])
    plain = {w: weapons.templates(icon_set, w) for w in (110, 116, 122)}
    rare = {w: weapons.templates(rare_set, w) for w in (108, 120)}
    out = {}
    for path in paths:
        d = np.load(path)
        n = len(d["banner"])
        dark, orange = np.zeros(len(keys)) - 1, np.zeros(len(rare_keys)) - 1
        for im in d["banner"]:
            grey = torch.from_numpy(im.astype(np.float32).mean(2))
            for t in plain.values():
                dark = np.maximum(dark, weapons.ncc_best(grey, t).numpy())
            for t in rare.values():
                orange = np.maximum(orange, weapons.ncc_best(grey, t).numpy())
        got = intros.wave_slots(d["hud"], np.zeros(n), bank)
        tiles = []
        if got:
            for s in range(4):
                tiles.append([*ranked(got[0][s], keys), bool(got[1][s])])
        out[path.stem.replace("__job-", "/job-")] = {"banner": ranked(dark, keys), "notice": ranked(orange, rare_keys), "tiles": tiles}
    return out


def label() -> None:
    out = labelled()
    paths = sorted(p for p in KEPT.glob("*.npz") if not p.name.endswith(".part.npz") and p.stem.replace("__job-", "/job-") not in out)
    parts = [paths[i : i + 25] for i in range(0, len(paths), 25)]
    with mp.get_context("spawn").Pool(2) as pool:
        for part in pool.imap_unordered(label_part, parts):
            out.update(part)
    OUT.write_text(json.dumps(out) + "\n")
    print(len(paths), "extra waves labelled,", len(out), "in all", flush=True)
