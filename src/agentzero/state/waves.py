"""Stage, weapon and mode of every wave of AgentZero's data, verified.

One row per wave of the corpus's jobs (Azu's and the other top players',
``segments.jsonl``, the dives too; the player's own archive's too,
:data:`~agentzero.policy.corpus.OWN_ARCHIVE`, its rows with the jobs'
``player``, ``dataset`` and ``provenance``) and of the player's job
sessions (the wave tables of ``sessions.json``), in ``runs/scores/waves.json``: the
stage (Lean's ``Cop_*`` key and its English name), the weapon in hand
(Lean's key and class), the mode (normal, eggstra, big_run, private) and
a confidence and a source for each. Built in steps, each resumable, its
work kept under :data:`CACHE`:

- ``read``: per job, on the CPU, only the frames needed from the source
  video (the Dropbox mount): the lead-in, :data:`LEAD_S` before wave 1 to
  :data:`LEAD_END_S` before it at one frame a second (the previous job's
  results and pay, the lobby, matchmaking or the private room, and the
  intro's title card: Salmon Run's logo with the stage's name under it),
  and each wave's countdown, :data:`BANNER_S` (Grizzco's banner with the
  weapon it hands out, a "?" before a random one, the orange notice of a
  Grizzco weapon). Kept per job (``jobs/<name>.npz``): thumbnails of the
  lead-in, the logo's score per frame, the bottom left of the best title
  frames, the banner's region of every frame that shows its box and the
  notice's of every orange one.
- ``weapons``: :mod:`agentzero.state.weapons`'s reader on the box frames
  after the last "?" (:func:`read_boxes`), else Grizzco's weapon from its
  notice (:func:`read_rares`).
- ``extras``: the weapon handed out for the King Salmonid's (the extra)
  wave, whose banner shows after its start (:data:`EXTRA_S`), read from
  the source video (:func:`read_extra`, ``extras.json``).
- ``strips``: the title frames' names grouped by likeness on a contact
  sheet, to name by eye (:data:`NAMED`).
- ``stages``: each title frame's name against :data:`NAMED`'s
  (:func:`name_mask`: the white letters with their dark outline): the best
  stage at :data:`STAGE_MATCH` with a lead of :data:`STAGE_MARGIN`, else
  none.
- ``screens``: the lead-in's screens that tell a private job (the private
  room, the "Retry?" prompt) from a public one (matchmaking, the catalog's
  panel after the pay), :data:`SCREENS`.
- ``table``: the rows (:func:`table`): a job without a title frame takes
  the stage of its rotation window (:func:`rotations`, :func:`copied_stages`),
  an Eggstra Work job its event's, a Big Run job its Big Run's; the mode
  from the waves, the lead-in, the stage and the event dates
  (:func:`job_mode`); the extra wave takes its own banner's weapon, none
  when that is unread (never wave 3's).
- ``check``: a page of sampled waves (:data:`CHECK`: each wave's title and
  banner frames beside its labels) for the user to mark wrong fields.

Usage::

    uv run python -m agentzero.state.waves read [--workers 4] [--only NAME ...]
    uv run python -m agentzero.state.waves weapons [--workers 3]
    uv run python -m agentzero.state.waves extras [--workers 3]
    uv run python -m agentzero.state.waves strips      # the groups to name by eye
    uv run python -m agentzero.state.waves stages
    uv run python -m agentzero.state.waves screens
    uv run python -m agentzero.state.waves table
    uv run python -m agentzero.state.waves check [--n 40] [--seed 0]
"""

import argparse
import io
import json
import multiprocessing as mp
import os
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.nn import functional as F
from torchcodec.decoders import VideoDecoder

from agentzero.corpus import eggs, hud
from agentzero.corpus.store import MARK_FIELDS, read_segments
from agentzero.data.session import read_sessions
from agentzero.policy.corpus import CORPUS, OWN_ARCHIVE
from agentzero.state import signals, weapons

CACHE = Path.home() / ".cache" / "nosnap" / "waves"
"""Local work folder (never synced): per-job reads, references, sheets."""
OUT = Path(__file__).resolve().parents[3] / "runs" / "scores" / "waves.json"
DATASET = Path(
    os.environ.get("AGENTZERO_DATASET", "/home/cjr/DropboxRemote/SalmonRun/Dataset")
)
"""The player's sessions (as :mod:`agentzero.refresh`'s)."""

LEAD_S = 60
LEAD_END_S = 8
"""The lead-in's frames: from ``LEAD_S`` to ``LEAD_END_S`` seconds before
wave 1's countdown, one a second (the title card shows 15 to 30 s before
it, the lobby and the previous job's results before that)."""
BANNER_S = range(12, 0, -1)
"""Seconds before a wave's countdown read for its banner: a weapon's box
shows from about 10 s before; a random weapon's "?" turns into it as late
as 3 s before."""
THUMB = (320, 180)

LOGO = (560, 655, 40, 330)
"""Salmon Run's logo on the title card at 720p: ``y0, y1, x0, x1``."""
LOGO_REFERENCE = ("AzuJETMAN/wq-8vgDmcig.mp4", 478.0)
"""A title frame (checked by eye: job 1's intro, 22.5 s before wave 1)
whose logo is the reference."""
TITLE = (520, 720, 0, 640)
"""The title card's corner kept per job (the logo and the stage's name)."""
TITLE_KEEP = 3

QUESTION = (470, 570, 820, 910)
"""The "?" of a random weapon in the banner's box at 720p."""
QUESTION_REFERENCE = ("miyumiyu_chan/jy5i3EOz6Mg.mp4", 536.5)
RARE = (460, 600, 760, 960)
"""The orange notice of a Grizzco weapon ("Rare weapon!"), its icon on
the left, at 720p."""


def grey(frame: np.ndarray, box: tuple[int, int, int, int]) -> np.ndarray:
    """A region of an RGB frame (``y0, y1, x0, x1``) in grey, float32."""
    y0, y1, x0, x1 = box
    return frame[y0:y1, x0:x1].astype(np.float32).mean(2)


def ncc_search(image: np.ndarray, template: np.ndarray) -> float:
    """The best normalised correlation of ``template`` over ``image``."""
    tpl = torch.from_numpy(template - template.mean())
    tpl = tpl / (tpl.norm() + 1e-6)
    return float(weapons.ncc_best(torch.from_numpy(image), tpl[None, None])[0])


def padded(box: tuple[int, int, int, int], pad: int) -> tuple[int, int, int, int]:
    y0, y1, x0, x1 = box
    return (max(0, y0 - pad), y1 + pad, max(0, x0 - pad), x1 + pad)


def reference_frame(video: str, t: float) -> np.ndarray:
    """One frame of a corpus video (720p RGB)."""
    path = CORPUS / video
    cached = CACHE / "refs" / f"{Path(video).stem}-{t:.1f}.png"
    if cached.is_file():
        return np.asarray(Image.open(cached).convert("RGB"))
    decoder = VideoDecoder(str(path), dimension_order="NHWC", seek_mode="approximate")
    frame = signals.picture(decoder.get_frames_played_at([t]).data.numpy()[0])
    cached.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(frame).save(cached)
    return frame


def templates() -> dict[str, np.ndarray]:
    """The logo's and the "?"'s reference crops (grey)."""
    return {
        "logo": grey(reference_frame(*LOGO_REFERENCE), LOGO),
        "question": grey(reference_frame(*QUESTION_REFERENCE), QUESTION),
    }


def job_name(job: dict) -> str:
    """A corpus job's entry name (as the store's): ``<video id>/job-NN``;
    a session's ``sessions/<session>/<segment stem>``."""
    if job.get("kind") == "session":
        return f"sessions/{job['session']}/{Path(job['segment']).stem}"
    return f"{job['id']}/job-{job['job']:02d}"


def cache_file(name: str) -> Path:
    return CACHE / "jobs" / (name.replace("/", "__") + ".npz")


def read_files() -> list[Path]:
    """The jobs read so far (their ``npz``, the ones being written left out)."""
    return sorted(
        p for p in (CACHE / "jobs").glob("*.npz") if not p.name.endswith(".part.npz")
    )


def session_jobs(entries: dict | None = None) -> list[dict]:
    """The player's job sessions as jobs: each segment with a wave table in
    ``sessions.json`` (the bot's runs and the practice left out), wave 4 an
    extra wave unless a wave 5 follows."""
    entries = read_sessions() if entries is None else entries
    out = []
    for session, entry in sorted(entries.items()):
        if entry.get("bot") or entry.get("practice"):
            continue
        for segment, waves in ((entry.get("hud") or {}).get("waves") or {}).items():
            if not waves:
                continue
            numbers = {w["wave"] for w in waves}
            out.append(
                {
                    "kind": "session",
                    "session": session,
                    "segment": segment,
                    "video": str(DATASET / session / segment),
                    "date": session[:10],
                    "waves": [
                        {
                            "wave": w["wave"],
                            "start_s": w["start_s"],
                            "end_s": w["end_s"],
                            "extra": w["wave"] == 4 and 5 not in numbers,
                        }
                        for w in waves
                    ],
                }
            )
    return out


def unmarked_extra(job: dict, readings: list[dict]) -> bool:
    """Whether a job's fourth wave is the King Salmonid's though the index
    does not mark it: waves 1 to 4, a first wave that asks for more than
    Eggstra Work's 10 eggs, and no egg counter in any of the fourth's HUD
    ``readings`` (the extra wave shows none). Of the 30 such jobs of the
    top players 9 are: 0 of 20 to 26 readings, against 78% and more."""
    if [w["wave"] for w in job["waves"]] != [1, 2, 3, 4]:
        return False
    if any(w.get("extra") for w in job["waves"]):
        return False
    seen = [
        [r["eggs"] for r in readings if start <= r["t"] < end]
        for start, end in eggs.wave_windows(job)
    ]
    asked = [e[1] for e in seen[0] if e]
    return bool(
        asked
        and np.median(asked) > 10
        and any(seen[2])
        and seen[3]
        and not any(seen[3])
    )


def corpus_jobs(corpus: Path = CORPUS) -> list[dict]:
    """Every job of the corpus's index, the dives too, with its video's
    title (``manifest.jsonl``) and a King Salmonid's wave the index left
    unmarked marked (:func:`unmarked_extra`, from the video's HUD track)."""
    titles = {}
    for line in (corpus / "manifest.jsonl").read_text().splitlines():
        entry = json.loads(line)
        titles[entry["id"]] = entry.get("title")
    out = []
    for job in read_segments(corpus / "segments.jsonl", dives=True):
        out.append(
            {
                "kind": "corpus",
                **job,
                "video": str(corpus / job["video"]),
                "title": titles.get(job["id"]),
            }
        )
    tracks: dict[Path, list[dict]] = {}
    for job in out:
        if [w["wave"] for w in job["waves"]] != [1, 2, 3, 4]:
            continue
        track = Path(job["video"]).with_suffix(".track.jsonl.gz")
        if not track.is_file():
            continue
        if track not in tracks:
            tracks[track] = hud.track_readings(track)
        if unmarked_extra(job, tracks[track]):
            job["waves"][3]["extra"] = True
    return out


def all_jobs() -> list[dict]:
    """The top players' jobs, the player's own archive's (once it has an
    index) and the player's job sessions."""
    own = OWN_ARCHIVE / "segments.jsonl"
    return (
        corpus_jobs()
        + (corpus_jobs(OWN_ARCHIVE) if own.is_file() else [])
        + session_jobs()
    )


def lead_times(job: dict, end_s: float) -> list[float]:
    """The lead-in's times (none when the job's first wave is not 1)."""
    first = min(job["waves"], key=lambda w: w["start_s"])
    if first["wave"] != 1:
        return []
    w1 = first["start_s"]
    return [w1 - s for s in range(LEAD_S, LEAD_END_S - 1, -1) if 0 <= w1 - s < end_s]


def read_job(job: dict, refs: dict[str, np.ndarray]) -> dict:
    """The frames of one job that the later steps need (see the module
    docs), as arrays for an ``npz``."""
    decoder = VideoDecoder(
        job["video"],
        dimension_order="NHWC",
        seek_mode="approximate",
        num_ffmpeg_threads=1,
    )
    end = decoder.metadata.end_stream_seconds or float("inf")
    lead = lead_times(job, end)
    banner = []
    for wave in job["waves"]:
        if wave.get("extra"):
            continue
        for s in BANNER_S:
            t = wave["start_s"] - s
            if 0 <= t < end:
                banner.append((t, wave["wave"]))
    times = sorted({round(t, 3) for t in lead} | {round(t, 3) for t, _ in banner})
    # a job with nothing to read (only an extra wave, or wave 1 outside the
    # video) still gets every array, empty: the later steps read them all
    frames = {}
    for i in range(0, len(times), 16):
        chunk = times[i : i + 16]
        for t, f in zip(chunk, decoder.get_frames_played_at(chunk).data.numpy()):
            frames[t] = signals.picture(f)
    out: dict = {}
    # the lead-in: thumbnails, the logo's score, the best title frames
    jpeg, offsets, logo = bytearray(), [0], []
    for t in lead:
        f = frames[round(t, 3)]
        buf = io.BytesIO()
        Image.fromarray(f).resize(THUMB, Image.BILINEAR).save(buf, "JPEG", quality=70)
        jpeg += buf.getvalue()
        offsets.append(len(jpeg))
        logo.append(ncc_search(grey(f, padded(LOGO, 6)), refs["logo"]))
    out["lead_t"] = np.asarray(lead, np.float32)
    out["lead_logo"] = np.asarray(logo, np.float32)
    out["lead_jpeg"] = np.frombuffer(bytes(jpeg), np.uint8)
    out["lead_off"] = np.asarray(offsets, np.int64)
    best = [lead[k] for k in np.argsort(logo)[::-1][:TITLE_KEEP]] if lead else []
    out["title_t"] = np.asarray(best, np.float32)
    y0, y1, x0, x1 = TITLE
    out["title"] = np.asarray(
        [frames[round(t, 3)][y0:y1, x0:x1].mean(2).astype(np.uint8) for t in best],
        np.uint8,
    ).reshape(-1, y1 - y0, x1 - x0)
    # the banners: the box's darkness, the "?", the orange notice
    y0, y1, x0, x1 = weapons.REGION
    dark, question, orange, boxes, box_idx, rares, rare_idx = [], [], [], [], [], [], []
    for k, (t, _) in enumerate(banner):
        f = frames[round(t, 3)]
        region = f[y0:y1, x0:x1].astype(np.float32).mean(2)
        dark.append(float((region < weapons.DARK).mean()))
        question.append(ncc_search(grey(f, padded(QUESTION, 8)), refs["question"]))
        r0, r1, c0, c1 = RARE
        rgb = f[r0:r1, c0:c1].astype(np.int16)
        is_orange = (
            (rgb[..., 0] > 150)
            & (rgb[..., 1] > 40)
            & (rgb[..., 1] < 140)
            & (rgb[..., 2] < 60)
        )
        orange.append(float(is_orange.mean()))
        if dark[-1] >= 0.5:  # kept a little below the reader's own floor
            boxes.append(region.astype(np.uint8))
            box_idx.append(k)
        if orange[-1] >= 0.25:
            rares.append(f[r0:r1, c0:c1])
            rare_idx.append(k)
    out["ban_t"] = np.asarray([t for t, _ in banner], np.float32)
    out["ban_wave"] = np.asarray([w for _, w in banner], np.int16)
    out["ban_dark"] = np.asarray(dark, np.float32)
    out["ban_q"] = np.asarray(question, np.float32)
    out["ban_orange"] = np.asarray(orange, np.float32)
    out["box"] = np.asarray(boxes, np.uint8).reshape(-1, y1 - y0, x1 - x0)
    out["box_idx"] = np.asarray(box_idx, np.int32)
    r0, r1, c0, c1 = RARE
    out["rare"] = np.asarray(rares, np.uint8).reshape(-1, r1 - r0, c1 - c0, 3)
    out["rare_idx"] = np.asarray(rare_idx, np.int32)
    return out


def _worker(todo: list[dict]) -> None:
    """Read ``todo``'s jobs into the cache, one after another."""
    os.nice(19)
    torch.set_num_threads(1)
    refs = templates()
    for k, job in enumerate(todo):
        name = job_name(job)
        path = cache_file(name)
        if path.is_file():
            continue
        started = time.time()
        try:
            arrays = read_job(job, refs)
        except (RuntimeError, ValueError, OSError) as error:
            print(f"{name}: {error}", flush=True)
            continue
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".part.npz")
        np.savez_compressed(tmp, meta=np.asarray(json.dumps(job)), **arrays)
        tmp.rename(path)
        logo = arrays.get("lead_logo")
        print(
            f"{k + 1}/{len(todo)} {name}: logo {float(logo.max()) if logo is not None and len(logo) else 0:.2f}"
            f" boxes {len(arrays.get('box_idx', []))} rare {len(arrays.get('rare_idx', []))}"
            f" ({time.time() - started:.0f} s)",
            flush=True,
        )


def read_all(workers: int, only: list[str]) -> None:
    """``read``: every job not read yet, by ``workers`` processes, one
    video's jobs in order (the mount reads each part of a file once)."""
    templates()  # the references, once, before the workers start
    todo = [j for j in all_jobs() if not only or any(o in job_name(j) for o in only)]
    todo = [j for j in todo if not cache_file(job_name(j)).is_file()]
    todo.sort(key=lambda j: (j["video"], min(w["start_s"] for w in j["waves"])))
    print(f"{len(todo)} jobs to read", flush=True)
    if workers <= 1:
        _worker(todo)
        return
    # each worker takes whole videos, so two never read one file at once
    videos = sorted({j["video"] for j in todo})
    share = {v: i % workers for i, v in enumerate(videos)}
    parts = [[j for j in todo if share[j["video"]] == w] for w in range(workers)]
    with mp.get_context("spawn").Pool(workers) as pool:
        pool.map(_worker, parts)


QUESTION_MATCH = 0.8
"""A box frame shows a random weapon's "?" from this score (by eye: the
"?" scores 0.99 to 1.0, a weapon's icon at most about 0.55)."""
NOTICE_ORANGE = (238, 92, 8)
"""The orange of a Grizzco weapon's notice, behind its icon."""
RARE_WIDTHS = (96, 108, 120, 132)
RARE_MATCH = 0.5
RARE_MARGIN = 0.15
"""A Grizzco weapon's notice: its icon, tilted on the notice, scores 0.53
to 0.72 with a lead of 0.17 or more over the second (by eye on the first
Big Run's notices)."""
WIDE_MATCH = 0.7
WIDE_MARGIN = 0.15
"""A box read below the banner reader's floor is taken with this lead
(the Bloblobber's icon scores 0.74 with leads of 0.17 to 0.32; frames
without the box and the "?" are left out before reading)."""


def box_templates(icon_set: list, cache: dict, width: int) -> torch.Tensor:
    if width not in cache:
        cache[width] = weapons.templates(icon_set, width)
    return cache[width]


BOX_WIDTH = 116
"""The banner draws the weapon's icon 116 pixels wide at 720p: the width
every true read of the first jobs scored best at, of 92 to 152."""
ICON_AT = (29, 32)
"""Where the icon's top left sits in :data:`~agentzero.state.weapons.REGION`
(every confident read of 25 jobs within 2 pixels of it)."""
SLACK = 14
FINE_WIDTHS = (110, 113, 119, 122)
FINE_TOP = 5
FRAMES = 3
"""Every box frame is read at :data:`BOX_WIDTH` within :data:`SLACK`
pixels of :data:`ICON_AT`; the :data:`FRAMES` that look most like a banner
(their best weapon's score) are read again with each one's best
:data:`FINE_TOP` weapons at :data:`FINE_WIDTHS` (a dark stage passes the
box's darkness test too)."""


def icon_window(crop: np.ndarray) -> torch.Tensor:
    y, x = ICON_AT
    y0, x0 = max(0, y - SLACK), max(0, x - SLACK)
    span = max(FINE_WIDTHS) + 2 * SLACK
    return torch.from_numpy(crop[y0 : y0 + span, x0 : x0 + span].astype(np.float32))


def read_boxes(crops: list[np.ndarray], icon_set: list, cache: dict) -> dict:
    """The best weapon over a wave's box frames (grey crops of
    :data:`~agentzero.state.weapons.REGION`; see :data:`FRAMES`), ranked
    as the banner reader ranks it: every weapon's best score over the
    frames and widths, the best taken at
    :data:`~agentzero.state.weapons.MATCH` with a lead of
    :data:`~agentzero.state.weapons.MARGIN` (or the wider rule)."""
    keys = [item["key"] for item, _ in icon_set]
    coarse = [
        weapons.ncc_best(
            icon_window(crop), box_templates(icon_set, cache, BOX_WIDTH)
        ).numpy()
        for crop in crops
    ]
    best = np.max(coarse, axis=0)
    for k in np.argsort([c.max() for c in coarse])[::-1][:FRAMES]:
        image = icon_window(crops[k])
        top = np.argsort(coarse[k])[::-1][:FINE_TOP].copy()
        for width in FINE_WIDTHS:
            fine = weapons.ncc_best(
                image, box_templates(icon_set, cache, width)[top]
            ).numpy()
            best[top] = np.maximum(best[top], fine)
    out = ranked(
        dict(zip(keys, best.tolist())), weapons.MATCH, weapons.MARGIN, wide=True
    )
    out["frame"] = int(np.argmax([c.max() for c in coarse]))
    return out


def ranked(
    best: dict[str, float], match: float, margin: float, wide: bool = False
) -> dict:
    """The best key of ``best`` (key -> score) when it scores ``match`` with
    a lead of ``margin`` over the second (or, ``wide``, :data:`WIDE_MATCH`
    with :data:`WIDE_MARGIN`), with both scores."""
    order = sorted(best.items(), key=lambda kv: -kv[1])
    (key, score), (second, second_score) = order[0], order[1]
    found = key if score >= match and score - second_score >= margin else None
    if (
        found is None
        and wide
        and score >= WIDE_MATCH
        and score - second_score >= WIDE_MARGIN
    ):
        found = key
    return {
        "key": found,
        "class": weapons.weapon_class(found),
        "score": round(score, 3),
        "best": key,
        "second": second,
        "second_score": round(second_score, 3),
    }


def rare_icons() -> list[tuple[dict, np.ndarray]]:
    """Grizzco's weapons with their icons in grey on the notice's orange."""
    out = []
    for item in json.loads(weapons.ITEMS.read_text())["value"]:
        if item["kind"] != "weapon" or not item.get("grizzco"):
            continue
        icon = Image.open(weapons.ICONS / item["icon"]).convert("RGBA")
        back = Image.new("RGBA", icon.size, (*NOTICE_ORANGE, 255))
        back.alpha_composite(icon)
        out.append((item, np.asarray(back.convert("L")).astype(np.float32)))
    return out


def read_rares(crops: list[np.ndarray], rare_set: list, cache: dict) -> dict:
    """The best Grizzco weapon over a wave's notice frames (RGB crops of
    :data:`RARE`)."""
    best: dict[str, float] = {}
    frame_best = []
    for crop in crops:
        image = torch.from_numpy(crop.astype(np.float32).mean(2))
        top = -1.0
        for width in RARE_WIDTHS:
            if ("rare", width) not in cache:
                cache[("rare", width)] = weapons.templates(rare_set, width)
            scores = weapons.ncc_best(image, cache[("rare", width)]).tolist()
            top = max(top, *scores)
            for (item, _), value in zip(rare_set, scores):
                best[item["key"]] = max(best.get(item["key"], -1.0), value)
        frame_best.append(top)
    return ranked(best, RARE_MATCH, RARE_MARGIN) | {"frame": int(np.argmax(frame_best))}


def wave_weapons(arrays, icon_set: list, rare_set: list, cache: dict) -> dict:
    """Each read wave's weapon (wave number -> the read): the box frames
    after the last "?" (:func:`read_boxes`), else Grizzco's notice."""
    out = {}
    box_of = {int(k): i for i, k in enumerate(arrays["box_idx"])}
    rare_of = {int(k): i for i, k in enumerate(arrays["rare_idx"])}
    waves = arrays["ban_wave"]
    for wave in sorted({int(w) for w in waves}):
        idx = [k for k in range(len(waves)) if waves[k] == wave]
        boxed = [
            k
            for k in idx
            if arrays["ban_dark"][k] >= weapons.DARK_SHARE and k in box_of
        ]
        asked = [k for k in boxed if arrays["ban_q"][k] >= QUESTION_MATCH]
        after = [k for k in boxed if not asked or k > asked[-1]]
        after = [k for k in after if arrays["ban_q"][k] < QUESTION_MATCH]
        picks = after
        read = {"key": None, "class": None, "score": None}
        if picks:
            read = read_boxes(
                [arrays["box"][box_of[k]] for k in picks], icon_set, cache
            )
            read["source"] = "banner"
            picks = [picks[read.pop("frame")]]
        rares = [k for k in idx if k in rare_of]
        if read["key"] is None and rares:
            rare = read_rares(
                [arrays["rare"][rare_of[k]] for k in rares], rare_set, cache
            )
            rares = [rares[rare.pop("frame")]]
            if rare["key"] is not None or not picks:
                read = rare | {"source": "notice"}
                picks = []
        read["random"] = bool(asked)
        read["box_frames"] = len(boxed)
        read["t"] = [round(float(arrays["ban_t"][k]), 1) for k in (picks or rares)]
        out[wave] = read
    return out


def _weapons_worker(paths: list[Path]) -> dict:
    os.nice(19)
    torch.set_num_threads(1)
    icon_set, rare_set, cache = weapons.icons(), rare_icons(), {}
    out = {}
    for path in paths:
        data = np.load(path)
        name = job_name(json.loads(str(data["meta"])))
        out[name] = {
            str(w): r for w, r in wave_weapons(data, icon_set, rare_set, cache).items()
        }
    return out


def read_weapons(workers: int) -> dict:
    """``weapons``: every read job's waves (``weapons.json`` in the cache:
    name -> wave -> read), the jobs read before kept."""
    path = CACHE / "weapons.json"
    done = json.loads(path.read_text()) if path.is_file() else {}
    todo = [p for p in read_files() if p.stem.replace("__", "/") not in done]
    parts = [todo[i::workers] for i in range(workers)]
    with mp.get_context("spawn").Pool(workers) as pool:
        for part in pool.imap_unordered(_weapons_worker, parts):
            done.update(part)
    path.write_text(json.dumps(done, indent=0) + "\n")
    reads = [r for job in done.values() for r in job.values()]
    print(
        f"{len(done)} jobs, {sum(r['key'] is not None for r in reads)} of {len(reads)} waves read"
    )
    return done


EXTRA_S = (2.5, 3.25, 4.0, 4.75, 5.5)
"""Seconds after the extra wave's start read for its weapon: the game hands
one out again there (in a regular shift the one of the four the player has
not held yet), its banner up from about 2 to 6 s."""
EXTRA_BOX = (440, 640, 750, 950)
"""Where that banner's icon stands at 720p, with room about it (it hangs a
little lower than a countdown's, under the Egg Cannon's notice)."""
EXTRA_WIDTHS = (110, 116, 122)


def read_extra(
    crops: list[np.ndarray], icon_set: list, rare_set: list, cache: dict
) -> dict:
    """The weapon handed out for the extra wave, from RGB crops of
    :data:`EXTRA_BOX`: the banner's (at the banner reader's floors), else a
    Grizzco weapon's from its notice. On 433 jobs of the top players it is
    the crew tile's weapon on 343 of the 344 both readers tell."""
    keys = [item["key"] for item, _ in icon_set]
    best = np.full(len(keys), -1.0)
    for crop in crops:
        image = torch.from_numpy(crop.astype(np.float32).mean(2))
        for width in EXTRA_WIDTHS:
            scores = weapons.ncc_best(image, box_templates(icon_set, cache, width))
            best = np.maximum(best, scores.numpy())
    read = ranked(dict(zip(keys, best.tolist())), weapons.MATCH, weapons.MARGIN)
    if read["key"] is None:
        rare = read_rares(crops, rare_set, cache)
        rare.pop("frame")
        if rare["key"] is not None:
            return rare | {"source": "notice at the extra wave's start"}
    return read | {"source": "banner at the extra wave's start"}


def extra_label(read: dict | None) -> dict:
    """An extra wave's weapon for its row, from :func:`read_extra`'s read:
    none where it is unread, since wave 3's weapon is not kept."""
    read = read or {"key": None}
    out = {
        "key": read["key"],
        "class": weapons.weapon_class(read["key"]),
        "confidence": 0.0,
        "source": "unread: the extra wave hands out a new weapon",
    }
    if read["key"]:
        notice = read["source"].startswith("notice")
        out |= {"confidence": 0.95 if notice else 0.97, "source": read["source"]}
    return out | {k: read[k] for k in ("score", "second", "second_score") if k in read}


def _extras_worker(todo: list[dict]) -> dict:
    """The reads of ``todo``'s extra waves by job, from their videos."""
    os.nice(19)
    torch.set_num_threads(1)
    icon_set, rare_set, cache = weapons.icons(), rare_icons(), {}
    out, video, decoder = {}, None, None
    for job in todo:
        name = job_name(job)
        start = next(w["start_s"] for w in job["waves"] if w.get("extra"))
        try:
            if job["video"] != video:
                decoder = VideoDecoder(
                    job["video"],
                    dimension_order="NHWC",
                    seek_mode="approximate",
                    num_ffmpeg_threads=1,
                )
                video = job["video"]
            end = decoder.metadata.end_stream_seconds or float("inf")
            times = [t for t in (round(start + s, 3) for s in EXTRA_S) if t < end]
            if not times:
                continue
            frames = decoder.get_frames_played_at(times).data.numpy()
        except (RuntimeError, ValueError, OSError) as error:
            print(f"{name}: {error}", flush=True)
            continue
        y0, y1, x0, x1 = EXTRA_BOX
        crops = [signals.picture(f)[y0:y1, x0:x1] for f in frames]
        out[name] = read_extra(crops, icon_set, rare_set, cache) | {"t": times}
    return out


def read_extras(workers: int) -> dict:
    """``extras``: every extra wave's weapon (``extras.json`` in the cache:
    name -> the read), the jobs read before kept."""
    path = CACHE / "extras.json"
    done = json.loads(path.read_text()) if path.is_file() else {}
    todo = [
        j
        for j in all_jobs()
        if job_name(j) not in done and any(w.get("extra") for w in j["waves"])
    ]
    print(f"{len(todo)} extra waves to read", flush=True)
    todo.sort(key=lambda j: (j["video"], min(w["start_s"] for w in j["waves"])))
    share = {v: i % workers for i, v in enumerate(sorted({j["video"] for j in todo}))}
    parts = [[j for j in todo if share[j["video"]] == w] for w in range(workers)]
    with mp.get_context("spawn").Pool(workers) as pool:
        for part in pool.imap_unordered(_extras_worker, parts):
            done.update(part)
    path.write_text(json.dumps(done, indent=0) + "\n")
    print(f"{sum(r['key'] is not None for r in done.values())} of {len(done)} read")
    return done


LOGO_MATCH = 0.45
"""A lead-in frame shows the title card from this logo score (the title
frames score 0.84 to 1.0, over one stream's bright sky from about 0.55;
every other frame of the first jobs read under 0.3, and a frame mistaken
for one names no stage, so it stays unread)."""
NAME = (128, 192, 24, 472)
"""The stage's name in the kept title corner (:data:`TITLE`): ``y0, y1,
x0, x1``, left-aligned at about x = 50 in every language."""
LETTERS = 0.8
OUTLINE = 0.35
"""The name's letters are white with a dark outline: pixels from
``LETTERS`` of their region's 99th percentile (the card fades in and out,
so the letters are not always white) with a pixel at most ``OUTLINE`` of
it within 4 pixels (the outline; the stage's lights beside a name have
none)."""
WIDTH_SLACK = 24
"""Two names whose letters' extents differ by more than this many pixels
are not alike (a short name never matches a longer one's start)."""


def name_region(title: np.ndarray) -> np.ndarray:
    y0, y1, x0, x1 = NAME
    return title[y0:y1, x0:x1]


def name_mask(title: np.ndarray) -> np.ndarray:
    """The letters of a title corner's name, blurred a pixel (0 to 255,
    float32)."""
    region = torch.from_numpy(name_region(title).astype(np.float32))
    top = max(float(np.percentile(region.numpy(), 99)), 120.0)
    darkest = -F.max_pool2d(-region[None, None], 9, stride=1, padding=4)[0, 0]
    letters = ((region >= LETTERS * top) & (darkest <= OUTLINE * top)).float() * 255.0
    return F.avg_pool2d(letters[None, None], 3, stride=1, padding=1)[0, 0].numpy()


def letters_extent(mask: np.ndarray, gap: int = 20) -> tuple[int, int] | None:
    """The name's columns: from the first column with letters to the last
    one before a gap of ``gap`` pixels (specks further right left out)."""
    cols = np.flatnonzero((mask > 127).sum(0) >= 3)
    if not len(cols):
        return None
    end = cols[0]
    for c in cols[1:]:
        if c - end > gap:
            break
        end = c
    return int(cols[0]), int(end) + 1


def name_similarity(
    candidate: np.ndarray, reference: np.ndarray, shift: int = 4
) -> float:
    """A name's likeness to a reference name: the best normalised
    correlation of their letters within ``shift`` pixels, over the
    reference's letters only; 0 when their extents differ by more than
    :data:`WIDTH_SLACK`."""
    ref, cand = letters_extent(reference), letters_extent(candidate)
    if (
        ref is None
        or cand is None
        or abs((cand[1] - cand[0]) - (ref[1] - ref[0])) > WIDTH_SLACK
    ):
        return 0.0
    x0, x1 = max(0, ref[0] - shift), min(reference.shape[1], ref[1] + shift)
    window = np.pad(candidate, shift)[:, x0 : x1 + 2 * shift]
    return ncc_search(window, reference[:, x0:x1])


def titles() -> dict[str, dict]:
    """Every read job's best title frame: name -> ``{logo, t, mask, crop}``
    (only jobs whose logo scores :data:`LOGO_MATCH`)."""
    out = {}
    for path in read_files():
        data = np.load(path)
        if not len(data["lead_logo"]) or not len(data["title"]):
            continue
        logo = float(data["lead_logo"].max())
        if logo < LOGO_MATCH:
            continue
        job = json.loads(str(data["meta"]))
        # of the best logo frames, the one whose name is brightest
        crop = max(data["title"], key=lambda c: np.percentile(name_region(c), 99))
        out[job_name(job)] = {
            "logo": logo,
            "t": float(data["title_t"][0]),
            "mask": name_mask(crop),
            "crop": crop,
            "job": job,
        }
    return out


def cluster_names(found: dict[str, dict], threshold: float = 0.85) -> list[list[str]]:
    """The title frames grouped by their names' likeness (each joins the
    first group whose first three members it matches at ``threshold``)."""
    groups: list[list[str]] = []
    for name, item in found.items():
        for group in groups:
            if (
                max(name_similarity(found[g]["mask"], item["mask"]) for g in group[:3])
                >= threshold
            ):
                group.append(name)
                break
        else:
            groups.append([name])
    return sorted(groups, key=len, reverse=True)


def strips_sheet() -> None:
    """``strips``: the title frames' names grouped, each group's first
    three on a contact sheet (``strips/groups.png``, ``groups.json``) to
    name by eye."""
    found = titles()
    groups = cluster_names(found)
    out = CACHE / "strips"
    out.mkdir(parents=True, exist_ok=True)
    (out / "groups.json").write_text(json.dumps(groups, indent=0))
    y0, y1, x0, x1 = NAME
    h, w = y1 - y0, x1 - x0
    sheet = Image.new("L", (3 * w, len(groups) * h))
    for i, group in enumerate(groups):
        for j, name in enumerate(group[:3]):
            crop = found[name]["crop"][y0:y1, x0:x1]
            sheet.paste(Image.fromarray(crop), (j * w, i * h))
    sheet.save(out / "groups.png")
    for i, group in enumerate(groups):
        print(i, len(group), group[:3])


KNOWLEDGE = Path("/home/cjr/DropboxRemote/SalmonRun/Knowledge")
"""Cuttlefish's knowledge folder: Lean's data (``raw/leanny``), the Eggstra
Work events (``corpus/eggstra_events.json``) and Inkipedia's list of Big
Runs (a document of ``docs/``)."""
BIG_RUNS_DOC = "a57e1b20a05f9671"
"""Inkipedia's "List of Big Runs in Splatoon 3" in the knowledge folder."""
BIG_RUN_DAYS = 2
"""A Big Run lasts 48 hours from its start."""


def stages() -> dict[str, dict]:
    """Salmon Run's stages from Lean's data (``CoopSceneInfo``, the newest
    version): ``Cop_*`` key -> ``{en, ja, zh, big_run}``."""
    root = KNOWLEDGE / "raw" / "leanny" / "splat3" / "data"
    version = max((root / "mush").iterdir(), key=lambda d: int(d.name))
    names = {
        lang: json.loads((root / "language" / f"{code}.json").read_text())[
            "CommonMsg/Coop/CoopStageName"
        ]
        for lang, code in (("en", "EUen"), ("ja", "JPja"), ("zh", "CNzh"))
    }
    out = {}
    for row in json.loads((version / "CoopSceneInfo.json").read_text()):
        key = row["__RowId"]
        short = key.removeprefix("Cop_").removesuffix("00")
        out[key] = {lang: names[lang][short] for lang in names} | {
            "big_run": bool(row.get("IsBigRun"))
        }
    return out


def eggstra_events() -> list[dict]:
    """Eggstra Work's events (start, end, stage, weapons)."""
    path = KNOWLEDGE / "corpus" / "eggstra_events.json"
    return json.loads(path.read_text())["events"]


def big_runs() -> list[dict]:
    """The Big Runs in Inkipedia's list: ``{start, end, stage}`` (dates;
    the stage's English name, or "Multiple Sites")."""
    import re
    from datetime import datetime, timedelta

    text = json.loads((KNOWLEDGE / "docs" / f"{BIG_RUNS_DOC}.json").read_text())["text"]
    lines = [line.strip() for line in text.splitlines()]
    out = []
    for i, line in enumerate(lines):
        found = re.fullmatch(r"(\d+ \w+ \d{4}) at 00:00 UTC", line)
        if found:
            start = datetime.strptime(found.group(1) + " +0000", "%d %B %Y %z").date()
            stage = next(x for x in lines[i + 1 :] if x)
            out.append(
                {
                    "start": start,
                    "end": start + timedelta(days=BIG_RUN_DAYS),
                    "stage": stage,
                }
            )
    return out


def overlaps(day: str, start, end, slack_days: int = 1) -> bool:
    """Whether a video's date (a stream's, to the day) can fall within an
    event (``start`` to ``end``, dates), a day's slack on either side (the
    date is the stream's start, in the uploader's time zone or UTC)."""
    from datetime import date, timedelta

    d = date.fromisoformat(day)
    return start - timedelta(days=slack_days) <= d <= end + timedelta(days=slack_days)


NAMED: dict[str, str] = {
    # Cop_Shakeup, Japanese
    "-LAkdbOWJsM/job-00": "Cop_Shakeup",
    "-LAkdbOWJsM/job-01": "Cop_Shakeup",
    "-LAkdbOWJsM/job-02": "Cop_Shakeup",
    # Cop_Shakeup, Traditional Chinese
    "mzyQzjS43SQ/job-01": "Cop_Shakeup",
    "mzyQzjS43SQ/job-02": "Cop_Shakeup",
    "mzyQzjS43SQ/job-03": "Cop_Shakeup",
    # Cop_Shakeup, Simplified Chinese
    "sessions/2026-09-25_11-26-22/video-01": "Cop_Shakeup",
    # Cop_Shakerail, Japanese
    "1_vU1a0dwgI/job-00": "Cop_Shakerail",
    "1_vU1a0dwgI/job-01": "Cop_Shakerail",
    "1_vU1a0dwgI/job-02": "Cop_Shakerail",
    # Cop_Shakehighway, Japanese
    "7a_k-nosndQ/job-00": "Cop_Shakehighway",
    "7a_k-nosndQ/job-01": "Cop_Shakehighway",
    "7a_k-nosndQ/job-02": "Cop_Shakehighway",
    # Cop_Shakehighway, English
    "TJ69nYavcoQ/job-01": "Cop_Shakehighway",
    "TJ69nYavcoQ/job-02": "Cop_Shakehighway",
    "TJ69nYavcoQ/job-03": "Cop_Shakehighway",
    # Cop_Shakelift, Japanese
    "83rSXj_TVgo/job-00": "Cop_Shakelift",
    "83rSXj_TVgo/job-01": "Cop_Shakelift",
    "83rSXj_TVgo/job-02": "Cop_Shakelift",
    # Cop_Shakelift, Simplified Chinese
    "sessions/2026-09-27_13-20-24/video-01": "Cop_Shakelift",
    "sessions/2026-09-27_13-27-42/video-01": "Cop_Shakelift",
    "sessions/2026-09-27_13-35-01/video-01": "Cop_Shakelift",
    # Cop_Shakeship, Japanese
    "7eskLrp0xy4/job-01": "Cop_Shakeship",
    "7eskLrp0xy4/job-02": "Cop_Shakeship",
    "7eskLrp0xy4/job-03": "Cop_Shakeship",
    # Cop_Shakeship, Simplified Chinese
    "sessions/2026-09-30_18-35-48/video-01": "Cop_Shakeship",
    "sessions/2026-09-30_18-43-18/video-01": "Cop_Shakeship",
    "sessions/2026-09-30_18-57-15/video-01": "Cop_Shakeship",
    # Cop_Shakespiral, Japanese
    "JkE87ObYo-I/job-00": "Cop_Shakespiral",
    "JkE87ObYo-I/job-01": "Cop_Shakespiral",
    "JkE87ObYo-I/job-02": "Cop_Shakespiral",
    # Cop_Shakedent, Japanese
    "KiDx4xuSers/job-00": "Cop_Shakedent",
    "KiDx4xuSers/job-01": "Cop_Shakedent",
    "KiDx4xuSers/job-02": "Cop_Shakedent",
    # Cop_Shakedent, Traditional Chinese
    "oOIJ63A69rE/job-00": "Cop_Shakedent",
    "oOIJ63A69rE/job-01": "Cop_Shakedent",
    "oOIJ63A69rE/job-02": "Cop_Shakedent",
    # Cop_Section, Japanese
    "h72WiwrQfco/job-00": "Cop_Section",
    "h72WiwrQfco/job-01": "Cop_Section",
    "h72WiwrQfco/job-02": "Cop_Section",
    # Cop_Temple, Japanese
    "25D1lDlPCv4/job-00": "Cop_Temple",
    "25D1lDlPCv4/job-01": "Cop_Temple",
    "25D1lDlPCv4/job-02": "Cop_Temple",
    # Cop_Factory, Japanese
    "3DAGSopa42I/job-00": "Cop_Factory",
    "3DAGSopa42I/job-01": "Cop_Factory",
    "3DAGSopa42I/job-02": "Cop_Factory",
    # Cop_District00, Japanese
    "f2aTRLt0SH8/job-00": "Cop_District00",
    # Cop_Carousel, Japanese
    "8MTU0v4VxjI/job-00": "Cop_Carousel",
    "8MTU0v4VxjI/job-01": "Cop_Carousel",
    "8MTU0v4VxjI/job-02": "Cop_Carousel",
    "NdDWlneWB0w/job-03": "Cop_Carousel",
    # Cop_Upland, Japanese
    "NdDWlneWB0w/job-14": "Cop_Upland",
    "NdDWlneWB0w/job-15": "Cop_Upland",
}
"""Title frames whose stage is certain: the job -> its stage's key, each
name read by eye on the contact sheet of :func:`strips_sheet` (the name
under the logo, in the language of the console that played it; three of
each group of alike names, every group of the corpus and the sessions).
Frames whose name a stream's chat covers are left out: the chat, not the
name, made them alike."""
STAGE_MATCH = 0.85
STAGE_MARGIN = 0.15
"""A job's stage: the best stage's name scores this with this lead over the
second's (one name's frames score 0.99 against each other, two different
names at most 0.57)."""


def stage_references(found: dict[str, dict]) -> dict[str, list[np.ndarray]]:
    """Each stage's reference names (the masks of :data:`NAMED`'s title
    frames)."""
    refs: dict[str, list[np.ndarray]] = {}
    for name, key in NAMED.items():
        if name in found:
            refs.setdefault(key, []).append(found[name]["mask"])
    return refs


def read_stages() -> dict[str, dict]:
    """``stages``: every job's stage from its title frame (``stages.json``
    in the cache: name -> ``{key, score, best, second, second_score, logo,
    t}``; ``key`` None when unsure or no title frame)."""
    found = titles()
    refs = stage_references(found)
    out = {}
    for name, item in found.items():
        scores = {
            key: max(name_similarity(item["mask"], r) for r in masks)
            for key, masks in refs.items()
        }
        read = ranked(scores, STAGE_MATCH, STAGE_MARGIN)
        out[name] = {
            "key": read["key"],
            "score": read["score"],
            "best": read["best"],
            "second": read["second"],
            "second_score": read["second_score"],
            "logo": round(item["logo"], 3),
            "t": item["t"],
        }
    (CACHE / "stages.json").write_text(json.dumps(out, indent=0) + "\n")
    print(
        f"{len(out)} title frames, {sum(r['key'] is not None for r in out.values())} stages read"
    )
    return out


PRIVATE = (20, 60, 490, 780)
"""The private room's heading ("Waiting for the host's choice") at 720p,
shown after a private job while the host picks the next."""
PRIVATE_REFERENCE = ("AzuJETMAN/a7UaqbyTfiI.mp4", 843.5)
RETRY = (185, 220, 805, 1100)
"""The prompt "Retry?" at 720p, after a private job (the scenario streams
show it instead of the room)."""
RETRY_REFERENCE = ("AzuJETMAN/reW-AVIQ_Zg.mp4", 738.5)
MATCHMAKING = (28, 64, 30, 190)
"""The lobby's "Matchmaking..." box at 720p, top left while a public job
is being matched."""
MATCHMAKING_REFERENCE = ("AzuJETMAN/wq-8vgDmcig.mp4", 469.0)
CATALOG = (350, 392, 680, 880)
"""The catalog level's panel heading at 720p, after a public job's pay
(a private job pays nothing)."""
CATALOG_REFERENCE = ("AzuJETMAN/wq-8vgDmcig.mp4", 460.0)
SCREEN_MATCH = 0.8
"""A lead-in shows a screen from this score (by eye: the screens score 0.8
to 1.0, the rest under 0.7)."""


SCREENS = (
    ("private", PRIVATE, PRIVATE_REFERENCE),
    ("retry", RETRY, RETRY_REFERENCE),
    ("matchmaking", MATCHMAKING, MATCHMAKING_REFERENCE),
    ("catalog", CATALOG, CATALOG_REFERENCE),
)


def thumb_box(box: tuple[int, int, int, int]) -> tuple[int, int, int, int]:
    """A 720p box on the lead-in's thumbnails."""
    k = THUMB[0] / signals.PICTURE[1]
    return tuple(round(v * k) for v in box)


def screen_templates() -> dict[str, np.ndarray]:
    """Each of :data:`SCREENS`'s reference on a thumbnail (grey)."""
    out = {}
    for kind, box, (video, t) in SCREENS:
        thumb = np.asarray(
            Image.fromarray(reference_frame(video, t)).resize(THUMB, Image.BILINEAR)
        )
        out[kind] = grey(thumb, thumb_box(box))
    return out


def lead_thumbs(data) -> list[np.ndarray]:
    off, jpeg = data["lead_off"], data["lead_jpeg"]
    return [
        np.asarray(
            Image.open(io.BytesIO(jpeg[off[k] : off[k + 1]].tobytes())).convert("RGB")
        )
        for k in range(len(off) - 1)
    ]


def read_screens() -> dict[str, dict]:
    """``screens``: per job, each of :data:`SCREENS`'s best score over its
    lead-in and when (``screens.json`` in the cache)."""
    tpls = screen_templates()
    path = CACHE / "screens.json"
    out = json.loads(path.read_text()) if path.is_file() else {}
    for file in read_files():
        data = np.load(file)
        name = job_name(json.loads(str(data["meta"])))
        if name in out and all(kind in out[name] for kind, _, _ in SCREENS):
            continue
        scores = {kind: [] for kind, _, _ in SCREENS}
        for thumb in lead_thumbs(data):
            for kind, box, _ in SCREENS:
                scores[kind].append(
                    ncc_search(grey(thumb, padded(thumb_box(box), 3)), tpls[kind])
                )
        times = data["lead_t"].tolist()
        out[name] = {}
        for kind, values in scores.items():
            best = int(np.argmax(values)) if values else None
            out[name][kind] = round(values[best], 3) if values else None
            out[name][kind + "_t"] = times[best] if values else None
    path.write_text(json.dumps(out, indent=0) + "\n")
    print(
        f"{len(out)} jobs: "
        + ", ".join(
            f"{kind} in {sum((v[kind] or 0) >= SCREEN_MATCH for v in out.values())}"
            for kind, _, _ in SCREENS
        )
    )
    return out


def sequences(jobs: list[dict]) -> dict[str, list[dict]]:
    """The jobs in the order they were played: a video's, a day's sessions."""
    out: dict[str, list[dict]] = {}
    for job in jobs:
        key = job["date"] if job["kind"] == "session" else job["id"]
        out.setdefault(key, []).append(job)
    for seq in out.values():
        seq.sort(key=lambda j: (j.get("session", ""), j.get("job", 0)))
    return out


def weapon_confidence(read: dict) -> float:
    """A weapon read's confidence: a clear banner read 0.99, one near the
    reader's floor 0.9 (the user's check measures what these are worth)."""
    if read.get("key") is None:
        return 0.0
    if read.get("source") == "notice":
        return 0.9
    clear = read["score"] >= 0.85 and read["score"] - read["second_score"] >= 0.1
    return 0.99 if clear else 0.9


SCENARIO = ("シナリオ", "シナーリオ", "scenario")
"""A video titled with these plays scenario codes, which only private jobs
take."""


def lobby(screen: dict) -> str | None:
    """What a job's lead-in says of it: ``private`` (the private room or the
    "Retry?" prompt), ``public`` (matchmaking or the catalog's panel after
    the pay), or None."""
    hit = lambda kind: (screen.get(kind) or 0) >= SCREEN_MATCH
    if hit("private") or hit("retry"):
        return "private"
    if hit("matchmaking") or hit("catalog"):
        return "public"
    return None


def job_mode(job: dict, stage: str | None, side: dict, info: dict) -> dict:
    """A job's mode: ``{mode, confidence, evidence}`` (normal, eggstra,
    big_run, private), from its waves, its lead-in (``side["seen"]``, or
    ``side["around"]``: the jobs before and after it agree), its title
    frame's stage, the event dates and the video's title."""
    numbers = {w["wave"] for w in job["waves"] if not w.get("extra")}
    big = info["stages"][stage]["big_run"] if stage else None
    runs = [r for r in info["big_runs"] if overlaps(job["date"], r["start"], r["end"])]
    events = [e for e in info["eggstra"] if overlaps(job["date"], *e["dates"])]
    seen, around = side.get("seen"), side.get("around")
    scenario = any(word in (job.get("title") or "").lower() for word in SCENARIO)
    if numbers & {4, 5}:
        return {"mode": "eggstra", "confidence": 0.99, "evidence": "five waves"}
    if seen == "private":
        return {
            "mode": "private",
            "confidence": 0.95,
            "evidence": "private room or Retry? prompt before it",
        }
    if big:
        site = [
            r
            for r in runs
            if r["stage"] in (info["stages"][stage]["en"], "Multiple Sites")
        ]
        if site:
            return {
                "mode": "big_run",
                "confidence": 0.99,
                "evidence": f"Big Run stage on a Big Run's date ({site[0]['start']})",
            }
        return {
            "mode": "big_run",
            "confidence": 0.8,
            "evidence": "Big Run stage (no Big Run listed on its date)",
        }
    keys = {
        r["key"]
        for r in info["weapons"].get(job_name(job), {}).values()
        if r.get("key")
    }
    if (
        events
        and stage == events[0]["key"]
        and seen != "private"
        and keys <= events[0]["weapon_keys"]
    ):
        return {
            "mode": "eggstra",
            "confidence": 0.9,
            "evidence": f"Eggstra Work's stage and weapons on its date ({events[0]['start'][:10]})",
        }
    if around == "private" and seen is None:
        return {
            "mode": "private",
            "confidence": 0.8,
            "evidence": "private jobs before and after it",
        }
    if scenario and seen is None:
        return {
            "mode": "private",
            "confidence": 0.8,
            "evidence": "the video's title: scenario codes (private jobs only)",
        }
    if runs and not stage and seen != "private":
        return {
            "mode": "big_run",
            "confidence": 0.7,
            "evidence": f"a Big Run's date ({runs[0]['start']}), stage unread",
        }
    if seen == "public":
        return {
            "mode": "normal",
            "confidence": 0.9,
            "evidence": "public: matchmaking or the pay before it",
        }
    if around == "public":
        return {
            "mode": "normal",
            "confidence": 0.8,
            "evidence": "public jobs before and after it",
        }
    shared = (
        [
            v
            for v in info["public_stages"].get(stage, ())
            if overlaps(job["date"], *v[1:])
        ]
        if stage
        else []
    )
    if job["kind"] == "session" and shared:
        return {
            "mode": "normal",
            "confidence": 0.8,
            "evidence": f"a top player's public jobs that day had this stage ({shared[0][0]})",
        }
    return {
        "mode": "normal",
        "confidence": 0.6,
        "evidence": "no lobby seen (nothing says otherwise)",
    }


def rotations(seq: list[dict], modes: dict, info: dict) -> list[list[int]]:
    """A sequence's jobs in rotation windows, as far as they show: a window
    goes on while the jobs keep one mode, their title frames one stage, and
    (unless a random weapon showed in it) their weapons four at most (a
    rotation hands out four; the next one others). Private jobs and those
    of a Big Run at several sites are windows of their own."""
    out: list[list[int]] = []
    stage = mode = None
    pool: set[str] | None = set()
    for k, job in enumerate(seq):
        name = job_name(job)
        reads = info["weapons"].get(name, {}).values()
        keys = {r["key"] for r in reads if r.get("key")}
        random = any(r.get("random") for r in reads)
        own = info["stage_read"].get(name)
        here = modes[name]["mode"]
        sites = [
            r for r in info["big_runs"] if overlaps(job["date"], r["start"], r["end"])
        ]
        alone = here == "private" or (
            here == "big_run" and any(r["stage"] == "Multiple Sites" for r in sites)
        )
        joined = (
            out
            and not alone
            and here == mode
            and (own is None or stage is None or own == stage)
            and (pool is None or random or len(pool | keys) <= 4)
        )
        if not joined:
            out.append([])
            stage, pool = None, set()
        out[-1].append(k)
        mode = None if alone else here
        stage = stage or own
        pool = None if (pool is None or random) else pool | keys
    return out


def copied_stages(seq: list[dict], modes: dict, info: dict) -> dict[str, dict]:
    """The stage a job without a title frame takes from its rotation window
    (:func:`rotations`): the stage its jobs' title frames read, with 0.85
    when such jobs lie before and after it, else 0.75 (only when the window
    holds at most four weapons and two of them are the job's own)."""
    out = {}
    for window in rotations(seq, modes, info):
        reads = [
            (k, info["stage_read"][job_name(seq[k])])
            for k in window
            if job_name(seq[k]) in info["stage_read"]
        ]
        if not reads or len({s for _, s in reads}) != 1:
            continue
        stage = reads[0][1]
        weapons_seen = {
            r["key"]
            for k in window
            for r in info["weapons"].get(job_name(seq[k]), {}).values()
            if r.get("key")
        }
        for k in window:
            name = job_name(seq[k])
            if name in info["stage_read"]:
                continue
            before = any(j < k for j, _ in reads)
            after = any(j > k for j, _ in reads)
            if before and after:
                out[name] = {
                    "key": stage,
                    "confidence": 0.85,
                    "source": "copied: its rotation window's title frames before and after it",
                }
                continue
            mine = info["weapons"].get(name, {}).values()
            keys = {r["key"] for r in mine if r.get("key")}
            if (
                len(keys) >= 2
                and len(weapons_seen) <= 4
                and not any(r.get("random") for r in mine)
            ):
                out[name] = {
                    "key": stage,
                    "confidence": 0.75,
                    "source": "copied: its rotation window's title frames on one side, its weapons the window's four",
                }
    return out


def table() -> dict:
    """``table``: the rows (``runs/scores/waves.json``), from the cache's
    weapons, stages and screens."""
    jobs = all_jobs()
    items = {i["key"]: i for i in json.loads(weapons.ITEMS.read_text())["value"]}
    by_en = {i["names"]["en"]: k for k, i in items.items()}
    stage_info = stages()
    by_stage_en = {v["en"]: k for k, v in stage_info.items()}
    eggstra = [
        e
        | {
            "key": by_stage_en.get(e["stage"]),
            "dates": (date_of(e["start"]), date_of(e["end"])),
            "weapon_keys": {by_en.get(w) for w in e["weapons"]},
        }
        for e in eggstra_events()
    ]
    stage_reads = json.loads((CACHE / "stages.json").read_text())
    extras = CACHE / "extras.json"
    info = {
        "stages": stage_info,
        "big_runs": big_runs(),
        "eggstra": eggstra,
        "weapons": json.loads((CACHE / "weapons.json").read_text()),
        "screens": json.loads((CACHE / "screens.json").read_text()),
        "extras": json.loads(extras.read_text()) if extras.is_file() else {},
        "stage_read": {n: r["key"] for n, r in stage_reads.items() if r["key"]},
    }
    # the stages of public regular jobs by day, for the player's sessions
    info["public_stages"] = {}
    for job in jobs:
        stage = info["stage_read"].get(job_name(job))
        if (
            job["kind"] == "corpus"
            and stage
            and lobby(info["screens"].get(job_name(job), {})) == "public"
        ):
            day = date_of(job["date"])
            info["public_stages"].setdefault(stage, set()).add((job["id"], day, day))
    sides = {}
    for seq in sequences(jobs).values():
        seen = [lobby(info["screens"].get(job_name(j), {})) for j in seq]
        for k, job in enumerate(seq):
            before = next((x for x in seen[k - 1 :: -1] if x), None) if k else None
            after = next((x for x in seen[k + 1 :] if x), None)
            sides[job_name(job)] = {
                "seen": seen[k],
                "around": before if before == after else None,
            }
    modes = {
        job_name(j): job_mode(
            j, info["stage_read"].get(job_name(j)), sides[job_name(j)], info
        )
        for j in jobs
    }
    stage_of: dict[str, dict] = {}
    for seq in sequences(jobs).values():
        copies = copied_stages(seq, modes, info)
        for k, job in enumerate(seq):
            name = job_name(job)
            read = stage_reads.get(name, {})
            mode = modes[name]
            events = [e for e in eggstra if overlaps(job["date"], *e["dates"])]
            if read.get("key"):
                clear = (
                    read["score"] >= 0.75
                    and read["score"] - read["second_score"] >= 0.3
                )
                stage_of[name] = {
                    "key": read["key"],
                    "confidence": 0.99 if clear else 0.9,
                    "source": "title card",
                }
            elif mode["mode"] == "eggstra" and len(events) == 1 and events[0]["key"]:
                stage_of[name] = {
                    "key": events[0]["key"],
                    "confidence": 0.95,
                    "source": f"Eggstra Work #{events[0]['number']}'s stage",
                }
            else:
                stage_of[name] = copies.get(name) or {
                    "key": None,
                    "confidence": 0.0,
                    "source": "unread",
                }
            if (
                not read.get("key")
                and stage_of[name]["key"] is None
                and mode["mode"] == "big_run"
            ):
                runs = [
                    r
                    for r in info["big_runs"]
                    if overlaps(job["date"], r["start"], r["end"])
                    and r["stage"] in by_stage_en
                ]
                if len(runs) == 1:
                    stage_of[name] = {
                        "key": by_stage_en[runs[0]["stage"]],
                        "confidence": 0.85,
                        "source": f"the Big Run of {runs[0]['start']}",
                    }
            if stage_of[name]["source"].startswith("copied"):
                # a copied stage tells the mode as a read one does
                modes[name] = job_mode(job, stage_of[name]["key"], sides[name], info)
    rows = []
    for job in jobs:
        name = job_name(job)
        reads = info["weapons"].get(name, {})
        stage = stage_of[name]
        for wave in sorted(job["waves"], key=lambda w: w["start_s"]):
            read = reads.get(str(wave["wave"]))
            if wave.get("extra"):
                weapon = extra_label(info["extras"].get(name))
            elif read is None:
                weapon = {
                    "key": None,
                    "class": None,
                    "confidence": 0.0,
                    "source": "no banner frames",
                }
            else:
                weapon = {
                    "key": read["key"],
                    "class": read["class"],
                    "confidence": weapon_confidence(read),
                    "source": read.get("source") or "unread",
                    "score": read["score"],
                    "second": read.get("second"),
                    "second_score": read.get("second_score"),
                    "random": read.get("random", False),
                }
                if read["key"] is None:
                    weapon["source"] = "unread: " + (
                        "no banner box"
                        if not read.get("box_frames")
                        else "below the reader's floor"
                    )
            weapon["name"] = (
                items[weapon["key"]]["names"]["en"] if weapon["key"] else None
            )
            st = stage_info.get(stage["key"]) if stage["key"] else None
            rows.append(
                {
                    "source": job["kind"],
                    "channel": job.get("channel", "you"),
                    "video": job["video"],
                    "date": job["date"],
                    "job": name,
                    "wave": wave["wave"],
                    "extra": bool(wave.get("extra")),
                    "start_s": wave["start_s"],
                    "end_s": wave["end_s"],
                    "dive": bool(job.get("dive")),
                    "stage": {
                        "key": stage["key"],
                        "name": st["en"] if st else None,
                        "confidence": stage["confidence"],
                        "source": stage["source"],
                    },
                    "weapon": weapon,
                    "mode": modes[name],
                    **{k: job[k] for k in MARK_FIELDS if k in job},
                }
            )
    from agentzero.state import intros  # the intros' reads, a later step

    intros.add_reads(rows)
    out = {
        "built": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "about": "One row per wave: stage (Lean's Cop_* key), weapon (Lean's key and class, checked against the HUD's slot), mode, tide and night-wave event (Lean's CoopEvent_* key, or none), each with a confidence and its source; start_s and end_s in its video; agentzero.state.waves and agentzero.state.intros.",
        "summary": summary(rows),
        "checks": checks(rows, info, eggstra),
        "rows": rows,
    }
    part = OUT.with_name(OUT.name + ".part")  # training reads it: never half written
    part.write_text(json.dumps(out, indent=1, ensure_ascii=False) + "\n")
    part.replace(OUT)
    print(json.dumps(out["summary"], indent=1))
    print(
        json.dumps(
            {k: v for k, v in out["checks"].items() if not k.endswith("examples")},
            indent=1,
        )
    )
    return out


def group_of(row: dict) -> str:
    if row["source"] == "session":
        return "sessions"
    return "Azu" if row["channel"] == "Azu" else "others"


def summary(rows: list[dict]) -> dict:
    """Coverage per field and source: waves labelled, by where the label
    came from, and the modes."""
    from collections import Counter

    out = {}
    for group in ("Azu", "others", "sessions", "all"):
        mine = [r for r in rows if group in ("all", group_of(r))]
        if not mine:
            continue
        out[group] = {
            "waves": len(mine),
            "jobs": len({r["job"] for r in mine}),
            "stage": sum(r["stage"]["key"] is not None for r in mine),
            "stage_by": dict(Counter(r["stage"]["source"].split(":")[0] for r in mine)),
            "weapon": sum(r["weapon"]["key"] is not None for r in mine),
            "weapon_by": dict(
                Counter(r["weapon"]["source"].split(":")[0] for r in mine)
            ),
            "mode_jobs": dict(
                Counter(m for m in {r["job"]: r["mode"]["mode"] for r in mine}.values())
            ),
        }
        if any("tide" in r for r in mine):
            out[group] |= {
                "tide": sum(r["tide"]["key"] is not None for r in mine),
                "tides": dict(Counter(r["tide"]["key"] for r in mine)),
                "event": sum(r["event"]["key"] is not None for r in mine),
                "events": dict(Counter(r["event"]["key"] for r in mine)),
                "slot": sum("hud" in r["weapon"] for r in mine),
                "slot_agree": sum(
                    r["weapon"].get("hud", {}).get("agree") is True for r in mine
                ),
                "slot_disagree": sum(
                    r["weapon"].get("hud", {}).get("agree") is False for r in mine
                ),
            }
    return out


def checks(rows: list[dict], info: dict, eggstra: list[dict]) -> dict:
    """What the labels can be checked against without the user: the banner
    reader's earlier reads (``weapons-store.json``, ``weapons-corpus.json``,
    3 frames a wave), the rotation's four weapons (a run of a video's jobs
    on one stage, no random weapon, holds at most four), and Eggstra Work's
    four weapons."""
    old = {}
    for file in ("weapons-store.json", "weapons-corpus.json"):
        path = OUT.parent / file
        if path.is_file():
            old.update(json.loads(path.read_text()))
    both = agree = 0
    differ = []
    for row in rows:
        if row["extra"]:
            continue
        before = (old.get(row["job"]) or {}).get(str(row["wave"])) or {}
        if before.get("key") and row["weapon"]["key"]:
            both += 1
            if before["key"] == row["weapon"]["key"]:
                agree += 1
            else:
                differ.append(
                    [row["job"], row["wave"], before["key"], row["weapon"]["key"]]
                )
    blocks: dict = {}
    for row in rows:
        if row["mode"]["mode"] != "normal" or not row["stage"]["key"] or row["extra"]:
            continue
        seq = row["job"].rsplit("/", 1)[0] if row["source"] == "corpus" else row["date"]
        blocks.setdefault((seq, row["stage"]["key"]), []).append(row)
    sets, over = 0, []
    for (seq, stage), mine in blocks.items():
        if any(r["weapon"].get("random") for r in mine):
            continue
        keys = {r["weapon"]["key"] for r in mine if r["weapon"]["key"]}
        sets += 1
        if len(keys) > 4:
            over.append([seq, stage, sorted(keys)])
    outside = []
    for row in rows:
        if row["mode"]["mode"] != "eggstra" or not row["weapon"]["key"]:
            continue
        events = [e for e in eggstra if overlaps(row["date"], *e["dates"])]
        if len(events) == 1 and row["weapon"]["key"] not in events[0]["weapon_keys"]:
            outside.append([row["job"], row["wave"], row["weapon"]["key"]])
    flagged = {
        flag: [
            [r["job"], r["wave"], r["start_s"]]
            for r in rows
            if flag in r.get("flags", ())
        ]
        for flag in (
            "slot and banner disagree",
            "tide graphic and message disagree",
            "weapon from the HUD",
        )
    }
    return {
        **{
            key: value
            for flag, found in flagged.items()
            for key, value in (
                (flag.replace(" ", "_"), len(found)),
                (flag.replace(" ", "_") + "_examples", found[:40]),
            )
        },
        "old_reads_both": both,
        "old_reads_agree": agree,
        "old_reads_differ_examples": differ[:40],
        "rotation_sets": sets,
        "rotation_sets_over_four": len(over),
        "rotation_sets_over_four_examples": over[:20],
        "eggstra_outside_event_weapons": len(outside),
        "eggstra_outside_examples": outside[:20],
    }


def date_of(iso: str):
    from datetime import date

    return date.fromisoformat(iso[:10])


CHECK = Path.home() / ".cache" / "claude-scratch" / "agentone" / "waves-check.html"
SHOW_BOX = (420, 600, 740, 1280)
SHOW_NOTICE = (440, 620, 740, 1280)
"""The banner's box and the Grizzco notice as the page shows them (their
text too) at 720p."""


def frame_at(video: str, t: float) -> np.ndarray:
    """One frame of a video at ``t`` (720p RGB)."""
    decoder = VideoDecoder(video, dimension_order="NHWC", seek_mode="approximate")
    end = (decoder.metadata.end_stream_seconds or t + 1) - 0.05
    return signals.picture(
        decoder.get_frames_played_at([min(max(t, 0.0), end)]).data.numpy()[0]
    )


def data_uri(image: np.ndarray, width: int, quality: int = 80) -> str:
    import base64

    im = Image.fromarray(image)
    if im.width != width:
        im = im.resize((width, round(im.height * width / im.width)), Image.BILINEAR)
    buf = io.BytesIO()
    im.save(buf, "JPEG", quality=quality)
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode()


def sample_rows(rows: list[dict], n: int, seed: int) -> list[dict]:
    """About ``n`` waves, one a job: a fifth the player's sessions, the rest
    Azu's and the other players' alike; first a few of each kind of label
    (a Grizzco notice, an extra wave, a copied stage, Eggstra Work, a Big
    Run, a private job, an unread field), then at random."""
    rng = np.random.default_rng(seed)
    order = list(rng.permutation(len(rows)))
    picked: list[dict] = []
    jobs: set[str] = set()

    def take(pred, count: int) -> None:
        for k in order:
            row = rows[k]
            if count <= 0 or len(picked) >= n:
                return
            if row["job"] not in jobs and pred(row):
                picked.append(row)
                jobs.add(row["job"])
                count -= 1

    take(lambda r: r["weapon"]["source"] == "notice", 2)
    take(lambda r: r["extra"], 2)
    take(lambda r: r["stage"]["source"].startswith("copied"), 3)
    take(lambda r: r["mode"]["mode"] == "eggstra", 2)
    take(lambda r: r["mode"]["mode"] == "big_run", 2)
    take(lambda r: r["mode"]["mode"] == "private", 2)
    take(lambda r: r["stage"]["key"] is None, 1)
    take(lambda r: r["weapon"]["key"] is None and not r["extra"], 1)
    take(
        lambda r: r["source"] == "session",
        n // 5 - sum(p["source"] == "session" for p in picked),
    )
    rest = n - len(picked)
    take(
        lambda r: r["channel"] == "Azu",
        rest // 2 - sum(p["channel"] == "Azu" for p in picked) + len(picked) // 2,
    )
    take(lambda r: r["source"] == "corpus" and r["channel"] != "Azu", n - len(picked))
    take(lambda r: True, n - len(picked))
    return picked


def check_page(n: int, seed: int) -> Path:
    """``check``: the page (:data:`CHECK`) of ``n`` sampled waves, each
    with its job's title frame and its banner frame beside the labels, a
    Wrong tick per field, kept in the browser; Save writes
    ``waves-check.json``."""
    import html

    rows = json.loads(OUT.read_text())["rows"]
    picked = sample_rows(rows, n, seed)
    stage_reads = json.loads((CACHE / "stages.json").read_text())
    reads = json.loads((CACHE / "weapons.json").read_text())
    extras = CACHE / "extras.json"
    extras = json.loads(extras.read_text()) if extras.is_file() else {}
    screens = json.loads((CACHE / "screens.json").read_text())
    items = {i["key"]: i for i in json.loads(weapons.ITEMS.read_text())["value"]}
    cards, data = [], []
    for k, row in enumerate(picked):
        video = row["video"]
        title = stage_reads.get(row["job"], {})
        pics = []
        if title.get("t") is not None:
            frame = frame_at(video, title["t"])
            pics.append(
                (
                    "title card",
                    data_uri(frame, 640),
                    data_uri(frame[TITLE[0] : TITLE[1], TITLE[2] : TITLE[3]], 480),
                )
            )
        else:
            frame = frame_at(video, row["start_s"] + 30)
            pics.append(
                (
                    "no title card read: a frame 30 s into the wave",
                    data_uri(frame, 640),
                    None,
                )
            )
        if row["extra"]:
            read = extras.get(row["job"], {})
        else:
            read = reads.get(row["job"], {}).get(str(row["wave"]), {})
        times = read.get("t") or []
        if times:
            t = times[len(times) // 2]
            frame = frame_at(video, t)
            notice = row["extra"] or read.get("source") == "notice"
            y0, y1, x0, x1 = SHOW_NOTICE if notice else SHOW_BOX
            label = "banner" + (" after the extra wave's start" if row["extra"] else "")
            pics.append(
                (
                    f"{label}, {t:.1f} s",
                    data_uri(frame, 640),
                    data_uri(frame[y0:y1, x0:x1], x1 - x0),
                )
            )
        else:
            frame = frame_at(video, row["start_s"] - 6)
            pics.append(
                ("no banner read: 6 s before the wave", data_uri(frame, 640), None)
            )
        if row["extra"]:
            frame = frame_at(video, row["start_s"] + 30)
            pics.append(("the extra wave, 30 s in", data_uri(frame, 640), None))
        screen = screens.get(row["job"], {})
        seen = [
            kind for kind, _, _ in SCREENS if (screen.get(kind) or 0) >= SCREEN_MATCH
        ]
        if seen:
            arrays = np.load(cache_file(row["job"]))
            at = int(np.argmin(np.abs(arrays["lead_t"] - screen[seen[0] + "_t"])))
            thumb = lead_thumbs(arrays)[at]
            pics.append(
                (
                    f"lead-in: {seen[0]}, {screen[seen[0] + '_t']:.0f} s",
                    data_uri(thumb, 320),
                    None,
                )
            )
        st, wp, md = row["stage"], row["weapon"], row["mode"]
        icon = items.get(wp["key"], {}).get("icon") if wp["key"] else None
        icon_uri = None
        if icon:
            im = Image.open(weapons.ICONS / icon).convert("RGBA")
            back = Image.new("RGBA", im.size, (40, 40, 40, 255))
            back.alpha_composite(im)
            icon_uri = data_uri(np.asarray(back.convert("RGB")), 96)
        group = (
            "you"
            if row["source"] == "session"
            else ("azu" if row["channel"] == "Azu" else "others")
        )
        where = (
            f"your session {row['job'].split('/')[1]}"
            if row["source"] == "session"
            else f"{row['channel']} · {row['job']}"
        )
        figs = "".join(
            f'<figure><img class="frame" loading="lazy" alt="{html.escape(cap)}" src="{uri}">'
            + (f'<img class="crop" alt="crop" src="{crop}">' if crop else "")
            + f"<figcaption>{html.escape(cap)}</figcaption></figure>"
            for cap, uri, crop in pics
        )

        def field(kind: str, value: str, detail: str) -> str:
            return (
                f'<div class="field"><div class="fhead"><span class="fname">{kind}</span>'
                f'<label class="wrong"><input type="checkbox" name="wrong-{kind.lower()}"> Wrong</label></div>'
                f'<div class="value">{value}</div><div class="detail">{html.escape(detail)}</div></div>'
            )

        stage_value = html.escape(st["name"] or "unlabelled") + (
            f' <span class="key">{st["key"]}</span>' if st["key"] else ""
        )
        weapon_value = (
            (f'<img class="icon" alt="" src="{icon_uri}">' if icon_uri else "")
            + html.escape(wp.get("name") or "unlabelled")
            + (
                f' <span class="key">{wp["key"]} · {wp["class"]}</span>'
                if wp["key"]
                else ""
            )
        )
        mode_value = html.escape(
            {
                "normal": "Normal",
                "eggstra": "Eggstra Work",
                "big_run": "Big Run",
                "private": "Private",
                "tutorial": "Tutorial",
            }[md["mode"]]
        )
        cards.append(
            f"""<section class="card" data-id="{k}">
  <div class="head"><span class="id">#{k + 1}</span><span class="tag {group}">{group}</span>
    <span class="meta">{html.escape(where)} · {row["date"]} · wave {row["wave"]}{" (extra)" if row["extra"] else ""} at {row["start_s"]:.1f} s{" · dive" if row["dive"] else ""}</span></div>
  <div class="body"><div class="pics">{figs}</div>
    <div class="side">
      {field("Stage", stage_value, f"confidence {st['confidence']:.2f} · {st['source']}")}
      {field("Weapon", weapon_value, f"confidence {wp['confidence']:.2f} · {wp['source']}" + (f" · score {wp['score']}, next {wp.get('second')} {wp.get('second_score')}" if wp.get("score") is not None else ""))}
      {field("Mode", mode_value, f"confidence {md['confidence']:.2f} · {md['evidence']}")}
      <input type="text" name="note" placeholder="What is wrong (optional)">
    </div></div>
</section>"""
        )
        data.append(
            {
                "id": k,
                **{
                    key: row[key]
                    for key in (
                        "source",
                        "channel",
                        "video",
                        "date",
                        "job",
                        "wave",
                        "extra",
                        "start_s",
                    )
                },
                "stage": st,
                "weapon": wp,
                "mode": md,
            }
        )
    page = (
        CHECK_TEMPLATE.replace("{{CARDS}}", "\n".join(cards))
        .replace("{{DATA}}", json.dumps(data, ensure_ascii=False))
        .replace("{{N}}", str(len(cards)))
    )
    CHECK.parent.mkdir(parents=True, exist_ok=True)
    CHECK.write_text(page)
    print(f"{len(cards)} waves -> {CHECK}")
    return CHECK


CHECK_TEMPLATE = """<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Waves check</title><style>
:root { --bg: #f6f5f2; --card: #fff; --fg: #1d1d1f; --muted: #6b6b70; --line: #dcdad4;
  --accent: #7a3cff; --bad: #c62828; --you: #2e7d32; --azu: #1565c0; --others: #8d5a00;
  color-scheme: light dark; }
@media (prefers-color-scheme: dark) { :root { --bg: #151517; --card: #1f1f22; --fg: #ececee;
  --muted: #9a9aa2; --line: #333338; --accent: #a98bff; --bad: #ff6b6b; --you: #7bd88f;
  --azu: #82b1ff; --others: #ffcc80; } }
* { box-sizing: border-box; }
body { margin: 0; background: var(--bg); color: var(--fg);
  font: 14px/1.45 system-ui, -apple-system, "Segoe UI", sans-serif; }
header { position: sticky; top: 0; z-index: 2; background: var(--bg); border-bottom: 1px solid var(--line);
  padding: 10px 16px; display: flex; gap: 12px; align-items: center; flex-wrap: wrap; }
header h1 { font-size: 17px; margin: 0 8px 0 0; }
header .note { color: var(--muted); flex: 1 1 320px; }
header .count { font-variant-numeric: tabular-nums; color: var(--muted); }
button { font: inherit; padding: 6px 12px; border-radius: 6px; border: 1px solid var(--line);
  background: var(--card); color: var(--fg); cursor: pointer; }
button.primary { background: var(--accent); border-color: var(--accent); color: #fff; }
main { padding: 12px 16px 40px; display: grid; gap: 12px; }
.card { background: var(--card); border: 1px solid var(--line); border-radius: 8px; padding: 10px 12px; }
.card.is-wrong { border-color: var(--bad); box-shadow: inset 3px 0 0 var(--bad); }
.head { display: flex; gap: 10px; align-items: center; flex-wrap: wrap; margin-bottom: 8px; }
.head .id { font-weight: 600; font-variant-numeric: tabular-nums; }
.head .meta { color: var(--muted); font-size: 12.5px; }
.tag { padding: 1px 8px; border-radius: 10px; font-size: 12px; border: 1px solid currentColor; }
.tag.you { color: var(--you); } .tag.azu { color: var(--azu); } .tag.others { color: var(--others); }
.body { display: grid; grid-template-columns: minmax(0, 1fr) minmax(260px, 380px); gap: 12px; align-items: start; }
@media (max-width: 900px) { .body { grid-template-columns: 1fr; } }
.pics { display: grid; grid-template-columns: repeat(auto-fit, minmax(280px, 1fr)); gap: 10px; }
figure { margin: 0; display: grid; gap: 4px; align-content: start; }
figcaption { color: var(--muted); font-size: 12px; }
.frame { width: 100%; height: auto; border-radius: 4px; display: block; }
.crop { width: 100%; height: auto; border-radius: 4px; display: block; }
.side { display: grid; gap: 10px; }
.field { border: 1px solid var(--line); border-radius: 6px; padding: 6px 8px; }
.field.is-wrong { border-color: var(--bad); }
.fhead { display: flex; justify-content: space-between; align-items: center; }
.fname { color: var(--muted); font-size: 12.5px; }
.value { font-size: 15px; font-weight: 600; display: flex; align-items: center; gap: 6px; flex-wrap: wrap; }
.value .key { color: var(--muted); font-weight: 400; font-size: 12px; }
.icon { width: 40px; height: 40px; border-radius: 4px; }
.detail { color: var(--muted); font-size: 12px; }
.wrong { display: flex; gap: 6px; align-items: center; font-weight: 600; font-size: 13px; }
.wrong input { width: 18px; height: 18px; }
input[type=text] { font: inherit; padding: 5px 8px; border-radius: 6px; border: 1px solid var(--line);
  background: var(--bg); color: var(--fg); width: 100%; }
</style></head>
<body data-file="waves-check.json" data-run="waves-v1">
<header><h1>Waves check</h1>
<span class="note">{{N}} waves sampled from runs/scores/waves.json (a fifth your sessions, the rest Azu's and the other top players' jobs, a few of each kind of label first), each with its job's title card and the wave's weapon banner. Tick Wrong on any field that is wrong (unlabelled is wrong when the frames show it), say what in the note. Your marks stay in this browser; Save writes waves-check.json.</span>
<span class="count" id="count"></span>
<button class="primary" id="save">Save waves-check.json</button></header>
<main>
{{CARDS}}
</main>
<script>
const KEY = "agentone-waves-check-" + document.body.dataset.run;
const WAVES = {{DATA}};
const FIELDS = ["stage", "weapon", "mode"];
const cards = [...document.querySelectorAll(".card")];
function collect() {
  const wrongBy = { stage: 0, weapon: 0, mode: 0 };
  const waves = cards.map((card) => {
    const k = Number(card.dataset.id);
    const wrong = {};
    for (const f of FIELDS) {
      const box = card.querySelector(`[name=wrong-${f}]`);
      wrong[f] = box.checked;
      box.closest(".field").classList.toggle("is-wrong", box.checked);
      wrongBy[f] += box.checked;
    }
    card.classList.toggle("is-wrong", FIELDS.some((f) => wrong[f]));
    const note = card.querySelector("[name=note]").value.trim();
    return { ...WAVES[k], wrong, note };
  });
  document.querySelector("#count").textContent =
    `wrong: stage ${wrongBy.stage}, weapon ${wrongBy.weapon}, mode ${wrongBy.mode} of ${waves.length}`;
  return { run: document.body.dataset.run, waves };
}
function save() { try { localStorage.setItem(KEY, JSON.stringify(collect())); } catch (e) {} }
try {
  const saved = JSON.parse(localStorage.getItem(KEY) || "null");
  if (saved) for (const card of cards) {
    const got = saved.waves.find((w) => w.id === Number(card.dataset.id));
    if (!got) continue;
    for (const f of FIELDS) card.querySelector(`[name=wrong-${f}]`).checked = !!(got.wrong || {})[f];
    card.querySelector("[name=note]").value = got.note || "";
  }
} catch (e) {}
collect();
document.addEventListener("input", save);
document.addEventListener("change", save);
document.querySelector("#save").addEventListener("click", () => {
  const blob = new Blob([JSON.stringify(collect(), null, 1) + "\\n"], { type: "application/json" });
  const a = document.createElement("a");
  a.href = URL.createObjectURL(blob); a.download = document.body.dataset.file; a.click();
  URL.revokeObjectURL(a.href);
});
</script></body></html>
"""


def main() -> None:
    """Command line entry point."""
    parser = argparse.ArgumentParser(description="Stage, weapon and mode per wave.")
    sub = parser.add_subparsers(dest="step", required=True)
    read = sub.add_parser("read")
    read.add_argument("--workers", type=int, default=3)
    read.add_argument("--only", nargs="*", default=[])
    sub.add_parser("strips")
    weapons_step = sub.add_parser("weapons")
    weapons_step.add_argument("--workers", type=int, default=3)
    extras_step = sub.add_parser("extras")
    extras_step.add_argument("--workers", type=int, default=3)
    sub.add_parser("stages")
    sub.add_parser("screens")
    sub.add_parser("table")
    check = sub.add_parser("check")
    check.add_argument("--n", type=int, default=40)
    check.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    torch.set_num_threads(4)
    if args.step == "read":
        read_all(args.workers, args.only)
    elif args.step == "strips":
        strips_sheet()
    elif args.step == "weapons":
        read_weapons(args.workers)
    elif args.step == "extras":
        read_extras(args.workers)
    elif args.step == "stages":
        read_stages()
    elif args.step == "screens":
        read_screens()
    elif args.step == "table":
        table()
    elif args.step == "check":
        check_page(args.n, args.seed)


if __name__ == "__main__":
    main()
