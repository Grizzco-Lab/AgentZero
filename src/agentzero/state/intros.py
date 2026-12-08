"""Each wave's tide, night-wave event and the crew's weapons, from its intro.

A step beside :mod:`agentzero.state.waves` (whose rows it adds to): every
wave of ``waves.json`` shows three things around its start that its rows
did not say yet.

- **The tide graphic.** While the countdown's first digits show (about 10
  to 5.5 s before the wave), a translucent picture covers the bottom of the
  screen: a grey skyline (the land, always at the same height) and green
  water over it, whose wavy top stands at one of three heights, the tide:
  low (near the screen's bottom), normal (over the skyline's foot) or high
  (over most of the skyline).
- **The crew's weapons.** The HUD's top left shows the four players'
  weapons under the wave number, timer and egg counter, each on a tile of
  the team's ink: Lean's flat artwork (the banner's icon) at 48 pixels, in
  the order of the players' banners on the helicopter, the same all job;
  only the banner tells which is the player's. A player down shows a grey
  cross on a dark tile instead, in the countdown too.
- **Grizzco's first message.** At GO, Mr. Grizzco's radio box at the
  bottom names the wave in the console's language: the night-wave event
  ("ハコビヤが出てきたね...", "Glowflies..."), the low tide's horde on the
  dried-up land, or a boss Salmonid's coming on an ordinary wave, the
  keywords in orange.

Steps, each resumable, the work kept under :data:`CACHE`:

- ``read``: per job, on the CPU, only the frames needed from the source
  video (the Dropbox mount), from :data:`TIDE_S`'s first to
  :data:`MESSAGE_S`'s last (about 15 s a wave): the bottom of
  :data:`TIDE_S`'s frames at half size, the HUD's corner of
  :data:`HUD_S`'s, Grizzco's box of :data:`MESSAGE_S`'s; kept per job
  (``intros/<name>.npz``).
- ``tides``: each wave's water line (:func:`tide_steps`) at the three
  levels (``tides.json``).
- ``slots``: each wave's four tiles against every weapon's icon
  (:func:`slot_scores`), the player's slot from the banner reads of
  ``waves weapons`` (:func:`player_slot`), each wave's slot against its
  banner (:func:`slot_wave`; ``slots.json``).
- ``messages``: the messages grouped by likeness on contact sheets, to
  name by eye (:data:`NAMED_MESSAGES`).
- ``events``: each wave's message against the named ones
  (:func:`wave_message`; ``events.json``).
- ``waves table`` then adds them to every row (:func:`add_reads`): the
  tide (the graphic, checked against what the message says of it,
  :func:`tide_label`), the event (Lean's ``CoopEvent_*`` key or
  ``none``, :func:`event_label`) and the weapon's ``hud`` (the player's
  slot against the banner, :func:`weapon_check`), each with a confidence
  and a source, the readers' disagreements as ``flags``.
- ``check``: a page of the most doubtful waves (:data:`CHECK`, at most
  :data:`CHECK_CARDS`), each with the frames its tide, event and weapon
  were read from, a Wrong tick per field.

Usage::

    uv run python -m agentzero.state.intros read [--workers 4] [--only NAME ...]
    uv run python -m agentzero.state.intros tides
    uv run python -m agentzero.state.intros slots
    uv run python -m agentzero.state.intros messages   # the groups to name by eye
    uv run python -m agentzero.state.intros events
    uv run python -m agentzero.state.waves table       # runs/scores/waves.json
    uv run python -m agentzero.state.intros check [--n 30]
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

from agentzero.state import signals, waves, weapons

CACHE = waves.CACHE / "intros"
"""Per-job intro frames (never synced)."""

TIDE_S = (-9.5, -8.5, -7.5, -6.5)
"""Seconds from a wave's start (its timer's 100) of the tide graphic's
frames: it shows from about 10 to 5.5 s before."""
HUD_S = (-4.5, -3.0, -1.5)
"""Seconds from a wave's start of the crew icons' frames (the countdown's
last digits: everyone standing, the tide graphic gone)."""
MESSAGE_S = (2.0, 3.25, 4.5)
"""Seconds from a wave's start of Grizzco's first message (typed from GO,
half a second after the start; its first line whole after a second or
two)."""

TIDE_BOX = (340, 720, 0, 1280)
"""The tide graphic's part of the 720p picture: ``y0, y1, x0, x1``, kept
at half size."""
HUD_BOX = (96, 176, 16, 256)
"""The crew's four icons at 720p, kept whole."""
MESSAGE_BOX = (520, 700, 240, 1040)
"""Grizzco's radio box at 720p (its "クマサン" tab, icon and two lines of
text), kept whole."""


def jpeg(image: np.ndarray, quality: int) -> bytes:
    buf = io.BytesIO()
    Image.fromarray(image).save(buf, "JPEG", quality=quality)
    return buf.getvalue()


def crop(frame: np.ndarray, box: tuple[int, int, int, int]) -> np.ndarray:
    y0, y1, x0, x1 = box
    return frame[y0:y1, x0:x1]


def half(image: np.ndarray) -> np.ndarray:
    h, w = image.shape[:2]
    return np.asarray(Image.fromarray(image).resize((w // 2, h // 2), Image.BOX))


def cache_file(name: str) -> Path:
    return CACHE / (name.replace("/", "__") + ".npz")


def read_files() -> list[Path]:
    """The jobs read so far (their ``npz``, the ones being written left
    out)."""
    return sorted(p for p in CACHE.glob("*.npz") if not p.name.endswith(".part.npz"))


def wave_times(wave: dict) -> dict[str, list[float]]:
    """A wave's frame times per kind, from its start."""
    start = wave["start_s"]
    return {
        "tide": [start + s for s in TIDE_S],
        "hud": [start + s for s in HUD_S],
        "msg": [start + s for s in MESSAGE_S],
    }


def read_job(job: dict) -> dict:
    """The intro frames of one job's waves (see the module docs), as arrays
    for an ``npz``: per kind the times (``<kind>_t``, NaN where outside the
    video) and the crops (JPEG bytes with offsets, or the HUD's pixels)."""
    decoder = VideoDecoder(
        job["video"],
        dimension_order="NHWC",
        seek_mode="approximate",
        num_ffmpeg_threads=1,
    )
    end = (decoder.metadata.end_stream_seconds or float("inf")) - 0.05
    order = sorted(job["waves"], key=lambda w: w["start_s"])
    plan = [wave_times(w) for w in order]
    wanted = sorted(
        {
            round(t, 3)
            for p in plan
            for times in p.values()
            for t in times
            if 0 <= t < end
        }
    )
    frames: dict[float, np.ndarray] = {}
    for i in range(0, len(wanted), 12):
        chunk = wanted[i : i + 12]
        for t, f in zip(chunk, decoder.get_frames_played_at(chunk).data.numpy()):
            frames[t] = signals.picture(f)
    out: dict = {
        "wave": np.asarray([w["wave"] for w in order], np.int16),
        "extra": np.asarray([bool(w.get("extra")) for w in order]),
        "start_s": np.asarray([w["start_s"] for w in order], np.float32),
    }
    h0, h1, x0, x1 = HUD_BOX
    hud = np.zeros((len(order), len(HUD_S), h1 - h0, x1 - x0, 3), np.uint8)
    for kind, box, quality in (("tide", TIDE_BOX, 80), ("msg", MESSAGE_BOX, 88)):
        blob, offsets, times = bytearray(), [0], []
        for p in plan:
            row = []
            for t in p[kind]:
                f = frames.get(round(t, 3))
                if f is None:
                    row.append(np.nan)
                else:
                    part = crop(f, box)
                    blob += jpeg(half(part) if kind == "tide" else part, quality)
                    row.append(t)
                offsets.append(len(blob))
            times.append(row)
        out[f"{kind}_t"] = np.asarray(times, np.float32)
        out[f"{kind}_jpeg"] = np.frombuffer(bytes(blob), np.uint8)
        out[f"{kind}_off"] = np.asarray(offsets, np.int64)
    times = []
    for w, p in enumerate(plan):
        row = []
        for k, t in enumerate(p["hud"]):
            f = frames.get(round(t, 3))
            if f is None:
                row.append(np.nan)
            else:
                hud[w, k] = crop(f, HUD_BOX)
                row.append(t)
        times.append(row)
    out["hud_t"] = np.asarray(times, np.float32)
    out["hud"] = hud
    return out


def images(data, kind: str) -> list[list[np.ndarray | None]]:
    """A read job's crops of one kind (``tide``, ``msg``): per wave, per
    time, RGB or None where the time fell outside the video."""
    times, off, blob = data[f"{kind}_t"], data[f"{kind}_off"], data[f"{kind}_jpeg"]
    out = []
    k = 0
    for row in times:
        got = []
        for t in row:
            a, b = int(off[k]), int(off[k + 1])
            k += 1
            if np.isnan(t) or a == b:
                got.append(None)
            else:
                got.append(
                    np.asarray(
                        Image.open(io.BytesIO(blob[a:b].tobytes())).convert("RGB")
                    )
                )
        out.append(got)
    return out


TIDE_LEVELS = {"high": 462, "normal": 568, "low": 680}
"""The middle of the tide graphic's water line at 720p for each tide (the
line waves about 10 pixels up and down, about 195 pixels from crest to
crest; the same on every stage: where the confident reads of the first
900 jobs peak, at 462, 568 and 678 within 4 pixels)."""
TIDE_GAP = 14
TIDE_BAND = 16
"""The bands a level's line is read between: from ``TIDE_GAP`` to
``TIDE_GAP + TIDE_BAND`` pixels above and below it (clear of the line's
waves)."""
TIDE_BANNER = (770, 610)
"""The weapon banner's box covers the picture right of x = 770 down to
y = 600 while the graphic shows: a level above ``TIDE_BANNER[1]`` is read
left of it."""
GREENER = 20.0
DARKER = 0.4
"""A typical water line's two steps: G - R up by about ``GREENER``, and the
logarithm of R + B down by about ``DARKER`` (red and blue halved)."""


def tide_steps(crops: list[np.ndarray | None]) -> dict[str, float]:
    """How much each level's line looks like the water's top, the median
    over the frames' columns (``crops``: the tide graphic's frames,
    :data:`TIDE_BOX` at half size), about 1 for a true line.

    The graphic is translucent over whatever the camera sees: under the
    water, red and blue are about halved and green is pulled toward 70 to
    90, under the skyline everything is lightened. So the band under the
    true level's line is darker in red and blue than the band above it
    (whatever the scene, but a dark one), and greener than red (but over
    blue or green ink): the sum of both steps, each over its typical size
    (:data:`GREENER`, :data:`DARKER`). The other levels' bands lie both in
    the water, the skyline or the scene and stay near 0; a scene's edge
    lying along a level (a pool of ink's far edge, the horizon) can raise
    one in a frame or two."""
    per: dict[str, list[np.ndarray]] = {k: [] for k in TIDE_LEVELS}
    for im in crops:
        if im is None:
            continue
        a = im.astype(np.float32)
        green = (a[..., 1] - a[..., 0]) / GREENER
        dark = np.log(a[..., 0] + a[..., 2] + 20.0) / DARKER
        for name, y in TIDE_LEVELS.items():
            r = (y - TIDE_BOX[0]) / 2
            gap, band = TIDE_GAP / 2, TIDE_BAND / 2
            rows_above = slice(round(r - gap - band), round(r - gap))
            rows_below = slice(round(r + gap), round(min(r + gap + band, a.shape[0])))
            step = (green[rows_below].mean(0) - green[rows_above].mean(0)) - (
                dark[rows_below].mean(0) - dark[rows_above].mean(0)
            )
            if y < TIDE_BANNER[1]:
                step = step[: (TIDE_BANNER[0] - TIDE_BOX[2]) // 2]
            per[name].append(step)
    return {
        name: round(float(np.median(np.concatenate(v))), 3)
        for name, v in per.items()
        if v
    }


TEXT = (60, 156, 150, 774)
"""The text of Grizzco's message in :data:`MESSAGE_BOX`'s crop: ``y0, y1,
x0, x1`` (two lines, or one between them; the "クマサン" tab above it is
orange too and left out)."""


def text_mask(crop: np.ndarray) -> np.ndarray:
    """The message's letters (white, or the keywords' orange) at half size,
    blurred a pixel: 0 to 255, float32. The box's panel is dark, so the
    scene behind it never reaches the letters' brightness."""
    a = crop[TEXT[0] : TEXT[1], TEXT[2] : TEXT[3]].astype(np.int16)
    hi, lo = a.max(2), a.min(2)
    white = (lo >= 165) & (hi - lo <= 70)
    orange = (a[..., 0] >= 185) & (a[..., 0] - a[..., 2] >= 100) & (a[..., 1] >= 80)
    mask = torch.from_numpy((white | orange).astype(np.float32) * 255.0)
    mask = F.avg_pool2d(mask[None, None], 2)
    return F.avg_pool2d(mask, 3, stride=1, padding=1)[0, 0].numpy()


def best_message(crops: list[np.ndarray | None]) -> tuple[int, np.ndarray] | None:
    """Of a wave's message frames, the one with the most letters (the
    message typed furthest): its index and mask, None without frames."""
    found = [(k, text_mask(c)) for k, c in enumerate(crops) if c is not None]
    if not found:
        return None
    return max(found, key=lambda kv: float((kv[1] > 127).sum()))


MESSAGE_SHIFT = (2, 4)
"""How far two masks of one message may lie apart, at half size: rows,
columns."""


def message_similarity(candidate: np.ndarray, reference: np.ndarray) -> float:
    """A message mask's likeness to a reference mask: their best normalised
    correlation within :data:`MESSAGE_SHIFT`; 0 when either has no
    letters."""
    if (reference > 127).sum() < 20 or (candidate > 127).sum() < 20:
        return 0.0
    dy, dx = MESSAGE_SHIFT
    window = np.pad(candidate, ((dy, dy), (dx, dx)))
    return waves.ncc_search(window, reference)


HUD_CENTERS = (58, 106, 154, 202)
HUD_ROW = 139
"""The crew icons' centres at 720p: four tiles 48 pixels apart in one row."""
HUD_SIZE = 48
HUD_SLACK = 2
"""Lean's 256-pixel icon canvas as the HUD draws it: 48 pixels, centred on
its tile (the banner's weapon in the player's tile scored best at 48 and
within a pixel of the centre in Japanese, English and both Chinese
videos and the player's sessions); read within ``HUD_SLACK`` pixels."""


def hud_icon(item: dict) -> np.ndarray:
    """A weapon's icon (an item of Lean's, :data:`weapons.ITEMS`) as the
    HUD draws it: RGBA ``[s, s, 4]`` at :data:`HUD_SIZE`."""
    icon = Image.open(weapons.ICONS / item["icon"]).convert("RGBA")
    return np.asarray(icon.resize((HUD_SIZE, HUD_SIZE), Image.BILINEAR))


def hud_bank(icons: list[np.ndarray]) -> tuple[torch.Tensor, torch.Tensor]:
    """The weapons' HUD icons (RGBA, :func:`hud_icon`) as RGB templates
    ``[K, 3, s, s]``, zero-mean under their masks and zero outside, and the
    masks ``[K, 1, s, s]`` (the artwork's opaque pixels)."""
    templates, masks = [], []
    for icon in icons:
        rgba = np.asarray(icon).astype(np.float32)
        mask = (rgba[..., 3] > 128).astype(np.float32)
        rgb = rgba[..., :3].transpose(2, 0, 1)
        mean = (rgb * mask).sum((1, 2), keepdims=True) / max(mask.sum(), 1.0)
        templates.append((rgb - mean) * mask)
        masks.append(mask)
    return (
        torch.from_numpy(np.stack(templates)),
        torch.from_numpy(np.stack(masks))[:, None],
    )


def slot_scores(hud: np.ndarray, bank: tuple[torch.Tensor, torch.Tensor]) -> np.ndarray:
    """``[4, K]``: each tile of a HUD crop (:data:`HUD_BOX`) against every
    weapon's icon: the correlation of their colours over the icon's opaque
    pixels (the tile's ink behind it left out), the best within
    :data:`HUD_SLACK` of the tile's centre."""
    templates, masks = bank
    span = HUD_SIZE + 2 * HUD_SLACK
    y0 = HUD_ROW - HUD_SIZE // 2 - HUD_SLACK - HUD_BOX[0]
    windows = []
    for cx in HUD_CENTERS:
        x0 = cx - HUD_SIZE // 2 - HUD_SLACK - HUD_BOX[2]
        windows.append(hud[y0 : y0 + span, x0 : x0 + span])
    x = torch.from_numpy(np.stack(windows).astype(np.float32)).permute(0, 3, 1, 2)
    n = len(HUD_CENTERS)
    num = F.conv2d(x, templates)  # [4, K, o, o], the channels summed
    flat = x.reshape(n * 3, 1, span, span)
    s1 = F.conv2d(flat, masks).reshape(n, 3, *num.shape[1:])
    s2 = F.conv2d(flat * flat, masks).reshape(n, 3, *num.shape[1:])
    count = masks.sum((1, 2, 3)).view(1, -1, 1, 1)
    var = (s2 - s1 * s1 / count).sum(1).clamp_min(count * 25.0)
    norm = templates.pow(2).sum((1, 2, 3)).sqrt().clamp_min(1e-6).view(1, -1, 1, 1)
    return (num / (var.sqrt() * norm)).flatten(2).max(2).values.numpy()


TILE_DOWN = 100
"""A tile whose median saturation (0 to 255, the 40 pixels around its
centre) is under this shows its player down: a grey cross over a dark
tile, the weapon under it unreadable (down tiles 25 to 82, standing ones
in the team's ink 98 and up, nearly all from 120; a player can still be
down in the countdown, most often in Big Run)."""


def tiles_down(hud: np.ndarray) -> list[bool]:
    """Which of a HUD crop's four tiles show their player down."""
    hsv = np.asarray(Image.fromarray(hud).convert("HSV"))
    y0 = HUD_ROW - HUD_BOX[0] - 20
    out = []
    for cx in HUD_CENTERS:
        x0 = cx - HUD_BOX[2] - 20
        out.append(float(np.median(hsv[y0 : y0 + 40, x0 : x0 + 40, 1])) < TILE_DOWN)
    return out


def wave_slots(
    huds: np.ndarray, times: np.ndarray, bank
) -> tuple[np.ndarray, list[bool]] | None:
    """A wave's ``[4, K]`` slot scores, the median over its HUD frames
    (one frame a bad moment cannot carry), and which tiles show their
    player down in most of them; None without frames."""
    found = [h for h, t in zip(huds, times) if not np.isnan(t)]
    if not found:
        return None
    scores = np.median([slot_scores(h, bank) for h in found], axis=0)
    downs = np.array([tiles_down(h) for h in found])
    return scores, (downs.sum(0) * 2 > len(found)).tolist()


def _worker(todo: list[dict]) -> None:
    """Read ``todo``'s jobs into the cache, one after another."""
    os.nice(19)
    torch.set_num_threads(1)
    for k, job in enumerate(todo):
        name = waves.job_name(job)
        path = cache_file(name)
        if path.is_file():
            continue
        started = time.time()
        try:
            arrays = read_job(job)
        except (RuntimeError, ValueError, OSError) as error:
            print(f"{name}: {error}", flush=True)
            continue
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".part.npz")
        np.savez_compressed(tmp, meta=np.asarray(json.dumps(job)), **arrays)
        tmp.rename(path)
        print(
            f"{k + 1}/{len(todo)} {name}: {len(arrays['wave'])} waves"
            f" ({time.time() - started:.0f} s)",
            flush=True,
        )


def read_all(workers: int, only: list[str]) -> None:
    """``read``: every job not read yet, by ``workers`` processes, each
    taking whole videos (the mount reads each part of a file once)."""
    todo = [
        j
        for j in waves.all_jobs()
        if not only or any(o in waves.job_name(j) for o in only)
    ]
    todo = [j for j in todo if not cache_file(waves.job_name(j)).is_file()]
    todo.sort(key=lambda j: (j["video"], min(w["start_s"] for w in j["waves"])))
    print(f"{len(todo)} jobs to read", flush=True)
    if workers <= 1:
        _worker(todo)
        return
    videos = sorted({j["video"] for j in todo})
    share = {v: i % workers for i, v in enumerate(videos)}
    parts = [[j for j in todo if share[j["video"]] == w] for w in range(workers)]
    with mp.get_context("spawn").Pool(workers) as pool:
        pool.map(_worker, parts)


def pool_map(fn, workers: int) -> dict:
    """``fn`` over the read jobs' files, split among ``workers`` processes
    (each returns name -> result), the results merged."""
    files = read_files()
    parts = [files[i::workers] for i in range(workers)]
    out: dict = {}
    with mp.get_context("spawn").Pool(workers) as pool:
        for part in pool.imap_unordered(fn, parts):
            out.update(part)
    return out


def job_of(data) -> tuple[str, dict]:
    job = json.loads(str(data["meta"]))
    return waves.job_name(job), job


def wave_key(wave: int, start_s: float, numbers: list[int]) -> str:
    """A wave's key in the steps' outputs: its number, or ``<number>@<start>``
    where the job's index gives two waves one number (9 jobs of the
    corpus)."""
    return str(wave) if numbers.count(wave) == 1 else f"{wave}@{start_s:.1f}"


def data_keys(data) -> list[str]:
    numbers = [int(x) for x in data["wave"]]
    return [wave_key(n, float(t), numbers) for n, t in zip(numbers, data["start_s"])]


TIDE_MATCH = 0.6
TIDE_MARGIN = 0.4
"""A tide is read when its level's step is at least ``TIDE_MATCH`` with a
lead of ``TIDE_MARGIN`` over the next level's: of 890 waves of the first
jobs whose first message names their tide (low) or rules low out (the
ordinary line), the best level was right in all, its lead 0.62 or more
in 99% of them."""


def _tides_worker(paths: list[Path]) -> dict:
    os.nice(19)
    out = {}
    for path in paths:
        data = np.load(path)
        name, _ = job_of(data)
        crops = images(data, "tide")
        out[name] = {}
        for w, key in enumerate(data_keys(data)):
            steps = tide_steps(crops[w])
            if not steps:
                continue
            best = max(steps, key=steps.get)
            per_frame = [tide_steps([c]).get(best, -1e9) for c in crops[w]]
            k = int(np.argmax(per_frame))
            out[name][key] = {
                "steps": steps,
                "t": round(float(data["tide_t"][w][k]), 2),
            }
    return out


def read_tides(workers: int) -> dict:
    """``tides``: every read wave's steps at the three levels and its
    clearest frame (``intros/tides.json``: name -> wave -> ``{steps, t}``)."""
    out = pool_map(_tides_worker, workers)
    (CACHE / "tides.json").write_text(json.dumps(out, indent=0) + "\n")
    print(f"{len(out)} jobs, {sum(len(v) for v in out.values())} waves")
    return out


def tide_read(steps: dict[str, float]) -> dict:
    """A wave's tide from its steps: ``{key, score, second, second_score}``,
    ``key`` None when unsure."""
    order = sorted(steps.items(), key=lambda kv: -kv[1])
    (key, score), (second, second_score) = order[0], order[1]
    found = score >= TIDE_MATCH and score - second_score >= TIDE_MARGIN
    return {
        "key": key if found else None,
        "score": score,
        "best": key,
        "second": second,
        "second_score": second_score,
    }


SLOT_HOLD = 0.45
SLOT_NEAR = 0.15
"""A slot holds a weapon when its icon scores ``SLOT_HOLD`` there and
within ``SLOT_NEAR`` of its best slot (of 1,143 waves of the first jobs,
the banner's weapon scored 0.56 or more in its best slot in 95% of them,
with a lead of 0.34 or more over the next slot)."""
FILL_MATCH = 0.75
FILL_MARGIN = 0.1
"""A wave without a banner read takes its slot's best weapon when that
scores ``FILL_MATCH`` with this lead over the slot's second."""


def holders(scores: np.ndarray, k: int, down: list[bool] | None = None) -> set[int]:
    """The slots holding weapon ``k`` (``scores``: a wave's ``[4, K]``),
    the tiles of players down (``down``) left out."""
    column = scores[:, k]
    return {
        s
        for s in range(len(column))
        if column[s] >= SLOT_HOLD
        and column[s] >= column.max() - SLOT_NEAR
        and not (down and down[s])
    }


def player_slot(
    scores: dict,
    banner: dict,
    down: dict | None = None,
) -> dict:
    """The player's slot in a job, as the user finds it: the slot holding
    the weapon wave 1's banner names (the first wave with a banner read
    and the weapon in a slot); where two slots hold it, the next waves'
    banners settle it. ``scores``: wave -> ``[4, K]`` (any keys that sort
    in the waves' order); ``banner``: wave -> the banner weapon's index;
    ``down``: wave -> the tiles of players down. ``{slot, wave,
    candidates}``: ``slot`` None when no banner weapon is in a slot or the
    slots stay tied."""
    candidates: set[int] | None = None
    anchor = None
    for wave in sorted(scores):
        if wave not in banner:
            continue
        held = holders(scores[wave], banner[wave], (down or {}).get(wave))
        if not held:
            continue
        if candidates is None:
            candidates, anchor = held, wave
        elif candidates & held:
            candidates &= held
        if len(candidates) == 1:
            break
    if not candidates:
        return {"slot": None, "wave": None, "candidates": []}
    return {
        "slot": next(iter(candidates)) if len(candidates) == 1 else None,
        "wave": anchor,
        "candidates": sorted(candidates),
    }


def slot_wave(
    scores: np.ndarray,
    slot: int,
    banner: int | None,
    keys: list,
    down: list[bool] | None = None,
) -> dict:
    """A wave's slot read against its banner: the slot's best weapon (with
    the second), where the banner's weapon is (its best slot and that
    slot's lead over the next), and whether they agree: True when the
    slot holds the banner's weapon, False when another slot does and this
    one does not (and reads best another), None when the HUD shows no
    weapon well enough (every
    slot under :data:`SLOT_HOLD` for it), the player is down (``down``:
    their tile shows the cross) or no banner was read."""
    row = scores[slot]
    order = np.argsort(row)[::-1]
    out = {
        "slot": slot,
        "key": keys[int(order[0])],
        "score": round(float(row[order[0]]), 3),
        "second": keys[int(order[1])],
        "second_score": round(float(row[order[1]]), 3),
        "slots": [[keys[int(np.argmax(s))], round(float(s.max()), 3)] for s in scores],
    }
    if down and down[slot]:
        out["down"] = True
    if banner is None or out.get("down"):
        out["agree"] = None
        if banner is None:
            return out
    column = scores[:, banner]
    best = int(np.argmax(column))
    out["banner_score"] = round(float(column[slot]), 3)
    out["banner_slot"] = best
    out["banner_lead"] = round(float(column[best] - np.sort(column)[-2]), 3)
    if out.get("down"):
        return out
    held = holders(scores, banner, down)
    if slot in held or out["key"] == keys[banner]:
        out["agree"] = True  # the slot holds it, or reads it best of all
    elif held:
        out["agree"] = False
    else:
        out["agree"] = None
    return out


def _slots_worker(paths: list[Path]) -> dict:
    os.nice(19)
    torch.set_num_threads(1)
    icon_set = weapons.icons()
    keys = [item["key"] for item, _ in icon_set]
    bank = hud_bank([hud_icon(item) for item, _ in icon_set])
    reads = json.loads((waves.CACHE / "weapons.json").read_text())
    out = {}
    for path in paths:
        data = np.load(path)
        name, _ = job_of(data)
        # waves by (number, start): two waves of one number stay apart
        scores, times, down, names = {}, {}, {}, {}
        numbered = reads.get(name) or {}
        for w, key in enumerate(data_keys(data)):
            if data["extra"][w]:
                continue  # the extra wave's tiles move (its order can change)
            got = wave_slots(data["hud"][w], data["hud_t"][w], bank)
            if got is not None:
                at = (int(data["wave"][w]), float(data["start_s"][w]))
                scores[at], down[at] = got
                names[at] = key
                times[at] = [
                    round(float(t), 2) for t in data["hud_t"][w] if not np.isnan(t)
                ]
        banner = {
            at: keys.index(numbered[str(at[0])]["key"])
            for at in scores
            if (numbered.get(str(at[0])) or {}).get("key") in keys
        }
        anchor = player_slot(scores, banner, down)
        if anchor["wave"] is not None:
            anchor["wave"] = anchor["wave"][0]
        waves_out = {}
        for at, s in scores.items():
            if anchor["slot"] is None:
                waves_out[names[at]] = {"slot": None, "t": times[at]}
                continue
            got = slot_wave(s, anchor["slot"], banner.get(at), keys, down[at])
            got["t"] = times[at]
            got["anchor"] = anchor["wave"]
            waves_out[names[at]] = got
        out[name] = {"anchor": anchor, "waves": waves_out}
    return out


def read_slots(workers: int) -> dict:
    """``slots``: every read job's player slot and each wave's slot read
    against its banner (``intros/slots.json``: name -> ``{anchor, waves}``),
    from the HUD frames and the banner reads of ``waves weapons``."""
    out = pool_map(_slots_worker, workers)
    (CACHE / "slots.json").write_text(json.dumps(out, indent=0) + "\n")
    reads = [r for job in out.values() for r in job["waves"].values()]
    print(
        f"{len(out)} jobs, {sum(j['anchor']['slot'] is not None for j in out.values())} with a slot;"
        f" {len(reads)} waves: agree {sum(r.get('agree') is True for r in reads)},"
        f" disagree {sum(r.get('agree') is False for r in reads)}"
    )
    return out


def message_items() -> list[dict]:
    """Every read wave's most complete message frame: ``{name, wave, extra,
    k, t, mask}``."""
    out = []
    for path in read_files():
        data = np.load(path)
        name, _ = job_of(data)
        crops = images(data, "msg")
        for w, wave in enumerate(data["wave"]):
            got = best_message(crops[w])
            if got is None:
                continue
            k, mask = got
            out.append(
                {
                    "name": name,
                    "wave": int(wave),
                    "extra": bool(data["extra"][w]),
                    "k": k,
                    "t": round(float(data["msg_t"][w][k]), 2),
                    "mask": mask,
                }
            )
    return out


def message_crop(name: str, wave: int, k: int) -> np.ndarray:
    """A read wave's message frame ``k`` (its text, RGB)."""
    data = np.load(cache_file(name))
    w = [int(x) for x in data["wave"]].index(wave)
    crop = images(data, "msg")[w][k]
    return crop[TEXT[0] : TEXT[1], TEXT[2] : TEXT[3]]


def messages_sheet(threshold: float = 0.85) -> None:
    """``messages``: the waves' messages grouped by likeness, each group's
    first three on contact sheets (``intros/messages/groups-N.png``,
    ``groups.json``) to name by eye (:data:`NAMED_MESSAGES`)."""
    from PIL import ImageDraw

    items = [i for i in message_items() if (i["mask"] > 127).sum() >= MESSAGE_LETTERS]
    groups: list[list[int]] = []
    heads: torch.Tensor | None = None  # each group's first message
    dy, dx = MESSAGE_SHIFT
    for i, item in enumerate(items):
        if heads is not None:
            window = torch.from_numpy(np.pad(item["mask"], ((dy, dy), (dx, dx))))
            scores = weapons.ncc_best(window, heads).numpy()
            best = int(np.argmax(scores))
            if scores[best] >= threshold:
                groups[best].append(i)
                continue
        groups.append([i])
        head = mask_templates([item["mask"]])
        heads = head if heads is None else torch.cat([heads, head])
    groups.sort(key=len, reverse=True)
    out = CACHE / "messages"
    out.mkdir(parents=True, exist_ok=True)
    (out / "groups.json").write_text(
        json.dumps(
            [[[items[j]["name"], items[j]["wave"]] for j in g] for g in groups],
            indent=0,
        )
    )
    h, w = (TEXT[1] - TEXT[0]) // 2, (TEXT[3] - TEXT[2]) // 2
    per = 40
    for s in range(0, len(groups), per):
        part = groups[s : s + per]
        sheet = Image.new("RGB", (3 * w + 70, len(part) * h), (40, 40, 40))
        draw = ImageDraw.Draw(sheet)
        for r, group in enumerate(part):
            draw.text((2, r * h + 4), f"{s + r}", fill=(255, 0, 255))
            draw.text((2, r * h + 22), f"n{len(group)}", fill=(255, 255, 0))
            for c, j in enumerate(group[:3]):
                crop = message_crop(items[j]["name"], items[j]["wave"], items[j]["k"])
                sheet.paste(Image.fromarray(crop[::2, ::2]), (70 + c * w, r * h))
        sheet.save(out / f"groups-{s // per}.png")
    for k, group in enumerate(groups):
        if len(group) >= 2:
            print(
                k, len(group), [(items[j]["name"], items[j]["wave"]) for j in group[:3]]
            )
    print(f"{len(items)} messages, {len(groups)} groups")


EVENTS = {
    "CoopEvent_Rush": "Rush",
    "CoopEvent_Fog": "Fog",
    "CoopEvent_Geyser": "Goldie Seeking",
    "CoopEvent_Dozer": "The Griller",
    "CoopEvent_Hakobiya": "The Mothership",
    "CoopEvent_Relay": "Giant Tornado",
    "CoopEvent_Tamaire": "Mudmouth Eruptions",
    "CoopEvent_Missile": "Cohock Charge",
}
"""The night-wave events by Lean's keys (``CommonMsg/Glossary``), with
their official English names (Japanese and Chinese in his language
tables: :func:`event_names`)."""

MESSAGES: dict[str, tuple[str | None, str | None, str]] = {
    "boss": (None, None, "オオモノシャケが 現れたようだね あわてることはないよ… だが、急いで見つけるんだ"),
    "big_run": (None, None, "あんなところから シャケが… あわてず 無理せず 立ち向かうんだ"),
    "horde_low": (None, "low", "干上がった土地のほうに シャケの大群がやってきた これは全員で 向かってくれたまえ"),
    "rush": ("CoopEvent_Rush", None, "ヒカリバエだ… シャケたちが さわがしくなったね 体が光ったら とにかく気をつけなさい"),
    "fog": ("CoopEvent_Fog", None, "霧だ… 困ったね だが、絶望の中にこそ 希望の光が見えたりするものだ"),
    "fog_low": ("CoopEvent_Fog", "low", "干上がった土地のほうに シャケの大群が 集まってきた だが、この霧だ… 十分気をつけなさい"),
    "goldie_seeking": ("CoopEvent_Geyser", None, "カンケツセンだ… 近くに キンシャケが かくれているね 待っていても始まらない、みんなで探すんだ"),
    "goldie_out": ("CoopEvent_Geyser", None, "キンシャケが 出たようだ あわてず急いで… チャンスの時こそ 気を引きしめなさい"),
    "griller": ("CoopEvent_Dozer", None, "グリルが出てきた… 背中の弱点を ねらうんだ 大事なものは見えないところにある… かれらが そうであるように"),
    "mothership": ("CoopEvent_Hakobiya", None, "ハコビヤが出てきたね… あせる必要はないよ、全員で向かうんだ"),
    "mothership_low": ("CoopEvent_Hakobiya", "low", "干上がった土地のほうに ハコビヤが出てきたね… あせる必要はないよ、全員で向かうんだ"),
    "tornado": ("CoopEvent_Relay", "low", "巨大タツマキだ! 巻き上げられたものが 干上がった土地に落ちて… おや、海に近いイクラコンテナが ふさがってしまったようだ"),
    "far_basket": ("CoopEvent_Relay", "low", "イクラコンテナまで遠いな… 仕方ない、今回は 金イクラ1コを2コ分として カウントしておく"),
    "mudmouth": ("CoopEvent_Tamaire", None, "ドロシャケが 地下から ふき出してきた 「開いた口には ボムを入れよ」… 海の鉄則だね"),
    "cohock_charge": ("CoopEvent_Missile", "low", "干上がった土地のほうに ドスコイの大群がやってきた 設置してあるキャノンを うまく使ってくれたまえ"),
}  # fmt: skip
"""Grizzco's first messages: kind -> (the night-wave event it names, the
tide it names, its Japanese line), read by eye on the contact sheets of
:func:`messages_sheet` (the same lines in English, both Chinese scripts
are named examples of the same kind, :data:`NAMED_MESSAGES`). ``boss`` is
an ordinary wave's line (a Big Run's is ``big_run``), ``horde_low`` the
low tide's; Goldie Seeking opens with its gushers (``goldie_seeking``) or
with a Goldie out already (``goldie_out``, "There's the Goldie!", Grizzco
then says one hides somewhere); ``far_basket`` follows the Giant
Tornado's line within two seconds (the basket by the sea blocked, each
Golden Egg counts as two), so a wave's later frames may show it alone.
The Giant Tornado comes at low tide (its things fall on the dried-up
land): the graphic read low on all 83 tornado and 15 far-basket waves it
read."""

NAMED_MESSAGES: dict[str, str] = {
    # big_run, ja
    "25D1lDlPCv4/job-00#1": "big_run",
    "3DAGSopa42I/job-00#1": "big_run",
    "8MTU0v4VxjI/job-00#2": "big_run",
    "NdDWlneWB0w/job-00#2": "big_run",
    "aWtiNNJRMq8/job-00#1": "big_run",
    # boss, en
    "TJ69nYavcoQ/job-00#3": "boss",
    "TJ69nYavcoQ/job-01#1": "boss",
    "TJ69nYavcoQ/job-01#2": "boss",
    "TJ69nYavcoQ/job-01#3": "boss",
    "TJ69nYavcoQ/job-02#1": "boss",
    "TJ69nYavcoQ/job-05#3": "boss",
    "TJ69nYavcoQ/job-12#3": "boss",
    "TJ69nYavcoQ/job-15#2": "boss",
    "TJ69nYavcoQ/job-19#1": "boss",
    "TJ69nYavcoQ/job-19#2": "boss",
    # boss, ja
    "-L7_F8dWjYQ/job-00#2": "boss",
    "-LAkdbOWJsM/job-00#1": "boss",
    "1_vU1a0dwgI/job-00#1": "boss",
    "6q6IbO9ASO0/job-00#2": "boss",
    "7a_k-nosndQ/job-01#1": "boss",
    "-L7_F8dWjYQ/job-10#2": "boss",
    "-LAkdbOWJsM/job-06#1": "boss",
    "1_vU1a0dwgI/job-00#2": "boss",
    "6q6IbO9ASO0/job-16#1": "boss",
    "7a_k-nosndQ/job-00#2": "boss",
    "-LAkdbOWJsM/job-15#3": "boss",
    "Qfwhf5Swyzs/job-35#1": "boss",
    "UPksi77Xrjs/job-10#2": "boss",
    "ZZcV5bBeOc0/job-12#1": "boss",
    # boss, zh-Hans
    "sessions/2026-09-25_11-26-22/video-01#1": "boss",
    "sessions/2026-09-25_13-06-16/video-01#2": "boss",
    "sessions/2026-09-27_13-20-24/video-01#1": "boss",
    "sessions/2026-09-27_13-27-42/video-01#3": "boss",
    "sessions/2026-09-27_13-35-01/video-01#1": "boss",
    "sessions/2026-09-27_15-09-34/video-01#1": "boss",
    "sessions/2026-09-27_15-09-34/video-01#2": "boss",
    "sessions/2026-09-27_15-09-34/video-01#3": "boss",
    "sessions/2026-09-27_15-20-03/video-01#3": "boss",
    # boss, zh-Hant
    "mzyQzjS43SQ/job-04#2": "boss",
    "oOIJ63A69rE/job-00#1": "boss",
    "mzyQzjS43SQ/job-05#2": "boss",
    "mzyQzjS43SQ/job-05#3": "boss",
    "mzyQzjS43SQ/job-06#1": "boss",
    "mzyQzjS43SQ/job-01#1": "boss",
    "oOIJ63A69rE/job-11#2": "boss",
    "mzyQzjS43SQ/job-02#1": "boss",
    "mzyQzjS43SQ/job-03#1": "boss",
    "mzyQzjS43SQ/job-04#1": "boss",
    # cohock_charge, en
    "TJ69nYavcoQ/job-00#2": "cohock_charge",
    # cohock_charge, ja
    "-L7_F8dWjYQ/job-00#1": "cohock_charge",
    "-LAkdbOWJsM/job-05#3": "cohock_charge",
    "1_vU1a0dwgI/job-08#3": "cohock_charge",
    "6q6IbO9ASO0/job-34#1": "cohock_charge",
    "7a_k-nosndQ/job-15#1": "cohock_charge",
    # cohock_charge, zh-Hans
    "sessions/2026-09-30_18-57-15/video-01#1": "cohock_charge",
    # cohock_charge, zh-Hant
    "mzyQzjS43SQ/job-21#1": "cohock_charge",
    "mzyQzjS43SQ/job-27#1": "cohock_charge",
    "mzyQzjS43SQ/job-29#2": "cohock_charge",
    "oOIJ63A69rE/job-15#1": "cohock_charge",
    "oOIJ63A69rE/job-02#2": "cohock_charge",
    # far_basket, ja
    "1_vU1a0dwgI/job-20#2": "far_basket",
    "6q6IbO9ASO0/job-07#2": "far_basket",
    "JkE87ObYo-I/job-17#2": "far_basket",
    "KiDx4xuSers/job-18#3": "far_basket",
    "ZZcV5bBeOc0/job-32#1": "far_basket",
    "ZZcV5bBeOc0/job-33#1": "far_basket",
    "ZZcV5bBeOc0/job-34#2": "far_basket",
    "ZZcV5bBeOc0/job-47#2": "far_basket",
    # fog, en
    "TJ69nYavcoQ/job-07#2": "fog",
    "TJ69nYavcoQ/job-10#2": "fog",
    "TJ69nYavcoQ/job-23#3": "fog",
    # fog, ja
    "1_vU1a0dwgI/job-02#2": "fog",
    "25D1lDlPCv4/job-01#2": "fog",
    "3DAGSopa42I/job-00#3": "fog",
    "6q6IbO9ASO0/job-03#1": "fog",
    "83rSXj_TVgo/job-03#2": "fog",
    # fog, zh-Hans
    "sessions/2026-09-27_13-35-01/video-01#3": "fog",
    # fog, zh-Hant
    "mzyQzjS43SQ/job-25#3": "fog",
    # fog_low, zh-Hant
    "oOIJ63A69rE/job-09#2": "fog_low",
    # fog_low, ja
    "-L7_F8dWjYQ/job-08#3": "fog_low",
    "-LAkdbOWJsM/job-02#1": "fog_low",
    "6q6IbO9ASO0/job-11#2": "fog_low",
    "83rSXj_TVgo/job-04#1": "fog_low",
    "8xXx-Fwy_vw/job-04#2": "fog_low",
    # fog_low, zh-Hans
    "sessions/2026-09-30_19-04-57/video-01#3": "fog_low",
    # goldie_out, en
    "TJ69nYavcoQ/job-03#1": "goldie_out",
    "TJ69nYavcoQ/job-26#2": "goldie_out",
    "TJ69nYavcoQ/job-12#1": "goldie_out",
    # goldie_out, ja
    "-L7_F8dWjYQ/job-09#3": "goldie_out",
    "6q6IbO9ASO0/job-12#1": "goldie_out",
    "7eskLrp0xy4/job-03#1": "goldie_out",
    "83rSXj_TVgo/job-04#3": "goldie_out",
    "8xXx-Fwy_vw/job-13#3": "goldie_out",
    # goldie_out, zh-Hans
    "sessions/2026-09-27_15-20-03/video-01#1": "goldie_out",
    # goldie_out, zh-Hant
    "oOIJ63A69rE/job-18#3": "goldie_out",
    "oOIJ63A69rE/job-30#1": "goldie_out",
    # goldie_seeking, en
    "TJ69nYavcoQ/job-16#2": "goldie_seeking",
    # goldie_seeking, ja
    "1_vU1a0dwgI/job-22#3": "goldie_seeking",
    "6q6IbO9ASO0/job-05#2": "goldie_seeking",
    "7a_k-nosndQ/job-16#1": "goldie_seeking",
    "7eskLrp0xy4/job-15#2": "goldie_seeking",
    "83rSXj_TVgo/job-13#1": "goldie_seeking",
    # goldie_seeking, zh-Hant
    "mzyQzjS43SQ/job-04#3": "goldie_seeking",
    # griller, en
    "TJ69nYavcoQ/job-00#1": "griller",
    "TJ69nYavcoQ/job-17#2": "griller",
    "TJ69nYavcoQ/job-21#1": "griller",
    "TJ69nYavcoQ/job-24#1": "griller",
    # griller, ja
    "-LAkdbOWJsM/job-08#3": "griller",
    "1_vU1a0dwgI/job-07#1": "griller",
    "3DAGSopa42I/job-01#1": "griller",
    "6q6IbO9ASO0/job-04#3": "griller",
    "7a_k-nosndQ/job-09#2": "griller",
    "-LAkdbOWJsM/job-10#3": "griller",
    "6q6IbO9ASO0/job-20#1": "griller",
    "8MTU0v4VxjI/job-13#1": "griller",
    "H60rLLxwIik/job-01#2": "griller",
    "KD6OO2oZyxA/job-08#2": "griller",
    # griller, zh-Hans
    "sessions/2026-09-27_14-16-51/video-01#3": "griller",
    "sessions/2026-09-30_18-35-48/video-01#1": "griller",
    # griller, zh-Hant
    "mzyQzjS43SQ/job-01#2": "griller",
    "mzyQzjS43SQ/job-22#1": "griller",
    "oOIJ63A69rE/job-00#3": "griller",
    "oOIJ63A69rE/job-14#2": "griller",
    "oOIJ63A69rE/job-25#2": "griller",
    # horde_low, en
    "TJ69nYavcoQ/job-02#2": "horde_low",
    "TJ69nYavcoQ/job-04#2": "horde_low",
    "TJ69nYavcoQ/job-06#3": "horde_low",
    "TJ69nYavcoQ/job-09#3": "horde_low",
    "TJ69nYavcoQ/job-13#1": "horde_low",
    "TJ69nYavcoQ/job-05#1": "horde_low",
    "TJ69nYavcoQ/job-12#2": "horde_low",
    # horde_low, ja
    "-LAkdbOWJsM/job-01#2": "horde_low",
    "1_vU1a0dwgI/job-02#1": "horde_low",
    "6q6IbO9ASO0/job-05#3": "horde_low",
    "7a_k-nosndQ/job-00#1": "horde_low",
    "7eskLrp0xy4/job-01#1": "horde_low",
    "-L7_F8dWjYQ/job-01#1": "horde_low",
    "1_vU1a0dwgI/job-06#3": "horde_low",
    "7a_k-nosndQ/job-03#1": "horde_low",
    "7eskLrp0xy4/job-10#1": "horde_low",
    "83rSXj_TVgo/job-00#1": "horde_low",
    "Qfwhf5Swyzs/job-29#2": "horde_low",
    # horde_low, zh-Hans
    "sessions/2026-09-27_13-20-24/video-01#3": "horde_low",
    "sessions/2026-09-27_13-27-42/video-01#2": "horde_low",
    "sessions/2026-09-27_14-24-08/video-01#3": "horde_low",
    "sessions/2026-09-27_14-44-22/video-01#1": "horde_low",
    "sessions/2026-09-27_14-54-32/video-01#2": "horde_low",
    # horde_low, zh-Hant
    "mzyQzjS43SQ/job-06#2": "horde_low",
    "oOIJ63A69rE/job-03#2": "horde_low",
    "mzyQzjS43SQ/job-08#2": "horde_low",
    "mzyQzjS43SQ/job-10#3": "horde_low",
    "mzyQzjS43SQ/job-11#3": "horde_low",
    "mzyQzjS43SQ/job-10#1": "horde_low",
    "oOIJ63A69rE/job-19#1": "horde_low",
    # mothership, en
    "TJ69nYavcoQ/job-25#3": "mothership",
    # mothership, ja
    "-L7_F8dWjYQ/job-02#2": "mothership",
    "-LAkdbOWJsM/job-02#2": "mothership",
    "1_vU1a0dwgI/job-10#1": "mothership",
    "25D1lDlPCv4/job-11#1": "mothership",
    "3DAGSopa42I/job-01#3": "mothership",
    "25D1lDlPCv4/job-05#1": "mothership",
    "6q6IbO9ASO0/job-02#1": "mothership",
    "83rSXj_TVgo/job-06#2": "mothership",
    "8MTU0v4VxjI/job-03#3": "mothership",
    "Gw83_Nkz3CA/job-16#1": "mothership",
    "Qfwhf5Swyzs/job-30#1": "mothership",
    # mothership, zh-Hans
    "mzyQzjS43SQ/job-00#1": "mothership",
    "oOIJ63A69rE/job-04#2": "mothership",
    "mzyQzjS43SQ/job-22#2": "mothership",
    "mzyQzjS43SQ/job-23#2": "mothership",
    "sessions/2026-09-27_13-35-01/video-01#2": "mothership",
    "sessions/2026-09-27_14-16-51/video-01#2": "mothership",
    "sessions/2026-09-27_14-36-56/video-01#1": "mothership",
    "sessions/2026-09-30_18-50-33/video-01#2": "mothership",
    "mzyQzjS43SQ/job-37#3": "mothership",
    # mothership_low, zh-Hant
    "mzyQzjS43SQ/job-27#2": "mothership_low",
    # mothership_low, en
    "TJ69nYavcoQ/job-17#1": "mothership_low",
    # mothership_low, ja
    "7eskLrp0xy4/job-02#2": "mothership_low",
    "8bLLYH_6wwM/job-10#2": "mothership_low",
    "H60rLLxwIik/job-00#3": "mothership_low",
    "MM-RXebbH0A/job-07#1": "mothership_low",
    "Qfwhf5Swyzs/job-21#2": "mothership_low",
    # mothership_low, zh-Hans
    "sessions/2026-09-30_19-48-06/video-01#1": "mothership_low",
    # mudmouth, en
    "TJ69nYavcoQ/job-03#2": "mudmouth",
    "TJ69nYavcoQ/job-07#3": "mudmouth",
    "TJ69nYavcoQ/job-08#2": "mudmouth",
    "TJ69nYavcoQ/job-09#1": "mudmouth",
    "TJ69nYavcoQ/job-27#2": "mudmouth",
    # mudmouth, ja
    "1_vU1a0dwgI/job-03#1": "mudmouth",
    "7a_k-nosndQ/job-08#3": "mudmouth",
    "7eskLrp0xy4/job-00#1": "mudmouth",
    "83rSXj_TVgo/job-00#2": "mudmouth",
    "8bLLYH_6wwM/job-10#3": "mudmouth",
    # mudmouth, zh-Hans
    "sessions/2026-09-27_13-27-42/video-01#1": "mudmouth",
    "sessions/2026-09-27_14-04-14/video-01#2": "mudmouth",
    "sessions/2026-09-27_14-54-32/video-01#1": "mudmouth",
    "sessions/2026-09-30_18-43-18/video-01#2": "mudmouth",
    "sessions/2026-09-30_19-04-57/video-01#1": "mudmouth",
    # mudmouth, zh-Hant
    "mzyQzjS43SQ/job-25#1": "mudmouth",
    "oOIJ63A69rE/job-05#1": "mudmouth",
    "oOIJ63A69rE/job-28#1": "mudmouth",
    "oOIJ63A69rE/job-29#3": "mudmouth",
    "oOIJ63A69rE/job-32#1": "mudmouth",
    # rush, en
    "TJ69nYavcoQ/job-28#2": "rush",
    # rush, ja
    "-L7_F8dWjYQ/job-08#1": "rush",
    "-LAkdbOWJsM/job-03#3": "rush",
    "3DAGSopa42I/job-05#2": "rush",
    "6q6IbO9ASO0/job-00#1": "rush",
    "7a_k-nosndQ/job-02#1": "rush",
    "83rSXj_TVgo/job-24#2": "rush",
    "8MTU0v4VxjI/job-01#3": "rush",
    "8xXx-Fwy_vw/job-04#3": "rush",
    "KiDx4xuSers/job-04#2": "rush",
    "NdDWlneWB0w/job-18#1": "rush",
    # rush, zh-Hans
    "sessions/2026-09-25_11-26-22/video-01#2": "rush",
    "sessions/2026-09-27_14-36-56/video-01#2": "rush",
    "sessions/2026-09-30_19-48-06/video-01#2": "rush",
    # rush, zh-Hant
    "mzyQzjS43SQ/job-24#2": "rush",
    "oOIJ63A69rE/job-12#3": "rush",
    "oOIJ63A69rE/job-37#2": "rush",
    # tornado, en
    "TJ69nYavcoQ/job-11#3": "tornado",
    "TJ69nYavcoQ/job-15#3": "tornado",
    "TJ69nYavcoQ/job-20#1": "tornado",
    # tornado, ja
    "1_vU1a0dwgI/job-13#1": "tornado",
    "6q6IbO9ASO0/job-22#1": "tornado",
    "7a_k-nosndQ/job-00#3": "tornado",
    "7eskLrp0xy4/job-08#1": "tornado",
    "83rSXj_TVgo/job-16#3": "tornado",
    "8xXx-Fwy_vw/job-03#1": "tornado",
    "JkE87ObYo-I/job-11#3": "tornado",
    "UJiNl9K7fjE/job-11#3": "tornado",
    "ZZcV5bBeOc0/job-07#1": "tornado",
    "el4BEMmznUE/job-35#3": "tornado",
    "el4BEMmznUE/job-23#3": "tornado",
    "lKxZVci9I54/job-04#3": "tornado",
    # tornado, zh-Hans
    "sessions/2026-09-30_18-50-33/video-01#3": "tornado",
    # tornado, zh-Hant
    "mzyQzjS43SQ/job-30#1": "tornado",
    "oOIJ63A69rE/job-08#3": "tornado",
    "oOIJ63A69rE/job-10#2": "tornado",
    "oOIJ63A69rE/job-16#2": "tornado",
    "oOIJ63A69rE/job-18#2": "tornado",
}
"""Waves whose first message is certain (``<job>#<wave>`` -> kind of
:data:`MESSAGES`), read by eye: up to five of each group of
:func:`messages_sheet`'s contact sheets (4,313 waves' messages in 309
groups; the 59 of two or more and the 63 single ones on the box's dark
panel, the rest frames without the box), from different videos, each
checked again on a sheet of its own (a group at 0.8 can hold another
language's low-tide line: two were moved)."""
MESSAGE_LETTERS = 150
"""A message frame has at least this many letter pixels (at half size; a
line of a dozen characters has about 600)."""
MESSAGE_MATCH = 0.75
MESSAGE_MARGIN = 0.1
MESSAGE_VARIANT = 0.05
"""A wave's message is read as the best kind's when its named examples
score ``MESSAGE_MATCH`` with a lead of ``MESSAGE_MARGIN`` over the kinds
of another event; the tide it names counts when it leads its event's
other tide's line by ``MESSAGE_VARIANT`` (a Mothership's line and its low
tide's differ by a few characters: 1.0 against 0.91)."""


def message_references() -> tuple[list[str], torch.Tensor]:
    """The named examples' masks as templates: their kinds and ``[n, 1, h,
    w]`` (each zero-mean, unit-norm)."""
    kinds, masks = [], []
    for named, kind in NAMED_MESSAGES.items():
        name, wave = named.rsplit("#", 1)
        path = cache_file(name)
        if not path.is_file():
            continue
        data = np.load(path)
        w = [int(x) for x in data["wave"]].index(int(wave))
        got = best_message(images(data, "msg")[w])
        if got is None:
            continue
        masks.append(got[1])
        kinds.append(kind)
    return kinds, mask_templates(masks)


def mask_templates(masks: list[np.ndarray]) -> torch.Tensor:
    """Message masks as templates ``[n, 1, h, w]``, each zero-mean,
    unit-norm."""
    out = []
    for mask in masks:
        mask = mask - mask.mean()
        out.append(torch.from_numpy(mask / (np.linalg.norm(mask) + 1e-6)))
    return torch.stack(out)[:, None]


def message_read(mask: np.ndarray, kinds: list[str], refs: torch.Tensor) -> dict:
    """A message mask's kind: each kind's best example score, the best kind
    when it scores :data:`MESSAGE_MATCH` with a lead of
    :data:`MESSAGE_MARGIN`."""
    if (mask > 127).sum() < MESSAGE_LETTERS:
        return {"key": None, "score": None, "letters": int((mask > 127).sum())}
    dy, dx = MESSAGE_SHIFT
    window = torch.from_numpy(np.pad(mask, ((dy, dy), (dx, dx))))
    scores = weapons.ncc_best(window, refs).numpy()
    best: dict[str, float] = {}
    for kind, score in zip(kinds, scores):
        best[kind] = max(best.get(kind, -1.0), float(score))
    key, score = max(best.items(), key=lambda kv: kv[1])
    event, tide = MESSAGES[key][0], MESSAGES[key][1]
    others = [(k, v) for k, v in best.items() if MESSAGES[k][0] != event]
    second, second_score = max(others, key=lambda kv: kv[1], default=(None, -1.0))
    variant = max(
        (
            v
            for k, v in best.items()
            if MESSAGES[k][0] == event and MESSAGES[k][1] != tide
        ),
        default=-1.0,
    )
    found = score >= MESSAGE_MATCH and score - second_score >= MESSAGE_MARGIN
    return {
        "key": key if found else None,
        "score": round(score, 3),
        "best": key,
        "second": second,
        "second_score": round(second_score, 3),
        "tide_sure": score - variant >= MESSAGE_VARIANT,
    }


def wave_message(crops: list[np.ndarray | None], kinds: list[str], refs) -> dict | None:
    """A wave's message from its frames: each frame read against the named
    examples, the best-scoring frame's read (a later line may follow the
    first within the frames, as the Giant Tornado's does), with ``k`` its
    frame; None without frames."""
    reads = [
        (k, message_read(text_mask(c), kinds, refs))
        for k, c in enumerate(crops)
        if c is not None
    ]
    if not reads:
        return None
    k, read = max(
        reads, key=lambda kr: kr[1]["score"] if kr[1]["score"] is not None else -1.0
    )
    found = {MESSAGES[r["key"]][0] for _, r in reads if r["key"]}
    if len(found) > 1:  # two frames name different events
        read = read | {"key": None, "conflict": sorted(str(e) for e in found)}
    return read | {"k": k}


def _events_worker(paths: list[Path]) -> dict:
    os.nice(19)
    torch.set_num_threads(1)
    kinds, refs = message_references()
    out = {}
    for path in paths:
        data = np.load(path)
        name, _ = job_of(data)
        crops = images(data, "msg")
        out[name] = {}
        for w, key in enumerate(data_keys(data)):
            read = wave_message(crops[w], kinds, refs)
            if read is None:
                continue
            read["t"] = round(float(data["msg_t"][w][read.pop("k")]), 2)
            out[name][key] = read
    return out


def read_events(workers: int) -> dict:
    """``events``: every read wave's first message against the named ones
    (``intros/events.json``: name -> wave -> the read)."""
    out = pool_map(_events_worker, workers)
    (CACHE / "events.json").write_text(json.dumps(out, indent=0) + "\n")
    reads = [r for job in out.values() for r in job.values()]
    print(
        f"{len(out)} jobs, {len(reads)} waves, {sum(r['key'] is not None for r in reads)} read"
    )
    return out


def load(file: str) -> dict:
    """A step's output in the cache (empty when the step has not run)."""
    path = CACHE / file
    return json.loads(path.read_text()) if path.is_file() else {}


NOT_LOW = {
    "boss",
    "rush",
    "fog",
    "goldie_seeking",
    "goldie_out",
    "griller",
    "mothership",
    "mudmouth",
}
"""Lines never said at low tide outside Big Run, where a low tide has its
own (``horde_low``, ``fog_low``, ``mothership_low``, ``cohock_charge``,
``tornado``, ``far_basket``): of about 2,800 such waves read, the graphic
read none low but one (whose line was misnamed, since fixed). A Big Run says its own line at every tide and
the events' plain lines at low tide too."""


def message_tide(kind: str | None, mode: str) -> str | None:
    """What a wave's first message says of its tide: ``low``, ``not_low``
    (:data:`NOT_LOW`, outside Big Run) or None."""
    if kind is None:
        return None
    if MESSAGES[kind][1]:
        return MESSAGES[kind][1]
    return "not_low" if kind in NOT_LOW and mode != "big_run" else None


def tide_label(extra: bool, scan: dict | None, said: str | None) -> dict:
    """A wave's tide: the graphic's read (:func:`tide_read`), checked
    against what its first message says (``said``: :func:`message_tide`);
    ``conflict`` where they disagree."""
    if extra:
        return {
            "key": None,
            "confidence": 0.0,
            "source": "unread: the extra wave shows its King Salmonid's title, not the tide graphic",
        }
    read = tide_read(scan["steps"]) if scan else None
    out: dict = {"t": scan["t"], "steps": scan["steps"]} if scan else {}
    if read is None or read["key"] is None:
        if said == "low":
            return out | {
                "key": "low",
                "confidence": 0.9,
                "source": "Grizzco's first message (a low tide's line); the graphic unclear",
            }
        return out | {
            "key": None,
            "confidence": 0.0,
            "source": "unread: "
            + (
                "no tide graphic frames" if read is None else "the tide graphic unclear"
            ),
        }
    clear = read["score"] >= 1.0 and read["score"] - read["second_score"] >= 0.8
    if said == "low" and read["key"] == "low":
        return out | {
            "key": "low",
            "confidence": 0.99,
            "source": "tide graphic and Grizzco's first message (a low tide's line)",
        }
    if said == "not_low" and read["key"] != "low":
        return out | {
            "key": read["key"],
            "confidence": 0.97 if clear else 0.9,
            "source": "tide graphic (Grizzco's first message rules out low)",
        }
    if said == "low":
        return out | {
            "key": "low",
            "confidence": 0.6,
            "source": f"Grizzco's first message (a low tide's line); the graphic read {read['key']}",
            "conflict": True,
        }
    if said == "not_low":
        return out | {
            "key": "low",
            "confidence": 0.6,
            "source": "tide graphic; Grizzco's first message is never said at low tide outside Big Run",
            "conflict": True,
        }
    return out | {
        "key": read["key"],
        "confidence": 0.95 if clear else 0.8,
        "source": "tide graphic",
    }


def event_label(extra: bool, read: dict | None) -> dict:
    """A wave's night-wave event from its first message: ``key`` the
    event's (Lean's), ``none`` for a wave without one, None unread."""
    if extra:
        return {
            "key": "none",
            "name": "none",
            "confidence": 0.95,
            "source": "the extra wave: a King Salmonid, no night-wave event",
        }
    if read is None:
        return {
            "key": None,
            "name": None,
            "confidence": 0.0,
            "source": "unread: no message frames",
        }
    out = {"t": read["t"], "message": read.get("key"), "score": read.get("score")}
    if read.get("key") is None:
        why = (
            "no message on the frames"
            if read.get("score") is None
            else f"the message unsure (like {read['best']} {read['score']}, {read['second']} {read['second_score']})"
        )
        return out | {
            "key": None,
            "name": None,
            "confidence": 0.0,
            "source": "unread: " + why,
        }
    event = MESSAGES[read["key"]][0]
    clear = read["score"] >= 0.9 and read["score"] - read["second_score"] >= 0.15
    return out | {
        "key": event or "none",
        "name": EVENTS[event] if event else "none",
        "confidence": 0.99 if clear else 0.9,
        "source": f"Grizzco's first message ({read['key']})",
        "second": read["second"],
        "second_score": read["second_score"],
    }


def weapon_check(weapon: dict, slot: dict | None, items: dict) -> list[str]:
    """Adds the HUD's slot read to a wave's weapon (``weapon["hud"]``) and
    applies it: the banner's weapon in another slot and not the player's
    lowers its confidence to 0.6 at most (a flag); a wave without a banner
    read takes the slot's weapon at 0.7 or 0.8. The flags raised."""
    if not slot or slot.get("slot") is None:
        return []
    weapon["hud"] = {
        k: slot[k]
        for k in (
            "slot",
            "key",
            "score",
            "second",
            "second_score",
            "agree",
            "down",
            "banner_slot",
            "banner_score",
            "anchor",
            "t",
        )
        if k in slot
    }
    if weapon.get("key") is None and not slot.get("down"):
        clear = slot["score"] >= 0.85 and slot["score"] - slot["second_score"] >= 0.2
        if (
            slot["score"] >= FILL_MATCH
            and slot["score"] - slot["second_score"] >= FILL_MARGIN
        ):
            weapon.update(
                key=slot["key"],
                **{"class": weapons.weapon_class(slot["key"])},
                name=items[slot["key"]]["names"]["en"],
                confidence=0.8 if clear else 0.7,
                source="HUD: the player's slot (no banner read)",
            )
            return ["weapon from the HUD"]
        return []
    if slot["agree"] is False:
        weapon["confidence"] = min(weapon["confidence"], 0.6)
        return ["slot and banner disagree"]
    return []


def add_reads(rows: list[dict]) -> None:
    """Each row's tide, event and HUD slot read (from ``tides``, ``events``
    and ``slots``), in place; rows whose readers disagree carry
    ``flags``. An extra wave takes wave 3's weapon again where the HUD
    gave wave 3's."""
    tides, events, slots = load("tides.json"), load("events.json"), load("slots.json")
    if not (tides or events or slots):
        return
    items = {i["key"]: i for i in json.loads(weapons.ITEMS.read_text())["value"]}
    by_wave = {(r["job"], r["wave"]): r for r in rows}
    numbers: dict[str, list[int]] = {}
    for row in rows:
        numbers.setdefault(row["job"], []).append(row["wave"])
    for row in rows:
        name = row["job"]
        wave = wave_key(row["wave"], row["start_s"], numbers[name])
        message = (events.get(name) or {}).get(wave)
        said = message_tide(
            message.get("key") if message and message.get("tide_sure", True) else None,
            row["mode"]["mode"],
        )
        row["tide"] = tide_label(row["extra"], (tides.get(name) or {}).get(wave), said)
        row["event"] = event_label(row["extra"], message)
        flags = (
            ["tide graphic and message disagree"] if row["tide"].get("conflict") else []
        )
        if not row["extra"]:
            slot = ((slots.get(name) or {}).get("waves") or {}).get(wave)
            flags += weapon_check(row["weapon"], slot, items)
        if flags:
            row["flags"] = flags
    for row in rows:
        third = by_wave.get((row["job"], 3))
        if (
            row["extra"]
            and row["weapon"]["key"] is None
            and third
            and third["weapon"].get("source", "").startswith("HUD")
        ):
            row["weapon"].update(
                key=third["weapon"]["key"],
                **{"class": third["weapon"]["class"]},
                name=third["weapon"]["name"],
                confidence=round(0.95 * third["weapon"]["confidence"], 3),
                source="inherited: the extra wave keeps wave 3's weapon (from the HUD)",
            )


CHECK = waves.CHECK.with_name("waves-check-2.html")
CHECK_CARDS = 30


def clock(seconds: float) -> str:
    """A video time as m:ss (h:mm:ss from an hour)."""
    s = round(seconds)
    h, m, s = s // 3600, s // 60 % 60, s % 60
    return f"{h}:{m:02d}:{s:02d}" if h else f"{m}:{s:02d}"


def doubts(row: dict) -> list[tuple[int, float, str]]:
    """Why a row is worth checking: ``(category, closeness, reason)``, the
    lower the more doubtful. Categories: the slot and the banner disagree;
    the tide graphic and the message disagree; a tide read near its
    threshold (its lead within reach of :data:`TIDE_MARGIN`); an event
    read near its threshold (a message scoring under 0.95, where nearly
    all score 0.99, or one left unread above 0.4); a weapon from the HUD
    alone."""
    out = []
    flags = row.get("flags", ())
    tide, event = row.get("tide") or {}, row.get("event") or {}
    hud = row["weapon"].get("hud") or {}
    if "slot and banner disagree" in flags:
        out.append(
            (
                0,
                hud.get("banner_score") or 0.0,
                "the HUD's slot and the banner disagree",
            )
        )
    if "tide graphic and message disagree" in flags:
        out.append((1, 0.0, "the tide graphic and Grizzco's message disagree"))
    steps = tide.get("steps")
    if steps and not row["extra"]:
        read = tide_read(steps)
        lead = read["score"] - read["second_score"]
        if lead < 1.0 and read["score"] >= 0.3:
            out.append(
                (
                    2,
                    abs(lead - TIDE_MARGIN),
                    f"tide near the threshold ({read['best']} {read['score']}, next {read['second']} {read['second_score']})",
                )
            )
    score = event.get("score")
    if (
        score is not None
        and not row["extra"]
        and (
            (event.get("message") and score < 0.95)
            or (event.get("message") is None and score >= 0.4)
        )
    ):
        out.append(
            (
                3,
                abs(score - MESSAGE_MATCH),
                f"event near the threshold (message score {score})",
            )
        )
    if "weapon from the HUD" in flags:
        out.append((4, -hud.get("score", 0.0), "weapon from the HUD alone"))
    return out


def check_rows(rows: list[dict], n: int = CHECK_CARDS) -> list[tuple[dict, list[str]]]:
    """At most ``n`` rows to check, one a job, the most doubtful of each
    category first, the categories taking turns."""
    by_cat: dict[int, list] = {}
    for row in rows:
        for cat, close, reason in doubts(row):
            by_cat.setdefault(cat, []).append((close, row))
    for found in by_cat.values():
        found.sort(key=lambda cr: cr[0])
    picked, jobs = [], set()
    while len(picked) < n and any(by_cat.values()):
        for cat in sorted(by_cat):
            while by_cat[cat]:
                _, row = by_cat[cat].pop(0)
                if row["job"] in jobs:
                    continue
                picked.append(row)
                jobs.add(row["job"])
                break
            if len(picked) >= n:
                break
    picked.sort(key=lambda row: min(doubts(row)))
    return [(row, [r for _, _, r in doubts(row)]) for row in picked]


def crew_figure(video: str, t: float, slot: int, caption: str) -> tuple:
    """A check card's picture of the crew icons at ``t``: the frame, and
    the HUD's corner three times as large with the player's slot
    outlined."""
    frame = waves.frame_at(video, t)
    y0, y1, x0, x1 = HUD_BOX
    crop = np.ascontiguousarray(frame[y0:y1, x0:x1])
    cx = HUD_CENTERS[slot] - x0
    half = HUD_SIZE // 2 + 1
    top, bottom = HUD_ROW - y0 - half, HUD_ROW - y0 + half
    crop[top : top + 2, cx - half : cx + half] = (255, 0, 255)
    crop[bottom - 2 : bottom, cx - half : cx + half] = (255, 0, 255)
    crop[top:bottom, cx - half : cx - half + 2] = (255, 0, 255)
    crop[top:bottom, cx + half - 2 : cx + half] = (255, 0, 255)
    big = Image.fromarray(crop).resize(
        (crop.shape[1] * 3, crop.shape[0] * 3), Image.NEAREST
    )
    return (
        f"{caption}, {clock(t)}",
        waves.data_uri(frame, 640),
        waves.data_uri(np.asarray(big), 720),
    )


def check_page(n: int = CHECK_CARDS) -> Path:
    """``check``: the page (:data:`CHECK`) of the doubtful waves of
    ``waves.json``, each with the frames its tide, event and weapon were
    read from, a Wrong tick per field, kept in the browser; Save writes
    ``waves-check-2.json``."""
    import html

    rows = json.loads(waves.OUT.read_text())["rows"]
    by_wave = {(r["job"], r["wave"]): r for r in rows if not r["extra"]}
    picked = check_rows(rows, n)
    banners = json.loads((waves.CACHE / "weapons.json").read_text())
    items = {i["key"]: i for i in json.loads(weapons.ITEMS.read_text())["value"]}
    cards, data = [], []

    def icon(key: str | None) -> str:
        if not key or key not in items:
            return ""
        im = Image.open(weapons.ICONS / items[key]["icon"]).convert("RGBA")
        back = Image.new("RGBA", im.size, (40, 40, 40, 255))
        back.alpha_composite(im)
        uri = waves.data_uri(np.asarray(back.convert("RGB")), 64)
        return f'<img class="icon" alt="" src="{uri}">'

    def name_of(key: str | None) -> str:
        return items[key]["names"]["en"] if key in items else "unread"

    for k, (row, reasons) in enumerate(picked):
        video, tide, event, weapon = (
            row["video"],
            row["tide"],
            row["event"],
            row["weapon"],
        )
        pics = []
        if tide.get("t") is not None:
            frame = waves.frame_at(video, tide["t"])
            y0, y1, x0, x1 = TIDE_BOX
            pics.append(
                (
                    f"tide graphic, {clock(tide['t'])}",
                    waves.data_uri(frame, 640),
                    waves.data_uri(frame[y0:y1, x0:x1], 640),
                )
            )
        if event.get("t") is not None:
            frame = waves.frame_at(video, event["t"])
            y0, y1, x0, x1 = MESSAGE_BOX
            pics.append(
                (
                    f"Grizzco's first message, {clock(event['t'])}",
                    waves.data_uri(frame, 640),
                    waves.data_uri(frame[y0:y1, x0:x1], 800),
                )
            )
        hud = weapon.get("hud")
        if hud and hud.get("t"):
            pics.append(
                crew_figure(
                    video,
                    hud["t"][len(hud["t"]) // 2],
                    hud["slot"],
                    f"crew icons, the player's slot {hud['slot'] + 1} outlined",
                )
            )
            anchor = by_wave.get((row["job"], hud.get("anchor")))
            if (
                anchor
                and anchor is not row
                and "slot and banner disagree" in row.get("flags", ())
            ):
                t = anchor["weapon"]["hud"]["t"]
                pics.append(
                    crew_figure(
                        video,
                        t[len(t) // 2],
                        hud["slot"],
                        f"wave {anchor['wave']}'s crew icons, where the banner's {anchor['weapon'].get('name')} set the player's slot {hud['slot'] + 1}",
                    )
                )
        read = (banners.get(row["job"]) or {}).get(
            "3" if row["extra"] else str(row["wave"])
        ) or {}
        if read.get("t"):
            t = read["t"][len(read["t"]) // 2]
            frame = waves.frame_at(video, t)
            y0, y1, x0, x1 = (
                waves.SHOW_NOTICE if read.get("source") == "notice" else waves.SHOW_BOX
            )
            pics.append(
                (
                    f"banner, {clock(t)}",
                    waves.data_uri(frame, 640),
                    waves.data_uri(frame[y0:y1, x0:x1], x1 - x0),
                )
            )
        figs = "".join(
            f'<figure><img class="frame" loading="lazy" alt="{html.escape(cap)}" src="{uri}">'
            + (f'<img class="crop" alt="" src="{crop}">' if crop else "")
            + f"<figcaption>{html.escape(cap)}</figcaption></figure>"
            for cap, uri, crop in pics
        )

        def field(kind: str, value: str, detail: str) -> str:
            return (
                f'<div class="field"><div class="fhead"><span class="fname">{kind}</span>'
                f'<label class="wrong"><input type="checkbox" name="wrong-{kind.lower()}"> Wrong</label></div>'
                f'<div class="value">{value}</div><div class="detail">{html.escape(detail)}</div></div>'
            )

        steps = tide.get("steps") or {}
        tide_value = html.escape(
            (tide["key"] or "unread").capitalize() + (" tide" if tide["key"] else "")
        )
        tide_detail = f"confidence {tide['confidence']:.2f} · {tide['source']}" + (
            " · water line steps: " + ", ".join(f"{k} {v}" for k, v in steps.items())
            if steps
            else ""
        )
        event_value = html.escape(
            {None: "unread", "none": "No night-wave event"}.get(
                event["key"], event.get("name") or ""
            )
        )
        event_detail = f"confidence {event['confidence']:.2f} · {event['source']}" + (
            f" · score {event['score']}"
            + (
                f", next {event['second']} {event['second_score']}"
                if event.get("second")
                else ""
            )
            if event.get("score") is not None
            else ""
        )
        weapon_value = (
            icon(weapon["key"])
            + html.escape(weapon.get("name") or "unread")
            + (
                ' <span class="key">banner/notice</span>'
                if weapon.get("source") in ("banner", "notice")
                else ""
            )
        )
        weapon_detail = f"confidence {weapon['confidence']:.2f} · {weapon['source']}"
        if hud:
            agree = {True: "agrees", False: "DISAGREES", None: "unclear"}[
                hud.get("agree")
            ]
            if hud.get("down"):
                agree = "shows the player down"
            weapon_value += (
                f'<span class="vs">HUD slot {hud["slot"] + 1}:</span>'
                + icon(hud["key"])
                + html.escape(name_of(hud["key"]))
            )
            weapon_detail += f" · the HUD's slot {hud['slot'] + 1} {agree} (its best {hud['score']}, next {name_of(hud['second'])} {hud['second_score']}"
            if hud.get("banner_slot") is not None:
                weapon_detail += f"; the banner's weapon scores {hud['banner_score']} there, best in slot {hud['banner_slot'] + 1}"
            weapon_detail += ")"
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
        link = f"file://{video}#t={row['start_s']:.1f}"
        cards.append(
            f"""<section class="card" data-id="{k}">
  <div class="head"><span class="id">#{k + 1}</span><span class="tag {group}">{group}</span>
    <span class="meta">{html.escape(where)} · {row["date"]} · wave {row["wave"]}{" (extra)" if row["extra"] else ""} · {html.escape(row["stage"]["name"] or "stage unread")} · {html.escape(row["mode"]["mode"].replace("_", " "))}</span>
    <a class="video" href="{html.escape(link)}">{html.escape(Path(video).name)} at {clock(row["start_s"])}</a>
    <span class="why">{html.escape("; ".join(reasons))}</span></div>
  <div class="body"><div class="pics">{figs}</div>
    <div class="side">
      {field("Tide", tide_value, tide_detail)}
      {field("Event", event_value, event_detail)}
      {field("Weapon", weapon_value, weapon_detail)}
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
                        "end_s",
                    )
                },
                "reasons": reasons,
                "tide": tide,
                "event": event,
                "weapon": weapon,
            }
        )
        print(
            f"{k + 1}/{len(picked)} {row['job']} wave {row['wave']}: {'; '.join(reasons)}",
            flush=True,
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
<title>Waves check 2</title><style>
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
.head .video { font-size: 12.5px; color: var(--accent); }
.head .why { flex-basis: 100%; font-size: 12.5px; color: var(--bad); }
.tag { padding: 1px 8px; border-radius: 10px; font-size: 12px; border: 1px solid currentColor; }
.tag.you { color: var(--you); } .tag.azu { color: var(--azu); } .tag.others { color: var(--others); }
.body { display: grid; grid-template-columns: minmax(0, 1fr) minmax(260px, 400px); gap: 12px; align-items: start; }
@media (max-width: 900px) { .body { grid-template-columns: 1fr; } }
.pics { display: grid; grid-template-columns: repeat(auto-fit, minmax(280px, 1fr)); gap: 10px; }
figure { margin: 0; display: grid; gap: 4px; align-content: start; }
figcaption { color: var(--muted); font-size: 12px; }
.frame, .crop { width: 100%; height: auto; border-radius: 4px; display: block; }
.side { display: grid; gap: 10px; }
.field { border: 1px solid var(--line); border-radius: 6px; padding: 6px 8px; }
.field.is-wrong { border-color: var(--bad); }
.fhead { display: flex; justify-content: space-between; align-items: center; }
.fname { color: var(--muted); font-size: 12.5px; }
.value { font-size: 15px; font-weight: 600; display: flex; align-items: center; gap: 6px; flex-wrap: wrap; }
.value .key, .value .vs { color: var(--muted); font-weight: 400; font-size: 12px; }
.icon { width: 40px; height: 40px; border-radius: 4px; }
.detail { color: var(--muted); font-size: 12px; overflow-wrap: anywhere; }
.wrong { display: flex; gap: 6px; align-items: center; font-weight: 600; font-size: 13px; }
.wrong input { width: 18px; height: 18px; }
input[type=text] { font: inherit; padding: 5px 8px; border-radius: 6px; border: 1px solid var(--line);
  background: var(--bg); color: var(--fg); width: 100%; }
</style></head>
<body data-file="waves-check-2.json" data-run="waves-v2">
<header><h1>Waves check 2</h1>
<span class="note">{{N}} waves of runs/scores/waves.json whose new labels are least sure, the most doubtful first: the HUD's player slot against the banner, the tide graphic against Grizzco's first message, tide and event reads near their thresholds. Each card shows the frames the tide, the event and the weapon were read from; the link opens the wave's video at its start. Tick Wrong on any field that is wrong (unread is wrong when the frames show it), say what in the note. Your marks stay in this browser; Save writes waves-check-2.json.</span>
<span class="count" id="count"></span>
<button class="primary" id="save">Save waves-check-2.json</button></header>
<main>
{{CARDS}}
</main>
<script>
const KEY = "agentone-waves-check-" + document.body.dataset.run;
const WAVES = {{DATA}};
const FIELDS = ["tide", "event", "weapon"];
const cards = [...document.querySelectorAll(".card")];
function collect() {
  const wrongBy = { tide: 0, event: 0, weapon: 0 };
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
    `wrong: tide ${wrongBy.tide}, event ${wrongBy.event}, weapon ${wrongBy.weapon} of ${waves.length}`;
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
    parser = argparse.ArgumentParser(description="Tide, event and crew per wave.")
    sub = parser.add_subparsers(dest="step", required=True)
    read = sub.add_parser("read")
    read.add_argument("--workers", type=int, default=4)
    read.add_argument("--only", nargs="*", default=[])
    for step in ("tides", "slots", "events"):
        sub.add_parser(step).add_argument("--workers", type=int, default=4)
    check = sub.add_parser("check")
    check.add_argument("--n", type=int, default=CHECK_CARDS)
    messages = sub.add_parser("messages")
    messages.add_argument("--threshold", type=float, default=0.85)
    args = parser.parse_args()
    torch.set_num_threads(4)
    if args.step == "read":
        read_all(args.workers, args.only)
    elif args.step == "tides":
        read_tides(args.workers)
    elif args.step == "slots":
        read_slots(args.workers)
    elif args.step == "messages":
        messages_sheet(args.threshold)
    elif args.step == "events":
        read_events(args.workers)
    elif args.step == "check":
        check_page(args.n)


if __name__ == "__main__":
    main()
