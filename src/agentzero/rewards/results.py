"""The job's results screen: every player's golden eggs, rescues and times
rescued, the truth the reward labels are checked against.

After a job the lobby shows four orange cards on the right, one per
player in the order of the crew's icons on the HUD (the helicopter's
order), for about a second before the pay screen. Each card holds two
rows: the golden eggs delivered with the assists in angle brackets and
the rescues (a squid shooting a life ring), then the power eggs and the
times rescued (a life ring with a flag). A green arrow points at the
recorder's own card. The in-game screen shows no Boss Salmonids defeated
per player (SplatNet has them, the video does not).

**Finding it** (:func:`find_screen`): the video from :data:`WINDOW`
around the job's end, decoded at :data:`SCAN_FPS` and 640 x 360 (on the
GPU's decoder when ffmpeg has CUDA), each frame scored by its orange
cards (:func:`card_bands`: rows of the card colour in the right quarter,
three bands per card). The middle of the longest run of card frames is
grabbed at 1280 x 720.

**Reading it** (:func:`read_cards`): the cards' tops from their orange
bands; in each number's dark panel (:data:`PANELS`) the tall white glyphs
(the "x" before a number and the assists' small digits are shorter),
each matched against the digit templates (:data:`DIGITS`); the own card
is the one with the most green arrow pixels to its left
(:func:`own_card`). Tesseract misread this font (7 as 1, 5 or 9 dropped:
golden eggs wrong on 6 of 20 cards); the templates read all 155 digits of
the eight screens they come from, each screen left out of its own
templates. The assists are not read.

Output per job (:func:`read_job`), ``<results>/<video id>/job-NN.json``::

    {"t": 444.25, "screens": 4, "own": 3, "own_scores": [0, 0, 115, 237],
     "cards": [{"top": 150, "left": 800, "right": 1167, "golden": 36,
     "golden_match": 0.93, "rescues": 0, "rescues_match": 0.95,
     "power": 658, "power_match": 0.9, "rescued": 3, ...}, ...]}

``t`` the frame read (video seconds), ``screens`` the scan's frames that
showed the cards, ``own`` the arrow's card (None when no card stands
out), ``*_match`` each number's weakest glyph match.

and the frame's right part (from :data:`SAVED_X`) as ``job-NN.png`` beside
it, for the review page and to read again (:func:`read_saved`).
"""

import io
import json
import subprocess
from pathlib import Path

import numpy as np
from PIL import Image

from agentzero.corpus.store import write_atomic

WINDOW = (-5.0, 55.0)
"""Seconds before and after a corpus job's end searched for the cards
(they showed 17.8 s after it on 1_vU1a0dwgI job 0: the clear's banner,
Grizzco's words, the flight back and the lobby come first)."""

SCAN_FPS = 4
SCAN_SIZE = (640, 360)

PICTURE = (1280, 720)

CARD_X = (960, 1180)
"""Columns of the cards' number rows at 720p."""

ORANGE_HUE = (8.0, 35.0)
ORANGE_SAT = 0.7
ORANGE_VAL = 0.75

BAND_ON = 0.3
"""Share of a row's pixels in :data:`CARD_X` that are the card colour for
the row to count as part of a band."""

PANELS = {
    "golden": (0, (-215, -100)),
    "rescues": (0, (-40, -3)),
    "power": (1, (-215, -100)),
    "rescued": (1, (-40, -3)),
}
"""Each number's row (0 the upper, 1 the lower) and the columns of its dark
panel relative to the card's right edge at 720p; the number is the panel's
tall white glyphs (:func:`digits_box`), so the "x" before it and the
assists' small digits in angle brackets are left out."""

ROWS = ((3, 30), (30, 57))
"""Pixel rows of a card's two number rows below its top band's first row."""

DIGITS = Path(__file__).with_name("digits.json")
"""The digit templates: each digit's mean glyph (white mask, :data:`GLYPH`)
over 248 glyphs of eight results screens read by eye (Azu's, Gungee's,
Landy's, Shorio's, miyumiyu's; digits 0 to 9), which classify every one of
them right when each screen's own glyphs are left out of its templates
(with :data:`ONE_ASPECT`)."""

ONE_ASPECT = 0.4
"""A glyph narrower than this share of its height is a 1 (the 1s measure
0.24 to 0.31, every other digit 0.47 to 0.62); the others are told by
their templates alone (a narrow 1 padded to the templates' aspect matched
the 7's template as well as its own on a blurrier stream)."""

GLYPH = (24, 16)
"""Height and width of a glyph as the templates hold it."""

DIGIT_HEIGHT = 14
"""Least height of a digit's glyph at 720p (the "x" and the assists' digits
are 8 to 12 rows tall)."""

ARROW_BOX = (-90, 10)
"""Columns of the green arrow relative to the card's left edge."""

SAVED_X = 600
"""The saved picture is the frame's columns from here on (the cards and the
arrows), so that it can be read again (:func:`read_saved`)."""

ARROW_AREA = 350
"""Least pixels of the arrow's blob (572 to 952 on the eight screens
checked, the floor marks' at most 146)."""


def has_cuda() -> bool:
    """Whether ffmpeg lists CUDA among its hardware decoders."""
    try:
        out = subprocess.run(
            ["ffmpeg", "-hide_banner", "-hwaccels"],
            capture_output=True,
            text=True,
            check=False,
        ).stdout
    except OSError:
        return False
    return "cuda" in out.split()


def decode(
    video: Path,
    start_s: float,
    duration_s: float,
    fps: float | None,
    size: tuple[int, int],
    cuda: bool = False,
) -> np.ndarray:
    """RGB frames ``[N, H, W, 3]`` of ``video`` from ``start_s`` for
    ``duration_s`` (``fps`` None: one frame), scaled to ``size``."""
    width, height = size
    filters = [f"scale={width}:{height}"]
    if fps:
        filters.insert(0, f"fps={fps}")
    cmd = ["ffmpeg", "-v", "error", "-nostdin", "-threads", "4"]
    if cuda:
        cmd += ["-hwaccel", "cuda"]
    cmd += ["-ss", f"{max(0.0, start_s):.3f}", "-i", str(video)]
    if fps:
        cmd += ["-t", f"{duration_s:.3f}"]
    else:
        cmd += ["-frames:v", "1"]
    cmd += ["-vf", ",".join(filters), "-f", "rawvideo", "-pix_fmt", "rgb24", "pipe:1"]
    raw = subprocess.run(cmd, capture_output=True, check=False).stdout
    frame = width * height * 3
    count = len(raw) // frame
    return np.frombuffer(raw[: count * frame], np.uint8).reshape(
        count, height, width, 3
    )


def hsv(rgb: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Hue in degrees, saturation and value in 0..1."""
    a = np.asarray(Image.fromarray(rgb).convert("HSV")).astype(np.float32)
    return a[..., 0] * (360 / 255), a[..., 1] / 255, a[..., 2] / 255


def orange(rgb: np.ndarray) -> np.ndarray:
    """bool: the cards' orange."""
    h, s, v = hsv(rgb)
    return (
        (h > ORANGE_HUE[0]) & (h < ORANGE_HUE[1]) & (s > ORANGE_SAT) & (v > ORANGE_VAL)
    )


def runs(flags: np.ndarray) -> list[tuple[int, int]]:
    """``(start, stop)`` of each run of True."""
    padded = np.concatenate([[False], flags, [False]]).astype(np.int8)
    edges = np.flatnonzero(np.diff(padded))
    return list(zip(edges[::2].tolist(), edges[1::2].tolist()))


def card_bands(rgb: np.ndarray, x0: int, x1: int) -> list[tuple[int, int]]:
    """The orange bands (row runs) between columns ``x0`` and ``x1``."""
    rows = orange(rgb[:, x0:x1]).mean(1)
    return runs(rows > BAND_ON)


def card_tops(bands: list[tuple[int, int]], scale: float = 1.0) -> list[int]:
    """Card tops: a band followed by one about 28 and one about 55 rows
    lower (at 720p; ``scale`` for smaller frames)."""
    starts = [a for a, _ in bands]
    tops = []
    for a in starts:
        mid = [b for b in starts if 22 * scale <= b - a <= 34 * scale]
        low = [b for b in starts if 48 * scale <= b - a <= 62 * scale]
        if mid and low and (not tops or a - tops[-1] > 70 * scale):
            tops.append(a)
    return tops


def find_screen(video: Path, end_s: float, cuda: bool = False) -> list[float]:
    """Times (in the video) of frames showing the four cards near
    ``end_s``."""
    start = end_s + WINDOW[0]
    frames = decode(video, start, WINDOW[1] - WINDOW[0], SCAN_FPS, SCAN_SIZE, cuda)
    scale = SCAN_SIZE[1] / PICTURE[1]
    x0, x1 = (int(c * scale) for c in CARD_X)
    times = []
    for k, frame in enumerate(frames):
        if len(card_tops(card_bands(frame, x0, x1), scale)) >= 3:
            times.append(max(0.0, start) + k / SCAN_FPS)
    return times


def best_time(times: list[float]) -> float | None:
    """The middle of the longest run of card frames."""
    if not times:
        return None
    groups: list[list[float]] = [[times[0]]]
    for t in times[1:]:
        if t - groups[-1][-1] <= 1.5 / SCAN_FPS:
            groups[-1].append(t)
        else:
            groups.append([t])
    longest = max(groups, key=len)
    return longest[len(longest) // 2]


def png(image: Image.Image) -> bytes:
    out = io.BytesIO()
    image.save(out, "PNG")
    return out.getvalue()


def card_edges(pic: np.ndarray, top: int) -> tuple[int, int]:
    """The card's left and right edge: the run of orange columns of its top
    band that holds the number rows' columns."""
    cols = orange(pic[top : top + 4]).mean(0) > 0.5
    inside = (CARD_X[0] + CARD_X[1]) // 2
    for a, b in runs(cols):
        if a <= inside < b:
            return int(a), int(b - 1)
    return 0, 0


def load_digits(path: Path = DIGITS) -> np.ndarray:
    """The digit templates ``[10, H, W]`` (:data:`DIGITS`)."""
    return np.array(json.loads(Path(path).read_text())["templates"], np.float32)


def glyph_vector(mask: np.ndarray) -> np.ndarray:
    """A glyph's mask padded to the templates' aspect, resized to their size
    and normalised (zero mean, unit norm)."""
    height, width = GLYPH
    h, w = mask.shape
    wide = round(h * width / height)
    if w < wide:
        pad = wide - w
        mask = np.pad(mask, ((0, 0), (pad // 2, pad - pad // 2)))
    image = Image.fromarray((mask * 255).astype(np.uint8)).resize(
        (width, height), Image.BILINEAR
    )
    a = np.asarray(image).astype(np.float32) / 255
    a = a - a.mean()
    return a / (np.linalg.norm(a) + 1e-6)


def glyphs(panel: np.ndarray) -> list[tuple[int, np.ndarray]]:
    """The panel's tall white glyphs, left to right, as ``(x, mask)``; only
    the first group (a gap of more than 8 columns ends a number)."""
    from scipy import ndimage

    _, s, v = hsv(panel)
    labels, _ = ndimage.label((v > 0.75) & (s < 0.35))
    found = []
    for i, sl in enumerate(ndimage.find_objects(labels)):
        if sl is None:
            continue
        ys, xs = sl
        if ys.stop - ys.start >= DIGIT_HEIGHT and xs.stop - xs.start <= 20:
            found.append((xs.start, xs.stop, (labels[sl] == i + 1).astype(np.float32)))
    found.sort(key=lambda g: g[0])
    group = found[:1]
    for g in found[1:]:
        if g[0] - group[-1][1] > 8:
            break
        group.append(g)
    return [(x0, mask) for x0, _, mask in group]


def read_number(panel: np.ndarray, templates: np.ndarray) -> tuple[int | None, float]:
    """A panel's number and its weakest glyph's match (normalised
    correlation with the best template); None and 0 without glyphs."""
    found = glyphs(panel)
    if not found:
        return None, 0.0
    digits, weakest = [], 1.0
    for _, mask in found:
        if mask.shape[1] < ONE_ASPECT * mask.shape[0]:
            digits.append("1")
            continue
        scores = (templates * glyph_vector(mask)).sum((1, 2))
        scores[1] = -1.0
        best = int(np.argmax(scores))
        digits.append(str(best))
        weakest = min(weakest, float(scores[best]))
    return int("".join(digits)), round(weakest, 3)


def read_cards(pic: np.ndarray) -> list[dict]:
    """Every card's numbers on a 720p frame of the screen."""
    templates = load_digits()
    tops = card_tops(card_bands(pic, *CARD_X))
    cards = []
    for top in tops:
        left, right = card_edges(pic, top)
        card = {"top": int(top), "left": left, "right": right}
        for name, (row, (a, b)) in PANELS.items():
            y0, y1 = ROWS[row]
            panel = pic[top + y0 : top + y1, right + a : right + b]
            card[name], card[f"{name}_match"] = read_number(panel, templates)
        cards.append(card)
    return cards


def own_card(pic: np.ndarray, cards: list[dict]) -> tuple[int | None, list[int]]:
    """The card the green arrow points at: the largest blob of green left of
    each card (:data:`ARROW_BOX`), the own card's at least
    :data:`ARROW_AREA` pixels and twice any other card's (the lobby's
    green floor marks give at most about 150). Returns the index (None
    when no card stands out) and the blob sizes."""
    from scipy import ndimage

    h, s, v = hsv(pic)
    green = (h > 70) & (h < 150) & (s > 0.5) & (v > 0.5)
    sizes = []
    for card in cards:
        x0 = max(0, card["left"] + ARROW_BOX[0])
        x1 = max(0, card["left"] + ARROW_BOX[1])
        y0, y1 = max(0, card["top"] - 20), card["top"] + 75
        labels, count = ndimage.label(green[y0:y1, x0:x1])
        sizes.append(int(np.bincount(labels.ravel())[1:].max()) if count else 0)
    if not sizes:
        return None, sizes
    order = np.argsort(sizes)[::-1]
    best = int(order[0])
    second = sizes[int(order[1])] if len(sizes) > 1 else 0
    if sizes[best] >= ARROW_AREA and sizes[best] >= 2 * second:
        return best, sizes
    return None, sizes


def read_saved(path: Path) -> tuple[list[dict], int | None, list[int]]:
    """The cards, the own card and the arrow blobs of a saved picture."""
    part = np.asarray(Image.open(path).convert("RGB"))
    pic = np.zeros((PICTURE[1], PICTURE[0], 3), np.uint8)
    pic[:, SAVED_X:] = part
    cards = read_cards(pic)
    own, sizes = own_card(pic, cards)
    return cards, own, sizes


def read_job(
    video: Path, end_s: float, out: Path | None = None, cuda: bool = False
) -> dict:
    """Find and read a job's results screen (see the module); ``out`` the
    JSON path (the cards' crop goes beside it as PNG)."""
    times = find_screen(video, end_s, cuda)
    t = best_time(times)
    record: dict = {"t": t, "screens": len(times), "cards": [], "own": None}
    if t is not None:
        pic = decode(video, t, 0, None, PICTURE, cuda)
        if len(pic):
            pic = pic[0]
            cards = read_cards(pic)
            own, scores = own_card(pic, cards)
            record.update({"cards": cards, "own": own, "own_scores": scores})
            if out is not None:
                out.parent.mkdir(parents=True, exist_ok=True)
                crop = Image.fromarray(pic[:, SAVED_X:])
                write_atomic(out.with_suffix(".png"), png(crop))
    if out is not None:
        out.parent.mkdir(parents=True, exist_ok=True)
        write_atomic(out, (json.dumps(record) + "\n").encode())
    return record
