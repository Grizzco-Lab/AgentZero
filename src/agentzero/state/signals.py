"""Label-free signals of Salmon Run's game state, read from the frames.

Everything here works on a frame's game picture scaled to
:data:`PICTURE` (1280 x 720, the size of a 720p recording): the HUD's
geometry below is measured there, on the 30 September 2026 sessions
(2026-09-30_19-04-57 among them) and checked on Azu's streams, whose HUD is
the same but for its language.

**The crew's icons.** The top-left corner holds the wave label, the timer,
the golden egg counter and, below them, the four crew members' icons
(:data:`ICON_X`, :data:`ICON_ROWS`, as :mod:`agentzero.corpus.eggs` reads
them for the players standing). The icons are not in a fixed order: the
recorder's own icon is whichever one it is that job (the first in most of
the player's sessions, the second or third in others, the fourth in some
of Azu's), so :func:`own_icon` tells it from the egg badges at the
player's throws.

**The golden egg badge.** While a player carries a golden egg, a small
yellow egg badge sits under their icon (:data:`BADGE_X`,
:data:`BADGE_ROWS`); it pops in, larger for a few frames, about a quarter
of a second after the egg is picked up and goes out at the throw.
:func:`badges` measures the yellow share of each badge's box: 0.5 and more
with the badge, 0 without.

**The deliver prompt.** Standing at the basket with an egg, the game
shows a pill at the bottom of the screen, the A button and "deliver" in
the game's language (交付, 納品する); :func:`prompt_score` matches the
button's part of it (:data:`PROMPT_BOX`, a template learned from the
player's deliveries, :data:`PROMPT_TEMPLATE`), which is the same in every
language. An egg thrown from a distance never shows it.

**Ink.** Salmonid ink is teal in every job (hue :data:`ENEMY_HUE`, the
player's 19-04-57 at 155 degrees, Azu's streams at 185), the team's ink
one colour per job (red, pink, yellow, ...): :func:`team_hue` reads it
from the standing icons' background, which is drawn in the team's ink.
:func:`ink_map` then marks each 14 x 14 patch of a 448 x 252 frame with
its share of team ink and of enemy ink (saturated pixels of either hue;
water and fog of a teal hue count as enemy ink where they are saturated
enough, which is rare, and the characters and the HUD count as team ink
where they wear its colour). It is a learning target, not a measurement:
the encoder sees the context the colour alone lacks.
"""

import json
from pathlib import Path

import numpy as np
from PIL import Image

from agentzero.corpus.eggs import ICON_CENTERS, ICON_HALF_W, ICON_ROWS, icon_state

PICTURE = (720, 1280)
"""Height and width of the picture space the HUD geometry is measured in."""

HUD_CORNER = (180, 400)
"""Height and width of the top-left corner holding the HUD (the clip
:mod:`agentzero.corpus.eggs` gives the HUD reader: 0.25 x 0.3125 of the
picture)."""

ICON_X = ICON_CENTERS
"""The four icons' centres, left to right (the egg reader's)."""

BADGE_X = (58, 106, 154, 202)
"""The golden egg badges' centres under the icons."""

BADGE_ROWS = (150, 174)
"""Rows holding a badge (its pop-in animation included)."""

BADGE_HALF_W = 10

BADGE_HUE = (58.0, 16.0)
"""The badge's yellow: hue in degrees and the tolerance."""

BADGE_ON = 0.3
"""Yellow share of a badge's box from which the badge counts as shown."""

PROMPT_BOX = (555, 580, 603, 622)
"""``x0, y0, x1, y1`` of the A button of the deliver prompt."""

PROMPT_TEMPLATE = Path(__file__).with_name("prompt.json")
"""The A button of the deliver prompt as a gray template: the mean of the
button's box over 48 of the player's deliveries in 2026-09-30_19-04-57
(the frames 4 before each throw where the prompt showed). ``values`` are
its rows of uint8, ``box`` its :data:`PROMPT_BOX`."""

PROMPT_ON = 0.7
"""Correlation with the template from which the prompt counts as shown:
above it 83% of the player's frames carry the own egg badge too (the base
rate is 23%), between 0.6 and 0.7 only 34%; random frames of a session
reach 0.3 at the 90th percentile."""

ENEMY_HUE = (140.0, 200.0)
"""Salmonid ink's hue range in degrees."""

TEAM_HUE_TOLERANCE = 20.0
"""Degrees either side of the team's hue that count as the team's ink."""

INK_SAT = 0.5
"""Least saturation of an ink pixel (the sea and the stages are duller)."""

INK_VAL = (0.15, 0.97)
"""Value range of an ink pixel."""

FRAME = (252, 448)
"""Height and width of a store frame (:mod:`agentzero.state.store`)."""

PATCH = 14
"""Side of the encoder's patches: :data:`FRAME` is 18 x 32 of them."""

GRID = (FRAME[0] // PATCH, FRAME[1] // PATCH)
"""Rows and columns of the ink map."""


def picture(frame: np.ndarray, region: dict | None = None) -> np.ndarray:
    """A frame's game picture (``region``: ``x``, ``y``, ``w``, ``h`` in the
    frame's pixels, the whole frame by default) at :data:`PICTURE`, RGB
    uint8 ``[720, 1280, 3]``."""
    if region is not None:
        x, y, w, h = region["x"], region["y"], region["w"], region["h"]
        frame = frame[y : y + h, x : x + w]
    if frame.shape[:2] != PICTURE:
        frame = np.asarray(
            Image.fromarray(frame).resize((PICTURE[1], PICTURE[0]), Image.BILINEAR)
        )
    return frame


def small(frame: np.ndarray, region: dict | None = None) -> np.ndarray:
    """A frame's game picture at :data:`FRAME`, the store's size (a box
    filter: the frames are larger)."""
    if region is not None:
        x, y, w, h = region["x"], region["y"], region["w"], region["h"]
        frame = frame[y : y + h, x : x + w]
    if frame.shape[:2] == FRAME:
        return frame
    return np.asarray(Image.fromarray(frame).resize((FRAME[1], FRAME[0]), Image.BOX))


def hsv(rgb: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Hue in degrees, saturation and value in 0..1 of an RGB uint8 array."""
    a = np.asarray(Image.fromarray(rgb).convert("HSV")).astype(np.float32)
    return a[..., 0] * (360 / 255), a[..., 1] / 255, a[..., 2] / 255


def circular_median(hues: np.ndarray) -> float:
    """The median of hues in degrees, taken on the circle (reds either side
    of 0 average to a red, not to cyan)."""
    radians = np.deg2rad(hues)
    centre = np.rad2deg(np.arctan2(np.sin(radians).mean(), np.cos(radians).mean()))
    offsets = (hues - centre + 180) % 360 - 180
    return float((centre + np.median(offsets)) % 360)


def hue_distance(hue: np.ndarray, reference: float) -> np.ndarray:
    """Degrees between hues, the short way round."""
    return np.abs((hue - reference + 180) % 360 - 180)


def icon_cores(pic: np.ndarray) -> list[np.ndarray]:
    """The four icons' cores (RGB), left to right."""
    top, bottom = ICON_ROWS
    return [pic[top:bottom, x - ICON_HALF_W : x + ICON_HALF_W] for x in ICON_X]


def icon_states(pic: np.ndarray) -> list[int | None]:
    """Each icon's state: 1 standing, 0 down, None not read
    (:func:`agentzero.corpus.eggs.icon_state`)."""
    return [icon_state(core) for core in icon_cores(pic)]


def team_hue(pic: np.ndarray) -> float:
    """The team's ink hue in degrees from the standing icons' background,
    NaN when no icon shows it (the HUD hidden, every player down)."""
    hues = []
    for core in icon_cores(pic):
        if icon_state(core) != 1:
            continue
        h, s, v = hsv(core)
        ink = (s > INK_SAT) & (v > 0.3)
        if ink.sum() >= 20:
            hues.append(h[ink])
    if not hues:
        return float("nan")
    return circular_median(np.concatenate(hues))


def badges(pic: np.ndarray) -> np.ndarray:
    """float ``[4]``: the yellow share of each icon's badge box."""
    top, bottom = BADGE_ROWS
    hue, tolerance = BADGE_HUE
    out = []
    for x in BADGE_X:
        h, s, v = hsv(pic[top:bottom, x - BADGE_HALF_W : x + BADGE_HALF_W])
        yellow = (np.abs(h - hue) < tolerance) & (s > 0.45) & (v > 0.55)
        out.append(float(yellow.mean()))
    return np.array(out, np.float32)


def load_prompt_template(path: Path = PROMPT_TEMPLATE) -> np.ndarray:
    """The deliver prompt's template as float ``[rows, cols]``."""
    return np.array(json.loads(Path(path).read_text())["values"], np.float32)


def prompt_region(pic: np.ndarray) -> np.ndarray:
    """The gray of :data:`PROMPT_BOX`."""
    x0, y0, x1, y1 = PROMPT_BOX
    return pic[y0:y1, x0:x1].astype(np.float32).mean(2)


def ncc(a: np.ndarray, b: np.ndarray) -> float:
    """Normalised cross-correlation of two arrays of one shape."""
    a = a - a.mean()
    b = b - b.mean()
    return float((a * b).sum() / (np.sqrt((a * a).sum() * (b * b).sum()) + 1e-6))


def prompt_score(pic: np.ndarray, template: np.ndarray) -> float:
    """How much the deliver prompt's button shows: its correlation with the
    template, 1 when it is there, around 0 without it."""
    return ncc(prompt_region(pic), template)


def ink_map(frame: np.ndarray, team: float) -> np.ndarray:
    """uint8 ``[rows, cols, 2]``: per patch of a :data:`FRAME`-sized frame,
    the share of the team's ink (hue within :data:`TEAM_HUE_TOLERANCE` of
    ``team``) and of enemy ink (:data:`ENEMY_HUE`), each scaled to 0..255;
    the team's share is 0 everywhere when ``team`` is NaN."""
    h, s, v = hsv(frame)
    ink = (s > INK_SAT) & (v > INK_VAL[0]) & (v < INK_VAL[1])
    enemy = ink & (h >= ENEMY_HUE[0]) & (h <= ENEMY_HUE[1])
    if np.isnan(team):
        own = np.zeros_like(enemy)
    else:
        own = ink & (hue_distance(h, team) <= TEAM_HUE_TOLERANCE) & ~enemy
    rows, cols = GRID
    stack = np.stack([own, enemy], -1).astype(np.float32)
    cells = stack[: rows * PATCH, : cols * PATCH].reshape(rows, PATCH, cols, PATCH, 2)
    return np.round(cells.mean((1, 3)) * 255).astype(np.uint8)


def hud_corner(pic: np.ndarray) -> np.ndarray:
    """The top-left corner the HUD reader reads (:data:`HUD_CORNER`)."""
    return pic[: HUD_CORNER[0], : HUD_CORNER[1]]


def own_icon(
    badge: np.ndarray, throws: np.ndarray, before: int = 1, after: int = 3
) -> tuple[int | None, np.ndarray]:
    """Which icon is the recorder's: the one whose badge is on ``before``
    samples before the player's throws and off ``after`` samples later
    most often. Returns the index (None when no icon drops at a third of
    the throws, or there are fewer than 5) and the drop rate per icon.

    Args:
        badge: float ``[N, 4]``, :func:`badges` per sample.
        throws: sample indices of the player's throws (the first A press
            of each burst, where the throw's effect shows).
    """
    throws = np.asarray(throws, int)
    throws = throws[(throws - before >= 0) & (throws + after < len(badge))]
    if len(throws) < 5:
        return None, np.zeros(4, np.float32)
    on = badge > BADGE_ON
    drop = (on[throws - before] & ~on[throws + after]).mean(0).astype(np.float32)
    if drop.max() < 1 / 3:
        return None, drop
    return int(np.argmax(drop)), drop


def throws_of(pressed: np.ndarray, gap: int = 15) -> np.ndarray:
    """Frames where a throw starts: the first press of each burst of A
    (presses within ``gap`` frames of the one before are mashing, which
    throws once)."""
    pressed = np.asarray(pressed, bool)
    onsets = np.flatnonzero(pressed & ~np.concatenate([[False], pressed[:-1]]))
    keep = np.concatenate([[True], np.diff(onsets) > gap]) if len(onsets) else []
    return onsets[keep] if len(onsets) else onsets
