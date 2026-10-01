"""How controller actions become classification targets, and back.

The IDM predicts, for every frame, three groups of outputs:

- **buttons**: 22 independent probabilities (multi-label, one per
  :data:`~agentzero.data.controller.BUTTON_NAMES`), pressed when above
  :data:`BUTTON_THRESHOLD` or the button's threshold tuned after training;
- **sticks**: each of the four raw 12-bit axes (lx, ly, rx, ry) as one of
  :data:`STICK_BINS` classes;
- **gyro**: each of the three axes (degrees per frame, x, y, z) as one of
  :data:`GYRO_BINS` classes; the game ignores roll (x), so only pitch and
  yaw are trained (:data:`TRAINED_GYRO`) and roll decodes to the
  controller's rest reading;
- **turn**: the camera's turn per frame (x, y, pixels at 640 x 360; see
  :mod:`agentzero.idm.turn`) as one of :data:`TURN_BINS` classes each: the
  effect that gyro yaw and the right stick share.

Continuous values become classes with mu-law bins (:class:`MuLawBins`): the
value is scaled to ``[-1, 1]`` around a centre, compressed with
``sign(x) * log(1 + mu |x|) / log(1 + mu)`` and cut into equal steps there, so
the bins are narrow near the centre and wide at the extremes, where values
are rare and precision matters less. A larger ``mu`` means finer central
bins. Classes rather than regression let the model say "either left or
right" instead of averaging the two into "centre".
"""

from dataclasses import dataclass

import numpy as np
import torch

from agentzero.data.controller import BUTTON_NAMES, STICK_NAMES

BUTTON_THRESHOLD = 0.5
"""Probability above which a button counts as pressed, unless a threshold
was tuned for it (a model's ``button_thresholds``)."""

STICK_CENTER = 2100.0
"""Raw value the sticks' bins are centred on. The 12-bit range is 0..4095
with a nominal centre of 2048, but the recorded Pro Controller rests a little
higher on every axis (medians of the right stick: x 2076, y 2147)."""

STICK_RANGE = 1700.0
"""Distance from :data:`STICK_CENTER` to the outer bins' centres: sticks
pushed all the way read about 400 to 3700."""

STICK_BINS = 11
"""Classes per stick axis; odd, so one bin sits on the centre."""

STICK_MU = 1.0
"""Mu-law strength for sticks. With 11 bins, 1 puts the edges ±122, ±393,
±704, ±1062 and ±1472 raw units from the centre: the central bin holds a
resting stick, and the bins widen gently towards full deflection."""

GYRO_MAX_DEG = 3.0
"""Largest gyro rotation per frame that gets its own bins (larger values fall
into the outer bins): the 99.5th percentile of ``|gyro|`` over the recorded
sessions is 1.7, 2.3 and 2.8 degrees per frame on x, y and z."""

GYRO_BINS = 21
"""Classes per gyro axis; odd, so one bin sits on zero."""

GYRO_MU = 20.0
"""Mu-law strength for the gyro. With 21 bins over ±3 degrees, the central bin
is ±0.025 degrees and the next edges are 0.09, 0.17, 0.29, 0.44, 0.65 ...
degrees per frame, following where the values are dense (half the frames
turn less than 0.2 degrees)."""


@dataclass(frozen=True)
class MuLawBins:
    """Mu-law bins over ``center ± scale``.

    Bin ``k`` of ``n`` has its centre at ``-1 + 2 k / (n - 1)`` in compressed
    space, so the first and last bins are centred on the range's ends and,
    with an odd ``n``, the middle bin on ``center``.
    """

    n: int
    """Number of bins."""
    center: float
    """Value mapped to compressed 0."""
    scale: float
    """Distance from the centre to the range's ends."""
    mu: float
    """Compression strength; larger means finer bins near the centre."""

    def compress(self, value: np.ndarray | torch.Tensor):
        """Map values to ``[-1, 1]`` in compressed space (clipped)."""
        lib = torch if isinstance(value, torch.Tensor) else np
        x = lib.clip((value - self.center) / self.scale, -1.0, 1.0)
        return lib.sign(x) * lib.log1p(self.mu * lib.abs(x)) / np.log1p(self.mu)

    def expand(self, y: np.ndarray | torch.Tensor):
        """Inverse of :meth:`compress`."""
        lib = torch if isinstance(y, torch.Tensor) else np
        x = lib.sign(y) * lib.expm1(lib.abs(y) * np.log1p(self.mu)) / self.mu
        return self.center + self.scale * x

    def encode(self, value: np.ndarray | torch.Tensor):
        """The bin index of each value (nearest centre in compressed space)."""
        position = (self.compress(value) + 1.0) * (self.n - 1) / 2
        if isinstance(position, torch.Tensor):
            return position.round().long()
        return np.rint(position).astype(np.int64)

    def centers(self) -> np.ndarray:
        """float32 ``[n]``: the value at the centre of each bin."""
        return self.expand(np.linspace(-1.0, 1.0, self.n)).astype(np.float32)

    def edges(self) -> np.ndarray:
        """float32 ``[n - 1]``: values where one bin ends and the next starts."""
        steps = np.linspace(-1.0, 1.0, self.n)
        return self.expand((steps[:-1] + steps[1:]) / 2).astype(np.float32)


STICK = MuLawBins(STICK_BINS, STICK_CENTER, STICK_RANGE, STICK_MU)
"""Bins shared by all four stick axes."""

STICK_REST_BINS = (5, 4)
"""The left stick's rest as bins (lx, ly): the player's Pro Controller rests
its left stick at about (2070, 1885) raw, in lx's centre bin and in the bin
below ly's (1707 to 1978), in their sessions and in the IDM's labels of the
corpus alike (21 to 27% of the frames, the most frequent pair; the next
pairs are full pushes); so a policy rests the stick there, at
:func:`stick_rest`."""

STICK_DIRECTIONS = 16
"""Directions of the joint left stick's classes (:func:`stick_class`), 22.5
degrees apart, the first to the right."""

STICK_FULL_FROM = 1000.0
"""Raw distance from :func:`stick_rest` from which a push counts as full in
the joint left stick's classes: the IDM's labels of the corpus push less
only at 0.1% of their pushed frames (their pairs of bins lie at 1260 to 1969
from rest, or under 900), and the player's pushes mostly read 1300 to 1650."""

STICK_LENGTHS = (650.0, 1500.0)
"""The raw distance from rest a joint class's push decodes to, partial and
full: about the middle of the partial pushes (250 to 1000) and the player's
full pushes (the corpus's pairs read 1534 at the median)."""

STICK_CLASSES = 1 + 2 * STICK_DIRECTIONS
"""Classes of the joint left stick: rest, then a partial and a full push in
each direction (:func:`stick_class`)."""


def stick_rest() -> np.ndarray:
    """float ``[2]``: the left stick at rest, raw (lx, ly): the centres of
    :data:`STICK_REST_BINS` (2100, 1847.2), what decoding sends while the
    policy rests it."""
    return STICK.centers()[list(STICK_REST_BINS)].astype(np.float64)


def stick_class(sticks):
    """The joint left stick's class of raw sticks ``[..., >= 2]`` (lx, ly
    first), long or int64 ``[...]``: 0 (rest) in the pair
    :data:`STICK_REST_BINS`, else ``1 + 16 * full + direction``, the
    direction (of :data:`STICK_DIRECTIONS`) the push points to from
    :func:`stick_rest` and ``full`` 1 from :data:`STICK_FULL_FROM` on."""
    lib = torch if isinstance(sticks, torch.Tensor) else np
    rest = stick_rest()
    bins = STICK.encode(sticks[..., :2])
    resting = (bins[..., 0] == STICK_REST_BINS[0]) & (
        bins[..., 1] == STICK_REST_BINS[1]
    )
    x = sticks[..., 0] - rest[0]
    y = sticks[..., 1] - rest[1]
    step = 2 * np.pi / STICK_DIRECTIONS
    if lib is torch:
        direction = torch.round(torch.atan2(y, x) / step).long() % STICK_DIRECTIONS
        full = (torch.hypot(x, y) >= STICK_FULL_FROM).long()
    else:
        direction = np.rint(np.arctan2(y, x) / step).astype(np.int64) % STICK_DIRECTIONS
        full = (np.hypot(x, y) >= STICK_FULL_FROM).astype(np.int64)
    pushed = 1 + STICK_DIRECTIONS * full + direction
    return lib.where(resting, lib.zeros_like(pushed), pushed)


def stick_class_vectors() -> np.ndarray:
    """float ``[STICK_CLASSES, 2]``: each joint class's push from rest, raw
    (rest none; a push :data:`STICK_LENGTHS` long along its direction)."""
    k = np.arange(STICK_DIRECTIONS) * 2 * np.pi / STICK_DIRECTIONS
    unit = np.stack([np.cos(k), np.sin(k)], 1)
    return np.concatenate([np.zeros((1, 2)), *(unit * r for r in STICK_LENGTHS)])


def stick_class_grid() -> np.ndarray:
    """float ``[STICK_CLASSES, STICK_BINS, STICK_BINS]``: which pair of lx's
    and ly's bins each joint class decodes into (one 1 each; rest into
    :data:`STICK_REST_BINS`), to read a joint head's probabilities as a
    head per axis's (their product's shape, and marginals)."""
    raw = stick_rest() + stick_class_vectors()
    bins = STICK.encode(np.clip(raw, 0, 4095))
    grid = np.zeros((STICK_CLASSES, STICK_BINS, STICK_BINS))
    grid[np.arange(STICK_CLASSES), bins[:, 0], bins[:, 1]] = 1.0
    return grid


GYRO = MuLawBins(GYRO_BINS, 0.0, GYRO_MAX_DEG, GYRO_MU)
"""Bins shared by all three gyro axes."""

GYRO_NAMES: tuple[str, ...] = ("gx", "gy", "gz")
"""Names of the gyro axes, as used for heads and metrics: roll, pitch and
yaw in the game (gy turns the view up and down, gz sideways)."""

TRAINED_GYRO = (1, 2)
"""Gyro axes in the loss and the metrics: pitch and yaw. Splatoon 3 ignores
the controller's roll (gx), since the gyro only moves the crosshair in 2D;
nothing on screen shows it."""

TURN_MAX_PX = 30.0
"""Largest camera turn per frame, in pixels at 640 x 360, that gets its own
bins: the 99.5th percentile of the sideways turn on the training split
(the vertical one stays under 13)."""

TURN_BINS = 21
"""Classes per turn axis; odd, so one bin sits on zero."""

TURN = MuLawBins(TURN_BINS, 0.0, TURN_MAX_PX, GYRO_MU)
"""Bins of both turn axes: a yaw of 1 degree per frame turns the camera by
about 8 pixels, so these are the gyro's bins (same ``mu``) stretched by 10;
the central bin is ±0.25 pixels."""

TURN_NAMES: tuple[str, ...] = ("turn_x", "turn_y")
"""Names of the turn axes, as used for heads and metrics."""

GYRO_STILL_DEG = 0.3
"""Frames turning less than this on every axis (degrees per frame) count as
"held still" when measuring a controller's gyro bias."""

CAMERA_RESET_BUTTON = BUTTON_NAMES.index("y")
"""Y turns the camera to face forward, whatever the gyro and stick do."""

CAMERA_RESET_FRAMES = 5
"""Frames after Y is released during which the camera still ignores the
gyro and the right stick. On the 15 job sessions, while Y is held and for
the next 5 frames (about 2% of the frames), the picture's measured shift is
0 times what the turn fit predicts (median), against about 1 elsewhere; so
the turn of those frames is not what the screen shows."""


def camera_reset(buttons: np.ndarray, frames: int = CAMERA_RESET_FRAMES) -> np.ndarray:
    """bool ``[F]``: frames where Y is pressed or was released at most
    ``frames`` frames before, given bool ``[F, 22]`` buttons."""
    pressed = buttons[:, CAMERA_RESET_BUTTON]
    reset = pressed.copy()
    for shift in range(1, frames + 1):
        reset[shift:] |= pressed[:-shift]
    return reset


def gyro_bias(gyro: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """A controller's gyro reading at rest, float32 ``[3]``.

    The recorded Pro Controller reads about +0.05, -0.06 and +0.01 degrees
    per frame when held still, enough to put rest outside the central gyro
    bin (±0.025). This is the median over frames with reports where it
    turns less than :data:`GYRO_STILL_DEG` on every axis (the controller is
    held in hands, so it is hardly ever perfectly still); zeros with fewer
    than 30 such frames.

    Args:
        gyro: float ``[F, 3]``, degrees per frame.
        mask: bool ``[F]``, frames with reports.
    """
    still = mask & (np.abs(gyro) < GYRO_STILL_DEG).all(1)
    if still.sum() < 30:
        return np.zeros(3, np.float32)
    return np.median(gyro[still], 0).astype(np.float32)


def turn(gyro, sticks, coef):
    """The camera turn of controller input, ``[..., 2]`` (x, y) in pixels
    per frame at 640 x 360 (see :mod:`agentzero.idm.turn`)::

        x = a * yaw + b * (stick_x - STICK_CENTER),  y = c * pitch

    Args:
        gyro: ``[..., 3]`` rotation in degrees per frame, rest bias removed.
        sticks: ``[..., 4]`` raw sticks (lx, ly, rx, ry).
        coef: ``[..., 3]`` the session's ``a``, ``b``, ``c``, broadcast
            against the leading dimensions (e.g. ``[B, 1, 3]`` for clips).
    """
    lib = torch if isinstance(gyro, torch.Tensor) else np
    x = coef[..., 0] * gyro[..., 2] + coef[..., 1] * (sticks[..., 2] - STICK_CENTER)
    y = coef[..., 2] * gyro[..., 1]
    return lib.stack([x, y], -1)


def targets(batch: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    """Classification targets of a batch of clips' actions.

    Args:
        batch: ``buttons`` bool ``[B, T, 22]``, ``sticks`` ``[B, T, 4]`` and
            ``gyro`` ``[B, T, 3]``, as :class:`~agentzero.data.dataset.ClipDataset`
            yields them, and optionally ``turn_coef`` ``[B, 3]``, each
            clip's :func:`turn` fit (NaN when unknown).

    Returns:
        ``buttons`` float ``[B, T, 22]`` (0 or 1), ``sticks`` long
        ``[B, T, 4]`` and ``gyro`` long ``[B, T, 3]`` bin indices,
        ``stick_class`` long ``[B, T]``, the left stick's joint class
        (:func:`stick_class`); with ``turn_coef`` also ``turn`` long ``[B,
        T, 2]`` bin indices, the turn itself as ``turn_value`` ``[B, T,
        2]``, ``turn_coef`` (NaN replaced by 0) and ``turn_known`` bool
        ``[B]``.
    """
    out = {
        "buttons": batch["buttons"].float(),
        "sticks": STICK.encode(batch["sticks"].float()),
        "stick_class": stick_class(batch["sticks"].float()),
        "gyro": GYRO.encode(batch["gyro"].float()),
    }
    if "turn_coef" in batch:
        coef = batch["turn_coef"].float()
        known = ~coef.isnan().any(-1)
        coef = torch.where(known[:, None], coef, 0.0)
        value = turn(batch["gyro"].float(), batch["sticks"].float(), coef[:, None])
        out |= {
            "turn": TURN.encode(value),
            "turn_value": value,
            "turn_coef": coef,
            "turn_known": known,
        }
    return out


def probabilities(outputs: dict[str, torch.Tensor]) -> dict[str, np.ndarray]:
    """The model's logits as probabilities: ``buttons`` float ``[..., 22]``
    (each button's sigmoid), ``sticks`` ``[..., 4, STICK_BINS]``, ``gyro``
    ``[..., 3, GYRO_BINS]`` and, from models with a turn head, ``turn``
    ``[..., 2, TURN_BINS]`` (softmax over each axis's bins); from a policy
    with a joint left stick, ``stick_joint`` ``[..., STICK_CLASSES]``
    (:func:`stick_class`; its ``sticks``' lx and ly are the classes' pairs
    of bins' marginals). Probabilities, unlike decoded actions, can be
    averaged over windows."""
    probs = {"buttons": torch.sigmoid(outputs["buttons"].float()).cpu().numpy()}
    for key in ("sticks", "gyro", "turn", "stick_joint"):
        if key in outputs:
            probs[key] = torch.softmax(outputs[key].float(), -1).cpu().numpy()
    return probs


AIMS = ("mean", "mode", "sample")
"""How :func:`decode_probabilities` reads a gyro or turn axis's bins."""


def sample_bins(probs: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """int ``[...]``: a bin drawn from each row of probabilities ``[...,
    bins]``."""
    cdf = np.cumsum(probs, -1)
    drawn = rng.random(probs.shape[:-1] + (1,)) * cdf[..., -1:]
    return np.minimum((cdf < drawn).sum(-1), probs.shape[-1] - 1)


def read_bins(
    probs: np.ndarray,
    centers: np.ndarray,
    aim: str = "mean",
    rng: np.random.Generator | None = None,
) -> np.ndarray:
    """Each axis's value from its bin probabilities ``[..., bins]`` (see
    :data:`AIMS`): the probability-weighted mean of the bin centres, the
    centre of the most likely bin, or of a bin drawn from them."""
    if aim == "mean":
        return (probs * centers).sum(-1)
    if aim == "mode":
        return centers[probs.argmax(-1)]
    if aim == "sample":
        return centers[sample_bins(probs, rng or np.random.default_rng())]
    raise ValueError(f"aim must be one of {AIMS}, not {aim!r}")


def decode_probabilities(
    probs: dict[str, np.ndarray],
    thresholds: np.ndarray | None = None,
    gyro_bias: np.ndarray | None = None,
    roll: bool = False,
    aim: str = "mean",
    rng: np.random.Generator | None = None,
) -> dict[str, np.ndarray]:
    """Turn :func:`probabilities` into actions.

    Buttons are pressed above their threshold (``thresholds`` ``[22]``,
    default :data:`BUTTON_THRESHOLD` for all). The model predicts gyro with
    the controller's bias removed (see :func:`gyro_bias`); ``gyro_bias``
    ``[3]`` is added back to give raw readings. A stick axis takes
    the centre of its most likely bin: sticks mostly rest or are pushed all
    the way, and averaging bins would drag them towards the middle. A gyro
    or turn axis takes, by default (``aim`` ``mean``), the
    probability-weighted mean of its bin centres, a smooth estimate of a
    continuous rotation, which a model split between turning left and right
    pulls towards zero; ``mode`` takes the centre of its most likely bin,
    ``sample`` of a bin drawn from its probabilities with ``rng`` (the
    sticks' bins drawn too). A joint left stick (``stick_joint``) takes its
    most likely class (drawn with ``sample``), rest or a push of
    :data:`STICK_LENGTHS` along its direction. Roll comes out as 0 plus the
    bias (the controller's typical reading) unless ``roll``, for models
    trained on it (v1).

    Returns:
        numpy arrays with the leading dimensions of the inputs:
        ``button_probs`` float ``[..., 22]``, ``buttons`` bool ``[..., 22]``,
        ``sticks`` float ``[..., 4]`` (raw), ``stick_bins`` int ``[..., 4]``,
        ``gyro`` float ``[..., 3]`` (degrees per frame) and, with ``turn``
        probabilities, ``turn`` float ``[..., 2]`` (pixels per frame).
    """
    if aim == "sample":
        rng = rng or np.random.default_rng()
        stick_bins = sample_bins(probs["sticks"], rng)
    else:
        stick_bins = probs["sticks"].argmax(-1)
    gyro = read_bins(probs["gyro"], GYRO.centers(), aim, rng)
    if not roll:
        gyro[..., 0] = 0.0
    sticks = STICK.centers()[stick_bins]
    if "stick_joint" in probs:  # the left stick's most likely (or drawn) class
        classes = probs["stick_joint"]
        chosen = sample_bins(classes, rng) if aim == "sample" else classes.argmax(-1)
        sticks[..., :2] = np.clip(stick_rest() + stick_class_vectors()[chosen], 0, 4095)
        stick_bins = stick_bins.copy()
        stick_bins[..., :2] = STICK.encode(sticks[..., :2])
    decoded = {
        "button_probs": probs["buttons"],
        "buttons": probs["buttons"]
        > (BUTTON_THRESHOLD if thresholds is None else thresholds),
        "sticks": sticks,
        "stick_bins": stick_bins,
        "gyro": (gyro + (0.0 if gyro_bias is None else gyro_bias)).astype(np.float32),
    }
    if "turn" in probs:
        decoded["turn"] = read_bins(probs["turn"], TURN.centers(), aim, rng).astype(
            np.float32
        )
    return decoded


def decode(
    outputs: dict[str, torch.Tensor],
    thresholds: np.ndarray | None = None,
    roll: bool = False,
) -> dict[str, np.ndarray]:
    """Turn the model's logits (``buttons`` ``[..., 22]``, ``sticks``
    ``[..., 4, STICK_BINS]``, ``gyro`` ``[..., 3, GYRO_BINS]``, optionally
    ``turn`` ``[..., 2, TURN_BINS]``) into actions, as
    :func:`decode_probabilities` describes (without the gyro bias)."""
    return decode_probabilities(probabilities(outputs), thresholds, roll=roll)


def prediction_labels(
    decoded: dict[str, np.ndarray], first_frame: int = 0, min_prob: float = 0.01
) -> list[dict]:
    """One label per frame of decoded predictions, in the labels format.

    Predictions carry ``valid`` True (the model always makes a guess) and
    extra keys: ``button_probs``, each button's probability, for those at
    least ``min_prob``, and, from models with a turn head, ``camera_turn``
    ``[x, y]``, the predicted camera turn in pixels per frame at 640 x 360.

    Args:
        decoded: :func:`decode`'s output for ``[F]`` frames.
        first_frame: frame number of the first row.
        min_prob: smallest probability listed in ``button_probs``.
    """
    labels = []
    for i, probs in enumerate(decoded["button_probs"]):
        lx, ly, rx, ry = (round(float(v), 1) for v in decoded["sticks"][i])
        label = {
            "frame": first_frame + i,
            "valid": True,
            "buttons": [
                name
                for name, pressed in zip(BUTTON_NAMES, decoded["buttons"][i])
                if pressed
            ],
            "left_stick": [lx, ly],
            "right_stick": [rx, ry],
            "gyro_deg": [round(float(v), 4) for v in decoded["gyro"][i]],
            "button_probs": {
                name: round(float(p), 3)
                for name, p in zip(BUTTON_NAMES, probs)
                if p >= min_prob
            },
        }
        if "turn" in decoded:
            label["camera_turn"] = [round(float(v), 2) for v in decoded["turn"][i]]
        labels.append(label)
    return labels


def label_arrays(labels: dict[int, dict], frames: int) -> dict[str, np.ndarray]:
    """Per-frame arrays from labels read with
    :func:`~agentzero.data.labels.read_labels`, for frames ``[0, frames)``.

    Returns:
        ``present`` bool ``[F]`` (the frame has a label with all keys),
        ``valid`` bool ``[F]``, ``buttons`` bool ``[F, 22]``, ``sticks``
        float32 ``[F, 4]``, ``gyro`` float32 ``[F, 3]`` and ``turn`` float32
        ``[F, 2]`` (``camera_turn``, NaN where a label has none); zeros where
        absent.
    """
    present = np.zeros(frames, bool)
    valid = np.zeros(frames, bool)
    buttons = np.zeros((frames, len(BUTTON_NAMES)), bool)
    sticks = np.zeros((frames, len(STICK_NAMES)), np.float32)
    gyro = np.zeros((frames, 3), np.float32)
    turn_px = np.full((frames, 2), np.nan, np.float32)
    index = {name: i for i, name in enumerate(BUTTON_NAMES)}
    keys = ("buttons", "left_stick", "right_stick", "gyro_deg")
    for n, label in labels.items():
        if not 0 <= n < frames or any(label.get(key) is None for key in keys):
            continue
        present[n] = True
        valid[n] = label.get("valid", True)
        for name in label["buttons"]:
            buttons[n, index[name]] = True
        sticks[n] = [*label["left_stick"], *label["right_stick"]]
        gyro[n] = label["gyro_deg"]
        if label.get("camera_turn") is not None:
            turn_px[n] = label["camera_turn"]
    return {
        "present": present,
        "valid": valid,
        "buttons": buttons,
        "sticks": sticks,
        "gyro": gyro,
        "turn": turn_px,
    }
