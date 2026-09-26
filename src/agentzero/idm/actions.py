"""How controller actions become classification targets, and back.

The IDM predicts, for every frame, three groups of outputs:

- **buttons**: 22 independent probabilities (multi-label, one per
  :data:`~agentzero.data.controller.BUTTON_NAMES`), pressed when above
  :data:`BUTTON_THRESHOLD` or the button's threshold tuned after training;
- **sticks**: each of the four raw 12-bit axes (lx, ly, rx, ry) as one of
  :data:`STICK_BINS` classes;
- **gyro**: each of the three axes (degrees per frame, x, y, z) as one of
  :data:`GYRO_BINS` classes.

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

GYRO = MuLawBins(GYRO_BINS, 0.0, GYRO_MAX_DEG, GYRO_MU)
"""Bins shared by all three gyro axes."""

GYRO_NAMES: tuple[str, ...] = ("gx", "gy", "gz")
"""Names of the gyro axes, as used for heads and metrics: roll, pitch and
yaw in the game (gy turns the view up and down, gz sideways)."""

GYRO_STILL_DEG = 0.3
"""Frames turning less than this on every axis (degrees per frame) count as
"held still" when measuring a controller's gyro bias."""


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


def targets(batch: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    """Classification targets of a batch of clips' actions.

    Args:
        batch: ``buttons`` bool ``[B, T, 22]``, ``sticks`` ``[B, T, 4]`` and
            ``gyro`` ``[B, T, 3]``, as :class:`~agentzero.data.dataset.ClipDataset`
            yields them.

    Returns:
        ``buttons`` float ``[B, T, 22]`` (0 or 1), ``sticks`` long
        ``[B, T, 4]`` and ``gyro`` long ``[B, T, 3]`` bin indices.
    """
    return {
        "buttons": batch["buttons"].float(),
        "sticks": STICK.encode(batch["sticks"].float()),
        "gyro": GYRO.encode(batch["gyro"].float()),
    }


def probabilities(outputs: dict[str, torch.Tensor]) -> dict[str, np.ndarray]:
    """The model's logits as probabilities: ``buttons`` float ``[..., 22]``
    (each button's sigmoid), ``sticks`` ``[..., 4, STICK_BINS]`` and
    ``gyro`` ``[..., 3, GYRO_BINS]`` (softmax over each axis's bins).
    Probabilities, unlike decoded actions, can be averaged over windows."""
    return {
        "buttons": torch.sigmoid(outputs["buttons"].float()).cpu().numpy(),
        "sticks": torch.softmax(outputs["sticks"].float(), -1).cpu().numpy(),
        "gyro": torch.softmax(outputs["gyro"].float(), -1).cpu().numpy(),
    }


def decode_probabilities(
    probs: dict[str, np.ndarray],
    thresholds: np.ndarray | None = None,
    gyro_bias: np.ndarray | None = None,
) -> dict[str, np.ndarray]:
    """Turn :func:`probabilities` into actions.

    Buttons are pressed above their threshold (``thresholds`` ``[22]``,
    default :data:`BUTTON_THRESHOLD` for all). The model predicts gyro with
    the controller's bias removed (see :func:`gyro_bias`); ``gyro_bias``
    ``[3]`` is added back to give raw readings. A stick axis takes
    the centre of its most likely bin: sticks mostly rest or are pushed all
    the way, and averaging bins would drag them towards the middle. A gyro
    axis takes the probability-weighted mean of its bin centres, a smooth
    estimate of a continuous rotation.

    Returns:
        numpy arrays with the leading dimensions of the inputs:
        ``button_probs`` float ``[..., 22]``, ``buttons`` bool ``[..., 22]``,
        ``sticks`` float ``[..., 4]`` (raw), ``stick_bins`` int ``[..., 4]``,
        ``gyro`` float ``[..., 3]`` (degrees per frame).
    """
    stick_bins = probs["sticks"].argmax(-1)
    return {
        "button_probs": probs["buttons"],
        "buttons": probs["buttons"]
        > (BUTTON_THRESHOLD if thresholds is None else thresholds),
        "sticks": STICK.centers()[stick_bins],
        "stick_bins": stick_bins,
        "gyro": (
            (probs["gyro"] * GYRO.centers()).sum(-1)
            + (0.0 if gyro_bias is None else gyro_bias)
        ).astype(np.float32),
    }


def decode(
    outputs: dict[str, torch.Tensor], thresholds: np.ndarray | None = None
) -> dict[str, np.ndarray]:
    """Turn the model's logits (``buttons`` ``[..., 22]``, ``sticks``
    ``[..., 4, STICK_BINS]``, ``gyro`` ``[..., 3, GYRO_BINS]``) into actions,
    as :func:`decode_probabilities` describes."""
    return decode_probabilities(probabilities(outputs), thresholds)


def prediction_labels(
    decoded: dict[str, np.ndarray], first_frame: int = 0, min_prob: float = 0.01
) -> list[dict]:
    """One label per frame of decoded predictions, in the labels format.

    Predictions carry ``valid`` True (the model always makes a guess) and an
    extra key ``button_probs``: each button's probability, for those at least
    ``min_prob``.

    Args:
        decoded: :func:`decode`'s output for ``[F]`` frames.
        first_frame: frame number of the first row.
        min_prob: smallest probability listed in ``button_probs``.
    """
    labels = []
    for i, probs in enumerate(decoded["button_probs"]):
        lx, ly, rx, ry = (round(float(v), 1) for v in decoded["sticks"][i])
        labels.append(
            {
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
        )
    return labels


def label_arrays(labels: dict[int, dict], frames: int) -> dict[str, np.ndarray]:
    """Per-frame arrays from labels read with
    :func:`~agentzero.data.labels.read_labels`, for frames ``[0, frames)``.

    Returns:
        ``present`` bool ``[F]`` (the frame has a label with all keys),
        ``valid`` bool ``[F]``, ``buttons`` bool ``[F, 22]``, ``sticks``
        float32 ``[F, 4]`` and ``gyro`` float32 ``[F, 3]``; zeros where absent.
    """
    present = np.zeros(frames, bool)
    valid = np.zeros(frames, bool)
    buttons = np.zeros((frames, len(BUTTON_NAMES)), bool)
    sticks = np.zeros((frames, len(STICK_NAMES)), np.float32)
    gyro = np.zeros((frames, 3), np.float32)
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
    return {
        "present": present,
        "valid": valid,
        "buttons": buttons,
        "sticks": sticks,
        "gyro": gyro,
    }
