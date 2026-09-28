"""Compare predicted labels with a segment's ground truth.

Only frames with controller reports (``mask`` True) and a prediction count,
and by default only those where the game follows the controller
(:mod:`agentzero.data.controllable`; ``--all-frames`` counts the others too).

- **Buttons**, per button: precision, recall and F1 over frames (is it
  pressed in this frame?) and over press onsets (the first frame of a press;
  a predicted onset within ``±tolerance`` frames of a true one, each matched
  at most once, is a hit). Onsets say whether the model catches each
  action; frames also weigh how long it is held.
- **Sticks**, per axis: how often the predicted value falls in the true
  value's bin (:data:`~agentzero.idm.actions.STICK`), the mean absolute
  error in raw units and the correlation between predicted and true
  position (the right stick rests most of the time, so its bin accuracy
  is high even for a model that always predicts rest; the correlation is
  not).
- **Gyro**, per axis (gy pitch, gz yaw; the game ignores gx roll, so it is
  not scored): mean absolute error in degrees per frame and the
  correlation between predicted and true rotation (1 is perfect, 0 no
  relation; the mean error alone rewards always predicting "still").
- **Camera turn**, per direction (x sideways, y vertical; pixels per frame
  at 640 x 360, see :mod:`agentzero.idm.turn`), when the session has a
  turn fit: the true turn is the fit applied to the true gyro and stick.
  Scored twice: the model's turn head (``camera_turn`` in the labels, if
  present), and the turn its gyro and stick predictions imply through the
  same fit (``components``). Yaw and the right stick can be mixed in many
  ways for one sideways turn, so the turn's correlation is the fairer
  score of aiming; the components' correlations say how well the mix
  itself was guessed.

**Effect-aware scores** (``--effect``, :func:`effect_metrics`) ask whether
the prediction does to the game what the player did, rather than whether
it repeats every frame of the controller:

- **Buttons**: frames within ``±2`` frames of the other side's presses
  count as right (:func:`tolerant_frames`; a press a frame early or late
  changes little on screen, and the calibrated delay itself is only known
  to about a frame); onsets within ``±4`` frames; presses of a button that
  follow each other by fewer released frames than its
  :data:`MERGE_GAPS` count as one on both sides (:func:`merge_presses`: B
  mashed in the air jumps once, a burst of Y taps is one; a burst lasts
  at most :data:`BURST_FRAMES`, as B mashed on jumps again), and a merged
  press is found when a predicted one starts within ``±2`` frames of one
  of its presses' starts (:func:`match_presses`); ZR and ZL, which are
  held, by how well each hold is covered (:func:`hold_scores`, interval
  IoU).
- **Camera**: the turn gyro and stick make together (the effect every mix
  shares), per frame and summed over 0.25, 0.5 and 1 s
  (:func:`turn_window_scores`): where the camera points after a short
  while, whichever frames the turn was spread over. Frames where Y resets
  the camera, which then ignores gyro and stick, are left out.

Tolerance hides lag: the player's own actions 4 frames late (what a policy
that copies the current action does, with its lead of 4) score 0.998 in
onset F1 within ``±4``, 0.78 in tolerant frame F1, 0.57 in hold IoU and
0.94 in turn correlation over 1 s on 2026-09-27_14-04-14, far above any
policy; only merged presses, which ask for a start within ``±2`` frames,
score that copy (0.16) like a policy. So a policy's effect-aware scores
are read next to that copy (``repeat_last`` in
:mod:`agentzero.policy.evaluate`).

Usage::

    uv run agentzero-eval <session_dir> predictions.jsonl [--segment FILE]
        [--tolerance 2] [--splits splits.json --part val] [--start N]
        [--stop N] [--all-frames] [--effect] [--json metrics.json]
"""

import argparse
import json
from pathlib import Path

import numpy as np

from agentzero.data.controllable import controllable_mask
from agentzero.data.controller import BUTTON_NAMES, STICK_NAMES
from agentzero.data.dataset import decodable_frames
from agentzero.data.labels import read_labels
from agentzero.data.session import Segment, Session, load_session
from agentzero.idm.actions import (
    GYRO_NAMES,
    STICK,
    TRAINED_GYRO,
    camera_reset,
    gyro_bias,
    label_arrays,
    turn,
)
from agentzero.idm.split import PARTS, read_splits
from agentzero.idm.turn import turn_coef

GYRO_ROLES = {"gx": "roll", "gy": "pitch", "gz": "yaw"}
"""What each gyro axis does in the game."""

TURN_AXES = ("x", "y")
"""Camera turn directions: sideways and vertical."""

TOLERANCE = 2
"""Frames a predicted press onset may be off and still count."""

FRAME_TOLERANCE = 2
"""Frames a pressed frame may be from the other side's presses and still
count in :func:`tolerant_frames` (67 ms at 30 fps)."""

WIDE_TOLERANCE = 4
"""Frames a predicted onset may be off in the effect-aware onset scores
(133 ms)."""

PRESS_TOLERANCE = 2
"""Frames a merged press's onsets may be off from the other side's and
still match (:func:`match_presses`)."""

MERGE_GAPS = {"zr": 4, "b": 4, "a": 3, "r": 4, "y": 4, "down": 3}
"""Released frames between two presses of a button fewer than which they
count as one press (:func:`merge_presses`); :data:`DEFAULT_MERGE_GAP` for
the other buttons. Tuned with :func:`tune_merge_gaps` on the true presses
of the training split's job sessions (splits.json version 2, 127,630
controllable frames). The releases between presses of B, Y, A, the d-pad,
R and ZR pile up at 1 to 3 frames, then thin out: B is mashed at 5 to 7
presses a second (4 to 6 frames from press to press, 232 of 1694 gaps of
1 or 2 frames), while two jumps follow each other by 20 frames or more
(the time in the air), so the presses between are no-ops; Y and A come
in bursts of taps; ZR is released for a frame or two while firing. ZL
has no such burst (its releases start at 3 frames: surfacing briefly,
which shows), so only its single-frame releases merge."""

DEFAULT_MERGE_GAP = 2
"""Gap below which presses merge for buttons not in :data:`MERGE_GAPS`: a
release of a single frame (33 ms) is not a new press."""

HOLD_BUTTONS = ("zr", "zl")
"""Buttons held for a while (firing, swimming), scored by interval IoU."""

BURST_FRAMES = 15
"""Frames from a burst's first press after which a press starts a new one,
however short the release before it (except for :data:`HOLD_BUTTONS`,
whose holds merge whatever their length). On the training split's job
sessions, once bursts are merged, 97.5% of B's presses follow the one
before by 20 frames or more (a jump's time in the air) and 0.2% by fewer
than 15, so B pressed within 15 frames (0.5 s) of a jump lands in the air;
mashing on for longer jumps again, and counts again."""

HOLD_IOU = 0.5
"""IoU with the other side from which a hold counts as found."""

TURN_WINDOWS = (8, 15, 30)
"""Frames the camera turn is summed over in :func:`turn_window_scores`:
0.25, 0.5 and 1 s at 30 fps."""


def precision_recall_f1(hits: int, predicted: int, actual: int) -> dict:
    """Scores from counts: ``hits`` true positives among ``predicted``
    positives and ``actual`` true ones. Undefined ratios are 0."""
    precision = hits / predicted if predicted else 0.0
    recall = hits / actual if actual else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "predicted": predicted,
        "actual": actual,
    }


def onsets(pressed: np.ndarray) -> np.ndarray:
    """bool ``[F, ...]``: frames where a press starts (pressed now, not in
    the previous frame; frame 0 counts if pressed)."""
    before = np.zeros_like(pressed)
    before[1:] = pressed[:-1]
    return pressed & ~before


def match_onsets(truth: np.ndarray, predicted: np.ndarray, tolerance: int) -> int:
    """How many true onsets have a predicted one within ``±tolerance``
    frames, each predicted onset matched at most once (greedily, nearest
    first, in time order).

    Args:
        truth: frame numbers of true onsets.
        predicted: frame numbers of predicted onsets.
        tolerance: largest distance in frames.
    """
    free = sorted(predicted.tolist())
    hits = 0
    for frame in sorted(truth.tolist()):
        near = [p for p in free if abs(p - frame) <= tolerance]
        if near:
            free.remove(min(near, key=lambda p: abs(p - frame)))
            hits += 1
    return hits


def button_metrics(
    truth: np.ndarray, predicted: np.ndarray, mask: np.ndarray, tolerance: int
) -> dict[str, dict]:
    """Frame and onset scores of each button.

    Args:
        truth: bool ``[F, 22]``, pressed buttons.
        predicted: bool ``[F, 22]``, predicted buttons.
        mask: bool ``[F]``, frames that count.
        tolerance: frames a predicted onset may be off.

    Returns:
        ``{button: {"frames": scores, "onsets": scores}}`` for every button
        pressed or predicted at least once, scores as in
        :func:`precision_recall_f1`.
    """
    true_onsets = onsets(truth) & mask[:, None]
    pred_onsets = onsets(predicted) & mask[:, None]
    result = {}
    for i, name in enumerate(BUTTON_NAMES):
        t, p = truth[mask, i], predicted[mask, i]
        if not (t.any() or p.any()):
            continue
        ti, pi = np.flatnonzero(true_onsets[:, i]), np.flatnonzero(pred_onsets[:, i])
        result[name] = {
            "frames": precision_recall_f1(
                int((t & p).sum()), int(p.sum()), int(t.sum())
            ),
            "onsets": precision_recall_f1(
                match_onsets(ti, pi, tolerance), len(pi), len(ti)
            ),
        }
    return result


def split_scores(recalled: int, actual: int, confirmed: int, predicted: int) -> dict:
    """Scores when each side is matched on its own: ``recalled`` of the
    ``actual`` true items have a match, ``confirmed`` of the ``predicted``
    ones do. Undefined ratios are 0."""
    precision = confirmed / predicted if predicted else 0.0
    recall = recalled / actual if actual else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "predicted": predicted,
        "actual": actual,
    }


def dilate(pressed: np.ndarray, frames: int) -> np.ndarray:
    """bool ``[F, ...]``: pressed within ``±frames`` frames."""
    out = pressed.copy()
    for shift in range(1, frames + 1):
        out[shift:] |= pressed[:-shift]
        out[:-shift] |= pressed[shift:]
    return out


def tolerant_frames(
    truth: np.ndarray,
    predicted: np.ndarray,
    mask: np.ndarray,
    tolerance: int = FRAME_TOLERANCE,
) -> list[dict]:
    """Per button, frame scores that forgive edges off by up to
    ``tolerance`` frames: a predicted pressed frame is right when the button
    is truly pressed within ``±tolerance`` frames of it, a truly pressed
    frame is found when it is predicted pressed within as many.

    Args:
        truth: bool ``[F, B]``, pressed buttons.
        predicted: bool ``[F, B]``, predicted buttons.
        mask: bool ``[F]``, frames that count.

    Returns:
        :func:`split_scores` per button, ``actual`` and ``predicted``
        counting frames.
    """
    t, p = truth & mask[:, None], predicted & mask[:, None]
    recalled = (t & dilate(p, tolerance)).sum(0)
    confirmed = (p & dilate(t, tolerance)).sum(0)
    return [
        split_scores(int(recalled[i]), int(t[:, i].sum()), int(confirmed[i]), int(n))
        for i, n in enumerate(p.sum(0))
    ]


def press_runs(pressed: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The presses in a bool ``[F]``: each one's first frame and the frame
    after its last (so ``stops - starts`` are their lengths)."""
    edges = np.diff(np.concatenate([[0], pressed.astype(np.int8), [0]]))
    return np.flatnonzero(edges == 1), np.flatnonzero(edges == -1)


def merge_presses(
    starts: np.ndarray, stops: np.ndarray, gap: int, span: int | None = None
) -> tuple[np.ndarray, np.ndarray]:
    """Presses (as :func:`press_runs` gives them) that follow each other by
    fewer than ``gap`` released frames, as one press from the first one's
    start to the last one's stop; with ``span``, a press starting
    ``span`` frames or more after the merged press's start begins a new
    one."""
    if len(starts) == 0:
        return starts, stops
    first = [0]
    for k in range(1, len(starts)):
        if starts[k] - stops[k - 1] >= gap or (
            span is not None and starts[k] - starts[first[-1]] >= span
        ):
            first.append(k)
    first = np.array(first)
    last = np.concatenate([first[1:] - 1, [len(stops) - 1]])
    return starts[first], stops[last]


def overlapping(starts: np.ndarray, stops: np.ndarray, low: int, high: int) -> range:
    """Indices of the (sorted, disjoint) intervals that overlap
    ``[low, high)``."""
    return range(
        int(np.searchsorted(stops, low, side="right")),
        int(np.searchsorted(starts, high, side="left")),
    )


def burst_onsets(
    presses: tuple[np.ndarray, np.ndarray], gap: int, span: int | None = None
) -> tuple[np.ndarray, np.ndarray]:
    """The presses :func:`merge_presses` makes of ``presses`` (starts and
    stops), each as the first and last start of the presses merged into
    it: the frames where the burst's presses begin."""
    starts, stops = merge_presses(*presses, gap, span)
    last = presses[0][np.searchsorted(presses[0], stops, side="left") - 1]
    return starts, last


def match_presses(
    truth: tuple[np.ndarray, np.ndarray],
    predicted: tuple[np.ndarray, np.ndarray],
    tolerance: int = PRESS_TOLERANCE,
) -> int:
    """How many true (merged) presses a predicted one matches: one of its
    onsets lies within ``tolerance`` frames of one of the true press's
    onsets (the ranges from first to last onset, widened by ``tolerance``,
    overlap), each press matched at most once (greedily, nearest first). A
    single press matches a single press starting within ``tolerance``
    frames; one press anywhere among the onsets of a mashed burst matches
    the burst.

    Args:
        truth: first and last onsets of the true presses
            (:func:`burst_onsets`).
        predicted: first and last onsets of the predicted presses.
    """
    first, last = predicted
    pairs = []
    for i, (start, end) in enumerate(zip(*truth)):
        near = overlapping(first, last + 1, start - tolerance, end + tolerance + 1)
        for j in near:
            gap = max(0, int(first[j]) - int(end), int(start) - int(last[j]))
            pairs.append((gap, abs(int(first[j]) - int(start)), i, j))
    used_true, used_predicted = set(), set()
    for _, _, i, j in sorted(pairs):
        if i not in used_true and j not in used_predicted:
            used_true.add(i)
            used_predicted.add(j)
    return len(used_true)


def interval_ious(
    intervals: tuple[np.ndarray, np.ndarray], others: tuple[np.ndarray, np.ndarray]
) -> np.ndarray:
    """float ``[N]``: each interval's IoU with the union of the ``others``
    that overlap it (0 when none does)."""
    ious = np.zeros(len(intervals[0]))
    for i, (start, stop) in enumerate(zip(*intervals)):
        near = overlapping(*others, start, stop)
        a, b = others[0][near.start : near.stop], others[1][near.start : near.stop]
        common = np.clip(np.minimum(b, stop) - np.maximum(a, start), 0, None).sum()
        union = (stop - start) + (b - a).sum() - common
        ious[i] = common / union if union else 0.0
    return ious


def hold_scores(
    truth: tuple[np.ndarray, np.ndarray],
    predicted: tuple[np.ndarray, np.ndarray],
    threshold: float = HOLD_IOU,
) -> dict:
    """How well holds are found and covered: ``iou``, the mean over true
    holds of their :func:`interval_ious` with the predicted ones, and
    :func:`split_scores` with a hold (true or predicted) found when its IoU
    with the other side is at least ``threshold``."""
    true_ious = interval_ious(truth, predicted)
    predicted_ious = interval_ious(predicted, truth)
    scores = split_scores(
        int((true_ious >= threshold).sum()),
        len(true_ious),
        int((predicted_ious >= threshold).sum()),
        len(predicted_ious),
    )
    return {"iou": float(true_ious.mean()) if len(true_ious) else 0.0} | scores


def effect_button_metrics(
    truth: np.ndarray,
    predicted: np.ndarray,
    mask: np.ndarray,
    gaps: dict[str, int] | None = None,
) -> dict[str, dict]:
    """Effect-aware scores of each button pressed or predicted at least
    once (see the module docs).

    Args:
        truth: bool ``[F, 22]``, pressed buttons.
        predicted: bool ``[F, 22]``, predicted buttons.
        mask: bool ``[F]``, frames that count.
        gaps: released frames below which presses merge, by button
            (default :data:`MERGE_GAPS`, then :data:`DEFAULT_MERGE_GAP`).

    Returns:
        ``{button: {"frames": ..., "onsets": ..., "presses": ...}}``:
        :func:`tolerant_frames` within :data:`FRAME_TOLERANCE`, onsets
        within :data:`WIDE_TOLERANCE` and merged presses matched by
        :func:`match_presses`; ZR and ZL (:data:`HOLD_BUTTONS`) also get
        ``holds`` (:func:`hold_scores` of the merged presses).
    """
    gaps = MERGE_GAPS if gaps is None else gaps
    frames = tolerant_frames(truth, predicted, mask)
    true_onsets = onsets(truth) & mask[:, None]
    pred_onsets = onsets(predicted) & mask[:, None]
    result = {}
    for i, name in enumerate(BUTTON_NAMES):
        t, p = truth[:, i] & mask, predicted[:, i] & mask
        if not (t.any() or p.any()):
            continue
        ti, pi = np.flatnonzero(true_onsets[:, i]), np.flatnonzero(pred_onsets[:, i])
        gap = gaps.get(name, DEFAULT_MERGE_GAP)
        span = None if name in HOLD_BUTTONS else BURST_FRAMES
        true_runs, pred_runs = press_runs(t), press_runs(p)
        true_presses = merge_presses(*true_runs, gap, span)
        pred_presses = merge_presses(*pred_runs, gap, span)
        hits = match_presses(
            burst_onsets(true_runs, gap, span), burst_onsets(pred_runs, gap, span)
        )
        result[name] = {
            "frames": frames[i],
            "onsets": precision_recall_f1(
                match_onsets(ti, pi, WIDE_TOLERANCE), len(pi), len(ti)
            ),
            "presses": precision_recall_f1(
                hits, len(pred_presses[0]), len(true_presses[0])
            ),
        }
        if name in HOLD_BUTTONS:
            result[name]["holds"] = hold_scores(true_presses, pred_presses)
    return result


def window_sums(values: np.ndarray, valid: np.ndarray, frames: int) -> np.ndarray:
    """``[W, ...]``: sums of ``values`` ``[F, ...]`` over every run of
    ``frames`` consecutive frames that are all ``valid``."""
    kept = np.where(valid.reshape(-1, *[1] * (values.ndim - 1)), values, 0.0)
    total = np.concatenate([np.zeros((1, *values.shape[1:])), np.cumsum(kept, 0)])
    count = np.concatenate([[0], np.cumsum(valid)])
    whole = (count[frames:] - count[:-frames]) == frames
    return (total[frames:] - total[:-frames])[whole]


def turn_window_scores(
    true_turn: np.ndarray,
    predicted_turn: np.ndarray,
    valid: np.ndarray,
    per_degree: np.ndarray,
    windows: tuple[int, ...] = TURN_WINDOWS,
) -> dict[str, dict]:
    """The camera turn per frame and summed over windows, per direction.

    Args:
        true_turn: float ``[F, 2]``, pixels per frame at 640 x 360.
        predicted_turn: float ``[F, 2]``, alike.
        valid: bool ``[F]``, frames that count; a window counts when all
            its frames do.
        per_degree: float ``[F, 2]``, pixels per degree of gyro yaw and
            pitch (the fit's ``a`` and ``c``), to state the errors as the
            controller rotation that turns the camera as far.
        windows: window lengths in frames.

    Returns:
        ``{axis: {frames: scores}}`` for 1 and each window length:
        ``windows`` counted, ``corr`` (Pearson), ``mae`` (pixels),
        ``mae_deg`` (degrees of gyro), ``error`` (the summed absolute error
        over the summed absolute true turn: 0 is perfect, 1 no better than
        predicting no turn) and ``gain`` (least-squares slope of the
        prediction on the truth: below 1 turns too little).
    """
    degrees_true = true_turn / per_degree
    degrees_predicted = predicted_turn / per_degree
    result = {axis: {} for axis in TURN_AXES}
    for frames in (1, *windows):
        t = window_sums(true_turn, valid, frames)
        p = window_sums(predicted_turn, valid, frames)
        gap_deg = window_sums(degrees_predicted - degrees_true, valid, frames)
        for i, axis in enumerate(TURN_AXES):
            size = np.abs(t[:, i]).sum()
            result[axis][frames] = {
                "windows": len(t),
                "corr": correlation(t[:, i], p[:, i]),
                "mae": float(np.abs(p[:, i] - t[:, i]).mean()) if len(t) else 0.0,
                "mae_deg": float(np.abs(gap_deg[:, i]).mean()) if len(t) else 0.0,
                "error": float(np.abs(p[:, i] - t[:, i]).sum() / size) if size else 0.0,
                "gain": float(p[:, i] @ t[:, i] / (t[:, i] @ t[:, i])) if size else 0.0,
            }
    return result


def effect_turn_metrics(
    truth: dict[str, np.ndarray], predicted: dict[str, np.ndarray], mask: np.ndarray
) -> dict[str, dict]:
    """:func:`turn_window_scores` of the turn head (``head``, when the
    predictions have one) and of the turn the predicted gyro and stick make
    (``components``), against the turn of the true gyro and stick, over
    frames in ``mask`` with a turn fit (and a head prediction), except
    while Y resets the camera (:func:`~agentzero.idm.actions.camera_reset`:
    the game ignores the gyro and stick then); arguments as
    :func:`turn_metrics`, and ``buttons`` in ``truth``."""
    coef = truth["turn_coef"]
    valid = mask & ~np.isnan(coef).any(1) & ~camera_reset(truth["buttons"])
    true_turn = turn(truth["gyro"], truth["sticks"], coef)
    per_degree = coef[:, [0, 2]]
    sources = {
        "components": (turn(predicted["gyro"], predicted["sticks"], coef), valid)
    }
    head = predicted.get("turn")
    if head is not None:
        has_head = valid & ~np.isnan(head).any(1)
        if has_head.any():
            sources = {"head": (head, has_head)} | sources
    return {
        name: turn_window_scores(true_turn, turn_px, counted, per_degree)
        for name, (turn_px, counted) in sources.items()
    }


def effect_metrics(
    truth: dict[str, np.ndarray],
    predicted: dict[str, np.ndarray],
    mask: np.ndarray,
    gaps: dict[str, int] | None = None,
) -> dict:
    """The effect-aware scores (see the module docs): ``buttons``
    (:func:`effect_button_metrics`) and, with a turn fit, ``turn``
    (:func:`effect_turn_metrics`); arguments as :func:`evaluate`."""
    result = {
        "buttons": effect_button_metrics(
            truth["buttons"], predicted["buttons"], mask, gaps
        )
    }
    if "turn_coef" in truth:
        result["turn"] = effect_turn_metrics(truth, predicted, mask)
    return result


def tune_merge_gaps(
    pressed: np.ndarray,
    mask: np.ndarray,
    burst: int = 2,
    longest: int = 15,
    share: float = 0.1,
    min_gaps: int = 50,
) -> dict[str, int]:
    """Each button's merge gap (:data:`MERGE_GAPS`) from true presses. The
    releases between presses of a button that is mashed or feathered pile
    up at ``burst`` frames or fewer and then thin out; the gap is the first
    length past that peak with at most ``share`` of its count. Buttons
    whose releases of at most ``longest`` frames peak later (no burst) or
    number fewer than ``min_gaps``, or whose gap would not exceed
    :data:`DEFAULT_MERGE_GAP`, are left out.

    Args:
        pressed: bool ``[F, 22]``, true buttons.
        mask: bool ``[F]``, frames that count (a frame outside ends a
            press).
    """
    gaps = {}
    for i, name in enumerate(BUTTON_NAMES):
        starts, stops = press_runs(pressed[:, i] & mask)
        released = starts[1:] - stops[:-1]
        counts = np.bincount(released[released <= longest], minlength=longest + 1)
        peak = int(counts.argmax())
        if counts.sum() < min_gaps or peak > burst:
            continue
        after = np.flatnonzero(counts[peak + 1 :] <= share * counts[peak])
        gap = peak + 1 + int(after[0]) if len(after) else longest + 1
        if gap > DEFAULT_MERGE_GAP:
            gaps[name] = gap
    return gaps


def stick_metrics(
    truth: np.ndarray, predicted: np.ndarray, mask: np.ndarray
) -> dict[str, dict]:
    """Per stick axis: ``bin_accuracy`` (same :data:`STICK` bin), ``mae``
    (mean absolute error, raw units) and ``corr`` (Pearson) over frames in
    ``mask``."""
    t, p = truth[mask], predicted[mask]
    return {
        name: {
            "bin_accuracy": float(
                np.mean(STICK.encode(t[:, i]) == STICK.encode(p[:, i]))
            ),
            "mae": float(np.mean(np.abs(t[:, i] - p[:, i]))),
            "corr": correlation(t[:, i], p[:, i]),
        }
        for i, name in enumerate(STICK_NAMES)
    }


def correlation(a: np.ndarray, b: np.ndarray) -> float:
    """Pearson correlation, 0 when either side is constant (or empty)."""
    if len(a) < 2 or np.ptp(a) == 0 or np.ptp(b) == 0:
        return 0.0
    return float(np.corrcoef(a, b)[0, 1])


def gyro_metrics(
    truth: np.ndarray, predicted: np.ndarray, mask: np.ndarray
) -> dict[str, dict]:
    """Per scored gyro axis (pitch, yaw): ``mae`` (degrees per frame) and
    ``corr`` (Pearson) over frames in ``mask``."""
    t, p = truth[mask], predicted[mask]
    return {
        GYRO_NAMES[i]: {
            "mae": float(np.mean(np.abs(t[:, i] - p[:, i]))),
            "corr": correlation(t[:, i], p[:, i]),
        }
        for i in TRAINED_GYRO
    }


def turn_metrics(
    truth: dict[str, np.ndarray], predicted: dict[str, np.ndarray], mask: np.ndarray
) -> dict[str, dict]:
    """Per camera turn direction: ``mae`` and ``corr`` of the turn head
    (None without one) and ``corr_components``, of the turn the predicted
    gyro and stick imply, over frames in ``mask`` with a turn fit.

    Args:
        truth: ``gyro`` (rest bias removed), ``sticks`` and ``turn_coef``
            ``[F, 3]`` (NaN where unknown).
        predicted: ``gyro`` (bias removed alike), ``sticks`` and optionally
            ``turn`` ``[F, 2]`` (NaN where absent).
    """
    coef = truth["turn_coef"]
    mask = mask & ~np.isnan(coef).any(1)
    true_turn = turn(truth["gyro"], truth["sticks"], coef)[mask]
    implied = turn(predicted["gyro"], predicted["sticks"], coef)[mask]
    head = predicted.get("turn")
    has_head = head is not None and not np.isnan(head[mask]).any()
    result = {}
    for i, axis in enumerate(TURN_AXES):
        result[axis] = {
            "mae": float(np.mean(np.abs(head[mask, i] - true_turn[:, i])))
            if has_head
            else None,
            "corr": correlation(true_turn[:, i], head[mask, i]) if has_head else None,
            "corr_components": correlation(true_turn[:, i], implied[:, i]),
        }
    return result


def evaluate(
    truth: dict[str, np.ndarray],
    predicted: dict[str, np.ndarray],
    mask: np.ndarray,
    tolerance: int = TOLERANCE,
    effect: bool = False,
) -> dict:
    """All metrics, plus a ``summary`` of the headline numbers.

    Args:
        truth: ``buttons`` bool ``[F, 22]``, ``sticks`` ``[F, 4]``, ``gyro``
            ``[F, 3]`` and optionally ``turn_coef`` ``[F, 3]`` (each frame's
            session turn fit, NaN where unknown; the gyro must then have its
            rest bias removed, in both truth and prediction).
        predicted: the same keys, predicted, and optionally ``turn``
            ``[F, 2]`` from a turn head.
        mask: bool ``[F]``, frames that count.
        tolerance: frames a predicted onset may be off.
        effect: also the effect-aware scores (:func:`effect_metrics`).

    Returns:
        ``frames`` counted, ``buttons``, ``sticks``, ``gyro``, ``turn`` (with
        ``turn_coef``; see the functions above) and ``summary``: button F1
        over frames and onsets averaged over the buttons pressed in the
        truth, stick bin accuracy, gyro MAE and correlation averaged over
        pitch and yaw, the right stick's correlation averaged over its two
        axes and x alone (``right_stick_x_corr``), each gyro axis's
        correlation (``gyro_corr_pitch``, ``_yaw``) and the turn's
        (``turn_corr_x``, ``_y`` from the head, ``turn_corr_x_components``,
        ``_y_components`` implied by gyro and stick). With ``effect``, also
        ``effect`` and in the summary, averaged over the same buttons, the
        tolerant frame F1 (``frame_f1_tolerant``), onset F1 within
        :data:`WIDE_TOLERANCE` (``onset_f1_wide``) and merged press F1
        (``press_f1``), the mean hold IoU of ZR and ZL (``hold_iou``) and
        the turn's correlation and relative error summed over 0.5 s
        (``turn_corr_x_500ms``, ``turn_error_x_500ms``, ... from the head,
        and ``..._components``).
    """
    buttons = button_metrics(truth["buttons"], predicted["buttons"], mask, tolerance)
    sticks = stick_metrics(truth["sticks"], predicted["sticks"], mask)
    gyro = gyro_metrics(truth["gyro"], predicted["gyro"], mask)
    names = [name for name, b in buttons.items() if b["frames"]["actual"]]
    pressed = [buttons[name] for name in names]

    def mean(values):
        values = list(values)
        return float(np.mean(values)) if values else 0.0

    summary = {
        "button_f1": mean(b["frames"]["f1"] for b in pressed),
        "onset_f1": mean(b["onsets"]["f1"] for b in pressed),
        "stick_bin_accuracy": mean(s["bin_accuracy"] for s in sticks.values()),
        "right_stick_corr": mean(sticks[n]["corr"] for n in ("rx", "ry")),
        "right_stick_x_corr": sticks["rx"]["corr"],
        "gyro_mae": mean(g["mae"] for g in gyro.values()),
        "gyro_corr": mean(g["corr"] for g in gyro.values()),
    } | {f"gyro_corr_{GYRO_ROLES[n]}": g["corr"] for n, g in gyro.items()}
    result = {"frames": int(mask.sum()), "summary": summary}
    if "turn_coef" in truth:
        turns = turn_metrics(truth, predicted, mask)
        for axis, t in turns.items():
            if t["corr"] is not None:
                summary[f"turn_corr_{axis}"] = t["corr"]
            summary[f"turn_corr_{axis}_components"] = t["corr_components"]
        result["turn"] = turns
    if effect:
        scores = effect_metrics(truth, predicted, mask)
        chosen = [scores["buttons"][name] for name in names]
        holds = [scores["buttons"][n]["holds"] for n in HOLD_BUTTONS if n in names]
        summary |= {
            "frame_f1_tolerant": mean(b["frames"]["f1"] for b in chosen),
            "onset_f1_wide": mean(b["onsets"]["f1"] for b in chosen),
            "press_f1": mean(b["presses"]["f1"] for b in chosen),
            "hold_iou": mean(h["iou"] for h in holds),
        }
        half = TURN_WINDOWS[1]
        for source, axes in scores.get("turn", {}).items():
            suffix = "" if source == "head" else "_components"
            for axis, windows in axes.items():
                summary[f"turn_corr_{axis}_500ms{suffix}"] = windows[half]["corr"]
                summary[f"turn_error_{axis}_500ms{suffix}"] = windows[half]["error"]
        result["effect"] = scores
    return result | {"buttons": buttons, "sticks": sticks, "gyro": gyro}


def print_report(metrics: dict, tolerance: int) -> None:
    """Print :func:`evaluate`'s metrics as tables."""
    print(f"{metrics['frames']} frames with controller reports and a prediction\n")
    print(
        f"{'button':10} {'frames: P':>9} {'R':>5} {'F1':>5} {'true':>6} {'pred':>6}"
        f"   {'onsets ±' + str(tolerance) + ': P':>13} {'R':>5} {'F1':>5}"
        f" {'true':>5} {'pred':>5}"
    )
    for name, b in metrics["buttons"].items():
        f, o = b["frames"], b["onsets"]
        print(
            f"{name:10} {f['precision']:9.2f} {f['recall']:5.2f} {f['f1']:5.2f}"
            f" {f['actual']:6} {f['predicted']:6}   {o['precision']:13.2f}"
            f" {o['recall']:5.2f} {o['f1']:5.2f} {o['actual']:5} {o['predicted']:5}"
        )
    print(f"\n{'stick':10} {'bin acc':>8} {'MAE raw':>8} {'corr':>6}")
    for name, s in metrics["sticks"].items():
        print(f"{name:10} {s['bin_accuracy']:8.3f} {s['mae']:8.1f} {s['corr']:6.2f}")
    print(f"\n{'gyro':10} {'MAE deg':>8} {'corr':>6}")
    for name, g in metrics["gyro"].items():
        label = f"{name} {GYRO_ROLES[name]}"
        print(f"{label:10} {g['mae']:8.3f} {g['corr']:6.2f}")
    if "turn" in metrics:
        print(f"\n{'turn':10} {'MAE px':>8} {'corr':>6} {'from gyro+stick':>16}")
        for axis, t in metrics["turn"].items():
            mae = "—" if t["mae"] is None else f"{t['mae']:.3f}"
            corr = "—" if t["corr"] is None else f"{t['corr']:.2f}"
            print(f"{axis:10} {mae:>8} {corr:>6} {t['corr_components']:16.2f}")
    if "effect" in metrics:
        print_effect(metrics["effect"])
    print(
        "\nsummary: " + ", ".join(f"{k} {v:.3f}" for k, v in metrics["summary"].items())
    )


def print_effect(effect: dict) -> None:
    """Print :func:`effect_metrics`'s scores as tables."""
    print(
        f"\neffect-aware  {'frames ±' + str(FRAME_TOLERANCE) + ': P':>14} {'R':>5}"
        f" {'F1':>5}   {'onsets ±' + str(WIDE_TOLERANCE) + ': F1':>14}"
        f"   {'merged presses: P':>17} {'R':>5} {'F1':>5} {'true':>5} {'pred':>5}"
        f" {'gap':>4}   {'holds: IoU':>10} {'F1':>5}"
    )
    for name, b in effect["buttons"].items():
        f, o, p = b["frames"], b["onsets"], b["presses"]
        gap = MERGE_GAPS.get(name, DEFAULT_MERGE_GAP)
        holds = (
            f"   {b['holds']['iou']:10.2f} {b['holds']['f1']:5.2f}"
            if "holds" in b
            else ""
        )
        print(
            f"{name:13} {f['precision']:14.2f} {f['recall']:5.2f} {f['f1']:5.2f}"
            f"   {o['f1']:14.2f}   {p['precision']:17.2f} {p['recall']:5.2f}"
            f" {p['f1']:5.2f} {p['actual']:5} {p['predicted']:5} {gap:4}" + holds
        )
    for source, axes in effect.get("turn", {}).items():
        print(
            f"\nturn ({source}), summed over"
            f" {'frames: corr':>13} {'MAE px':>7} {'MAE deg':>7} {'error':>6} {'gain':>5}"
        )
        for axis, windows in axes.items():
            for frames, s in windows.items():
                print(
                    f"{axis + ', ' + str(frames) + ' frames':26} {s['corr']:13.2f}"
                    f" {s['mae']:7.2f} {s['mae_deg']:7.2f} {s['error']:6.2f}"
                    f" {s['gain']:5.2f}"
                )


def truth_arrays(
    session: Session, segment: Segment, frames: int
) -> tuple[dict[str, np.ndarray], np.ndarray]:
    """The truth of a segment's first ``frames`` frames as :func:`evaluate`
    takes it, and the gyro's rest bias, which is removed from the truth and
    must be removed from the predictions alike (the turn fit expects gyro
    without it; differences, and so the scores, stay the same).

    Returns:
        ``buttons``, ``sticks``, ``gyro`` (bias removed) and ``turn_coef``
        (the session's turn fit per frame, NaN without one), and the bias
        ``[3]``.
    """
    actions = segment.actions
    bias = gyro_bias(actions.gyro, actions.mask)
    coef = turn_coef(session.name)
    truth = {
        "buttons": actions.buttons[:frames],
        "sticks": actions.sticks[:frames],
        "gyro": actions.gyro[:frames] - bias,
        "turn_coef": np.tile(
            np.full(3, np.nan, np.float32) if coef is None else coef, (frames, 1)
        ),
    }
    return truth, bias


def main() -> None:
    """Command line entry point."""
    parser = argparse.ArgumentParser(description="Score predictions against truth.")
    parser.add_argument("session", type=Path, help="session folder")
    parser.add_argument("predictions", type=Path, help="predicted labels (.jsonl)")
    parser.add_argument("--segment", help="video file, default the first one")
    parser.add_argument("--tolerance", type=int, default=TOLERANCE)
    parser.add_argument(
        "--start", type=int, default=0, help="only frames from this one on"
    )
    parser.add_argument("--stop", type=int, help="only frames before this one")
    parser.add_argument(
        "--splits", type=Path, help="only frames of this split's --part"
    )
    parser.add_argument("--part", default="val", choices=PARTS)
    parser.add_argument("--video-delay-ms", type=float, help="default: calibrated")
    parser.add_argument(
        "--all-frames",
        action="store_true",
        help="also count frames where the game ignores the controller",
    )
    parser.add_argument(
        "--effect",
        action="store_true",
        help="also the effect-aware scores: tolerant frames and onsets, merged "
        "presses, holds, the camera turn summed over 0.25 to 1 s",
    )
    parser.add_argument("--json", type=Path, help="also write the metrics here")
    args = parser.parse_args()

    session = load_session(args.session, video_delay_ms=args.video_delay_ms)
    segment = session.segment(args.segment)
    frames = decodable_frames(segment)
    truth, bias = truth_arrays(session, segment, frames)
    predicted = label_arrays(read_labels(args.predictions), frames)
    predicted["gyro"] = predicted["gyro"] - bias
    mask = segment.actions.mask[:frames] & predicted["present"]
    if not args.all_frames:
        mask &= controllable_mask(session.name, segment.video.name, frames)
    mask[: args.start] = False
    if args.stop is not None:
        mask[args.stop :] = False
    if args.splits:
        chosen = np.zeros_like(mask)
        for r in read_splits(args.splits)[args.part]:
            if (r.session, r.segment) == (session.name, segment.video.name):
                chosen[r.start : r.stop] = True
        mask &= chosen
    metrics = evaluate(truth, predicted, mask, args.tolerance, args.effect)
    print_report(metrics, args.tolerance)
    if args.json:
        args.json.write_text(json.dumps(metrics, indent=2) + "\n")


if __name__ == "__main__":
    main()
