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

Usage::

    uv run agentzero-eval <session_dir> predictions.jsonl [--segment FILE]
        [--tolerance 2] [--splits splits.json --part val] [--start N]
        [--stop N] [--all-frames] [--json metrics.json]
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

    Returns:
        ``frames`` counted, ``buttons``, ``sticks``, ``gyro``, ``turn`` (with
        ``turn_coef``; see the functions above) and ``summary``: button F1
        over frames and onsets averaged over the buttons pressed in the
        truth, stick bin accuracy, gyro MAE and correlation averaged over
        pitch and yaw, the right stick's correlation averaged over its two
        axes and x alone (``right_stick_x_corr``), each gyro axis's
        correlation (``gyro_corr_pitch``, ``_yaw``) and the turn's
        (``turn_corr_x``, ``_y`` from the head, ``turn_corr_x_components``,
        ``_y_components`` implied by gyro and stick).
    """
    buttons = button_metrics(truth["buttons"], predicted["buttons"], mask, tolerance)
    sticks = stick_metrics(truth["sticks"], predicted["sticks"], mask)
    gyro = gyro_metrics(truth["gyro"], predicted["gyro"], mask)
    pressed = [b for b in buttons.values() if b["frames"]["actual"]]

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
    print(
        "\nsummary: " + ", ".join(f"{k} {v:.3f}" for k, v in metrics["summary"].items())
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
    metrics = evaluate(truth, predicted, mask, args.tolerance)
    print_report(metrics, args.tolerance)
    if args.json:
        args.json.write_text(json.dumps(metrics, indent=2) + "\n")


if __name__ == "__main__":
    main()
