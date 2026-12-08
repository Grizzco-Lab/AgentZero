"""Average precision per class, COCO style, without pycocotools.

For each class and IoU threshold, the detections of all pictures are sorted
by score and matched greedily to the unmatched truth box of highest IoU
above the threshold; precision is interpolated (monotone from the right)
and sampled at 101 recall points. ``AP50`` is the threshold 0.5, ``AP`` the
mean over 0.5 to 0.95 in steps of 0.05. A detection that matches no truth
but an ignored region of its class (an unreviewed model box) at the
threshold counts neither way, like COCO's crowd regions; so does one that
covers at least :data:`agentzero.detect.loss.COVER` of an ignore region of
any class (class ``-1``: a thing on a pseudo-boxes' frame nobody labeled),
the rule training spares it by.
"""

from dataclasses import dataclass

import torch
from torchvision.ops import box_iou

THRESHOLDS = [0.5 + 0.05 * i for i in range(10)]
RECALLS = torch.linspace(0, 1, 101)


OPERATING_PRECISION = 0.8
"""The precision a decision can live with (one detection in five false):
:attr:`ClassResult.recall_p80` is the recall reached at it."""


@dataclass
class ClassResult:
    """One class's numbers: ``recall_p80`` is the most recall reached at
    :data:`OPERATING_PRECISION` or more at IoU 0.5 (NaN without truth);
    ``tp`` and ``fp`` count the detections at the score threshold
    :func:`evaluate` was given, or more, that match a truth at IoU 0.5 and
    that match none (the spared ones left out)."""

    name: str
    truths: int
    detections: int
    ap50: float
    ap: float
    recall_p80: float = float("nan")
    tp: int = 0
    fp: int = 0

    @property
    def precision(self) -> float:
        """Precision at the threshold (NaN without a detection there)."""
        found = self.tp + self.fp
        return self.tp / found if found else float("nan")

    @property
    def recall(self) -> float:
        """Recall at the threshold (NaN without truth)."""
        return self.tp / self.truths if self.truths else float("nan")


def covers(boxes: torch.Tensor, regions: torch.Tensor) -> torch.Tensor:
    """Bool ``[N]``: which ``boxes`` (xyxy) cover at least
    :data:`agentzero.detect.loss.COVER` of the area of one of ``regions``
    (xyxy)."""
    from agentzero.detect.loss import COVER

    if not len(regions) or not len(boxes):
        return torch.zeros(len(boxes), dtype=torch.bool)
    low = torch.maximum(boxes[:, None, :2], regions[None, :, :2])
    high = torch.minimum(boxes[:, None, 2:], regions[None, :, 2:])
    inter = (high - low).clamp(min=0).prod(-1)
    area = (regions[:, 2:] - regions[:, :2]).prod(-1).clamp(min=1e-12)
    return (inter / area >= COVER).any(1)


def recall_at(
    scores: list[float], matched: list[bool], truths: int, precision: float
) -> float:
    """The most recall of a score threshold whose precision is
    ``precision`` or more (NaN without truth, 0 when none reaches it)."""
    if truths == 0:
        return float("nan")
    if not scores:
        return 0.0
    order = torch.tensor(scores).argsort(descending=True)
    hits = torch.tensor(matched, dtype=torch.float32)[order]
    tp = hits.cumsum(0)
    ok = tp / torch.arange(1, len(hits) + 1) >= precision
    return float((tp[ok].max() / truths).item()) if ok.any() else 0.0


def _average_precision(scores: list[float], matched: list[bool], truths: int) -> float:
    if truths == 0:
        return float("nan")
    if not scores:
        return 0.0
    order = torch.tensor(scores).argsort(descending=True)
    hits = torch.tensor(matched, dtype=torch.float32)[order]
    tp = hits.cumsum(0)
    fp = (1 - hits).cumsum(0)
    recall = tp / truths
    precision = tp / (tp + fp)
    for i in range(len(precision) - 2, -1, -1):
        precision[i] = max(precision[i], precision[i + 1])
    sampled = torch.zeros(len(RECALLS))
    for i, r in enumerate(RECALLS):
        index = torch.searchsorted(recall, r, right=False)
        if index < len(precision):
            sampled[i] = precision[index]
    return sampled.mean().item()


def evaluate(
    detections: list[list[tuple[int, float, list[float]]]],
    truths: list[list[tuple[int, list[float]]]],
    classes: list[str],
    ignores: list[list[tuple]] | None = None,
    threshold: float = 0.5,
) -> list[ClassResult]:
    """AP per class over pictures, and the counts at a score threshold.

    Args:
        detections: per picture, ``(class index, score, xyxy)``.
        truths: per picture, ``(class index, xyxy)``.
        classes: names by index.
        ignores: per picture, ``(class index, xyxy, rule)`` of where an
            unmatched detection of that class (any class for index ``-1``)
            is not counted: ``"iou"``, matching the region at the IoU
            threshold (an unreviewed model box); ``"cover"``, covering it
            (:func:`covers`, a thing nobody boxed); ``"frame"`` (no box),
            anywhere on the picture (a person said one was missed). A pair
            ``(class index, xyxy)`` is ``"cover"`` for -1, else ``"iou"``.
        threshold: the score from which :attr:`ClassResult.tp` and
            :attr:`ClassResult.fp` count a detection.
    """
    if ignores is None:
        ignores = [[] for _ in truths]
    # Per picture and class: the detections by score, whether each is
    # spared (it covers a region of its class or any class, or its class is
    # unlabeled on the picture), its IoU with the truths and the class's
    # unreviewed boxes
    pictures = []
    for dets, gts, igs in zip(detections, truths, ignores, strict=True):
        igs = [
            ig if len(ig) == 3 else (*ig, "cover" if ig[0] == -1 else "iou")
            for ig in igs
        ]
        det_boxes = torch.tensor([d[2] for d in dets]).reshape(-1, 4)
        spared = covers(
            det_boxes,
            torch.tensor([b for k, b, r in igs if k == -1 and r == "cover"]).reshape(
                -1, 4
            ),
        )
        for c in {k for k, _, r in igs if k >= 0 and r == "cover"}:
            mine = torch.tensor([d[0] == c for d in dets], dtype=torch.bool)
            regions = torch.tensor(
                [b for k, b, r in igs if k == c and r == "cover"]
            ).reshape(-1, 4)
            spared |= mine & covers(det_boxes, regions)
        for c in {k for k, _, r in igs if r == "frame"}:
            spared |= torch.tensor([d[0] == c for d in dets], dtype=torch.bool)
        per_class = {}
        for c in {d[0] for d in dets} | {k for k, _ in gts}:
            mine = sorted(
                (i for i, d in enumerate(dets) if d[0] == c), key=lambda i: -dets[i][1]
            )
            boxes = torch.tensor([dets[i][2] for i in mine]).reshape(-1, 4)
            gt_boxes = torch.tensor([b for k, b in gts if k == c]).reshape(-1, 4)
            ig_boxes = torch.tensor(
                [b for k, b, r in igs if k == c and r == "iou"]
            ).reshape(-1, 4)
            per_class[c] = (
                [dets[i][1] for i in mine],
                box_iou(boxes, gt_boxes).tolist(),
                (
                    box_iou(boxes, ig_boxes).max(1).values
                    if len(ig_boxes) and len(boxes)
                    else torch.zeros(len(boxes))
                ).tolist(),
                spared[mine].tolist() if mine else [],
                len(gt_boxes),
            )
        pictures.append(per_class)
    results = []
    for c, name in enumerate(classes):
        truth_count = sum(1 for picture in truths for k, _ in picture if k == c)
        det_count = sum(1 for picture in detections for k, _, _ in picture if k == c)
        aps, operating, tp, fp = [], float("nan"), 0, 0
        for iou_threshold in THRESHOLDS:
            scores, matched = [], []
            for per_class in pictures:
                if c not in per_class:
                    continue
                det_scores, ious, ig_iou, spared, gt_count = per_class[c]
                taken = [False] * gt_count
                for d, score in enumerate(det_scores):
                    best, best_iou = -1, -1.0
                    for g in range(gt_count):
                        if not taken[g] and ious[d][g] > best_iou:
                            best, best_iou = g, ious[d][g]
                    hit = best >= 0 and best_iou >= iou_threshold
                    if hit:
                        taken[best] = True
                    elif ig_iou[d] >= iou_threshold or spared[d]:
                        continue
                    scores.append(score)
                    matched.append(hit)
            aps.append(_average_precision(scores, matched, truth_count))
            if iou_threshold == THRESHOLDS[0]:
                operating = recall_at(scores, matched, truth_count, OPERATING_PRECISION)
                kept = [
                    m for s, m in zip(scores, matched, strict=True) if s >= threshold
                ]
                tp, fp = sum(kept), len(kept) - sum(kept)
        results.append(
            ClassResult(
                name,
                truth_count,
                det_count,
                aps[0],
                sum(aps) / len(aps),
                operating,
                tp,
                fp,
            )
        )
    return results


def summary(results: list[ClassResult]) -> dict:
    """Mean AP50 and AP over the classes with truth boxes."""
    seen = [r for r in results if r.truths > 0]
    if not seen:
        return {"classes": 0, "map50": float("nan"), "map": float("nan")}
    return {
        "classes": len(seen),
        "map50": sum(r.ap50 for r in seen) / len(seen),
        "map": sum(r.ap for r in seen) / len(seen),
    }


def table(results: list[ClassResult]) -> str:
    """The per-class numbers as text, classes with truth first."""
    lines = [f"{'class':<18}{'truth':>6}{'found':>7}{'AP50':>8}{'AP':>8}{'R@P80':>8}"]
    for r in sorted(results, key=lambda r: (-r.truths, r.name)):
        ap50 = f"{r.ap50:.3f}" if r.truths else "-"
        ap = f"{r.ap:.3f}" if r.truths else "-"
        rp = f"{r.recall_p80:.3f}" if r.truths else "-"
        lines.append(
            f"{r.name:<18}{r.truths:>6}{r.detections:>7}{ap50:>8}{ap:>8}{rp:>8}"
        )
    means = summary(results)
    lines.append(
        f"{'mean':<18}{'':>6}{'':>7}{means['map50']:>8.3f}{means['map']:>8.3f}"
        f"  over {means['classes']} class(es) with truth"
    )
    return "\n".join(lines)
