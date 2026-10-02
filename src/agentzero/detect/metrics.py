"""Average precision per class, COCO style, without pycocotools.

For each class and IoU threshold, the detections of all pictures are sorted
by score and matched greedily to the unmatched truth box of highest IoU
above the threshold; precision is interpolated (monotone from the right)
and sampled at 101 recall points. ``AP50`` is the threshold 0.5, ``AP`` the
mean over 0.5 to 0.95 in steps of 0.05. A detection that matches no truth
but an ignored region of its class (an unreviewed model box) at the
threshold counts neither way, like COCO's crowd regions.
"""

from dataclasses import dataclass

import torch
from torchvision.ops import box_iou

THRESHOLDS = [0.5 + 0.05 * i for i in range(10)]
RECALLS = torch.linspace(0, 1, 101)


@dataclass
class ClassResult:
    """One class's numbers."""

    name: str
    truths: int
    detections: int
    ap50: float
    ap: float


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
    ignores: list[list[tuple[int, list[float]]]] | None = None,
) -> list[ClassResult]:
    """AP per class over pictures.

    Args:
        detections: per picture, ``(class index, score, xyxy)``.
        truths: per picture, ``(class index, xyxy)``.
        classes: names by index.
        ignores: per picture, ``(class index, xyxy)`` of regions where an
            unmatched detection is not counted.
    """
    if ignores is None:
        ignores = [[] for _ in truths]
    results = []
    for c, name in enumerate(classes):
        truth_count = sum(1 for picture in truths for k, _ in picture if k == c)
        det_count = sum(1 for picture in detections for k, _, _ in picture if k == c)
        aps = []
        for threshold in THRESHOLDS:
            scores, matched = [], []
            for dets, gts, igs in zip(detections, truths, ignores, strict=True):
                dets = sorted((d for d in dets if d[0] == c), key=lambda d: -d[1])
                gt_boxes = torch.tensor([b for k, b in gts if k == c]).reshape(-1, 4)
                ig_boxes = torch.tensor([b for k, b in igs if k == c]).reshape(-1, 4)
                taken = torch.zeros(len(gt_boxes), dtype=torch.bool)
                for _, score, box in dets:
                    hit = False
                    if len(gt_boxes):
                        ious = box_iou(torch.tensor([box]), gt_boxes)[0]
                        ious[taken] = -1
                        best = int(ious.argmax())
                        if ious[best] >= threshold:
                            taken[best] = True
                            hit = True
                    ignored = (
                        not hit
                        and len(ig_boxes) > 0
                        and box_iou(torch.tensor([box]), ig_boxes).max() >= threshold
                    )
                    if ignored:
                        continue
                    scores.append(score)
                    matched.append(hit)
            aps.append(_average_precision(scores, matched, truth_count))
        results.append(
            ClassResult(name, truth_count, det_count, aps[0], sum(aps) / len(aps))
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
    lines = [f"{'class':<18}{'truth':>6}{'found':>7}{'AP50':>8}{'AP':>8}"]
    for r in sorted(results, key=lambda r: (-r.truths, r.name)):
        ap50 = f"{r.ap50:.3f}" if r.truths else "-"
        ap = f"{r.ap:.3f}" if r.truths else "-"
        lines.append(f"{r.name:<18}{r.truths:>6}{r.detections:>7}{ap50:>8}{ap:>8}")
    means = summary(results)
    lines.append(
        f"{'mean':<18}{'':>6}{'':>7}{means['map50']:>8.3f}{means['map']:>8.3f}"
        f"  over {means['classes']} class(es) with truth"
    )
    return "\n".join(lines)
