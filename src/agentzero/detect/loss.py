"""D-FINE's training loss as D-FINE's own code computes it.

transformers' ``DFineForObjectDetectionLoss`` (checked on 5.17) mislays the
decoder's outputs in two ways, and together they leave the queries that
inference reads all but untrained:

- **Denoising queries in the last layer's matching.** In training the decoder
  runs the contrastive denoising queries (noised copies of the ground truth)
  in front of the 300 real ones, and the last layer's outputs reach the
  Hungarian matcher with them still in. A denoising query starts next to its
  ground-truth box, so it wins every match (on 4 training frames: 20 of 20
  boxes); the real queries of the last layer, which are what inference reads,
  are trained as background only. Their scores stayed under 0.1 on the
  frames they were trained on, against 0.75-0.83 for the denoising queries.
- **Layers shifted by one.** In training the decoder puts the pre-decoder
  prediction (``pre_bbox_head``) in front of the stacked logits and boxes
  but not in front of the corners and reference points, so the auxiliary
  outputs pair layer *i*'s scores and boxes with layer *i + 1*'s corners,
  and the second layer's scores and boxes are dropped by ``zip``.

:func:`dfine_loss` follows ``DFINETransformer.forward`` of the original code
(github.com/Peterande/D-FINE): the denoising queries are split off first; the
last layer is the main output, with its corners for the fine-grained
localization (FGL) term; layers 0 to L-2 are auxiliary outputs, each
distilled (DDF) from the last; the pre-decoder prediction and the encoder's
top queries get the classification and box terms; the denoising queries get
the same per layer, matched to their own ground truth. It runs in float32 with
autocast off, as D-FINE keeps its criterion out of mixed precision.

The terms themselves are transformers' (:class:`DFineLoss`): only what they
are given changes, and one thing they do (:class:`PartialLoss`): a target may
hold ``ignore`` regions (``[K, 4]``, centre and size like its boxes), where
a frame has things nobody labeled (the pseudo-boxes' frames,
:mod:`agentzero.detect.pseudo`). A query whose predicted box covers at
least :data:`COVER` of a region's area, and that no ground truth matched,
is not pushed towards background (the classification term's negative weight
is zero there); everywhere else background stays background. It is
installed by :func:`install` on a model, which then computes it whenever it
is called with ``labels``.

An ignore region spares only the classes it may be (``ignore_spare``): a
Chum nobody boxed spares the class chum, so calling it a Steelhead is still
a false detection (sparing every class there let the bosses' classes spread
over the lesser Salmonids and the stage's crates).
"""

import torch
import torch.nn.functional as F
from torchvision.ops import box_convert
from transformers.loss.loss_d_fine import DFineLoss
from transformers.loss.loss_for_object_detection import box_iou

COVER = 0.5
"""Share of an ignore region's area a predicted box must cover to be
spared the background term."""


def coverage(boxes: torch.Tensor, regions: torch.Tensor) -> torch.Tensor:
    """Bool ``[Q, K]``: whether each of ``boxes`` (``[Q, 4]``) covers at
    least :data:`COVER` of the area of each of ``regions`` (``[K, 4]``),
    both centre and size."""
    a = box_convert(boxes, "cxcywh", "xyxy")
    b = box_convert(regions, "cxcywh", "xyxy")
    low = torch.maximum(a[:, None, :2], b[None, :, :2])
    high = torch.minimum(a[:, None, 2:], b[None, :, 2:])
    inter = (high - low).clamp(min=0).prod(-1)
    area = (b[:, 2:] - b[:, :2]).prod(-1).clamp(min=1e-9)
    return inter / area >= COVER


def covered(boxes: torch.Tensor, regions: torch.Tensor) -> torch.Tensor:
    """Bool ``[Q]``: which of ``boxes`` cover one of ``regions``
    (:func:`coverage`)."""
    if not len(regions):
        return torch.zeros(len(boxes), dtype=torch.bool, device=boxes.device)
    return coverage(boxes, regions).any(1)


def spared(boxes: torch.Tensor, target: dict, classes: int) -> torch.Tensor:
    """Bool ``[Q, classes]``: the classes whose background term each of
    ``boxes`` is spared, those of the ignore regions it covers (a
    target's ``ignore`` and ``ignore_spare``; every class where a region
    has no ``ignore_spare``)."""
    regions = target.get("ignore")
    if regions is None or not len(regions):
        return torch.zeros((len(boxes), classes), dtype=torch.bool, device=boxes.device)
    which = target.get("ignore_spare")
    if which is None:
        which = torch.ones(
            (len(regions), classes), dtype=torch.bool, device=boxes.device
        )
    cover = coverage(boxes, regions).float()
    return (cover @ which.float()) > 0


class PartialLoss(DFineLoss):
    """:class:`DFineLoss` with ignore regions (see the module)."""

    def loss_labels_vfl(self, outputs, targets, indices, num_boxes, log=True):
        """Transformers' varifocal term (``RTDetrLoss.loss_labels_vfl``,
        checked on 5.17) with the negative weight of an unmatched query set
        to zero for the classes of the ignore regions it covers."""
        if not any(len(t.get("ignore", ())) for t in targets):
            return super().loss_labels_vfl(outputs, targets, indices, num_boxes, log)
        idx = self._get_source_permutation_idx(indices)
        src_boxes = outputs["pred_boxes"][idx]
        target_boxes = torch.cat(
            [t["boxes"][i] for t, (_, i) in zip(targets, indices, strict=True)]
        )
        ious, _ = box_iou(
            box_convert(src_boxes.detach(), "cxcywh", "xyxy"),
            box_convert(target_boxes, "cxcywh", "xyxy"),
        )
        ious = torch.diag(ious)
        src_logits = outputs["logits"]
        dtype = src_logits.dtype
        target_classes = torch.full(
            src_logits.shape[:2],
            self.num_classes,
            dtype=torch.int64,
            device=src_logits.device,
        )
        target_classes[idx] = torch.cat(
            [t["class_labels"][i] for t, (_, i) in zip(targets, indices, strict=True)]
        )
        target = F.one_hot(target_classes, num_classes=self.num_classes + 1)[..., :-1]
        target_score = torch.zeros_like(target_classes, dtype=dtype)
        target_score[idx] = ious.to(dtype)
        target_score = target_score.unsqueeze(-1) * target
        pred_score = F.sigmoid(src_logits.detach())
        negative = self.alpha * pred_score.pow(self.gamma) * (1 - target)
        spare = torch.stack(
            [
                spared(boxes.detach(), t, self.num_classes)
                for boxes, t in zip(outputs["pred_boxes"], targets, strict=True)
            ]
        )
        spare[idx] = False
        negative = negative * ~spare
        weight = (negative + target_score).to(dtype)
        loss = F.binary_cross_entropy_with_logits(
            src_logits, target_score, weight=weight, reduction="none"
        )
        loss = loss.mean(1).sum() * src_logits.shape[1] / num_boxes
        return {"loss_vfl": loss}


def _layer(logits, boxes, corners=None, refs=None, teacher=None) -> dict:
    """One output for the criterion; ``teacher`` is the last layer's
    ``(corners, logits)`` to distill from (itself for the last layer, whose
    distillation term is then zero)."""
    out = {"logits": logits, "pred_boxes": boxes}
    if corners is not None:
        out |= {"pred_corners": corners, "ref_points": refs}
        out |= {"teacher_corners": teacher[0], "teacher_logits": teacher[1]}
    return out


def _stack(logits, boxes, corners, refs) -> tuple[dict | None, list[dict]]:
    """The pre-decoder output (when there is one) and the decoder layers'
    outputs, first to last, from stacked ``[B, layer, query, ...]`` tensors.
    In training ``logits`` and ``boxes`` hold one entry more than the
    decoder has layers: the pre-decoder prediction, first."""
    layers = corners.shape[1]
    pre = None
    if logits.shape[1] == layers + 1:
        pre = _layer(logits[:, 0], boxes[:, 0])
        logits, boxes = logits[:, 1:], boxes[:, 1:]
    teacher = (corners[:, -1], logits[:, -1])
    outputs = [
        _layer(logits[:, i], boxes[:, i], corners[:, i], refs[:, i], teacher)
        for i in range(layers)
    ]
    return pre, outputs


def dfine_loss(
    logits,
    labels,
    device,
    pred_boxes,
    config,
    outputs_class=None,
    outputs_coord=None,
    enc_topk_logits=None,
    enc_topk_bboxes=None,
    denoising_meta_values=None,
    predicted_corners=None,
    initial_reference_points=None,
    **kwargs,
):
    """D-FINE's loss, with the signature of transformers'
    ``DFineForObjectDetectionLoss`` (``logits`` and ``pred_boxes``, the last
    layer's with the denoising queries in, are not used: the stacked outputs
    hold them).

    Returns:
        ``(loss, loss_dict, auxiliary_outputs)``.
    """
    with torch.autocast(torch.device(device).type, enabled=False):
        logits_all = outputs_class.float()
        boxes_all = outputs_coord.float().clamp(0, 1)
        corners = predicted_corners.float()
        refs = initial_reference_points.float()
        dn = None
        if denoising_meta_values is not None:
            split = denoising_meta_values["dn_num_split"]
            dn_logits, logits_all = logits_all.split(split, dim=2)
            dn_boxes, boxes_all = boxes_all.split(split, dim=2)
            dn_corners, corners = corners.split(split, dim=2)
            dn_refs, refs = refs.split(split, dim=2)
            dn = _stack(dn_logits, dn_boxes, dn_corners, dn_refs)
        pre, layers = _stack(logits_all, boxes_all, corners, refs)

        outputs = dict(layers[-1])
        auxiliary = []
        if config.auxiliary_loss:
            auxiliary = layers[:-1] + ([pre] if pre else [])
            auxiliary.append(
                _layer(enc_topk_logits.float(), enc_topk_bboxes.float().clamp(0, 1))
            )
            outputs["auxiliary_outputs"] = auxiliary
            if dn is not None:
                dn_pre, dn_layers = dn
                outputs["dn_auxiliary_outputs"] = dn_layers + (
                    [dn_pre] if dn_pre else []
                )
                outputs["denoising_meta_values"] = denoising_meta_values
        criterion = PartialLoss(config).to(device)
        loss_dict = criterion(outputs, labels)
    return sum(loss_dict.values()), loss_dict, auxiliary


def install(model) -> None:
    """Make ``model`` (a ``DFineForObjectDetection``) compute
    :func:`dfine_loss` when called with ``labels``."""
    model.loss_function = dfine_loss
