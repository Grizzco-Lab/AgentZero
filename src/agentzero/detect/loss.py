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
are given changes. It is installed by :func:`install` on a model, which then
computes it whenever it is called with ``labels``.
"""

import torch
from transformers.loss.loss_d_fine import DFineLoss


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
        criterion = DFineLoss(config).to(device)
        loss_dict = criterion(outputs, labels)
    return sum(loss_dict.values()), loss_dict, auxiliary


def install(model) -> None:
    """Make ``model`` (a ``DFineForObjectDetection``) compute
    :func:`dfine_loss` when called with ``labels``."""
    model.loss_function = dfine_loss
