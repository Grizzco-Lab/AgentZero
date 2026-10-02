"""Training augmentation for a few hundred labeled frames.

Every training picture gets, in this order:

- **lower resolution** (with probability ``--degrade``, applied by the
  dataset to each frame as it is read): shrunk and scaled back
  (:func:`degrade`), the detail of a 360p recording or a compressed stream;
- **mosaic** (with probability ``--mosaic``, applied by the dataset): four
  frames shrunk to a quarter each and tiled 2x2, so a picture shows more
  objects, at half scale, in new surroundings;
- **colour**: brightness, contrast, saturation and hue
  (:class:`~torchvision.transforms.v2.RandomPhotometricDistort`), since
  stages and jobs differ in light and ink;
- **zoom out**: the picture on a larger gray canvas, making its objects
  smaller (the D-FINE recipe's ``RandomZoomOut``);
- **crop**: a window keeping at least some objects with an IoU
  (``RandomIoUCrop``), making them larger, then scaled to the training
  size;
- **flip**: left and right swap half the time. Salmon Run's stages are not
  symmetric, but the Salmonids and the HUD's eggs look the same mirrored.

Boxes follow every transform through torchvision's ``tv_tensors``, and
those left smaller than a pixel are dropped.
"""

import torch
from torchvision import tv_tensors
from torchvision.transforms import v2
from torchvision.transforms.v2 import functional as F

FILL = 114
"""Gray of the zoom-out canvas."""

DEGRADE_SCALE = (0.35, 0.75)
"""Range of :func:`degrade`'s shrink factor: a 720p frame down to 250-540
lines, around the 360p of the first sessions."""


def degrade(image: torch.Tensor) -> torch.Tensor:
    """``image`` (``[3, H, W]``) shrunk by a random factor in
    :data:`DEGRADE_SCALE` and scaled back to its size: the detail of a
    lower resolution, boxes unchanged."""
    height, width = image.shape[-2:]
    factor = torch.empty(1).uniform_(*DEGRADE_SCALE).item()
    small = [max(1, round(height * factor)), max(1, round(width * factor))]
    return F.resize(F.resize(image, small, antialias=True), [height, width])


class CropWithBoxes(v2.Transform):
    """``RandomIoUCrop`` only when the picture has boxes (it needs some)."""

    def __init__(self, p: float):
        super().__init__()
        self.crop = v2.RandomIoUCrop(min_scale=0.3, trials=40)
        self.p = p

    def forward(self, sample: dict) -> dict:
        if len(sample["boxes"]) == 0 or torch.rand(1).item() >= self.p:
            return sample
        return v2.SanitizeBoundingBoxes(min_size=1)(self.crop(sample))


def train_transform() -> v2.Transform:
    """The augmentation of one training sample, a dict of ``image``,
    ``boxes`` and ``labels`` (before the final resize)."""
    return v2.Compose(
        [
            v2.RandomPhotometricDistort(p=0.5),
            v2.RandomZoomOut(fill=FILL, side_range=(1.0, 2.0), p=0.3),
            CropWithBoxes(p=0.6),
            v2.RandomHorizontalFlip(p=0.5),
        ]
    )


def mosaic(
    items: list[tuple[tv_tensors.Image, tv_tensors.BoundingBoxes, torch.Tensor]],
    size: int,
) -> tuple[tv_tensors.Image, tv_tensors.BoundingBoxes, torch.Tensor]:
    """Four pictures shrunk to ``size / 2`` square each and tiled 2x2.

    Args:
        items: four ``(image, boxes, labels)``; boxes XYXY in pixels.
        size: side of the mosaic.
    """
    half = size // 2
    canvas = torch.zeros((3, 2 * half, 2 * half), dtype=torch.uint8)
    all_boxes, all_labels = [], []
    for i, (image, boxes, labels) in enumerate(items[:4]):
        image, boxes = (
            F.resize(image, [half, half], antialias=True),
            F.resize(boxes, [half, half]),
        )
        top, left = (i // 2) * half, (i % 2) * half
        canvas[:, top : top + half, left : left + half] = image
        shifted = boxes.as_subclass(torch.Tensor) + torch.tensor(
            [left, top, left, top], dtype=torch.float32
        )
        all_boxes.append(shifted)
        all_labels.append(labels)
    boxes = tv_tensors.BoundingBoxes(
        torch.cat(all_boxes).reshape(-1, 4),
        format="XYXY",
        canvas_size=(2 * half, 2 * half),
    )
    return tv_tensors.Image(canvas), boxes, torch.cat(all_labels)
