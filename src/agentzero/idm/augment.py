"""Training augmentation that keeps the motion between frames intact.

The IDM reads the controller from how the picture changes between frames, so
every clip gets one draw of each transform, applied alike to all of its
frames:

- **colour**: brightness, contrast and saturation, each scaled by up to
  :data:`COLOUR` either way (lighting and ink colours differ between stages
  and jobs);
- **crop**: a window of :data:`MIN_CROP` to 1 of the frame's width and
  height (same aspect), anywhere in the frame, scaled back to full size.
  Motion in pixels grows by the zoom, so the clip's camera turn fit does
  too;
- **flip**: with probability :data:`FLIP`, left and right swap. The
  controller mirrors with it: gyro yaw and roll change sign (pitch does
  not), both sticks' x mirror around :data:`~agentzero.idm.actions.STICK_CENTER`
  (walking and turning go the other way; the stick bins are symmetric
  around it) and with them the sideways camera turn. Buttons keep their
  meaning (ZR still shoots), and the HUD's text reads backwards, which
  does not matter for the controller.

Everything runs on the GPU, one clip at a time, on uint8 frames.
"""

import torch
from torch.nn import functional as F

from agentzero.idm.actions import STICK_CENTER

COLOUR = 0.2
"""Largest relative change of brightness, contrast and saturation."""

MIN_CROP = 0.85
"""Smallest crop, as a fraction of the frame's width and height."""

FLIP = 0.5
"""Chance of mirroring a clip."""


def augment(batch: dict, generator: torch.Generator | None = None) -> dict:
    """A randomly augmented copy of a training batch.

    Args:
        batch: ``frames`` uint8 ``[B, T, 3, H, W]``, ``sticks`` ``[B, T, 4]``
            and ``gyro`` ``[B, T, 3]``, and optionally ``turn_coef``
            ``[B, 3]`` (see :func:`agentzero.idm.actions.turn`).
        generator: random numbers (on the batch's device).

    Returns:
        The batch with those keys replaced (the others are shared).
    """
    frames = batch["frames"]
    device = frames.device
    b, _, _, h, w = frames.shape

    def uniform(low: float, high: float, size=(b,)) -> torch.Tensor:
        return low + (high - low) * torch.rand(size, generator=generator, device=device)

    flip = uniform(0, 1) < FLIP
    crop = uniform(MIN_CROP, 1.0)
    colour = uniform(1 - COLOUR, 1 + COLOUR, (b, 3))  # brightness, contrast, saturation
    corner = uniform(0, 1, (b, 2))
    # Half precision on the GPU: a 64-frame clip at 360p takes 88 MB a copy
    dtype = torch.float16 if device.type == "cuda" else torch.float32
    out = []
    for i in range(b):
        x = frames[i].to(dtype)  # [T, 3, H, W]
        ch, cw = round(h * crop[i].item()), round(w * crop[i].item())
        top = int(corner[i, 0].item() * (h - ch))
        left = int(corner[i, 1].item() * (w - cw))
        x = x[..., top : top + ch, left : left + cw]
        if (ch, cw) != (h, w):
            x = F.interpolate(x, (h, w), mode="bilinear", align_corners=False)
        if flip[i]:
            x = x.flip(-1)
        brightness, contrast, saturation = colour[i].to(dtype)
        x = x * brightness
        mean = x.float().mean().to(dtype)
        x = (x - mean) * contrast + mean
        grey = x.mean(1, keepdim=True)
        x = (x - grey) * saturation + grey
        out.append(x.clamp_(0, 255).round_().to(torch.uint8))

    sign = torch.where(flip, -1.0, 1.0)[:, None]  # [B, 1]
    gyro = batch["gyro"].clone()
    gyro[..., 0] *= sign
    gyro[..., 2] *= sign
    sticks = batch["sticks"].clone().float()
    for axis in (0, 2):
        offset = sticks[..., axis] - STICK_CENTER
        sticks[..., axis] = STICK_CENTER + offset * sign
    result = dict(batch) | {"frames": torch.stack(out), "gyro": gyro, "sticks": sticks}
    if "turn_coef" in batch:
        result["turn_coef"] = batch["turn_coef"] * (1 / crop)[:, None]
    return result
