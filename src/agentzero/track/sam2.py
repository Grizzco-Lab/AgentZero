"""Follow boxes through a video with SAM 2.1 (tiny), frame by frame.

SAM 2 segments an object given a box on one frame, then keeps segmenting it
on the following frames from a memory of the last few. It runs here in its
streaming mode: frames are decoded a chunk at a time with torchcodec and fed
one by one, forward or backward in time, so memory stays bounded however
long the stretch. Each object's box on a frame is its mask's bounding box
(``fit="mask"``) or that box grown by the margins the person's box had
around the mask on the prompted frame (``fit="prompt"``, :func:`fitted`: the
mask holds what shows, a Goldie's head above the ink, a player without the
weapon, where people box the whole thing), and its score SAM 2's object
presence probability.

An object is dropped (lost) at the first frame where

- its score falls below ``min_score``,
- its mask is empty, or
- its box grows or shrinks by more than :data:`MAX_JUMP` times its area on
  the previous frame, which on Salmon Run footage usually means the mask
  leaked onto a neighbour or an ink splash rather than real motion.

It is not picked up again later. The GPU is used when it has enough free
memory for the request (:func:`choose_device`), otherwise the CPU; both run
the model in bfloat16 where the hardware supports it.
"""

import threading
import time
from collections import OrderedDict
from collections.abc import Callable, Generator, Iterator
from dataclasses import dataclass
from pathlib import Path

import torch
import torch.nn.functional as F
from torchcodec.decoders import VideoDecoder

MODEL = "facebook/sam2.1-hiera-tiny"
"""Checkpoint on the Hugging Face hub (Apache-2.0), in transformers' format."""

CHUNK = 16
"""Frames decoded at a time."""

KEEP_OUTPUTS = 16
"""Past frames whose per-object outputs are kept: SAM 2 reads memories of the
last 7 and object pointers of the last 16."""

MAX_JUMP = 3.0
"""Largest change of a box's area from one frame to the next."""

MASK_HEIGHT = 720
"""Masks are scaled to at most this height before boxes are measured."""

GIB = 1 << 30

GPU_BASE_GIB = 1.0
"""GPU memory a request needs besides its objects: weights, one frame's
image features and the working memory of the network."""

GPU_OBJECT_GIB = 0.05
"""GPU memory per followed object: its memories of the last frames."""


@dataclass
class Prompt:
    """A box to follow: top-left corner and size as fractions of the frame."""

    id: int
    x: float
    y: float
    w: float
    h: float


def frame_order(start: int, count: int, direction: str, total: int) -> list[int]:
    """Frames visited: ``start``, then up to ``count`` more forward (towards
    the end of the video) or backward, within ``[0, total)``."""
    if direction == "forward":
        return list(range(start, min(total - 1, start + count) + 1))
    if direction == "backward":
        return list(range(start, max(0, start - count) - 1, -1))
    raise ValueError(f"direction must be forward or backward, not {direction!r}")


def box_of_mask(mask: torch.Tensor) -> tuple[float, float, float, float] | None:
    """Bounding box ``(x, y, w, h)`` of a boolean ``[H, W]`` mask as fractions
    of its size; ``None`` if the mask is empty."""
    rows = torch.nonzero(mask.any(dim=1)).flatten()
    if len(rows) == 0:
        return None
    cols = torch.nonzero(mask.any(dim=0)).flatten()
    height, width = mask.shape
    top, bottom = rows[0].item(), rows[-1].item() + 1
    left, right = cols[0].item(), cols[-1].item() + 1
    return (left / width, top / height, (right - left) / width, (bottom - top) / height)


def jumped(before: tuple[float, ...], after: tuple[float, ...]) -> bool:
    """Whether a box's area changed by more than :data:`MAX_JUMP` times."""
    a = before[2] * before[3]
    b = after[2] * after[3]
    return a > 0 and b > 0 and max(a / b, b / a) > MAX_JUMP


def margins(
    prompt: tuple[float, ...], mask: tuple[float, ...]
) -> tuple[float, float, float, float]:
    """How far a person's box reaches past SAM 2's mask box on the prompted
    frame, on each side (left, top, right, bottom), in widths and heights
    of the mask box; negative where the box lies inside the mask's."""
    px, py, pw, ph = prompt
    mx, my, mw, mh = mask
    return (
        (mx - px) / mw,
        (my - py) / mh,
        (px + pw - mx - mw) / mw,
        (py + ph - my - mh) / mh,
    )


def fitted(
    mask: tuple[float, ...], margin: tuple[float, float, float, float]
) -> tuple[float, float, float, float]:
    """A mask box grown by the prompt's :func:`margins`, so the followed box
    keeps the extent the person drew (a Goldie's body under ink, a weapon
    beside a player) while the mask moves and scales; clipped to the
    frame."""
    mx, my, mw, mh = mask
    left, top, right, bottom = margin
    x0 = max(0.0, mx - left * mw)
    y0 = max(0.0, my - top * mh)
    x1 = min(1.0, mx + mw + right * mw)
    y1 = min(1.0, my + mh + bottom * mh)
    return (x0, y0, max(0.0, x1 - x0), max(0.0, y1 - y0))


def gpu_need_bytes(objects: int) -> int:
    """GPU memory a request with ``objects`` objects is expected to use."""
    return int((GPU_BASE_GIB + GPU_OBJECT_GIB * objects) * GIB)


def choose_device(
    requested: str, free_bytes: int | None, objects: int
) -> tuple[str, str]:
    """The device to run on and why.

    Args:
        requested: ``auto``, ``cuda`` or ``cpu``.
        free_bytes: free GPU memory, ``None`` without a CUDA GPU.
        objects: objects to follow.
    """
    if requested == "cpu":
        return "cpu", "CPU asked for"
    if free_bytes is None:
        return "cpu", "no CUDA GPU"
    need = gpu_need_bytes(objects)
    free = f"{free_bytes / GIB:.1f} GiB free"
    if requested == "cuda" or free_bytes >= need:
        return "cuda", free
    return "cpu", f"GPU busy: {free}, {need / GIB:.1f} GiB needed"


def cpu_has_bf16() -> bool:
    """Whether the CPU computes in bfloat16 natively (AVX-512 BF16 or AMX)."""
    try:
        flags = Path("/proc/cpuinfo").read_text()
    except OSError:
        return False
    return "avx512_bf16" in flags or "amx_bf16" in flags


def free_gpu_bytes() -> int | None:
    """Free memory on the first CUDA GPU, as the driver sees it (other
    processes included); ``None`` without one."""
    if not torch.cuda.is_available():
        return None
    free, _total = torch.cuda.mem_get_info(0)
    return free


class Tracker:
    """SAM 2 loaded once per device, and the videos opened last.

    One request runs at a time; :attr:`busy` tells whether one does.
    """

    def __init__(self, name: str = MODEL, fit: str = "mask"):
        self.name = name
        self.fit = fit
        """``mask``: each frame's box is its mask's; ``prompt``: the mask's
        box grown by the prompt's :func:`margins` (:func:`fitted`)."""
        self.models: dict[str, torch.nn.Module] = {}
        self.processor = None
        self.decoders: OrderedDict[str, VideoDecoder] = OrderedDict()
        self.lock = threading.Lock()
        self.busy = False

    def status(self) -> dict:
        """The model, loaded devices, free GPU memory and whether busy."""
        free = free_gpu_bytes()
        return {
            "model": self.name,
            "fit": self.fit,
            "loaded": sorted(self.models),
            "cuda": torch.cuda.is_available(),
            "gpu_free_gib": None if free is None else round(free / GIB, 2),
            "cpu_bf16": cpu_has_bf16(),
            "busy": self.busy,
        }

    def dtype(self, device: str) -> torch.dtype:
        """bfloat16 on the GPU and on CPUs that support it, else float32."""
        return torch.bfloat16 if device == "cuda" or cpu_has_bf16() else torch.float32

    def model(self, device: str) -> tuple[torch.nn.Module, float | None]:
        """The network on ``device``, and its load time in ms if just loaded."""
        from transformers import Sam2VideoModel, Sam2VideoProcessor

        if device in self.models:
            return self.models[device], None
        started = time.perf_counter()
        if self.processor is None:
            self.processor = Sam2VideoProcessor.from_pretrained(self.name)
        model = Sam2VideoModel.from_pretrained(self.name)
        model = model.to(device, dtype=self.dtype(device)).eval()
        self.models[device] = model
        return model, (time.perf_counter() - started) * 1000

    def decoder(self, video: str) -> VideoDecoder:
        """A decoder of ``video``; the last two opened are kept."""
        if video in self.decoders:
            self.decoders.move_to_end(video)
        else:
            self.decoders[video] = VideoDecoder(video)
            while len(self.decoders) > 2:
                self.decoders.popitem(last=False)
        return self.decoders[video]

    def frames(self, decoder: VideoDecoder, order: list[int]) -> Iterator[torch.Tensor]:
        """Frames ``order`` (consecutive, either way) as ``[C, H, W]`` uint8,
        decoded :data:`CHUNK` at a time."""
        for i in range(0, len(order), CHUNK):
            part = order[i : i + CHUNK]
            low, high = min(part), max(part)
            batch = decoder.get_frames_in_range(low, high + 1).data
            for n in part:
                yield batch[n - low]

    def track(
        self,
        video: str,
        start: int,
        count: int,
        prompts: list[Prompt],
        direction: str = "forward",
        min_score: float = 0.5,
        device: str = "auto",
        stop: Callable[[], bool] = lambda: False,
    ) -> Iterator[dict]:
        """Follow ``prompts``, boxed on frame ``start``, over ``count`` more
        frames. Yields one message per step:

        - ``{"type": "start", "device", "reason", "dtype", "model", "load_ms",
          "frames"}``: before the first frame; ``frames`` is how many
          follow the start frame
        - ``{"type": "frame", "frame", "ms", "boxes": [{"id", "x", "y", "w",
          "h", "score"}], "lost": [{"id", "reason"}]}`` for each following
          frame, with the objects still followed and those lost there
        - ``{"type": "end", "frames", "ms_per_frame", "reason"}``

        Stops early when every object is lost or ``stop()`` says so.
        """
        if not prompts:
            raise ValueError("no boxes to follow")
        if len({p.id for p in prompts}) != len(prompts):
            raise ValueError("box ids must differ")
        decoder = self.decoder(video)
        total = decoder.metadata.num_frames or 0
        if not 0 <= start < total:
            raise ValueError(f"no frame {start} in a video of {total}")
        order = frame_order(start, count, direction, total)
        device, reason = choose_device(device, free_gpu_bytes(), len(prompts))
        model, load_ms = self.model(device)
        dtype = self.dtype(device)
        yield {
            "type": "start",
            "device": device,
            "reason": reason,
            "dtype": str(dtype).removeprefix("torch."),
            "model": self.name,
            "load_ms": None if load_ms is None else round(load_ms),
            "frames": len(order) - 1,
        }

        times: list[float] = []
        try:
            reason = yield from self.follow(
                model, decoder, order, prompts, device, min_score, stop, times
            )
        finally:
            if device == "cuda":
                # The GPU is shared (training runs there too): give back what
                # the request held, keeping only the weights
                torch.cuda.empty_cache()
        yield {
            "type": "end",
            "frames": len(times),
            "ms_per_frame": round(sum(times) / len(times) * 1000, 1) if times else None,
            "reason": reason,
        }

    def follow(
        self,
        model: torch.nn.Module,
        decoder: VideoDecoder,
        order: list[int],
        prompts: list[Prompt],
        device: str,
        min_score: float,
        stop: Callable[[], bool],
        times: list[float],
    ) -> Generator[dict, None, str]:
        """The ``frame`` messages of :meth:`track`; appends each frame's time
        in seconds to ``times`` and returns why it ended."""
        processor = self.processor
        dtype = self.dtype(device)
        session = processor.init_video_session(inference_device=device, dtype=dtype)
        ids = [p.id for p in prompts]
        followed = {p.id: (p.x, p.y, p.w, p.h) for p in prompts}
        height = decoder.metadata.height
        width = decoder.metadata.width
        scale = min(1.0, MASK_HEIGHT / height)
        mask_size = (round(height * scale), round(width * scale))
        with torch.inference_mode():
            for step, frame in enumerate(self.frames(decoder, order)):
                began = time.perf_counter()
                inputs = processor(images=frame, device=device, return_tensors="pt")
                if step == 0:
                    processor.add_inputs_to_inference_session(
                        session,
                        frame_idx=0,
                        obj_ids=ids,
                        input_boxes=[
                            [
                                [
                                    p.x * width,
                                    p.y * height,
                                    (p.x + p.w) * width,
                                    (p.y + p.h) * height,
                                ]
                                for p in prompts
                            ]
                        ],
                        original_size=inputs.original_sizes[0],
                    )
                output = model(
                    inference_session=session,
                    frame_idx=step,
                    frame=inputs.pixel_values[0].to(dtype),
                )
                forget(session, step)
                masks = (
                    F.interpolate(
                        output.pred_masks.float(),
                        size=mask_size,
                        mode="bilinear",
                        align_corners=False,
                    )[:, 0]
                    > 0
                ).cpu()
                scores = (
                    torch.sigmoid(output.object_score_logits.float()).flatten().cpu()
                )
                if step == 0:
                    # Sizes are compared with SAM 2's own mask on the prompted
                    # frame, which is often tighter than a box drawn by hand
                    for index, obj in enumerate(output.object_ids):
                        followed[obj] = box_of_mask(masks[index]) or followed[obj]
                    drawn = {
                        p.id: margins((p.x, p.y, p.w, p.h), followed[p.id])
                        for p in prompts
                    }
                    continue
                boxes, lost = [], []
                for index, obj in enumerate(output.object_ids):
                    if obj not in followed:
                        continue
                    score = float(scores[index])
                    box = box_of_mask(masks[index])
                    why = None
                    if score < min_score:
                        why = "low score"
                    elif box is None:
                        why = "gone"
                    elif jumped(followed[obj], box):
                        why = "jumped"
                    if why:
                        del followed[obj]
                        lost.append(
                            {"id": obj, "reason": why, "score": round(score, 3)}
                        )
                        continue
                    followed[obj] = box
                    if self.fit == "prompt":
                        box = fitted(box, drawn[obj])
                    x, y, w, h = box
                    boxes.append(
                        {
                            "id": obj,
                            "x": round(x, 5),
                            "y": round(y, 5),
                            "w": round(w, 5),
                            "h": round(h, 5),
                            "score": round(score, 3),
                        }
                    )
                if device == "cuda":
                    torch.cuda.synchronize()
                times.append(time.perf_counter() - began)
                yield {
                    "type": "frame",
                    "frame": order[step],
                    "ms": round(times[-1] * 1000, 1),
                    "boxes": boxes,
                    "lost": lost,
                }
                if not followed:
                    return "every object lost"
                if stop():
                    return "stopped"
        return "done"


def forget(session, step: int) -> None:
    """Drop what SAM 2 no longer reads: frames before ``step`` and per-object
    outputs older than :data:`KEEP_OUTPUTS` frames (the prompted frame's
    outputs are kept apart and stay)."""
    session.processed_frames.pop(step - 1, None)
    old = step - KEEP_OUTPUTS - 1
    if old > 0:
        for outputs in session.output_dict_per_obj.values():
            outputs["non_cond_frame_outputs"].pop(old, None)
