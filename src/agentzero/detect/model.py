"""D-FINE, the detector, and its use on frames.

**Why D-FINE.** Of the Apache-2.0 detectors in transformers (RT-DETR,
RT-DETRv2, D-FINE) and YOLOX, D-FINE-S is the best fit for a few hundred
frames at 640 px on a 12 GB GPU:

- D-FINE (Peng et al., 2024) is RT-DETRv2's successor from the same line:
  the same HGNetv2 backbone and hybrid encoder, but the boxes are refined
  as distributions over edge offsets (FDR) with self-distillation between
  decoder layers (GO-LSD), which gives it about 2 AP more than RT-DETRv2
  at the same size, and a faster convergence, which is what tiny data
  needs;
- the ``obj2coco`` checkpoints were pretrained on Objects365 (365 classes,
  much closer to Salmonids and eggs than COCO's 80) and then COCO, and
  the paper shows that pretraining lifting small models most;
- the S size (10M parameters, 25 GFLOPs at 640) trains at batch 8 in
  float32 in about 5 GB, and runs a 640 px frame in about 12 ms on the RTX
  4070 SUPER, so the studio can call it frame by frame;
- like every DETR it needs no anchors and no NMS to tune, and its output is
  a plain ``(logits, boxes)``; the loss is transformers' terms, given the
  decoder's outputs as D-FINE's own code does (:mod:`agentzero.detect.loss`:
  transformers' own wiring leaves the queries inference reads untrained);
- YOLOX is Apache-2.0 too, but lives in its own repository with mmcv-era
  dependencies rather than a pip package, and Ultralytics' YOLO is AGPL.

The classification head is re-initialized for our classes (the boxes keep
their pretrained weights). Pictures go in as RGB floats in ``[0, 1]`` at
:data:`SIZE` x :data:`SIZE`, no mean/std normalization, as its
``preprocessor_config.json`` says.
"""

import json
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from torchcodec.decoders import VideoDecoder
from transformers import DFineForObjectDetection

from agentzero.detect import loss
from agentzero.track.sam2 import GIB, free_gpu_bytes

MODEL = "ustc-community/dfine-small-obj2coco"
"""Checkpoint on the Hugging Face hub (Apache-2.0), in transformers' format:
D-FINE-S pretrained on Objects365, then fine-tuned on COCO."""

SIZE = 640
"""Side of the square picture the network sees."""

TOP_K = 100
"""Most boxes kept per frame before the score threshold."""

GPU_GIB = 1.0
"""GPU memory a request needs: weights, one chunk of frames, activations."""

CHUNK = 8
"""Frames decoded and run at a time."""


def choose_device(requested: str, free_bytes: int | None) -> tuple[str, str]:
    """The device to run on and why, like the tracker's: the GPU when asked
    for or when it has :data:`GPU_GIB` free, else the CPU.

    Args:
        requested: ``auto``, ``cuda`` or ``cpu``.
        free_bytes: free GPU memory, ``None`` without a CUDA GPU.
    """
    if requested == "cpu":
        return "cpu", "CPU asked for"
    if free_bytes is None:
        return "cpu", "no CUDA GPU"
    free = f"{free_bytes / GIB:.1f} GiB free"
    if requested == "cuda" or free_bytes >= GPU_GIB * GIB:
        return "cuda", free
    return "cpu", f"GPU busy: {free}, {GPU_GIB:.1f} GiB needed"


def use_tf32() -> None:
    """Let float32 matrix products and convolutions use the GPU's TF32 units
    (inputs rounded to 10 bits of mantissa, sums in float32): the training
    and inference precision."""
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True


def load_model(
    source: str | Path, classes: list[str] | None = None
) -> DFineForObjectDetection:
    """The detector from a trained run folder (``best``, with our classes
    in its config), or from a hub checkpoint with a fresh head for
    ``classes``; either way computing D-FINE's own loss in training
    (:mod:`agentzero.detect.loss`)."""
    source = str(source)
    if Path(source).is_dir():
        model = DFineForObjectDetection.from_pretrained(source)
    elif classes is None:
        raise ValueError(f"{source} is not a trained run; classes are needed")
    else:
        model = DFineForObjectDetection.from_pretrained(
            source,
            id2label=dict(enumerate(classes)),
            label2id={name: i for i, name in enumerate(classes)},
            ignore_mismatched_sizes=True,
        )
    loss.install(model)
    return model


def model_classes(model: DFineForObjectDetection) -> list[str]:
    """Class names of a model, in label order."""
    id2label = model.config.id2label
    return [id2label[i] for i in range(len(id2label))]


def prepare(frames: torch.Tensor, size: int = SIZE) -> torch.Tensor:
    """uint8 ``[B, 3, H, W]`` frames to the network's float input."""
    frames = frames.to(torch.float32) / 255.0
    if frames.shape[-2:] != (size, size):
        frames = F.interpolate(
            frames, size=(size, size), mode="bilinear", antialias=True
        )
    return frames


@torch.no_grad()
def postprocess(
    logits: torch.Tensor,
    pred_boxes: torch.Tensor,
    classes: list[str],
    min_score: float,
    top_k: int = TOP_K,
) -> list[list[dict]]:
    """Boxes in the label format (``class``, ``x``, ``y``, ``w``, ``h`` as
    fractions from the top-left, ``by: model``, ``score``) per frame.

    Like the DETR post-processing: every (query, class) pair scores with a
    sigmoid, the ``top_k`` best are kept, then those under ``min_score``
    dropped. No NMS: the matching in training makes the queries disjoint.
    """
    scores = logits.sigmoid()
    batch, queries, count = scores.shape
    top = scores.reshape(batch, -1).topk(min(top_k, queries * count), dim=1)
    query, cls = top.indices // count, top.indices % count
    boxes = pred_boxes.gather(1, query.unsqueeze(-1).expand(-1, -1, 4))
    results = []
    for b in range(batch):
        found = []
        for score, c, (cx, cy, w, h) in zip(
            top.values[b].tolist(), cls[b].tolist(), boxes[b].tolist(), strict=True
        ):
            if score < min_score:
                break
            x, y = max(0.0, cx - w / 2), max(0.0, cy - h / 2)
            w, h = min(1.0, cx + w / 2) - x, min(1.0, cy + h / 2) - y
            if w <= 0 or h <= 0:
                continue
            found.append(
                {
                    "class": classes[c],
                    "x": round(x, 5),
                    "y": round(y, 5),
                    "w": round(w, 5),
                    "h": round(h, 5),
                    "by": "model",
                    "score": round(score, 3),
                }
            )
        results.append(found)
    return results


class Detector:
    """A trained detector, loaded once, run on frames or on a stretch of a
    video."""

    def __init__(self, source: str | Path):
        self.source = str(source)
        self.model: DFineForObjectDetection | None = None
        self.device: str | None = None
        self.classes: list[str] = []
        self.busy = False
        self.loaded_ms: float | None = None
        # train.json sits next to the run's best/ and last/ folders
        self.info = {}
        for folder in (Path(self.source), Path(self.source).parent):
            info = folder / "train.json"
            if info.is_file():
                self.info = json.loads(info.read_text())
                break

    def load(self, device: str) -> float:
        """Load (or move) the model to ``device``; returns the time in ms."""
        started = time.perf_counter()
        use_tf32()
        if self.model is None:
            self.model = load_model(self.source).eval()
            self.classes = model_classes(self.model)
        if self.device != device:
            self.model.to(device)
            self.device = device
        self.loaded_ms = (time.perf_counter() - started) * 1000
        return self.loaded_ms

    def status(self) -> dict:
        """What ``/health`` reports."""
        return {
            "model": self.source,
            "loaded": self.model is not None,
            "device": self.device,
            "classes": self.classes,
            "trained": {
                k: v for k, v in self.info.items() if k in ("model", "best", "seconds")
            }
            | {
                "split": {
                    k: v
                    for k, v in self.info.get("split", {}).items()
                    if k != "val_frames"
                }
            },
            "free_gpu_bytes": free_gpu_bytes(),
            "busy": self.busy,
        }

    @torch.no_grad()
    @torch.no_grad()
    def detect(self, frames: torch.Tensor, min_score: float) -> list[list[dict]]:
        """Boxes on uint8 ``[B, 3, H, W]`` frames (any size), in float32
        as the network was trained."""
        assert self.model is not None
        outputs = self.model(pixel_values=prepare(frames.to(self.device)))
        return postprocess(outputs.logits, outputs.pred_boxes, self.classes, min_score)

    def detect_video(
        self,
        video: str | Path,
        start: int,
        count: int,
        step: int = 1,
        min_score: float = 0.3,
        device: str = "auto",
    ):
        """Detect on frame ``start``, then every ``step``-th, ``count`` of
        them, decoding the video with torchcodec.

        Yields ``{"type": "start", "device", "reason", "classes",
        "load_ms"}``, then ``{"type": "frame", "frame", "boxes", "ms":
        {"decode", "network", "total"}}`` per frame (the times averaged over
        the chunk of :data:`CHUNK` frames decoded and run together), then
        ``{"type": "end",
        "frames", "ms_per_frame"}``.
        """
        device, reason = choose_device(device, free_gpu_bytes())
        load_ms = self.load(device)
        yield {
            "type": "start",
            "device": device,
            "reason": reason,
            "classes": self.classes,
            "load_ms": round(load_ms, 1),
        }
        decoder = VideoDecoder(str(video), seek_mode="approximate")
        total = decoder.metadata.num_frames
        wanted = [
            n
            for n in range(start, start + count * step, step)
            if total is None or n < total
        ]
        began = time.perf_counter()
        done = 0
        for offset in range(0, len(wanted), CHUNK):
            chunk = wanted[offset : offset + CHUNK]
            t0 = time.perf_counter()
            frames = decoder.get_frames_at(chunk).data
            t1 = time.perf_counter()
            boxes = self.detect(frames, min_score)
            t2 = time.perf_counter()
            decode_ms = (t1 - t0) * 1000 / len(chunk)
            network_ms = (t2 - t1) * 1000 / len(chunk)
            for n, found in zip(chunk, boxes, strict=True):
                done += 1
                yield {
                    "type": "frame",
                    "frame": n,
                    "boxes": found,
                    "ms": {
                        "decode": round(decode_ms, 1),
                        "network": round(network_ms, 1),
                        "total": round(decode_ms + network_ms, 1),
                    },
                }
        elapsed = (time.perf_counter() - began) * 1000
        yield {
            "type": "end",
            "frames": done,
            "ms_per_frame": round(elapsed / max(1, done), 1),
        }
