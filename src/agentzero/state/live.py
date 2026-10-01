"""The state encoder frame by frame, as the policy will run it live, and
its speed.

:class:`LiveState` keeps the frame tokens of the last
:data:`~agentzero.state.model.CONTEXT` frames (each frame goes through the
frame encoder once) and runs the temporal module over them for each new
frame, so a frame costs one pass of the frame encoder (one image) and one
of the temporal module (16 frames of 17 tokens). :func:`benchmark` times
both on the current device at batch 1, bf16, and reports the GPU memory
held, for the Pipeline's question of what the encoder costs live beside
the lab (the policy runs at 10 Hz, so anything under 30 ms a frame is
free).

Usage::

    uv run python -m agentzero.state.live --checkpoint runs/state/v1/best.pt [--frames 300]
"""

import argparse
import json
import time
from collections import deque
from pathlib import Path

import torch

from agentzero.state.model import (
    AUDIO_SHAPE,
    CONTEXT,
    WEAPON_CLASSES,
    StateEncoder,
    load_checkpoint,
)


class LiveState:
    """The encoder on a stream of frames (uint8 ``[3, H, W]`` each)."""

    def __init__(
        self, model: StateEncoder, device: torch.device, context: int = CONTEXT
    ):
        self.model = model.eval().to(device)
        self.device = device
        self.context = context
        self.tokens: deque[torch.Tensor] = deque(maxlen=context)

    @torch.no_grad()
    def push(
        self,
        frame: torch.Tensor,
        audio: torch.Tensor | None = None,
        weapon: int | None = None,
    ) -> dict[str, torch.Tensor]:
        """Encode a frame (and its 0.1 s of sound, float ``AUDIO_SHAPE``
        decibels, for a model that hears) and read the state at it:
        ``state`` ``[WIDTH]``, ``cells`` ``[CELLS, WIDTH]`` and each head's
        logits; ``weapon``: the class in hand (an index of
        ``WEAPON_CLASSES``) for a model that takes it, None unknown."""
        x = frame.to(self.device, non_blocking=True)[None, None]
        sound = ok = None
        if audio is not None:
            sound = audio.to(self.device, non_blocking=True).float()[None, None]
            ok = torch.ones(1, 1, dtype=torch.bool, device=self.device)
        with torch.autocast(
            self.device.type, torch.bfloat16, enabled=self.device.type == "cuda"
        ):
            held = None
            if self.model.config.weapon_input:
                index = len(WEAPON_CLASSES) if weapon is None else weapon
                held = torch.tensor([[index]], device=self.device)
            tokens, _ = self.model.encode_frames(x, sound, ok, held)
            self.tokens.append(tokens[0, 0])
            window = torch.stack(list(self.tokens))[None]
            out = self.model.temporal(window)[:, -1]
        state = out[:, 0]
        result = {
            "state": state[0].float(),
            "cells": self.model.cells_of(out)[0].float(),
        }
        for name, head in self.model.heads.items():
            logits = head(state)[0].float()
            result[name] = logits.squeeze(-1) if logits.shape[-1] == 1 else logits
        return result


def benchmark(model: StateEncoder, device: torch.device, frames: int = 300) -> dict:
    """Milliseconds per frame (median and 99th percentile after a warm-up)
    and the device memory held."""
    live = LiveState(model, device)
    height, width = 252, 448
    times = []
    for i in range(frames + 20):
        frame = torch.randint(0, 255, (3, height, width), dtype=torch.uint8)
        audio = torch.rand(AUDIO_SHAPE) * 60 - 60 if model.config.audio else None
        if device.type == "cuda":
            torch.cuda.synchronize()
        started = time.perf_counter()
        live.push(frame, audio)
        if device.type == "cuda":
            torch.cuda.synchronize()
        if i >= 20:
            times.append((time.perf_counter() - started) * 1000)
    times.sort()
    result = {
        "device": str(device),
        "frames": frames,
        "ms_median": round(times[len(times) // 2], 2),
        "ms_p99": round(times[int(len(times) * 0.99)], 2),
    }
    if device.type == "cuda":
        result["gpu_mib_allocated"] = round(torch.cuda.max_memory_allocated() / 2**20)
        result["gpu_mib_reserved"] = round(torch.cuda.max_memory_reserved() / 2**20)
    return result


def main() -> None:
    """Command line entry point."""
    parser = argparse.ArgumentParser(
        description="Time the state encoder frame by frame."
    )
    parser.add_argument(
        "--checkpoint",
        type=Path,
        help="a trained encoder (else the pretrained backbone, untrained heads)",
    )
    parser.add_argument("--frames", type=int, default=300)
    parser.add_argument("--cpu", action="store_true")
    args = parser.parse_args()
    device = torch.device(
        "cuda" if torch.cuda.is_available() and not args.cpu else "cpu"
    )
    if args.checkpoint:
        model, _ = load_checkpoint(args.checkpoint, device)
    else:
        model = StateEncoder().to(device)
    result = benchmark(model, device, args.frames)
    print(json.dumps(result))
    print(
        f"done; {result['ms_median']} ms a frame (p99 {result['ms_p99']}) on {device}"
        + (
            f", {result['gpu_mib_reserved']} MiB reserved"
            if "gpu_mib_reserved" in result
            else ""
        )
    )


if __name__ == "__main__":
    main()
