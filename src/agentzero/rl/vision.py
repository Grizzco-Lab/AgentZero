"""ev13-30hz's frame encoder, frozen: the picture as 33 tokens of 512 numbers
(its token of the whole grid and its reader's 32 queries), on the GPU.

The replay buffer stores features, never frames. To keep it small on a nearly
full disk each token goes through one PCA fitted on real features (:func:`fit_pca`)
down to :data:`PCA_DIM` numbers, half precision: each reader token's own mean off
(they sit far apart and move little), the directions in which tokens vary over
time, each of unit variance. On the user's job 64 of them keep 99% of the variance.

A frame is ``[3 frames, 3, 360, 640]`` uint8: the newest and the two before it at
30 a second, as training read them (``pixel_frames`` 3), scaled from the
emulator's 1080p by the same anti-aliased bilinear filter as the recordings.
"""

from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from agentzero.policy.pixels import FrameEncoder

CHECKPOINT = "runs/policy/ev13-30hz/best.pt"
WIDTH = 512
TOKENS = 33
PCA_DIM = 64
SIZE = (360, 640)


def extract(checkpoint: Path, out: Path) -> None:
    """The encoder's weights and nothing else, so a run loads 90 MB, not 196."""
    from agentzero.policy.events import CHECKPOINT_PICKLE

    saved = torch.load(
        checkpoint,
        map_location="cpu",
        mmap=True,
        weights_only=False,
        pickle_module=CHECKPOINT_PICKLE,
    )
    c = saved["config"]
    weights = {
        k[len("frame_encoder.") :]: v.clone().half() if v.is_floating_point() else v.clone()
        for k, v in saved["model"].items()
        if k.startswith("frame_encoder.") and not k.startswith("frame_encoder.rays.")
    }
    torch.save(
        {
            "weights": weights,
            "config": {
                "width": c["d_model"],
                "size": tuple(c["pixel_size"]),
                "trunk": c["pixels"],
                "frames": c["pixel_frames"],
                "reader": c["pixel_reader"],
                "position": c["pixel_position"],
                "motion_scale": c["pixel_motion_scale"],
            },
        },
        out,
    )


def tokens_of(coded: torch.Tensor) -> torch.Tensor:
    """An encoder's output ``[N, ...]`` without the picture's map, which follows the
    tokens where a policy has one (:mod:`agentzero.policy.around`)."""
    return coded[:, : TOKENS * WIDTH]


def load_encoder(path: Path, device: str) -> FrameEncoder:
    saved = torch.load(path, map_location="cpu", weights_only=True)
    encoder = FrameEncoder(**saved["config"], imagenet=True, pretrained=False)
    encoder.load_state_dict(saved["weights"])
    return encoder.to(device).eval().requires_grad_(False)


def to_small(rgba: np.ndarray, device: str) -> torch.Tensor:
    """A 1080p frame ``[H, W, 4]`` -> uint8 RGB ``[3, 360, 640]`` on ``device``."""
    x = torch.from_numpy(rgba).to(device)[..., :3].permute(2, 0, 1)[None].float()
    x = F.interpolate(x, size=SIZE, mode="bilinear", antialias=True, align_corners=False)
    return x[0].round_().clamp_(0, 255).to(torch.uint8)


class Vision:
    """Frames to features. :meth:`step` keeps the frames before as it goes."""

    def __init__(self, path: Path, device: str, pca: dict | None = None):
        self.device = device
        self.encoder = load_encoder(path, device)
        self.pca_mean = None
        self.pca_basis = None
        if pca is not None:
            self.pca_mean = pca["mean"].to(device)
            self.pca_basis = pca["basis"].to(device)
            self.pca_scale = pca["scale"].to(device)
        self.before: list[torch.Tensor] = []

    def start(self) -> None:
        """A new episode: no frames before."""
        self.before = []

    @torch.no_grad()
    def raw(self, frames: torch.Tensor) -> torch.Tensor:
        """uint8 ``[3, 3, 360, 640]``, oldest first -> ``[33, 512]`` float."""
        with torch.autocast("cuda", dtype=torch.float16, enabled=self.device != "cpu"):
            out = self.encoder.encode(frames[None])
        return out.float().view(TOKENS, WIDTH)

    def compress(self, tokens: torch.Tensor) -> torch.Tensor:
        """``[33, 512]`` -> ``[33, 64]``."""
        return (tokens - self.pca_mean) @ self.pca_basis / self.pca_scale

    def step(self, newest: torch.Tensor, middle: torch.Tensor) -> torch.Tensor:
        """The frame now and the frame 2 presents ago (uint8 small frames) ->
        its ``[33, 512]`` tokens; the frame 4 presents ago is the last step's
        newest, or a still start, as training's first frames."""
        oldest = self.before[-1] if self.before else middle
        self.before = [newest]
        return self.raw(torch.stack([oldest, middle, newest]))


class Pca:
    """The compression alone, for a run whose tokens come from elsewhere."""

    def __init__(self, pca: dict, device: str):
        self.pca_mean = pca["mean"].to(device)
        self.pca_basis = pca["basis"].to(device)
        self.pca_scale = pca["scale"].to(device)

    def start(self) -> None:
        pass

    def compress(self, tokens: torch.Tensor) -> torch.Tensor:
        return (tokens - self.pca_mean) @ self.pca_basis / self.pca_scale


def fit_pca(tokens: torch.Tensor, dim: int = PCA_DIM) -> dict:
    """``[N, 33, 512]`` tokens -> each token's ``mean`` ``[33, 512]``, the ``basis``
    ``[512, dim]`` and each component's ``scale``, its standard deviation, and the
    share of the variance kept."""
    tokens = tokens.float()
    mean = tokens.mean(0)
    x = (tokens - mean).flatten(0, 1)
    values, vectors = torch.linalg.eigh(x.T @ x / len(x))
    order = values.argsort(descending=True)[:dim]
    return {
        "mean": mean,
        "basis": vectors[:, order],
        "scale": values[order].clamp_min(1e-6).sqrt(),
        "kept": float(values[order].sum() / values.sum()),
    }
