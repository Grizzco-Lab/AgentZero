"""Frozen features for every clip and comment, cached in one file.

Video, per clip (:data:`~agentzero.vtext.pairs.CLIP_BEFORE_S` before the
moment to :data:`~agentzero.vtext.pairs.CLIP_AFTER_S` after it):

- ``siglip``: SigLIP 2's image features of the whole frame, one per frame
  at :data:`~agentzero.vtext.pairs.CLIP_FPS` (``[T, 768]``);
- ``hud``: the same of the top-left corner (:data:`HUD_CROP`), where
  Salmon Run shows the wave, the timer and the eggs;
- ``idm``: the IDM's per-frame tokens (the transformer's output, before
  the heads) over :data:`IDM_WINDOWS_S` 64-frame windows at 30 fps,
  averaged every :data:`IDM_POOL` frames (``[12, 512]``).

Text, per pair: ``siglip`` (SigLIP's text tower, 64 tokens) and ``e5``
(multilingual E5 small, mean pooled and normalised with the ``passage:``
prefix, as the Cuttlefish store embeds its documents).

The cache is a dict ``{"video": {kind: {clip key: tensor}}, "text": {kind:
{pair id: tensor}}}`` saved with :func:`torch.save`; a run adds what is
missing.
"""

import sys
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset
from torchcodec.decoders import VideoDecoder

from agentzero.data.dataset import HEIGHT, WIDTH, open_video_file
from agentzero.idm.model import CLIP_LEN, IDM
from agentzero.idm.predict import FPS
from agentzero.idm.train import load_model
from agentzero.vtext.pairs import CLIP_AFTER_S, CLIP_BEFORE_S, CLIP_FPS, Pair

SIGLIP = "google/siglip2-base-patch16-256"
"""SigLIP 2 base (Apache-2.0): 86M-parameter vision tower at 256 x 256,
768-wide features; small enough to run next to the desktop."""

E5 = "intfloat/multilingual-e5-small"
"""The Cuttlefish store's text embedder (MIT), 384-wide."""

E5_PREFIX = "passage: "
"""E5 wants a role prefix; comments are passages, as in the store."""

E5_MAX_TOKENS = 512

SIGLIP_MAX_TOKENS = 64
"""SigLIP's text tower is trained with 64-token padded inputs."""

HUD_CROP = (0.30, 0.35)
"""Height and width fractions of the top-left corner taken as the HUD crop
(the wave label and timer sit within the top 1/6 x 0.31 of the frame; the
crop leaves room for the egg counts below them)."""

IDM_WINDOWS_S = (-3.0, -1.5, 0.0)
"""Starts of the IDM's 64-frame windows relative to the moment, covering
the clip (each window is 2.13 s)."""

IDM_POOL = 16
"""IDM tokens averaged into one (about half a second)."""

VIDEO_KINDS = ("siglip", "hud", "idm")
TEXT_KINDS = ("siglip", "e5")


def clip_times(t_s: float, duration_s: float) -> np.ndarray:
    """Display times of a clip's sampled frames, inside the video."""
    times = t_s + np.arange(-CLIP_BEFORE_S, CLIP_AFTER_S, 1 / CLIP_FPS)
    return np.clip(times, 0.0, max(0.0, duration_s - 0.5 / CLIP_FPS))


def idm_window_times(t_s: float, duration_s: float) -> np.ndarray:
    """``[W, CLIP_LEN]`` display times of the IDM windows around a moment,
    each shifted to lie inside the video."""
    length = CLIP_LEN / FPS
    out = []
    for offset in IDM_WINDOWS_S:
        start = min(max(0.0, t_s + offset), max(0.0, duration_s - length - 0.1))
        out.append(start + np.arange(CLIP_LEN) / FPS)
    return np.stack(out)


def hud_crop(frames: torch.Tensor) -> torch.Tensor:
    """The top-left corner of ``[T, H, W, 3]`` frames."""
    h, w = frames.shape[1], frames.shape[2]
    return frames[:, : int(h * HUD_CROP[0]), : int(w * HUD_CROP[1])]


def reachable_end(decoder: VideoDecoder) -> float:
    """Seconds of the video that can be asked for by time: the header's
    duration can run past the last frame the decoder delivers (it estimates
    the frame count from the container's duration), so the end is taken
    from the frame count and rate, half a second short of it."""
    meta = decoder.metadata
    end = meta.end_stream_seconds or 0.0
    if meta.num_frames and meta.average_fps:
        end = min(end, meta.begin_stream_seconds + meta.num_frames / meta.average_fps)
    return max(0.0, end - 0.5)


class ClipFrames(Dataset):
    """Decodes each clip's frames: ``frames`` uint8 ``[T, H, W, 3]`` at the
    video's size for SigLIP and, with ``idm``, ``idm`` uint8 ``[W, 64, 3,
    360, 640]`` for the IDM. Items are sorted by video so that a worker
    reuses its decoders."""

    def __init__(self, clips: Sequence[Pair], idm: bool = True):
        self.clips = sorted(clips, key=lambda p: (p.video, p.t_s))
        self.idm = idm
        self._decoders: dict[str, VideoDecoder] = {}
        self._idm_decoders: dict[str, VideoDecoder] = {}

    def __len__(self) -> int:
        return len(self.clips)

    def __getitem__(self, index: int) -> dict:
        clip = self.clips[index]
        if clip.video not in self._decoders:
            self._decoders[clip.video] = VideoDecoder(
                clip.video, dimension_order="NHWC", seek_mode="approximate"
            )
        decoder = self._decoders[clip.video]
        end = reachable_end(decoder)
        times = clip_times(clip.t_s, end)
        item = {
            "key": clip.clip_key,
            "frames": decoder.get_frames_played_at(times.tolist()).data,
        }
        if self.idm:
            if clip.video not in self._idm_decoders:
                self._idm_decoders[clip.video] = open_video_file(
                    clip.video, HEIGHT, WIDTH, constant_rate=True
                )
            windows = idm_window_times(clip.t_s, end)
            frames = self._idm_decoders[clip.video].get_frames_played_at(
                windows.flatten().tolist()
            )
            item["idm"] = frames.data.view(len(windows), CLIP_LEN, 3, HEIGHT, WIDTH)
        return item


def pooled(output) -> torch.Tensor:
    """The tensor of a transformers ``get_*_features`` result, whichever
    form the installed version returns."""
    if torch.is_tensor(output):
        return output
    pooler = getattr(output, "pooler_output", None)
    return pooler if pooler is not None else output[0]


def load_siglip(device: torch.device):
    from transformers import AutoModel, AutoProcessor

    model = AutoModel.from_pretrained(SIGLIP, dtype=torch.bfloat16).to(device).eval()
    return model, AutoProcessor.from_pretrained(SIGLIP)


def load_e5(device: torch.device):
    from transformers import AutoModel, AutoTokenizer

    model = AutoModel.from_pretrained(E5).to(device).eval()
    return model, AutoTokenizer.from_pretrained(E5)


@torch.no_grad()
def siglip_image_features(
    model, processor, frames: torch.Tensor, device: torch.device
) -> torch.Tensor:
    """``[T, H, W, 3]`` uint8 frames -> ``[T, 768]`` float32 features (SigLIP
    squashes each frame to 256 x 256)."""
    inputs = processor(images=list(frames.numpy()), return_tensors="pt")
    pixels = inputs["pixel_values"].to(device, torch.bfloat16)
    return pooled(model.get_image_features(pixel_values=pixels)).float().cpu()


@torch.no_grad()
def siglip_text_features(
    model, processor, texts: Sequence[str], device: torch.device
) -> torch.Tensor:
    """``[N, 768]`` features of the texts from SigLIP's text tower."""
    inputs = processor(
        text=list(texts),
        padding="max_length",
        max_length=SIGLIP_MAX_TOKENS,
        truncation=True,
        return_tensors="pt",
    ).to(device)
    out = model.get_text_features(
        input_ids=inputs["input_ids"], attention_mask=inputs.get("attention_mask")
    )
    return pooled(out).float().cpu()


@torch.no_grad()
def e5_text_features(
    model, tokenizer, texts: Sequence[str], device: torch.device
) -> torch.Tensor:
    """``[N, 384]`` unit-length E5 features (masked mean of the last hidden
    state), as the Cuttlefish store computes them."""
    inputs = tokenizer(
        [E5_PREFIX + t for t in texts],
        padding=True,
        truncation=True,
        max_length=E5_MAX_TOKENS,
        return_tensors="pt",
    ).to(device)
    hidden = model(**inputs).last_hidden_state
    mask = inputs["attention_mask"].unsqueeze(-1).to(hidden.dtype)
    mean = (hidden * mask).sum(1) / mask.sum(1).clamp(min=1.0)
    return nn.functional.normalize(mean, dim=-1).float().cpu()


@torch.no_grad()
def idm_tokens(model: IDM, frames: torch.Tensor, device: torch.device) -> torch.Tensor:
    """The IDM's per-frame tokens over ``[W, 64, 3, 360, 640]`` uint8 windows
    (the transformer's output, as :meth:`~agentzero.idm.model.IDM.forward`
    computes it before the heads), averaged every :data:`IDM_POOL` frames:
    ``[W * 64 / IDM_POOL, 512]`` float32."""
    frames = frames.to(device, non_blocking=True)
    w, t = frames.shape[:2]
    with torch.autocast(
        device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"
    ):
        x = model.encoder(frames)
        if model.audio is not None:
            x = x + model.audio(
                x.new_zeros(w, t, *model.audio.norm.normalized_shape),
                torch.zeros(w, dtype=torch.bool, device=device),
            )
        if model.flow is not None:
            x = x + model.flow(frames)
        x = model.transformer(x + model.position[:, :t])
    x = x.float().view(w, t // IDM_POOL, IDM_POOL, -1).mean(2)
    return x.flatten(0, 1).cpu()


def empty_features() -> dict:
    return {
        "video": {kind: {} for kind in VIDEO_KINDS},
        "text": {kind: {} for kind in TEXT_KINDS},
    }


def load_features(path: Path) -> dict:
    """The cache, empty when the file does not exist."""
    if not path.is_file():
        return empty_features()
    store = torch.load(path, map_location="cpu", weights_only=True)
    base = empty_features()
    for side in base:
        for kind in base[side]:
            base[side][kind].update(store.get(side, {}).get(kind, {}))
    return base


def save_features(path: Path, store: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    torch.save(store, tmp)
    tmp.replace(path)


def compute_features(
    pairs: Sequence[Pair],
    path: Path,
    idm_checkpoint: Path | None,
    workers: int = 4,
    refresh: bool = False,
    device: torch.device | None = None,
) -> dict:
    """Adds the features every pair and clip lacks to the cache at ``path``
    and saves it. Text features are computed for the pairs with text,
    video features for every distinct clip. Without ``idm_checkpoint``,
    the ``idm`` kind is skipped."""
    device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    store = empty_features() if refresh else load_features(path)
    with_text = [p for p in pairs if p.text]
    for kind, loader, encode in (
        ("siglip", load_siglip, siglip_text_features),
        ("e5", load_e5, e5_text_features),
    ):
        todo = [p for p in with_text if p.id not in store["text"][kind]]
        if not todo:
            continue
        model, tokenizer = loader(device)
        print(f"text/{kind}: {len(todo)} comments", file=sys.stderr, flush=True)
        for i in range(0, len(todo), 32):
            batch = todo[i : i + 32]
            feats = encode(model, tokenizer, [p.text for p in batch], device)
            for p, f in zip(batch, feats):
                store["text"][kind][p.id] = f.clone()
        del model
        torch.cuda.empty_cache()
    save_features(path, store)

    video_kinds = ["siglip", "hud"] + (["idm"] if idm_checkpoint else [])
    clips: dict[str, Pair] = {}
    for p in pairs:
        if p.clip_key not in clips and any(
            p.clip_key not in store["video"][k] for k in video_kinds
        ):
            clips[p.clip_key] = p
    if not clips:
        return store
    need_idm = bool(idm_checkpoint) and any(
        p.clip_key not in store["video"]["idm"] for p in clips.values()
    )
    siglip, processor = load_siglip(device)
    idm = load_model(idm_checkpoint, device) if need_idm else None
    dataset = ClipFrames(list(clips.values()), idm=need_idm)
    loader = DataLoader(dataset, batch_size=None, num_workers=workers)
    print(
        f"video: {len(dataset)} clips ({', '.join(video_kinds)})",
        file=sys.stderr,
        flush=True,
    )
    for n, item in enumerate(loader, 1):
        key = item["key"]
        if key not in store["video"]["siglip"]:
            store["video"]["siglip"][key] = siglip_image_features(
                siglip, processor, item["frames"], device
            )
        if key not in store["video"]["hud"]:
            store["video"]["hud"][key] = siglip_image_features(
                siglip, processor, hud_crop(item["frames"]), device
            )
        if idm is not None and key not in store["video"]["idm"]:
            store["video"]["idm"][key] = idm_tokens(idm, item["idm"], device)
        if n % 20 == 0 or n == len(dataset):
            print(f"progress {n}/{len(dataset)}", file=sys.stderr, flush=True)
            save_features(path, store)
    save_features(path, store)
    return store
