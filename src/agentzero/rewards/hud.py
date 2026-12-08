"""The crew's icons at the video's full frame rate: who carries a golden
egg and who is down, every frame of a job.

The state store reads the icons at 10 Hz (:mod:`agentzero.state.store`),
too coarse for the eggs: a player at the basket picks up and delivers an
egg every few tenths of a second, and its badge's yellow share
(:func:`agentzero.state.signals.badges`) reads a yellow or lime team's
icons as badges (hue 65 to 72 against the badge's 49 to 61). Badge runs
read that way followed the results screens' golden eggs at r 0.01 on
Azu's own slot over 35 jobs.

**The pass** (:func:`read_job`): ffmpeg decodes the job's range (on the
GPU's decoder when it has CUDA), keeps the game picture (the job's
region, scaled to 1280 x 720) and its top-left :data:`CORNER`; for each
frame and each of the four icons:

- ``badge``: the golden egg badge's best normalised correlation with
  :data:`BADGE_TEMPLATE` (the badge in grey, a yellow disc with the egg's
  black mark, 22 x 22 pixels at 720p) within :data:`SEARCH` pixels of its
  place under the icon (:data:`BADGE_CENTRES`). 0.98 to 1.0 on Azu's own
  badge, 0.26 to 0.35 without one, a lime team's icons included, 0.74 to
  0.8 while it pops in; :data:`BADGE_ON` splits them.
- ``icon``: 1 standing, 0 down, -1 not read
  (:func:`agentzero.corpus.eggs.icon_state`, vectorised);

and per frame ``prompt``, the deliver prompt's A button's best correlation
with :data:`PROMPT_TEMPLATE` within :data:`PROMPT_SEARCH`: the recorder at
the basket with an egg. A top player at a pile beside the basket picks
up and delivers within the quarter second the badge takes to pop in, so
for those deliveries the prompt is the only trace (Azu's 1_vU1a0dwgI job
0: counter rises at 249.0 and 249.6 s with no badge anywhere and the
prompt at 0.8 and 0.6 on the 10 Hz samples).

Output: ``<hud>/<corpus>/<video id>/job-NN.npz`` (sessions:
``<hud>/sessions/<session>/<segment stem>.npz``) with ``t_s`` float32
``[N]`` (video seconds of each frame), ``badge`` float16 ``[N, 4]`` and
``icon`` int8 ``[N, 4]`` and ``prompt`` float16 ``[N]``; for a job read
without a state store entry (the own archive, jobs the store lacks) also
the egg counter at 10 Hz as the store reads it (:func:`counter`):
``counter_t_s``, ``delivered``, ``quota``, ``wave``, ``alive``.
"""

import subprocess
import tempfile
from pathlib import Path

import numpy as np

from agentzero.corpus.eggs import ICON_CENTERS, ICON_HALF_W, ICON_ROWS
from agentzero.corpus.store import write_atomic

CORNER = (180, 400)
"""Height and width of the top-left corner kept at 720p (the egg reader's
clip: the wave, timer and counter, and the icons with their badges)."""

BADGE_CENTRES = (59, 107, 155, 203)
"""The badges' centres' columns at 720p, left to right (row
:data:`BADGE_ROW`): one right of :data:`agentzero.state.signals.BADGE_X`,
where the template matched best in every frame with a badge of a minute
of Azu's job (1_vU1a0dwgI at 100 to 160 s)."""

BADGE_ROW = 162

BADGE_HALF = 11
"""Half the template's side."""

SEARCH = 4
"""Pixels the badge is looked for either way of its place."""

BADGE_ON = 0.6
"""Correlation from which the badge counts as shown."""

BADGE_TEMPLATE = Path(__file__).with_name("badge.npy")
"""The badge in grey, zero mean and unit norm: the mean of 25 frames of
Azu's badge (1_vU1a0dwgI at 119.2 to 120 s, his fourth icon)."""

PROMPT_SEARCH = (524, 564, 652, 636)
"""``x0, y0, x1, y1`` at 720p searched for the deliver prompt's A button,
around :data:`agentzero.state.signals.PROMPT_BOX`: the pill slides in and
its width follows the word ("交付", "納品する")."""

PROMPT_TEMPLATE = Path(__file__).with_name("prompt_a.npy")
"""The deliver prompt's A button in grey, 36 x 32 at 720p: the mean of two
frames of Azu's prompt (1_vU1a0dwgI at 248.97 and 249.0 s). The store's
template (:data:`agentzero.state.signals.PROMPT_TEMPLATE`) also holds the
pill's background and the start of the player's Chinese word, and peaked
at 0.8 on Azu's Japanese prompt."""

COUNTER_FPS = 10
"""Rate of the corners handed to the HUD reader for the egg counter (the
state store's)."""

CHUNK = 256
"""Frames processed at a time."""


def load_template(path: Path = BADGE_TEMPLATE) -> np.ndarray:
    return np.load(path).astype(np.float32)


MIN_STD = 4.0
"""Least grey-level spread of a window for its correlation to count (a flat
window's correlation is noise)."""


DEVICE = None
"""Where the correlations run: the GPU when torch has CUDA (a few
milliseconds a chunk), else the CPU."""


def device():
    import torch

    global DEVICE
    if DEVICE is None:
        DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return DEVICE


def best_ncc(
    windows: np.ndarray, kernel, ones, n: float, min_std: float = MIN_STD
) -> np.ndarray:
    """float32 ``[N]``: the best normalised correlation of a zero-mean,
    unit-norm ``kernel`` ``[1, 1, h, w]`` over each window ``[N, H, W]``
    (each window's mean taken out first, so that the sums do not cancel in
    float32)."""
    import torch
    from torch.nn import functional as F

    dev = device()
    w = torch.from_numpy(np.ascontiguousarray(windows, np.float32)).to(dev)[:, None]
    w = w - w.mean((2, 3), keepdim=True)
    kernel = kernel.float().to(dev)
    ones = ones.float().to(dev)
    num = F.conv2d(w, kernel)
    s1 = F.conv2d(w, ones)
    s2 = F.conv2d(w * w, ones)
    var = (s2 - s1 * s1 / n).clamp(min=0.0)
    ncc = torch.where(var > n * min_std**2, num / torch.sqrt(var.clamp(min=1e-6)), 0.0)
    return ncc.flatten(1).max(1).values.cpu().numpy()


def badge_scores(corners: np.ndarray, template: np.ndarray) -> np.ndarray:
    """float32 ``[N, 4]``: each badge's best correlation (see the module)
    in grey corners ``[N, 180, 400]``, as convolutions (the template has
    zero mean, so the patch's mean drops out of the numerator)."""
    import torch

    r, pad = BADGE_HALF, SEARCH
    kernel = torch.from_numpy(template)[None, None]
    ones = torch.ones_like(kernel)
    n = float(template.size)
    out = np.zeros((len(corners), 4), np.float32)
    for i, x in enumerate(BADGE_CENTRES):
        y = BADGE_ROW
        window = corners[:, y - r - pad : y + r + pad, x - r - pad : x + r + pad]
        out[:, i] = best_ncc(window, kernel, ones, n)
    return out


def grey_band(rgb: np.ndarray) -> np.ndarray:
    """float32 grey of the corners, zero outside the badges' rows (only
    those are read)."""
    r, pad = BADGE_HALF, SEARCH
    y0, y1 = BADGE_ROW - r - pad, BADGE_ROW + r + pad
    grey = np.zeros(rgb.shape[:3], np.float32)
    grey[:, y0:y1] = rgb[:, y0:y1].astype(np.float32).mean(3)
    return grey


def icon_states(corners: np.ndarray) -> np.ndarray:
    """int8 ``[N, 4]``: 1 standing, 0 down, -1 not read, as
    :func:`agentzero.corpus.eggs.icon_state` reads each icon's core."""
    top, bottom = ICON_ROWS
    out = np.full((len(corners), 4), -1, np.int8)
    for i, c in enumerate(ICON_CENTERS):
        core = corners[:, top:bottom, c - ICON_HALF_W : c + ICON_HALF_W].astype(
            np.int16
        )
        high = core.max(3)
        ink = ((high - core.min(3)) > 60).mean((1, 2))
        dark = (high < 80).mean((1, 2))
        out[ink > 0.25, i] = 1
        out[(ink < 0.12) & (dark > 0.2), i] = 0
    return out


def picture_filter(region: dict | None, width: int, height: int) -> str:
    """ffmpeg's filter steps from a frame to the 720p game picture."""
    steps = []
    if region is not None and (region["x"], region["y"], region["w"], region["h"]) != (
        0,
        0,
        width,
        height,
    ):
        steps.append(f"crop={region['w']}:{region['h']}:{region['x']}:{region['y']}")
        width, height = region["w"], region["h"]
    if (width, height) != (1280, 720):
        steps.append("scale=1280:720")
    return ",".join(steps) or "null"


def stack_filter(region: dict | None, width: int, height: int) -> str:
    """ffmpeg's filter graph: the picture's :data:`CORNER` with the deliver
    prompt's search box (:data:`PROMPT_SEARCH`) below it, padded to the
    corner's width."""
    x0, y0, x1, y1 = PROMPT_SEARCH
    return (
        f"[0:v]{picture_filter(region, width, height)},split=2[a][b];"
        f"[a]crop={CORNER[1]}:{CORNER[0]}:0:0[c];"
        f"[b]crop={x1 - x0}:{y1 - y0}:{x0}:{y0},pad={CORNER[1]}:{y1 - y0}:0:0[p];"
        "[c][p]vstack=inputs=2[out]"
    )


def halved(grey: np.ndarray) -> np.ndarray:
    """``[..., H, W]`` averaged over 2 x 2 blocks (odd edges dropped)."""
    h, w = grey.shape[-2] // 2 * 2, grey.shape[-1] // 2 * 2
    g = grey[..., :h, :w]
    return (
        g[..., ::2, ::2] + g[..., 1::2, ::2] + g[..., ::2, 1::2] + g[..., 1::2, 1::2]
    ) / 4


def prompt_scores(rgb: np.ndarray, template: np.ndarray) -> np.ndarray:
    """float32 ``[N]``: the deliver prompt's best correlation with its A
    button (:data:`PROMPT_TEMPLATE`) anywhere in the search boxes
    ``[N, h, w, 3]``, both at half size (a sixteenth of the work)."""
    import torch

    t = halved(template.astype(np.float32))
    t = t - t.mean()
    t = t / (np.linalg.norm(t) + 1e-6)
    kernel = torch.from_numpy(t.astype(np.float64))[None, None]
    grey = halved(rgb.astype(np.float32).mean(3))
    return best_ncc(grey, kernel, torch.ones_like(kernel), float(t.size), MIN_STD / 2)


def read_range(
    video: Path,
    start_s: float,
    end_s: float,
    region: dict | None,
    width: int,
    height: int,
    cuda: bool = False,
    job: dict | None = None,
) -> dict[str, np.ndarray]:
    """``t_s``, ``badge``, ``icon`` and ``prompt`` of every frame of
    ``video`` from ``start_s`` to ``end_s`` (see the module); with ``job``
    (its ``waves``) also the egg counter at 10 Hz (:func:`counter`)."""
    cmd = ["ffmpeg", "-v", "error", "-nostdin", "-threads", "4"]
    if cuda:
        cmd += ["-hwaccel", "cuda"]
    cmd += [
        "-ss", f"{start_s:.3f}", "-i", str(video), "-t", f"{end_s - start_s:.3f}",
        "-filter_complex", stack_filter(region, width, height), "-map", "[out]",
        "-f", "rawvideo", "-pix_fmt", "rgb24", "-fps_mode", "passthrough",
        "pipe:1",
    ]  # fmt: skip
    template = load_template()
    prompt_template = np.load(PROMPT_TEMPLATE).astype(np.float32)
    x0, y0, x1, y1 = PROMPT_SEARCH
    rows = CORNER[0] + (y1 - y0)
    size = rows * CORNER[1] * 3
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stdin=subprocess.DEVNULL)
    fps = video_fps(video)
    step = max(1, round(fps / COUNTER_FPS))
    clip_dir = tempfile.TemporaryDirectory(prefix="rewards-hud-") if job else None
    writer = None
    if clip_dir is not None:
        from agentzero.state.store import hud_encoder

        writer = hud_encoder(Path(clip_dir.name) / "hud.mkv")
    badges, icons, prompts = [], [], []
    done = 0
    while True:
        data = proc.stdout.read(size * CHUNK)
        count = len(data) // size
        if not count:
            break
        frames = np.frombuffer(data[: count * size], np.uint8).reshape(
            count, rows, CORNER[1], 3
        )
        rgb = frames[:, : CORNER[0]]
        if writer is not None:
            keep = [i for i in range(count) if (done + i) % step == 0]
            writer.stdin.write(np.ascontiguousarray(rgb[keep]).tobytes())
        done += count
        badges.append(badge_scores(grey_band(rgb), template))
        icons.append(icon_states(rgb))
        prompts.append(
            prompt_scores(frames[:, CORNER[0] :, : x1 - x0], prompt_template)
        )
    proc.stdout.close()
    if proc.wait() != 0:
        raise RuntimeError(f"ffmpeg could not decode {video}")
    badge = np.concatenate(badges) if badges else np.zeros((0, 4), np.float32)
    icon = np.concatenate(icons) if icons else np.zeros((0, 4), np.int8)
    prompt = np.concatenate(prompts) if prompts else np.zeros(0, np.float32)
    t_s = start_s + np.arange(len(badge), dtype=np.float64) / fps
    out = {
        "t_s": t_s.astype(np.float32),
        "badge": badge.astype(np.float16),
        "icon": icon,
        "prompt": prompt.astype(np.float16),
    }
    if writer is not None:
        writer.stdin.close()
        if writer.wait() != 0:
            raise RuntimeError("ffmpeg could not write the HUD clip")
        out.update(
            counter(Path(clip_dir.name) / "hud.mkv", t_s[::step], icon[::step], job)
        )
        clip_dir.cleanup()
    return out


def counter(
    clip: Path, t_s: np.ndarray, icon: np.ndarray, job: dict
) -> dict[str, np.ndarray]:
    """The team's egg counter of a job at :data:`COUNTER_FPS`, as the state
    store reads it (:func:`agentzero.state.store.read_hud`, procon-rs's HUD
    reader on the corners, then :func:`agentzero.corpus.eggs.timeline`'s
    cleaning per wave): ``counter_t_s``, ``delivered``, ``quota``,
    ``wave`` (int16, -1 unread) and ``alive`` (int8)."""
    from agentzero.corpus import eggs
    from agentzero.state.store import read_hud

    readings = read_hud(clip)
    n = min(len(readings), len(t_s))
    samples = [
        {
            **readings[k],
            "t": float(t_s[k]),
            "icons": [None if v < 0 else int(v) for v in icon[k]],
        }
        for k in range(n)
    ]
    rows = eggs.timeline(job, samples)

    def column(key: str, dtype) -> np.ndarray:
        return np.array([-1 if r[key] is None else r[key] for r in rows], dtype)

    return {
        "counter_t_s": t_s[:n].astype(np.float32),
        "delivered": column("delivered", np.int16),
        "quota": column("quota", np.int16),
        "wave": column("wave", np.int16),
        "alive": column("alive", np.int8),
    }


def video_fps(video: Path) -> float:
    """The video's frame rate (ffprobe's average)."""
    out = subprocess.run(
        [
            "ffprobe", "-v", "error", "-select_streams", "v:0",
            "-show_entries", "stream=avg_frame_rate", "-of", "csv=p=0", str(video),
        ],
        capture_output=True,
        text=True,
        check=False,
    ).stdout.strip()  # fmt: skip
    num, _, den = out.partition("/")
    return float(num) / float(den or 1)


def save(path: Path, arrays: dict[str, np.ndarray]) -> None:
    """Write the arrays as ``.npz`` under a temporary name, then rename."""
    import io

    buffer = io.BytesIO()
    np.savez(buffer, **arrays)
    path.parent.mkdir(parents=True, exist_ok=True)
    write_atomic(path, buffer.getvalue())
