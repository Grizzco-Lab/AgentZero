"""The corpus's videos at 30 fps: YouTube has these streams' 720p only at
60 fps, and the IDM and the policy sample 30 fps, so each video faster than
:data:`MAX_FPS` is transcoded (:func:`transcode`) before it is cut and moved
into the corpus: every other frame (ffmpeg's ``fps=30`` keeps each frame at
its time, so the HUD's seconds and the segment index stay valid, which
:func:`check_timing` and a HUD reading at a few moments of both files
check), the size kept (1280 x 720), the sound as AAC at 96 kb/s. A video
taller than :data:`HEIGHT` (the player's own 1080p recordings,
:mod:`agentzero.corpus.local`) is scaled down to it as well.

**Encoders.** NVENC's H.264 (:data:`NVENC`), on the GPU's video engine,
without adaptive quantization or lookahead: those run as CUDA kernels, next
to a training job, and took the transcode from 13 to 7 times real time.
While the studio records (a ``session.json`` of :data:`DATASET` without
``stopped_at_unix_ms``) its own encoders need the engine, so libx264 on four
threads at nice 19 (:data:`X264`) does the video instead; so it does when
the GPU has less than :data:`GPU_MIN_FREE_MB` free or NVENC fails. A
recording that starts during an NVENC transcode stops it, and the video is
done again with libx264.

**Quality** (300 s of Eggstra Work, whose 720p60 source has 3.4 Mb/s of
video; VMAF against the source's every other frame, at 720p and at the
IDM's 640 x 360): NVENC at constant quality 31, 2.25 Mb/s, VMAF 92.4 at
720p and 98.8 at 360p, 13 times real time; quality 28 kept 96.8 and 99.4
but needed 3.4 Mb/s, as much as the 60 fps source (re-encoding a lossy
stream keeps its noise), quality 24 5.2 Mb/s. libx264 ``medium`` at
CRF 28: 2.5 Mb/s, VMAF 95.0 and 98.9, 4 times real time on four threads.
Whole videos came out at about 70% of the download's size.
"""

import json
import os
import subprocess
import time
from collections.abc import Callable
from pathlib import Path

FPS = 30
"""The corpus's frame rate."""

MAX_FPS = 30.5
"""Videos faster than this are transcoded."""

HEIGHT = 720
"""The corpus's picture height: taller videos are transcoded and scaled
down to it (area averaging, the width kept even)."""

NVENC = [
    "-c:v", "h264_nvenc", "-preset", "p5", "-tune", "hq", "-rc", "vbr",
    "-cq", "31", "-b:v", "0", "-bf", "3", "-b_ref_mode", "middle", "-g", "150",
]  # fmt: skip
"""NVENC's settings: constant quality 31, B-frames, a keyframe every 5 s
(the sources have one every 6 s)."""

X264 = [
    "-c:v", "libx264", "-preset", "medium", "-crf", "28", "-g", "150",
    "-threads", "4",
]  # fmt: skip
"""libx264's settings, while the studio records (at nice 19)."""

AUDIO = ["-c:a", "aac", "-b:a", "96k"]
"""The sound (the IDM does not use it; YouTube's is AAC at 128 kb/s)."""

GPU_MIN_FREE_MB = 1024
"""GPU memory NVENC needs free (it takes about 250 MB; a training job keeps
the rest)."""

RECORDING_POLL_S = 30.0
"""How often an NVENC transcode looks for a recording."""

DATASET = Path(
    os.environ.get("AGENTZERO_DATASET", "/home/cjr/DropboxRemote/SalmonRun/Dataset")
)
"""The studio's sessions, checked for a recording in progress."""

HUD_CHECK_AFTER_S = 10.5
"""Where :func:`hud_times` reads the HUD: this far into a wave's countdown
(the middle of a second, so frames 1/60 s apart show the same value)."""


class Recording(Exception):
    """The studio started recording during an NVENC transcode."""


def needed(info: dict) -> bool:
    """Whether a video (:func:`agentzero.corpus.pipeline.probe`'s fields) is
    faster than :data:`MAX_FPS` or taller than :data:`HEIGHT`."""
    return (info.get("fps") or 0) > MAX_FPS or (info.get("height") or 0) > HEIGHT


def recording_in_progress(dataset: Path = DATASET) -> str | None:
    """The session the studio is recording (its ``session.json`` has no
    ``stopped_at_unix_ms``), if any."""
    for path in sorted(Path(dataset).glob("*/session.json")):
        try:
            info = json.loads(path.read_text())
        except OSError, ValueError:
            continue
        if info.get("stopped_at_unix_ms") is None:
            return path.parent.name
    return None


def gpu_free_mb() -> float | None:
    """Free memory of the first GPU (``nvidia-smi``), None if unknown."""
    try:
        out = subprocess.run(
            ["nvidia-smi", "--query-gpu=memory.free", "--format=csv,noheader,nounits"],
            capture_output=True,
            text=True,
            timeout=30,
            check=True,
        )
        return float(out.stdout.split()[0])
    except OSError, subprocess.SubprocessError, ValueError, IndexError:
        return None


ENCODER_VAR = "AGENTZERO_CORPUS_ENCODER"
"""Set to ``x264`` to keep the transcodes off the GPU (a run beside the
experiments that has the GPUs to itself)."""


def choose_encoder(dataset: Path = DATASET) -> tuple[str, str]:
    """``("nvenc", "")``, or ``("x264", why)`` when :data:`ENCODER_VAR` says
    so, while the studio records or the GPU is short of memory."""
    if os.environ.get(ENCODER_VAR) == "x264":
        return "x264", f"{ENCODER_VAR}=x264"
    session = recording_in_progress(dataset)
    if session:
        return "x264", f"the studio is recording {session}"
    free = gpu_free_mb()
    if free is not None and free < GPU_MIN_FREE_MB:
        return "x264", f"the GPU has {free:.0f} MB free"
    return "nvenc", ""


def command(
    source: Path, out: Path, encoder: str, height: int | None = None
) -> list[str]:
    """The ffmpeg command that transcodes ``source`` (``height`` pixels
    tall, when known) into ``out``."""
    threads = ["-threads", "4"] if encoder == "x264" else []
    video = X264 if encoder == "x264" else NVENC
    scale = f",scale=-2:{HEIGHT}:flags=area" if (height or 0) > HEIGHT else ""
    return (
        (["nice", "-n", "19"] if encoder == "x264" else [])
        + ["ffmpeg", "-hide_banner", "-loglevel", "error", "-nostdin", "-y"]
        + [*threads, "-i", str(source), "-map", "0:v:0", "-map", "0:a:0?"]
        + ["-vf", f"fps={FPS}{scale}", *video, *AUDIO, "-movflags", "+faststart"]
        + ["-f", "mp4", str(out)]
    )


def run(
    source: Path,
    out: Path,
    encoder: str,
    started: Callable[[subprocess.Popen], None],
    dataset: Path = DATASET,
    height: int | None = None,
) -> None:
    """Run one transcode; an NVENC one raises :class:`Recording` (and stops)
    when the studio starts recording, any other failure RuntimeError."""
    log = out.with_name(out.name + ".log")
    with log.open("w") as stderr:
        child = subprocess.Popen(
            command(source, out, encoder, height),
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=stderr,
        )
        started(child)
        while True:
            try:
                child.wait(timeout=RECORDING_POLL_S)
                break
            except subprocess.TimeoutExpired:
                if encoder == "nvenc" and recording_in_progress(dataset):
                    child.terminate()
                    child.wait()
                    raise Recording from None
    error = log.read_text().strip()[-300:]
    log.unlink()
    if child.returncode != 0:
        raise RuntimeError(f"ffmpeg ({encoder}): {error or child.returncode}")


def timeline(path: Path) -> dict:
    """A video's ``start_s``, ``duration_s`` and ``frames`` (its video
    stream's, from the container; Matroska keeps no stream duration, so the
    container's then)."""
    out = subprocess.run(
        ["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries"]
        + ["stream=start_time,duration,nb_frames:format=duration"]
        + ["-of", "json", str(path)],
        capture_output=True,
        text=True,
        check=True,
    )
    return timeline_of(json.loads(out.stdout))


def timeline_of(probed: dict) -> dict:
    """:func:`timeline` from ffprobe's JSON."""
    stream = probed["streams"][0]
    duration = stream.get("duration") or (probed.get("format") or {}).get("duration")
    return {
        "start_s": float(stream.get("start_time") or 0),
        "duration_s": float(duration or 0),
        "frames": int(stream.get("nb_frames") or 0),
    }


def check_timing(source: dict, out: dict) -> None:
    """Raise unless the transcode (:func:`timeline`) starts when its source
    does, lasts as long (within a second: the source's last frames may be
    held longer) and has :data:`FPS` frames per second."""
    if abs(out["start_s"] - source["start_s"]) > 0.05:
        raise RuntimeError(
            f"the transcode starts at {out['start_s']:.3f} s, "
            f"its source at {source['start_s']:.3f} s"
        )
    if abs(out["duration_s"] - source["duration_s"]) > 1.0:
        raise RuntimeError(
            f"the transcode lasts {out['duration_s']:.1f} s, "
            f"its source {source['duration_s']:.1f} s"
        )
    if abs(out["frames"] - out["duration_s"] * FPS) > FPS:
        raise RuntimeError(
            f"the transcode has {out['frames']} frames in {out['duration_s']:.1f} s"
        )


def transcode(
    source: Path,
    out: Path,
    started: Callable[[subprocess.Popen], None] = lambda child: None,
    stopped: Callable[[], bool] = lambda: False,
    log: Callable[[str], None] = print,
    dataset: Path = DATASET,
    height: int | None = None,
) -> dict:
    """Transcode ``source`` (``height`` pixels tall, when known) into
    ``out`` at :data:`FPS` and at most :data:`HEIGHT` (see the module) and
    check its timing (:func:`check_timing`); returns the encoder's name,
    its ``settings`` and the ``seconds`` it took. ``started`` gets each
    ffmpeg process (to stop it); after a failure while ``stopped()``, the
    error is raised at once."""
    encoder, why = choose_encoder(dataset)
    if why:
        log(f"{source.stem}: transcoding with libx264: {why}")
    began = time.monotonic()
    while True:
        try:
            run(source, out, encoder, started, dataset, height)
            break
        except Recording:
            log(f"{source.stem}: the studio started recording, again with libx264")
            encoder = "x264"
        except RuntimeError as error:
            if encoder != "nvenc" or stopped():
                raise
            log(f"{source.stem}: NVENC failed, again with libx264: {error}")
            encoder = "x264"
        out.unlink(missing_ok=True)
    check_timing(timeline(source), timeline(out))
    settings = X264 if encoder == "x264" else NVENC
    scaled = [f"scale=-2:{HEIGHT}"] if (height or 0) > HEIGHT else []
    return {
        "encoder": settings[1],
        "settings": " ".join(settings[2:] + AUDIO + scaled),
        "seconds": round(time.monotonic() - began),
    }


def hud_times(waves: list[dict], count: int = 4) -> list[float]:
    """Moments to read the HUD at in both files: :data:`HUD_CHECK_AFTER_S`
    into ``count`` waves spread over the wave table (``start_video_s``)."""
    starts = sorted(
        w["start_video_s"]
        for w in waves
        if w["end_video_s"] - w["start_video_s"] > HUD_CHECK_AFTER_S + 1
    )
    if len(starts) > count:
        step = (len(starts) - 1) / (count - 1)
        starts = [starts[round(k * step)] for k in range(count)]
    return [round(s + HUD_CHECK_AFTER_S, 2) for s in starts]


def compare_hud(
    before: dict[float, tuple], after: dict[float, tuple]
) -> tuple[int, list[str]]:
    """At how many moments both HUD readings (:func:`agentzero.corpus.hud.read_at`)
    show a timer, and where the two timers differ."""
    both, differ = 0, []
    for t, (_, timer) in before.items():
        other = after.get(t)
        if timer is None or other is None or other[1] is None:
            continue
        both += 1
        if timer != other[1]:
            differ.append(f"{t:.1f} s: {timer} before, {other[1]} after")
    return both, differ
