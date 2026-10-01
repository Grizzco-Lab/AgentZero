"""The game's sound for the state encoder: log-mel spectrograms beside the
store's frames.

Every Salmonid's spawn and attack has its own sound, and a player hears a
Steelhead charging or a Flyfish locking on before either shows on screen,
so the encoder gets the sound too. The player's sessions carry the game's
sound alone (Opus, 48 kHz stereo, starting with the first frame); Azu's
streams mix his voice and music into it.

Each entry's sound is decoded once by ffmpeg at :data:`RATE` Hz, both
channels kept (left and right tell where a sound comes from), and turned
into a log-mel spectrogram (:func:`log_mel`: :data:`BANDS` mel bands from
:data:`LOW_HZ` to :data:`HIGH_HZ`, a :data:`WINDOW`-sample window every
:data:`HOP` samples, 100 a second, in decibels): ``audio.npz`` in the
entry's folder, ``mel`` float16 ``[T, 2, BANDS]`` and ``start_s`` (the
source time of its first column), and the same ``mel`` as
``audio-mel.npy``, which training memory-maps. A store frame's sound is the
:data:`FRAME_HOPS` columns (0.1 s) up to its time (:func:`frame_windows`),
so that a frame never hears what comes after it.

Usage::

    uv run python -m agentzero.state.audio [--store DIR] [--sessions-only]
"""

import argparse
import json
import subprocess
import time
from pathlib import Path

import numpy as np
import torch

from agentzero.state.store import STORE, entries, entry_name, save_npy, save_npz

RATE = 16000
WINDOW = 400
"""25 ms."""
HOP = 160
"""10 ms: 100 columns a second."""
FFT = 512
BANDS = 64
LOW_HZ = 50.0
HIGH_HZ = 8000.0
FLOOR_DB = -100.0
"""The quietest level kept (silence)."""

HOPS_PER_S = RATE // HOP

FRAME_HOPS = 10
"""Columns per store frame (0.1 s, the store's frame interval)."""


def has_sound(path: Path) -> bool:
    """Whether a file has a sound track (some early sessions have none)."""
    out = subprocess.run(
        ["ffprobe", "-v", "error", "-select_streams", "a", "-show_entries",
         "stream=index", "-of", "csv=p=0", str(path)],
        capture_output=True, text=True, check=True,
    ).stdout  # fmt: skip
    return bool(out.strip())


def decode(path: Path, start_s: float = 0.0, duration_s: float | None = None):
    """float32 ``[2, N]``: a file's sound at :data:`RATE` Hz, both channels
    (a mono track is doubled), from ``start_s`` for ``duration_s``."""
    command = ["ffmpeg", "-v", "error", "-nostdin"]
    if start_s > 0:
        command += ["-ss", f"{start_s:.3f}"]
    command += ["-i", str(path)]
    if duration_s is not None:
        command += ["-t", f"{duration_s:.3f}"]
    command += ["-vn", "-ac", "2", "-ar", str(RATE), "-f", "f32le", "pipe:1"]
    raw = subprocess.run(command, capture_output=True, check=True).stdout
    return np.frombuffer(raw, np.float32).reshape(-1, 2).T.copy()


def mel_filters() -> torch.Tensor:
    """float32 ``[FFT // 2 + 1, BANDS]`` (Slaney's mel scale and areas)."""
    from transformers.audio_utils import mel_filter_bank

    return torch.from_numpy(
        mel_filter_bank(
            FFT // 2 + 1,
            BANDS,
            LOW_HZ,
            HIGH_HZ,
            RATE,
            norm="slaney",
            mel_scale="slaney",
        ).astype(np.float32)
    )


def log_mel(wave: np.ndarray, filters: torch.Tensor | None = None) -> np.ndarray:
    """float32 ``[T, channels, BANDS]`` in decibels from samples
    ``[channels, N]``; column ``j`` covers the window centred on sample
    ``j * HOP``."""
    filters = mel_filters() if filters is None else filters
    x = torch.from_numpy(np.ascontiguousarray(wave))
    spec = torch.stft(
        x,
        FFT,
        HOP,
        WINDOW,
        torch.hann_window(WINDOW),
        center=True,
        return_complex=True,
    )  # [channels, FFT // 2 + 1, T]
    power = spec.abs() ** 2
    mel = torch.einsum("cft,fb->tcb", power, filters)
    db = 10 * torch.log10(mel.clamp(min=1e-10))
    return db.clamp(min=FLOOR_DB).numpy()


def frame_windows(
    mel: np.ndarray, start_s: float, t_s: np.ndarray, hops: int = FRAME_HOPS
) -> np.ndarray:
    """float32 ``[K, hops, channels, BANDS]``: the ``hops`` columns up to
    each time in ``t_s`` (source seconds; silence before the first column
    and past the last)."""
    end = np.round((np.asarray(t_s, np.float64) - start_s) * HOPS_PER_S).astype(int)
    index = end[:, None] + np.arange(-hops + 1, 1)[None]
    ok = (index >= 0) & (index < len(mel))
    out = np.full((len(end), hops, *mel.shape[1:]), FLOOR_DB, np.float32)
    out[ok] = mel[index[ok]]
    return out


def audio_pass(entry: Path) -> dict | None:
    """``audio.npz`` of a store entry from its source's sound: a session
    segment's whole file, a corpus job's span. Returns a summary, None
    when the source has no sound track (nothing written)."""
    meta = json.loads((entry / "meta.json").read_text())
    if not has_sound(Path(meta["video"])):
        return None
    t = np.load(entry / "signals.npz")["t_s"].astype(np.float64)
    if meta.get("kind") == "session":
        start = 0.0
        duration = None
    else:
        start = max(0.0, float(t[0]) - 1.0)
        duration = float(t[-1]) - start + 1.0
    wave = decode(Path(meta["video"]), start, duration)
    mel = log_mel(wave)
    save_npz(
        entry / "audio.npz",
        {"mel": mel.astype(np.float16), "start_s": np.array(start)},
    )
    save_npy(entry / "audio-mel.npy", mel.astype(np.float16))
    loud = float((mel.max(2) > -40).mean())
    return {"columns": len(mel), "seconds": len(mel) / HOPS_PER_S, "loud": loud}


def load_frames_audio(entry: Path, t_s: np.ndarray) -> np.ndarray | None:
    """float32 ``[K, FRAME_HOPS, 2, BANDS]`` of an entry's frames, None
    without ``audio.npz``."""
    path = entry / "audio.npz"
    if not path.is_file():
        return None
    data = np.load(path)
    return frame_windows(data["mel"].astype(np.float32), float(data["start_s"]), t_s)


def main() -> None:
    """Command line entry point."""
    parser = argparse.ArgumentParser(description="The store entries' sound.")
    parser.add_argument("--store", type=Path, default=STORE)
    parser.add_argument(
        "--sessions-only",
        action="store_true",
        help="only the player's sessions (the game's sound alone)",
    )
    parser.add_argument("--limit", type=int, default=0)
    args = parser.parse_args()
    done = 0
    for entry in entries(args.store):
        name = entry_name(args.store, entry)
        if args.sessions_only and not name.startswith("sessions/"):
            continue
        if (entry / "audio.npz").is_file():
            continue
        started = time.time()
        summary = audio_pass(entry)
        if summary is None:
            print(f"{name}: no sound track", flush=True)
            continue
        done += 1
        print(
            f"{name}: {summary['seconds']:.0f} s of sound in {time.time() - started:.1f} s, loud {summary['loud']:.0%}",
            flush=True,
        )
        if args.limit and done >= args.limit:
            break
    print(f"done; {done} entries", flush=True)


if __name__ == "__main__":
    main()
