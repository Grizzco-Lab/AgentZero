"""Log-mel spectrogram columns per video frame, the IDM's optional sound input.

The sound is mixed to mono and cut into :data:`WINDOW_MS` windows every
:data:`HOP_MS`; each window's power spectrum is summed into :data:`MEL_BANDS`
mel bands and log-compressed. At 30 fps a frame lasts 33 ms, about 3.3
columns, so each frame takes the :data:`COLUMNS_PER_FRAME` columns centred on
its middle. Everything here is plain ``torch`` (``torch.stft`` and a
triangular mel filter bank), with no audio library.
"""

import math

import torch

SAMPLE_RATE = 48_000
"""Sample rate of the recordings' Opus track."""

WINDOW_MS = 25.0
"""Length of one spectrogram window."""

HOP_MS = 10.0
"""Time between consecutive windows (spectrogram columns)."""

MEL_BANDS = 64
"""Mel bands per column."""

COLUMNS_PER_FRAME = 4
"""Columns taken around each video frame's middle."""

N_FFT = 2048
"""FFT size: the next power of two above a 25 ms window at 48 kHz (1200
samples); the window is zero-padded to it."""


def hz_to_mel(hz: torch.Tensor) -> torch.Tensor:
    """The HTK mel scale."""
    return 2595.0 * torch.log10(1.0 + hz / 700.0)


def mel_filters(
    n_fft: int = N_FFT, sample_rate: int = SAMPLE_RATE, bands: int = MEL_BANDS
) -> torch.Tensor:
    """Triangular mel filter bank ``[n_fft // 2 + 1, bands]``, from 0 Hz to
    Nyquist, each triangle peaking at 1."""
    freqs = torch.linspace(0, sample_rate / 2, n_fft // 2 + 1)
    top = hz_to_mel(torch.tensor(sample_rate / 2))
    mels = torch.linspace(0, float(top), bands + 2)
    points = 700.0 * (10 ** (mels / 2595.0) - 1.0)
    lower, middle, upper = points[:-2], points[1:-1], points[2:]
    rising = (freqs[:, None] - lower) / (middle - lower)
    falling = (upper - freqs[:, None]) / (upper - middle)
    return torch.clamp(torch.minimum(rising, falling), min=0.0)


def frame_log_mel(
    waveform: torch.Tensor, sample_rate: int, frames: int, fps: float
) -> torch.Tensor:
    """Log-mel spectrogram columns around each of ``frames`` video frames.

    Args:
        waveform: float ``[channels, samples]`` starting at the first frame.
        sample_rate: samples per second of ``waveform``.
        frames: number of video frames the sound covers.
        fps: video frame rate.

    Returns:
        float32 ``[frames, COLUMNS_PER_FRAME, MEL_BANDS]``: ``log(1e-6 +
        mel power)`` of the columns centred on each frame; columns before the
        start or past the end repeat the first or last one.
    """
    mono = waveform.float().mean(0)
    win = round(sample_rate * WINDOW_MS / 1000)
    hop = round(sample_rate * HOP_MS / 1000)
    n_fft = max(N_FFT, 1 << math.ceil(math.log2(win)))
    if mono.numel() < n_fft // 2 + 1:
        mono = torch.nn.functional.pad(mono, (0, n_fft // 2 + 1 - mono.numel()))
    spectrum = torch.stft(
        mono,
        n_fft,
        hop_length=hop,
        win_length=win,
        window=torch.hann_window(win),
        center=True,
        return_complex=True,
    )
    power = spectrum.abs() ** 2  # [n_fft // 2 + 1, columns]; column c at c * hop
    mel = torch.log(1e-6 + mel_filters(n_fft, sample_rate).T @ power).T
    middle = (torch.arange(frames) + 0.5) / fps * sample_rate / hop
    first = torch.round(middle - COLUMNS_PER_FRAME / 2).long()
    columns = first[:, None] + torch.arange(COLUMNS_PER_FRAME)
    return mel[columns.clamp(0, mel.shape[0] - 1)]
