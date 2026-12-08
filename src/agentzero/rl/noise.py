"""Temporally correlated exploration: pink noise (Eberhard et al., 2023).

Its spectrum has every time scale, so a hold of a second and a half happens by
itself where independent noise at each step would never release late enough. For
the sticks it replaces a Gaussian's noise. For the buttons it goes through the
normal's distribution function to a uniform number, so each button's marginal
chance is still exactly the policy's, only its presses come in runs.
"""

import numpy as np
from scipy.special import ndtr


def pink(length: int, dims: int, rng: np.random.Generator) -> np.ndarray:
    """``[length, dims]`` of noise of unit variance whose power falls as 1/f."""
    spectrum = rng.normal(size=(dims, length // 2 + 1)) + 1j * rng.normal(
        size=(dims, length // 2 + 1)
    )
    f = np.fft.rfftfreq(length)
    f[0] = f[1] if length > 1 else 1.0
    x = np.fft.irfft(spectrum / np.sqrt(f), n=length, axis=-1)
    x = (x - x.mean(-1, keepdims=True)) / x.std(-1, keepdims=True)
    return x.T


class Exploration:
    """Fresh pink noise for each stretch of decisions."""

    def __init__(self, continuous: int, buttons: int, rng: np.random.Generator, length: int = 2048):
        self.rng = rng
        self.length = length
        self.dims = continuous + buttons
        self.continuous = continuous
        self.at = length

    def next(self) -> tuple[np.ndarray, np.ndarray]:
        """Gaussian noise for the sticks and uniform numbers for the buttons."""
        if self.at >= self.length:
            self.table = pink(self.length, self.dims, self.rng)
            self.at = 0
        row = self.table[self.at]
        self.at += 1
        return row[: self.continuous], ndtr(row[self.continuous :])
