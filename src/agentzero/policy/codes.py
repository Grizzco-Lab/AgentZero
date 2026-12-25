"""Whether a part of a network says anything of the picture.

ev13's reader was one vector for every frame from its first epoch on, and
nothing in its logs showed it: the loss fell through the frames' own tokens
and the reader's gates opened (found on 12-24 with the measures of SADL,
arXiv 2611.21596). So a pixel policy's epochs log, for each of its codes,
what all of them have in common (:func:`common_share`) and in how many
directions the rest goes (:func:`effective_rank`), and its steps the first
of them.
"""

import torch


def common_share(codes: torch.Tensor) -> float:
    """The share of the energy of ``codes`` ``[N, D]`` that is their mean's:
    0 when they have nothing in common, 1 when they are one vector."""
    x = codes.double()
    whole = x.square().sum()
    if whole <= 0:
        return 1.0
    return float(1 - (x - x.mean(0)).square().sum() / whole)


def effective_rank(codes: torch.Tensor) -> float:
    """The number of directions ``codes`` ``[N, D]`` vary in about their mean:
    the exponential of the entropy of their covariance's spectrum (at most
    ``N - 1`` and ``D``)."""
    x = codes.double()
    x = x - x.mean(0)
    gram = x @ x.T if x.shape[0] <= x.shape[1] else x.T @ x
    share = torch.linalg.eigvalsh(gram).clamp(min=0)
    if share.sum() <= 0:
        return 0.0
    share = share / share.sum()
    return float(torch.exp(-(share * share.clamp(min=1e-30).log()).sum()))


def attended(weights: torch.Tensor) -> float:
    """How many cells an attention's queries spread over: the median over
    all of them of the exponential of the entropy of ``weights`` ``[...,
    cells]``."""
    w = weights.detach().double()
    return float(torch.exp(-(w * w.clamp(min=1e-30).log()).sum(-1)).median())
