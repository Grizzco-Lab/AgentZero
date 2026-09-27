"""Projection heads over frozen features and the symmetric InfoNCE loss.

Tiny data (tens of pairs) calls for tiny heads: a LayerNorm and one linear
layer per feature kind, dropout and Gaussian noise on the inputs, whole
frames dropped at random from a clip, a small embedding, and weight decay.
A video embedding is the sum over feature kinds of each kind's pooled
projection (so ``siglip + idm`` is the "concatenated" model), then
normalised; a text embedding is one projection of its text feature.
"""

import math

import torch
from torch import nn
from torch.nn import functional as F

EMBED_DIM = 64
"""Width of the shared embedding."""

DROPOUT = 0.3
"""Dropout on the (normalised) input features."""

TOKEN_DROPOUT = 0.2
"""Chance, in training, of dropping each frame token of a clip before
pooling (never all of them)."""

NOISE = 0.1
"""Standard deviation of the Gaussian noise added to the normalised input
features in training."""

INIT_TEMPERATURE = 0.07
"""CLIP's initial temperature; ``logit_scale`` learns its log inverse."""

MAX_SCALE = 100.0
"""Cap of the logit scale (temperature 0.01), as in CLIP."""


class TokenPool(nn.Module):
    """Pools ``[B, T, E]`` tokens into ``[B, E]``: their mean, or, with
    ``attention``, a learned query's softmax attention over them (a "tiny
    temporal attention": one query, no keys or values projected)."""

    def __init__(self, dim: int, pool: str = "mean"):
        super().__init__()
        if pool not in ("mean", "attention"):
            raise ValueError(f"unknown pooling {pool!r}")
        self.pool = pool
        self.query = nn.Parameter(torch.zeros(dim)) if pool == "attention" else None

    def forward(self, tokens: torch.Tensor, keep: torch.Tensor) -> torch.Tensor:
        """``keep`` bool ``[B, T]`` says which tokens count."""
        if self.query is None:
            weights = keep.float()
        else:
            scores = tokens @ self.query / math.sqrt(tokens.shape[-1])
            weights = torch.softmax(scores.masked_fill(~keep, -1e9), dim=1)
        weights = weights / weights.sum(1, keepdim=True).clamp(min=1e-6)
        return (tokens * weights.unsqueeze(-1)).sum(1)


class VideoHead(nn.Module):
    """One projection per feature kind, pooled over the clip's tokens and
    summed into a unit vector."""

    def __init__(
        self,
        dims: dict[str, int],
        embed_dim: int = EMBED_DIM,
        pool: str = "mean",
        dropout: float = DROPOUT,
        token_dropout: float = TOKEN_DROPOUT,
        noise: float = NOISE,
    ):
        """
        Args:
            dims: feature width per kind (``{"siglip": 768, "idm": 512}``).
            embed_dim: width of the shared embedding.
            pool: ``mean`` or ``attention`` over a clip's tokens.
        """
        super().__init__()
        self.norms = nn.ModuleDict({k: nn.LayerNorm(d) for k, d in dims.items()})
        self.projections = nn.ModuleDict(
            {k: nn.Linear(d, embed_dim) for k, d in dims.items()}
        )
        self.pools = nn.ModuleDict({k: TokenPool(embed_dim, pool) for k in dims})
        self.dropout = nn.Dropout(dropout)
        self.token_dropout = token_dropout
        self.noise = noise

    def forward(self, features: dict[str, torch.Tensor]) -> torch.Tensor:
        """``{kind: [B, T, D]}`` -> unit ``[B, embed_dim]``."""
        total = None
        for kind, x in features.items():
            x = self.norms[kind](x)
            if self.training and self.noise > 0:
                x = x + self.noise * torch.randn_like(x)
            tokens = self.projections[kind](self.dropout(x))
            keep = torch.ones(x.shape[:2], dtype=torch.bool, device=x.device)
            if self.training and self.token_dropout > 0:
                drop = torch.rand(x.shape[:2], device=x.device) < self.token_dropout
                # Never drop every token of a clip
                drop[torch.arange(len(x)), torch.randint(x.shape[1], (len(x),))] = False
                keep = ~drop
            pooled = self.pools[kind](tokens, keep)
            total = pooled if total is None else total + pooled
        return F.normalize(total, dim=-1)


class TextHead(nn.Module):
    """LayerNorm, dropout and one linear layer into a unit vector."""

    def __init__(
        self,
        dim: int,
        embed_dim: int = EMBED_DIM,
        dropout: float = DROPOUT,
        noise: float = NOISE,
    ):
        super().__init__()
        self.norm = nn.LayerNorm(dim)
        self.dropout = nn.Dropout(dropout)
        self.projection = nn.Linear(dim, embed_dim)
        self.noise = noise

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """``[B, D]`` -> unit ``[B, embed_dim]``."""
        x = self.norm(x)
        if self.training and self.noise > 0:
            x = x + self.noise * torch.randn_like(x)
        return F.normalize(self.projection(self.dropout(x)), dim=-1)


class Contrastive(nn.Module):
    """The two heads and the learned logit scale."""

    def __init__(
        self,
        video_dims: dict[str, int],
        text_dim: int,
        embed_dim: int = EMBED_DIM,
        pool: str = "mean",
        dropout: float = DROPOUT,
        token_dropout: float = TOKEN_DROPOUT,
        noise: float = NOISE,
    ):
        super().__init__()
        self.video = VideoHead(
            video_dims, embed_dim, pool, dropout, token_dropout, noise
        )
        self.text = TextHead(text_dim, embed_dim, dropout, noise)
        self.logit_scale = nn.Parameter(torch.tensor(math.log(1 / INIT_TEMPERATURE)))

    def scale(self) -> torch.Tensor:
        return self.logit_scale.exp().clamp(max=MAX_SCALE)


def multi_positive_ce(logits: torch.Tensor, positives: torch.Tensor) -> torch.Tensor:
    """Cross-entropy with several correct classes per row: ``-log`` of the
    softmax mass on the row's ``positives`` (bool, same shape), averaged."""
    hit = logits.masked_fill(~positives, float("-inf")).logsumexp(1)
    return (logits.logsumexp(1) - hit).mean()


def info_nce(
    video: torch.Tensor,
    text: torch.Tensor,
    scale: torch.Tensor,
    extra_video: torch.Tensor | None = None,
    positives: torch.Tensor | None = None,
) -> torch.Tensor:
    """Symmetric InfoNCE over ``B`` pairs of unit embeddings: cross-entropy of
    each text against every clip and of each clip against every text, with
    the matching one as the class. ``extra_video`` ``[M, E]`` adds clips
    without a text (hard negatives) to the candidates of the text-to-video
    direction. ``positives`` bool ``[B, B]`` (multi-positive InfoNCE) marks
    every clip that matches a text, for comments that share a clip; without
    it only the diagonal does."""
    logits = scale * text @ video.T  # [B, B]
    if positives is None:
        positives = torch.eye(len(text), dtype=torch.bool, device=text.device)
    if extra_video is not None and len(extra_video):
        t2v = torch.cat([logits, scale * text @ extra_video.T], 1)
        t2v_pos = F.pad(positives, (0, len(extra_video)), value=False)
    else:
        t2v, t2v_pos = logits, positives
    return 0.5 * (
        multi_positive_ce(t2v, t2v_pos) + multi_positive_ce(logits.T, positives.T)
    )
