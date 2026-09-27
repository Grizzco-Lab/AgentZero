"""Training the heads with cross-validation by video, and the metrics.

The data is tiny (tens of pairs on about a dozen videos), so every pair is
scored while held out: the videos are dealt into ``k`` folds (several VODs
can share a video, so the video is the unit), and for each fold the heads
train on the other folds' pairs, with two of those videos kept aside to
stop early, then embed everything. The whole thing is repeated over seeds,
and the metrics are reported as mean and standard deviation over seeds.

Metrics, for the held-out pairs:

- **clip -> comment** and **comment -> clip**: the rank of the true match
  among all ``N`` pairs' clips or comments (the whole gallery, embedded by
  the fold's heads); Recall@1/5/10 and the median rank, with chance
  ``k / N`` and ``(N + 1) / 2``.
- **within video**: for a comment, the rank of its clip among that video's
  clips: the pairs' clips and the hard negatives; Recall@1 and the mean
  reciprocal rank, with chance from each video's candidate count.
"""

import json
import math
import random
import statistics
import sys
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import torch
from torch.nn import functional as F

from agentzero.vtext.features import load_features
from agentzero.vtext.model import Contrastive, info_nce
from agentzero.vtext.pairs import Pair, read_pairs

FOLDS = 5
SEEDS = 3
EPOCHS = 400
"""Full-batch steps at most (all training pairs in each step)."""
LR = 1e-3
WEIGHT_DECAY = 0.05
PATIENCE = 30
"""Steps without a better early-stopping loss before training stops."""
EARLY_STOP_VIDEOS = 2
"""Training videos kept aside for early stopping in each fold."""

BATCHES = ("all", "video", "both")
"""What a comment is contrasted with in training: every training pair's
clip (``all``), only its own video's clips, pairs and hard negatives
(``video``: the in-batch negatives then match the within-video task), or
the sum of both losses."""


@dataclass
class Data:
    """Every pair's features, stacked."""

    pairs: list[Pair]
    negatives: list[Pair]
    video: dict[str, torch.Tensor]
    """Per kind, ``[N, T, D]`` for the pairs' clips."""
    neg_video: dict[str, torch.Tensor]
    """Per kind, ``[M, T, D]`` for the hard-negative clips."""
    text: torch.Tensor
    """``[N, D]`` for the pairs' comments."""
    groups: list[str]
    """Video key per pair."""
    keys: list[str]
    """Clip key per pair: comments about the same moment share one."""
    neg_groups: list[str]
    """Video key per hard negative."""

    @property
    def dims(self) -> dict[str, int]:
        return {k: v.shape[-1] for k, v in self.video.items()}

    def videos(self) -> list[str]:
        return sorted(set(self.groups))


def load_data(
    pairs_path: Path, features_path: Path, video_kinds: Sequence[str], text_kind: str
) -> Data:
    """The pairs with their cached features; pairs missing any are
    dropped with a note."""
    store = load_features(features_path)
    pairs = [p for p in read_pairs(pairs_path) if not p.negative]
    negatives = [p for p in read_pairs(pairs_path) if p.negative]

    def complete(p: Pair, text: bool) -> bool:
        ok = all(p.clip_key in store["video"][k] for k in video_kinds)
        return ok and (not text or p.id in store["text"][text_kind])

    kept = [p for p in pairs if complete(p, True)]
    negatives = [p for p in negatives if complete(p, False)]
    if len(kept) < len(pairs):
        print(f"{len(pairs) - len(kept)} pairs lack features", file=sys.stderr)
    return Data(
        pairs=kept,
        negatives=negatives,
        video={
            k: torch.stack([store["video"][k][p.clip_key] for p in kept])
            for k in video_kinds
        },
        neg_video={
            k: torch.stack([store["video"][k][p.clip_key] for p in negatives])
            if negatives
            else torch.zeros(0, *store["video"][k][kept[0].clip_key].shape)
            for k in video_kinds
        },
        text=torch.stack([store["text"][text_kind][p.id] for p in kept]),
        groups=[p.video_key for p in kept],
        keys=[p.clip_key for p in kept],
        neg_groups=[p.video_key for p in negatives],
    )


def make_folds(groups: Sequence[str], k: int, rng: random.Random) -> list[list[str]]:
    """Deals the distinct groups into ``k`` folds of about equal pair
    counts: shuffled, then largest first into the emptiest fold."""
    counts: dict[str, int] = {}
    for g in groups:
        counts[g] = counts.get(g, 0) + 1
    names = list(counts)
    rng.shuffle(names)
    names.sort(key=lambda g: -counts[g])
    k = min(k, len(names))
    folds: list[list[str]] = [[] for _ in range(k)]
    sizes = [0] * k
    for g in names:
        i = sizes.index(min(sizes))
        folds[i].append(g)
        sizes[i] += counts[g]
    return folds


def select(features: dict[str, torch.Tensor], idx: Sequence[int]) -> dict:
    index = torch.as_tensor(list(idx), dtype=torch.long)
    return {k: v[index] for k, v in features.items()}


def same_clip(keys: Sequence[str]) -> torch.Tensor:
    """``[B, B]`` bool: pairs ``i`` and ``j`` are about the same clip."""
    ids = {k: n for n, k in enumerate(dict.fromkeys(keys))}
    index = torch.as_tensor([ids[k] for k in keys])
    return index[:, None] == index[None, :]


def contrastive_loss(
    model: Contrastive,
    data: Data,
    idx: Sequence[int],
    neg_idx: Sequence[int],
    batch: str = "all",
    multi: bool = False,
) -> torch.Tensor:
    """InfoNCE of the pairs ``idx`` with the hard negatives ``neg_idx`` as
    extra clips, contrasted as :data:`BATCHES` says; ``multi`` counts every
    clip shared by a comment's moment as a match (multi-positive)."""
    video = model.video(select(data.video, idx))
    text = model.text(data.text[list(idx)])
    negatives = model.video(select(data.neg_video, neg_idx)) if neg_idx else None
    positives = same_clip([data.keys[i] for i in idx]) if multi else None
    scale = model.scale()
    loss = video.new_zeros(())
    if batch in ("all", "both"):
        loss = loss + info_nce(video, text, scale, negatives, positives)
    if batch in ("video", "both"):
        groups = [data.groups[i] for i in idx]
        neg_groups = [data.neg_groups[i] for i in neg_idx]
        losses = []
        for g in dict.fromkeys(groups):
            own = [n for n, gg in enumerate(groups) if gg == g]
            own_neg = [n for n, gg in enumerate(neg_groups) if gg == g]
            if len(own) + len(own_neg) < 2:
                continue
            index = torch.as_tensor(own)
            losses.append(
                info_nce(
                    video[index],
                    text[index],
                    scale,
                    negatives[own_neg] if own_neg else None,
                    positives[index][:, index] if multi else None,
                )
            )
        if losses:
            loss = loss + torch.stack(losses).mean()
    return loss


def fit(
    model: Contrastive,
    data: Data,
    train_idx: Sequence[int],
    stop_idx: Sequence[int],
    epochs: int = EPOCHS,
    lr: float = LR,
    weight_decay: float = WEIGHT_DECAY,
    patience: int = PATIENCE,
    batch: str = "all",
    multi: bool = False,
) -> dict:
    """Trains the heads on the pairs ``train_idx`` (full batch, AdamW), with
    the hard negatives of their videos as extra candidates, and keeps the
    weights with the lowest loss on ``stop_idx`` (with its videos'
    negatives). ``batch`` and ``multi`` choose the loss
    (:func:`contrastive_loss`). Returns the history: the best step and
    losses."""
    train_videos = {data.groups[i] for i in train_idx}
    stop_videos = {data.groups[i] for i in stop_idx}
    train_neg = [i for i, g in enumerate(data.neg_groups) if g in train_videos]
    stop_neg = [i for i, g in enumerate(data.neg_groups) if g in stop_videos]
    decay = [p for n, p in model.named_parameters() if p.ndim >= 2]
    rest = [p for n, p in model.named_parameters() if p.ndim < 2]
    optimizer = torch.optim.AdamW(
        [{"params": decay, "weight_decay": weight_decay}, {"params": rest}], lr=lr
    )
    best = (math.inf, 0, {k: v.clone() for k, v in model.state_dict().items()})
    history = []
    for step in range(epochs):
        model.train()
        loss = contrastive_loss(model, data, train_idx, train_neg, batch, multi)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        model.eval()
        with torch.no_grad():
            stop_loss = contrastive_loss(
                model, data, stop_idx, stop_neg, batch, multi
            ).item()
        history.append((step, loss.item(), stop_loss))
        if stop_loss < best[0] - 1e-4:
            best = (
                stop_loss,
                step,
                {k: v.clone() for k, v in model.state_dict().items()},
            )
        elif step - best[1] >= patience:
            break
    model.load_state_dict(best[2])
    model.eval()
    return {"best_step": best[1], "stop_loss": best[0], "steps": len(history)}


@torch.no_grad()
def embed(
    model: Contrastive, data: Data
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Unit embeddings of every pair's clip ``[N, E]``, every hard negative
    ``[M, E]`` and every comment ``[N, E]``."""
    model.eval()
    video = model.video(data.video)
    negatives = model.video(data.neg_video) if len(data.negatives) else video[:0]
    return video, negatives, model.text(data.text)


def ranks_of(similarity: torch.Tensor, truth: torch.Tensor) -> torch.Tensor:
    """1-based rank of the true candidate for each query row (ties count
    against the model)."""
    true = similarity.gather(1, truth.view(-1, 1))
    return (similarity >= true).sum(1)


def rank_lists(
    video: torch.Tensor,
    negatives: torch.Tensor,
    text: torch.Tensor,
    data: Data,
    held: Sequence[int],
) -> dict[str, list]:
    """For the held-out pairs: ``t2v`` and ``v2t`` ranks over the whole
    gallery, ``within`` ranks among the pair's video's clips, with each
    within query's candidate count in ``within_n``. A clip shared by
    several comments is one candidate: the other pairs on the same clip are
    left out of a query's candidates (in both directions), so that a copy
    of the true clip does not count as a miss.

    Two controls tell text matching from a prior over clips (a commented
    moment may just look unlike a random one): ``within_prior`` ranks the
    same candidates for a query that ignores the comment (the mean of all
    comment embeddings), and ``pairs`` / ``pairs_prior`` rank among the
    video's commented clips only (no hard negatives), for videos with more
    than one, with the counts in ``pairs_n``."""
    held_t = torch.as_tensor(list(held), dtype=torch.long)
    twins = same_clip(data.keys)[held_t]  # [H, N]
    twins[torch.arange(len(held_t)), held_t] = False
    sim = (text[held_t] @ video.T).masked_fill(twins, float("-inf"))  # [H, N]
    t2v = ranks_of(sim, held_t)
    v2t = ranks_of((video[held_t] @ text.T).masked_fill(twins, float("-inf")), held_t)
    prior = F.normalize(text.mean(0), dim=-1)
    within, within_n, within_prior = [], [], []
    pairs, pairs_n, pairs_prior = [], [], []
    for row, i in zip(sim, held):
        g = data.groups[i]
        same = [
            j
            for j, gg in enumerate(data.groups)
            if gg == g and (j == i or data.keys[j] != data.keys[i])
        ]
        neg = [j for j, gg in enumerate(data.neg_groups) if gg == g]
        truth = same.index(i)
        for query, out, out_pairs in (
            (text[i], within, pairs),
            (prior, within_prior, pairs_prior),
        ):
            scores = torch.cat([query @ video[same].T, query @ negatives[neg].T])
            out.append(int((scores >= scores[truth]).sum()))
            if len(same) > 1:
                own = scores[: len(same)]
                out_pairs.append(int((own >= own[truth]).sum()))
        within_n.append(len(same) + len(neg))
        if len(same) > 1:
            pairs_n.append(len(same))
    return {
        "t2v": t2v.tolist(),
        "v2t": v2t.tolist(),
        "within": within,
        "within_n": within_n,
        "within_prior": within_prior,
        "pairs": pairs,
        "pairs_prior": pairs_prior,
        "pairs_n": pairs_n,
    }


def summarize(ranks: dict[str, list], n: int) -> dict[str, float]:
    """Recall@1/5/10, median rank and MRR for both directions, the
    within-video Recall@1 and MRR, and the chance level of each."""
    out: dict[str, float] = {"n": n}
    for name in ("t2v", "v2t"):
        r = ranks[name]
        for k in (1, 5, 10):
            out[f"{name}_r{k}"] = sum(x <= k for x in r) / len(r)
            out[f"chance_r{k}"] = min(1.0, k / n)
        out[f"{name}_median"] = statistics.median(r)
        out[f"{name}_mrr"] = sum(1 / x for x in r) / len(r)
    out["chance_median"] = (n + 1) / 2
    out["chance_mrr"] = sum(1 / k for k in range(1, n + 1)) / n
    w, wn = ranks["within"], ranks["within_n"]
    out["within_r1"] = sum(x == 1 for x in w) / len(w)
    out["within_mrr"] = sum(1 / x for x in w) / len(w)
    out["within_chance_r1"] = sum(1 / c for c in wn) / len(wn)
    out["within_chance_mrr"] = sum(
        sum(1 / k for k in range(1, c + 1)) / c for c in wn
    ) / len(wn)
    out["within_candidates"] = sum(wn) / len(wn)
    if "within_prior" in ranks:
        out["within_prior_r1"] = sum(x == 1 for x in ranks["within_prior"]) / len(w)
    p, pn = ranks.get("pairs", []), ranks.get("pairs_n", [])
    if p:
        out["pairs_r1"] = sum(x == 1 for x in p) / len(p)
        out["pairs_prior_r1"] = sum(x == 1 for x in ranks["pairs_prior"]) / len(p)
        out["pairs_chance_r1"] = sum(1 / c for c in pn) / len(pn)
        out["pairs_mrr"] = sum(1 / x for x in p) / len(p)
        out["pairs_chance_mrr"] = sum(
            sum(1 / k for k in range(1, c + 1)) / c for c in pn
        ) / len(pn)
    return out


def aggregate(runs: list[dict[str, float]]) -> tuple[dict, dict]:
    """Mean and standard deviation of each metric over runs."""
    mean = {k: statistics.fmean(r[k] for r in runs) for k in runs[0]}
    std = {
        k: (statistics.pstdev(r[k] for r in runs) if len(runs) > 1 else 0.0)
        for k in runs[0]
    }
    return mean, std


def cross_validate(
    data: Data,
    pool: str = "mean",
    embed_dim: int = 64,
    folds: int = FOLDS,
    seeds: Sequence[int] = tuple(range(SEEDS)),
    epochs: int = EPOCHS,
    lr: float = LR,
    weight_decay: float = WEIGHT_DECAY,
    patience: int = PATIENCE,
    fraction: float = 1.0,
    dropout: float | None = None,
    batch: str = "all",
    multi: bool = False,
) -> dict:
    """Trains and scores the heads over folds by video and seeds.

    ``fraction`` keeps that share of each fold's training pairs (for a
    learning curve); the held-out pairs are always all of the fold's.
    """
    from agentzero.vtext.model import DROPOUT

    per_seed = []
    fits = []
    for seed in seeds:
        rng = random.Random(seed)
        torch.manual_seed(seed)
        all_ranks: dict[str, list] = {}
        for held_videos in make_folds(data.groups, folds, rng):
            held = [i for i, g in enumerate(data.groups) if g in held_videos]
            rest_videos = [v for v in data.videos() if v not in held_videos]
            rng.shuffle(rest_videos)
            stop_videos = set(rest_videos[:EARLY_STOP_VIDEOS])
            train = [
                i
                for i, g in enumerate(data.groups)
                if g not in held_videos and g not in stop_videos
            ]
            stop = [i for i, g in enumerate(data.groups) if g in stop_videos]
            if fraction < 1.0:
                rng.shuffle(train)
                train = sorted(train[: max(2, round(fraction * len(train)))])
            model = Contrastive(
                data.dims,
                data.text.shape[-1],
                embed_dim,
                pool,
                dropout=DROPOUT if dropout is None else dropout,
            )
            fits.append(
                fit(
                    model,
                    data,
                    train,
                    stop,
                    epochs,
                    lr,
                    weight_decay,
                    patience,
                    batch,
                    multi,
                )
            )
            video, negatives, text = embed(model, data)
            for k, v in rank_lists(video, negatives, text, data, held).items():
                all_ranks.setdefault(k, []).extend(v)
        per_seed.append(summarize(all_ranks, len(data.pairs)))
    mean, std = aggregate(per_seed)
    return {
        "n_pairs": len(data.pairs),
        "n_negatives": len(data.negatives),
        "n_videos": len(data.videos()),
        "folds": min(folds, len(data.videos())),
        "seeds": list(seeds),
        "fraction": fraction,
        "train_pairs": round(
            fraction * len(data.pairs) * (1 - 1 / min(folds, len(data.videos())))
        ),
        "best_steps": statistics.fmean(f["best_step"] for f in fits),
        "per_seed": per_seed,
        "mean": mean,
        "std": std,
    }


def save_results(path: Path, results: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        json.dump(results, f, indent=1)


def load_results(path: Path) -> dict:
    with open(path) as f:
        return json.load(f)
