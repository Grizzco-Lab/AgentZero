"""SigLIP zero-shot retrieval and the results table.

Zero-shot needs no training: a clip is the mean of its frames' SigLIP
image features and a comment its SigLIP text feature, both normalised,
and their cosine similarity ranks the candidates, with the same metrics as
the trained heads (:mod:`agentzero.vtext.train`), over every pair at once.
"""

import math
from pathlib import Path

import torch
from torch.nn import functional as F

from agentzero.vtext.train import Data, load_data, rank_lists, summarize

ZERO_SHOT_KINDS = {
    "siglip": ("siglip",),
    "hud": ("hud",),
    "siglip+hud": ("siglip", "hud"),
}
"""Zero-shot variants: which frame features (summed after normalising)
face the text feature."""


def zero_shot_embeddings(
    data: Data, kinds: tuple[str, ...]
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Clip, hard-negative and comment embeddings without any training."""

    def clips(features: dict[str, torch.Tensor]) -> torch.Tensor:
        total = sum(F.normalize(features[k].float().mean(1), dim=-1) for k in kinds)
        return F.normalize(total, dim=-1)

    return clips(data.video), clips(data.neg_video), F.normalize(data.text, dim=-1)


def zero_shot(pairs_path: Path, features_path: Path) -> dict[str, dict]:
    """Results per variant of :data:`ZERO_SHOT_KINDS`, in the format of
    :func:`~agentzero.vtext.train.cross_validate` (one "seed")."""
    out = {}
    for name, kinds in ZERO_SHOT_KINDS.items():
        data = load_data(pairs_path, features_path, kinds, "siglip")
        video, negatives, text = zero_shot_embeddings(data, kinds)
        ranks = rank_lists(video, negatives, text, data, range(len(data.pairs)))
        metrics = summarize(ranks, len(data.pairs))
        out[name] = {
            "n_pairs": len(data.pairs),
            "n_negatives": len(data.negatives),
            "n_videos": len(data.videos()),
            "seeds": [],
            "per_seed": [metrics],
            "mean": metrics,
            "std": {k: 0.0 for k in metrics},
        }
    return out


COLUMNS = (
    ("t2v_r1", "comment→clip R@1"),
    ("t2v_r5", "R@5"),
    ("t2v_r10", "R@10"),
    ("t2v_median", "median rank"),
    ("v2t_r1", "clip→comment R@1"),
    ("v2t_r5", "R@5"),
    ("v2t_r10", "R@10"),
    ("v2t_median", "median rank"),
    ("within_r1", "within-video R@1"),
    ("within_mrr", "MRR"),
    ("within_prior_r1", "within, text-free R@1"),
    ("pairs_r1", "among commented R@1"),
    ("pairs_prior_r1", "among commented, text-free R@1"),
)


def cell(mean: dict, std: dict, key: str) -> str:
    if key not in mean:
        return "–"
    m, s = mean[key], std.get(key, 0.0)
    if key.endswith("median"):
        return f"{m:.1f}" if s == 0 else f"{m:.1f} ± {s:.1f}"
    return f"{m:.2f}" if s == 0 else f"{m:.2f} ± {s:.2f}"


def table(rows: list[tuple[str, dict]]) -> str:
    """A Markdown table of the results, chance first (from the first
    row's pair counts). Trained rows show mean ± std over seeds."""
    if not rows:
        return ""
    first = rows[0][1]["mean"]
    lines = [
        "| model | " + " | ".join(c[1] for c in COLUMNS) + " |",
        "|" + "---|" * (len(COLUMNS) + 1),
    ]
    chance = {
        "t2v_r1": first["chance_r1"],
        "t2v_r5": first["chance_r5"],
        "t2v_r10": first["chance_r10"],
        "t2v_median": first["chance_median"],
        "v2t_r1": first["chance_r1"],
        "v2t_r5": first["chance_r5"],
        "v2t_r10": first["chance_r10"],
        "v2t_median": first["chance_median"],
        "within_r1": first["within_chance_r1"],
        "within_mrr": first["within_chance_mrr"],
        "within_prior_r1": first["within_chance_r1"],
        "pairs_r1": first.get("pairs_chance_r1", math.nan),
        "pairs_prior_r1": first.get("pairs_chance_r1", math.nan),
    }
    lines.append(
        f"| chance (N = {first['n']}) | "
        + " | ".join(cell(chance, {}, k) for k, _ in COLUMNS)
        + " |"
    )
    for name, results in rows:
        lines.append(
            f"| {name} | "
            + " | ".join(cell(results["mean"], results["std"], k) for k, _ in COLUMNS)
            + " |"
        )
    return "\n".join(lines)
