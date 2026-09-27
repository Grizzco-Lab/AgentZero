"""Glossary entities in the comments, and per-entity presence probes.

A cheaper supervision than contrastive learning over free text: each
comment is tagged with the Cuttlefish glossary's entities it names
(bosses, wave events, specials, and the techniques and mechanics taught in
the studio), and a clip is labelled with the entities of every comment
about it. A linear probe per entity on the clip's frozen features then
answers "is a Stinger being discussed at this moment?", scored by video
held out.

The glossary lives in the knowledge folder (read only here): ``terms/*.json``
(generated from stat.ink: one file per list, each term with its names per
language) and ``glossary-user.toml`` (terms and aliases approved in the
studio's Translate view).
"""

import json
import math
import random
import re
import statistics
import tomllib
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path

import torch
from torch.nn import functional as F

from agentzero.vtext.features import load_features
from agentzero.vtext.pairs import Pair, read_pairs
from agentzero.vtext.train import make_folds

TERM_KINDS = ("boss", "event", "special")
"""Kinds of the generated terms that a comment about a moment can name
(weapons, gear and stages describe the whole video)."""

GAMES = ("S2", "S3")

SKIPPED_TERMS = {"event", "known-occurrence", "normal", "any-special"}
"""Generated terms that are list headings rather than entities."""

LANGUAGES = ("en", "ja")
"""Forms of the generated terms matched in the comments."""

MIN_POSITIVES = 8
"""Fewest clips with an entity for a probe."""

MIN_VIDEOS = 4
"""Fewest videos those clips come from."""


@dataclass
class Entity:
    """A glossary term and the ways a comment writes it."""

    id: str
    name: str
    kind: str
    forms: set[str] = field(default_factory=set)


def load_entities(knowledge: Path) -> dict[str, Entity]:
    """The taggable entities of the glossary, by id: the generated
    :data:`TERM_KINDS` of both games, the approved user terms, and the
    approved aliases added to their term's forms."""
    out: dict[str, Entity] = {}
    for path in sorted((knowledge / "terms").glob("*.json")):
        with open(path, encoding="utf-8") as f:
            doc = json.load(f)
        for term in doc.get("terms", []):
            kind = term.get("kind")
            if kind not in TERM_KINDS or term.get("game") not in GAMES:
                continue
            if term["id"] in SKIPPED_TERMS:
                continue
            forms = term.get("forms", {})
            name = (forms.get("en") or [term["id"]])[0]
            entity = out.setdefault(term["id"], Entity(term["id"], name, kind))
            for lang in LANGUAGES:
                entity.forms.update(forms.get(lang, []))
    user = knowledge / "glossary-user.toml"
    if user.is_file():
        with open(user, "rb") as f:
            glossary = tomllib.load(f)
        for term in glossary.get("term", []):
            if term.get("status") != "approved":
                continue
            entity = out.setdefault(
                term["id"], Entity(term["id"], term["name"], term["kind"])
            )
            entity.forms.add(term["name"])
        for alias in glossary.get("alias", []):
            if alias.get("status") == "approved" and alias["term"] in out:
                out[alias["term"]].forms.add(alias["text"])
    for entity in out.values():
        entity.forms = {f for f in entity.forms if len(f.strip()) >= 2}
    return out


def form_pattern(form: str) -> str:
    """A regex for one written form: case and the separators between its
    words (space, hyphen, apostrophe or none) are free, a plural ``s`` or
    ``es`` may follow, and Latin forms need word boundaries."""
    words = [re.escape(w) for w in re.split(r"[\s\-'’]+", form.strip()) if w]
    body = r"[\s\-'’]*".join(words)
    if re.search(r"[A-Za-z0-9]", form):
        return rf"(?<![A-Za-z0-9]){body}(?:e?s)?(?![A-Za-z0-9])"
    return body


class Tagger:
    """Finds the entities a text names."""

    def __init__(self, entities: dict[str, Entity]):
        self.entities = entities
        self.patterns = {
            e.id: re.compile(
                "|".join(form_pattern(f) for f in sorted(e.forms, key=len)[::-1]),
                re.IGNORECASE,
            )
            for e in entities.values()
            if e.forms
        }

    def __call__(self, text: str) -> set[str]:
        return {k for k, p in self.patterns.items() if p.search(text)}


@dataclass
class Clips:
    """The distinct clips of the pairs with their entity labels."""

    keys: list[str]
    groups: list[str]
    """Video key per clip."""
    labels: dict[str, torch.Tensor]
    """Per entity, bool ``[C]``: a comment about the clip names it."""


def label_clips(pairs: Sequence[Pair], tagger: Tagger) -> Clips:
    """One row per distinct clip of the pairs (comments on the same moment
    share it), labelled with the union of its comments' entities."""
    tags: dict[str, set[str]] = {}
    groups: dict[str, str] = {}
    for p in pairs:
        if p.negative or not p.text:
            continue
        tags.setdefault(p.clip_key, set()).update(tagger(p.text))
        groups[p.clip_key] = p.video_key
    keys = list(tags)
    labels = {
        e: torch.tensor([e in tags[k] for k in keys])
        for e in sorted({e for t in tags.values() for e in t})
    }
    return Clips(keys, [groups[k] for k in keys], labels)


def clip_features(
    store: dict, keys: Sequence[str], kinds: Sequence[str]
) -> torch.Tensor:
    """``[C, D]``: each kind's tokens averaged over the clip, standardised
    per dimension over the clips, concatenated."""
    parts = []
    for kind in kinds:
        x = torch.stack([store["video"][kind][k].float().mean(0) for k in keys])
        parts.append((x - x.mean(0)) / x.std(0).clamp(min=1e-6))
    return torch.cat(parts, 1)


def auroc(scores: torch.Tensor, labels: torch.Tensor) -> float:
    """Area under the ROC curve (ties count half)."""
    pos, neg = scores[labels], scores[~labels]
    if not len(pos) or not len(neg):
        return math.nan
    diff = pos[:, None] - neg[None, :]
    return float(((diff > 0).float() + 0.5 * (diff == 0).float()).mean())


def average_precision(scores: torch.Tensor, labels: torch.Tensor) -> float:
    order = torch.argsort(scores, descending=True)
    hits = labels[order].float()
    precision = hits.cumsum(0) / torch.arange(1, len(hits) + 1)
    return float((precision * hits).sum() / hits.sum().clamp(min=1))


def null_auroc_std(positives: int, negatives: int) -> float:
    """Standard deviation of the AUROC of random scores (Mann-Whitney)."""
    return math.sqrt((positives + negatives + 1) / (12 * positives * negatives))


def fit_probe(
    x: torch.Tensor, y: torch.Tensor, weight_decay: float, steps: int = 300
) -> torch.nn.Linear:
    """L2-regularised logistic regression, positives weighted up to balance
    the classes, full batch L-BFGS."""
    probe = torch.nn.Linear(x.shape[1], 1)
    pos_weight = (len(y) - y.sum()).clamp(min=1) / y.sum().clamp(min=1)
    optimizer = torch.optim.LBFGS(probe.parameters(), max_iter=steps)
    target = y.float()

    def closure():
        optimizer.zero_grad()
        logits = probe(x).squeeze(1)
        loss = F.binary_cross_entropy_with_logits(logits, target, pos_weight=pos_weight)
        loss = loss + weight_decay * probe.weight.pow(2).sum()
        loss.backward()
        return loss

    optimizer.step(closure)
    return probe


def probe_scores(
    x: torch.Tensor,
    y: torch.Tensor,
    groups: Sequence[str],
    folds: int,
    seed: int,
    weight_decay: float,
) -> torch.Tensor:
    """Held-out probe scores for every clip, folds by video."""
    scores = torch.zeros(len(y))
    for held_videos in make_folds(groups, folds, random.Random(seed)):
        held = torch.tensor([g in held_videos for g in groups])
        if y[~held].sum() == 0:
            continue
        probe = fit_probe(x[~held], y[~held], weight_decay)
        with torch.no_grad():
            scores[held] = probe(x[held]).squeeze(1)
    return scores


def zero_shot_scores(
    store: dict, keys: Sequence[str], prompt_features: torch.Tensor
) -> torch.Tensor:
    """Cosine similarity of each clip's mean SigLIP frame feature with a
    prompt's SigLIP text feature."""
    x = torch.stack([store["video"]["siglip"][k].float().mean(0) for k in keys])
    return F.normalize(x, dim=-1) @ F.normalize(prompt_features.float(), dim=-1)


PROMPT = "a screenshot of Splatoon Salmon Run showing {}"
"""The zero-shot prompt for an entity's English name."""


def evaluate(
    pairs_path: Path,
    features_path: Path,
    knowledge: Path,
    kinds_list: Sequence[Sequence[str]],
    folds: int = 5,
    seeds: Sequence[int] = (0, 1, 2),
    weight_decay: float = 1e-2,
    prompts: dict[str, torch.Tensor] | None = None,
    permutations: int = 0,
) -> dict:
    """Per entity with :data:`MIN_POSITIVES` clips on :data:`MIN_VIDEOS`
    videos: its counts and, per feature set of ``kinds_list``, the
    held-out AUROC and average precision (mean over seeds), with the
    random-score AUROC's standard deviation and the base rate; with
    ``prompts`` (SigLIP text features per entity), the zero-shot AUROC.

    ``permutations`` > 0 adds a null for the macro-average AUROC of each
    feature set (``null_macro``): the clips' label sets shuffled together
    (so entities that go together still do), probed with the first seed."""
    store = load_features(features_path)
    pairs = [p for p in read_pairs(pairs_path) if not p.negative]
    entities = load_entities(knowledge)
    clips = label_clips(pairs, Tagger(entities))
    have = [
        i
        for i, k in enumerate(clips.keys)
        if all(k in store["video"][kind] for ks in kinds_list for kind in ks)
    ]
    keys = [clips.keys[i] for i in have]
    groups = [clips.groups[i] for i in have]
    labels = {e: y[have] for e, y in clips.labels.items()}
    tagged = sum(bool(any(y[i] for y in labels.values())) for i in range(len(keys)))
    out = {
        "clips": len(keys),
        "videos": len(set(groups)),
        "tagged_clips": tagged,
        "entities": [],
    }
    features = {"+".join(ks): clip_features(store, keys, ks) for ks in kinds_list}
    # The control: one probe for "a comment here names some entity", its
    # held-out scores used for every entity; an entity's probe only tells
    # entities apart where it beats this
    anything = torch.stack(list(labels.values())).any(0)
    generic = {}
    for name, x in features.items():
        torch.manual_seed(seeds[0])
        generic[name] = probe_scores(x, anything, groups, folds, seeds[0], weight_decay)
    for e, y in sorted(labels.items(), key=lambda kv: -int(kv[1].sum())):
        n_pos = int(y.sum())
        videos = {g for g, v in zip(groups, y) if v}
        if n_pos < MIN_POSITIVES or len(videos) < MIN_VIDEOS:
            continue
        row = {
            "id": e,
            "name": entities[e].name,
            "kind": entities[e].kind,
            "positives": n_pos,
            "videos": len(videos),
            "base_rate": n_pos / len(y),
            "null_std": null_auroc_std(n_pos, len(y) - n_pos),
            "probes": {},
        }
        for name, x in features.items():
            aucs, aps = [], []
            for seed in seeds:
                torch.manual_seed(seed)
                s = probe_scores(x, y, groups, folds, seed, weight_decay)
                aucs.append(auroc(s, y))
                aps.append(average_precision(s, y))
            row["probes"][name] = {
                "auroc": statistics.fmean(aucs),
                "auroc_std": statistics.pstdev(aucs),
                "ap": statistics.fmean(aps),
                "generic_auroc": auroc(generic[name], y),
            }
        if prompts and e in prompts:
            s = zero_shot_scores(store, keys, prompts[e])
            row["zero_shot"] = {"auroc": auroc(s, y), "ap": average_precision(s, y)}
        out["entities"].append(row)
    kept = [labels[r["id"]] for r in out["entities"]]
    if permutations and kept:
        out["null_macro"] = {name: [] for name in features}
        rng = torch.Generator().manual_seed(1234)
        for _ in range(permutations):
            order = torch.randperm(len(keys), generator=rng)
            for name, x in features.items():
                torch.manual_seed(seeds[0])
                aucs = [
                    auroc(
                        probe_scores(
                            x, y[order], groups, folds, seeds[0], weight_decay
                        ),
                        y[order],
                    )
                    for y in kept
                ]
                out["null_macro"][name].append(statistics.fmean(aucs))
    return out


def table(results: dict, kinds_list: Sequence[str]) -> str:
    """A Markdown table of :func:`evaluate`'s results, with each feature
    set's macro-average AUROC last; the generic control follows each
    AUROC after a slash."""
    head = ["entity", "clips", "videos", "base rate", "null σ", "zero-shot"]
    head += [f"{k} AUROC" for k in kinds_list]
    lines = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    rows = results["entities"]
    for r in rows:
        zs = r.get("zero_shot", {}).get("auroc", math.nan)
        cells = [
            f"{r['name']} ({r['kind']})",
            str(r["positives"]),
            str(r["videos"]),
            f"{r['base_rate']:.2f}",
            f"{r['null_std']:.2f}",
            f"{zs:.2f}",
        ]
        cells += [
            f"{r['probes'][k]['auroc']:.2f} / {r['probes'][k]['generic_auroc']:.2f}"
            for k in kinds_list
        ]
        lines.append("| " + " | ".join(cells) + " |")
    if rows:
        zs = [r["zero_shot"]["auroc"] for r in rows if "zero_shot" in r]
        cells = [
            "macro average",
            "",
            "",
            "",
            "",
            f"{statistics.fmean(zs):.2f}" if zs else "",
        ]
        cells += [
            f"{statistics.fmean(r['probes'][k]['auroc'] for r in rows):.2f} / "
            f"{statistics.fmean(r['probes'][k]['generic_auroc'] for r in rows):.2f}"
            for k in kinds_list
        ]
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)
