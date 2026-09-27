"""Video-text contrastive learning on the #vod-review corpus (v0).

A reviewed VOD's comments point at moments of its video ("W1 94s - Diving
here was a mistake"). Each aligned moment gives one pair: a short clip
around it and the comment's text about it. The experiment asks whether a
CLIP-style model can tell which clip a comment is about, starting from
frozen features (SigLIP frames, the IDM's per-frame tokens, E5 text) and
small projection heads trained with a symmetric InfoNCE loss.

- :mod:`~agentzero.vtext.pairs`: the corpus file -> ``pairs.jsonl`` (pairs
  and hard-negative clips from the same videos).
- :mod:`~agentzero.vtext.features`: frozen features per clip and text,
  cached in ``features.pt``.
- :mod:`~agentzero.vtext.model`: the heads and the loss.
- :mod:`~agentzero.vtext.train`: cross-validation by video, metrics.
- :mod:`~agentzero.vtext.evaluate`: SigLIP zero-shot and the results table.
- :mod:`~agentzero.vtext.cli`: ``agentzero-vtext build-pairs | features |
  train | eval``.
"""
