"""Salmon Run object detector: dataset, training, evaluation, prediction
and a local service for the procon-rs studio.

The labels come from the studio's labeling mode
(``Annotations/<session>/<segment stem>.objects.jsonl``, see
:mod:`agentzero.detect.data`); the model is D-FINE fine-tuned from
Objects365+COCO weights (:mod:`agentzero.detect.model`). Commands::

    uv run agentzero-detect status
    nice -n 10 uv run agentzero-detect train [--out runs/detect]
    uv run agentzero-detect eval [--checkpoint runs/detect/best]
    uv run agentzero-detect predict VIDEO [--start N --count N --step N]
    uv run agentzero-detect-serve [--port 7341]
"""
