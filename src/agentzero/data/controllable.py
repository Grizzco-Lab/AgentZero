"""Frames where the game ignores the controller, and how to find them.

Between waves, on the results screen, in lobby menus, in dialogs that take
over the screen and in cutscenes, the controller still sends reports, but the
picture does not answer them: nothing on screen tells what was pressed, so
such frames teach the IDM nothing and make its scores look worse than they
are. They are left out of the loss and the metrics.

``controllable.json`` at the repository root lists them per segment, next to
``calibration.json``::

    {
      "2026-09-25_11-26-22": {
        "video-01.mkv": {
          "frames": 12832,
          "ignored": [[0, 812], [11384, 12832]],
          "method": 1
        }
      }
    }

``ignored`` holds half-open frame ranges ``[start, stop)`` in the segment's
video, sorted and disjoint; every other frame is controllable. ``method`` is
:data:`METHOD_VERSION`. A segment without an entry counts as controllable
throughout.

The test (:func:`find_ignored`) looks for the HUD: during a wave the game
draws it at the top left (wave timer, golden egg counter, the players'
icons) and the ink tank at the top right; the lobby's practice area has a
HUD of its own (the bar at the top right) and counts as controllable, since
the player walks, aims and shoots there. Cutscenes, the results screen,
dialogs that take over the screen and the intermission between waves have
none. A small logistic regression on the two top corners, shrunk to a few
hundred grey pixels (:func:`hud_features`), says whether a HUD is there;
its weights are in ``hud.json`` next to this file (fitted to 172 frames
marked by hand, :func:`fit_hud`), and a moving median over
:data:`HUD_SMOOTH` frames removes flicker.

Usage::

    uv run agentzero-controllable --all /home/cjr/DropboxRemote/SalmonRun/Dataset
"""

import argparse
import json
import os
from pathlib import Path

import numpy as np
import torch

from agentzero.data.dataset import decodable_frames, open_video
from agentzero.data.session import Segment, load_session

CONTROLLABLE_FILE = Path(
    os.environ.get(
        "AGENTZERO_CONTROLLABLE",
        Path(__file__).resolve().parents[3] / "controllable.json",
    )
)
"""Where the ignored frame ranges are kept (``AGENTZERO_CONTROLLABLE``
overrides it)."""

HUD_FILE = Path(__file__).with_name("hud.json")
"""Weights of the HUD classifier."""

METHOD_VERSION = 1
"""Bumped when the tests change, so older entries can be recomputed."""

HUD_CORNERS = ((slice(0, 112), slice(0, 224)), (slice(0, 96), slice(544, 640)))
"""Regions of a 360 x 640 frame holding the wave HUD (rows, columns): the top
left (timer, egg counter, players) and the top right (ink tank)."""

HUD_SHRINK = 8
"""Each corner is averaged over blocks of this many pixels square."""

HUD_SMOOTH = 31
"""Frames of the moving median over the HUD classifier's decisions (1 s)."""

CHUNK = 256
"""Frames decoded at a time."""


def read_controllable(path: Path = CONTROLLABLE_FILE) -> dict:
    """``controllable.json``, empty when there is none."""
    return json.loads(path.read_text()) if path.exists() else {}


def controllable_mask(
    session: str, segment: str, frames: int, entries: dict | None = None
) -> np.ndarray:
    """bool ``[frames]``: False on the segment's ignored frames.

    Args:
        session: session folder name.
        segment: video file name, e.g. ``video-01.mkv``.
        frames: frames in the segment.
        entries: :func:`read_controllable`'s result (read if None).
    """
    entries = read_controllable() if entries is None else entries
    mask = np.ones(frames, bool)
    for start, stop in entries.get(session, {}).get(segment, {}).get("ignored", []):
        mask[start:stop] = False
    return mask


def ranges(flags: np.ndarray) -> list[list[int]]:
    """Half-open ``[start, stop)`` ranges of the True runs in ``flags``."""
    edges = np.diff(np.concatenate([[0], flags.astype(np.int8), [0]]))
    return [
        [int(a), int(b)]
        for a, b in zip(np.flatnonzero(edges == 1), np.flatnonzero(edges == -1))
    ]


def hud_features(frames: np.ndarray) -> np.ndarray:
    """float32 ``[N, D]``: the HUD corners of uint8 ``[N, 3, 360, 640]``
    frames, grey, averaged over :data:`HUD_SHRINK`-pixel blocks, in 0..1."""
    grey = frames.mean(1, dtype=np.float32) / 255
    parts = []
    for rows, cols in HUD_CORNERS:
        corner = grey[:, rows, cols]
        n, h, w = corner.shape
        blocks = corner.reshape(n, h // HUD_SHRINK, HUD_SHRINK, w // HUD_SHRINK, -1)
        parts.append(blocks.mean((2, 4)).reshape(n, -1))
    return np.concatenate(parts, 1)


def fit_hud(features: np.ndarray, hud: np.ndarray, l2: float = 1.0) -> dict:
    """Fit the HUD classifier: logistic regression on standardised
    :func:`hud_features` (L-BFGS, L2 penalty ``l2`` on the weights).

    Args:
        features: float ``[N, D]``.
        hud: bool ``[N]``, whether the wave HUD is on screen.

    Returns:
        ``mean``, ``std``, ``weight`` and ``bias`` as lists, as ``hud.json``
        stores them.
    """
    mean, std = features.mean(0), features.std(0) + 1e-3
    x = torch.from_numpy((features - mean) / std).double()
    y = torch.from_numpy(hud).double()
    w = torch.zeros(x.shape[1], dtype=torch.float64, requires_grad=True)
    b = torch.zeros((), dtype=torch.float64, requires_grad=True)
    optimizer = torch.optim.LBFGS([w, b], max_iter=500, line_search_fn="strong_wolfe")

    def closure():
        optimizer.zero_grad()
        loss = torch.nn.functional.binary_cross_entropy_with_logits(x @ w + b, y)
        loss = loss + l2 * (w**2).sum() / len(x)
        loss.backward()
        return loss

    optimizer.step(closure)
    return {
        "mean": mean.tolist(),
        "std": std.tolist(),
        "weight": w.detach().tolist(),
        "bias": float(b.detach()),
    }


def hud_probability(features: np.ndarray, model: dict) -> np.ndarray:
    """float ``[N]``: the classifier's probability that the HUD is shown."""
    x = (features - np.asarray(model["mean"])) / np.asarray(model["std"])
    return 1 / (1 + np.exp(-(x @ np.asarray(model["weight"]) + model["bias"])))


def moving_median(flags: np.ndarray, width: int) -> np.ndarray:
    """The majority of ``flags`` over ``width`` frames centred on each."""
    counts = np.convolve(flags.astype(np.float32), np.ones(width), "same")
    covered = np.convolve(np.ones(len(flags)), np.ones(width), "same")
    return counts * 2 > covered


def find_ignored(segment: Segment, model: dict) -> dict:
    """The entry of ``controllable.json`` for one segment."""
    decoder = open_video(segment, 360, 640)
    frames = decodable_frames(segment)
    features = [
        hud_features(decoder.get_frames_in_range(start, stop).data.numpy())
        for start in range(0, frames, CHUNK)
        for stop in [min(start + CHUNK, frames)]
    ]
    hud = hud_probability(np.concatenate(features), model) > 0.5
    hud = moving_median(hud, HUD_SMOOTH)
    return {"frames": frames, "ignored": ranges(~hud), "method": METHOD_VERSION}


def main() -> None:
    """Command line entry point."""
    parser = argparse.ArgumentParser(
        description="Find the frames where the game ignores the controller."
    )
    parser.add_argument("paths", nargs="+", type=Path, help="session folders")
    parser.add_argument(
        "--all", action="store_true", help="the paths are datasets of sessions"
    )
    parser.add_argument("--output", type=Path, default=CONTROLLABLE_FILE)
    args = parser.parse_args()

    model = json.loads(HUD_FILE.read_text())
    folders = (
        [p for root in args.paths for p in sorted(root.iterdir()) if p.is_dir()]
        if args.all
        else args.paths
    )
    entries = read_controllable(args.output)
    for folder in folders:
        session = load_session(folder)
        for segment in session.segments:
            entry = find_ignored(segment, model)
            entries.setdefault(session.name, {})[segment.video.name] = entry
            print(
                f"{session.name} {segment.video.name}: "
                f"{1 - sum(b - a for a, b in entry['ignored']) / entry['frames']:.1%}"
                f" controllable, {len(entry['ignored'])} ignored ranges",
                flush=True,
            )
            args.output.write_text(json.dumps(entries, indent=2, sort_keys=True) + "\n")


if __name__ == "__main__":
    main()
