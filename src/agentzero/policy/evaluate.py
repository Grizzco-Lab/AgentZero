"""Offline evaluation of the policy: next-action scores on held-out sessions.

For every frame ``n`` of the held-out job sessions (the ``val`` part of
``splits.json`` by default), the policy predicts the action of frame
``n + lead`` from frames up to ``n``, as live. Windows of ``context`` frames
slide by half a window and each frame is scored at the position where it
has at least half a window of context (the first window's early positions
from ``--min-context`` on), so every target is predicted once, with 32 to
64 frames behind it; live, the policy always has 64.

Scores are :func:`agentzero.idm.evaluate.evaluate`'s (buttons: F1 over
frames and over press onsets within ±2 frames; sticks, gyro and camera
turn: correlation and error) over the targets that count (controller
reports, controllable), next to three references on the same frames, the
first two from the ``train`` part's job sessions
(:func:`~agentzero.policy.data.action_prior`):

- ``majority``: every button as it is in most training frames (released:
  none is held half the time), sticks and gyro at their training medians;
- ``prior``: each button pressed at random with its training rate, sticks
  and gyro at the medians: chance with the right amount of pressing;
- ``repeat_last``: the *true* action at frame ``n``, the last one frame
  ``n`` shows, as the guess for ``n + lead``: an oracle of "keep doing
  what you are doing". Actions persist (a held ZR, a pushed stick), so it
  is strong; a policy that beats it on onsets anticipates rather than
  copies.

Next-action scores measure imitation, not play: a policy can score well
and still drift into states the player never visited (compounding errors).
The online test in the practice area decides.

Usage::

    uv run agentzero-policy-eval --checkpoint runs/policy/NAME/best.pt
        [--splits splits.json] [--part val] [--json metrics.json]
"""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from agentzero.data.session import load_session, practice_sessions
from agentzero.idm.actions import decode_probabilities, probabilities
from agentzero.idm.evaluate import evaluate
from agentzero.idm.split import PARTS, read_splits
from agentzero.idm.train import yield_to_desktop
from agentzero.policy.data import PolicyWindows, Track, action_prior, session_tracks
from agentzero.policy.model import HISTORY, Policy, load_policy
from agentzero.policy.train import MIN_CONTEXT

BATCH = 4
"""Windows per forward pass."""


def scored_positions(window: int, first: bool, min_context: int) -> slice:
    """Positions of a window whose predictions are kept: the second half
    (at least half a window of context), and in a track's first window also
    the first half from ``min_context`` on."""
    return slice(max(0, min_context - 1) if first else window // 2, window)


@torch.no_grad()
def predict_track(
    model: Policy,
    track: Track,
    min_context: int = MIN_CONTEXT,
    batch: int = BATCH,
) -> dict[str, np.ndarray]:
    """The policy's decoded predictions for a track's targets.

    Returns:
        ``target`` int ``[N]`` (frames whose action was predicted) and
        :func:`~agentzero.idm.actions.decode_probabilities`'s arrays with the
        gyro bias *not* added (as the track's truth), one row per target.
    """
    device = next(model.parameters()).device
    context, lead = model.config.context, model.config.lead
    windows = PolicyWindows(
        [track], context, lead, context // 2, 0, model.config.height, model.config.width
    )
    targets, probs = [], {}
    for first in range(0, len(windows), batch):
        items = [windows[i] for i in range(first, min(first + batch, len(windows)))]
        frames = torch.stack([item["frames"] for item in items]).to(device)
        with torch.autocast(device.type, torch.bfloat16):
            out = probabilities(model(frames, HISTORY))
        for i, item in enumerate(items):
            start = int(item["frame_index"][0])
            keep = scored_positions(context, start == track.ranges[0][0], min_context)
            targets.append(item["target_index"][keep].numpy())
            for key, value in out.items():
                probs.setdefault(key, []).append(value[i, keep])
    probs = {k: np.concatenate(v) for k, v in probs.items()}
    decoded = decode_probabilities(probs, model.button_thresholds.cpu().numpy())
    return {"target": np.concatenate(targets)} | decoded


def references(
    track: Track,
    target: np.ndarray,
    lead: int,
    prior: dict[str, np.ndarray],
    rng: np.random.Generator,
) -> dict[str, dict]:
    """The references' guesses for ``target`` frames (see the module docs).

    Args:
        track: the track the targets belong to.
        target: frames whose action is guessed.
        lead: frames between the last frame seen and the target.
        prior: :func:`~agentzero.policy.data.action_prior` of the training
            tracks.
        rng: draws the ``prior`` reference's presses.
    """
    n = len(target)
    seen = target - lead
    rates = prior["rates"]
    typical = {
        "sticks": np.tile(prior["sticks"], (n, 1)),
        "gyro": np.tile(prior["gyro"], (n, 1)),
    }
    return {
        "majority": typical | {"buttons": np.tile(rates > 0.5, (n, 1))},
        "prior": typical | {"buttons": rng.random((n, len(rates))) < rates},
        "repeat_last": {
            "buttons": track.buttons[seen],
            "sticks": track.sticks[seen],
            "gyro": track.gyro[seen],
        },
    }


def main() -> None:
    """Command line entry point."""
    parser = argparse.ArgumentParser(description="Score a policy offline.")
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--splits", type=Path, default=Path("splits.json"))
    parser.add_argument("--root", type=Path, help="default: the one in splits.json")
    parser.add_argument("--part", default="val", choices=PARTS)
    parser.add_argument("--min-context", type=int, default=MIN_CONTEXT)
    parser.add_argument("--json", type=Path, help="also write the scores here")
    args = parser.parse_args()
    yield_to_desktop()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = load_policy(args.checkpoint, device)
    splits = read_splits(args.splits)
    root = args.root or Path(splits["root"])
    practice = practice_sessions()
    trained = sorted({r.session for r in splits["train"]} - practice)
    prior = action_prior(
        session_tracks([load_session(root / name) for name in trained], splits["train"])
    )
    names = sorted({r.session for r in splits[args.part]} - practice)
    sessions = [load_session(root / name) for name in names]
    tracks = session_tracks(sessions, splits[args.part])
    lead = model.config.lead
    rng = np.random.default_rng(0)
    rows = {"policy": [], "majority": [], "prior": [], "repeat_last": []}
    truth, masks = [], []
    for track in tracks:
        predicted = predict_track(model, track, args.min_context)
        target = predicted.pop("target")
        rows["policy"].append(predicted)
        for name, guess in references(track, target, lead, prior, rng).items():
            rows[name].append(guess)
        truth.append(
            {
                "buttons": track.buttons[target],
                "sticks": track.sticks[target],
                "gyro": track.gyro[target],
                "turn_coef": np.tile(track.turn_coef, (len(target), 1)),
            }
        )
        masks.append(track.mask[target])
        print(f"{track.name}: {int(track.mask[target].sum())} targets", flush=True)
    truth = {k: np.concatenate([t[k] for t in truth]) for k in truth[0]}
    mask = np.concatenate(masks)
    results = {}
    for name, parts in rows.items():
        keys = ("buttons", "sticks", "gyro") + (("turn",) if "turn" in parts[0] else ())
        guess = {k: np.concatenate([p[k] for p in parts]) for k in keys}
        results[name] = evaluate(truth, guess, mask)
    print(f"\n{int(mask.sum())} targets, lead {lead} frames\n")
    keys = list(results["policy"]["summary"])
    print(f"{'':28}" + "".join(f"{name:>13}" for name in results))
    for key in keys:
        values = [results[name]["summary"].get(key) for name in results]
        print(
            f"{key:28}"
            + "".join("—".rjust(13) if v is None else f"{v:13.3f}" for v in values)
        )
    if args.json:
        args.json.write_text(json.dumps(results, indent=2) + "\n")


if __name__ == "__main__":
    main()
