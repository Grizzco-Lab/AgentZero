"""Offline evaluation of the policy: next-action scores on held-out sessions.

For every frame ``n`` of the held-out job sessions (the ``val`` part of
``splits.json`` by default), the policy predicts the action of frame
``n + lead`` from frames up to ``n``. With ``--live``, exactly as live play
does (:class:`~agentzero.policy.model.Stream`): each from the last
``context`` frames, at the window's newest position (fewer frames at a
track's start, from ``--min-context`` on). Otherwise windows of ``context``
frames slide by half a window and each frame is scored at the position
where it has at least half a window of context (the first window's early
positions from ``--min-context`` on), so every target is predicted once,
with 32 to 64 frames behind it, several frames from one pass: cheaper, but
the probabilities of neighbouring frames come from the same window, so they
flicker less than live, and a latch tuned on them presses more often live
than here (v0.1: ZR 45 presses a minute here, 84 live over 2026-09-27_14-04-14).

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

Each row also gets **copycat** scores in its summary
(:func:`copycat_scores`): actions persist, and the policy's tokens hold the
action the newest frames show (the IDM's features), so it can score well
by carrying on whatever the player is doing and still never change on its
own, which live play exposes (Wen et al. 2020, "Fighting Copycat Agents in
Behavioral Cloning from Observation Histories"; de Haan et al. 2019,
"Causal Confusion in Imitation Learning"): the share of the targets'
button changes it gets right (``keyframe_button_acc``, 0 for repeat-last)
and how much its left stick and camera turn say about the target beyond
the frame seen's action (``anticipation_*``, 0 for a copy of the present).

The policy's buttons are scored twice: ``per_frame``, each frame's
probability against its threshold, and ``policy``, through the checkpoint's
button latch (:class:`~agentzero.policy.actions.ButtonLatch`: press and
release thresholds and a minimum hold; the same as ``per_frame`` until one
is tuned). ``--tune-latch`` tunes the latch on these frames
(:func:`~agentzero.policy.actions.tune_latch`), saves it in the checkpoint
and scores it, optimistically, as ``policy``, and honestly as
``latch_cv``: each session with the latch tuned on the others. Each row
also gets its presses per minute next to the player's (``presses``), since
a policy that flickers can score well on frames and still press five
times too often.

Next-action scores measure imitation, not play: a policy can score well
and still drift into states the player never visited (compounding errors).
The online test in the practice area decides.

Usage::

    uv run agentzero-policy-eval --checkpoint runs/policy/NAME/best.pt
        [--splits splits.json] [--part val] [--json metrics.json]
        [--tune-latch]
"""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from agentzero.data.controller import BUTTON_NAMES
from agentzero.data.dataset import open_video_file
from agentzero.data.session import load_session, skipped_sessions
from agentzero.idm.actions import decode_probabilities, probabilities, turn
from agentzero.idm.evaluate import evaluate
from agentzero.idm.predict import FrameBuffer, ReadAhead
from agentzero.idm.split import PARTS, read_splits
from agentzero.idm.train import yield_to_desktop
from agentzero.policy.actions import ButtonLatch, latch, tune_latch
from agentzero.policy.data import (
    PolicyWindows,
    Track,
    action_prior,
    session_tracks,
    window_starts,
)
from agentzero.policy.model import HISTORY, Policy, button_latch, load_policy
from agentzero.policy.train import MIN_CONTEXT

BATCH = 4
"""Windows per forward pass."""


def scored_positions(window: int, first: bool, min_context: int) -> slice:
    """Positions of a window whose predictions are kept: the second half
    (at least half a window of context), and in a track's first window also
    the first half from ``min_context`` on."""
    return slice(max(0, min_context - 1) if first else window // 2, window)


TOKEN_BLOCK = 128
"""Frames whose tokens go through the per-frame parts together."""


def track_tokens(
    model: Policy, decoder, first: int, stop: int, block: int = TOKEN_BLOCK
) -> torch.Tensor:
    """The policy's tokens of frames ``[first, stop)`` of a video, each
    computed once, from frames decoded once and in order (a token depends
    on its frame and the :data:`~agentzero.policy.model.HISTORY` before it;
    before the video's first frame that frame repeats, as
    :class:`~agentzero.policy.data.PolicyWindows` does).

    Returns:
        ``[stop - first, d_model]`` on the model's device.
    """
    device = next(model.parameters()).device
    low = max(0, first - HISTORY)
    read = ReadAhead(
        lambda a, b: decoder.get_frames_in_range(low + a, low + b).data, stop - low
    )
    buffer = FrameBuffer(read, device)
    tokens = []
    for start in range(first, stop, block):
        end = min(stop, start + block)
        buffer.need(end - low)
        begin = max(low, start - HISTORY)
        clip = buffer.get(begin - low, end - low)[None]
        with torch.autocast(device.type, torch.bfloat16):
            tokens.append(model.tokens(clip, start - begin)[0])
        buffer.drop(end - HISTORY - low)
    return torch.cat(tokens)


LIVE_BATCH = 256
"""Windows per pass of the transformer in the live mode."""


@torch.no_grad()
def predict_track_live(
    model: Policy,
    track: Track,
    min_context: int = MIN_CONTEXT,
    batch: int = LIVE_BATCH,
) -> dict[str, np.ndarray]:
    """The policy's decoded predictions for a track's targets as live play
    makes them (:class:`~agentzero.policy.model.Stream`): each frame's
    tokens computed once (:func:`track_tokens`), then for each frame seen
    the transformer over the last ``context`` of them (all since the range's
    start before there are that many), its newest position giving the
    action ``lead`` frames later. Frames seen with fewer than
    ``min_context`` frames of context are left out. Returns what
    :func:`predict_track` returns."""
    device = next(model.parameters()).device
    context, lead = model.config.context, model.config.lead
    height, width = model.config.height, model.config.width
    decoder = open_video_file(
        track.video, height, width, constant_rate=track.constant_rate, threads=0
    )
    targets, probs = [], {}

    def keep(seen: np.ndarray, outputs: dict) -> None:
        targets.append(seen + lead)
        for key, value in probabilities(outputs).items():
            probs.setdefault(key, []).append(value[:, -1])

    for first, stop in track.ranges:
        last = stop - lead  # frames seen whose target is in the range
        if last - first < min_context:
            continue
        tokens = track_tokens(model, decoder, first, last)
        with torch.autocast(device.type, torch.bfloat16):
            # A short context at the range's start, one length at a time
            for i in range(max(0, min_context - 1), min(context - 1, len(tokens))):
                keep(np.array([first + i]), model.temporal(tokens[None, : i + 1]))
            for a in range(context - 1, len(tokens), batch):
                b = min(len(tokens), a + batch)
                windows = tokens[a - context + 1 : b].unfold(0, context, 1)
                x = windows.permute(0, 2, 1).contiguous()  # [n, context, d]
                keep(first + np.arange(a, b), model.temporal(x))
    probs = {k: np.concatenate(v) for k, v in probs.items()}
    decoded = decode_probabilities(probs, model.button_thresholds.cpu().numpy())
    return {"target": np.concatenate(targets)} | decoded


@torch.no_grad()
def predict_track(
    model: Policy,
    track: Track,
    min_context: int = MIN_CONTEXT,
    batch: int = BATCH,
    reuse: bool = True,
) -> dict[str, np.ndarray]:
    """The policy's decoded predictions for a track's targets.

    Windows of the model's context slide by half a window over each of the
    track's ranges (the targets ``lead`` frames later inside it). With
    ``reuse`` every frame is decoded and its token computed once
    (:func:`track_tokens`), and each window runs the causal transformer
    over its frames' tokens; without, every window is decoded and run
    whole, which gives the same outputs at about twice the cost.

    Returns:
        ``target`` int ``[N]`` (frames whose action was predicted) and
        :func:`~agentzero.idm.actions.decode_probabilities`'s arrays with the
        gyro bias *not* added (as the track's truth), one row per target.
    """
    device = next(model.parameters()).device
    context, lead = model.config.context, model.config.lead
    height, width = model.config.height, model.config.width
    targets, probs = [], {}

    def keep(start: int, out: dict, i: int) -> None:
        kept = scored_positions(context, start == track.ranges[0][0], min_context)
        targets.append(np.arange(start, start + context)[kept] + lead)
        for key, value in out.items():
            probs.setdefault(key, []).append(value[i, kept])

    if reuse:
        decoder = open_video_file(
            track.video, height, width, constant_rate=track.constant_rate, threads=0
        )
        for first, stop in track.ranges:
            starts = window_starts([(first, stop)], context, lead, context // 2)
            if not starts:
                continue
            tokens = track_tokens(model, decoder, starts[0], starts[-1] + context)
            for i in range(0, len(starts), batch):
                chosen = starts[i : i + batch]
                x = torch.stack(
                    [tokens[s - starts[0] : s - starts[0] + context] for s in chosen]
                )
                with torch.autocast(device.type, torch.bfloat16):
                    out = probabilities(model.temporal(x))
                for j, start in enumerate(chosen):
                    keep(start, out, j)
    else:
        windows = PolicyWindows([track], context, lead, context // 2, 0, height, width)
        for first in range(0, len(windows), batch):
            items = [windows[i] for i in range(first, min(first + batch, len(windows)))]
            frames = torch.stack([item["frames"] for item in items]).to(device)
            with torch.autocast(device.type, torch.bfloat16):
                out = probabilities(model(frames, HISTORY))
            for i, item in enumerate(items):
                keep(int(item["frame_index"][0]), out, i)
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


PRESS_BUTTONS = ("zr", "zl", "b", "a", "r", "y")
"""Buttons whose presses per minute are printed."""


def sequence_starts(target: np.ndarray) -> np.ndarray:
    """bool ``[N]``: targets that do not follow the one before (a new track
    or range), where the latch starts afresh."""
    return np.concatenate([[True], np.diff(target) != 1])


def press_rates(
    buttons: np.ndarray, mask: np.ndarray, starts: np.ndarray, fps: float = 30.0
) -> dict[str, dict[str, float]]:
    """Each button's presses per minute and share of frames held over the
    frames of ``mask`` (a press: pressed after a frame released or not
    counted)."""
    pressed = buttons & mask[:, None]
    before = np.concatenate([np.zeros_like(pressed[:1]), pressed[:-1]])
    before[starts] = False
    presses = (pressed & ~before).sum(0)
    minutes = max(mask.sum(), 1) / fps / 60
    return {
        name: {
            "per_min": float(presses[i] / minutes),
            "held": float(pressed[:, i].sum() / max(mask.sum(), 1)),
        }
        for i, name in enumerate(BUTTON_NAMES)
    }


def save_latch(path: Path, params: dict[str, np.ndarray]) -> None:
    """Write a tuned latch into a policy checkpoint."""
    saved = torch.load(path, map_location="cpu", weights_only=False)
    state = saved["model"]
    state["button_thresholds"] = torch.from_numpy(params["press"].astype(np.float32))
    state["button_release"] = torch.from_numpy(params["release"].astype(np.float32))
    state["button_hold"] = torch.from_numpy(params["hold"].astype(np.int64))
    torch.save(saved, path)


def partial_corr(guess: np.ndarray, target: np.ndarray, now: np.ndarray) -> float:
    """The correlation of ``guess`` and ``target`` once what ``now``
    linearly explains is taken out of both (0 where nothing is left of
    either: a guess that is a function of ``now`` alone, or constant)."""
    ok = ~(np.isnan(guess) | np.isnan(target) | np.isnan(now))
    if ok.sum() < 3:
        return 0.0
    x = np.stack([np.ones(ok.sum()), now[ok]], 1).astype(np.float64)
    rest = []
    for v in (guess[ok], target[ok]):
        v = v.astype(np.float64)
        left = v - x @ np.linalg.lstsq(x, v, rcond=None)[0]
        # Rounding leaves a little of a variable now explains fully
        if np.linalg.norm(left) <= 1e-6 * max(np.linalg.norm(v - v.mean()), 1e-12):
            return 0.0
        rest.append(left)
    return float(
        rest[0] @ rest[1] / (np.linalg.norm(rest[0]) * np.linalg.norm(rest[1]))
    )


def copycat_scores(
    truth: dict[str, np.ndarray],
    now: dict[str, np.ndarray],
    guess: dict[str, np.ndarray],
    mask: np.ndarray,
) -> dict[str, float]:
    """How much of a guess is more than the present (see the module
    docs), over the targets of ``mask``.

    Args:
        truth: the targets' ``buttons``, ``sticks``, ``gyro`` (bias
            removed) and ``turn_coef``, as :func:`score` gathers them.
        now: ``buttons``, ``sticks`` and ``gyro`` of the frames seen, ``lead``
            frames before the targets.
        guess: decoded ``buttons``, ``sticks``, ``gyro`` and optionally
            ``turn`` (the turn head's, pixels per frame).

    Returns:
        ``keyframe_button_acc``: over the targets and buttons of
        :data:`PRESS_BUTTONS` whose state differs from the frame seen's,
        the share guessed right; ``anticipation_left_x``, ``_left_y``,
        ``_turn_x``, ``_turn_y``: :func:`partial_corr` of the guessed left
        stick and camera turn with the target's, given the frame seen's.
    """
    cols = [BUTTON_NAMES.index(name) for name in PRESS_BUTTONS]
    target_b = truth["buttons"][:, cols].astype(bool)
    changed = (target_b != now["buttons"][:, cols].astype(bool)) & mask[:, None]
    right = guess["buttons"][:, cols].astype(bool) == target_b
    coef = truth["turn_coef"]
    turns = [
        turn(guess["gyro"], guess["sticks"], coef)
        if guess.get("turn") is None
        else guess["turn"],
        turn(truth["gyro"], truth["sticks"], coef),
        turn(now["gyro"], now["sticks"], coef),
    ]
    scores = {
        "keyframe_button_acc": float(right[changed].mean()) if changed.any() else 0.0
    }
    for i, axis in enumerate("xy"):
        scores[f"anticipation_left_{axis}"] = partial_corr(
            guess["sticks"][mask, i], truth["sticks"][mask, i], now["sticks"][mask, i]
        )
    for i, axis in enumerate("xy"):
        scores[f"anticipation_turn_{axis}"] = partial_corr(*(t[mask, i] for t in turns))
    return scores


CV_FOLDS = 3
"""Folds of tracks ``latch_cv`` tunes and scores the latch in (one track a
fold up to that many)."""


def score(
    tracks: list[Track],
    predictions: list[dict[str, np.ndarray]],
    lead: int,
    prior: dict[str, np.ndarray],
    latched: ButtonLatch,
    tune: bool = False,
    effect: bool = False,
) -> tuple[dict, dict[str, np.ndarray] | None]:
    """Score predictions of the held-out tracks' targets next to the
    references (see the module docs).

    Args:
        tracks: the tracks predicted.
        predictions: per track, ``target`` (frames whose action was
            predicted, in order) and the decoded predictions
            (:func:`~agentzero.idm.actions.decode_probabilities`, gyro
            without its bias) for them.
        lead: frames between the last frame seen and each target.
        prior: :func:`~agentzero.policy.data.action_prior` of the training
            tracks.
        latched: the button latch the ``policy`` row goes through.
        tune: tune the latch on these targets (the ``policy`` row then uses
            it) and score ``latch_cv``, each track through a latch tuned on
            the others.
        effect: also the effect-aware scores
            (:func:`agentzero.idm.evaluate.effect_metrics`).

    Returns:
        The scores by row (``per_frame``, the references, ``policy``,
        ``latch_cv``, and ``truth``'s presses) and the tuned latch
        (``press``, ``release``, ``hold``; None without ``tune``).
    """
    rng = np.random.default_rng(0)
    rows = {"per_frame": [], "majority": [], "prior": [], "repeat_last": []}
    truth, now, masks, probs, starts, owners = [], [], [], [], [], []
    for k, (track, predicted) in enumerate(zip(tracks, predictions)):
        predicted = dict(predicted)
        target = predicted.pop("target")
        rows["per_frame"].append(predicted)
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
        seen = target - lead
        now.append(
            {
                "buttons": track.buttons[seen],
                "sticks": track.sticks[seen],
                "gyro": track.gyro[seen],
            }
        )
        masks.append(track.mask[target])
        probs.append(predicted["button_probs"])
        starts.append(sequence_starts(target))
        owners.append(np.full(len(target), k))
    truth = {k: np.concatenate([t[k] for t in truth]) for k in truth[0]}
    now = {k: np.concatenate([t[k] for t in now]) for k in now[0]}
    mask = np.concatenate(masks)
    probs, starts = np.concatenate(probs), np.concatenate(starts)
    owners = np.concatenate(owners)
    per_frame = {
        k: np.concatenate([p[k] for p in rows["per_frame"]])
        for k in rows["per_frame"][0]
    }
    buttons, params = {}, None
    if tune:
        thresholds = latched.press  # buttons too rare to tune keep them
        params = tune_latch(probs, truth["buttons"], mask, thresholds, starts)
        latched = ButtonLatch(params["press"], params["release"], params["hold"])
        # Honest: each track's buttons from a latch tuned on the others (in
        # at most CV_FOLDS folds of tracks, so many tracks stay quick)
        cv = np.zeros_like(truth["buttons"])
        folds = owners % CV_FOLDS
        for k in range(min(len(tracks), CV_FOLDS) if len(tracks) > 1 else 0):
            own = folds == k
            other = tune_latch(
                probs[~own],
                truth["buttons"][~own],
                mask[~own],
                thresholds,
                starts[~own],
            )
            cv[own] = latch(
                probs[own],
                other["press"],
                other["release"],
                other["hold"],
                starts[own],
            )
        if len(tracks) > 1:
            buttons["latch_cv"] = cv
    buttons = {
        "policy": latch(probs, latched.press, latched.release, latched.hold, starts)
    } | buttons
    results = {}
    guesses = {}
    for name, parts in rows.items():
        keys = ("buttons", "sticks", "gyro") + (("turn",) if "turn" in parts[0] else ())
        guesses[name] = {k: np.concatenate([p[k] for p in parts]) for k in keys}
    for name, pressed in buttons.items():
        guesses[name] = {
            k: v for k, v in per_frame.items() if k in guesses["per_frame"]
        } | {"buttons": pressed}
    for name, guess in guesses.items():
        results[name] = evaluate(truth, guess, mask, effect=effect)
        results[name]["summary"] |= copycat_scores(truth, now, guess, mask)
        results[name]["presses"] = press_rates(guess["buttons"], mask, starts)
    results["truth"] = {"presses": press_rates(truth["buttons"], mask, starts)}
    return results, params


def print_scores(results: dict, lead: int) -> None:
    """Print :func:`score`'s headline numbers and presses a minute."""
    names = [name for name, row in results.items() if "summary" in row]
    print(f"\n{results['policy']['frames']} targets, lead {lead} frames\n")
    keys = list(results["policy"]["summary"])
    print(f"{'':28}" + "".join(f"{name:>13}" for name in names))
    for key in keys:
        values = [results[name]["summary"].get(key) for name in names]
        print(
            f"{key:28}"
            + "".join("—".rjust(13) if v is None else f"{v:13.3f}" for v in values)
        )
    print(f"\npresses a minute{'':12}" + "".join(f"{n:>13}" for n in names + ["truth"]))
    for button in PRESS_BUTTONS:
        values = [results[n]["presses"][button]["per_min"] for n in names + ["truth"]]
        print(f"{button:28}" + "".join(f"{v:13.1f}" for v in values))


def main() -> None:
    """Command line entry point."""
    parser = argparse.ArgumentParser(description="Score a policy offline.")
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--splits", type=Path, default=Path("splits.json"))
    parser.add_argument("--root", type=Path, help="default: the one in splits.json")
    parser.add_argument("--part", default="val", choices=PARTS)
    parser.add_argument("--min-context", type=int, default=MIN_CONTEXT)
    parser.add_argument("--json", type=Path, help="also write the scores here")
    parser.add_argument(
        "--live",
        action="store_true",
        help="every frame from the last context frames at the newest position, "
        "as live play (slower)",
    )
    parser.add_argument(
        "--tune-latch",
        action="store_true",
        help="tune the button latch on these frames and save it in the checkpoint",
    )
    args = parser.parse_args()
    yield_to_desktop()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = load_policy(args.checkpoint, device)
    splits = read_splits(args.splits)
    root = args.root or Path(splits["root"])
    left_out = skipped_sessions()
    trained = sorted({r.session for r in splits["train"]} - left_out)
    prior = action_prior(
        session_tracks([load_session(root / name) for name in trained], splits["train"])
    )
    names = sorted({r.session for r in splits[args.part]} - left_out)
    sessions = [load_session(root / name) for name in names]
    tracks = session_tracks(sessions, splits[args.part])
    lead = model.config.lead
    predictions = []
    for track in tracks:
        if args.live:
            predicted = predict_track_live(model, track, args.min_context)
        else:
            predicted = predict_track(model, track, args.min_context)
        predictions.append(predicted)
        target = predicted["target"]
        print(f"{track.name}: {int(track.mask[target].sum())} targets", flush=True)
    results, params = score(
        tracks, predictions, lead, prior, button_latch(model), args.tune_latch
    )
    if params is not None:
        save_latch(args.checkpoint, params)
        thresholds = model.button_thresholds.cpu().numpy()
        tuned = {
            name: (
                float(params["press"][i]),
                float(params["release"][i]),
                int(params["hold"][i]),
            )
            for i, name in enumerate(BUTTON_NAMES)
            if params["hold"][i] > 1
            or params["release"][i] < params["press"][i]
            or params["press"][i] != thresholds[i]
        }
        print(f"latch (press, release, hold) saved in {args.checkpoint}: {tuned}")
    print_scores(results, lead)
    if args.json:
        args.json.write_text(json.dumps(results, indent=2) + "\n")


if __name__ == "__main__":
    main()
