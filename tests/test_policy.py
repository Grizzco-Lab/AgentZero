"""The policy's pieces on synthetic data: no GPU, no dataset, no network."""

import argparse
import io
import json
import os
import socket
import struct
import subprocess
import sys
import time
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
import torch

from agentzero.data.controller import BUTTON_NAMES
from agentzero.data.dataset import open_video_file
from agentzero.idm.actions import (
    STICK,
    STICK_CENTER,
    STICK_CLASSES,
    decode_probabilities,
    probabilities,
    stick_class,
    stick_class_grid,
    stick_class_vectors,
    targets,
    turn,
)
from agentzero.idm.model import IDM, IDMConfig, idm_loss
from agentzero.idm.predict import predict_frames
from agentzero.policy import play
from agentzero.policy import tokens as tokens_module
from agentzero.policy.actions import (
    GYRO_DPS_PER_LSB,
    LEAD_FRAMES,
    SAMPLE_ODDS,
    SAMPLE_ODDS_OTHER,
    STICK_MIN_HOLD,
    STICK_ODDS,
    STICK_REST_BINS,
    STICK_SMOOTH,
    ButtonLatch,
    ButtonSampler,
    StickSampler,
    StickSmoother,
    camera_as_gyro,
    from_replay,
    joint_stick,
    latch,
    lead_frames,
    neutral_action,
    replay_action,
    replay_line,
    sample_odds,
    stick_odds,
    stick_rest,
    tune_latch,
)
from agentzero.policy.corpus import policy_tokens
from agentzero.policy.data import PolicyWindows, Track, action_prior
from agentzero.policy.evaluate import (
    copycat_scores,
    predict_track,
    predict_track_live,
    references,
    scored_positions,
)
from agentzero.policy.inventory import press_counts
from agentzero.policy.model import (
    HISTORY,
    HORIZON_WIDTH,
    ChunkEnsemble,
    Policy,
    PolicyConfig,
    Stream,
    chunk_probabilities,
    init_from_idm,
    load_policy,
    rotate,
    split_chunk,
    temporal_ensemble,
)
from agentzero.policy.scene import EVERY, SCENE_DIM, scene_file, scene_index
from agentzero.policy.stream import StreamWindows, pack, to_float
from agentzero.policy.tokens import (
    STICK_REST,
    TURN_REST,
    FutureHead,
    TokenWindows,
    adversary_loss,
    augment_scene,
    calibrated,
    chunk_loss,
    corpus_tracks,
    edge_loss,
    horizon_loss,
    horizon_targets,
    keyframes,
    present_spans,
)
from agentzero.policy.value import FEATURES, count_features, gae, job_waves

TINY = PolicyConfig(context=8, d_model=32, layers=1, heads=2, height=64, width=96)
"""A policy small enough for the CPU."""

REPLAY_KEYS = {"t_ms", "buttons", "left_stick", "right_stick", "gyro", "accel", "mix"}
"""The fields procon-rs's replay ``Action`` accepts (it refuses others)."""


def tiny_policy(seed: int = 0, hidden: int = 0) -> Policy:
    torch.manual_seed(seed)
    return Policy(replace(TINY, hidden=hidden), pretrained=False).eval()


def random_frames(b: int, t: int, seed: int = 0) -> torch.Tensor:
    g = torch.Generator().manual_seed(seed)
    return torch.randint(0, 256, (b, t, 3, 64, 96), generator=g, dtype=torch.uint8)


def test_lead_is_a_reaction_time():
    assert LEAD_FRAMES == 4  # 120 ms to the capture, 20 ms of loop
    assert lead_frames(120, 80) == 6  # v0's
    assert lead_frames(0, 0) == 1  # never 0: the frames would show the action


def test_replay_round_trip():
    rng = np.random.default_rng(0)
    for _ in range(20):
        buttons = rng.random(len(BUTTON_NAMES)) < 0.3
        sticks = rng.uniform(0, 4095, 4).astype(np.float32)
        gyro = rng.uniform(-3, 3, 3).astype(np.float32)
        action = replay_action(buttons, sticks, gyro)
        line = replay_line(action, t_ms=40)
        parsed = json.loads(line)
        assert set(parsed) <= REPLAY_KEYS
        assert all(isinstance(v, int) for v in parsed["left_stick"] + parsed["gyro"])
        back = from_replay(parsed)
        np.testing.assert_array_equal(back["buttons"], buttons)
        np.testing.assert_array_equal(back["sticks"], np.rint(sticks))
        # One raw unit is 0.07 deg/s, 0.0023 degrees per frame at 30 fps
        np.testing.assert_allclose(back["gyro"], gyro, atol=GYRO_DPS_PER_LSB / 30)
    # Out-of-range values are clipped to what the report can hold
    action = replay_action(np.zeros(22, bool), [-5, 5000, 2048, 2048], [0, 0, 1e4])
    assert action["left_stick"] == [0, 4095] and action["gyro"][2] == 32767
    assert neutral_action()["buttons"] == []
    assert json_keys(replay_line(neutral_action(), mix=True)) <= REPLAY_KEYS
    # Mixed, the controller alone: nothing pressed, no sticks or gyro of its own
    mixed = json.loads(replay_line(neutral_action(mix=True), mix=True))
    assert mixed == {"buttons": [], "mix": True}


def test_camera_as_gyro_keeps_the_turn():
    coef = np.array([7.6, -0.0092, -5.0], np.float32)
    bias = np.array([0.05, -0.06, 0.01], np.float32)
    sticks = np.array([2500, 1800, 3400, 2100], np.float32)
    turn_px = np.array([12.5, -3.0], np.float32)
    gyro, new_sticks = camera_as_gyro(turn_px, sticks, coef, bias)
    np.testing.assert_allclose(turn(gyro - bias, new_sticks, coef), turn_px, rtol=1e-5)
    assert new_sticks[2] == STICK_CENTER and gyro[0] == bias[0]
    np.testing.assert_array_equal(new_sticks[[0, 1, 3]], sticks[[0, 1, 3]])


def json_keys(line: str) -> set[str]:
    return set(json.loads(line))


def test_policy_shapes():
    model = tiny_policy()
    out = model(random_frames(2, HISTORY + 8), HISTORY)
    assert out["buttons"].shape == (2, 8, 22)
    assert out["sticks"].shape == (2, 8, 4, 11)
    assert out["gyro"].shape == (2, 8, 3, 21)
    assert out["turn"].shape == (2, 8, 2, 21)
    # Without history, the first frame stands in for it
    assert model(random_frames(1, 5))["buttons"].shape == (1, 5, 22)


@torch.no_grad()
def test_policy_is_causal():
    model = tiny_policy()
    frames = random_frames(1, 8)
    changed = frames.clone()
    k = 5
    changed[:, k:] = 255 - changed[:, k:]
    a, b = model(frames), model(changed)
    for key in a:
        torch.testing.assert_close(a[key][:, :k], b[key][:, :k])
        assert not torch.allclose(a[key][:, k], b[key][:, k])


@pytest.mark.parametrize("hidden", [0, 48])
@torch.no_grad()
def test_stream_matches_the_whole_window(hidden):
    # hidden 48: a transformer wider than the tokens (32) reads them through
    # its input projection, live as over the whole window
    model = tiny_policy(hidden=hidden)
    assert (model.in_proj is None) == (hidden == 0)
    frames = random_frames(1, 14, seed=1)
    stream = Stream(model)
    steps = [stream.step(frame) for frame in frames[0]]
    # While the stream fits in the context: the forward pass over all of it
    whole = model(frames[:, :8])
    for i in range(8):
        for key in whole:
            torch.testing.assert_close(
                steps[i][key][:, 0], whole[key][:, i], atol=1e-4, rtol=1e-4
            )
    # After that: the last context frames, with the frames before as history
    last = model(frames[:, 14 - 8 - HISTORY :], HISTORY)
    for key in last:
        torch.testing.assert_close(
            steps[-1][key][:, 0], last[key][:, -1], atol=1e-4, rtol=1e-4
        )


@torch.no_grad()
def test_scene_features_start_silent_and_stay_causal():
    plain = tiny_policy()
    torch.manual_seed(0)
    model = Policy(replace(TINY, scene=12), pretrained=False).eval()
    model.load_state_dict(plain.state_dict(), strict=False)
    g = torch.Generator().manual_seed(1)
    tokens = torch.randn(1, 8, 32, generator=g)
    scene = torch.randn(1, 8, 12, generator=g)
    # Zero projection: the policy as without the scene
    a, b = plain.temporal(tokens), model.temporal(tokens, scene)
    for key in a:
        torch.testing.assert_close(a[key], b[key])
    with pytest.raises(ValueError):
        model.temporal(tokens)
    torch.nn.init.normal_(model.scene_proj[1].weight)
    changed = scene.clone()
    changed[:, 5:] = torch.randn(1, 3, 12, generator=g)  # (a shift LayerNorm hides)
    a, b = model.temporal(tokens, scene), model.temporal(tokens, changed)
    for key in a:
        torch.testing.assert_close(a[key][:, :5], b[key][:, :5])
        assert not torch.allclose(a[key][:, 5], b[key][:, 5])


@pytest.mark.parametrize("rope", [False, True])
@torch.no_grad()
def test_stream_reads_the_scene_as_training_did(rope):
    torch.manual_seed(0)
    model = Policy(replace(TINY, scene=12, rope=rope), pretrained=False).eval()
    torch.nn.init.normal_(model.scene_proj[1].weight)
    frames = random_frames(1, 8, seed=4)

    def describe(x):  # a stand-in for SigLIP: any function of the frame
        return x.float().mean((2, 3)).repeat(1, 4)

    stream = Stream(model, scene=describe)
    steps = [stream.step(frame) for frame in frames[0]]
    # Training's windows: every EVERY-th frame sampled, the newest one read
    samples = describe(frames[0, ::EVERY]).half()
    scene = samples[scene_index(torch.arange(8))][None]
    whole = model.temporal(model.tokens(frames), scene)
    for i in range(8):
        for key in whole:
            torch.testing.assert_close(
                steps[i][key][:, 0], whole[key][:, i], atol=1e-4, rtol=1e-4
            )


def test_augment_scene_disturbs_only_when_asked():
    g = torch.Generator().manual_seed(0)
    scene = torch.randn(2, 6, 400, generator=g)
    torch.testing.assert_close(augment_scene(scene, 0.0, 0.0), scene)
    torch.manual_seed(0)
    noise = augment_scene(scene, 0.0, 0.5) - scene
    assert 0.45 < (noise.std() / scene.std()).item() < 0.55
    dropped = augment_scene(scene, 0.3, 0.0)
    assert 0.25 < (dropped == 0).float().mean().item() < 0.35


def test_advantages_run_to_the_wave_end():
    delivered = np.array([0, 2, 2, 5], np.float32)
    values = np.array([6, 4, 5, 1], np.float32)
    # lambda 1: the eggs still to come, less V; lambda 0: one step
    np.testing.assert_allclose(gae(delivered, 7.0, values, 1.0), 7 - delivered - values)
    np.testing.assert_allclose(gae(delivered, 7.0, values, 0.0), [0, 1, -1, 1])


def test_value_samples_of_counted_waves():
    job = {
        "start_s": 0.0,
        "waves": [
            {"wave": 1, "start_s": 10.0, "end_s": 110.0, "to_zero": True},
            {"wave": 4, "start_s": 130.0, "end_s": 160.0, "extra": True},
        ],
    }
    rows = []
    for i in range(1700):
        t = round(i / 10, 1)
        inside = 10 <= t < 116
        eggs = min(int(max(t - 10, 0) // 4), 30) if inside else None
        rows.append(
            {"t": t, "wave": 1 if inside else None, "delivered": eggs,
             "quota": 20 if inside else None, "alive": 4}
        )  # fmt: skip
    (wave,) = job_waves(job, rows, "fixed")  # the King's wave has no counter
    assert len(wave["times"]) == 200 and wave["final"] == 26
    assert wave["delivered"][0] == 0 and wave["delivered"][-1] == 24
    x = count_features(wave)
    assert (
        x.shape == (200, FEATURES) and x[-1, 7] == 1 and x[0, 8] == 1 and x[0, 11] == 1
    )


def test_keyframes_mark_where_the_action_changes():
    target = {
        "buttons": torch.zeros(1, 12, 22),
        "sticks": torch.full((1, 12, 4), STICK_REST),
        "turn": torch.full((1, 12, 2), TURN_REST),
    }
    target["buttons"][0, 3:, 7] = 1  # ZR pressed from frame 3 on
    target["buttons"][0, 9, 2] = 1  # B for one frame: flicker, not a change
    assert torch.nonzero(keyframes(target, 0)[0]).flatten().tolist() == [3]
    assert keyframes(target, 1)[0, 2:5].all() and keyframes(target, 1)[0].sum() == 3
    target["turn"][0, 6:, 0] = TURN_REST + 3  # the camera starts turning
    target["sticks"][0, 1:, 0] = STICK_REST + 1  # a nudge, not a move
    assert torch.nonzero(keyframes(target, 0)[0]).flatten().tolist() == [3, 6]


def test_edge_head_learns_presses_and_releases():
    torch.manual_seed(0)
    model = Policy(replace(TINY, edges=True), pretrained=False)
    out = model.temporal(torch.randn(2, 8, 32))
    assert out["edges"].shape == (2, 8, 2, 22)
    target = {"buttons": torch.zeros(2, 8, 22)}
    target["buttons"][:, 4:6, 2] = 1
    loss = edge_loss(out["edges"], target, torch.ones(2, 8, dtype=torch.bool))
    loss.backward()
    assert model.edge_head.weight.grad.abs().sum() > 0
    assert "edges" not in Policy(TINY, pretrained=False).temporal(torch.randn(1, 4, 32))


def test_temporal_ensemble_averages_what_was_predicted_for_each_frame():
    # frame i predicts i + 10 * k for offset k: the target of frame i is
    # offset 0 of i, offset 1 of i - 1, offset 2 of i - 2
    probs = np.array([[i + 10 * k for k in range(3)] for i in range(5)], np.float32)
    got = temporal_ensemble(probs[..., None], decay=0.0)[:, 0]
    np.testing.assert_allclose(got, [0, 5.5, 11, 12, 13], rtol=1e-6)
    live = ChunkEnsemble(3, decay=0.0)
    for i in range(5):
        now = live({"buttons": probs[i][:, None]})["buttons"][0]
    np.testing.assert_allclose(now, got[-1], rtol=1e-6)


def test_chunking_policy_learns_later_offsets():
    torch.manual_seed(0)
    model = Policy(replace(TINY, chunk=3), pretrained=False)
    out = model.temporal(torch.randn(2, 8, 32))
    later = split_chunk(out["chunk"], True)
    assert later["buttons"].shape == (2, 8, 2, 22)
    assert later["sticks"].shape == (2, 8, 2, 4, 11)
    assert later["turn"].shape == (2, 8, 2, 2, 21)
    probs = chunk_probabilities({k: v.detach() for k, v in out.items()}, True)
    assert probs["gyro"].shape == (2, 8, 3, 3, 21)
    batch = {
        "buttons": torch.rand(2, 10, 22),
        "sticks": torch.full((2, 10, 4), STICK_CENTER),
        "gyro": torch.zeros(2, 10, 3),
        "turn_coef": torch.tensor([[7.7, -0.01, -4.9]] * 2),
        "mask": torch.ones(2, 10, dtype=torch.bool),
    }
    args = argparse.Namespace(
        context=8, min_context=2, component_weight=0.25, consistency_weight=1.0
    )
    loss = chunk_loss(model, out["chunk"], batch, args, None)
    loss.backward()
    assert torch.isfinite(loss) and model.chunk_head.weight.grad.abs().sum() > 0


def test_present_spans_hide_runs_of_frames():
    spans = present_spans(16, 240, 0.25, np.random.default_rng(0)).numpy()
    assert 0.25 <= spans.mean() < 0.35
    for row in spans:  # runs of 4 frames or more (touching spans merge)
        edges = np.flatnonzero(np.diff(np.r_[0, row.astype(int), 0]))
        assert (np.diff(edges)[::2] >= 4).all()
    model = Policy(replace(TINY, mask_token=True), pretrained=False)
    assert model.mask_token.shape == (32,)


def test_adversary_reads_the_present_through_a_reversed_gradient():
    torch.manual_seed(0)
    model = Policy(replace(TINY, adversary=True), pretrained=False)
    batch = {
        "buttons": (torch.rand(2, 8, 22) > 0.7).float(),
        "sticks": torch.full((2, 8, 4), STICK_CENTER),
        "gyro": torch.randn(2, 8, 3),
        "turn_coef": torch.tensor([[7.7, -0.01, -4.9]] * 2),
        "mask": torch.ones(2, 8, dtype=torch.bool),
    }
    grads = {}
    for weight in (0.0, 1.0):
        model.zero_grad()
        args = argparse.Namespace(
            adversary_weight=weight,
            component_weight=0.25,
            consistency_weight=1.0,
            adversary_parts="all" if weight == 0 else "buttons,sticks",
        )
        states = model.states(torch.randn(2, 8, 32))
        adversary_loss(model, states, batch, args, None).backward()
        grads[weight] = sum(
            q.grad.abs().sum()
            for q in model.transformer.parameters()
            if q.grad is not None
        )
        assert model.adversary["buttons"].weight.grad.abs().sum() > 0
    assert grads[0.0] == 0 and grads[1.0] > 0
    assert set(model.read(states.detach())) == {"buttons", "sticks", "gyro", "turn"}


def sampled(probs, press=0.05, release=0.1, temperature=1.0, min_hold=2, seed=0):
    """One button's :class:`ButtonSampler` presses over probabilities
    ``[F]`` (its threshold 0.5)."""
    rng = np.random.default_rng(seed)
    buttons = ButtonSampler([0.5], [press], [release], temperature, min_hold, rng)
    return np.array([buttons.step([p])[0] for p in probs])


def onsets(pressed: np.ndarray) -> int:
    return int(pressed[0] + (pressed[1:] & ~pressed[:-1]).sum())


def test_button_sampler():
    # The hazards: odds against the threshold's, scaled by press / release
    buttons = ButtonSampler([0.5], [0.05], [0.1])
    on, off = buttons.hazards([0.5])
    assert on[0] == pytest.approx(0.05 / 1.05) and off[0] == pytest.approx(0.1 / 1.1)
    on, off = buttons.hazards([0.75])  # odds 3: three times the odds to press
    assert on[0] / (1 - on[0]) == pytest.approx(0.15)
    assert off[0] / (1 - off[0]) == pytest.approx(0.1 / 3)
    # Sustained, a probability under the threshold still presses, sooner the
    # higher it is, and a low one seldom
    counts = {p: onsets(sampled(np.full(3000, p))) for p in (0.02, 0.2, 0.4)}
    assert 0 < counts[0.02] < counts[0.2] < counts[0.4]
    # Hotter presses more where the probability is low
    assert onsets(sampled(np.full(3000, 0.1), temperature=3)) > 2 * onsets(
        sampled(np.full(3000, 0.1))
    )
    # Presses are held, not a draw per frame: far fewer than the frames' flips
    pressed = sampled(np.full(3000, 0.5), press=0.1, release=0.1)
    flips = np.random.default_rng(0).random(3000) < 0.5
    assert 0.3 < pressed.mean() < 0.7 and onsets(pressed) < onsets(flips) / 4
    # Every press lasts the minimum hold, even when let go at once
    pressed = sampled(
        np.tile([0.9, 0.0, 0.0, 0.0, 0.0, 0.0], 500), release=1e6, min_hold=3
    )
    runs = np.diff(np.flatnonzero(np.diff(np.r_[0, pressed.astype(int), 0])))[::2]
    assert len(runs) > 10 and set(runs.tolist()) == {3}
    # The same seed draws the same presses
    probs = np.random.default_rng(1).random(500)
    np.testing.assert_array_equal(sampled(probs, seed=3), sampled(probs, seed=3))
    assert not (sampled(probs, seed=3) == sampled(probs, seed=4)).all()
    # Towards temperature 0 it is the plain latch
    sharp = sampled(probs, temperature=1e-3, min_hold=1)
    np.testing.assert_array_equal(sharp, latch(probs[:, None], [0.5], [0.5], [1])[:, 0])
    with pytest.raises(ValueError):
        ButtonSampler([0.5], [0.05], [0.1], temperature=0)


def test_button_sampler_counts_skipped_frames():
    """A step after skipped frames presses as often as one step a frame."""
    rng = np.random.default_rng(0)
    frames = 6000

    def presses(gap):
        buttons = ButtonSampler([0.5], [0.02], [0.2], rng=rng)
        return onsets(
            np.array([buttons.step([0.3], gap)[0] for _ in range(frames // gap)])
        )

    one, three = presses(1), presses(3)
    assert one > 20 and 0.7 < three / one < 1.3
    # A press held across skipped frames counts them towards its hold
    buttons = ButtonSampler([0.5], [1e6], [1e6], min_hold=3, rng=rng)
    assert buttons.step([0.9])[0] and buttons.step([0.0], 2)[0]  # held 1, then 3
    assert not buttons.step([0.0])[0]


def test_sample_odds_cover_every_button():
    press, release = sample_odds()
    assert press.shape == release.shape == (len(BUTTON_NAMES),)
    assert (press > 0).all() and (release > 0).all()
    for name in ("zr", "zl", "a", "b", "r", "y"):
        assert name in SAMPLE_ODDS
    # The buttons the player seldom presses are seldom pressed
    other = BUTTON_NAMES.index("plus")
    assert press[other] == SAMPLE_ODDS_OTHER[0] < press.max()


@torch.no_grad()
def test_play_samples_held_presses():
    model = tiny_policy()
    torch.nn.init.zeros_(model.heads["buttons"].weight)
    torch.nn.init.constant_(model.heads["buttons"].bias, -0.4)  # p = 0.4
    frames = [(f, time.monotonic(), i) for i, f in enumerate(random_frames(1, 400)[0])]

    def zr(**options):
        out = play.run(model, iter(frames), log=io.StringIO(), **options)
        return np.array(["zr" in a["buttons"] for a in out["actions"]])

    # Under the threshold of 0.5: the latch never presses, the draws do, and
    # each press is held for a while
    assert not zr(button_mode="latch").any()
    pressed = zr(seed=0)
    assert pressed.any() and pressed.sum() >= 3 * onsets(pressed)
    np.testing.assert_array_equal(zr(seed=0), pressed)
    # Towards temperature 0, the latch
    assert not zr(seed=0, temperature=1e-3).any()


def test_planning_heads_summarise_the_next_frames():
    t, h = 6, 4
    batch = {
        "buttons": torch.zeros(1, t + h - 1, 22),
        "sticks": torch.full((1, t + h - 1, 4), STICK_CENTER),
        "gyro": torch.zeros(1, t + h - 1, 3),
        "turn_coef": torch.tensor([[7.7, -0.01, -4.9]]),
        "mask": torch.ones(1, t + h - 1, dtype=torch.bool),
    }
    batch["buttons"][0, 5:7, 7] = 1  # ZR held on frames 5 and 6
    batch["sticks"][0, :, 0] = STICK_CENTER + 850  # half tilt right
    got = horizon_targets(batch, t, h)
    # position 2 sees frames 2-5: ZR once, held 1 of 4; position 0 frames 0-3
    assert got["any"][0, :, 7].tolist() == [0, 0, 1, 1, 1, 1]
    assert got["held"][0, :, 7].tolist() == [0, 0, 0.25, 0.5, 0.5, 0.5]
    torch.testing.assert_close(got["stick"][0, :, 0], torch.full((t,), 0.5))
    assert got["weight"].sum() == t
    batch["mask"][0, 7:] = False  # the last positions' horizons count too few
    assert (
        got["weight"].sum() == t and horizon_targets(batch, t, h)["weight"].sum() == 4
    )
    model = Policy(replace(TINY, horizons=(4, 8)), pretrained=False)
    out = model.temporal(torch.randn(1, t, 32))
    assert out["horizon"].shape == (1, t, 2, HORIZON_WIDTH)
    big = {
        k: torch.cat([v, v], 1) if v.dim() > 1 and k != "turn_coef" else v
        for k, v in batch.items()
    }
    loss = horizon_loss(out["horizon"], big, t, (4, 8))
    loss.backward()
    assert torch.isfinite(loss) and model.horizon_head.weight.grad.abs().sum() > 0


def test_scene_windows_hold_each_sample(tmp_path):
    frames, width = 40, 8
    rng = np.random.default_rng(0)
    (tmp_path / "vid").mkdir()
    np.savez(
        tmp_path / "vid" / "job-00.npz",
        tokens=rng.normal(size=(frames, width)).astype(np.float16),
        valid=np.arange(frames) >= HISTORY,
        in_wave=np.ones(frames, bool),
        button_probs=rng.random((frames, 22)).astype(np.float16),
        sticks=np.full((frames, 4), STICK_CENTER, np.float32),
        gyro=np.zeros((frames, 3), np.float32),
    )
    samples = (frames + EVERY - 1) // EVERY
    scene = np.arange(samples, dtype=np.float16)[:, None].repeat(SCENE_DIM, 1)
    scene_file(tmp_path / "scene", "vid/job-00").parent.mkdir(parents=True)
    np.savez(scene_file(tmp_path / "scene", "vid/job-00"), scene=scene)
    coef = np.array([7.7, -0.01, -4.9], np.float32)
    (track,) = corpus_tracks(
        tmp_path, coef, np.zeros(3, np.float32), scene=tmp_path / "scene"
    )
    item = TokenWindows([track], 8, 4, stride=1, min_context=3)[2]
    start = int(item["frame_index"][0])
    np.testing.assert_array_equal(
        item["scene"][:, 0].numpy(), (start + np.arange(8)) // EVERY
    )
    assert scene_file(Path("s"), "2026-09-27_13-20-24/video-01.mkv") == Path(
        "s/sessions/2026-09-27_13-20-24/video-01.npz"
    )


@torch.no_grad()
def test_rotary_policy_streams_with_kept_keys_and_values():
    torch.manual_seed(0)
    model = Policy(replace(TINY, rope=True), pretrained=False).eval()
    assert model.position is None
    frames = random_frames(1, 12, seed=2)
    stream = Stream(model)
    steps = [stream.step(frame) for frame in frames[0]]
    # While the stream fits in the context: the whole stream at once
    whole = model(frames[:, :8])
    for i in range(8):
        for key in whole:
            torch.testing.assert_close(
                steps[i][key][:, 0], whole[key][:, i], atol=1e-4, rtol=1e-4
            )
    # Causal over a window
    changed = frames.clone()
    changed[:, 5:] = 255 - changed[:, 5:]
    a, b = model(frames[:, :8]), model(changed[:, :8])
    for key in a:
        torch.testing.assert_close(a[key][:, :5], b[key][:, :5])
    # Rotated queries and keys meet by their positions' difference only
    g = torch.Generator().manual_seed(3)
    q, k = torch.randn(2, 1, 2, 3, 8, generator=g)
    near = rotate(q, torch.tensor([4, 9, 11])) @ rotate(k, torch.tensor([1, 2, 3])).mT
    far = (
        rotate(q, torch.tensor([104, 109, 111]))
        @ rotate(k, torch.tensor([101, 102, 103])).mT
    )
    torch.testing.assert_close(near, far, atol=1e-4, rtol=1e-4)


def test_stick_classes():
    rest = stick_rest()
    # Rest in the rest bins; a push by its direction and length
    sticks = np.array(
        [
            [2070.0, 1885.0],  # the player's rest
            [rest[0] + 1500, rest[1]],  # full right
            [rest[0], rest[1] + 1500],  # full up
            [rest[0] - 600, rest[1]],  # partial left
            [rest[0] + 1000, rest[1] - 1000],  # full, down right
        ]
    )
    np.testing.assert_array_equal(stick_class(sticks), [0, 17, 21, 9, 31])
    torch.testing.assert_close(
        stick_class(torch.from_numpy(sticks).float()), torch.tensor([0, 17, 21, 9, 31])
    )
    # Each class decodes into a pair of bins of its own, rest into the rest bins
    grid = stick_class_grid()
    assert grid.shape == (STICK_CLASSES, 11, 11) and (grid.sum((1, 2)) == 1).all()
    assert grid[0, 5, 4] == 1
    assert len({tuple(np.argwhere(g)[0]) for g in grid}) == STICK_CLASSES
    # A class's decoded push is that class again
    pushes = stick_rest() + stick_class_vectors()
    np.testing.assert_array_equal(stick_class(pushes), np.arange(STICK_CLASSES))


@torch.no_grad()
def test_joint_stick_head():
    torch.manual_seed(0)
    model = Policy(replace(TINY, stick_joint=True, rope=True), pretrained=False).eval()
    assert "stick_joint" in model.heads and "lx" not in model.heads
    assert "rx" in model.heads and "ry" in model.heads
    frames = random_frames(2, 6)
    out = model(frames)
    assert out["stick_joint"].shape == (2, 6, STICK_CLASSES)
    # lx's and ly's rows are the marginals of the classes' pairs of bins
    probs = probabilities(out)
    classes = probs["stick_joint"]
    assert classes.shape == (2, 6, STICK_CLASSES)
    pairs = joint_stick(probs)
    np.testing.assert_allclose(pairs.sum((-2, -1)), 1, atol=1e-5)
    np.testing.assert_allclose(pairs[..., 5, 4], classes[..., 0], atol=1e-6)
    np.testing.assert_allclose(probs["sticks"][..., 0, :], pairs.sum(-1), atol=1e-5)
    np.testing.assert_allclose(probs["sticks"][..., 1, :], pairs.sum(-2), atol=1e-5)
    # Decoded: the most likely class's push
    decoded = decode_probabilities(probs)
    best = classes.argmax(-1)
    np.testing.assert_allclose(
        decoded["sticks"][..., :2], stick_rest() + stick_class_vectors()[best], atol=0.1
    )
    # The loss: the class's cross-entropy in place of lx's and ly's
    sticks = torch.tensor([3360.0, 3360.0, 2100.0, 2100.0]).expand(2, 6, 4)
    batch = {
        "buttons": torch.zeros(2, 6, 22, dtype=torch.bool),
        "sticks": sticks,
        "gyro": torch.zeros(2, 6, 3),
    }
    target = targets(batch)
    assert (target["stick_class"] == stick_class(np.array([3360.0, 3360.0]))).all()
    losses = idm_loss(out, target, torch.ones(2, 6, dtype=torch.bool))
    joint = torch.nn.functional.cross_entropy(
        out["stick_joint"].flatten(0, 1), target["stick_class"].flatten()
    )
    right = torch.nn.functional.cross_entropy(
        out["sticks"][..., 2:, :].flatten(0, 2),
        target["sticks"][..., 2:].flatten(),
        reduction="none",
    ).view(12, 2)
    expected = (joint + (0.5 * right[:, 0] + right[:, 1]).mean()) / 4
    torch.testing.assert_close(losses["sticks"], expected, atol=1e-5, rtol=1e-5)
    # Live as over the whole stream
    stream = Stream(model)
    steps = [stream.step(frame) for frame in frames[0]]
    torch.testing.assert_close(
        steps[-1]["stick_joint"][:, 0],
        out["stick_joint"][:1, -1],
        atol=1e-4,
        rtol=1e-4,
    )
    with pytest.raises(ValueError):
        Policy(replace(TINY, stick_joint=True, chunk=3), pretrained=False)


def test_joint_stick_checkpoint_round_trip(tmp_path):
    torch.manual_seed(0)
    model = Policy(replace(TINY, stick_joint=True), pretrained=False).eval()
    path = tmp_path / "best.pt"
    torch.save({"config": model.config.to_dict(), "model": model.state_dict()}, path)
    loaded = load_policy(path)
    assert loaded.config.stick_joint
    frames = random_frames(1, 4)
    with torch.no_grad():
        torch.testing.assert_close(
            loaded(frames)["stick_joint"], model(frames)["stick_joint"]
        )


def test_policy_starts_from_an_idm():
    torch.manual_seed(0)
    idm = IDM(
        IDMConfig(clip_len=8, d_model=32, layers=1, heads=2, height=64, width=96),
        pretrained=False,
    )
    model = tiny_policy(seed=1)
    counts = init_from_idm(model, {"model": idm.state_dict()})
    # Everything but the camera turn fit, which the IDM keeps elsewhere, and
    # the button latch's release and hold, which it has not
    assert counts["kept"] == 3 and counts["copied"] == len(idm.state_dict())
    torch.testing.assert_close(model.encoder.stem.weight, idm.encoder.stem.weight)
    torch.testing.assert_close(
        model.transformer.layers[0].linear1.weight,
        idm.transformer.layers[0].linear1.weight,
    )
    # The same taps, looking back instead of around
    assert model.encoder.stem.padding[0] == 0 and idm.encoder.stem.padding[0] == 2


def test_corpus_tokens_are_the_policys():
    # The tokens the IDM's shared pass keeps, shifted as the causal stem
    # shifts its taps, are what a policy started from that IDM computes
    torch.manual_seed(0)
    idm = IDM(
        IDMConfig(clip_len=8, d_model=32, layers=1, heads=2, height=64, width=96),
        pretrained=False,
    ).eval()
    model = tiny_policy(seed=1)
    init_from_idm(model, {"model": idm.state_dict()})
    video = random_frames(1, 30)[0]
    kept = {}
    predict_frames(idm, lambda a, b: video[a:b], len(video), stride=4, tokens=kept)
    tokens, valid = policy_tokens(idm, kept, len(video))
    assert valid.tolist() == [False] * HISTORY + [True] * (len(video) - HISTORY)
    with torch.no_grad(), torch.autocast("cpu", torch.bfloat16):
        expected = model.tokens(video[None], HISTORY)[0].float().numpy()
    np.testing.assert_allclose(tokens[HISTORY:], expected, atol=1e-3, rtol=1e-3)


def test_the_labeller_finds_the_videos_on_an_http_server(tmp_path):
    # With --video-url the corpus folder holds only its manifest and segments,
    # and a video counts as downloaded when the server serves it whole
    import functools
    import threading
    from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer

    from agentzero.policy.corpus import corpus_jobs

    served = tmp_path / "served"
    (served / "TopPlayers" / "新月-c7p").mkdir(parents=True)
    (served / "TopPlayers" / "新月-c7p" / "a.mp4").write_bytes(b"x" * 10)
    (served / "TopPlayers" / "新月-c7p" / "b.mp4").write_bytes(b"x" * 4)  # cut short
    corpus = tmp_path / "index" / "TopPlayers"
    corpus.mkdir(parents=True)
    files = [f"新月-c7p/{name}.mp4" for name in "abc"]  # c: not on the server
    (corpus / "manifest.jsonl").write_text(
        "".join(
            json.dumps({"download": {"status": "done", "file": f, "bytes": 10}}) + "\n"
            for f in files
        )
    )
    (corpus / "segments.jsonl").write_text(
        "".join(
            json.dumps({"video": f, "job": job, "dive": job == 1}) + "\n"
            for f in files
            for job in (0, 1)
        )
    )
    handler = functools.partial(SimpleHTTPRequestHandler, directory=str(served))
    server = ThreadingHTTPServer(("127.0.0.1", 0), handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        jobs = corpus_jobs(corpus, f"http://127.0.0.1:{server.server_port}/")
    finally:
        server.shutdown()
        server.server_close()
    assert {f: [j["job"] for j in js] for f, js in jobs.items()} == {files[0]: [0]}
    assert corpus_jobs(corpus) == {}  # nothing in the folder itself


def test_button_latch():
    probs = np.array([0.1, 0.6, 0.45, 0.6, 0.45, 0.2, 0.7, 0.1, 0.1])[:, None]
    # A plain threshold flickers with the probability
    plain = latch(probs, [0.5], [0.5], [1])[:, 0]
    assert plain.tolist() == [0, 1, 0, 1, 0, 0, 1, 0, 0]
    # Released only below 0.3: one press through the dip, one more later
    held = latch(probs, [0.5], [0.3], [1])[:, 0]
    assert held.tolist() == [0, 1, 1, 1, 1, 0, 1, 0, 0]
    # A minimum hold of 3 frames keeps the last press on
    long = latch(probs, [0.5], [0.3], [3])[:, 0]
    assert long.tolist() == [0, 1, 1, 1, 1, 0, 1, 1, 1]
    # A new sequence starts released
    starts = np.zeros(9, bool)
    starts[7] = True
    assert not latch(probs, [0.5], [0.3], [3], starts)[7, 0]
    # Live, frame by frame, the same
    buttons = ButtonLatch([0.5], [0.3], [3])
    assert [bool(buttons.step(p)[0]) for p in probs] == long.tolist()


def test_stick_smoother():
    lx, ly = stick_rest()
    right = np.array([lx + 1700, ly, 1000, 3000])
    left = np.array([lx - 1700, ly, 1000, 3000])
    rest = np.array([lx, ly, 1000, 3000])
    smoother = StickSmoother()
    # A push is reached gradually, the right stick left as it is
    pushes = [smoother.step(right) for _ in range(20)]
    assert pushes[0][0] == pytest.approx(lx + STICK_SMOOTH * 1700)
    assert pushes[0][1] == pytest.approx(ly)
    assert pushes[-1][0] == pytest.approx(lx + 1700, abs=1)
    assert all(p[2] == 1000 and p[3] == 3000 for p in pushes)
    # Letting go rests at once, and the average starts again from rest
    np.testing.assert_allclose(smoother.step(rest)[:2], [lx, ly], atol=1e-3)
    assert smoother.step(right)[0] == pytest.approx(pushes[0][0])
    # Flipping left and right every frame no longer counts as pushed
    smoother.reset()
    flips = [smoother.step(right if i % 2 else left)[0] for i in range(40)]
    assert max(abs(x - lx) for x in flips[10:]) < 600
    # One that only turns the stick leaves it pushed as far as it was
    turning = StickSmoother(turns=True)
    ahead = np.array([lx, ly + 1700, 1000, 3000])
    ways = [turning.step(v) - rest for v in [right] * 3 + [ahead] * 12]
    assert all(np.hypot(*w[:2]) == pytest.approx(1700, abs=1) for w in ways)
    assert ways[3][0] > 1000 > 600 > ways[5][0] > 0 and abs(ways[-1][0]) < 50
    # A corner stays within the 12 bits; weight 0 changes nothing
    corner = np.array([4095.0, 0.0, STICK_CENTER, STICK_CENTER])
    smoother.reset()
    for _ in range(50):
        out = smoother.step(corner)
    assert 0 <= out.min() and out.max() <= 4095
    np.testing.assert_array_equal(StickSmoother(0).step(left), left)


def pair_probs(masses: dict[tuple[int, int], float]) -> np.ndarray:
    """``[11, 11]`` probabilities of the left stick's pairs of bins."""
    joint = np.zeros((11, 11))
    for (x, y), mass in masses.items():
        joint[x, y] = mass
    return joint / joint.sum()


def test_stick_rest_is_the_players():
    # The player's controller rests at about (2070, 1885): lx's centre bin,
    # the bin under ly's
    assert STICK_REST_BINS == (5, 4)
    assert STICK.encode(np.array([2070.0, 1885.0])).tolist() == [5, 4]
    np.testing.assert_allclose(stick_rest(), STICK.centers()[[5, 4]])


def test_joint_stick():
    g = np.random.default_rng(0)
    sticks = g.dirichlet(np.ones(11), (3, 4))
    joint = joint_stick({"sticks": sticks})
    assert joint.shape == (3, 11, 11)
    np.testing.assert_allclose(joint.sum((-2, -1)), 1)
    np.testing.assert_allclose(joint.sum(-1), sticks[:, 0])
    np.testing.assert_allclose(joint.sum(-2), sticks[:, 1])
    # A joint head's classes, each on the pair it decodes into
    classes = g.dirichlet(np.ones(STICK_CLASSES), 3)
    pairs = joint_stick({"sticks": sticks, "stick_joint": classes})
    np.testing.assert_allclose(pairs.sum((-2, -1)), 1)
    np.testing.assert_allclose(pairs[:, 5, 4], classes[:, 0])


def test_stick_odds():
    assert stick_odds(1.0) == pytest.approx(STICK_ODDS[1.0])
    assert stick_odds(3.0) == pytest.approx(STICK_ODDS[3.0])
    # Between the calibrations log-linear, outside them the nearest
    press, release = stick_odds(2.0)
    assert STICK_ODDS[1.0][0] < press < STICK_ODDS[3.0][0]
    assert STICK_ODDS[3.0][1] < release < STICK_ODDS[1.0][1]
    assert stick_odds(0.5) == pytest.approx(STICK_ODDS[1.0])
    assert stick_odds(10.0) == pytest.approx(STICK_ODDS[3.0])


def pushed_runs(sticks: np.ndarray) -> tuple[np.ndarray, list[int]]:
    """bool ``[F]`` off rest, and the lengths of the pushes."""
    pushed = np.abs(sticks - stick_rest()).max(1) > 1
    edges = np.diff(np.r_[0, pushed.astype(int), 0])
    lengths = np.flatnonzero(edges == -1) - np.flatnonzero(edges == 1)
    return pushed, lengths.tolist()


def test_stick_sampler_pushes_what_the_argmax_rests():
    # Each axis's rest bin is its most likely, yet a push in one of four
    # directions holds 9/10 of the mass: the argmax rests the stick, the
    # draws push it, held, in one direction at a time
    spread = pair_probs(
        {(5, 4): 0.1, (10, 4): 0.225, (0, 4): 0.225, (5, 10): 0.225, (5, 0): 0.225}
    )
    assert spread.sum(1).argmax() == 5 and spread.sum(0).argmax() == 4
    sampler = StickSampler(rng=np.random.default_rng(0))
    sticks = np.array([sampler.step(spread) for _ in range(3000)])
    pushed, lengths = pushed_runs(sticks)
    assert pushed.mean() > 0.6 and min(lengths) >= STICK_MIN_HOLD
    # A push keeps its direction: few changes against a draw a frame
    angle = np.arctan2(*(sticks[pushed] - stick_rest())[:, ::-1].T)
    turns = (np.abs(np.angle(np.exp(1j * np.diff(angle)))) > np.pi / 4).mean()
    assert turns < 0.1
    # A push towards one pair reaches it; rest held keeps the stick at rest
    right = pair_probs({(10, 4): 0.9, (5, 4): 0.1})
    sampler = StickSampler(rng=np.random.default_rng(1))
    sticks = np.array([sampler.step(right) for _ in range(300)])
    pushed, _ = pushed_runs(sticks)
    assert pushed.mean() > 0.75
    np.testing.assert_allclose(sticks[pushed][-1], [3800, stick_rest()[1]], atol=1)
    resting = pair_probs({(5, 4): 0.98, (6, 4): 0.02})
    sampler = StickSampler(rng=np.random.default_rng(2))
    sticks = np.array([sampler.step(resting) for _ in range(3000)])
    assert pushed_runs(sticks)[0].mean() < 0.05
    # The same seed draws the same stick
    probs = [
        pair_probs(dict(zip([(5, 4), (10, 4), (5, 10)], g)))
        for g in np.random.default_rng(3).dirichlet(np.ones(3), 200)
    ]
    a = [StickSampler(rng=np.random.default_rng(4)).step(p) for p in probs]
    b = [StickSampler(rng=np.random.default_rng(4)).step(p) for p in probs]
    np.testing.assert_array_equal(a, b)
    with pytest.raises(ValueError):
        StickSampler(aim=0)


def test_stick_sampler_follows_a_new_direction():
    # Pushed right, then the push mass goes up: within a few frames the
    # stick points up
    sampler = StickSampler(rng=np.random.default_rng(0))
    right = pair_probs({(10, 4): 0.95, (5, 4): 0.05})
    up = pair_probs({(5, 10): 0.95, (5, 4): 0.05})
    for _ in range(30):
        sampler.step(right)
    first = [sampler.step(up) for _ in range(30)]
    angle = [np.degrees(np.arctan2(*(s - stick_rest())[::-1])) for s in first]
    assert abs(angle[-1] - 90) < 5 and sum(abs(a - 90) > 45 for a in angle) < 10
    # A push held across skipped frames still lets go as often
    rng = np.random.default_rng(1)

    def lets_go(gap):
        sampler = StickSampler(rng=rng)
        for _ in range(20):
            sampler.step(right)
        steps = [
            sampler.step(pair_probs({(5, 4): 0.9, (10, 4): 0.1}), gap)
            for _ in range(60 // gap)
        ]
        return pushed_runs(np.array(steps))[0].mean() < 0.5

    assert lets_go(1) and lets_go(3)


@torch.no_grad()
def test_play_smooths_the_left_stick():
    model = tiny_policy()
    torch.nn.init.zeros_(model.heads["lx"].weight)
    torch.nn.init.zeros_(model.heads["lx"].bias)
    model.heads["lx"].bias[-1] = 50.0  # pushed all the way right
    frames = [(f, time.monotonic(), i) for i, f in enumerate(random_frames(1, 3)[0])]
    options = {"log": io.StringIO(), "stick_mode": "mode"}
    raw = play.run(model, iter(frames), stick_smooth=0, **options)
    smooth = play.run(model, iter(frames), **options)
    assert [a["left_stick"][0] for a in raw["actions"]] == [3800] * 3
    lx = [a["left_stick"][0] for a in smooth["actions"]]
    assert lx[0] == round(STICK_CENTER + STICK_SMOOTH * 1700)
    assert lx[0] < lx[1] < lx[2] < 3800


@torch.no_grad()
def test_play_draws_the_left_stick():
    # Each axis's rest bin is its most likely (0.4), the push mass 0.84:
    # the most likely bins rest the stick, the draws push it
    model = tiny_policy()
    for name, rest in (("lx", 5), ("ly", 4)):
        torch.nn.init.zeros_(model.heads[name].weight)
        probs = torch.full((11,), 1e-6)
        probs[[rest, 0, 10]] = torch.tensor([0.4, 0.3, 0.3])
        model.heads[name].bias.copy_(probs.log())
    frames = [(f, time.monotonic(), i) for i, f in enumerate(random_frames(1, 120)[0])]

    def left(**options):
        out = play.run(model, iter(frames), log=io.StringIO(), **options)
        return np.array([a["left_stick"] for a in out["actions"]], np.float64)

    rest = np.round(stick_rest())
    assert (left(stick_mode="mode") == rest).all()
    drawn = left(seed=0)
    assert (np.abs(drawn - rest).max(1) > 600).mean() > 0.5
    np.testing.assert_array_equal(left(seed=0), drawn)


def test_tune_latch_stops_the_flicker():
    rng = np.random.default_rng(0)
    frames = 3000
    truth = np.zeros((frames, 2), bool)
    for start in rng.choice(frames - 20, 60, replace=False):
        truth[start : start + 12, 0] = True
    # Probabilities that hover around 0.5 while pressed
    probs = np.where(truth, 0.55, 0.1) + rng.normal(0, 0.12, truth.shape)
    probs = probs.clip(0, 1).astype(np.float32)
    mask = np.ones(frames, bool)
    thresholds = np.full(2, 0.5, np.float32)
    tuned = tune_latch(probs, truth, mask, thresholds)
    assert tuned["release"][0] < tuned["press"][0] or tuned["hold"][0] > 1
    assert tuned["hold"][1] == 1 and tuned["press"][1] == 0.5  # never pressed

    def presses(pressed):
        return int((pressed[1:] & ~pressed[:-1]).sum() + pressed[0])

    plain = presses(probs[:, 0] > 0.5)
    latched = latch(probs, tuned["press"], tuned["release"], tuned["hold"])[:, 0]
    real = presses(truth[:, 0])
    assert 0.5 * real <= presses(latched) <= 1.5 * real < plain / 2


def test_token_windows(tmp_path):
    frames, width = 60, 8
    rng = np.random.default_rng(0)
    arrays = {
        "tokens": rng.normal(size=(frames, width)).astype(np.float16),
        "valid": np.arange(frames) >= HISTORY,
        "in_wave": np.arange(frames) < 50,
        "button_probs": rng.random((frames, 22)).astype(np.float16),
        "sticks": np.full((frames, 4), STICK_CENTER, np.float32),
        "gyro": np.zeros((frames, 3), np.float32),
        "turn": np.zeros((frames, 2), np.float32),
    }
    (tmp_path / "vid").mkdir()
    np.savez(tmp_path / "vid" / "job-00.npz", **arrays)
    coef = np.array([7.7, -0.01, -4.9], np.float32)
    (track,) = corpus_tracks(tmp_path, coef, np.zeros(3, np.float32))
    assert track.ranges == [(HISTORY, frames)]
    length, lead = 8, 4
    windows = TokenWindows([track], length, lead, stride=1, min_context=3)
    assert len(windows) == frames - HISTORY - length - lead + 1
    item = windows[0]
    assert item["frame_index"][0] == HISTORY
    assert (item["target_index"] == item["frame_index"] + lead).all()
    np.testing.assert_array_equal(item["tokens"], arrays["tokens"][5:13])
    assert item["buttons"].dtype == torch.float32  # soft targets
    assert item["mask"][:2].tolist() == [False, False] and item["mask"][2]
    # Targets past the waves do not count
    last = windows[len(windows) - 1]
    assert not last["mask"][-1]
    # B2's windows also hold the tokens after them, zeros past the end
    ahead = TokenWindows([track], length, lead, 1, 3, future=6)
    item = ahead[len(ahead) - 1]
    stop = int(item["frame_index"][-1]) + 1
    assert int(item["ahead_count"]) == frames - stop == 4
    np.testing.assert_array_equal(item["ahead"][:4], arrays["tokens"][stop:])
    assert not item["ahead"][4:].any()
    # A head that predicts every future token exactly has no loss; frames
    # past the video's end do not count
    head = FutureHead(width, 6)
    batch = {k: v[None] for k, v in item.items()}
    sequence = torch.cat([batch["tokens"], batch["ahead"]], 1).float()
    future = torch.stack([sequence[0, i + 1 : i + 7] for i in range(length)])
    perfect = (future - sequence[0, :length, None]).flatten(1)
    with torch.no_grad():
        head.linear.weight.zero_()
        head.linear.bias.zero_()
    states = torch.zeros(1, length, width)
    batch["mask"] = torch.ones(1, length, dtype=torch.bool)
    guessed = head.loss(states, batch)  # guesses "no change"
    head.linear.bias.data = perfect[-1]  # right for the last position only
    batch["mask"][0, :-1] = False
    assert head.loss(states, batch) < 1e-6 < guessed
    # Stored as int8 on the way to the GPU: the same tokens within a step
    (small,) = corpus_tracks(tmp_path, coef, np.zeros(3, np.float32), int8=True)
    assert small.tokens.dtype == torch.int8
    exact = arrays["tokens"][HISTORY:].astype(np.float32)
    read = small.read(slice(HISTORY, frames)).numpy()
    step = np.abs(exact).max(0) / 127
    assert (np.abs(read - exact) <= step / 2 + 1e-6).all()
    item = TokenWindows([small], length, lead, stride=1, min_context=3)[0]
    np.testing.assert_allclose(item["tokens"], exact[:length], atol=step.max())
    # An IDM trained with pressed frames weighing 3 says 0.5 for odds of 1/3
    np.testing.assert_allclose(
        calibrated(np.array([0.5, 0.0, 1.0]), np.array([3.0, 3.0, 3.0])),
        [0.25, 0.0, 1.0],
    )


def test_corpus_windows_mix_into_the_players_batches():
    # The player's windows (bool buttons, float16 tokens) first, then the
    # corpus's as the stream gives them (int8 tokens with their steps)
    own = {
        "tokens": torch.ones(2, 5, 4, dtype=torch.float16),
        "buttons": torch.ones(2, 5, 22, dtype=torch.bool),
        "mask": torch.ones(2, 5, dtype=torch.bool),
        "sticks": torch.full((2, 5, 4), 2100.0),
        "frame_index": torch.zeros(2, 5, dtype=torch.long),
    }
    corpus = {
        "tokens": torch.full((3, 5, 4), 2, dtype=torch.int8),
        "token_scale": torch.full((3, 4), 0.5),
        "buttons": torch.full((3, 5, 22), 0.25, dtype=torch.float16),
        "mask": torch.zeros(3, 5, dtype=torch.bool),
        "sticks": torch.full((3, 5, 4), 3000.0),
    }
    batches = list(tokens_module.mixed([own], [corpus], torch.device("cpu")))
    assert len(batches) == 1
    batch = batches[0]
    assert set(batch) == {"tokens", "buttons", "mask", "sticks"}
    assert batch["tokens"].shape == (5, 5, 4)
    torch.testing.assert_close(batch["tokens"][:2], torch.ones(2, 5, 4))
    torch.testing.assert_close(batch["tokens"][2:], torch.ones(3, 5, 4))
    assert batch["buttons"].dtype == torch.float16
    assert (batch["buttons"][:2] == 1).all() and (batch["buttons"][2:] == 0.25).all()
    assert batch["mask"][:2].all() and not batch["mask"][2:].any()


def test_second_stage_defaults():
    # A first stage and a second keep their own recipes unless told
    assert tokens_module.FINE_TUNE == {
        "steps": 600,
        "lr": 3e-5,
        "warmup": 100,
        "val_every": 20,
        "patience": 0,
    }
    assert tokens_module.FIRST_STAGE["lr"] == 3e-4


def test_streamed_windows_are_the_token_windows(tmp_path):
    # Two jobs packed to disk give the batches TokenWindows gives from int8
    # tokens on the device: the same windows in the same order, the same
    # targets, the scene within an int8 step
    rng = np.random.default_rng(0)
    weight = np.full(22, 2.0, np.float32)
    for job, frames in (("a/job-00", 50), ("b/job-01", 41)):
        (tmp_path / job).parent.mkdir(parents=True, exist_ok=True)
        np.savez(
            tmp_path / f"{job}.npz",
            tokens=rng.normal(size=(frames, 8)).astype(np.float16),
            valid=np.arange(frames) >= HISTORY,
            in_wave=rng.random(frames) < 0.8,
            button_probs=rng.random((frames, 22)).astype(np.float16),
            sticks=rng.random((frames, 4)).astype(np.float32),
            gyro=rng.normal(size=(frames, 3)).astype(np.float32),
        )
        samples = (frames + EVERY - 1) // EVERY
        scene_file(tmp_path / "scene", job).parent.mkdir(parents=True, exist_ok=True)
        np.savez(
            scene_file(tmp_path / "scene", job),
            scene=rng.normal(size=(samples, SCENE_DIM)).astype(np.float16),
        )
    names = ["a/job-00", "b/job-01"]
    pack(tmp_path, names, weight, tmp_path / "pack", tmp_path / "scene")
    coef = np.array([7.7, -0.01, -4.9], np.float32)
    tracks = corpus_tracks(
        tmp_path, coef, np.zeros(3, np.float32), weight, int8=True,
        scene=tmp_path / "scene",
    )  # fmt: skip
    length, lead = 8, 4
    windows = TokenWindows(tracks, length, lead, stride=1, min_context=3)
    stream = StreamWindows(
        tmp_path / "pack", None, length, lead, coef, min_context=3, scene=True
    )
    assert len(stream) == len(windows)
    picked = [0, 7, len(windows) - 1, 20, len(windows) - 2]
    batch = to_float(stream[picked])
    # Each job's scene in 127 steps of its largest size: a step at most this
    largest = [
        np.abs(np.load(scene_file(tmp_path / "scene", job))["scene"]).max(0)
        for job in names
    ]
    step = np.max(largest, 0).astype(np.float32) / 127
    for i, n in enumerate(picked):
        item = windows[n]
        torch.testing.assert_close(batch["tokens"][i], item["tokens"])
        for key in ("mask", "sticks", "gyro", "turn_coef"):
            torch.testing.assert_close(batch[key][i], item[key])
        torch.testing.assert_close(
            batch["buttons"][i].float(), item["buttons"], atol=1e-3, rtol=1e-3
        )
        error = (batch["scene"][i] - item["scene"].float()).abs().numpy()
        assert (error <= step / 2 + 1e-3).all()
    # Frame weights follow each window's targets, lead frames on
    weights = {
        "a/job-00": np.arange(50, dtype=np.float32),
        "b/job-01": 1000 + np.arange(41, dtype=np.float32),
    }
    weighted = StreamWindows(
        tmp_path / "pack", None, length, lead, coef, min_context=3, weights=weights
    )[picked]["weight"].numpy()
    for i, n in enumerate(picked):
        target = windows[n]["frame_index"].numpy() + lead
        np.testing.assert_array_equal(weighted[i] % 1000, target)
    # A run's jobs by name; the button rates of what it trains on
    only = StreamWindows(tmp_path / "pack", {"b/job-01"}, length, lead, coef)
    assert len(only) == 41 - HISTORY - length - lead + 1 and "scene" not in only[[0]]
    mask = np.load(tmp_path / "b/job-01.npz")["in_wave"]
    probs = calibrated(np.load(tmp_path / "b/job-01.npz")["button_probs"], weight)
    np.testing.assert_allclose(only.rates(), probs[mask].mean(0), atol=1e-3)


@pytest.fixture(scope="module")
def counting_video(tmp_path_factory) -> tuple:
    """A lossless 96 x 64 video whose frame ``i`` is grey level ``3 i``."""
    frames = 80
    path = tmp_path_factory.mktemp("video") / "count.mkv"
    raw = b"".join(bytes([3 * i]) * (64 * 96) for i in range(frames))
    subprocess.run(
        ["ffmpeg", "-v", "error", "-f", "rawvideo", "-pix_fmt", "gray"]
        + ["-s", "96x64", "-r", "30", "-i", "pipe:0", "-c:v", "ffv1", str(path)],
        input=raw,
        check=True,
    )
    return path, frames


def counting_track(path, frames: int, ranges) -> Track:
    index = np.arange(frames, dtype=np.float32)
    return Track(
        name="count",
        video=path,
        constant_rate=False,
        mask=np.ones(frames, bool),
        buttons=np.zeros((frames, 22), bool),
        sticks=np.stack([index] * 4, 1),
        gyro=np.zeros((frames, 3), np.float32),
        bias=np.zeros(3, np.float32),
        turn_coef=np.full(3, np.nan, np.float32),
        ranges=ranges,
    )


def test_windows_see_only_the_past(counting_video):
    path, frames = counting_video
    track = counting_track(path, frames, [(0, 40), (50, 80)])
    length, lead = 8, 3
    windows = PolicyWindows(
        [track], length, lead, stride=1, min_context=3, height=64, width=96
    )
    # Every window's frames and targets stay inside one range
    assert len(windows) == (40 - length - lead + 1) + (30 - length - lead + 1)
    for index in (0, 1, 7, len(windows) - 1, 29):
        item = windows[index]
        seen = (item["frames"].float().mean((1, 2, 3)) / 3).round().long()
        start = int(item["frame_index"][0])
        # History: the frames before the window, the first one repeated at
        # the start of the video
        expected = [max(0, start - HISTORY + i) for i in range(HISTORY)]
        assert seen[:HISTORY].tolist() == expected
        # Position p shows frame start + p ...
        assert seen[HISTORY:].tolist() == item["frame_index"].tolist()
        # ... and is scored on the action lead frames later, which no frame
        # of the window up to p shows
        target = item["target_index"]
        assert (target == item["frame_index"] + lead).all()
        assert (item["sticks"][:, 0].long() == target).all()
        for p in range(length):
            assert seen[: HISTORY + p + 1].max() < target[p]
        assert not item["mask"][:2].any() and item["mask"][2:].all()
        in_range = [(a, b) for a, b in track.ranges if a <= start < b]
        assert len(in_range) == 1 and target.max() < in_range[0][1]


def test_lead_zero_is_refused(counting_video):
    path, frames = counting_video
    with pytest.raises(ValueError):
        PolicyWindows([counting_track(path, frames, [(0, 80)])], 8, 0)


def test_evaluation_shares_tokens(counting_video):
    # Each frame decoded and its token computed once gives every window's
    # own outputs, at the video's start (history repeated) and in a later
    # range alike
    path, frames = counting_video
    track = counting_track(path, frames, [(0, 40), (50, 80)])
    model = tiny_policy()
    model.config.lead = 3
    shared = predict_track(model, track, min_context=3, batch=2)
    alone = predict_track(model, track, min_context=3, batch=2, reuse=False)
    np.testing.assert_array_equal(shared["target"], alone["target"])
    np.testing.assert_allclose(shared["button_probs"], alone["button_probs"], atol=1e-5)
    np.testing.assert_allclose(shared["gyro"], alone["gyro"], atol=1e-5)


def test_live_evaluation_is_the_stream(counting_video):
    # Every frame from the last context frames at the newest position, as
    # agentzero-play's Stream steps through the video
    path, frames = counting_video
    track = counting_track(path, frames, [(0, frames)])
    model = tiny_policy()
    model.config.lead = 3
    live = predict_track_live(model, track, min_context=1, batch=5)
    assert live["target"].tolist() == list(range(3, frames))
    decoder = open_video_file(path, 64, 96)
    stream = Stream(model)
    stepped = []
    with torch.no_grad(), torch.autocast("cpu", torch.bfloat16):
        for frame in decoder.get_frames_in_range(0, frames - 3).data:
            stepped.append(probabilities(stream.step(frame))["buttons"][0, 0])
    np.testing.assert_allclose(live["button_probs"], np.array(stepped), atol=2e-3)


def test_scored_positions_cover_each_target_once():
    context, stride = 64, 32
    starts = range(0, 320, stride)
    covered = []
    for s in starts:
        keep = scored_positions(context, s == 0, 16)
        covered += list(range(s + keep.start, s + keep.stop))
    assert covered == list(range(15, 320 - stride + context))


def namespace(**overrides) -> argparse.Namespace:
    values = {"send": None, "dry_run": False, "yes_control_the_switch": False}
    values |= {"video": None, "capture": None, "preview": None}
    return argparse.Namespace(**(values | overrides))


def test_sending_needs_both_flags_and_a_live_source(monkeypatch):
    assert play.send_refusal(namespace()) is None
    live = {"capture": "-f v4l2 -i /dev/video0"}
    assert play.send_refusal(namespace(send="pi:7332", **live))
    assert play.send_refusal(
        namespace(send="pi:7332", dry_run=True, yes_control_the_switch=True, **live)
    )
    assert play.send_refusal(
        namespace(send="pi:7332", yes_control_the_switch=True, video="game.mp4")
    )
    assert (
        play.send_refusal(
            namespace(send="pi:7332", yes_control_the_switch=True, **live)
        )
        is None
    )

    # The command line refuses before loading a model or opening a socket
    def no_network(*args, **kwargs):
        raise AssertionError("tried to connect")

    monkeypatch.setattr(socket, "create_connection", no_network)
    for flags in (
        ["--send", "127.0.0.1:9", "--dry-run", "--yes-control-the-switch"],
        ["--send", "127.0.0.1:9"],
    ):
        argv = ["agentzero-play", "--checkpoint", "none.pt", "--capture", "x", *flags]
        monkeypatch.setattr(sys, "argv", argv)
        with pytest.raises(SystemExit) as exit:
            play.main()
        assert exit.value.code == 2


def test_play_refuses_a_temperature_of_zero(monkeypatch):
    argv = ["agentzero-play", "--checkpoint", "none.pt", "--capture", "x"]
    monkeypatch.setattr(sys, "argv", [*argv, "--button-temperature", "0"])
    with pytest.raises(SystemExit) as exit:
        play.main()
    assert exit.value.code == 2


def test_websocket_frames():
    def server_frame(opcode: int, payload: bytes, fin: bool = True) -> bytes:
        n = len(payload)
        head = bytes([(0x80 if fin else 0) | opcode])
        if n < 126:
            head += bytes([n])
        elif n < 1 << 16:
            head += bytes([126]) + struct.pack(">H", n)
        else:
            head += bytes([127]) + struct.pack(">Q", n)
        return head + payload

    payloads = [b"hello", bytes(300), bytes(range(256)) * 300]
    data = b"".join(server_frame(0x2, p) for p in payloads)
    stream = io.BytesIO(data + play.ws_frame(0x2, b"masked"))
    for payload in payloads:
        assert play.read_ws_frame(stream) == (True, 0x2, payload)
    assert play.read_ws_frame(stream) == (True, 0x2, b"masked")
    assert play.read_ws_frame(stream) is None


def test_references():
    frames = 400
    rng = np.random.default_rng(1)
    buttons = np.zeros((frames, 22), bool)
    buttons[:, BUTTON_NAMES.index("zl")] = rng.random(frames) < 0.7
    buttons[:, BUTTON_NAMES.index("zr")] = rng.random(frames) < 0.2
    sticks = rng.uniform(0, 4095, (frames, 4)).astype(np.float32)
    track = Track(
        name="t",
        video=None,
        constant_rate=True,
        mask=np.ones(frames, bool),
        buttons=buttons,
        sticks=sticks,
        gyro=rng.normal(0, 1, (frames, 3)).astype(np.float32),
        bias=np.zeros(3, np.float32),
        turn_coef=np.full(3, np.nan, np.float32),
        ranges=[(0, frames)],
    )
    prior = action_prior([track])
    np.testing.assert_allclose(prior["rates"], buttons.mean(0), rtol=1e-6)
    np.testing.assert_allclose(prior["sticks"], np.median(sticks, 0), rtol=1e-6)
    target = np.arange(10, 300)
    guess = references(track, target, 6, prior, np.random.default_rng(0))
    # Majority: held when held in most frames, the medians otherwise
    majority = guess["majority"]
    assert majority["buttons"][:, BUTTON_NAMES.index("zl")].all()
    assert not majority["buttons"][:, BUTTON_NAMES.index("zr")].any()
    np.testing.assert_array_equal(majority["sticks"][0], prior["sticks"])
    # Prior: pressed at about the training rate
    pressed = guess["prior"]["buttons"].mean(0)
    for name in ("zl", "zr"):
        i = BUTTON_NAMES.index(name)
        assert abs(pressed[i] - prior["rates"][i]) < 0.07
    # Repeat last: the true action lead frames before the target
    np.testing.assert_array_equal(guess["repeat_last"]["buttons"], buttons[target - 6])
    np.testing.assert_array_equal(guess["repeat_last"]["sticks"], sticks[target - 6])


def test_press_summary():
    actions = []
    for i in range(60):  # 2 s: ZR held in frames 0-9 and 30-49, the stick pushed
        held = (i < 10) or (30 <= i < 50)
        actions.append(
            {
                "buttons": ["zr"] if held else [],
                "left_stick": [2048, 4000] if i < 15 else [2048, 2048],
                "right_stick": [2048, 2048],
                "gyro": [0, 0, 1000],
            }
        )
    lines = play.press_summary(actions, fps=30)
    assert lines[0].startswith("zr") and "50.0%" in lines[0]
    assert "60.0 presses a minute" in lines[0]  # 2 presses in 2 s
    assert "pushed 25.0%" in lines[1] and "yaw 70 deg/s" in lines[1]
    assert play.press_summary([]) == []


def test_press_counts():
    buttons = np.zeros((10, 22), bool)
    buttons[2:5, 0] = True  # one press held 3 frames
    buttons[7, 0] = True  # a second press, in a frame that does not count
    buttons[:, 1] = True  # held throughout: one press, at frame 0
    mask = np.ones(10, bool)
    mask[7] = False
    presses, held = press_counts(buttons, mask)
    assert (presses[0], held[0]) == (1, 3)
    assert (presses[1], held[1]) == (1, 9)
    assert not presses[2:].any() and not held[2:].any()


def test_json_lines_for_the_studio():
    """``--json``: a label per frame, for the frame ``lead`` after the one
    seen, with what would be sent and when."""
    model = tiny_policy()
    lead = model.config.lead
    frames = [
        (frame, time.monotonic(), 10 + 2 * i)
        for i, frame in enumerate(random_frames(1, 4)[0])
    ]
    events, log = io.StringIO(), io.StringIO()
    result = play.run(model, frames, events=events, log=log, paced=True)
    rows = [json.loads(line) for line in events.getvalue().splitlines()]
    assert len(rows) == len(result["actions"]) == 4
    for (_, _, index), row in zip(frames, rows):
        assert row["event"] == "action" and row["valid"] is True
        assert row["seen"] == index and row["frame"] == index + lead
        assert set(row["send"]) <= REPLAY_KEYS
        assert len(row["left_stick"]) == 2 and len(row["gyro_deg"]) == 3
        assert "camera_turn" in row and isinstance(row["button_probs"], dict)
        # Unix times, the studio's clock
        assert abs(row["ready_ms"] / 1000 - time.time()) < 60
        assert row["arrived_ms"] <= row["ready_ms"] and row["model_ms"] >= 0
        # The loop's moments on the monotonic clock, the studio's too
        assert row["taken_ns"] <= row["placed_ns"] <= row["ready_ns"]
        assert abs(row["ready_ns"] - time.monotonic_ns()) < 60e9
    assert len(result["age_ms"]) == 4


def test_video_frames_paced_as_if_live(counting_video, monkeypatch):
    path, _ = counting_video
    # The tiny test video stands for a 640 x 360 one
    monkeypatch.setattr(play, "HEIGHT", 64)
    monkeypatch.setattr(play, "WIDTH", 96)
    fast = play.VideoFrames(path, 0.0, 1.0, realtime=False)
    frames = list(fast)
    assert [i for _, _, i in frames] == list(range(30)) and fast.skipped == 0
    # In order: frame i is a little brighter than frame i - 1
    levels = [f.float().mean().item() for f, _, _ in frames]
    assert levels == sorted(levels) and levels[-1] > levels[0]
    paced = play.VideoFrames(path, 0.0, 1.0, realtime=True)
    seen, began = [], time.monotonic()
    for frame, due, index in paced:
        seen.append(index)
        if index == 5:  # a slow step: the frames due meanwhile are skipped
            time.sleep(0.2)
    assert time.monotonic() - began > 0.9  # paced at 30 fps
    assert paced.read == 30 and len(seen) + paced.skipped == 30
    assert 4 <= paced.skipped <= 8 and seen == sorted(seen) and seen[-1] == 29


def test_latest_frame_reads_whole_frames():
    """ffmpeg's frames arrive through an unbuffered pipe in pieces."""
    size = play.HEIGHT * play.WIDTH * 3
    writer = (
        "import sys\n"
        f"data = bytes(range(256)) * ({3 * size} // 256)\n"
        "for i in range(0, len(data), 10000):\n"
        "    sys.stdout.buffer.write(data[i:i + 10000]); sys.stdout.buffer.flush()\n"
    )
    process = subprocess.Popen(
        [sys.executable, "-c", writer], stdout=subprocess.PIPE, bufsize=0
    )
    frames = play.LatestFrame(process)
    seen = list(frames)
    process.wait()
    assert frames.read == 3 and len(seen) + frames.skipped == 3
    frame, _, index = seen[-1]
    assert frame.shape == (3, play.HEIGHT, play.WIDTH) and frame.dtype == torch.uint8
    # Numbered in the stream, skipped frames included
    assert index == 2 and [i for _, _, i in seen] == sorted({i for _, _, i in seen})


def shared_frames(slots: int, frames: dict[int, int], width=64, height=36) -> int:
    """A memfd laid out as the studio's shared frames, frame ``n`` (YUYV of
    ``width`` x ``height``, every byte ``n``) in slot ``n % slots`` for each
    ``n`` of ``frames``, whose value is the number the slot's header
    gives."""
    size = width * height * 2
    stride = -(-size // 4096) * 4096
    fd = os.memfd_create("frames")
    os.ftruncate(fd, 4096 + slots * stride)
    header = play.SHARED_HEADER.pack(
        play.SHARED_MAGIC, 2, slots, play.YUYV, 0, stride, 4096
    )
    os.pwrite(fd, header, 0)
    for number, recorded in frames.items():
        slot = number % slots
        os.pwrite(fd, bytes([number]) * size, 4096 + slot * stride)
        os.pwrite(fd, struct.pack("<Q", recorded), play.SLOT_SEQ_AT + 8 * slot)
    return fd


def notice(number: int, slot: int, published: int, width=64, height=36) -> bytes:
    return play.NOTICE.pack(number, slot, 10, published, width, height)


def test_shared_frames_take_the_newest():
    """The studio's frames in shared memory: of the notices that came while
    the model was busy, the newest; a slot overwritten meanwhile is
    skipped."""
    fd = shared_frames(4, {n: n for n in range(3, 7)})
    notices_out, notices_in = os.pipe()
    for number in range(3, 7):
        os.write(notices_in, notice(number, number % 4, 20 + number))
    frames = play.SharedFrames(fd, notices_out)
    frame, arrived, index = next(iter(frames))
    assert index == 6 and frames.read == 4 and frames.skipped == 3
    assert frame.shape == (36, 128) and frame.dtype == torch.uint8
    assert int(frame[0, 0]) == int(frame[-1, -1]) == 6
    assert arrived == pytest.approx(26e-9)  # published, on the monotonic clock
    rgb = frames.place(frame)
    assert rgb.shape == (3, play.HEIGHT, play.WIDTH) and rgb.dtype == torch.uint8
    # Frame 7's slot already holds frame 11: skipped, and the notices end
    os.pwrite(fd, struct.pack("<Q", 11), play.SLOT_SEQ_AT + 8 * 3)
    os.write(notices_in, notice(7, 3, 40))
    os.close(notices_in)
    assert list(frames) == [] and frames.read == 5 and frames.skipped == 4
    assert frames.take(6, 2, 64, 36) is not None and frames.take(5, 2, 64, 36) is None
    # A frame larger than a slot is never read
    assert frames.take(6, 2, 1920, 1080) is None
    frames.close()
    os.close(fd)
    os.close(notices_out)


def test_shared_frames_refuse_another_layout():
    fd = shared_frames(2, {})
    os.pwrite(fd, struct.pack("<I", 1), 8)  # version 1: RGB frames of one size
    with pytest.raises(ValueError, match="YUYV frames of version 2"):
        play.SharedFrames(fd, 0)
    os.close(fd)


def yuyv(width: int, height: int, y, u, v) -> torch.Tensor:
    """A YUYV frame whose planes are ``y`` (``[H, W]``), ``u`` and ``v``
    (``[H, W / 2]``), numbers or tensors."""
    planes = [
        torch.as_tensor(p, dtype=torch.uint8).expand(height, w)
        for p, w in ((y, width), (u, width // 2), (v, width // 2))
    ]
    frame = torch.empty(height, width // 2, 4, dtype=torch.uint8)
    frame[..., 0], frame[..., 2] = planes[0][:, 0::2], planes[0][:, 1::2]
    frame[..., 1], frame[..., 3] = planes[1], planes[2]
    return frame.view(height, width * 2)


def test_yuyv_to_rgb_as_training_saw_frames():
    """BT.601 limited range, chroma to 4:2:0, scaled to the policy's size."""
    for (y, u, v), rgb in [
        ((126, 128, 128), (128, 128, 128)),  # grey
        ((81, 90, 240), (255, 0, 0)),  # red
        ((145, 54, 34), (0, 255, 0)),  # green
        ((41, 240, 110), (0, 0, 255)),  # blue
        ((16, 128, 128), (0, 0, 0)),
        ((235, 128, 128), (255, 255, 255)),
    ]:
        out = play.yuyv_to_rgb(yuyv(1280, 720, y, u, v))
        assert out.shape == (3, play.HEIGHT, play.WIDTH) and out.dtype == torch.uint8
        got = out.int().flatten(1)
        assert (got.min(1).values == got.max(1).values).all()  # flat stays flat
        assert (got[:, 0] - torch.tensor(rgb)).abs().max() <= 2, (y, u, v, got[:, 0])
    # Chroma rows alternating around grey average to grey (4:2:0)
    rows = torch.tensor([100, 156]).repeat(360)[:, None]
    grey = play.yuyv_to_rgb(yuyv(1280, 720, 126, rows, rows))
    assert (grey.int() - 128).abs().max() <= 1
    # A ramp down the rows stays a ramp, scaled 3:1 from 1080p
    ramp = torch.linspace(16, 235, 1080).round()[:, None]
    out = play.yuyv_to_rgb(yuyv(1920, 1080, ramp, 128, 128))[0, :, 320].int()
    assert (out.diff() >= 0).all() and out[0] <= 2 and out[-1] >= 253


def test_copycat_scores_tell_a_copy_from_foresight():
    """Carrying on the frame seen's action scores 0 on the targets' changes
    and 0 anticipation; knowing the target scores 1 on both."""
    rng = np.random.default_rng(0)
    n = 400
    now = {
        "buttons": rng.random((n, len(BUTTON_NAMES))) < 0.3,
        "sticks": rng.normal(STICK_CENTER, 500, (n, 4)).astype(np.float32),
        "gyro": rng.normal(0, 1, (n, 3)).astype(np.float32),
    }
    # Targets: mostly the same action, some changed
    flip = rng.random((n, len(BUTTON_NAMES))) < 0.2
    truth = {
        "buttons": now["buttons"] ^ flip,
        "sticks": now["sticks"] + rng.normal(0, 300, (n, 4)).astype(np.float32),
        "gyro": now["gyro"] + rng.normal(0, 0.5, (n, 3)).astype(np.float32),
        "turn_coef": np.tile(np.array([1.0, 0.002, 1.0], np.float32), (n, 1)),
    }
    mask = np.ones(n, bool)
    copy = copycat_scores(truth, now, dict(now), mask)
    assert copy["keyframe_button_acc"] == 0.0
    assert all(abs(v) < 1e-6 for k, v in copy.items() if k.startswith("anticipation"))
    oracle = {k: truth[k] for k in ("buttons", "sticks", "gyro")}
    seen = copycat_scores(truth, now, oracle, mask)
    assert seen["keyframe_button_acc"] == 1.0
    assert all(v > 0.99 for k, v in seen.items() if k.startswith("anticipation"))


def test_grid_cells_fold_into_tokens_and_blank_exactly(tmp_path):
    # A policy that reads the IDM's grid cells starts as one that does not
    # (cell_proj starts at zero); blanking cells takes their share out of a
    # token exactly as the IDM's projection would have left it out
    from agentzero.policy.model import HUD_CELLS, hud_cell_dims

    torch.manual_seed(0)
    cells = 15 * 4
    config = PolicyConfig(d_model=16, layers=1, heads=2, context=8, cells=cells)
    model = Policy(config, pretrained=False).eval()
    project = torch.nn.Linear(cells, 16)
    model.cell_project.copy_(project.weight.detach())
    x = torch.randn(2, 5, cells)
    tokens = project(x).detach()
    folded = model.fold_cells(tokens, x)
    torch.testing.assert_close(folded, tokens)
    blank = torch.zeros(2, cells, dtype=torch.bool)
    blank[0, :10] = True
    gone = model.fold_cells(tokens, x, blank).detach()
    kept = x.clone()
    kept[0, :, :10] = 0
    torch.testing.assert_close(gone, project(kept).detach(), atol=1e-5, rtol=1e-5)
    # The HUD's cells, channel-major as the IDM flattens its 3 x 5 grid
    dims = hud_cell_dims("top", channels=4)
    assert len(dims) == 4 * len(HUD_CELLS["top"]) and {int(d) % 15 for d in dims} == {
        0,
        1,
        4,
    }


def test_cells_reach_the_windows_shifted_as_the_tokens(tmp_path):
    # Frame t's token holds frame t - 2's vector: its cells are frame t - 2's;
    # a pack's cells read back within an int8 step
    from agentzero.policy.stream import ensure_cells
    from agentzero.policy.tokens import CELL_SHIFT, load_cells

    rng = np.random.default_rng(1)
    frames, width = 40, 12
    (tmp_path / "a").mkdir()
    np.savez(
        tmp_path / "a/job-00.npz",
        tokens=rng.normal(size=(frames, 8)).astype(np.float16),
        valid=np.arange(frames) >= HISTORY,
        in_wave=np.ones(frames, bool),
        button_probs=rng.random((frames, 22)).astype(np.float16),
        sticks=rng.random((frames, 4)).astype(np.float32),
        gyro=rng.normal(size=(frames, 3)).astype(np.float32),
    )
    raw = rng.normal(size=(frames, width)).astype(np.float16)
    (tmp_path / "cells/a").mkdir(parents=True)
    np.savez(
        tmp_path / "cells/a/job-00.npz",
        cells=raw,
        first=np.array(3),
        stop=np.array(frames - 2),
    )
    shifted = load_cells(tmp_path / "cells", "a/job-00", frames)
    np.testing.assert_array_equal(shifted[10], raw[10 - CELL_SHIFT])
    assert not shifted[: 3 + CELL_SHIFT].any()
    pack(tmp_path, ["a/job-00"], np.ones(22, np.float32), tmp_path / "pack")
    ensure_cells(tmp_path / "pack", tmp_path / "cells")
    coef = np.array([7.7, -0.01, -4.9], np.float32)
    length, lead = 8, 4
    stream = StreamWindows(
        tmp_path / "pack", None, length, lead, coef, min_context=3, cells=True
    )
    batch = to_float(stream[[0, 5]])
    tracks = corpus_tracks(
        tmp_path, coef, np.zeros(3, np.float32), cells=tmp_path / "cells"
    )
    windows = TokenWindows(tracks, length, lead, stride=1, min_context=3)
    step = np.abs(shifted[HISTORY:]).max(0).astype(np.float32) / 127
    for i, n in enumerate([0, 5]):
        error = (batch["cells"][i] - windows[n]["cells"].float()).abs().numpy()
        assert (error <= step / 2 + 1e-3).all()


@torch.no_grad()
def test_a_cells_policy_streams_as_its_whole_window():
    # The grid cells fold into the tokens on the frames path too, live (one
    # frame at a time, the frames before as history) as over the window
    torch.manual_seed(0)
    model = Policy(replace(TINY, cells=15 * 64), pretrained=False).eval()
    torch.nn.init.normal_(model.cell_proj.weight, std=0.05)
    frames = random_frames(1, 10, seed=2)
    stream = Stream(model)
    steps = [stream.step(frame) for frame in frames[0]]
    whole = model(frames[:, :8])
    for i in range(8):
        for key in whole:
            torch.testing.assert_close(
                steps[i][key][:, 0], whole[key][:, i], atol=1e-4, rtol=1e-4
            )
    plain = Policy(TINY, pretrained=False).eval()
    plain.load_state_dict(model.state_dict(), strict=False)
    a, b = plain(frames[:, :8]), model(frames[:, :8])
    assert not torch.allclose(a["buttons"], b["buttons"])  # the cells change it
