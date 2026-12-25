"""The event policy's pieces on synthetic data: no GPU, no dataset."""

import subprocess
import sys
from dataclasses import replace

import numpy as np
import pytest
import torch

from agentzero.data.controller import BUTTON_NAMES
from agentzero.idm.actions import STICK_REST_BINS, stick_rest, targets
from agentzero.policy.actions import STICK_MIN_HOLD, ButtonSampler
from agentzero.policy.event_eval import edges, event_f1, rhythm
from agentzero.policy.events import (
    ACTION_FEATURES,
    HAZARDS,
    PUSH_CLASSES,
    ZR,
    EventConfig,
    EventDecoder,
    EventStream,
    action_features,
    build_event_policy,
    drop_short,
    event_arrays,
    event_loss,
    hazard_targets,
    latch,
    merge_gaps,
    move_state,
    since_change,
    state_probability,
)
from agentzero.policy.objects import (
    COLS,
    ROWS,
    SLOT_FEATURES,
    frame_slots,
    group_kind,
    group_table,
)

TINY = EventConfig(
    context=8,
    d_model=32,
    layers=1,
    heads=2,
    height=64,
    width=96,
    rope=True,
    state=6,
    groups=3,
    slots=4,
    signals=1,
    signal_names=["hit_2s"],
)
"""An event policy small enough for the CPU."""


def test_latch_and_cleaning():
    p = np.array([0.1, 0.8, 0.5, 0.4, 0.2, 0.5, 0.9, 0.31, 0.29])
    assert latch(p, 0.7, 0.3).tolist() == [0, 1, 1, 1, 0, 0, 1, 1, 0]
    x = np.array([1, 1, 0, 1, 0, 0, 0, 1, 0, 1], bool)
    assert merge_gaps(x, 1).tolist() == [1, 1, 1, 1, 0, 0, 0, 1, 1, 1]
    assert drop_short(x, 1).tolist() == [1, 1, 0, 0, 0, 0, 0, 0, 0, 0]
    assert since_change(x).tolist() == [1, 2, 1, 1, 1, 2, 3, 1, 1, 1]


def test_move_state_merges_swings_and_drops_flicks():
    rest = stick_rest()
    sticks = np.tile(np.r_[rest, 2100, 2100], (30, 1)).astype(np.float32)
    sticks[5:12, 0] += 1500  # a push
    sticks[14:20, 0] -= 1500  # swung through the middle (2 frames)
    sticks[25, 1] += 1500  # a flick of one frame
    moving = move_state(sticks)
    assert moving[5:20].all() and not moving[:5].any()
    assert not moving[20:].any()


def test_event_arrays_from_probabilities_and_buttons():
    buttons = np.zeros((20, len(BUTTON_NAMES)), np.float32)
    buttons[3:10, ZR] = 0.9
    buttons[6, ZR] = 0.5  # in the latch's middle: still held
    sticks = np.tile(np.r_[stick_rest(), 2100, 2100], (20, 1)).astype(np.float32)
    events = event_arrays(buttons, sticks)
    assert events.zr[3:10].all() and events.zr.sum() == 7
    assert event_arrays(buttons > 0.5, sticks).zr.sum() == 6
    assert events.actions.shape == (20, len(ACTION_FEATURES))
    assert (events.push == -1).all()


def test_hazard_targets_count_only_the_frames_of_each_state():
    zr = torch.tensor([[0, 0, 1, 1, 0]], dtype=torch.bool)
    move = torch.tensor([[1, 1, 1, 0, 0]], dtype=torch.bool)
    count = torch.ones(1, 5, dtype=torch.bool)
    target, weight = hazard_targets({"zr": zr, "move": move, "count": count})
    assert target.shape == (1, 4, len(HAZARDS))
    # zr_on at targets whose frame before rests: targets 0 (no) and 1 (press)
    assert weight[0, :, 0].tolist() == [1, 1, 0, 0]
    assert target[0, :, 0].tolist()[:2] == [0, 1]
    # zr_off where held before: targets 2 (stays) and 3 (let go)
    assert weight[0, :, 1].tolist() == [0, 0, 1, 1]
    assert target[0, 2:, 1].tolist() == [0, 1]
    # move_off where moving before: targets 0, 1 and 2 (it stops at 2)
    assert weight[0, :, 3].tolist() == [1, 1, 1, 0]
    assert target[0, :3, 3].tolist() == [0, 0, 1]


def test_state_probability_gives_the_samplers_the_hazards():
    rng = np.random.default_rng(0)
    sampler = ButtonSampler(
        np.full(2, 0.5), np.ones(2), np.ones(2), min_hold=1, rng=rng
    )
    on, off = np.array([0.05, 0.05]), np.array([0.2, 0.2])
    starts = stops = held = released = 0
    for _ in range(40000):
        before = sampler.pressed.copy()
        now = sampler.step(state_probability(on, off, sampler.pressed))
        starts += (~before & now).sum()
        released += (~before).sum()
        stops += (before & ~now).sum()
        held += before.sum()
    assert abs(starts / released - 0.05) < 0.005
    assert abs(stops / held - 0.2) < 0.01


def test_decoder_draws_moves_from_the_hazards():
    decoder = EventDecoder(3, seed=0)
    direction = np.zeros((3, PUSH_CLASSES))
    direction[:, 16] = 1.0  # a full push to the right
    hazards = np.array([[1.0, 0.0, 1.0, 0.0]] * 3)
    zr, stick = decoder.step(hazards, direction)
    assert zr.all() and decoder.moving.all()
    for _ in range(10):
        zr, stick = decoder.step(hazards, direction)
    assert (stick[:, 0] > stick_rest()[0] + 1000).all()
    features = decoder.features()
    assert features[:, 0].all() and features[:, 1].all()
    assert (features[:, 2] > 0.99).all()  # to the right
    stop = np.array([[0.0, 1.0, 0.0, 1.0]] * 3)
    for _ in range(STICK_MIN_HOLD + 1):
        zr, stick = decoder.step(stop, direction)
    assert not zr.any() and not decoder.moving.any()
    np.testing.assert_allclose(stick, np.tile(stick_rest(), (3, 1)), atol=1)


def test_slots_from_a_class_map():
    names = ["Chum", "terrain", "golden egg"]
    table = group_table(3, [{"name": n, "clusters": [i]} for i, n in enumerate(names)])
    assert [group_kind(n) for n in names] == ["lesser", "stuff", "egg"]
    spawn = "some special terrain where geyser and mudmouth can spawn"
    assert [group_kind(n) for n in (spawn, "Mudmouth", "geyser")] == [
        "stuff",
        "threat",
        "thing",
    ]
    group_map = np.zeros((ROWS, COLS), np.uint8)
    conf = np.full((ROWS, COLS), 255, np.uint8)
    group_map[8:10, 15:17] = 1  # a Chum at the crosshair
    group_map[14:16, 2:4] = 1  # another, far
    group_map[12:18, 20:30] = 2  # terrain: stuff
    group_map[0:2, 0:2] = 3  # an egg under the HUD: ignored
    slot_group, slot_box, shares = frame_slots(group_map, conf, table.things(), 3, 4)
    assert slot_group.tolist() == [0, 0, -1, -1]
    assert slot_box.shape == (4, len(SLOT_FEATURES))
    assert abs(slot_box[0, 0]) < 0.05 and abs(slot_box[0, 1]) < 0.12
    assert slot_box[0, 3] < slot_box[1, 3]
    assert shares[1] > shares[0] > 0 and shares[2] == 0


def test_group_table_merges_clusters():
    groups = [{"name": "Chum", "clusters": [0, 2]}, {"name": "basket", "clusters": [3]}]
    table = group_table(4, groups)
    assert table.matrix.shape == (5, 3)
    assert table.matrix[1:, 1].tolist() == [1, 0, 1, 0]
    assert table.matrix[2, 0] == 1  # cluster 1 in no group: none


def tiny(seed: int = 0):
    torch.manual_seed(seed)
    return build_event_policy(TINY).eval()


def tiny_inputs(b: int, t: int, seed: int = 0) -> tuple[torch.Tensor, dict]:
    g = torch.Generator().manual_seed(seed)
    tokens = torch.randn(b, t, TINY.d_model, generator=g)
    groups = torch.randint(-1, TINY.groups, (b, t, TINY.slots), generator=g)
    inputs = {
        "state": torch.randn(b, t, TINY.state, generator=g),
        "slot_group": groups,
        "slot_box": torch.rand(b, t, TINY.slots, len(SLOT_FEATURES), generator=g),
        "shares": torch.rand(b, t, TINY.groups, generator=g),
        "signals": torch.rand(b, t, TINY.signals, generator=g),
        "actions": torch.rand(b, t, len(ACTION_FEATURES), generator=g),
    }
    return tokens, inputs


def test_event_policy_starts_blind_to_its_new_inputs():
    model = tiny()
    tokens, inputs = tiny_inputs(2, 6)
    other = {k: torch.zeros_like(v) for k, v in inputs.items()}
    other["slot_group"] = torch.full_like(inputs["slot_group"], -1)
    a = model.forward_events(tokens, inputs)
    b = model.forward_events(tokens, other)
    assert a["hazards"].shape == (2, 6, len(HAZARDS))
    assert a["direction"].shape == (2, 6, PUSH_CLASSES)
    torch.testing.assert_close(a["hazards"], b["hazards"])


def test_event_stream_is_the_whole_window():
    model = tiny()
    with torch.no_grad():  # inputs that matter: the projections off zero
        for layer in (model.state_proj[1], model.slot_out, model.action_proj):
            layer.weight.normal_(0, 0.1)
    tokens, inputs = tiny_inputs(2, 7, seed=1)
    with torch.no_grad():
        whole = model.forward_events(tokens, inputs)
    stream = EventStream(model, 2)
    for i in range(7):
        step = stream.step(tokens[:, i], {k: v[:, i] for k, v in inputs.items()})
        for key in ("hazards", "direction", "buttons"):
            torch.testing.assert_close(
                step[key], whole[key][:, i], atol=1e-4, rtol=1e-4
            )
    # The slots' order does not matter
    flipped = dict(inputs)
    flipped["slot_group"] = inputs["slot_group"].flip(-1)
    flipped["slot_box"] = inputs["slot_box"].flip(-2)
    with torch.no_grad():
        again = model.forward_events(tokens, flipped)
    torch.testing.assert_close(again["hazards"], whole["hazards"], atol=1e-5, rtol=1e-5)


def test_event_loss_counts_the_hazards_of_each_state():
    model = build_event_policy(replace(TINY))
    tokens, inputs = tiny_inputs(2, 5)
    t = 5
    zr = torch.zeros(2, t + 1, dtype=torch.bool)
    zr[:, 3:] = True
    batch = inputs | {
        "mask": torch.ones(2, t, dtype=torch.bool),
        "count": torch.ones(2, t + 1, dtype=torch.bool),
        "zr": zr,
        "move": torch.ones(2, t + 1, dtype=torch.bool),
        "push": torch.full((2, t), 16),
        "start": torch.zeros(2, t, dtype=torch.bool),
        "buttons": torch.zeros(2, t, len(BUTTON_NAMES)),
        "sticks": torch.full((2, t, 4), 2100.0),
        "gyro": torch.zeros(2, t, 3),
        "turn_coef": torch.tensor([[7.7, -0.01, -4.9]] * 2),
    }
    outputs = model.forward_events(tokens, inputs)
    losses = event_loss(outputs, targets(batch), batch, None, torch.full((4,), 0.1))
    for name in (*HAZARDS, "hazards", "direction", "buttons", "total"):
        assert torch.isfinite(losses[name]), name
    losses["total"].backward()
    assert model.hazard_head.weight.grad.abs().sum() > 0
    assert model.action_proj.weight.grad.abs().sum() > 0


def test_action_features_follow_the_states():
    rest = stick_rest()
    sticks = np.tile(np.r_[rest, 2100, 2100], (6, 1)).astype(np.float32)
    sticks[2:, 1] += 1200  # pushed one way from frame 2
    zr = np.array([0, 0, 1, 1, 1, 0], bool)
    move = np.array([0, 0, 1, 1, 1, 1], bool)
    f = action_features(zr, move, sticks)
    assert f[:2, 2:5].sum() == 0 and f[3, 3] > 0.99 and f[3, 4] > 0.6
    assert f[4, 5] > f[3, 5] > f[2, 5]  # ZR's time held grows
    assert f[5, 5] == f[2, 5]  # released: its time starts again


def test_event_scores_on_toy_states():
    truth = np.array([0, 0, 1, 1, 1, 0, 0, 1, 1, 0], bool)
    guess = np.array([0, 0, 1, 1, 0, 0, 0, 0, 1, 1], bool)
    segs = [(0, 10)]
    on_t, off_t = edges(truth, segs)
    on_g, _ = edges(guess, segs)
    assert on_t.sum() == 2 and off_t.sum() == 2
    assert event_f1(on_g, on_t, 1) == 1.0
    assert event_f1(on_g, on_t, 0) == 0.5
    r = rhythm(truth, segs)
    assert abs(r["held"] - 0.5) < 1e-9 and r["mean_hold"] == 2.5
    assert STICK_REST_BINS == (5, 4)


def test_play_runs_an_event_policy_on_frames():
    import io
    import time

    from agentzero.policy import play
    from agentzero.policy.future import stream_for

    torch.manual_seed(0)
    config = replace(TINY, state=0, groups=0, slots=0, signals=0)  # no encoder
    model = build_event_policy(config).eval()
    with torch.no_grad():  # always start: ZR and a push to the right
        model.hazard_head.weight.zero_()
        model.hazard_head.bias.copy_(torch.tensor([9.0, -9.0, 9.0, -9.0]))
        model.direction_head.weight.zero_()
        model.direction_head.bias.zero_()
        model.direction_head.bias[16] = 9.0
    model.hazard_scales = None
    g = torch.Generator().manual_seed(0)
    frames = torch.randint(0, 256, (40, 3, 64, 96), generator=g, dtype=torch.uint8)
    out = play.run(
        model,
        iter([(f, time.monotonic(), i) for i, f in enumerate(frames)]),
        log=io.StringIO(),
        seed=0,
    )
    actions = out["actions"]
    assert "zr" in actions[0]["buttons"] and all("zr" in a["buttons"] for a in actions)
    assert actions[-1]["left_stick"][0] > stick_rest()[0] + 1000
    # The live stream is the event stream over the per-frame parts' tokens
    live, stream = stream_for(model), EventStream(model)
    features = np.zeros(len(ACTION_FEATURES), np.float32)
    for i in range(6):
        a = live.step(frames[i], features)
        clip = frames[max(0, i - 5) : i + 1][None]
        token = model.tokens(clip, min(i, 5))[:, 0]
        b = stream.step(token, {"actions": torch.from_numpy(features)[None]})
        torch.testing.assert_close(a["hazards"][:, 0], b["hazards"])


def test_encoder_reads_a_live_stream_as_a_stored_entry(tmp_path):
    from agentzero.policy.objects import Encoder
    from agentzero.state.model import StateConfig, StateEncoder, save_checkpoint

    torch.manual_seed(0)
    config = StateConfig(layers=1, heads=2, context=4, classes=3)
    save_checkpoint(tmp_path / "enc.pt", StateEncoder(config, pretrained=False), 1)
    groups = [{"name": n, "clusters": [i]} for i, n in enumerate(("Chum", "egg", "x"))]
    encoder = Encoder(tmp_path / "enc.pt", groups, torch.device("cpu"))
    g = torch.Generator().manual_seed(1)
    frames = torch.randint(0, 256, (7, 3, 252, 448), generator=g, dtype=torch.uint8)
    stored = encoder.entry([frames[:3], frames[3:]])
    assert stored["state"].shape == (7, 384) and stored["group_map"].shape == (
        7,
        18,
        32,
    )
    live = [encoder.live(f) for f in frames]
    np.testing.assert_allclose(
        np.stack([x["state"][0].numpy() for x in live]),
        stored["state"].astype(np.float32),
        atol=0.05,
        rtol=0.05,
    )
    # The damage indicator's head, read beside the state
    assert encoder.signals == ["hit_2s"] and stored["signals"].shape == (7, 1)
    np.testing.assert_allclose(
        np.stack([x["signals"][0].numpy() for x in live]),
        stored["signals"].astype(np.float32),
        atol=0.02,
    )
    assert Encoder(tmp_path / "enc.pt", groups, torch.device("cpu"), ()).signals == []


def test_button_odds_fit_the_truths_rates():
    from agentzero.policy.actions import sample_odds
    from agentzero.policy.event_eval import button_rates, draw_buttons, fit_button_odds

    rng = np.random.default_rng(0)
    probs = rng.uniform(0.0, 0.7, (4, 3000, len(BUTTON_NAMES))).astype(np.float16)
    thresholds = np.full(len(BUTTON_NAMES), 0.5)
    press, release = sample_odds()
    # The truth: the same probabilities drawn with B pressed 3 times as
    # readily and let go half as readily
    b = BUTTON_NAMES.index("b")
    want_press, want_release = press.copy(), release.copy()
    want_press[b] *= 3
    want_release[b] /= 2
    truth = draw_buttons(probs, thresholds, want_press, want_release, seed=99)
    mask = np.ones(probs.shape[:2], bool)
    fitted = fit_button_odds(probs, truth, mask, thresholds)
    got = button_rates(draw_buttons(probs, thresholds, *fitted, seed=7), mask)
    true = button_rates(truth, mask)
    assert abs(got["per_min"][b] / true["per_min"][b] - 1) < 0.15
    assert abs(got["hold"][b] / true["hold"][b] - 1) < 0.15
    assert fitted[0][ZR] == press[ZR]  # drawn from its hazards instead


def test_fitted_draws_ride_in_the_checkpoint(tmp_path):
    from agentzero.policy.events import (
        load_event_policy,
        save_calibration,
        to_config_dict,
    )
    from agentzero.policy.model import button_sampler

    path = tmp_path / "best.pt"
    torch.save({"config": to_config_dict(TINY), "model": tiny().state_dict()}, path)
    assert load_event_policy(path).button_odds is None
    press = np.linspace(0.01, 0.2, len(BUTTON_NAMES))
    release = np.linspace(0.05, 0.5, len(BUTTON_NAMES))
    scales = dict.fromkeys(HAZARDS, 1.5)
    save_calibration(path, scales, (press, release), "azu_val")
    model = load_event_policy(path)
    assert model.hazard_scales == scales
    sampler = button_sampler(model)
    np.testing.assert_allclose(np.exp(sampler.press), press)
    np.testing.assert_allclose(np.exp(sampler.release), release)
    assert not list(tmp_path.glob("*.part"))


def toy_event_data(frames: int = 40):
    """An :class:`~agentzero.policy.event_train.EventData` of one track on
    the CPU: ZR pressed on frames 10-19, two slots of a lesser Salmonid's
    group at a fixed distance, the track counted from frame 0."""
    from agentzero.policy.event_train import EventData, Track
    from agentzero.policy.objects import EVERY

    buttons = np.zeros((frames, len(BUTTON_NAMES)), bool)
    buttons[10:20, ZR] = True
    sticks = np.tile(np.r_[stick_rest(), 2100.0, 2100.0], (frames, 1)).astype(
        np.float32
    )
    store = (frames + EVERY - 1) // EVERY
    slot_box = np.zeros((store, 2, len(SLOT_FEATURES)), np.float16)
    slot_box[..., 3] = 0.2  # the distance to the crosshair
    track = Track(
        name="toy",
        tokens=np.zeros((frames, 8), np.float16),
        count=np.ones(frames, bool),
        buttons=buttons,
        sticks=sticks,
        gyro=np.zeros((frames, 3), np.float32),
        turn_coef=np.zeros(3, np.float32),
        ranges=[(0, frames)],
        events=event_arrays(buttons, sticks),
        features={
            "state": np.zeros((store, 4), np.float16),
            "slot_group": np.zeros((store, 2), np.int8),
            "slot_box": slot_box,
            "shares": np.zeros((store, 1), np.float16),
        },
        raw_zr=buttons[:, ZR].copy(),
    )
    return EventData([track], torch.device("cpu"))


def test_each_lead_reads_the_truth_at_its_own_targets():
    from agentzero.policy.event_eval import lead_view

    data = toy_event_data()
    for lead in (0, 2, 4, 8):
        at = lead_view(data, lead, seeds=2, kinds=["lesser"])
        first = int(at.single.first[0])
        assert first == (1 if lead == 0 else 0)  # every target has its frame before
        u = first + np.arange(at.single.steps[0]) + lead
        assert at.truth["zr"][0].tolist() == ((u >= 10) & (u < 20)).tolist()
        assert at.truth["zr_before"][0].tolist() == ((u >= 11) & (u < 21)).tolist()
        assert at.truth_seeded["zr"].shape[0] == 2
        assert at.conditions["salmonid_near"].all()


def test_compare_pairs_blocks_and_reads_ratios():
    from agentzero.policy import event_compare as ec

    rng = np.random.default_rng(0)
    b, t = 2, 3000
    truth = rng.random((b, t)) < 0.3
    mask = np.ones((b, t), bool)
    frames = {
        "truth_mask": mask,
        "truth_zr": truth,
        "truth_zr_before": np.roll(truth, 1, 1),
        "truth_moving": truth,
        "truth_moving_before": np.roll(truth, 1, 1),
        "teacher": np.repeat(truth[..., None], 4, -1).astype(np.float16),
        "free_zr": np.repeat(truth, 3, 0),
        "free_moving": np.repeat(truth, 3, 0),
        "cond_salmonid_near": np.ones((b, t), bool),
        "cond_no_salmonid": np.ones((b, t), bool),
    }
    row = {"lead": 4}
    runs = {"ref": ec.Run("ref", row, frames), "same": ec.Run("same", row, frames)}
    aucs, diffs = ec.teacher_table(runs, "ref", rng)
    assert aucs[("same", "zr_on")] == aucs[("ref", "zr_on")]
    assert diffs[("same", "zr_on")] == (0.0, 0.0, 0.0)
    zr, _ = runs["same"].draws()
    assert zr.shape == (3, b, t) and (zr == truth).all()
    counts = ec.start_f1s(runs, rng)
    assert ec.f1(counts[("same", "zr", "start")].sum(0)) == 1.0
    ratios = ec.shot_ratio(runs, rng)
    assert abs(ratios["truth"][0] - 1.0) < 1e-9  # both conditions are every frame


def test_state_adversary_reads_the_state_back_through_a_reversed_gradient():
    from agentzero.policy.events import ADVERSARY_TARGETS, ReverseGrad, adversary_loss

    x = torch.ones(3, requires_grad=True)
    ReverseGrad.apply(x, 0.5).sum().backward()
    assert x.grad.tolist() == [-0.5, -0.5, -0.5]
    torch.manual_seed(0)
    model = build_event_policy(replace(TINY, state_adversary=True))
    assert model.state_adversary_head.out_features == len(ADVERSARY_TARGETS)
    tokens, inputs = tiny_inputs(2, 8)
    states = model.event_states(tokens, inputs)
    batch = {
        "actions": inputs["actions"],
        "mask": torch.ones(2, 8, dtype=torch.bool),
        "count": torch.ones(2, 9, dtype=torch.bool),
    }
    loss, logits = adversary_loss(model, states, batch, 0.3)
    assert logits.shape == (2, 8, len(ADVERSARY_TARGETS)) and torch.isfinite(loss)
    loss.backward()
    assert model.state_adversary_head.weight.grad.abs().sum() > 0
    assert build_event_policy(TINY).state_adversary_head is None  # ev1's own


def test_checkpoint_unpickler_reads_windows_paths():
    """A checkpoint from the win11 runner holds WindowsPath objects, which
    pathlib refuses to build off Windows: they load as PureWindowsPath."""
    import io
    import os
    import pathlib
    import pickle

    from agentzero.policy.events import _CheckpointUnpickler

    data = pickle.dumps(pathlib.PureWindowsPath(r"C:\runs\policy"), protocol=0)
    data = data.replace(b"PureWindowsPath", b"WindowsPath")
    if os.name != "nt":
        try:
            pickle.loads(data)
        except pathlib.UnsupportedOperation:
            pass
    assert _CheckpointUnpickler(io.BytesIO(data)).load() == pathlib.PureWindowsPath(
        r"C:\runs\policy"
    )


GIVEN_BACK = """
import mmap
from agentzero.policy.event_train import give_back

def resident():
    with open("/proc/self/statm") as f:
        return int(f.read().split()[1]) * mmap.PAGESIZE

give_back()
memory = mmap.mmap(-1, 128 << 20, flags=mmap.MAP_PRIVATE | mmap.MAP_ANONYMOUS)
before = resident()
for at in range(0, len(memory), 2 << 20):  # a page in every 2 MB
    memory[at] = 1
print((resident() - before) >> 20)
"""


@pytest.mark.skipif(sys.platform != "linux", reason="Linux's huge pages")
def test_memory_given_back_is_not_filled_with_huge_pages():
    """One page touched in every 2 MB costs that page, not the 2 MB (128 MB
    here where transparent huge pages are ``always``)."""
    run = [sys.executable, "-c", GIVEN_BACK]
    grown = subprocess.run(run, capture_output=True, text=True, check=True).stdout
    assert int(grown) < 16
