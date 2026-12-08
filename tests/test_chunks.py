"""The chunked event policy's pieces on synthetic data: no GPU, no dataset."""

from dataclasses import replace

import numpy as np
import pytest
import torch
from test_events import TINY, tiny_inputs

from agentzero.data.controller import BUTTON_NAMES
from agentzero.idm.actions import stick_rest, targets
from agentzero.policy.chunks import (
    MANEUVER_FEATURES,
    ahead_loss,
    binned,
    chunk_total,
    kmeans,
    maneuver_frames,
    maneuver_loss,
    nearest,
    strip_windows,
)
from agentzero.policy.events import (
    ZR,
    EventStream,
    ahead_width,
    build_event_policy,
    entropy,
    event_arrays,
    event_loss,
)
from agentzero.policy.objects import EVERY, SLOT_FEATURES


def toy_tracks(lengths=(30, 25)):
    """Tracks whose frame ``f`` of track ``k`` holds ``100 * k + f`` in its
    sticks' right x (to read back which frame a strip took), ZR pressed on
    frames 10-14 of the first."""
    from agentzero.policy.event_train import Track

    tracks = []
    for k, frames in enumerate(lengths):
        buttons = np.zeros((frames, len(BUTTON_NAMES)), bool)
        if k == 0:
            buttons[10:15, ZR] = True
        sticks = np.tile(np.r_[stick_rest(), 2100.0, 2100.0], (frames, 1))
        sticks[:, 3] = 100 * k + np.arange(frames)
        sticks = sticks.astype(np.float32)
        store = (frames + EVERY - 1) // EVERY
        tracks.append(
            Track(
                name=f"toy{k}",
                tokens=np.zeros((frames, 8), np.float16),
                count=np.ones(frames, bool),
                buttons=buttons,
                sticks=sticks,
                gyro=np.zeros((frames, 3), np.float32),
                turn_coef=np.array([7.7, -0.01, -4.9], np.float32),
                ranges=[(0, frames)],
                events=event_arrays(buttons, sticks),
                features={
                    "state": np.zeros((store, 4), np.float16),
                    "slot_group": np.zeros((store, 2), np.int8),
                    "slot_box": np.zeros((store, 2, len(SLOT_FEATURES)), np.float16),
                    "shares": np.zeros((store, 1), np.float16),
                },
            )
        )
    return tracks


def test_strips_read_each_targets_chunk_and_stop_at_its_range():
    from agentzero.policy.event_train import EventData

    data = EventData(toy_tracks(), torch.device("cpu"))
    lead, length, ahead = 2, 6, 5
    batch = data.batch(np.array([[0, 20]]), length, lead, 0, ahead)
    frames = strip_windows(batch["ahead_sticks"][..., 3], ahead, length)
    valid = strip_windows(batch["ahead_valid"], ahead, length)
    for p in range(length):
        u = 20 + p + lead  # the position's target in track 0
        for k in range(ahead + 1):
            f = u - 1 + k
            assert valid[0, p, k] == (f < 30), (p, k)  # track 0 ends at 30
            if f < 30:
                assert frames[0, p, k] == f
    # The ZR strip holds the states around the press
    batch = data.batch(np.array([[0, 2]]), length, lead, 0, ahead)
    zr = strip_windows(batch["ahead_zr"], ahead, length)
    for p in range(length):
        for k in range(ahead + 1):
            f = 2 + p + lead - 1 + k
            assert bool(zr[0, p, k]) == (10 <= f < 15)


def toy_batch(t: int, ahead: int, seed: int = 0):
    """A batch of two windows with its strips, ZR pressed from strip frame
    4 on in the first."""
    g = torch.Generator().manual_seed(seed)
    tokens, inputs = tiny_inputs(2, t, seed)
    length = t + ahead
    zr = torch.zeros(2, length, dtype=torch.bool)
    zr[0, 4:] = True
    sticks = torch.full((2, length, 4), 2100.0)
    sticks[..., 1] = float(stick_rest()[1])
    sticks[1, 3:, 0] = 3500.0  # the second pushes right from strip frame 3
    move = sticks[..., 0] > 3000
    buttons = torch.zeros(2, length, len(BUTTON_NAMES))
    buttons[..., ZR] = zr.float()
    batch = inputs | {
        "mask": torch.ones(2, t, dtype=torch.bool),
        "count": torch.ones(2, t + 1, dtype=torch.bool),
        "zr": zr[:, : t + 1],
        "move": move[:, : t + 1],
        "push": torch.where(move[:, 1 : t + 1], 4, -1),
        "start": torch.zeros(2, t, dtype=torch.bool),
        "buttons": buttons[:, 1 : t + 1],
        "sticks": sticks[:, 1 : t + 1],
        "gyro": torch.randn(2, t, 3, generator=g) * 0.1,
        "turn_coef": torch.tensor([[7.7, -0.01, -4.9]] * 2),
        "ahead_valid": torch.ones(2, length, dtype=torch.bool),
        "ahead_zr": zr,
        "ahead_move": move,
        "ahead_buttons": buttons,
        "ahead_sticks": sticks,
        "ahead_gyro": torch.randn(2, length, 3, generator=g) * 0.1,
        "ahead_turn": torch.randn(2, length, 2, generator=g) * 3,
        "ahead_push": torch.where(move, 4, -1),
        "ahead_start": torch.zeros(2, length, dtype=torch.bool),
        "ahead_from": torch.ones(t, dtype=torch.bool),
    }
    return tokens, inputs, batch


def test_the_per_frame_chunk_trains_every_later_frame():
    t, ahead = 5, 4
    model = build_event_policy(replace(TINY, ahead=ahead))
    tokens, inputs, batch = toy_batch(t, ahead)
    outputs = model.forward_events(tokens, inputs)
    assert outputs["ahead"].shape == (2, t, ahead - 1, ahead_width())
    entropies = torch.full((4,), entropy(0.05))
    base = event_loss(outputs, targets(batch), batch, None, entropies)
    part = ahead_loss(outputs, batch, None, entropies, ahead)
    for key in ("ahead", "ahead_buttons", "ahead_turn", "ahead_hazards"):
        assert torch.isfinite(part[key]), key
    total = chunk_total(base["total"], part["ahead"], ahead)
    total.backward()
    assert model.ahead_head.weight.grad.abs().sum() > 0
    assert model.hazard_head.weight.grad.abs().sum() > 0
    # A head that knows the chunk does better than one that does not
    with torch.no_grad():
        logits = outputs["ahead"].detach().clone().zero_()
        right = logits.clone()
        zr = strip_windows(batch["ahead_zr"], ahead, t)
        for p in range(t):  # ZR's on hazard where it starts, off elsewhere
            for j in range(1, ahead):
                start = bool(zr[0, p, j + 1]) and not bool(zr[0, p, j])
                right[0, p, j - 1, 0] = 9.0 if start else -9.0
        good = ahead_loss({"ahead": right}, batch, None, entropies, ahead)
        flat = ahead_loss({"ahead": logits}, batch, None, entropies, ahead)
    assert good["ahead_zr_on"] < flat["ahead_zr_on"]


def test_maneuvers_classify_each_targets_chunk():
    t, frames, size = 5, 6, 3
    prototypes = torch.zeros(3, frames // size, len(MANEUVER_FEATURES))
    prototypes[1, :, 0] = 1.0  # shooting throughout
    prototypes[2, :, 1] = 1.0  # moving right throughout
    prototypes[2, :, 2] = 1.0
    model = build_event_policy(
        replace(TINY, maneuvers=3, maneuver_frames=frames, maneuver_bin=size)
    )
    model.maneuver_prototypes.copy_(prototypes)
    tokens, inputs, batch = toy_batch(t, frames)
    outputs = model.forward_events(tokens, inputs)
    assert outputs["maneuver"].shape == (2, t, 3)
    loss = maneuver_loss(outputs, batch, model.maneuver_prototypes, frames, size)
    assert torch.isfinite(loss["maneuver"])
    loss["maneuver"].backward()
    assert model.maneuver_head.weight.grad.abs().sum() > 0
    # The first window's late positions shoot throughout their chunk, the
    # second's push right
    right = torch.full((2, t, 3), -9.0)
    right[0, 3:, 1] = 9.0
    right[0, :3, 0] = 9.0
    right[1, :, 2] = 9.0
    got = maneuver_loss({"maneuver": right}, batch, prototypes, frames, size)
    assert got["maneuver_acc"] > 0.7


def test_maneuver_frames_and_bins():
    zr = torch.tensor([1.0, 0.0, 1.0, 1.0])
    move = torch.tensor([0.0, 1.0, 1.0, 0.0])
    sticks = torch.tensor([[2100.0, float(stick_rest()[1]), 2100.0, 2100.0]] * 4)
    sticks[1:3, 0] = 2100.0 + 3400.0  # pushed beyond the range: length 1
    buttons = torch.zeros(4, len(BUTTON_NAMES))
    x = maneuver_frames(zr, move, sticks, buttons, torch.zeros(4, 2))
    assert x.shape == (4, len(MANEUVER_FEATURES))
    torch.testing.assert_close(x[1, 2:4], torch.tensor([1.0, 0.0]))
    assert x[3, 2] == 0  # at rest: no push
    torch.testing.assert_close(binned(x[None], 2)[0, :, 0], torch.tensor([0.5, 1.0]))


def test_kmeans_finds_separated_clusters():
    g = torch.Generator().manual_seed(0)
    centres = torch.tensor([[0.0, 0.0], [5.0, 5.0], [-5.0, 5.0]])
    x = torch.cat([c + 0.1 * torch.randn(200, 2, generator=g) for c in centres])
    found, assign = kmeans(x, 3, iters=10, seed=0)
    for c in centres:
        assert (found - c).norm(dim=-1).min() < 0.1
    assert len(set(assign.tolist())) == 3
    assert (
        nearest(centres, found) == nearest(found, found)[nearest(centres, found)]
    ).all()


def test_chunk_heads_leave_the_control_as_it_was():
    torch.manual_seed(3)
    plain = build_event_policy(TINY)
    torch.manual_seed(3)
    chunked = build_event_policy(replace(TINY, ahead=6))
    state = chunked.state_dict()
    for key, value in plain.state_dict().items():
        torch.testing.assert_close(state[key], value, equal_nan=True)
    # The stream gives the chunk of the whole window's last position
    tokens, inputs = tiny_inputs(2, 5, seed=2)
    with torch.no_grad():
        whole = chunked.eval().forward_events(tokens, inputs)
    stream = EventStream(chunked, 2)
    for i in range(5):
        step = stream.step(tokens[:, i], {k: v[:, i] for k, v in inputs.items()})
    torch.testing.assert_close(
        step["ahead"], whole["ahead"][:, -1], atol=1e-4, rtol=1e-4
    )


def test_play_fills_a_late_step_with_the_chunks_later_frames():
    import io
    import json
    import time

    from agentzero.policy import play

    torch.manual_seed(0)
    config = replace(TINY, state=0, groups=0, slots=0, signals=0, ahead=6)
    model = build_event_policy(config).eval()
    model.hazard_scales = None
    g = torch.Generator().manual_seed(0)
    pictures = torch.randint(0, 256, (6, 3, 64, 96), generator=g, dtype=torch.uint8)

    def slow():  # each frame 0.15 s after the last: the steps are late
        for i, f in enumerate(pictures):
            if i:
                time.sleep(0.15)
            yield f, time.monotonic(), i

    events = io.StringIO()
    out = play.run(model, slow(), log=io.StringIO(), seed=0, paced=True, events=events)
    rows = [json.loads(line) for line in events.getvalue().splitlines()]
    later = [r for r in rows if r.get("offset")]
    assert later, "no later frame was sent"
    lead = model.config.lead
    for r in later:
        assert r["frame"] == r["seen"] + lead + r["offset"]
        assert 1 <= r["offset"] <= 5
    assert len(out["actions"]) == len(rows)
    # A source that is not paced never waits: the steps' own actions alone
    events = io.StringIO()
    play.run(
        model,
        iter([(f, time.monotonic(), i) for i, f in enumerate(pictures)]),
        log=io.StringIO(),
        seed=0,
        events=events,
    )
    assert not any('"offset"' in line for line in events.getvalue().splitlines())


def test_a_maneuvers_later_frames_follow_its_prototype():
    from agentzero.policy.chunks import chunk_later

    frames, size = 6, 3
    model = build_event_policy(
        replace(TINY, maneuvers=2, maneuver_frames=frames, maneuver_bin=size)
    )
    prototypes = torch.zeros(2, frames // size, len(MANEUVER_FEATURES))
    prototypes[1, 1, 0] = 1.0  # shooting from the second step on
    prototypes[1, :, 8] = 0.5  # turning right at 4 px a frame
    model.maneuver_prototypes.copy_(prototypes)
    outputs = {
        "maneuver": torch.tensor([[[0.0, 5.0]]]),
        "buttons": torch.zeros(1, 1, len(BUTTON_NAMES)),
    }
    later = chunk_later(model, outputs)
    assert len(later) == frames - 1
    zr_on = [f["hazards"][0] for f in later]
    assert zr_on[:2] == [pytest.approx(0.02)] * 2 and zr_on[2] == pytest.approx(0.98)
    np.testing.assert_allclose(later[0]["turn_px"], [4.0, 0.0])


def test_a_banded_window_reads_each_position_as_live_play():
    from agentzero.policy.events import EventStream

    model = build_event_policy(replace(TINY, direct=4, banded=True)).eval()
    context = TINY.context
    tokens, inputs = tiny_inputs(1, 2 * context, seed=4)
    with torch.no_grad():
        states = model.event_states(tokens, inputs)
    stream = EventStream(model, 1)  # live: the last context frames' keys kept
    for i in range(2 * context):
        step = stream.step(tokens[:, i], {k: v[:, i] for k, v in inputs.items()})
    torch.testing.assert_close(
        step["direct"], model.direct(states[:, -1]), atol=1e-4, rtol=1e-4
    )
    # A position with a whole context reads as the last of its own window
    end = context + 3
    with torch.no_grad():
        alone = model.event_states(
            tokens[:, end - context + 1 : end + 1],
            {k: v[:, end - context + 1 : end + 1] for k, v in inputs.items()},
        )
    torch.testing.assert_close(states[:, end], alone[:, -1], atol=1e-4, rtol=1e-4)


def test_the_direct_chunk_has_no_events_and_a_plain_loss():
    from agentzero.policy.chunks import direct_loss, direct_targets
    from agentzero.policy.events import DIRECT_PARTS, direct_width, split_direct

    frames, t = 4, 5
    model = build_event_policy(replace(TINY, direct=frames))
    assert model.hazard_head is None and model.direction_head is None
    tokens, inputs, batch = toy_batch(t, frames)
    outputs = model.forward_events(tokens, inputs)
    assert set(outputs) == {"direct"}
    assert outputs["direct"].shape == (2, t, frames, direct_width())
    first = 1
    losses = direct_loss({"direct": outputs["direct"][:, first:]}, batch, frames, first)
    for key in ("direct", "direct_buttons", "direct_sticks", "direct_camera"):
        assert torch.isfinite(losses[key]), key
    losses["direct"].backward()
    assert model.direct_head.weight.grad.abs().sum() > 0
    # Outputs at the labels do better than none, the camera where the player's
    want = direct_targets(batch, frames, first)
    good = torch.zeros(2, t - first, frames, direct_width())
    parts = split_direct(good)
    parts["buttons"].copy_((want["buttons"] * 2 - 1) * 9)
    parts["sticks"].scatter_(-1, want["sticks"][..., None], 9.0)
    parts["camera"].copy_(want["camera"])
    flat = torch.zeros_like(good)
    a = direct_loss({"direct": good}, batch, frames, first)
    b = direct_loss({"direct": flat}, batch, frames, first)
    assert a["direct"] < b["direct"] and a["direct_acc_sticks"] == 1.0
    assert a["direct_camera_px"] < 1e-4 < b["direct_camera_px"]
    assert [name for name, _ in DIRECT_PARTS] == ["buttons", "sticks", "camera"]


def test_the_camera_is_graded_by_where_it_is():
    from agentzero.policy.chunks import camera_loss

    target = torch.zeros(1, 4, 2)
    target[0, :, 0] = torch.tensor([4.0, 4.0, 0.0, 0.0])  # 8 px right, then still
    ok = torch.ones(1, 4, dtype=torch.bool)
    late = torch.zeros(1, 4, 2)
    late[0, :, 0] = torch.tensor([0.0, 0.0, 4.0, 4.0])  # the same place, later
    wrong = -late  # the other way
    on_time, _ = camera_loss(target, target, ok)
    there_late, end_late = camera_loss(late, target, ok)
    away, end_away = camera_loss(wrong, target, ok)
    assert on_time == 0 and end_late == 0 and end_away == 16.0
    assert 0 < there_late < away


def test_play_decodes_a_direct_chunks_first_frame():
    import io
    import time

    from agentzero.policy import play

    torch.manual_seed(0)
    config = replace(TINY, state=0, groups=0, slots=0, signals=0, direct=3)
    model = build_event_policy(config).eval()
    g = torch.Generator().manual_seed(0)
    pictures = torch.randint(0, 256, (8, 3, 64, 96), generator=g, dtype=torch.uint8)
    out = play.run(
        model,
        iter([(f, time.monotonic(), i) for i, f in enumerate(pictures)]),
        log=io.StringIO(),
        seed=0,
    )
    assert len(out["actions"]) == len(pictures)
    assert all("left_stick" in a and "buttons" in a for a in out["actions"])


def test_the_measure_scores_a_perfect_chunk_perfectly():
    from agentzero.policy.chunk_eval import Tally, persistence_keys

    frames, n = 30, 3
    g = torch.Generator().manual_seed(0)
    buttons = (torch.rand(n, frames, len(BUTTON_NAMES), generator=g) > 0.8).float()
    sticks = torch.randint(0, 11, (n, frames, 2), generator=g)
    from agentzero.policy.totals import TOTAL_INDEX, held_runs

    held = torch.cat(
        [torch.zeros(n, 1, 8, dtype=torch.bool), buttons[..., TOTAL_INDEX] > 0.5], 1
    )
    run = torch.from_numpy(
        np.stack([held_runs(h.numpy()) for h in held]).astype(np.int64)
    )
    vector = torch.rand(n, frames, 2, generator=g) - 0.5
    truth = {
        "buttons": buttons,
        "sticks": sticks,
        "camera": torch.randn(n, frames, 2, generator=g) * 3,
        "rest": torch.rand(n, frames, generator=g) > 0.5,
        "held": held,
        "run": run,
        "vector": vector,
    }
    pred = {
        "buttons": buttons,
        "sticks": torch.nn.functional.one_hot(sticks, 11).float(),
        "camera": truth["camera"].clone(),
        "rest": truth["rest"].float(),
        "vector": vector.clone(),
    }
    tally = Tally(frames)
    tally.add(pred, truth)
    r = tally.result()
    assert r["buttons_acc"] == 1.0 and r["lx_acc"] == 1.0 and r["pushed_f1"] == 1.0
    assert r["turn_end_err_30"] < 1e-4 and r["turn_end_r_x_30"] > 0.999
    for variant in ("forward", "both", "early"):  # every running total agrees
        assert r[f"rt_{variant}_buttons"] < 1e-5 and r[f"rt_{variant}_camera"] < 1e-6
    assert (
        r["press_zr_recall3"] == 1.0
        and r["tech_strafe_model"] == r["tech_strafe_label"]
    )
    before = {k: v[:, 0] for k, v in truth.items()}
    kept = persistence_keys(before, frames)
    assert kept["sticks"].shape == (n, frames, 2, 11)


def test_job_shares_nest():
    from agentzero.policy.event_train import shared_jobs

    names = [f"v{k}/job-{j:02d}" for k in range(20) for j in range(5)]
    quarter, half = shared_jobs(names, 0.25), shared_jobs(names, 0.5)
    assert len(quarter) == 25 and len(half) == 50 and quarter <= half


def test_a_window_policy_reads_its_whole_window_once():
    from agentzero.policy.event_train import EventData

    config = replace(TINY, direct=6, window=True, lead=1)
    model = build_event_policy(config).eval()
    assert not model.transformer.causal
    context = TINY.context
    tokens, inputs = tiny_inputs(1, context + 5, seed=5)
    stream = EventStream(model, 1)  # live: the newest context frames again
    for i in range(context + 5):
        step = stream.step(tokens[:, i], {k: v[:, i] for k, v in inputs.items()})
    with torch.no_grad():
        last = model.event_states(
            tokens[:, -context:], {k: v[:, -context:] for k, v in inputs.items()}
        )[:, -1]
    torch.testing.assert_close(step["direct"], model.direct(last), atol=1e-4, rtol=1e-4)
    # Attention both ways: the newest position sees a change at the oldest
    other = tokens[:, -context:].clone()
    other[:, 0] += 1.0
    with torch.no_grad():
        moved = model.event_states(
            other, {k: v[:, -context:] for k, v in inputs.items()}
        )[:, -1]
    assert not torch.allclose(moved, last)
    # A window's one prediction is of the frames right after it
    data = EventData(toy_tracks(), torch.device("cpu"))
    batch = data.batch(np.array([[0, 2]]), context, 1, context, 6)
    frames = strip_windows(batch["ahead_sticks"][..., 3], 6, context)
    assert batch["ahead_from"].nonzero().min() == context - 1
    assert frames[0, context - 1, 1:].tolist() == [2 + context + j for j in range(6)]


def test_a_totals_policys_stick_vector_plays_as_its_bins():
    from agentzero.idm.actions import STICK, STICK_RANGE, stick_rest
    from agentzero.policy.chunks import direct_probs
    from agentzero.policy.events import direct_width

    out = torch.zeros(1, 1, 60, direct_width(totals=True))
    out[0, 0, 0, 22:24] = torch.tensor([0.9, 0.0])  # pushed right, frame 0
    probs = direct_probs({"direct": out}, 0, totals=True)
    assert probs["sticks"].shape == (4, len(STICK.centers()))
    assert np.allclose(probs["sticks"].sum(-1), 1)
    centres = STICK.centers()[probs["sticks"].argmax(-1)]
    rest = stick_rest()
    assert abs(centres[0] - (rest[0] + 0.9 * STICK_RANGE)) < 0.15 * STICK_RANGE
    assert abs(centres[1] - rest[1]) < 0.05 * STICK_RANGE
    out[0, 0, 2, 22:24] = torch.tensor([0.05, -0.05])  # a mean that short: rest
    short = direct_probs({"direct": out}, 2, totals=True)
    assert np.allclose(
        STICK.centers()[short["sticks"].argmax(-1)][:2], rest, atol=0.05 * STICK_RANGE
    )
    still = direct_probs({"direct": out}, 1, totals=True)  # frame 1 at rest
    assert np.allclose(
        STICK.centers()[still["sticks"].argmax(-1)][:2], rest, atol=0.05 * STICK_RANGE
    )


def test_a_policy_with_plans_plays_its_best_scored_plan():
    from agentzero.idm.actions import STICK_DIRECTIONS, STICK_REST_BINS
    from agentzero.policy.actions import joint_stick
    from agentzero.policy.chunks import direct_probs
    from agentzero.policy.events import direct_width

    out = {
        "direct": torch.zeros(1, 1, 60, direct_width(totals=True, plans=True)),
        "plans": torch.zeros(1, 1, 3, 60, 4),
        "scores": torch.tensor([[[0.1, 2.0, -1.0]]]),
    }
    out["direct"][0, 0, :, 22] = 1.0  # pushed, its chance 0.73
    out["plans"][0, 0, 0, :, :2] = torch.tensor([-0.9, 0.0])  # left, scored low
    out["plans"][0, 0, 1, :, :2] = torch.tensor([0.0, 0.9])  # the best scored
    out["plans"][0, 0, 1, :, 2] = 7.0  # its camera turning
    probs = direct_probs(out, 5, totals=True)
    joint = probs["stick_joint"]
    assert abs(joint[0] - (1 - torch.sigmoid(torch.tensor(1.0)))) < 1e-6
    up = 1 + STICK_DIRECTIONS + STICK_DIRECTIONS // 4  # a full push, 90 degrees
    assert abs(joint[up] - torch.sigmoid(torch.tensor(1.0))) < 1e-6
    assert probs["turn_px"][0] == 7.0  # the plan's own turn, not a mean
    push = 1 - joint_stick(probs)[STICK_REST_BINS]
    assert abs(push - joint[1:].sum()) < 1e-6  # the draws' push mass, its chance


def test_the_weapon_head_reads_the_class_and_feeds_its_belief_in():
    from agentzero.policy.event_train import weapon_loss
    from agentzero.policy.events import WEAPON_CLASSES, EventPolicy

    torch.manual_seed(0)
    config = replace(TINY, direct=4, totals="forward", plans=2, weapon_head=True)
    model = EventPolicy(config)
    tokens, inputs = tiny_inputs(16, 8)
    weapon = torch.randint(0, len(WEAPON_CLASSES), (16, 8))
    weapon[0, :4] = -1  # unknown: left out
    tokens = tokens.clone()  # the class shows in each frame's token
    tokens[..., : len(WEAPON_CLASSES)] += 3 * torch.nn.functional.one_hot(
        weapon.clamp(min=0), len(WEAPON_CLASSES)
    )
    before = model.fuse(tokens, inputs)
    opt = torch.optim.Adam(model.weapon_head.parameters(), lr=0.01)
    for _ in range(150):
        part = weapon_loss(model.weapon_logits(tokens, inputs), weapon)
        opt.zero_grad()
        part["weapon"].backward()
        opt.step()
    assert part["weapon_acc"] > 0.95
    # its belief goes in (zero at first: the policy as without it, then learned)
    torch.testing.assert_close(model.fuse(tokens, inputs), before)
    torch.nn.init.normal_(model.weapon_belief.weight)
    x = model.fuse(tokens, inputs)
    assert not torch.allclose(x, before)
    # not trained through it: the policy's loss reaches the head not at all
    model.zero_grad()
    out = model.direct_outputs(model.event_states(tokens, inputs)[:, -1])
    out["plans"].sum().backward()
    head = [p.grad for p in model.weapon_head.parameters()]
    assert all(g is None or float(g.abs().max()) == 0.0 for g in head)
    assert out["plans"].shape == (16, 2, 4, 4) and out["scores"].shape == (16, 2)


def test_each_half_second_is_scored_on_its_own():
    from agentzero.policy.chunk_eval import QUARTERS, Tally

    n, h = 3, 60
    truth = {"vector": torch.zeros(n, h, 2), "camera": torch.zeros(n, h, 2)}
    truth["vector"][:, :, 0] = 1.0  # pushed right throughout
    pred = {k: v.clone() for k, v in truth.items()}
    pred["vector"][:, 45:, 0] = -1.0  # the last half second the wrong way
    pred["camera"][:, 30:45, 1] = 2.0  # the third turning up 2 px a frame
    agree = torch.ones(n, h, 22)
    bce = torch.zeros(n, h, 22)
    agree[:, :15] = 0.5
    tally = Tally(h)
    tally.quarters(pred, truth, agree, bce)
    got = {k: tally.sums[k] / tally.counts[k] for k in tally.sums}
    assert [got[f"q{i}_stick_err"] for i in range(len(QUARTERS))] == [0, 0, 0, 30]
    assert [got[f"q{i}_camera_err"] for i in range(len(QUARTERS))] == [0, 0, 30, 0]
    assert got["q0_buttons_acc"] == 0.5 and got["q1_buttons_acc"] == 1.0
