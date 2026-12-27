"""ev13 on synthetic data: the trunk at stride 16, the frames with their
differences, the cells' positions and the reader, the experts, the prefix
and its loss, and the committed plans (selection, the soft mask, the
chains). No GPU, no dataset."""

import json
import shutil
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from test_pixels import SIZE, make_video, toy_data

from agentzero.policy.codes import attended, common_share, effective_rank
from agentzero.policy.commit import (
    Mode,
    bid_costs,
    chains_of,
    commit,
    soft_weights,
    switch_distance,
)
from agentzero.policy.events import (
    READER_GATE,
    WEAPON_CLASSES,
    EventConfig,
    EventPolicy,
    expert_route,
    load_event_policy,
)
from agentzero.policy.pixels import (
    CellReader,
    Clip,
    ClipReader,
    FrameEncoder,
    RunningNorm,
    clip_source,
    decode,
    make_trunk,
    mirror_,
    position_frames,
    stretch_groups,
    tint_,
    val_stretches,
    wave_tokens,
    without_figure,
    without_hud_,
)

needs_ffmpeg = pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="no ffmpeg")

EV13 = EventConfig(
    context=8,
    d_model=32,
    layers=1,
    heads=2,
    height=64,
    width=96,
    rope=True,
    lead=1,
    actions=False,
    direct=12,
    window=True,
    totals="forward",
    plans=2,
    weapon_head=True,
    pixels="resnet18-s16",
    imagenet=True,
    pixel_every=3,
    pixel_size=SIZE,
    pixel_frames=3,
    pixel_reader=4,
    pixel_position=True,
    prefix=3,
    experts=WEAPON_CLASSES,
)


def ev13_model(**changes) -> EventPolicy:
    torch.manual_seed(0)
    return EventPolicy(EventConfig(**(EV13.to_dict() | changes))).eval()


def test_the_dilated_trunk_is_the_strided_one_at_every_second_cell():
    torch.manual_seed(0)
    strided, channels = make_trunk("resnet18", imagenet=True, pretrained=False)
    dense, same = make_trunk("resnet18-s16", imagenet=True, pretrained=False)
    assert channels == same == 512
    dense.load_state_dict(strided.state_dict())  # the same weights
    strided.eval(), dense.eval()
    x = torch.randn(2, 3, 360, 640)
    with torch.no_grad():
        a, b = strided(x), dense(x)
    assert a.shape[-2:] == (12, 20) and b.shape[-2:] == (23, 40)
    assert torch.allclose(b[..., ::2, ::2], a, atol=1e-4)
    cut, channels = make_trunk("resnet18-l3", imagenet=True, pretrained=False)
    assert channels == 256 and cut.eval()(x[:1]).shape[-3:] == (256, 23, 40)


def test_differences_start_at_zero_so_three_frames_read_as_the_newest():
    torch.manual_seed(0)
    one = FrameEncoder(16, SIZE, "resnet18-s16", True, False).eval()
    three = FrameEncoder(16, SIZE, "resnet18-s16", True, False, frames=3).eval()
    state = {k: v for k, v in one.state_dict().items() if k != "trunk.0.weight"}
    three.load_state_dict(state, strict=False)
    with torch.no_grad():
        three.trunk[0].weight[:, :3] = one.trunk[0].weight
    assert not three.trunk[0].weight[:, 3:].any()
    frames = torch.randint(0, 255, (2, 3, 3, *SIZE), dtype=torch.uint8)
    with torch.no_grad():
        assert torch.allclose(three(frames), one(frames[:, -1]), atol=1e-5)
        frames2 = frames.clone()
        frames2[:, :2] = 0  # the frames before change nothing yet
        assert torch.allclose(three(frames2), three(frames), atol=1e-5)


def test_the_reader_gives_tokens_beside_the_frames_token_and_learns():
    encoder = FrameEncoder(16, SIZE, "resnet18-s16", True, False, 3, 4, True).train()
    frames = torch.randint(0, 255, (1, 5, 3, 3, *SIZE), dtype=torch.uint8)
    grad = torch.tensor([[True, False, True, False, False]])
    out = encoder(frames, grad)
    assert out.shape == (1, 5, 16 * 5) and encoder.outputs == 80
    whole = encoder(frames)
    assert torch.allclose(out, whole, atol=1e-4)
    out.sum().backward()
    assert encoder.reader.queries.grad.abs().sum() > 0
    assert encoder.position.grad.abs().sum() > 0
    assert encoder.trunk[0].weight.grad[:, 3:].abs().sum() > 0  # the differences learn


def test_positions_take_the_frames_before_them():
    frames = torch.arange(12.0).view(12, 1, 1, 1).expand(12, 3, 2, 2)
    pos = position_frames(frames, 3, 3)
    assert pos.shape == (4, 3, 3, 2, 2)
    assert pos[:, :, 0, 0, 0].tolist() == [[0, 1, 2], [3, 4, 5], [6, 7, 8], [9, 10, 11]]
    pos = position_frames(frames[None], 1, 3)  # the scorer: every frame a position
    assert pos.shape == (1, 10, 3, 3, 2, 2) and pos[0, 4, :, 0, 0, 0].tolist() == [
        4,
        5,
        6,
    ]


@needs_ffmpeg
def test_a_motion_clip_decodes_each_positions_two_frames_before(tmp_path):
    video = tmp_path / "v.mp4"
    make_video(video)
    every_frame, _ = decode(video, 0.0, 120, 1, SIZE)
    source = clip_source([(video, 0.0)])
    clips = [Clip(0, 10, 6), Clip(0, 0, 4, every=1)]
    reader = ClipReader(clips, source, 2, size=SIZE, frames=3)
    (_, frames, got), (_, at_start, got_start) = list(reader)
    assert got == 6 and frames.shape == (18, 3, *SIZE)
    pos = position_frames(torch.from_numpy(frames), 3, 3)
    for j in range(6):  # frames 8 + 3j, 9 + 3j, 10 + 3j
        assert np.array_equal(pos[j].numpy(), every_frame[8 + 3 * j : 11 + 3 * j])
    # the video's first frame has none before it: repeated
    assert got_start == 4 and at_start.shape == (6, 3, *SIZE)
    assert np.array_equal(at_start[0], every_frame[0])
    assert np.array_equal(at_start[2:], every_frame[0:4])


def test_window_read_takes_the_reader_the_prefix_and_the_experts():
    model = ev13_model()
    windows = torch.randn(3, EV13.context, EV13.d_model)
    newest = torch.randn(3, EV13.pixel_reader, EV13.d_model)
    prefix, delay = torch.ones(3, EV13.prefix, 12), torch.full((3,), 2)
    with torch.no_grad():
        plain = model.window_read(windows, newest)
        # their gates start at zero: the window reads as without them
        closed = model.window_read(windows, torch.randn_like(newest), prefix, delay)
        assert torch.allclose(plain, closed, atol=1e-6)
        model.extra_gates.fill_(0.5)
        plain = model.window_read(windows, newest)
        zero = model.window_read(
            windows,
            newest,
            torch.zeros(3, EV13.prefix, 12),
            torch.zeros(3, dtype=torch.long),
        )
        assert torch.allclose(plain, zero)  # no prefix given: none done
        given = model.window_read(windows, newest, prefix, delay)
        assert not torch.allclose(plain, given)
        routed = model.window_read(windows, newest, weapon=torch.tensor([0, 3, -1]))
        assert torch.allclose(plain, routed)  # the experts start at zero
        moved = model.window_read(windows, torch.randn_like(newest))
        assert not torch.allclose(plain, moved)  # the reader's tokens are read


def test_the_route_is_the_weapon_heads_surest_class_over_the_last_positions():
    probs = torch.zeros(2, 4, len(WEAPON_CLASSES))
    probs[0, :, 2] = 0.6
    probs[0, -1, 5] = 1.0  # one frame's doubt
    probs[1, :, 7] = 1.0
    assert expert_route(WEAPON_CLASSES, probs).tolist() == [2, 7]
    assert expert_route(("Charger",), probs).tolist() == [-1, -1]


def loss_inputs(model, data, delay):
    from agentzero.policy.pixel_train import clip_labels

    clips = [Clip(0, 2, 12), Clip(0, 60, 12)]
    labels = clip_labels(data, clips, np.array([12, 12]), model.config)
    n = len(labels["mask"])
    if delay is not None:
        labels["ahead_delay"] = torch.full((n, 1), delay, dtype=torch.long)
    return labels


def test_a_delay_grades_only_the_frames_after_it():
    from agentzero.policy.totals import totals_loss

    model = ev13_model()
    data = toy_data(200)
    labels = loss_inputs(model, data, None)
    n, h = len(labels["mask"]), EV13.direct
    direct = torch.randn(n, 1, h, 23, requires_grad=True)
    plans = torch.randn(n, 1, 2, h, 4, requires_grad=True)
    scores = torch.randn(n, 1, 2, requires_grad=True)
    outputs = {"direct": direct, "plans": plans, "scores": scores}
    plain = totals_loss(outputs, labels, h, 0, "forward", 1.0, 1.0)
    zero = totals_loss(outputs, loss_inputs(model, data, 0), h, 0, "forward", 1.0, 1.0)
    assert torch.allclose(plain["totals"], zero["totals"])
    later = totals_loss(outputs, loss_inputs(model, data, 4), h, 0, "forward", 1.0, 1.0)
    later["totals"].backward()
    assert not direct.grad[:, :, :4].any() and direct.grad[:, :, 4:].abs().sum() > 0
    assert not plans.grad[..., :4, :].any() and plans.grad[..., 4:, :].abs().sum() > 0


def test_a_plan_that_follows_the_player_after_the_delay_costs_nothing():
    from agentzero.policy.chunks import strip_windows
    from agentzero.policy.totals import stick_vectors, totals_loss

    model = ev13_model()
    data = toy_data(200)
    labels = loss_inputs(model, data, 5)
    n, h = len(labels["mask"]), EV13.direct

    def take(x):
        return strip_windows(x, h, 1)[:, 0, 1:]

    stick = stick_vectors(take(labels["ahead_sticks"]))
    camera = take(labels["ahead_turn"]).float()
    camera = torch.where(torch.isfinite(camera), camera, 0.0)
    truth = torch.cat([stick, camera], -1)
    plans = truth[:, None, None].repeat(1, 1, 2, 1, 1)
    plans[:, :, :, :5] += 7.0  # the given frames: anything
    outputs = {
        "direct": torch.zeros(n, 1, h, 23),
        "plans": plans,
        "scores": torch.zeros(n, 1, 2),
    }
    losses = totals_loss(outputs, labels, h, 0, "forward", 1.0, 1.0)
    assert float(losses["totals_stick"]) < 1e-6
    assert float(losses["totals_camera"]) < 1e-6


def test_an_ev13_step_trains_every_new_part():
    from agentzero.policy.event_train import weapon_loss
    from agentzero.policy.pixel_train import (
        clip_labels,
        forward_clips,
        label_prefix,
        sample_delays,
    )
    from agentzero.policy.totals import totals_loss

    data = toy_data(200)
    model = ev13_model().train()
    clips = [Clip(0, 2, 12), Clip(0, 60, 12)]
    labels = clip_labels(data, clips, np.array([12, 12]), EV13)
    delay = sample_delays(len(labels["mask"]), EV13.prefix, 0.3, torch.Generator())
    prefix = label_prefix(labels, delay, EV13.prefix)
    assert prefix.shape == (len(delay), EV13.prefix, 12)
    assert not prefix[delay == 0].any()
    labels["ahead_delay"] = delay[:, None]
    rgb = torch.randint(0, 255, (2, 12, 3, 3, *SIZE), dtype=torch.uint8)
    route = labels["window_weapon"]
    assert (route == 1).all()  # the toy's class
    with torch.autocast("cpu", torch.bfloat16):
        outputs, weapon = forward_clips(model, rgb, None, None, 1, prefix, delay, route)
    losses = totals_loss(outputs, labels, EV13.direct, 0, "forward", 1.0, 1.0)
    total = losses["totals"] + weapon_loss(weapon, labels["clip_weapon"])["weapon"]
    total.backward()
    encoder = model.frame_encoder
    assert encoder.trunk[0].weight.grad[:, 3:].abs().sum() > 0
    assert model.extra_gates.grad.abs().sum() > 0  # the gates open first
    assert not encoder.reader.queries.grad.any()  # read through closed gates
    assert model.experts[1][-1].weight.grad.abs().sum() > 0  # the routed expert
    model.zero_grad()
    with torch.no_grad():
        model.extra_gates.fill_(0.1)  # as after the first steps
    with torch.autocast("cpu", torch.bfloat16):
        outputs, weapon = forward_clips(model, rgb, None, None, 1, prefix, delay, route)
    totals_loss(outputs, labels, EV13.direct, 0, "forward", 1.0, 1.0)[
        "totals"
    ].backward()
    assert encoder.reader.queries.grad.abs().sum() > 0
    assert model.prefix_mlp[0].weight.grad.abs().sum() > 0
    assert (
        model.experts[0][-1].weight.grad is None
        or not model.experts[0][-1].weight.grad.any()
    )


def test_an_ev13_checkpoint_loads(tmp_path):
    from agentzero.policy.event_train import save_weights

    model = ev13_model()
    path = tmp_path / "epoch1.pt"
    save_weights(path, model, 1, 0.0, SimpleNamespace(out=tmp_path))
    loaded = load_event_policy(path)
    assert loaded.config.pixel_frames == 3 and loaded.config.prefix == 3
    frames = torch.randint(0, 255, (2, 3, 3, *SIZE), dtype=torch.uint8)
    with torch.no_grad():
        a, b = model.pixel_parts(frames), loaded.pixel_parts(frames)
    assert torch.equal(a[0], b[0]) and torch.equal(a[1], b[1])


def test_the_soft_mask_keeps_the_frozen_frames_and_fades_to_zero():
    w = soft_weights(60, 1, 3)
    assert (w[:3] == 1).all() and w[59] == 0
    assert (w[3:59].diff() <= 1e-6).all() and 0.9 < float(w[3]) <= 1
    short = soft_weights(60, 1, 0, horizon=20)
    assert (short[19:] == 0).all() and 0.85 < float(short[0]) < 0.9  # c = 19 / 20


def test_commit_freezes_the_frames_that_run_first_and_blends_the_rest():
    h = 10
    previous = {
        "move": torch.ones(1, h, 4),
        "buttons": torch.ones(1, h, 22),
        "pushed": torch.ones(1, h),
    }
    new = {k: torch.zeros_like(v) for k, v in previous.items()}
    kept = commit(new, previous, 1, 2)
    assert kept["move"][0, :2].eq(1).all() and kept["move"][0, 2:].eq(0).all()
    blended = commit(new, previous, 1, 2, soft_weights(h, 1, 2))
    assert blended["move"][0, :2].eq(1).all() and blended["move"][0, -1].eq(0).all()
    assert 0 < float(blended["move"][0, 4, 0]) < 1
    plan = commit(new, previous, 1, 2, soft_weights(h, 1, 2), blend="plan")
    assert torch.equal(plan["move"], blended["move"])  # the plan blended alike
    assert plan["buttons"][0, :2].eq(1).all() and plan["buttons"][0, 2:].eq(0).all()


def test_bid_picks_the_plan_that_continues_the_last_one():
    h = 12
    previous = torch.zeros(1, h, 4)
    previous[..., 2] = 5.0  # turning right
    plans = torch.zeros(1, 2, h, 4)
    plans[0, 0, :, 2] = -5.0  # left
    plans[0, 1, :, 2] = 5.0  # right, as before
    costs = bid_costs(plans, previous, 1, 0.9)
    assert costs[0, 1] < costs[0, 0]
    chunk = {"move": plans[:, 1]}
    assert float(switch_distance(chunk, {"move": previous}, 1)) < 1e-6
    assert float(switch_distance({"move": plans[:, 0]}, {"move": previous}, 1)) > 1


def test_chains_are_runs_of_consecutive_targets():
    targets = np.array([[0, 5], [0, 6], [0, 7], [0, 9], [1, 10], [1, 11]])
    assert chains_of(targets).tolist() == [[0, 5, 3], [0, 9, 1], [1, 10, 2]]


def test_stretch_groups_keep_tracks_whole():
    stretches = {0: [(0, 50)], 1: [(0, 30), (60, 90)], 2: [(10, 20)]}
    groups = stretch_groups(stretches, 70)
    assert groups == [{0: [(0, 50)]}, {1: [(0, 30), (60, 90)], 2: [(10, 20)]}]
    assert stretch_groups(stretches, 1000) == [stretches]


@needs_ffmpeg
def test_the_scorers_open_argmax_chain_is_its_best_scored_row(tmp_path):
    from agentzero.policy.chunk_eval import SetScore, commit_rows, score_set

    video = tmp_path / "v.mp4"
    make_video(video, 8.0)
    data = toy_data(240, val=(0, 240))
    model = ev13_model()
    tokens = wave_tokens(
        model, data, clip_source([(video, 0.0)]), val_stretches(data), 1, 2
    )
    assert tokens.newest.shape == (240, EV13.pixel_reader, EV13.d_model)
    assert tokens.weapon_probs.shape == (240, len(WEAPON_CLASSES))
    args = SimpleNamespace(frames=EV13.direct, span=0, batch=4)
    into = SetScore()
    rows = score_set({"m": model}, data, args, {"toy0": "azu"}, {"m": tokens}, into)
    targets = into.scored()
    assert len(targets) and (np.diff(targets[:, 1]) == 1).all()
    modes = [
        Mode("argmax"),
        Mode("bid", select="bid", rho=0.9, lam=0.5),
        Mode("mask", select="bid", mask=True),
        Mode("closed", delay=2, closed=True),
    ]
    committed = commit_rows(
        "m", model, data, targets, modes, EV13.direct, {"toy0": "azu"}, tokens
    )
    same = committed["m:argmax"]
    for key in ("rt_forward_buttons", "rt_forward_stick", "rt_forward_camera"):
        assert same[key] == pytest.approx(rows["m"][key], rel=1e-3, abs=1e-4), key
    assert same["switch_steps"] == len(targets) - 1
    for name in ("m:bid", "m:mask", "m:closed", "m:closed|azu"):
        assert np.isfinite(committed[name]["rt_forward_stick"]), name
    assert (
        committed["m:mask"]["switch_mean"] <= committed["m:bid"]["switch_mean"] + 1e-6
    )


def test_a_warm_start_from_ev12_reads_as_ev12_without_the_idm(tmp_path):
    from agentzero.policy.event_train import save_weights
    from agentzero.policy.pixel_train import forward_clips, make_optimizer, warm_start

    torch.manual_seed(1)
    like_ev12 = {
        "pixels": "resnet18",
        "pixel_frames": 1,
        "pixel_reader": 0,
        "pixel_position": False,
        "prefix": 0,
        "experts": (),
        "idm_input": True,
    }
    ev12 = EventPolicy(EventConfig(**(EV13.to_dict() | like_ev12))).eval()
    with torch.no_grad():  # as if trained: no part at its start
        for p in ev12.parameters():
            p.add_(torch.randn_like(p) * 0.05)
        ev12.plan_anchors.normal_()
    path = tmp_path / "best.pt"
    save_weights(path, ev12, 9, 0.0, SimpleNamespace(out=tmp_path))
    model = ev13_model()
    said = warm_start(model, make_optimizer(model, 1e-3, 1e-3, 0.0), path)
    assert "adapted (frame_encoder.trunk.0.weight" in said and "idm_proj" in said
    model.eval()
    frames = torch.randint(0, 255, (1, 12, 3, 3, *SIZE), dtype=torch.uint8)
    with torch.no_grad():
        ours, _ = forward_clips(model, frames, None, route=torch.full((5,), 2))
        # ev12 without the IDM's input: its tokens the frame encoder's alone
        tokens = ev12.frame_encoder(frames[:, :, -1])
        fused = ev12.fuse(tokens, {})
        windows = fused.unfold(1, EV13.context, 1).movedim(-1, 2).flatten(0, 1)
        theirs = ev12.direct_outputs(ev12.window_read(windows)[:, None])
    for key in ("direct", "plans", "scores"):
        assert torch.allclose(ours[key], theirs[key], atol=1e-4), key


def test_the_even_cells_token_is_the_strided_maps_token():
    from agentzero.policy.pixels import EvenOddToken

    torch.manual_seed(0)
    token = EvenOddToken(16, (23, 40), 8)
    grid = torch.randn(2, 16, 23, 40)
    strided = torch.nn.Sequential(
        torch.nn.LayerNorm(16 * 12 * 20), torch.nn.Linear(16 * 12 * 20, 8)
    )
    token.even_out.load_state_dict(strided.state_dict())
    with torch.no_grad():
        assert torch.allclose(
            token(grid.flatten(1)), strided(grid[..., ::2, ::2].flatten(1)), atol=1e-5
        )


def test_ev13_live_play_reads_the_window_training_reads_and_commits():
    from agentzero.policy.future import stream_for
    from agentzero.policy.pixel_train import forward_clips

    model = ev13_model()
    with torch.no_grad():
        model.extra_gates.fill_(0.3)  # the reader and the prefix read
    stream = stream_for(model)
    stream.weapon = 2
    frames = torch.randint(0, 255, (30, 3, *SIZE), dtype=torch.uint8)
    with torch.no_grad():
        for n, frame in enumerate(frames):
            live = stream.step(frame, index=n)
        # positions at frames 8, 11, ..., 29, each with the two before it
        clip = position_frames(frames[6:], 3, 3)[None]
        trained, _ = forward_clips(model, clip, None, route=torch.tensor([2]))
    best = trained["scores"][0, 0].argmax()
    assert stream.chosen == int(best)
    assert torch.allclose(
        live["plans"][0, 0, 0], trained["plans"][0, 0, best], atol=1e-4
    )
    # a window cut short is what a game has shown by then
    early = stream_for(model)
    early.weapon = 2
    with torch.no_grad():
        cut, _ = forward_clips(model, clip, None, route=torch.tensor([2]), context=4)
        for n, frame in enumerate(frames[18:]):
            live = early.step(frame, index=n)
    assert not torch.allclose(cut["direct"], trained["direct"], atol=1e-3)
    assert torch.allclose(live["direct"], cut["direct"], atol=1e-4)
    # committed: BID and the soft mask, the last plan's frames given as done
    stream.mode = Mode("bid", "bid", 0.9, 1.0, delay=2, mask=True)
    with torch.no_grad():
        first = stream.step(frames[0], index=30)
        then = stream.step(frames[1], index=31)
    assert torch.allclose(then["plans"][0, 0, 0, :2], first["plans"][0, 0, 0, 1:3])
    assert set(then) >= {"direct", "plans", "scores"}


def test_live_play_that_misses_frames_reads_the_same_seconds():
    from agentzero.policy.pixel_train import forward_clips
    from agentzero.policy.pixels import PixelLive

    model = ev13_model()
    with torch.no_grad():
        model.extra_gates.fill_(0.3)
    frames = torch.randint(0, 255, (30, 3, *SIZE), dtype=torch.uint8)
    clip = position_frames(frames[6:], 3, 3)[None]  # positions at 8, 11, ..., 29
    slow, counted = PixelLive(model), PixelLive(model)
    slow.weapon = counted.weapon = 2
    with torch.no_grad():
        trained, _ = forward_clips(model, clip, None, route=torch.tensor([2]))
        for n in range(2, 30, 3):  # a look at every third frame, with the two before it
            live = slow.step(frames[n], index=n, before=[frames[n - 2], frames[n - 1]])
            other = counted.step(frames[n])  # as if none were missing
    assert torch.allclose(live["direct"], trained["direct"], atol=1e-4)
    assert not torch.allclose(other["direct"], trained["direct"], atol=1e-3)
    # at every other frame and with a pause: the nearest there is to each position
    live = PixelLive(model)
    live.keep = 40
    live.at.clear()
    live.at.extend([10, 12, 14, 15, 17, 30, 32, 34, 35])
    at = [live.at[k - (live.keep - len(live.at))] for k in live.window()]
    context = model.config.context
    assert at == [12, 14, 17, 17, 17, 30, 30, 32, 35][-context:]


def test_overlapping_positions_encode_as_their_copies_and_learn_alike():
    torch.manual_seed(0)
    encoder = FrameEncoder(16, SIZE, "resnet18-s16", True, False, 3, 2, True).train()
    frames = torch.randint(0, 255, (2, 8, 3, *SIZE), dtype=torch.uint8)
    view = position_frames(frames, 1, 3)  # [2, 6, 3, 3, H, W], positions sharing frames
    copy = view.contiguous()
    grad = torch.rand(2, 6) < 0.5
    grad[0, 0] = True
    a = encoder(view, grad)
    encoder.zero_grad()
    a.sum().backward()
    first = [p.grad.clone() for p in encoder.parameters() if p.grad is not None]
    encoder.zero_grad()
    b = encoder(copy, grad)
    b.sum().backward()
    second = [p.grad for p in encoder.parameters() if p.grad is not None]
    assert torch.allclose(a, b, atol=1e-5)
    for x, y in zip(first, second):
        assert torch.allclose(x, y, atol=1e-4)


def test_recomputed_layers_learn_as_the_layers_themselves():
    model = ev13_model(dropout=0.0, token_dropout=0.0).train()
    windows = torch.randn(3, EV13.context, EV13.d_model)
    newest = torch.randn(3, EV13.pixel_reader, EV13.d_model)
    with torch.no_grad():
        model.extra_gates.fill_(0.2)
    grads = []
    for again in (False, True):
        model.zero_grad()
        model.transformer.recompute = again
        model.window_read(windows, newest).sum().backward()
        grads.append([p.grad.clone() for p in model.transformer.parameters()])
    for x, y in zip(*grads):
        assert torch.allclose(x, y, atol=1e-5)


def test_an_ev13_30hz_step_reads_every_frame_with_the_two_before():
    from agentzero.policy.pixel_train import (
        clip_labels,
        forward_clips,
        label_prefix,
        sample_delays,
        window_span,
    )
    from agentzero.policy.totals import totals_loss

    config = EventConfig(**(EV13.to_dict() | {"pixel_every": 1}))
    assert window_span(config) == EV13.context - 1 + 3  # the stem's two frames before
    torch.manual_seed(0)
    model = EventPolicy(config).train()
    model.transformer.recompute = True
    data = toy_data(200)
    clips = [Clip(0, 2, 20, every=1), Clip(0, 60, 20, every=1)]
    labels = clip_labels(data, clips, np.array([20, 20]), config, stride=3)
    decoded = torch.randint(
        0, 255, (2, clips[0].decoded(3), 3, *SIZE), dtype=torch.uint8
    )
    rgb = position_frames(decoded, 1, 3)  # [2, 20, 3, 3, H, W]
    delay = sample_delays(len(labels["mask"]), config.prefix, 0.3, torch.Generator())
    prefix = label_prefix(labels, delay, config.prefix)
    labels["ahead_delay"] = delay[:, None]
    grad = torch.rand(2, 20) < 0.5
    outputs, _ = forward_clips(
        model, rgb, None, grad, 3, prefix, delay, labels["window_weapon"]
    )
    windows = (20 - config.context) // 3 + 1
    assert outputs["direct"].shape[0] == 2 * windows
    losses = totals_loss(outputs, labels, config.direct, 0, "forward", 1.0, 1.0)
    losses["totals"].backward()
    assert model.frame_encoder.trunk[0].weight.grad[:, 3:].abs().sum() > 0


def test_a_token_policys_chains_slice_their_windows_as_the_scorer_reads_them():
    from agentzero.policy.chunk_eval import SetScore, commit_rows, score_set

    config = EventConfig(
        **(
            EV13.to_dict()
            | {
                "pixels": "",
                "pixel_frames": 1,
                "pixel_reader": 0,
                "pixel_position": False,
                "prefix": 0,
                "experts": (),
                "context": 24,
            }
        )
    )
    torch.manual_seed(0)
    model = EventPolicy(config).eval()
    data = toy_data(240, val=(0, 240))
    args = SimpleNamespace(frames=EV13.direct, span=0, batch=4)
    into = SetScore()
    rows = score_set({"m": model}, data, args, {"toy0": "azu"}, None, into)
    targets = into.scored()
    from agentzero.policy.chunk_eval import scored_targets

    assert np.array_equal(scored_targets(data, args, config.context), targets)
    committed = commit_rows("m", model, data, targets, [Mode("argmax")], EV13.direct)
    for key in ("rt_forward_buttons", "rt_forward_stick", "rt_forward_camera"):
        assert committed["m:argmax"][key] == pytest.approx(
            rows["m"][key], rel=1e-3, abs=1e-4
        ), key


def test_the_cameras_end_measures_from_their_sums_are_numpys():
    from agentzero.policy.chunk_eval import Tally, end_measures

    rng = np.random.default_rng(0)
    got = rng.normal(5, 30, (500, 2))
    want = 0.6 * got + rng.normal(0, 20, (500, 2))
    halves = [
        torch.from_numpy(x) for x in (got[:200], want[:200], got[200:], want[200:])
    ]
    sums = Tally.end_sums(halves[0], halves[1]) + Tally.end_sums(halves[2], halves[3])
    out = end_measures(30, sums)
    for k, axis in enumerate("xy"):
        r = np.corrcoef(got[:, k], want[:, k])[0, 1]
        assert out[f"turn_end_r_{axis}_30"] == pytest.approx(r, abs=1e-9)
    assert out["camera_dist_30"] == pytest.approx(
        np.linalg.norm(got - want, axis=-1).mean()
    )
    assert out["turn_end_err_30"] == pytest.approx(np.abs(got - want).sum(-1).mean())
    norm = np.maximum(np.linalg.norm(want, axis=-1), 1e-6)
    assert out["turn_end_toward_30"] == pytest.approx(
        ((got * want).sum(-1) / norm).mean()
    )
    still = Tally.end_sums(torch.zeros(5, 2, dtype=torch.float64), halves[1][:5])
    assert end_measures(6, still)["turn_end_r_x_6"] == 0.0


def test_release_lengths_frame_by_frame_are_the_tables():
    from agentzero.policy.totals import release_lengths

    torch.manual_seed(0)
    q = torch.rand(7, 3, 60)
    q[0] = (q[0] > 0.5).float()  # a hard hold too
    before = (torch.rand(7, 3) > 0.5).float()
    run = torch.randint(0, 40, (7, 3))
    table = release_lengths(q, before, run, table=True)
    frames = release_lengths(q, before, run, table=False)
    assert torch.allclose(table, frames, rtol=1e-4, atol=1e-4)


def test_the_tallys_buttons_at_once_are_each_buttons():
    from agentzero.policy.totals import (
        TOTAL_BUTTONS,
        TOTAL_SCALES,
        TOTALS,
        button_series,
        distance,
        label_series,
        time_weights,
    )

    torch.manual_seed(0)
    q = torch.rand(5, 60, 8)
    held = torch.rand(5, 61, 8) > 0.6
    run = torch.randint(0, 30, (5, 61, 8))
    w = time_weights(60, "forward")
    want = label_series(held.movedim(-1, -2), run.movedim(-1, -2))
    got = button_series(q.movedim(-1, -2), held[:, 0], run[:, 0])
    for j in range(len(TOTAL_BUTTONS)):
        one_want = label_series(held[..., j], run[..., j])
        one_got = button_series(q[..., j], held[:, 0, j], run[:, 0, j])
        for total in TOTALS:
            a = distance(got[total], want[total], w, False)[:, j]
            b = distance(one_got[total], one_want[total], w, False)
            assert torch.allclose(
                a / TOTAL_SCALES[total], b / TOTAL_SCALES[total], atol=1e-5
            )


def test_a_token_window_policy_commits_to_its_plans_live():
    from agentzero.policy.events import EventLive

    config = EventConfig(
        **(
            EV13.to_dict()
            | {
                "pixels": "",
                "pixel_frames": 1,
                "pixel_reader": 0,
                "pixel_position": False,
                "prefix": 0,
                "experts": (),
            }
        )
    )
    torch.manual_seed(0)
    model = EventPolicy(config).eval()
    live = EventLive(model)
    live.mode = Mode("bid", "bid", 0.97, 0.3)
    frames = torch.randint(0, 255, (6, 3, *SIZE), dtype=torch.uint8)
    with torch.no_grad():
        for n, frame in enumerate(frames):
            out = live.step(frame, index=n)
    assert out["plans"].shape == (1, 1, 1, EV13.direct, 4)
    assert live.committer.chosen is not None and live.committer.made_at == 5


def test_a_new_motion_scale_keeps_the_function_and_its_adam_step():
    from agentzero.policy.pixel_train import make_optimizer, rescale_motion

    torch.manual_seed(0)
    model = ev13_model().train()
    with torch.no_grad():
        model.frame_encoder.trunk[0].weight[:, 3:].normal_(0, 0.01)
    frames = torch.randint(0, 255, (1, 4, 3, 3, *SIZE), dtype=torch.uint8)
    optimizer = make_optimizer(model, 1e-3, 1e-3, 0.0)
    model.pixel_parts(frames)[0].sum().backward()
    optimizer.step()
    with torch.no_grad():
        model.eval()
        before = model.pixel_parts(frames)[0]
    old = {
        k: v.clone()
        for k, v in optimizer.state[model.frame_encoder.trunk[0].weight].items()
    }
    rescaled = ev13_model(pixel_motion_scale=10.0)
    rescaled.load_state_dict(model.state_dict())
    moved = make_optimizer(rescaled, 1e-3, 1e-3, 0.0)
    moved.load_state_dict(optimizer.state_dict())
    rescale_motion(rescaled, moved, 1.0, 10.0)
    with torch.no_grad():
        after = rescaled.eval().pixel_parts(frames)[0]
    assert torch.allclose(before, after, atol=1e-4)  # the same function
    w = rescaled.frame_encoder.trunk[0].weight
    assert torch.allclose(moved.state[w]["exp_avg"][:, 3:], old["exp_avg"][:, 3:] * 10)
    assert torch.allclose(
        moved.state[w]["exp_avg_sq"][:, 3:], old["exp_avg_sq"][:, 3:] * 100
    )


def test_the_motion_targets_are_the_keys_three_and_two_frames_before():
    from agentzero.policy.pixel_train import motion_targets
    from agentzero.policy.totals import stick_vectors

    data = toy_data(100, val=(60, 70), tracks=2)
    f = torch.arange(len(data.count), dtype=torch.float32)
    data.turn = torch.stack([f, -f], 1)
    data.turn[50, 0] = float("nan")  # the turn unknown
    data.sticks[:, 0] += 40 * torch.sin(f)  # a left stick that moves
    data.count[40] = False
    frames = np.array([[10, 53, 43, 72], [100, 102, 103, 105]])
    want, ok = motion_targets(data, frames)
    assert want.shape == (2, 4, 2, 4) and ok.shape == (2, 4, 2)
    assert want[0, 0, :, :2].tolist() == [[7, -7], [8, -8]]
    vectors = stick_vectors(data.sticks)
    assert torch.equal(want[0, 0, :, 2:], vectors[[7, 8]])
    assert ok[0, 0].all()
    assert ok[0, 1].tolist() == [False, True]  # frame 50's turn unknown
    assert ok[0, 2].tolist() == [False, True]  # frame 40 does not count
    assert not ok[0, 3].any()  # frame 69 is in a validation wave
    # the second track's first frames: their keys three and two before are the first's
    assert ok[1].tolist() == [[False, False], [False, True], [True, True], [True, True]]
    assert not want[~ok].any()  # nothing where nothing counts
    _, val_ok = motion_targets(data, np.array([62, 65, 69]), val=True)
    assert val_ok.tolist() == [[False, False], [True, True], [True, True]]


def test_the_motion_loss_is_hubers_in_its_units_where_the_keys_count():
    from agentzero.policy.pixel_train import MOTION_UNITS, motion_loss

    want = torch.zeros(2, 5, 2, 4)
    ok = torch.ones(2, 5, 2, dtype=torch.bool)
    ok[1] = False
    got = want.clone()
    got[1] = 1e6  # where nothing counts
    assert float(motion_loss(got, want, ok)["motion"]) == 0
    got[0, :, :, 0] = MOTION_UNITS[0]  # one unit of the turn's x: Huber's 0.5
    got[0, :, :, 2] = 2 * MOTION_UNITS[2]  # two of the stick's x: 1.5
    losses = motion_loss(got, want, ok)
    assert float(losses["motion_turn"]) == pytest.approx(0.5)
    assert float(losses["motion_stick"]) == pytest.approx(1.5)
    assert float(losses["motion"]) == pytest.approx(1.0)


def test_the_motion_head_trains_the_encoder_and_its_difference_channels():
    from agentzero.policy.pixel_train import clip_labels, forward_clips, motion_loss

    data = toy_data(200)
    f = torch.arange(len(data.count), dtype=torch.float32)
    data.turn = torch.stack([torch.sin(f), torch.cos(f)], 1)
    config = EventConfig(**(EV13.to_dict() | {"motion_head": True}))
    model = ev13_model(motion_head=True).train()
    clips = [Clip(0, 5, 12), Clip(0, 60, 12)]
    labels = clip_labels(data, clips, np.array([12, 9]), config)
    assert labels["clip_motion"].shape == (2, 12, 2, 4)
    assert labels["clip_motion_ok"][0].all()
    assert not labels["clip_motion_ok"][1, 9:].any()  # not decoded
    rgb = torch.randint(0, 255, (2, 12, 3, 3, *SIZE), dtype=torch.uint8)
    with torch.autocast("cpu", torch.bfloat16):
        outputs, _ = forward_clips(model, rgb, None, route=labels["window_weapon"])
    assert outputs["motion"].shape == (2, 12, 2, 4)
    losses = motion_loss(
        outputs["motion"], labels["clip_motion"], labels["clip_motion_ok"]
    )
    assert torch.isfinite(losses["motion"])
    losses["motion"].backward()
    assert model.frame_encoder.trunk[0].weight.grad[:, 3:].abs().sum() > 0
    assert model.motion_head[-1].weight.grad.abs().sum() > 0
    assert model.plan_head.weight.grad is None  # the outputs do not read it


def test_a_resumed_run_gains_the_motion_head_with_its_optimizer_state():
    from agentzero.policy.pixel_train import load_optimizer, make_optimizer

    frames = torch.randint(0, 255, (1, 4, 3, 3, *SIZE), dtype=torch.uint8)
    model = ev13_model().train()
    optimizer = make_optimizer(model, 1e-3, 1e-3, 0.01)
    model.pixel_parts(frames)[0].sum().backward()
    optimizer.step()
    saved = {"model": model.state_dict(), "optimizer": optimizer.state_dict()}
    weight = model.frame_encoder.trunk[0].weight
    old = optimizer.state[weight]["exp_avg"].clone()

    grown = ev13_model(motion_head=True).train()
    missing, unexpected = grown.load_state_dict(saved["model"], strict=False)
    assert (
        not unexpected
        and missing
        and all(k.startswith("motion_head.") for k in missing)
    )
    moved = make_optimizer(grown, 1e-3, 1e-3, 0.01)
    head = {id(p) for p in grown.motion_head.parameters()}
    assert {id(p) for g in moved.param_groups[-2:] for p in g["params"]} == head
    assert load_optimizer(moved, saved["optimizer"]) == (len(head), 0)
    assert torch.equal(moved.state[grown.frame_encoder.trunk[0].weight]["exp_avg"], old)
    before = [p.detach().clone() for p in grown.motion_head.parameters()]
    grown.motion_outputs(grown.pixel_parts(frames)[0]).sum().backward()
    moved.step()
    assert all(
        not torch.equal(a, b) for a, b in zip(before, grown.motion_head.parameters())
    )
    again = make_optimizer(grown, 1e-3, 1e-3, 0.01)  # its next resume: all as saved
    assert load_optimizer(again, moved.state_dict()) == (0, 0)
    # and back without it (the copy channel off, 10-12): the head and its groups let go
    shed = ev13_model().train()
    missing, unexpected = shed.load_state_dict(grown.state_dict(), strict=False)
    assert not missing and all(k.startswith("motion_head.") for k in unexpected)
    plain = make_optimizer(shed, 1e-3, 1e-3, 0.01)
    assert load_optimizer(plain, moved.state_dict()) == (0, len(head))
    weight = shed.frame_encoder.trunk[0].weight
    assert torch.equal(
        plain.state[weight]["exp_avg"],
        moved.state[grown.frame_encoder.trunk[0].weight]["exp_avg"],
    )
    shed.pixel_parts(frames)[0].sum().backward()
    plain.step()  # goes on


@needs_ffmpeg
def test_the_validation_reads_the_motion_head_over_every_frame(tmp_path):
    from agentzero.policy.pixel_train import tile_loss

    video = tmp_path / "v.mp4"
    make_video(video, 8.0)
    data = toy_data(240, val=(0, 240))
    model = ev13_model(motion_head=True)
    tokens = wave_tokens(
        model, data, clip_source([(video, 0.0)]), val_stretches(data), 1, 2
    )
    assert tokens.motion.shape == (240, 2, 4)
    args = SimpleNamespace(technique_weight=1.0, totals_anchor=1.0)
    losses = tile_loss(model, data, tokens, {"toy0": "azu"}, args)
    for split in ("val_waves", "val_azu"):
        assert np.isfinite(losses[split]["loss_motion"]), split
        assert losses[split]["motion_frames"] == 237 + 238  # frames 3 and 2 on
    totals = losses["val_waves"]
    assert totals["loss_total"] == totals["loss_totals"]  # the head not in it


def test_still_windows_show_their_newest_frame_still_and_keep_their_targets():
    from agentzero.policy.around import standing
    from agentzero.policy.pixel_train import (
        clip_labels,
        forward_clips,
        sample_stills,
        still_windows,
    )
    from agentzero.policy.pixels import clip_windows
    from agentzero.policy.totals import totals_loss

    gen = torch.Generator().manual_seed(0)
    chosen = sample_stills(10, 0.3, gen)
    assert int(chosen.sum()) == 3 and sample_stills(10, 0.0, gen) is None
    data = toy_data(200)
    model = ev13_model(truth=True).train()
    clips = [Clip(0, 5, 12), Clip(0, 60, 12)]
    labels = clip_labels(data, clips, np.array([12, 12]), EV13)
    rgb = torch.randint(0, 255, (2, 12, 3, 3, *SIZE), dtype=torch.uint8)
    with torch.no_grad():
        tokens, newest, rays = model.eval().eye(rgb)
        fused = model.fuse(tokens, {})
        windows = clip_windows(fused, EV13.context, 1)
        count = windows.shape[1]
        windows = windows.flatten(0, 1)
        newest = newest[:, EV13.context - 1 :][:, :count].flatten(0, 1)
        rays = clip_windows(rays, EV13.context, 1).flatten(0, 1)
        still = torch.zeros(len(windows), dtype=torch.bool)
        still[[1, count + 2]] = True
        made, reader, maps = still_windows(
            model, rgb, windows, newest, rays, still, count, 1
        )
        frame = rgb[
            1, EV13.context - 1 + 2, -1
        ]  # the second clip's third window's newest
        view, view_reader, view_rays = model.eye(
            frame[None, None].expand(1, 3, *frame.shape)
        )
        view = model.fuse(view[None], {})[0]
    assert torch.allclose(made[count + 2], view.expand(EV13.context, -1), atol=1e-5)
    own = standing(view_rays, EV13.context)[0]  # its map too, the player at rest
    assert torch.allclose(maps[count + 2], own, atol=1e-4)
    assert torch.equal(maps[0], rays[0])
    assert torch.allclose(reader[count + 2], view_reader[0], atol=1e-5)
    assert torch.equal(made[0], windows[0]) and torch.equal(reader[0], newest[0])
    assert not torch.allclose(view, fused[1, EV13.context - 1 + 2])  # its motion gone
    model.train()
    with torch.autocast("cpu", torch.bfloat16):
        outputs, _ = forward_clips(
            model, rgb, None, route=labels["window_weapon"], still=still
        )
    assert outputs["direct"].shape[0] == len(labels["mask"])
    losses = totals_loss(outputs, labels, EV13.direct, 0, "forward", 1.0, 1.0)
    losses["totals"].backward()
    assert model.frame_encoder.trunk[0].weight.grad.abs().sum() > 0


@needs_ffmpeg
def test_the_start_from_stillness_test_reads_real_and_still_windows(tmp_path):
    from agentzero.policy.pixel_train import START_KINDS, start_moments, still_starts

    video = tmp_path / "v.mp4"
    make_video(video, 8.0)
    data = toy_data(240, val=(0, 240))
    data.sticks[:, :2] = torch.tensor([2100.0, 1847.2])  # at rest
    data.sticks[100:, 1] += 1200  # pushed from frame 100
    data.held[:, 0] = False
    data.held[105:, 0] = True  # ZR from frame 105
    model = ev13_model()
    tokens = wave_tokens(
        model,
        data,
        clip_source([(video, 0.0)]),
        val_stretches(data),
        1,
        2,
        still_every=5,
    )
    assert (tokens.still_rows % 5 == 0).all() and len(tokens.still_rows) == 48
    assert tokens.still_tokens.shape == (48, EV13.d_model)
    assert tokens.still_newest.shape == (48, EV13.pixel_reader, EV13.d_model)
    span = EV13.pixel_every * (EV13.context - 1)
    moments = start_moments(data, tokens, span)
    kinds = dict(zip(*np.unique(moments["kind"], return_counts=True)))
    assert set(kinds) <= set(START_KINDS)
    assert kinds["move"] == len(range(70, 100, 5))  # at rest, pushed within 1 s
    assert kinds["zr"] == len(range(75, 105, 5))
    assert (moments["frame"] - span >= 0).all() and (moments["frame"] + 30 < 240).all()
    counts: dict = {}
    out = still_starts(model, data, tokens, counts)
    assert out["starts_move"] == kinds["move"] and out["starts_zr"] == kinds["zr"]
    for kind in ("move", "stay", "zr"):
        for view in ("real", "still"):
            assert 0.0 <= out[f"start_{kind}_{view}"] <= 1.0


def test_a_normed_reader_cannot_narrow_to_a_cell_nor_run_off():
    """With weights a hundred times as large ev13's reader looks at one cell
    and its tokens are that much longer; the normed one's are as before."""
    torch.manual_seed(0)
    cells = torch.randn(6, 32, 12, 20)
    for normed in (False, True):
        reader = CellReader(32, 64, 4, heads=8, normed=normed)
        with torch.no_grad():
            before = reader(cells).norm(dim=-1).mean()
            for part in (reader.q, reader.kv, reader.out):
                part.weight *= 100
            spread = attended(reader.weights(cells))
            out = reader(cells)
            q, k, _ = reader.parts(cells)
        assert out.shape == (6, 4, 64)
        grown = out.norm(dim=-1).mean() / before
        most = (q @ k.mT).abs().max()  # of the logits, times a head's root (8)
        if normed:
            assert spread > 20 and most <= 8 + 1e-3 and grown < 1.5
        else:
            assert spread < 1.5 and most > 1000 and grown > 100


def test_a_normed_readers_gates_are_open_from_the_start():
    old = ev13_model()
    new = ev13_model(pixel_reader_normed=True)
    assert not old.extra_gates.any()
    assert (new.extra_gates == READER_GATE).all()
    windows = torch.randn(2, EV13.context, EV13.d_model)
    newest = torch.randn(2, EV13.pixel_reader, EV13.d_model, requires_grad=True)
    new.window_read(windows, newest).square().sum().backward()
    assert newest.grad.abs().sum() > 0  # and so something reaches the reader


def test_still_windows_teach_the_encoder_their_share():
    from agentzero.policy.pixel_train import still_windows

    model = ev13_model(pixel_reader_normed=True).train()
    rgb = torch.randint(0, 255, (1, 11, 3, 3, *SIZE), dtype=torch.uint8)
    windows = torch.randn(4, EV13.context, EV13.d_model)
    newest = torch.randn(4, EV13.pixel_reader, EV13.d_model)
    still = torch.tensor([True, False, True, False])
    for share, learns in ((0.0, False), (0.5, True)):
        model.zero_grad(set_to_none=True)
        made, reader, _ = still_windows(
            model, rgb, windows, newest, None, still, 4, 1, share
        )
        assert torch.equal(made[1], windows[1]) and torch.equal(reader[3], newest[3])
        assert made.requires_grad == learns
        if learns:
            (made.sum() + reader.sum()).backward()
            assert model.frame_encoder.trunk[0].weight.grad.abs().sum() > 0


def test_another_ev13_warm_starts_with_a_new_reader(tmp_path):
    from agentzero.policy.pixel_train import make_optimizer, warm_start

    old = ev13_model()
    path = tmp_path / "epoch12.pt"
    torch.save({"model": old.state_dict(), "step": 7}, path)
    torch.manual_seed(1)
    new = EventPolicy(EventConfig(**(EV13.to_dict() | {"pixel_reader_normed": True})))
    fresh = ("frame_encoder.reader.", "extra_gates")
    queries = new.frame_encoder.reader.queries.detach().clone()
    optimizer = make_optimizer(new, 1e-4, 5e-5, 0.05, reader_lr=3e-4)
    said = warm_start(new, optimizer, path, fresh)
    assert "step 7" in said and "reader" in said
    mine, theirs = new.state_dict(), old.state_dict()
    for name, value in theirs.items():
        if name.startswith(fresh):
            continue
        assert torch.allclose(mine[name], value, equal_nan=True), name
    assert torch.equal(new.frame_encoder.reader.queries, queries)
    assert (new.extra_gates == READER_GATE).all()
    rates = {id(p): g["lr"] for g in optimizer.param_groups for p in g["params"]}
    assert len(rates) == sum(p.requires_grad for p in new.parameters())
    for name, p in new.named_parameters():
        want = 1e-4
        if name.startswith("frame_encoder.trunk."):
            want = 5e-5
        elif name.startswith((*fresh, "blank")):
            want = 3e-4
        assert rates[id(p)] == want, name


def test_codes_tell_one_vector_from_many():
    torch.manual_seed(0)
    alike = torch.ones(40, 16) * 3 + 0.01 * torch.randn(40, 16)
    apart = torch.randn(400, 16)
    assert common_share(alike) > 0.999 and common_share(apart) < 0.01
    assert common_share(torch.zeros(4, 3)) == 1.0
    assert 14 < effective_rank(apart) <= 16
    line = torch.randn(400, 1) @ torch.randn(1, 16) + 5  # one direction
    assert abs(effective_rank(line) - 1) < 1e-3
    even, one = torch.full((2, 50), 1 / 50), torch.eye(50)[:2]
    assert abs(attended(even) - 50) < 1e-3 and abs(attended(one) - 1) < 1e-3


def test_the_players_figure_goes_and_the_scene_stays():
    torch.manual_seed(0)
    h, w = 90, 160
    frames = torch.full((2, 1, 3, h, w), 90, dtype=torch.uint8)
    frames[..., 40:75, 70:90] = 250  # the figure
    frames[..., :20, :40] = 10  # the clock and the weapons
    out = without_figure(frames)
    assert out.shape == frames.shape and out.dtype == torch.uint8
    assert (out[..., 45:70, 74:86].float() - 90).abs().max() <= 2
    assert torch.equal(out[..., :20, :], frames[..., :20, :])
    assert torch.equal(out[..., :50], frames[..., :50])


def test_a_share_of_the_still_windows_hides_the_figure(monkeypatch):
    from agentzero.policy import pixel_train

    seen = []
    monkeypatch.setattr(
        pixel_train, "without_figure", lambda x: seen.append(len(x)) or x
    )
    model = ev13_model(pixel_reader_normed=True).train()
    rgb = torch.randint(0, 255, (1, 11, 3, 3, *SIZE), dtype=torch.uint8)
    windows = torch.randn(4, EV13.context, EV13.d_model)
    newest = torch.randn(4, EV13.pixel_reader, EV13.d_model)
    still = torch.ones(4, dtype=torch.bool)
    for hide, count in ((0.0, None), (0.5, 2), (1.0, 4)):
        seen.clear()
        pixel_train.still_windows(
            model, rgb, windows, newest, None, still, 4, 1, 0.0, hide
        )
        assert seen == ([] if count is None else [count])


def test_a_mirrored_clip_keeps_its_hud_and_turns_its_keys():
    from agentzero.policy.pixel_train import mirror_labels
    from agentzero.policy.totals import stick_vectors

    torch.manual_seed(0)
    rgb = torch.randint(0, 255, (3, 3, 90, 160), dtype=torch.uint8)
    was = rgb.clone()
    assert mirror_(rgb) is rgb
    assert torch.equal(rgb[..., :27, :43], was[..., :27, :43])  # the clock
    assert torch.equal(rgb[..., 40:66, :], was[..., 40:66, :].flip(-1))
    sticks = torch.randint(300, 3800, (4, 6, 4)).to(torch.int16)
    turn = torch.randn(4, 6, 2)
    turn[0, 0] = float("nan")
    labels = {
        "mask": torch.ones(4, 1, dtype=torch.bool),
        "ahead_sticks": sticks.clone(),
        "ahead_turn": turn.clone(),
    }
    mirror_labels(labels, torch.tensor([True, False]))  # two windows a clip
    a, b = stick_vectors(labels["ahead_sticks"]), stick_vectors(sticks)
    assert torch.allclose(a[:2, :, 0], -b[:2, :, 0], atol=2e-3)
    assert torch.allclose(a[:2, :, 1], b[:2, :, 1], atol=2e-3)
    assert torch.equal(a[2:], b[2:])
    sign = torch.tensor([-1.0, 1.0])
    assert torch.allclose(labels["ahead_turn"][:2], turn[:2] * sign, equal_nan=True)
    assert torch.equal(labels["ahead_turn"][2:], turn[2:])


def test_a_tint_is_one_light_for_the_whole_clip():
    gen = torch.Generator().manual_seed(3)
    rgb = torch.zeros(130, 3, 4, 4, dtype=torch.uint8)
    rgb[:, 0], rgb[:, 1], rgb[:, 2] = 200, 60, 40
    tint_(rgb, gen)
    assert (rgb == rgb[:1]).all()  # every frame alike
    grey = torch.full((2, 3, 4, 4), 110, dtype=torch.uint8)
    out = tint_(grey.clone(), gen).float()
    assert (out.amax(1) - out.amin(1)).max() <= 1  # grey stays grey
    seen = {tuple(tint_(rgb[:1].clone(), gen)[0, :, 0, 0].tolist()) for _ in range(5)}
    assert len(seen) == 5


def test_a_running_norm_takes_off_what_all_pictures_share():
    torch.manual_seed(0)
    norm = RunningNorm(3, 8).train()
    constant = 50 * torch.randn(3, 8)
    for _ in range(300):
        x = constant + 0.1 * torch.randn(64, 3, 8, requires_grad=True)
        y = norm(x)
    assert common_share(x.detach().flatten(1)) > 0.99999
    assert common_share(y.detach().flatten(1)) < 0.05
    assert 0.9 < y.std() < 1.1
    norm.eval()
    mean = norm.mean.clone()
    assert torch.allclose(norm(x), (x - mean) / (norm.var + 1e-6).sqrt())
    with torch.no_grad():
        norm.train()(x + 9)  # looking on changes nothing
    assert torch.equal(norm.mean, mean)


def test_blind_still_windows_have_the_reader_alone():
    from agentzero.policy.pixel_train import still_windows

    model = ev13_model(pixel_reader_normed=True).train()
    rgb = torch.randint(0, 255, (1, 15, 3, 3, *SIZE), dtype=torch.uint8)
    windows = torch.randn(8, EV13.context, EV13.d_model)
    newest = torch.randn(8, EV13.pixel_reader, EV13.d_model)
    still = torch.ones(8, dtype=torch.bool)
    made, reader, _ = still_windows(
        model, rgb, windows, newest, None, still, 8, 1, 1.0, 0.0, 0.5
    )
    blank = (made == model.blank).all(-1).all(-1)
    assert blank.tolist() == [False, False, True, True] * 2
    assert not torch.allclose(reader[2], newest[2])  # their own frame's
    states = model.window_read(made, reader)
    states[blank].square().sum().backward()
    assert model.blank.grad.abs().sum() > 0
    assert model.frame_encoder.reader.queries.grad.abs().sum() > 0


def test_a_cache_without_its_corpus_is_named(tmp_path):
    from agentzero.policy.pixel_train import unlisted_videos

    top, own = tmp_path / "top", tmp_path / "own"
    for corpus, ids in ((top, ["a", "b"]), (own, ["own-1"])):
        corpus.mkdir()
        rows = [{"id": i, "job": 0, "video": f"{i}.mp4", "start_s": 0} for i in ids]
        rows[0]["dive"] = True  # left out on purpose: no mistake
        text = "".join(json.dumps(r) + "\n" for r in rows)
        (corpus / "segments.jsonl").write_text(text)
    cache = tmp_path / "cache"
    for name in ("a", "b", "own-1", ".b.v1"):
        (cache / name).mkdir(parents=True)
        (cache / name / "job-00.npz").touch()
    (cache / "empty").mkdir()
    assert unlisted_videos([cache], [top]) == ["own-1"]
    assert unlisted_videos([cache], [top, own]) == []


def test_a_clip_without_its_hud_goes_on_over_the_corners():
    torch.manual_seed(0)
    rgb = torch.randint(0, 255, (3, 3, 90, 160), dtype=torch.uint8)
    was = rgb.clone()
    assert without_hud_(rgb) is rgb
    assert torch.equal(rgb[..., :28, :43], was[..., :28, 43:86].flip(-1))
    assert torch.equal(rgb[..., :24, 128:], was[..., :24, 96:128].flip(-1))
    assert torch.equal(rgb[..., 74:, :19], was[..., 74:, 19:38].flip(-1))
    assert torch.equal(rgb[..., 34:68, :], was[..., 34:68, :])
    assert not torch.equal(rgb[..., 28:34, :43], was[..., 28:34, :43])  # it fades
    other = mirror_(was.clone(), hud=False)
    assert torch.equal(other, rgb.flip(-1))  # no corner of either side is left


def test_what_is_likely_is_done_at_once():
    from agentzero.policy.actions import FairDraws

    draws = FairDraws(4, np.random.default_rng(0), sure=0.6)
    chances = np.array([0.7, 0.05, 0.6, 0.5])
    held = np.array([draws.step(chances) for _ in range(2000)])
    assert held[:, 0].all() and held[:, 2].all()  # from the first frame on
    assert held[:, 1].mean() < 0.05  # as seldom as its chance or less
    assert 0.35 < held[:, 3].mean() < 0.65  # neither: drawn, as ever
    assert not draws.step(np.array([0.3, 0.05, 0.4, 0.1]))[[0, 2]].any()  # let go too


def test_fair_draws_hold_as_often_as_their_chances():
    from agentzero.idm.actions import stick_class_grid, stick_rest
    from agentzero.policy.actions import (
        FairDraws,
        FairStick,
        StickSampler,
        pushed_along,
    )
    from agentzero.policy.chunks import plan_stick

    chances = np.array([0.02, 0.3, 0.5, 0.7, 0.95])
    draws = FairDraws(5, np.random.default_rng(0))
    held = np.array([draws.step(chances) for _ in range(40000)])
    assert np.abs(held.mean(0) - chances).max() < 0.03
    longest = [np.diff(np.flatnonzero(np.diff(held[:, k].astype(int)))) for k in (2, 4)]
    assert longest[0].mean() > 10  # no flicker
    joint = np.einsum(
        "c,cxy->xy", plan_stick(np.array([0.0, 0.3]), 0.5), stick_class_grid()
    )
    old = StickSampler(temperature=1.0, rng=np.random.default_rng(0))
    pushes = [np.hypot(*(old.step(joint) - stick_rest())) > 300 for _ in range(5000)]
    assert np.mean(pushes) < 0.2  # what stood still at an even chance
    way = pushed_along(joint) - stick_rest()
    assert abs(way[0]) < 60 and way[1] > 1200
    fair = FairStick(np.random.default_rng(0))
    pushes = [np.hypot(*(fair.step(joint) - stick_rest())) > 1200 for _ in range(20000)]
    assert abs(np.mean(pushes) - 0.5) < 0.05


def test_a_live_view_of_the_newest_frame_alone_forgets_the_rest():
    from agentzero.policy.pixels import PixelLive

    model = ev13_model(pixel_reader_normed=True).eval()
    frames = torch.randint(0, 255, (9, 3, *SIZE), dtype=torch.uint8)
    for view, same in (("window", False), ("still", True), ("bare", True)):
        got = []
        for seen in (frames, frames[-1:].expand(9, -1, -1, -1)):
            live = PixelLive(model)
            live.view = view
            for k, frame in enumerate(seen):
                out = live.step(frame, index=k)
            got.append(out["direct"])
        assert torch.allclose(*got, atol=1e-5) == same, view


def test_the_average_is_shown_and_the_weights_come_back():
    from agentzero.policy.pixel_train import Average

    model = ev13_model(pixel_reader_normed=True)
    average = Average(model, 0.9)
    weight = model.frame_encoder.reader.queries
    first = weight.detach().clone()
    for _ in range(300):
        with torch.no_grad():
            weight += 0.01
        average.see()
    now = weight.detach().clone()
    with average.shown():
        behind = (now - weight).mean()
        assert 0.05 < behind < 0.15  # some ten steps' worth
    assert torch.equal(weight, now) and not torch.equal(weight, first)
    again = Average(model, 0.9, average.state())
    assert again.steps == 300
    name = "frame_encoder.reader.queries"
    assert torch.equal(again.mean[name], average.mean[name])
