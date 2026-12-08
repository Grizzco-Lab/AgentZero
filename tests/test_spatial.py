"""The spatial grid, the null-action filter and the weights kept every few
steps, on synthetic data: no GPU, no dataset."""

from dataclasses import replace

import numpy as np
import torch

from agentzero.data.controller import BUTTON_NAMES
from agentzero.idm.actions import TURN, stick_rest, targets
from agentzero.policy.events import (
    ACTION_FEATURES,
    HAZARDS,
    ZR,
    EventConfig,
    EventStream,
    build_event_policy,
    event_arrays,
    event_loss,
    latched_buttons,
    null_frames,
    null_runs,
)
from agentzero.policy.objects import SLOT_FEATURES
from agentzero.policy.spatial import (
    SCALE,
    Basis,
    Pack,
    SpatialNet,
    create_pack,
    fit_basis,
    pooled,
    project,
    quantize,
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
    spatial=4,
    spatial_grid=(3, 4),
)
"""An event policy with a small grid, small enough for the CPU."""


def tiny_inputs(b: int, t: int, seed: int = 0) -> tuple[torch.Tensor, dict]:
    g = torch.Generator().manual_seed(seed)
    tokens = torch.randn(b, t, TINY.d_model, generator=g)
    inputs = {
        "state": torch.randn(b, t, TINY.state, generator=g),
        "slot_group": torch.randint(-1, TINY.groups, (b, t, TINY.slots), generator=g),
        "slot_box": torch.rand(b, t, TINY.slots, len(SLOT_FEATURES), generator=g),
        "shares": torch.rand(b, t, TINY.groups, generator=g),
        "signals": torch.rand(b, t, TINY.signals, generator=g),
        "spatial": torch.randint(-127, 128, (b, t, 3, 4, 4), generator=g).to(
            torch.int8
        ),
        "actions": torch.rand(b, t, len(ACTION_FEATURES), generator=g),
    }
    return tokens, inputs


def test_null_frames_need_no_button_no_push_and_no_turn():
    frames = 12
    held = np.zeros((frames, len(BUTTON_NAMES)), bool)
    sticks = np.tile(np.r_[stick_rest(), 2100.0, 2100.0], (frames, 1))
    turn = np.zeros((frames, 2))
    held[0, ZR] = True  # a button
    sticks[1, 2] = 3500.0  # the right stick
    turn[2, 0] = 1.0  # the camera turning (its centre bin is ±0.25 px)
    turn[3, 1] = 0.2  # within it
    null = null_frames(held, sticks, turn)
    assert null.tolist() == [False, False, False] + [True] * 9
    assert TURN.encode(np.array([0.2]))[0] == TURN.n // 2
    sticks[6:10, 0] += 1500.0  # a push of 4 frames splits the run
    null = null_frames(held, sticks, turn)
    runs = null_runs(null, 3)
    assert runs.tolist() == [False] * 3 + [True] * 3 + [False] * 4 + [False] * 2
    assert null_runs(null, 2)[10:].all()


def test_latched_buttons_hold_between_their_thresholds():
    probs = np.zeros((6, len(BUTTON_NAMES)), np.float32)
    probs[:, 0] = [0.1, 0.8, 0.5, 0.35, 0.2, 0.9]  # threshold 0.7: off below 0.3
    thresholds = np.full(len(BUTTON_NAMES), 0.7, np.float32)
    held = latched_buttons(probs, thresholds)
    assert held[:, 0].tolist() == [False, True, True, True, False, True]
    assert not held[:, 1:].any()


def test_weights_take_frames_out_of_every_loss():
    torch.manual_seed(0)
    model = build_event_policy(replace(TINY, spatial=0))
    tokens, inputs = tiny_inputs(2, 6)
    del inputs["spatial"]
    t = 6
    zr = torch.zeros(2, t + 1, dtype=torch.bool)
    zr[:, 3:] = True
    batch = inputs | {
        "mask": torch.ones(2, t, dtype=torch.bool),
        "count": torch.ones(2, t + 1, dtype=torch.bool),
        "zr": zr,
        "move": torch.ones(2, t + 1, dtype=torch.bool),
        "push": torch.full((2, t), 16),
        "start": torch.zeros(2, t, dtype=torch.bool),
        "buttons": torch.rand(2, t, len(BUTTON_NAMES)),
        "sticks": torch.full((2, t, 4), 2100.0),
        "gyro": torch.randn(2, t, 3),
        "turn_coef": torch.tensor([[7.7, -0.01, -4.9]] * 2),
    }
    outputs = model.forward_events(tokens, inputs)
    entropy = torch.full((4,), 0.1)
    weight = torch.ones(2, t)
    weight[:, 4:] = 0  # the last two targets left out
    weighted = event_loss(
        outputs, targets(batch), batch | {"weight": weight}, None, entropy
    )
    masked = dict(batch, mask=weight > 0)
    plain = event_loss(outputs, targets(masked), masked, None, entropy)
    for name in (*HAZARDS, "buttons", "sticks", "gyro", "turn", "direction", "total"):
        torch.testing.assert_close(weighted[name], plain[name], equal_nan=True)


def test_spatial_net_starts_at_zero_and_reads_the_packs_int8():
    torch.manual_seed(0)
    net = SpatialNet(4, (3, 4), 16)
    grid = torch.randint(-127, 128, (2, 5, 3, 4, 4)).to(torch.int8)
    assert net(grid).shape == (2, 5, 16) and not net(grid).any()
    with torch.no_grad():
        net.out.weight.normal_(0, 0.1)
    torch.testing.assert_close(net(grid), net(grid.float() / SCALE))
    # The coordinates tell the cells apart: a grid shifted reads otherwise
    assert not torch.allclose(net(grid), net(grid.roll(1, -2)))


def test_basis_keeps_the_largest_directions():
    rng = np.random.default_rng(0)
    x = rng.normal(size=(4000, 6)) * np.array([5.0, 3.0, 1.0, 0.1, 0.1, 0.1])
    basis = fit_basis(x + 2.0, channels=2)
    assert np.abs(basis.components[0]).argmax() == 0
    assert np.abs(basis.components[1]).argmax() == 1
    np.testing.assert_allclose(basis.std, [5.0, 3.0], rtol=0.05)
    assert 0.95 < basis.explained < 1.0
    z = project(
        torch.from_numpy(x[:500] + 2.0).float(),
        *(torch.from_numpy(a) for a in (basis.mean, basis.components, basis.std)),
    )
    np.testing.assert_allclose(z.std(0).numpy(), [1.0, 1.0], rtol=0.1)
    q = quantize(torch.tensor([0.0, 1.0, -10.0]))
    assert q.tolist() == [0, round(SCALE), -127] and q.dtype == torch.int8
    patches = torch.arange(2 * 4 * 6 * 1, dtype=torch.float32).reshape(2, 4, 6, 1)
    cells = pooled(patches, (2, 3))
    assert cells.shape == (2, 2, 3, 1)
    assert cells[0, 0, 0, 0] == patches[0, :2, :2, 0].mean()


def test_pack_rows_repeat_a_short_entrys_last(tmp_path):
    basis = Basis(np.zeros(8, np.float32), np.eye(4, 8, dtype=np.float32), np.ones(4))
    create_pack(tmp_path, {"a/job-00": 3, "b/job-01": 5}, basis, "enc.pt", (3, 4))
    pack = Pack(tmp_path, "r+")
    assert pack.data.shape == (8, 3, 4, 4) and pack.channels == 4
    pack.data[3:8] = np.arange(5, dtype=np.int8)[:, None, None, None]
    pack.data.flush()
    again = Pack(tmp_path)
    assert again.rows("b/job-01", 7).tolist() == [3, 4, 5, 6, 7, 7, 7]
    assert again.data[again.rows("b/job-01", 2)][:, 0, 0, 0].tolist() == [0, 1]
    assert "a/job-00" in again and "c/job-00" not in again
    assert again.done() == set()


def test_event_stream_with_a_grid_is_the_whole_window():
    torch.manual_seed(0)
    model = build_event_policy(TINY).eval()
    with torch.no_grad():
        model.spatial_net.out.weight.normal_(0, 0.1)
    tokens, inputs = tiny_inputs(2, 7, seed=1)
    with torch.no_grad():
        whole = model.forward_events(tokens, inputs)
        blind = model.forward_events(
            tokens, dict(inputs, spatial=inputs["spatial"] * 0)
        )
    assert not torch.allclose(whole["hazards"], blind["hazards"])
    stream = EventStream(model, 2)
    for i in range(7):
        step = stream.step(tokens[:, i], {k: v[:, i] for k, v in inputs.items()})
        torch.testing.assert_close(
            step["hazards"], whole["hazards"][:, i], atol=1e-4, rtol=1e-4
        )


def test_snapshots_and_grids_ride_in_checkpoints(tmp_path):
    from argparse import Namespace

    from agentzero.policy.event_train import save_weights
    from agentzero.policy.events import load_event_policy

    torch.manual_seed(0)
    model = build_event_policy(TINY)
    basis = Basis(
        np.full(384, 0.5, np.float32),
        np.eye(4, 384, dtype=np.float32),
        np.full(4, 2.0, np.float32),
    )
    model.spatial_net.set_basis(basis)
    path = tmp_path / "step3000.pt"
    save_weights(path, model, 3000, 1.0, Namespace(out=tmp_path, steps=24000))
    loaded = load_event_policy(path)
    assert loaded.config.spatial_grid == (3, 4) and loaded.config.spatial == 4
    torch.testing.assert_close(loaded.spatial_net.std, torch.full((4,), 2.0))
    assert "optimizer" not in torch.load(path, weights_only=False)
    patches = torch.zeros(1, 18, 32, 384)
    patches[..., 0] = 2.5  # (2.5 - 0.5) / 2 = 1 standard deviation on the first
    grid = loaded.spatial_net.grid_of(patches, (3, 4))
    assert grid.shape == (1, 3, 4, 4) and (grid[..., 0] == round(SCALE)).all()


def test_event_data_reads_the_grid_from_the_pack(tmp_path):
    from agentzero.policy.event_train import EventData, Track, attach_spatial
    from agentzero.policy.objects import EVERY

    frames = 30
    store = (frames + EVERY - 1) // EVERY
    basis = Basis(np.zeros(8, np.float32), np.eye(4, 8, dtype=np.float32), np.ones(4))
    create_pack(tmp_path, {"v/job-00": store - 2}, basis, "enc.pt", (3, 4))
    pack = Pack(tmp_path, "r+")
    pack.data[:] = np.arange(store - 2, dtype=np.int8)[:, None, None, None]
    pack.data.flush()
    pack = Pack(tmp_path)
    buttons = np.zeros((frames, len(BUTTON_NAMES)), bool)
    sticks = np.tile(np.r_[stick_rest(), 2100.0, 2100.0], (frames, 1)).astype(
        np.float32
    )

    def track():
        return Track(
            name="v/job-00",
            tokens=np.zeros((frames, 8), np.float16),
            count=np.ones(frames, bool),
            buttons=buttons,
            sticks=sticks,
            gyro=np.zeros((frames, 3), np.float32),
            turn_coef=np.zeros(3, np.float32),
            ranges=[(0, frames)],
            events=event_arrays(buttons, sticks),
            features=None,
            raw_zr=buttons[:, ZR].copy(),
        )

    cpu = torch.device("cpu")
    host = EventData(attach_spatial([track()], pack), cpu, cpu, pack)
    windows = np.array([[0, 0], [0, 10]])
    got = host.batch(windows, 12, 4)["spatial"]
    assert got.shape == (2, 12, 3, 4, 4) and got.dtype == torch.int8
    expect = np.minimum((windows[:, 1:] + np.arange(12)) // EVERY, store - 3)
    assert (got[..., 0, 0, 0].numpy() == expect).all()
    whole = host.spatial_pack.read(host.spatial_rows)  # kept whole, as on a GPU
    host.spatial = torch.from_numpy(whole)
    torch.testing.assert_close(host.batch(windows, 12, 4)["spatial"], got)
    assert attach_spatial([replace(track(), name="w/job-00")], pack) == []


def test_turn_scores_read_the_turn_toward_the_nearest_salmonid():
    from agentzero.policy.event_eval import set_streams, truths, turn_scores
    from agentzero.policy.event_train import EventData, Track
    from agentzero.policy.objects import EVERY

    frames = 60
    store = (frames + EVERY - 1) // EVERY
    buttons = np.zeros((frames, len(BUTTON_NAMES)), bool)
    sticks = np.tile(np.r_[stick_rest(), 2100.0, 2100.0], (frames, 1)).astype(
        np.float32
    )
    rng = np.random.default_rng(0)
    side = np.where(np.arange(store) % 2, 0.5, -0.5).astype(np.float16)
    slot_box = np.zeros((store, 2, len(SLOT_FEATURES)), np.float16)
    slot_box[:, 0, 0] = side  # a lesser Salmonid left or right of the crosshair
    slot_box[:, 0, 3] = np.abs(side)
    gyro = np.zeros((frames, 3), np.float32)
    lead = 4
    seen = np.arange(frames) - lead  # the yaw at u turns toward the slot at u - 4
    gyro[:, 2] = np.where(seen >= 0, side[np.maximum(seen, 0) // EVERY], 0)
    gyro[:, 2] += rng.normal(0, 0.01, frames)
    track = Track(
        name="v/job-00",
        tokens=np.zeros((frames, 8), np.float16),
        count=np.ones(frames, bool),
        buttons=buttons,
        sticks=sticks,
        gyro=gyro,
        turn_coef=np.array([8.0, 0.0, -5.0], np.float32),
        ranges=[(0, frames)],
        events=event_arrays(buttons, sticks),
        features={
            "state": np.zeros((store, 4), np.float16),
            "slot_group": np.tile(np.array([0, -1], np.int8), (store, 1)),
            "slot_box": slot_box,
            "shares": np.zeros((store, 1), np.float16),
        },
        raw_zr=buttons[:, ZR].copy(),
    )
    data = EventData([track], torch.device("cpu"))
    streams = set_streams(data, lead)
    mask = truths(data, streams, lead)["mask"]
    u = streams.seen(np.arange(streams.steps[0]))[None] + lead
    truth = np.stack([8.0 * gyro[u[0], 2], -5.0 * gyro[u[0], 1]], -1)[None]
    same = turn_scores(data, streams, lead, truth, mask, ["lesser"])
    assert same["r_x"] > 0.99 and same["aim_frames"] == int(mask.sum())
    assert same["truth"]["toward"] > 3.5 and same["truth"]["aim_r_x"] > 0.99
    for key in ("toward", "aim_r_x", "mean_abs"):
        assert np.isclose(same["policy"][key], same["truth"][key], rtol=1e-5)
    # copying: the turn the frames show (4 frames before) is the side before
    assert same["r_past_x"] < 0.5 and same["truth_r_past_x"] < 0.5
    still = turn_scores(data, streams, lead, truth * 0, mask, ["lesser"])
    assert still["policy"]["toward"] == 0 and np.isnan(still["r_x"])


def test_approach_scores_read_the_moving_while_the_player_closes_in():
    from agentzero.policy.event_eval import approach_scores, set_streams, truths
    from agentzero.policy.event_train import EventData, Track
    from agentzero.policy.objects import EVERY

    frames, lead = 120, 4
    store = frames // EVERY
    buttons = np.zeros((frames, len(BUTTON_NAMES)), bool)
    sticks = np.tile(np.r_[stick_rest(), 2100.0, 2100.0], (frames, 1))
    slot_box = np.zeros((store, 1, len(SLOT_FEATURES)), np.float16)
    slot_box[:, 0, 2] = np.minimum(np.linspace(0.05, 0.4, store), 0.15)  # then still
    track = Track(
        name="v/job-00",
        tokens=np.zeros((frames, 8), np.float16),
        count=np.ones(frames, bool),
        buttons=buttons,
        sticks=sticks.astype(np.float32),
        gyro=np.zeros((frames, 3), np.float32),
        turn_coef=np.array([8.0, 0.0, -5.0], np.float32),
        ranges=[(0, frames)],
        events=event_arrays(buttons, sticks),
        features={
            "state": np.zeros((store, 4), np.float16),
            "slot_group": np.zeros((store, 1), np.int8),  # a golden egg throughout
            "slot_box": slot_box,
            "shares": np.zeros((store, 1), np.float16),
        },
        raw_zr=buttons[:, ZR].copy(),
    )
    data = EventData([track], torch.device("cpu"))
    streams = set_streams(data, lead)
    mask = truths(data, streams, lead)["mask"]
    seen = streams.seen(np.arange(streams.steps[0]))[None]
    truth_moving = (
        seen // EVERY < 8
    )  # the player walks while closing in, the draws always
    moving = np.ones_like(truth_moving)
    out = approach_scores(
        data, streams, lead, ["golden egg"], moving, truth_moving, moving * 0.5, mask
    )
    egg = out["egg"]
    assert 0 < egg["approach_share"] < 1 and egg["frames"] > 0
    assert egg["policy_moving|approach"] == 1 and egg["policy_moving|apart"] == 1
    assert egg["truth_moving|approach"] > egg["truth_moving|apart"]
    assert np.isclose(egg["cosine|approach"], 0.5)
    assert out["salmonid"]["frames"] == 0 and np.isnan(
        out["salmonid"]["approach_share"]
    )


def test_the_live_encoder_makes_the_packs_grid(tmp_path):
    from agentzero.policy.objects import Encoder
    from agentzero.policy.spatial import grid_cells
    from agentzero.state.model import StateConfig, StateEncoder, save_checkpoint

    torch.manual_seed(0)
    config = StateConfig(layers=1, heads=2, context=4, classes=3)
    save_checkpoint(tmp_path / "enc.pt", StateEncoder(config, pretrained=False), 1)
    groups = [{"name": n, "clusters": [i]} for i, n in enumerate(("Chum", "egg", "x"))]
    encoder = Encoder(tmp_path / "enc.pt", groups, torch.device("cpu"))
    net = SpatialNet(4, (9, 16), 8)
    rng = np.random.default_rng(0)
    net.set_basis(
        Basis(
            rng.normal(size=384).astype(np.float32),
            np.linalg.qr(rng.normal(size=(384, 4)))[0].T.astype(np.float32),
            np.full(4, 0.2, np.float32),
        )
    )
    encoder.spatial, encoder.spatial_grid = net, (9, 16)
    g = torch.Generator().manual_seed(1)
    frames = torch.randint(0, 256, (2, 3, 252, 448), generator=g, dtype=torch.uint8)
    live = encoder.live(frames[0])["spatial"]
    cells = grid_cells(encoder.model, frames, torch.device("cpu"))
    stored = quantize(project(cells, net.mean, net.components, net.std))
    assert live.shape == (1, 9, 16, 4) and live.dtype == torch.int8
    assert (live[0].int() - stored[0].int()).abs().max() <= 1  # bfloat16 rounding


def test_combinations_round_trip_and_hold():
    from agentzero.policy.event_eval import bits_of, change_share, fit_joint_hold
    from agentzero.policy.events import ComboSampler, combo_of

    held = np.zeros((4, len(BUTTON_NAMES)), bool)
    buttons = [BUTTON_NAMES.index(n) for n in ("zl", "b", "a", "r")]
    held[1, buttons[0]] = True
    held[2, buttons[1]] = held[2, buttons[3]] = True
    combo = combo_of(held, buttons)
    assert combo.tolist() == [0, 1, 10, 0]
    assert (bits_of(combo, 4) == held[:, buttons]).all()
    rng = np.random.default_rng(0)
    probs = np.tile(np.eye(4)[[2]], (3, 1))  # always combination 2
    drawing = ComboSampler(3, 0.0, min_hold=2, rng=rng)
    first = [drawing.step(probs) for _ in range(5)]
    assert [f.tolist() for f in first[:2]] == [[0, 0, 0]] * 2  # held from rest
    assert all((f == 2).all() for f in first[2:])  # past the min hold, drawn
    drawing.hold = 1.0
    other = np.tile(np.eye(4)[[3]], (3, 1))
    assert all((drawing.step(other) == 2).all() for _ in range(5))  # kept
    # A hold fitted to a truth that changes every tenth frame
    b, t = 6, 2000
    truth = np.repeat(np.arange(t // 10) % 4, 10)[None].repeat(b, 0)
    mask = np.ones((b, t), bool)
    flat = np.full((b, t, 4), 0.25)
    hold = fit_joint_hold(flat, truth, mask)
    from agentzero.policy.event_eval import draw_joint

    got = change_share(draw_joint(flat, hold, seed=1), mask)
    assert abs(got - change_share(truth, mask)) < 0.02


def test_the_joint_head_learns_combinations():
    torch.manual_seed(0)
    config = replace(TINY, spatial=0, joint=("zl", "b", "a", "r"))
    model = build_event_policy(config)
    assert model.joint_head.out_features == 16
    tokens, inputs = tiny_inputs(2, 5)
    del inputs["spatial"]
    t = 5
    batch = inputs | {
        "mask": torch.ones(2, t, dtype=torch.bool),
        "count": torch.ones(2, t + 1, dtype=torch.bool),
        "zr": torch.zeros(2, t + 1, dtype=torch.bool),
        "move": torch.zeros(2, t + 1, dtype=torch.bool),
        "push": torch.full((2, t), -1),
        "start": torch.zeros(2, t, dtype=torch.bool),
        "buttons": torch.zeros(2, t, len(BUTTON_NAMES)),
        "sticks": torch.full((2, t, 4), 2100.0),
        "gyro": torch.zeros(2, t, 3),
        "turn_coef": torch.tensor([[7.7, -0.01, -4.9]] * 2),
        "combo": torch.randint(0, 16, (2, t)),
    }
    outputs = model.forward_events(tokens, inputs)
    losses = event_loss(outputs, targets(batch), batch, None, torch.full((4,), 0.1))
    assert torch.isfinite(losses["joint"]) and losses["joint"] > 2.0  # about ln 16
    losses["total"].backward()
    assert model.joint_head.weight.grad.abs().sum() > 0
    assert build_event_policy(replace(config, joint=())).joint_head is None


def test_combo_scores_read_the_null_share():
    from agentzero.policy.event_eval import combo_scores, main_combo

    held = np.zeros((1, 10, len(BUTTON_NAMES)), bool)
    held[0, :4, BUTTON_NAMES.index("zl")] = True
    held[0, 4:6, ZR] = True
    truth = main_combo(held)
    assert truth[0].tolist() == [2] * 4 + [1] * 2 + [0] * 4
    mask = np.ones((1, 10), bool)
    same = combo_scores(truth, truth, mask)
    assert same["tv"] == 0 and same["none"]["truth"] == 0.4
    nothing = combo_scores(truth, np.zeros_like(truth), mask)
    assert nothing["none"]["policy"] == 1.0 and abs(nothing["tv"] - 0.6) < 1e-9


def test_packs_of_one_basis_read_as_one(tmp_path):
    from agentzero.policy.spatial import Packs, open_packs

    basis = Basis(np.zeros(8, np.float32), np.eye(4, 8, dtype=np.float32), np.ones(4))
    create_pack(tmp_path / "a", {"a/job-00": 3}, basis, "enc.pt", (3, 4))
    create_pack(tmp_path / "b", {"b/job-00": 2, "b/job-01": 2}, basis, "enc.pt", (3, 4))
    for name, value in (("a", 1), ("b", 2)):
        pack = Pack(tmp_path / name, "r+")
        pack.data[:] = value
        pack.data.flush()
    both = open_packs([tmp_path / "a", tmp_path / "b"])
    assert isinstance(both, Packs) and "b/job-01" in both and "c" not in both
    rows = np.concatenate([both.rows("b/job-01", 3), both.rows("a/job-00", 1)])
    assert rows.tolist() == [5, 6, 6, 0]
    assert both.read(rows)[:, 0, 0, 0].tolist() == [2, 2, 2, 1]
    assert isinstance(open_packs(tmp_path / "a"), Pack)


def test_aim_offsets_sum_the_turns_ahead():
    from agentzero.policy.spatial import aim_offsets

    turn = np.zeros((20, 2))
    turn[5:8, 0] = 2.0  # the picture shifts right 2 px a frame on frames 5-7
    aim = aim_offsets(turn, frames=4)
    assert aim.shape == (20, 2)
    assert aim[:8, 0].tolist() == [0.0, -2.0, -4.0, -6.0, -6.0, -4.0, -2.0, 0.0]
    assert np.isnan(aim[-4:]).all() and not np.isnan(aim[:-4]).any()


def test_aim_head_places_the_crosshair_over_the_cells():
    from agentzero.idm.actions import TURN_BINS
    from agentzero.policy.spatial import AimHead

    torch.manual_seed(0)
    head = AimHead(4, (18, 32), 16, TURN_BINS)
    grid = torch.randint(-127, 128, (2, 3, 18, 32, 4)).to(torch.int8)
    out = head(grid, torch.randn(2, 3, 16))
    assert out["aim"].shape == (2, 3, 18 * 32) and out["offset"].shape == (2, 3, 2)
    assert out["turn"].shape == (2, 3, 2, TURN_BINS) and not out["turn"].any()
    target = head.target(torch.tensor([[0.0, 0.0], [40.0, -20.0], [float("nan")] * 2]))
    assert torch.allclose(target[:2].sum(-1), torch.ones(2))
    assert target[2].sum() == 0  # unknown: no target
    centre = (target[0] @ head.offsets).tolist()
    assert abs(centre[0]) < 1e-4 and abs(centre[1]) < 1e-4
    right = (target[1] @ head.offsets).tolist()  # 40 px right, 20 px up: 2 and -1 cells
    assert abs(right[0] - 2.0) < 0.05 and abs(right[1] + 1.0) < 0.05
    pooled = AimHead(4, (18, 32), 16, TURN_BINS, pool=(9, 16))
    assert pooled(grid, torch.randn(2, 3, 16))["aim"].shape == (2, 3, 9 * 16)
    assert pooled.cell_px == (40.0, 40.0)


def test_the_full_grid_and_a_pooled_one_read_into_the_same_width():
    full = SpatialNet(16, (18, 32), 32)
    coarse = SpatialNet(16, (18, 32), 32, pool=(9, 16))
    grid = torch.randint(-127, 128, (2, 5, 18, 32, 16)).to(torch.int8)
    assert full(grid).shape == coarse(grid).shape == (2, 5, 32)
    assert full.down is not None and coarse.down is None
    assert full.norm.normalized_shape == coarse.norm.normalized_shape  # 64 x 5 x 8


def test_the_aim_head_trains_and_streams_with_the_policy():
    torch.manual_seed(0)
    config = replace(TINY, spatial=4, spatial_grid=(18, 32), aim=True)
    model = build_event_policy(config).eval()
    with torch.no_grad():
        model.aim_head.turn.weight.normal_(0, 0.1)
        model.spatial_net.out.weight.normal_(0, 0.1)
    g = torch.Generator().manual_seed(1)
    tokens, inputs = tiny_inputs(2, 6, seed=1)
    inputs["spatial"] = torch.randint(-127, 128, (2, 6, 18, 32, 4), generator=g).to(
        torch.int8
    )
    with torch.no_grad():
        whole = model.forward_events(tokens, inputs)
    assert whole["aim"].shape == (2, 6, 18 * 32) and whole["aim_offset"].shape == (
        2,
        6,
        2,
    )
    stream = EventStream(model, 2)
    for i in range(6):
        step = stream.step(tokens[:, i], {k: v[:, i] for k, v in inputs.items()})
        for key in ("turn", "aim"):
            torch.testing.assert_close(
                step[key], whole[key][:, i], atol=1e-4, rtol=1e-4
            )
    t = 6
    batch = inputs | {
        "mask": torch.ones(2, t, dtype=torch.bool),
        "count": torch.ones(2, t + 1, dtype=torch.bool),
        "zr": torch.zeros(2, t + 1, dtype=torch.bool),
        "move": torch.zeros(2, t + 1, dtype=torch.bool),
        "push": torch.full((2, t), -1),
        "start": torch.zeros(2, t, dtype=torch.bool),
        "buttons": torch.zeros(2, t, len(BUTTON_NAMES)),
        "sticks": torch.full((2, t, 4), 2100.0),
        "gyro": torch.zeros(2, t, 3),
        "turn_coef": torch.tensor([[7.7, -0.01, -4.9]] * 2),
        "aim": torch.randn(2, t, 2) * 40,
    }
    model.train()
    outputs = model.forward_events(tokens, inputs)
    losses = event_loss(
        outputs,
        targets(batch),
        batch,
        None,
        torch.full((4,), 0.1),
        aim_head=model.aim_head,
    )
    assert torch.isfinite(losses["aim"]) and losses["aim"] > 0
    losses["total"].backward()
    assert model.aim_head.query.weight.grad.abs().sum() > 0


def test_features_and_caches_from_several_folders(tmp_path):
    from agentzero.policy.event_train import folders, holder

    (tmp_path / "a" / "v").mkdir(parents=True)
    (tmp_path / "b" / "v").mkdir(parents=True)
    (tmp_path / "b" / "v" / "job-00.npz").write_bytes(b"x")
    (tmp_path / "a" / "v" / "job-01.npz").write_bytes(b"x")
    both = [tmp_path / "a", tmp_path / "b"]
    assert holder(both, "v/job-00.npz") == tmp_path / "b"
    assert holder(both, "v/job-01.npz") == tmp_path / "a"
    assert holder(both, "v/job-02.npz") is None
    assert folders(tmp_path / "a") == [tmp_path / "a"] and folders(None) == []


def test_stillness_augmentation_freezes_spans_to_a_still_screen():
    from agentzero.policy.event_train import EventData, Track
    from agentzero.policy.objects import EVERY

    frames = 60
    store = (frames + EVERY - 1) // EVERY
    buttons = np.zeros((frames, len(BUTTON_NAMES)), bool)
    sticks = np.tile(np.r_[stick_rest(), 2100.0, 2100.0], (frames, 1)).astype(
        np.float32
    )
    sticks[40:, 0] += 1500.0  # a push from frame 40 on: a movement start there
    track = Track(
        name="v/job-00",
        tokens=np.arange(frames, dtype=np.float16)[:, None].repeat(8, 1),
        count=np.ones(frames, bool),
        buttons=buttons,
        sticks=sticks,
        gyro=np.zeros((frames, 3), np.float32),
        turn_coef=np.zeros(3, np.float32),
        ranges=[(0, frames)],
        events=event_arrays(buttons, sticks),
        features={
            "state": np.arange(store, dtype=np.float16)[:, None].repeat(4, 1),
            "slot_group": np.zeros((store, 2), np.int8),
            "slot_box": np.zeros((store, 2, len(SLOT_FEATURES)), np.float16),
            "shares": np.zeros((store, 1), np.float16),
        },
        raw_zr=buttons[:, ZR].copy(),
    )
    cpu = torch.device("cpu")
    data = EventData([track], cpu, cpu, lean=True)

    class Stills:
        data = -np.arange(store, dtype=np.float16)[:, None].repeat(8, 1) - 1

        def __contains__(self, name):
            return True

        def rows(self, name, need):
            return np.minimum(np.arange(need), store - 1)

    data.set_freeze(Stills(), 1.0, (6, 6), 1.0)
    batch = data.batch(np.array([[0, 10]]), 40, 4)
    # targets 14..53: the start at frame 40 is position 26; frozen 21..26
    tokens, state = batch["tokens"][0, :, 0], batch["state"][0, :, 0]
    assert tokens[:21].tolist() == list(range(10, 31))  # real before the span
    held_store = (10 + 20) // EVERY
    assert (tokens[21:27] == -held_store - 1).all()  # the held frame's still token
    assert (state[21:27] == state[20]).all() and tokens[27] == 37  # real after


def test_still_windows_show_each_position_its_own_frame_still():
    from agentzero.policy.event_train import EventData, Track
    from agentzero.policy.objects import EVERY

    frames = 90
    store = (frames + EVERY - 1) // EVERY
    buttons = np.zeros((frames, len(BUTTON_NAMES)), bool)
    sticks = np.tile(np.r_[stick_rest(), 2100.0, 2100.0], (frames, 1)).astype(
        np.float32
    )
    sticks[50:, 0] += 1500.0  # a push from frame 50 on
    track = Track(
        name="v/job-00",
        tokens=np.arange(frames, dtype=np.float16)[:, None].repeat(8, 1),
        count=np.ones(frames, bool),
        buttons=buttons,
        sticks=sticks,
        gyro=np.zeros((frames, 3), np.float32),
        turn_coef=np.zeros(3, np.float32),
        ranges=[(0, frames)],
        events=event_arrays(buttons, sticks),
        features={
            "state": np.arange(store, dtype=np.float16)[:, None].repeat(4, 1),
            "slot_group": np.zeros((store, 2), np.int8),
            "slot_box": np.zeros((store, 2, len(SLOT_FEATURES)), np.float16),
            "shares": np.zeros((store, 1), np.float16),
        },
        raw_zr=buttons[:, ZR].copy(),
        motion=np.ones((frames, 32), np.float16),
    )
    cpu = torch.device("cpu")
    data = EventData([track], cpu, cpu, lean=True)
    windows = np.array([[0, 10], [0, 30]])
    plain = data.batch(windows, 40, 4)

    class Stills:  # every third store frame kept, its still token minus it
        every = 3
        kept = (store + 2) // 3
        data = -np.arange(0, store, 3, dtype=np.float16)[:, None].repeat(8, 1) - 1

        def __contains__(self, name):
            return True

        def rows(self, name, need):
            return np.minimum(np.arange(need) // 3, self.kept - 1)

    data.set_freeze_whole(Stills(), 1.0)
    batch = data.batch(windows, 40, 4)
    assert batch["whole"].all()
    for b, first in enumerate(windows[:, 1]):
        kept = (first + np.arange(40)) // EVERY // 3 * 3  # the kept frame at or before
        assert (batch["tokens"][b, :, 0].numpy() == -kept - 1).all()
        assert (batch["state"][b, :, 0].numpy() == kept).all()  # that frame's state
        assert (batch["motion"][b] == 0).all()
    for key in ("sticks", "buttons", "move", "zr", "mask", "push", "start"):
        torch.testing.assert_close(batch[key], plain[key])  # the targets as they were
    data.set_freeze_whole(Stills(), 0.3)
    many = data.batch(np.tile(windows, (200, 1)), 40, 4)
    assert abs(many["whole"].float().mean().item() - 0.3) < 0.06
    real = torch.nonzero(~many["whole"])[:, 0]  # the others as they were
    torch.testing.assert_close(many["tokens"][real], plain["tokens"][real % 2])


def test_a_still_window_reads_each_position_as_its_frame_alone():
    from agentzero.policy.event_train import window_states

    torch.manual_seed(0)
    model = build_event_policy(replace(TINY, spatial=0, layers=2)).eval()
    with torch.no_grad():  # the inputs' maps start at zero: let them count
        model.state_proj[1].weight.normal_(0, 0.5)
        model.slot_out.weight.normal_(0, 0.5)
    tokens, inputs = tiny_inputs(2, 7, seed=3)
    inputs.pop("spatial")
    with torch.no_grad():
        states = window_states(model, tokens, inputs, torch.tensor([True, False]))
        rest = model.event_states(tokens[1:], {k: v[1:] for k, v in inputs.items()})
        torch.testing.assert_close(states[1], rest[0])  # a real window as it is
        for i in range(7):  # position i: its own frame over a whole window
            repeated = {
                k: v[:1, i : i + 1].expand(1, 7, *v.shape[2:])
                for k, v in inputs.items()
            }
            alike = model.event_states(tokens[:1, i : i + 1].expand(1, 7, -1), repeated)
            torch.testing.assert_close(alike[0, 0], alike[0, -1], atol=1e-5, rtol=1e-5)
            torch.testing.assert_close(states[0, i], alike[0, -1], atol=1e-5, rtol=1e-5)
        assert not torch.allclose(states[0, 0], states[0, 1], atol=1e-3)


def test_decision_windows_hold_their_frames_late_enough():
    from agentzero.policy.event_train import DECISION_CONTEXT, decision_windows

    windows = np.array([[0, f] for f in range(400)] + [[1, f] for f in range(50)])
    frames = {0: np.array([500]), 1: np.array([10])}
    pool = decision_windows(windows, frames, context=240, lead=4)
    firsts = pool[pool[:, 0] == 0, 1]
    # frame 500 at positions 200-239 of the window: firsts 257..296
    assert firsts.min() == 500 - 4 - 239 and firsts.max() == 500 - 4 - DECISION_CONTEXT
    assert not (pool[:, 0] == 1).any()  # frame 10 has no context in any window


def test_noflow_tokens_drop_the_cell_motion_alike_cached_and_live():
    torch.manual_seed(0)
    config = replace(TINY, spatial=0, noflow=True)
    model = build_event_policy(config).eval()
    assert model.flow is not None
    g = torch.Generator().manual_seed(2)
    frames = torch.randint(0, 256, (1, 8, 3, 64, 96), generator=g, dtype=torch.uint8)
    with torch.no_grad():
        live = model.tokens(frames, 5)  # noflow: the flow part of no motion
        model.config.noflow = False
        cached = model.tokens(frames, 5)  # as the token cache keeps them
        motion = model.flow.motion(frames[:, -4:])[
            :, 1:
        ]  # each output frame since the one before
        model.config.noflow = True
        fixed = model.input_tokens(cached, motion)
    torch.testing.assert_close(fixed, live, atol=1e-4, rtol=1e-4)
    still = replace(TINY, spatial=0)
    assert build_event_policy(still).input_tokens(cached, None) is cached


def test_approaches_follow_a_thing_that_grows():
    from agentzero.policy.event_eval import APPROACH_STORE, approaches

    k = 40
    slot_group = np.full((k, 2), -1, np.int8)
    slot_box = np.zeros((k, 2, len(SLOT_FEATURES)), np.float16)
    slot_group[:, 0] = 0  # an egg drifting right and growing (closing in)
    slot_box[:, 0, 0] = np.linspace(0.1, 0.3, k)
    slot_box[:, 0, 2] = np.linspace(0.05, 0.2, k)
    slot_group[25:, 1] = 1  # a Salmonid from frame 25 on, not growing
    slot_box[25:, 1, 2] = 0.1
    features = {"slot_group": slot_group, "slot_box": slot_box}
    names = ["golden egg", "Cohock", "hair of cohock", "power egg"]
    seen, approach = approaches(features, names, ("golden egg",))
    assert seen.all() and approach[: k - APPROACH_STORE].all()
    assert not approach[k - APPROACH_STORE :].any()  # too near the end to tell
    seen_s, approach_s = approaches(features, names, ("lesser",))
    assert seen_s[25:].all() and not seen_s[:25].any() and not approach_s.any()
    slot_group[25:, 1] = 1  # a Salmonid growing, read as its hair now and then,
    slot_box[25:, 1, 2] = np.linspace(0.1, 0.2, k - 25)  # and lost for two frames
    slot_group[28:35:3, 1] = 2
    slot_group[31:33, 1] = -1
    seen_s, approach_s = approaches(features, names, ("lesser",))
    assert approach_s[25 : k - APPROACH_STORE].all()
    slot_group[29:32, 1] = -1  # three in a row: lost
    assert not approaches(features, names, ("lesser",))[1][25:29].any()
    power = approaches(features, names, ("golden egg",))  # a power egg is no target
    slot_group[:, 0] = 3
    assert not approaches(features, names, ("golden egg",))[0].any() and power[0].all()


def test_experts_route_each_frame_by_its_weapon_and_stream_alike(tmp_path):
    from argparse import Namespace

    from agentzero.policy.event_train import save_weights
    from agentzero.policy.events import WEAPON_CLASSES, load_event_policy

    torch.manual_seed(0)
    plain = build_event_policy(TINY).eval()
    model = build_event_policy(replace(TINY, experts=WEAPON_CLASSES)).eval()
    missing, unexpected = model.load_state_dict(plain.state_dict(), strict=False)
    assert not unexpected and all(k.startswith("experts.") for k in missing)
    tokens, inputs = tiny_inputs(2, 7, seed=1)
    weapon = torch.tensor([[0, 0, 1, 1, -1, 2, 2], [3, 3, 3, -1, -1, 0, 0]])
    routed = dict(inputs, weapon=weapon)
    with torch.no_grad():
        same = model.forward_events(tokens, routed)["hazards"]
        trunk = plain.forward_events(tokens, inputs)["hazards"]
        torch.testing.assert_close(same, trunk)  # the experts start at zero
        model.experts[1][-1].weight.normal_(0, 0.5)  # the blasters' expert learns
        moved = model.forward_events(tokens, routed)["hazards"]
    changed = ~torch.isclose(moved, trunk).all(-1)
    assert changed[0, 2:4].all() and not changed[0, :2].any()  # its frames alone
    assert not changed[0, 4:].any() and not changed[1].any()
    stream = EventStream(model, 2)
    for i in range(7):
        step = stream.step(
            tokens[:, i], {k: v[:, i] for k, v in routed.items()}, every_head=i % 2
        )
        torch.testing.assert_close(step["hazards"], moved[:, i], atol=1e-4, rtol=1e-4)
    path = tmp_path / "experts.pt"
    save_weights(path, model, 1, 0.0, Namespace())
    back = load_event_policy(path)
    assert back.config.experts == WEAPON_CLASSES
    with torch.no_grad():
        torch.testing.assert_close(
            back.forward_events(tokens, routed)["hazards"], moved
        )


def test_weapon_frames_follow_the_waves(tmp_path):
    import json

    from agentzero.policy.event_train import (
        FPS,
        corpus_times,
        wave_weapons,
        weapon_frames,
    )

    def row(job, start, cls, confidence=0.9):
        return {
            "job": job,
            "start_s": start,
            "end_s": start + 100.0,
            "weapon": {"class": cls, "confidence": confidence},
        }

    path = tmp_path / "waves.json"
    rows = [
        row("v/job-00", 130.0, "Blaster"),
        row("v/job-00", 10.0, "Shooter"),  # the rows in any order
        row("v/job-00", 250.0, "Roller", confidence=0.2),  # not sure: none
        row("v/job-00", 370.0, None),  # unread
    ]
    path.write_text(json.dumps({"rows": rows}))
    waves = wave_weapons(path)["v/job-00"]
    assert [(s, k) for s, _, k in waves] == [
        (10.0, 0),
        (130.0, 1),
        (250.0, -1),
        (370.0, -1),
    ]
    frames = int(480 * FPS)
    times_true = 7.0 + np.arange(frames) / FPS  # the job starts 7 s into its video
    in_wave = np.zeros(frames, bool)
    for start, end, _ in waves:
        in_wave |= (times_true >= start) & (times_true < end)
    times = corpus_times(in_wave, waves)
    np.testing.assert_allclose(times, times_true, atol=1 / FPS)
    weapon = weapon_frames(waves, times, frames)
    first = int(np.argmax(in_wave))
    assert (
        weapon[: first + int(120 * FPS)] == 0
    ).all()  # the first wave's, before it too
    assert (weapon[first + int(120 * FPS) : first + int(240 * FPS)] == 1).all()
    assert (weapon[first + int(240 * FPS) :] == -1).all()
    assert (weapon_frames([], times, frames) == -1).all()
    shifted = np.roll(in_wave, 900)  # another table of waves: no weapons
    assert corpus_times(shifted, waves) is None
    assert (weapon_frames(waves, None, frames) == -1).all()


def test_event_data_hands_the_weapon_of_the_frame_seen():
    from agentzero.policy.event_train import EventData, Track, model_inputs

    frames = 30
    buttons = np.zeros((frames, len(BUTTON_NAMES)), bool)
    sticks = np.tile(np.r_[stick_rest(), 2100.0, 2100.0], (frames, 1)).astype(
        np.float32
    )

    def track(name, weapon):
        return Track(
            name=name,
            tokens=np.zeros((frames, 8), np.float16),
            count=np.ones(frames, bool),
            buttons=buttons,
            sticks=sticks,
            gyro=np.zeros((frames, 3), np.float32),
            turn_coef=np.zeros(3, np.float32),
            ranges=[(0, frames)],
            events=event_arrays(buttons, sticks),
            features=None,
            raw_zr=buttons[:, ZR].copy(),
            weapon=weapon,
        )

    cpu = torch.device("cpu")
    weapon = np.repeat(np.array([2, 5, -1], np.int8), 10)
    data = EventData(
        [track("v/job-00", weapon), track("w/job-00", None)], cpu, cpu, lean=True
    )
    batch = data.batch(np.array([[0, 5], [1, 0]]), 12, 4)
    got = model_inputs(batch)["weapon"]
    assert got.dtype == torch.long
    assert got[0].tolist() == weapon[5:17].tolist()  # the frames seen, not the targets
    assert (got[1] == -1).all()  # a track without its waves read: none
