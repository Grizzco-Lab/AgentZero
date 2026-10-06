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
        assert same["policy"][key] == same["truth"][key]
    still = turn_scores(data, streams, lead, truth * 0, mask, ["lesser"])
    assert still["policy"]["toward"] == 0 and np.isnan(still["r_x"])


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
