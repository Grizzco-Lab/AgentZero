"""The standstill probe (:mod:`agentzero.policy.standstill`) on synthetic
tracks and a tiny policy: no GPU, no dataset."""

from dataclasses import replace

import numpy as np
import torch

from agentzero.data.controller import BUTTON_NAMES
from agentzero.idm.actions import stick_rest
from agentzero.policy.event_train import EventData, Track, auc
from agentzero.policy.events import EventConfig, build_event_policy, event_arrays
from agentzero.policy.model import HISTORY
from agentzero.policy.objects import EVERY, SLOT_FEATURES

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
"""An event policy small enough for the CPU (no grid)."""

GROUPS = ["golden egg", "Cohock", "basket"]
"""The tracks' groups: targets 1 (egg), 3 (Salmonid) and 2 (basket)."""


def synthetic(frames: int, seed: int = 0) -> Track:
    """A track at rest throughout, with random tokens and features (a
    golden egg half a screen right of the crosshair on every store frame)."""
    rng = np.random.default_rng(seed)
    store = (frames + EVERY - 1) // EVERY
    buttons = np.zeros((frames, len(BUTTON_NAMES)), bool)
    sticks = np.tile(np.r_[stick_rest(), 2100.0, 2100.0], (frames, 1)).astype(
        np.float32
    )
    slot_group = np.full((store, TINY.slots), -1, np.int8)
    slot_group[:, 0] = 0
    slot_box = np.zeros((store, TINY.slots, len(SLOT_FEATURES)), np.float16)
    slot_box[:, 0] = (0.5, 0.0, 0.1, 0.5, 0.9)
    return Track(
        name="v/job-00",
        tokens=rng.normal(size=(frames, TINY.d_model)).astype(np.float16),
        count=np.ones(frames, bool),
        buttons=buttons,
        sticks=sticks,
        gyro=np.zeros((frames, 3), np.float32),
        turn_coef=np.array([8.0, 0.0, -5.0], np.float32),
        ranges=[(0, frames)],
        events=event_arrays(buttons, sticks),
        features={
            "state": rng.normal(size=(store, TINY.state)).astype(np.float16),
            "slot_group": slot_group,
            "slot_box": slot_box,
            "shares": rng.random((store, TINY.groups)).astype(np.float16),
            "signals": rng.random((store, 1)).astype(np.float16),
        },
        raw_zr=buttons[:, 0].copy(),
    )


def with_events(t: Track) -> Track:
    t.events = event_arrays(t.buttons, t.sticks)
    return t


def test_moments_read_the_players_starts_stops_and_turns():
    from agentzero.policy.standstill import candidates

    t = synthetic(400)
    t.sticks[100:160, 0] += 1500.0  # pushes right: moving 100-159 and from 250
    t.sticks[250:, 0] += 1500.0
    t.buttons[120:130, BUTTON_NAMES.index("zr")] = True
    t.gyro[200:215, 2] = -1.0  # the picture shifts 8 px left a frame: the crosshair
    # goes 120 px right, toward the egg 160 px right of it
    data = EventData([with_events(t)], torch.device("cpu"))
    found = candidates(data, GROUPS, lead=4, context=8)
    at = {int(s): i for i, s in enumerate(found["seen"])}
    assert min(at) == 7 and max(at) == 400 - 4 - 30
    assert 99 not in at  # rest at 99, moving from 100: neither
    motions = {60: 1, 80: 0, 120: 2, 140: 2}  # stay, start (at 100), moving
    for seen, motion in motions.items():
        assert found["motion"][at[seen]] == motion
    assert found["start"][at[80]] and not found["start"][at[60]]
    assert found["stop"][at[140]] and not found["stop"][at[120]]  # stops at 160
    assert found["zr_free"][at[110]] and found["zr_start"][at[110]]
    assert not found["zr_free"][at[122]] and not found["zr_start"][at[60]]
    assert found["target"][at[196]] == 1 and found["aim"][at[196]]
    np.testing.assert_allclose(found["where"][at[196]], [160.0, 0.0])
    np.testing.assert_allclose(found["turn"][at[196]], [-8.0, 0.0])
    assert found["turn_label"][at[196]] == 0  # toward
    assert found["turn_label"][at[60]] == 1  # no turn: other
    np.testing.assert_allclose(found["push"][at[80]], [1500.0, 0.0])
    assert np.isnan(found["push"][at[60]]).all()


def test_moment_weights_give_back_the_sets_shares():
    from agentzero.policy.standstill import candidates, moments, readings

    t = synthetic(900, seed=1)
    for a in (100, 300, 330, 600, 700):  # pushes of 20 frames
        t.sticks[a : a + 20, 0] += 1500.0
    data = EventData([with_events(t)], torch.device("cpu"))
    found = candidates(data, GROUPS, 4, 8)
    m = moments(data, GROUPS, 4, 8, per_cell=5, seed=3)
    assert len(m["seen"]) < len(found["seen"])
    assert (np.diff(m["seen"]) > 0).all()  # in order
    still = found["motion"] <= 1
    share = found["start"][still].mean()
    assert np.isclose(readings(m)["still"]["move"], share)
    assert m["population"].sum() == len(found["seen"])


def test_contexts_freeze_the_picture_and_hold_the_scene():
    from agentzero.policy.standstill import HELD, context_heads, context_inputs

    torch.manual_seed(0)
    model = build_event_policy(TINY).eval()
    with torch.no_grad():  # the inputs' maps start at zero: let them count
        for layer in (model.state_proj[1], model.slot_out, model.share_proj):
            layer.weight.normal_(0, 0.5)
    t = synthetic(200, seed=2)
    a, b = 60, 150  # alike at frame t, unlike before it
    t.tokens[b] = t.tokens[a]
    for key in ("state", "shares", "signals", "slot_box", "slot_group"):
        t.features[key][b // EVERY] = t.features[key][a // EVERY]
    data = EventData([t], torch.device("cpu"))
    windows = np.array([[0, a - TINY.context + 1], [0, b - TINY.context + 1]])
    batch = data.batch(windows, TINY.context, TINY.lead)
    still = torch.randn(2, TINY.d_model)
    real, _ = context_inputs(model, batch, still, "real")
    torch.testing.assert_close(real, batch["tokens"])
    frozen, kept = context_inputs(model, batch, still, "frozen_all")
    assert (frozen == still[:, None].half()).all()
    torch.testing.assert_close(kept["state"], batch["state"])
    frozen, held = context_inputs(model, batch, still, "held")
    for name in HELD:
        if name in held:
            torch.testing.assert_close(
                held[name], held[name][:, -1:].expand_as(held[name])
            )
    m = {"track": np.array([0, 0]), "seen": np.array([a, b])}
    same = torch.stack([still[0], still[0]])
    heads = {
        c: context_heads(model, data, m, same, c)
        for c in ("real", "frozen_all", "held")
    }
    np.testing.assert_allclose(
        heads["held"]["hazards"][0], heads["held"]["hazards"][1], atol=1e-3
    )
    for c in ("real", "frozen_all"):  # the window before frame t still counts
        assert not np.allclose(
            heads[c]["hazards"][0], heads[c]["hazards"][1], atol=1e-3
        )
    assert heads["real"]["direction"].shape == (2, 32)
    assert heads["real"]["turn"].shape == (2, 2)


def test_within_is_the_decoders_draw_held_for_a_second():
    from agentzero.policy.actions import ButtonSampler
    from agentzero.policy.standstill import within

    h = np.array([0.001, 0.02, 0.3])
    np.testing.assert_allclose(within(h, 1.0, frames=1), h)
    np.testing.assert_allclose(within(h, 1.0, frames=30), 1 - (1 - h) ** 30)
    for scale in (0.7, 1.6):
        drawn, _ = ButtonSampler([0.5] * 3, [scale] * 3, [1.0] * 3, 1.0).hazards(h)
        np.testing.assert_allclose(within(h, scale, frames=1), drawn)
        np.testing.assert_allclose(within(h, scale), 1 - (1 - drawn) ** 30)


def test_weighted_scores_match_their_plain_forms():
    from agentzero.policy.standstill import wauc, wmean, wpearson

    rng = np.random.default_rng(0)
    x, y = rng.normal(size=200), rng.normal(size=200)
    y = y + x
    label = rng.random(200) < 0.4
    ones, everything = np.ones(200), np.ones(200, bool)
    assert np.isclose(wpearson(x, y, ones, everything), np.corrcoef(x, y)[0, 1])
    assert np.isclose(wauc(x, label, ones, everything), auc(x, label))
    # a weight of 2 counts a moment twice
    twice = np.r_[np.full(50, 2.0), np.ones(150)]
    copies = np.r_[np.arange(50), np.arange(200)]
    assert np.isclose(wmean(x, twice, everything), x[copies].mean())
    assert np.isclose(
        wpearson(x, y, twice, everything), np.corrcoef(x[copies], y[copies])[0, 1]
    )
    assert np.isclose(wauc(x, label, twice, everything), auc(x[copies], label[copies]))
    assert np.isnan(wmean(x, ones, np.zeros(200, bool)))


def test_readings_point_the_direction_and_the_turn():
    from agentzero.idm.actions import stick_class_vectors
    from agentzero.policy.standstill import group_readings, policy_readings

    right = int(np.argmax(stick_class_vectors()[1:17, 0]))  # partial, to the right
    direction = np.zeros((3, 32))
    direction[:, right] = 1.0
    toward, away = [-2.0, 0.0], [1.0, 0.0]  # the target lies to the right
    m = {
        "motion": np.array([0, 0, 1]),  # start, start, stay
        "start": np.array([True, True, False]),
        "stop": np.zeros(3, bool),
        "zr_free": np.ones(3, bool),
        "zr_start": np.zeros(3, bool),
        "push": np.array([[900.0, 0.0], [0.0, 900.0], [np.nan, np.nan]]),
        "where": np.array([[100.0, 0.0], [100.0, 0.0], [0.0, 50.0]]),
        "aim": np.ones(3, bool),
        "turn": np.array([toward, away, [0.0, -1.0]]),  # the last toward, down
        "weight": np.ones(3),
    }
    heads = {
        "hazards": np.full((3, 4), 0.01),
        "direction": direction,
        "turn": np.array([[-1.0, 0.0], [-1.0, 0.0], [0.0, 1.0]]),  # the last away
    }
    scales = dict.fromkeys(("zr_on", "zr_off", "move_on", "move_off"), 1.0)
    policy = policy_readings(heads, m, scales)
    np.testing.assert_allclose(policy["cos"][:2], [1.0, 0.0], atol=1e-9)
    assert np.isnan(policy["cos"][2])
    everything = np.ones(3, bool)
    player = group_readings(m, everything)
    assert np.isclose(player["move"], 2 / 3)
    assert np.isclose(player["toward_share"], 2 / 3)
    assert np.isclose(player["toward"], (2.0 - 1.0 + 1.0) / 3)
    assert np.isclose(player["cos"], np.sqrt(0.5))  # always pushing their mean way
    row = group_readings(m, everything, policy)
    assert np.isclose(row["toward"], (1.0 + 1.0 - 1.0) / 3)
    assert np.isclose(row["move"], 1 - 0.99**30) and np.isclose(row["cos"], 0.5)
    assert row["move_auc"] == 0.5  # alike hazards tell starts from stays by chance


def test_still_tokens_are_the_parts_on_copies_of_the_picture(monkeypatch):
    from agentzero.policy import standstill

    torch.manual_seed(0)
    model = build_event_policy(replace(TINY, state=0, slots=0, signals=0)).eval()
    g = torch.Generator().manual_seed(1)
    video = torch.randint(
        0, 256, (60, 3, TINY.height, TINY.width), generator=g, dtype=torch.uint8
    )
    monkeypatch.setattr(
        standstill,
        "frame_reader",
        lambda data, name, h, w: lambda index: video[np.asarray(index)],
    )
    t = synthetic(60, seed=4)
    seen = np.array([20, 41])
    with torch.no_grad():  # the token cache's tokens of those frames: the true clips'
        for s in seen:
            clip = video[s - HISTORY : s + 1][None]
            t.tokens[s] = model.tokens(clip, HISTORY)[0, -1].numpy()
    data = EventData([t], torch.device("cpu"))
    m = {"track": np.zeros(2, np.int64), "seen": seen}
    out, check = standstill.still_tokens(model, data, m)
    with torch.no_grad():
        for i, s in enumerate(seen):
            copies = video[s][None, None].expand(1, HISTORY + 1, -1, -1, -1)
            want = model.tokens(copies.contiguous(), HISTORY)[0, -1]
            torch.testing.assert_close(out[i].float(), want, atol=1e-2, rtol=1e-2)
    assert len(check) == 2 and (check > 0.999).all()


def test_draw_cosines_are_the_samplers_starts():
    from agentzero.policy.actions import StickSampler
    from agentzero.policy.events import PUSH_GRID
    from agentzero.policy.standstill import draw_cosines

    rng = np.random.default_rng(0)
    direction = rng.dirichlet(np.full(32, 0.3), size=3)
    push = np.array([[900.0, 300.0], [-500.0, 800.0], [0.0, -900.0]])
    want = draw_cosines(direction, push)
    rest = stick_rest()
    for k in range(3):  # a push started at once, many times over
        sampler = StickSampler(press=1e9, release=1e-9, rng=np.random.default_rng(k))
        joint = (direction[k] @ PUSH_GRID.reshape(32, -1)).reshape(PUSH_GRID.shape[1:])
        cos = []
        for _ in range(3000):
            sampler.reset()
            way = sampler.step(joint) - rest
            cos.append(way @ push[k] / np.linalg.norm(way) / np.linalg.norm(push[k]))
        assert abs(np.mean(cos) - want[k]) < 0.03


def test_kept_heads_stay_beside_a_new_runs_on_the_same_moments(tmp_path):
    from agentzero.policy.standstill import kept_heads

    m = {"track": np.zeros(3, np.int64), "seen": np.arange(3), "weight": np.ones(3)}
    path = tmp_path / "azu_test.npz"
    assert kept_heads(path, m) == {}
    heads = np.full((3, 4), 0.5, np.float16)
    np.savez(
        path, **{f"moment_{k}": v for k, v in m.items()}, **{"ev5:real:hazards": heads}
    )
    kept = kept_heads(path, m)
    assert list(kept) == ["ev5:real:hazards"]
    np.testing.assert_array_equal(kept["ev5:real:hazards"], heads)
    other = dict(m, seen=np.arange(1, 4))
    assert kept_heads(path, other) == {}
