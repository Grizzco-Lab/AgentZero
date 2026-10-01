"""The state encoder: its signals, targets, store and model."""

import json
import subprocess

import numpy as np
import pytest
import torch

from agentzero.state import probe, signals, targets
from agentzero.state.model import StateConfig, StateEncoder, state_loss


def synthetic_picture(
    team_rgb=(230, 40, 20),
    badges=(True, False, False, True),
    down=(False, False, True, False),
):
    """A 720p frame with a HUD corner: four icons in the team's colour (a
    down one dark gray), golden egg badges under some, and a teal ink pool
    at the bottom."""
    pic = np.full((720, 1280, 3), (90, 90, 90), np.uint8)
    top, bottom = signals.ICON_ROWS
    for i, x in enumerate(signals.ICON_X):
        colour = (60, 60, 60) if down[i] else team_rgb
        pic[top - 6 : bottom + 6, x - 18 : x + 18] = colour
    by0, by1 = signals.BADGE_ROWS
    for i, x in enumerate(signals.BADGE_X):
        if badges[i]:
            pic[by0 + 2 : by1 - 2, x - 7 : x + 7] = (250, 230, 20)
    pic[500:700, 200:900] = (20, 170, 150)  # enemy ink (teal)
    pic[600:720, 1000:1280] = team_rgb  # the team's ink
    return pic


def test_badges_and_icons():
    pic = synthetic_picture()
    on = signals.badges(pic) > signals.BADGE_ON
    assert on.tolist() == [True, False, False, True]
    assert signals.icon_states(pic) == [1, 1, 0, 1]


def test_team_hue_and_ink_map():
    pic = synthetic_picture()
    hue = signals.team_hue(pic)
    assert abs(((hue + 180) % 360) - 180) < 15  # red, either side of 0
    small = signals.small(pic)
    ink = signals.ink_map(small, hue)
    assert ink.shape == (*signals.GRID, 2)
    # the pool is enemy ink, the corner the team's; the gray background neither
    assert ink[14, 10, 1] > 200 and ink[14, 10, 0] == 0
    assert ink[17, 30, 0] > 200 and ink[17, 30, 1] == 0
    assert ink[5, 5].max() == 0
    assert signals.ink_map(small, float("nan"))[..., 0].max() == 0


def test_circular_median():
    assert (
        abs(signals.circular_median(np.array([350.0, 10.0, 5.0, 355.0])) - 0.0) < 1e-6
        or abs(signals.circular_median(np.array([350.0, 10.0, 5.0, 355.0])) - 360.0)
        < 1e-6
    )
    assert abs(signals.circular_median(np.array([170.0, 190.0])) - 180.0) < 1e-6


def test_own_icon_from_throws():
    badge = np.zeros((100, 4), np.float32)
    throws = np.array([20, 40, 60, 80, 95])
    for t in throws[:-1]:
        badge[t - 8 : t, 2] = 0.5  # the third icon carries before each throw
    badge[:, 0] = 0.5  # the first never drops
    own, drop = signals.own_icon(badge, throws)
    assert own == 2
    assert drop[2] == pytest.approx(0.8) and drop[0] == 0
    assert signals.own_icon(badge, throws[:3])[0] is None  # too few throws


def test_throws_of_merges_mashing():
    pressed = np.zeros(100, bool)
    pressed[[10, 11, 15, 16, 20, 60, 61]] = True
    assert signals.throws_of(pressed).tolist() == [10, 60]
    assert signals.throws_of(np.zeros(5, bool)).tolist() == []


def test_within_and_onsets():
    event = np.zeros(20, bool)
    event[10] = True
    soon = targets.within(event, 3)
    assert soon[6] == 0 and soon[7] == 1 and soon[9] == 1 and soon[10] == 0
    assert np.isnan(soon[17:]).all()
    flag = np.array([np.nan, 0, 1, 1, 0, 1], np.float32)
    assert targets.onsets(flag).tolist() == [False, False, True, False, False, True]


def test_confirmed_down():
    state = np.array([1, 1, 0, 1, 0, 0, 0, 0, 0, 0, 1, 1, 0, 1, 1, 1, 1, 1, 1, 1])
    down = targets.confirmed_down(state)
    assert down[2] and down[4] and not down[12]


def test_entry_targets(tmp_path):
    k = 120
    t_s = np.arange(k) / 10
    icon = np.ones((k, 4), np.int8)
    icon[60:75, 1] = 0  # the recorder (icon 1) goes down for 1.5 s
    badge = np.zeros((k, 4), np.float16)
    badge[20:30, 1] = 0.5  # carries an egg for a second
    delivered = np.full(k, 3, np.int16)
    delivered[31:] = 4
    np.savez(
        tmp_path / "signals.npz",
        t_s=t_s.astype(np.float32),
        timer=np.full(k, -1, np.int16),
        wave=np.full(k, 1, np.int16),
        delivered=delivered,
        quota=np.full(k, 25, np.int16),
        alive=np.full(k, 4, np.int8),
        hud_seen=np.ones(k, bool),
        icon=icon,
        badge=badge,
        prompt=np.zeros(k, np.float16),
        team_hue=np.zeros(k, np.float32),
    )
    (tmp_path / "meta.json").write_text(
        json.dumps({"waves": [{"wave": 1, "start_s": 2.0, "end_s": 10.0}]})
    )
    out = targets.entry_targets(tmp_path, 1)
    assert out["egg_in_hand"][25] == 1 and out["egg_in_hand"][40] == 0
    assert (
        out["pickup_2s"][5] == 1 and out["pickup_2s"][25] == 0
    )  # the pickup at frame 20
    assert out["own_down"][62] == 1 and out["own_down"][50] == 0
    assert out["death_3s"][40] == 1 and out["death_3s"][20] == 0
    assert out["delivery_5s"][0] == 1 and out["delivery_5s"][35] == 0
    assert (
        out["timer"][20] == pytest.approx(1.0)
        and np.isnan(out["timer"][0])
        and out["timer"][100] == pytest.approx(0.92)
    )
    assert out["eggs"][50] == pytest.approx(4 / 25)
    assert np.isnan(targets.entry_targets(tmp_path, None)["egg_in_hand"]).all()
    assert set(out) == set(targets.STATE_KEYS) | set(targets.EVENT_KEYS) | set(
        targets.WEIGHT_KEYS
    )
    assert np.isnan(out["ink_level"]).all() and (out["ink_level_weight"] == 0).all()


def test_model_forward_and_loss():
    config = StateConfig(layers=1, heads=2, context=4)
    model = StateEncoder(config, pretrained=False).eval()
    frames = torch.randint(0, 255, (1, 3, 3, 252, 448), dtype=torch.uint8)
    with torch.no_grad():
        out = model(frames)
    assert out["ink"].shape == (1, 3, 18, 32, 2)
    assert out["state"].shape == (1, 3, 384) and out["cells"].shape == (1, 3, 16, 384)
    assert out["alive"].shape == (1, 3, 5) and out["egg_in_hand"].shape == (1, 3)
    tg = {
        name: torch.full((1, 3), float("nan"))
        for name in targets.STATE_KEYS + targets.EVENT_KEYS
    }
    tg["egg_in_hand"][0, 1] = 1.0
    tg["alive"][0, 2] = 3.0
    loss, parts = state_loss(out, tg, torch.zeros((1, 3, 18, 32, 2), dtype=torch.uint8))
    assert torch.isfinite(loss)
    assert parts["timer"] == 0 and parts["egg_in_hand"] > 0 and parts["alive"] > 0


def test_model_is_causal():
    config = StateConfig(layers=1, heads=2, context=4)
    model = StateEncoder(config, pretrained=False).eval()
    frames = torch.randint(0, 255, (1, 3, 3, 252, 448), dtype=torch.uint8)
    other = frames.clone()
    other[:, -1] = torch.randint(0, 255, other[:, -1].shape, dtype=torch.uint8)
    with torch.no_grad():
        a, b = model(frames)["state"], model(other)["state"]
    assert torch.allclose(a[:, :2], b[:, :2], atol=1e-4)
    assert not torch.allclose(a[:, 2], b[:, 2], atol=1e-4)


@pytest.mark.skipif(
    subprocess.run(["ffmpeg", "-version"], capture_output=True, check=False).returncode
    != 0,
    reason="no ffmpeg",
)
def test_store_build_on_synthetic_frames(tmp_path, monkeypatch):
    """A tiny entry from synthetic frames: the frames file, the signals and
    the ink pass (the HUD reader replaced by empty readings)."""
    from agentzero.state import store

    monkeypatch.setattr(
        store,
        "read_hud",
        lambda clip, binary=None: (
            [{"t": 0.0, "timer": None, "wave": None, "eggs": None}] * 40
        ),
    )
    pic = synthetic_picture()

    def get_frames(index):
        return np.stack([pic] * len(index))

    job = {"waves": [{"wave": 1, "start_s": 0.0, "end_s": 3.0, "extra": False}]}
    out = tmp_path / "job-00"
    meta = store.build(get_frames, 40, np.arange(40) / 10, job, out)
    assert (out / "frames.mp4").is_file() and meta["frames"] == 40
    sig = np.load(out / "signals.npz")
    assert sig["icon"].tolist()[0] == [1, 1, 0, 1]
    assert (sig["badge"][:, 0] > signals.BADGE_ON).all()
    assert abs(((sig["team_hue"][0] + 180) % 360) - 180) < 15
    store.ink_pass(out)
    ink = np.load(out / "ink.npz")["ink"]
    assert ink.shape == (40, 18, 32, 2) and ink[0, 14, 10, 1] > 150


def test_probe_starts_and_stops():
    pressed = np.zeros(200, bool)
    pressed[100:130] = True  # one hold of a second
    t = np.array([50, 90, 99, 110, 114, 125, 140])
    starts = probe.starts(pressed, t)
    assert starts[0] == 0 and starts[1] == 1 and starts[2] == 1
    assert (
        np.isnan(starts[3]) and np.isnan(starts[4]) and np.isnan(starts[6])
    )  # held within the second before
    stops = probe.stops(pressed, t)
    assert np.isnan(stops[0]) and np.isnan(stops[3])  # not held long enough
    assert (
        stops[5] == 1 and stops[4] == 0
    )  # at 114 the hold goes on past 0.5 s, at 125 it ends


def test_objectness_keep_cover_and_load(tmp_path):
    from agentzero.state import objectness

    h, w = signals.FRAME
    masks = np.zeros((4, 3, h, w), bool)
    masks[0, 1, 20:60, 30:90] = True  # a thing, scored best of its prompt's three
    masks[1, 0] = True  # the ground: too large
    masks[2, 2, 0:3, 0:3] = True  # noise: too small, and on the edge
    masks[3, 0, 0:40, 100:160] = True  # cut by the frame's edge
    scores = np.array(
        [[0.1, 0.9, 0.2], [0.95, 0.1, 0.1], [0.1, 0.1, 0.9], [0.95, 0.1, 0.1]]
    )
    union = objectness.keep(masks, scores)
    assert union[30, 50] and not union[200, 300] and not union[1, 1]
    assert not union[20, 130]
    cover = objectness.cover(union)
    assert cover.shape == signals.GRID and cover[2, 3] > 200 and cover[10, 10] == 0
    np.savez(
        tmp_path / "objects.npz", objects=np.stack([cover, cover]), every=np.array(5)
    )
    maps = objectness.load_objects(tmp_path, 12)
    assert maps.shape == (12, *signals.GRID)
    assert np.isnan(maps[1]).all() and not np.isnan(maps[0, 10:]).any()
    assert not np.isnan(maps[5, 10:]).any() and np.isnan(maps[0, 0, 0])  # the HUD
    assert np.isnan(maps[10]).all()  # only two maps were saved
    assert objectness.load_objects(tmp_path / "none", 12) is None
    assert len(objectness.grid_points()) == objectness.GRID[0] * objectness.GRID[1]


def test_model_objects_head_and_loss():
    config = StateConfig(layers=1, heads=2, context=4)
    model = StateEncoder(config, pretrained=False).eval()
    frames = torch.randint(0, 255, (1, 2, 3, 252, 448), dtype=torch.uint8)
    with torch.no_grad():
        out = model(frames)
    assert out["objects"].shape == (1, 2, 18, 32)
    objects = torch.full((1, 2, 18, 32), float("nan"))
    objects[0, 0] = 0.0
    loss, parts = state_loss(out, {}, None, objects)
    assert parts["objects"] > 0 and torch.isfinite(loss)
    assert (
        "objects"
        not in state_loss(out, {}, None, torch.full((1, 2, 18, 32), float("nan")))[1]
        or state_loss(out, {}, None, torch.full((1, 2, 18, 32), float("nan")))[1][
            "objects"
        ]
        == 0
    )


def test_ink_level_from_file_and_weighted_loss(tmp_path):
    lines = [
        {"frame": 0, "ink": 1.0, "source": "model"},
        {"frame": 3, "ink": 0.5, "source": "gauge"},
        {"frame": 4, "ink": 0.4, "source": "gauge"},  # not a store frame
        {"frame": 6, "ink": 0.2, "source": "model"},
    ]
    (tmp_path / "s.jsonl").write_text("".join(json.dumps(r) + "\n" for r in lines))
    level, weight = targets.ink_level("s", 4, tmp_path)
    assert level[0] == 1.0 and level[1] == 0.5 and level[2] == pytest.approx(0.2)
    assert np.isnan(level[3]) and weight[3] == 0
    assert weight[1] == targets.GAUGE_WEIGHT and weight[2] == targets.MODEL_WEIGHT
    assert np.isnan(targets.ink_level("none", 4, tmp_path)[0]).all()
    out = {"ink_level": torch.tensor([[0.0, 0.0, 0.0, 0.0]])}
    tg = {
        "ink_level": torch.tensor([[1.0, 0.5, 0.2, float("nan")]]),
        "ink_level_weight": torch.tensor([[0.3, 1.0, 0.3, 0.0]]),
    }
    parts = state_loss(out, tg, None)[1]
    # smooth L1 (beta 0.1) of 1.0, 0.5 and 0.2 is 0.95, 0.45 and 0.15, weighted 0.3, 1, 0.3
    assert parts["ink_level"] == pytest.approx((0.3 * 0.95 + 0.45 + 0.3 * 0.15) / 1.6)
