"""The state encoder: its signals, targets, store and model."""

import json
import subprocess

import numpy as np
import pytest
import torch
from PIL import Image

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


def test_audio_log_mel_and_frame_windows():
    from agentzero.state import audio

    t = np.arange(audio.RATE * 2) / audio.RATE
    wave = np.zeros((2, len(t)), np.float32)
    burst = (t >= 1.0) & (t < 1.1)
    wave[0, burst] = 0.5 * np.sin(2 * np.pi * 1000 * t[burst])  # left only
    mel = audio.log_mel(wave)
    assert mel.shape[1:] == (2, audio.BANDS) and abs(len(mel) - 201) <= 1
    loud = mel[:, 0].max(1)
    assert loud[105] > -30 and loud[50] == audio.FLOOR_DB
    assert mel[105, 1].max() == audio.FLOOR_DB  # nothing on the right
    windows = audio.frame_windows(mel, 0.0, np.array([1.05, 0.5, -1.0]))
    assert windows.shape == (3, audio.FRAME_HOPS, 2, audio.BANDS)
    assert windows[0, -1, 0].max() > -30  # the window ending at 1.05 s hears it
    assert windows[1].max() == audio.FLOOR_DB and windows[2].max() == audio.FLOOR_DB


def test_model_with_audio_and_classes_is_causal():
    from agentzero.state.model import AUDIO_SHAPE

    config = StateConfig(layers=1, heads=2, context=4, audio=True, classes=3)
    model = StateEncoder(config, pretrained=False).eval()
    frames = torch.randint(0, 255, (1, 3, 3, 252, 448), dtype=torch.uint8)
    audio = torch.rand(1, 3, *AUDIO_SHAPE) * 60 - 60
    ok = torch.tensor([[True, True, False]])
    with torch.no_grad():
        out = model(frames, audio, ok)
        other = audio.clone()
        other[:, -1] += 30
        ok2 = torch.tensor([[True, True, True]])
        a = model(frames, audio, ok2)["state"]
        b = model(frames, other, ok2)["state"]
        silent = model(frames)["state"]
    assert out["class_map"].shape == (1, 3, 18, 32, 4)
    assert out["present"].shape == (1, 3, 3) and out["nearest"].shape == (1, 3, 3, 3)
    assert out["cells"].shape == (1, 3, 16, 384)
    assert torch.allclose(a[:, :2], b[:, :2], atol=1e-4)
    assert not torch.allclose(a[:, 2], b[:, 2], atol=1e-4)
    assert torch.isfinite(silent).all()
    class_map = torch.full((1, 3, 18, 32), 255, dtype=torch.uint8)
    class_map[0, 0, 5, 5] = 2
    class_map[0, 0, 6, 6] = 0
    present = torch.full((1, 3, 3), float("nan"))
    present[0, 0] = torch.tensor([0.0, 1.0, 0.0])
    nearest = torch.full((1, 3, 3, 3), float("nan"))
    nearest[0, 0, 1] = torch.tensor([0.1, -0.2, 0.05])
    tg = {"class_map": class_map, "present": present, "nearest": nearest}
    loss, parts = state_loss(out, tg, None)
    assert torch.isfinite(loss)
    assert parts["class_map"] > 0 and parts["present"] > 0 and parts["nearest"] > 0


def test_crew_drops_need_confirmation():
    alive = np.full(40, 4.0)
    alive[5] = 3  # a flicker
    alive[20:] = 3  # a player goes down
    alive[[8, 9, 25]] = np.nan
    drops = targets.crew_drops(alive)
    assert drops.tolist().count(True) == 1 and drops[20]


def test_class_targets_of_a_mask():
    from agentzero.state import classes, discover

    box = np.array([[28.0, 14.0, 56.0, 42.0], [200.0, 100.0, 248.0, 152.0]])
    full = np.packbits(np.ones(discover.THUMB * discover.THUMB, bool))
    thumb = np.stack([full, full])
    area = np.array([0.007, 0.02])
    hud = np.zeros((18, 32), bool)
    class_map, present, nearest = classes.frame_targets(
        box, thumb, area, np.array([1, -1]), 2, hud
    )
    assert class_map[1:3, 2:4].tolist() == [[2, 2], [2, 2]]  # group 1 -> class 2
    assert class_map.sum() == 8 and present.tolist() == [0.0, 1.0]
    assert np.isnan(nearest[0]).all()
    assert nearest[1, 0] == pytest.approx((42 - 224) / 224)
    assert nearest[1, 1] == pytest.approx((28 - 126) / 126)
    table, groups = classes.groups_of(
        4,
        {
            "clusters": {
                "0": {"name": "Steelhead"},
                "2": {"name": "Steelhead"},
                "3": {"name": "junk"},
                "1": {"name": "Cohock + Steelhead", "mixed": True},
            }
        },
    )
    assert table.tolist() == [1, 0, 1, -1] and groups[1]["name"] == "Steelhead"
    assert classes.groups_of(2, None)[0].tolist() == [0, 1]


def test_sound_onsets_find_clicks():
    from agentzero.state import sounds

    mel = np.full((600, 2, 64), -60.0, np.float32)
    for j in (100, 300, 450):
        mel[j : j + 5, :, 10:40] = 0.0  # a click across 30 bands
    index, _ = sounds.onsets(sounds.mid_db(mel))
    assert index.tolist() == [100, 300, 450]
    shape, balance = sounds.shapes(mel, index)
    assert shape.shape == (3, (sounds.BEFORE + sounds.AFTER) // sounds.POOL, 64)
    assert shape[0, 0, 20] == pytest.approx(24, abs=0.1)  # 2 of its 5 columns
    assert shape[0, 0, 50] == 0
    assert balance == pytest.approx(0.5, abs=0.01)


def test_keep_masks_drops_edges_hud_and_duplicates():
    from agentzero.state import discover

    h, w = 252, 448
    logits = torch.full((4, h, w), -5.0)
    logits[0, 100:130, 200:240] = 5  # an object
    logits[1, 101:130, 200:240] = 5  # the same again
    logits[2, 0:40, 300:340] = 5  # touches the top edge
    logits[3, 20:40, 30:60] = 5  # under the HUD's corner
    scores = torch.tensor([0.95, 0.9, 0.95, 0.95])
    hud = torch.from_numpy(discover.hud_cells())
    masks, kept_scores, _ = discover.keep_masks(logits, scores, hud)
    assert len(masks) == 1 and kept_scores.tolist() == pytest.approx([0.95])
    assert discover.boxes_of(masks).tolist() == [[200.0, 100.0, 240.0, 130.0]]


def test_class_names_across_rounds():
    from agentzero.state import classes

    assert classes.kept_name({"name": "Cohock + chum"}) == ""
    assert classes.kept_name({"name": "Steelhead", "mixed": True}) == ""
    assert classes.kept_name(" junk ") == ""
    groups: list[dict] = []
    scrapper = classes.group_index(groups, "scrapper")
    assert classes.group_index(groups, "Scrapper") == scrapper
    assert groups[scrapper]["name"] == "Scrapper"
    assert groups[classes.group_index(groups, "flyflish")]["name"] == "Flyfish"
    far = classes.group_index(groups, "objects in the background")
    assert classes.group_index(groups, "object in the background") == far
    assert classes.group_index(groups, "paintable wall") != classes.group_index(
        groups, "unpaintable wall"
    )


def test_round_five_b_pieces(tmp_path):
    from agentzero.state import discover

    assert discover.creature_name("flyflish") == "Flyfish"
    assert discover.creature_name("slammin_lid") == "Slammin' Lid"
    assert discover.creature_name("own character with a roller") == (
        "own character with a roller"
    )
    rng = np.random.default_rng(0)
    y = np.concatenate(
        [
            rng.normal(size=(n, 8)) * 0.05 + np.eye(8)[i]
            for i, n in enumerate((40, 40, 3))
        ]
    ).astype(np.float32)
    y /= np.linalg.norm(y, axis=1, keepdims=True)
    centres, label = discover.split_group(y, 3, 0)
    assert len(centres) == 2 and np.bincount(label).min() >= discover.LEAST_SHOWN
    for name in ("sessions/2026-09-25_11-26-22/video-01", "a7UaqbyTfiI/job-01"):
        (tmp_path / name).mkdir(parents=True)
        np.savez(
            tmp_path / name / "masks.npz",
            frame=np.zeros(2, np.int32),
            box=np.zeros((2, 4), np.float32),
            thumb=np.zeros((2, 128), np.uint8),
            area=np.zeros(2, np.float16),
            cluster=np.zeros(2, np.int16),
            pca=np.zeros((2, 96), np.float16),
        )
    for sessions, names in (
        (True, ["sessions/2026-09-25_11-26-22/video-01"]),
        (False, ["a7UaqbyTfiI/job-01"]),
        (None, ["a7UaqbyTfiI/job-01", "sessions/2026-09-25_11-26-22/video-01"]),
    ):
        masks, got = discover.load_pass(tmp_path, tmp_path, sessions)
        assert got == names and len(masks["frame"]) == 2 * len(names)


def test_distill_loss_is_zero_for_the_teacher_itself():
    from agentzero.state.model import FrameEncoder, distill_loss

    config = StateConfig(layers=1, heads=2, context=4)
    model = StateEncoder(config, pretrained=False).eval()
    teacher = FrameEncoder(pretrained=False).eval()
    teacher.load_state_dict(model.frames.state_dict())
    frames = torch.randint(0, 255, (1, 2, 3, 252, 448), dtype=torch.uint8)
    with torch.no_grad():
        out = model(frames)
        assert distill_loss(out, teacher, frames) < 1e-5
        weight = teacher.vit.encoder.layer[-1].mlp.fc2.weight
        weight.add_(
            torch.randn_like(weight)
        )  # not a uniform shift, which the norm removes
        assert distill_loss(out, teacher, frames) > 1e-3


def test_weapon_head_input_and_frames():
    from agentzero.state.model import CLASS_HEADS, WEAPON_CLASSES
    from agentzero.state.weapons import frame_weapons, weapon_class

    assert weapon_class("Roller_Heavy_Coop") == "Roller" and weapon_class(None) is None
    read = {"1": {"class": "Roller"}, "2": {"class": None}, "3": {"class": "Charger"}}
    waves = [
        {"wave": 1, "start_s": 1.0, "end_s": 2.0},
        {"wave": 2, "start_s": 3.0, "end_s": 4.0},
        {"wave": 3, "start_s": 5.0, "end_s": 6.0},
    ]
    held = frame_weapons(read, waves, np.arange(0, 7, 0.5))
    roller, charger = WEAPON_CLASSES.index("Roller"), WEAPON_CLASSES.index("Charger")
    assert held.tolist() == [
        -1,
        -1,
        roller,
        roller,
        roller,
        -1,
        -1,
        -1,
        -1,
        -1,
        charger,
        charger,
        charger,
        -1,
    ]
    heads = {**CLASS_HEADS, "weapon": len(WEAPON_CLASSES)}
    config = StateConfig(
        layers=1, heads=2, context=4, class_heads=heads, weapon_input=True
    )
    model = StateEncoder(config, pretrained=False).eval()
    frames = torch.randint(0, 255, (1, 3, 3, 252, 448), dtype=torch.uint8)
    weapon = torch.tensor([[roller, roller, len(WEAPON_CLASSES)]])
    with torch.no_grad():
        out = model(frames, weapon=weapon)
        other = model(
            frames, weapon=torch.tensor([[charger, roller, len(WEAPON_CLASSES)]])
        )
        unknown = model(frames)
    assert out["weapon"].shape == (1, 3, len(WEAPON_CLASSES))
    assert not torch.allclose(out["state"][:, 0], other["state"][:, 0], atol=1e-4)
    assert torch.isfinite(unknown["state"]).all()
    tg = {"weapon": torch.tensor([[float(roller), float("nan"), float(charger)]])}
    loss, parts = state_loss(out, tg, None)
    assert parts["weapon"] > 0 and torch.isfinite(loss)


def test_windows_spread_maps_as_the_loaders_do(tmp_path):
    from agentzero.state import classes, objectness, train

    maps = np.random.default_rng(0).integers(0, 255, (5, 18, 32)).astype(np.uint8)
    (tmp_path / "o").mkdir()
    np.savez(tmp_path / "o" / "objects.npz", objects=maps, every=np.array(5))
    full = objectness.load_objects(tmp_path / "o", 23)
    got = train.read_objects(tmp_path / "o")
    for start, stop in ((0, 16), (3, 19), (7, 23)):
        window = train.objects_window(got, start, stop, (18, 32))
        assert np.array_equal(np.isnan(window), np.isnan(full[start:stop]))
        assert np.allclose(np.nan_to_num(window), np.nan_to_num(full[start:stop]))
    assert np.isnan(train.objects_window(None, 0, 4, (18, 32))).all()
    (tmp_path / "c").mkdir()
    frames = np.array([0, 10, 20])
    np.savez(
        tmp_path / "c" / "classes.npz",
        frames=frames,
        class_map=np.full((3, 18, 32), 2, np.uint8),
        present=np.ones((3, 4), np.float32),
        nearest=np.zeros((3, 4, 3), np.float16),
    )
    loaded = classes.load_classes(tmp_path / "c", 25, 4)
    window = train.classes_window(
        train.read_classes(tmp_path / "c", 4), 5, 21, 4, (18, 32)
    )
    for key in ("class_map", "present", "nearest"):
        assert np.array_equal(
            np.nan_to_num(window[key].astype(np.float32)),
            np.nan_to_num(loaded[key][5:21].astype(np.float32)),
        )
    assert train.read_classes(tmp_path / "c", 5) is None


def test_npy_pass_and_memory_mapped_ink(tmp_path):
    from agentzero.state import store, train

    ink = np.random.default_rng(1).integers(0, 255, (7, 18, 32, 2)).astype(np.uint8)
    np.savez(tmp_path / "ink.npz", ink=ink)
    np.savez(
        tmp_path / "audio.npz",
        mel=np.zeros((50, 2, 64), np.float16),
        start_s=np.array(0.5),
    )
    assert np.array_equal(train.open_ink(tmp_path), ink)
    assert sorted(store.npy_pass(tmp_path)) == ["audio-mel.npy", "ink.npy"]
    mapped = train.open_ink(tmp_path)
    assert isinstance(mapped, np.memmap) and np.array_equal(mapped, ink)
    mel, start = train.open_mel(tmp_path)
    assert isinstance(mel, np.memmap) and mel.shape == (50, 2, 64) and start == 0.5
    assert store.npy_pass(tmp_path) == []


def test_hit_soon_from_the_damage_group():
    from agentzero.state import train

    classes = {
        "frames": np.array([0, 20, 40, 60, 100]),
        "present": np.array([[0.0, 0], [0, 1], [0, 1], [0, 0], [0, 1]], np.float32),
    }
    out = train.hit_soon(classes, 1, 120)
    assert out[0] == 1  # not on now, on 2 s later
    assert np.isnan(out[20]) and np.isnan(out[40])  # on now
    assert np.isnan(out[60])  # the next pass frame is 4 s away
    assert np.isnan(out[1]) and np.isnan(train.hit_soon(None, 1, 5)).all()


def test_waves_names_rotations_and_modes():
    from datetime import date

    from agentzero.state import waves

    # a name's letters match themselves shifted, not a name of other extent
    mask = np.zeros((64, 448), np.float32)
    mask[20:40, 30:150] = 255.0
    mask[25:35, 60:70] = 0.0
    shifted = np.roll(mask, 2, axis=1)
    longer = mask.copy()
    longer[20:40, 150:260] = 255.0
    assert waves.name_similarity(shifted, mask) > 0.95
    assert waves.name_similarity(longer, mask) == 0.0
    speck = mask.copy()
    speck[10:16, 400:404] = 255.0  # a light far right of the name
    assert waves.letters_extent(speck) == waves.letters_extent(mask)
    # the box reader's wider rule: a low best with a wide lead
    assert waves.ranked({"a": 0.74, "b": 0.5}, 0.745, 0.03, wide=True)["key"] == "a"
    assert waves.ranked({"a": 0.74, "b": 0.7}, 0.745, 0.03, wide=True)["key"] is None
    assert waves.lobby({"retry": 0.95, "matchmaking": 0.1}) == "private"
    assert waves.lobby({"catalog": 0.9}) == "public"
    assert waves.lobby({"private": 0.6}) is None

    def job(k, weapons_read, stage=None, mode="normal"):
        return (
            {
                "kind": "corpus",
                "id": "v",
                "job": k,
                "date": "2025-01-01",
                "waves": [
                    {"wave": w + 1, "start_s": 100.0 * w, "end_s": 100.0 * w + 90}
                    for w in range(3)
                ],
            },
            weapons_read,
            stage,
            mode,
        )

    rows = [
        job(0, ["A", "B", "C"], "Cop_Shakeup"),
        job(1, ["D", "A"]),
        job(2, ["B", "C"], "Cop_Shakeup"),
        job(3, ["C", "D"]),
        job(4, ["E", "F"]),  # a fifth weapon: the next rotation
        job(5, ["F", "G"], "Cop_Shakeship"),
        job(6, ["A", "B"], mode="private"),
    ]
    seq = [r[0] for r in rows]
    info = {
        "big_runs": [],
        "weapons": {
            waves.job_name(j): {str(i + 1): {"key": k} for i, k in enumerate(keys)}
            for j, keys, _, _ in rows
        },
        "stage_read": {waves.job_name(j): s for j, _, s, _ in rows if s},
    }
    modes = {waves.job_name(j): {"mode": m} for j, _, _, m in rows}
    assert waves.rotations(seq, modes, info) == [[0, 1, 2, 3], [4, 5], [6]]
    copies = waves.copied_stages(seq, modes, info)
    assert (
        copies["v/job-01"]["key"] == "Cop_Shakeup"
        and copies["v/job-01"]["confidence"] == 0.85
    )
    assert (
        copies["v/job-03"]["confidence"] == 0.75
    )  # one side, its two weapons the window's
    assert copies["v/job-04"]["key"] == "Cop_Shakeship"
    assert "v/job-06" not in copies  # a private job takes no stage
    # modes: five waves, a Big Run stage on its date, the private room
    stages = {
        "Cop_Section": {"en": "Barnacle & Dime", "big_run": True},
        "Cop_Shakeup": {"en": "Spawning Grounds", "big_run": False},
    }
    info |= {
        "stages": stages,
        "eggstra": [],
        "public_stages": {},
        "big_runs": [
            {
                "start": date(2025, 12, 13),
                "end": date(2025, 12, 15),
                "stage": "Barnacle & Dime",
            }
        ],
    }
    five = dict(
        seq[0], waves=[{"wave": w, "start_s": 0.0, "end_s": 1.0} for w in range(1, 6)]
    )
    assert waves.job_mode(five, None, {}, info)["mode"] == "eggstra"
    big = dict(seq[0], date="2025-12-13")
    assert waves.job_mode(big, "Cop_Section", {}, info)["confidence"] == 0.99
    assert (
        waves.job_mode(seq[0], "Cop_Shakeup", {"seen": "private"}, info)["mode"]
        == "private"
    )
    assert (
        waves.job_mode(seq[0], "Cop_Shakeup", {"seen": "public"}, info)["mode"]
        == "normal"
    )


def test_the_extra_wave_takes_its_own_weapon():
    from agentzero.state import waves

    rng = np.random.default_rng(1)

    def icon(back: float) -> np.ndarray:
        blocks = np.kron(rng.integers(0, 2, (8, 8)), np.ones((32, 32)))
        return (back + (240 - back) * blocks).astype(np.float32)

    icon_set = [
        ({"key": k}, icon(20))
        for k in ("Shooter_Normal_Coop", "Roller_Normal_Coop", "Charger_Normal_Coop")
    ]
    rare_set = [
        ({"key": k}, icon(110)) for k in ("Shooter_Bear_Coop", "Blaster_Bear_Coop")
    ]
    y0, y1, x0, x1 = waves.EXTRA_BOX

    def crop(picture: np.ndarray | None, width: int = 116) -> np.ndarray:
        out = rng.integers(90, 130, (y1 - y0, x1 - x0)).astype(np.uint8)
        if picture is not None:
            small = Image.fromarray(picture.astype(np.uint8)).resize(
                (width, width), Image.BILINEAR
            )
            out[40 : 40 + width, 45 : 45 + width] = np.asarray(small)
        return np.repeat(out[..., None], 3, axis=2)

    # the banner shows in one of the frames only
    read = waves.read_extra(
        [crop(None), crop(icon_set[1][1]), crop(None)], icon_set, rare_set, {}
    )
    assert read["key"] == "Roller_Normal_Coop" and read["source"].startswith("banner")
    label = waves.extra_label(read)
    assert label["key"] == "Roller_Normal_Coop" and label["class"] == "Roller"
    assert label["confidence"] == 0.97 and "inherited" not in label
    # a Grizzco weapon's notice
    read = waves.read_extra([crop(rare_set[0][1], 120)], icon_set, rare_set, {})
    assert (
        read["key"] == "Shooter_Bear_Coop"
        and waves.extra_label(read)["confidence"] == 0.95
    )
    # neither on the frames, or no frames read: unknown
    for read in (waves.read_extra([crop(None)], icon_set, rare_set, {}), None):
        label = waves.extra_label(read)
        assert label["key"] is None and label["confidence"] == 0.0
        assert label["source"].startswith("unread")


def test_the_intros_leave_an_extra_waves_weapon_alone(monkeypatch, tmp_path):
    from agentzero.state import intros, weapons

    items = tmp_path / "items.json"
    items.write_text(
        json.dumps(
            {"value": [{"key": "Shooter_Normal_Coop", "names": {"en": "Splattershot"}}]}
        )
    )
    monkeypatch.setattr(weapons, "ITEMS", items)
    slot = {
        "slot": 2,
        "key": "Shooter_Normal_Coop",
        "score": 0.9,
        "second": "x",
        "second_score": 0.5,
        "agree": None,
        "t": [1.0],
    }
    kept = {
        "tides.json": {},
        "events.json": {},
        "slots.json": {"v/job-00": {"waves": {"3": slot}}},
    }
    monkeypatch.setattr(intros, "load", kept.get)
    blank = {"key": None, "class": None, "confidence": 0.0, "source": "unread"}
    rows = [
        {
            "job": "v/job-00",
            "wave": w,
            "extra": w == 4,
            "start_s": 100.0 * w,
            "mode": {"mode": "normal"},
            "weapon": dict(blank),
        }
        for w in (3, 4)
    ]
    intros.add_reads(rows)
    assert rows[0]["weapon"]["key"] == "Shooter_Normal_Coop"  # wave 3's, from the HUD
    assert rows[1]["weapon"] == blank


def test_intros_tide_slots_and_messages():
    from agentzero.state import intros

    rng = np.random.default_rng(0)

    def scene() -> np.ndarray:
        """Blocks of ink, ground and sea colours, at the tide crop's size."""
        palette = np.array(
            [(240, 110, 30), (230, 60, 140), (60, 50, 40), (200, 220, 40), (40, 90, 80)]
        )
        blocks = palette[rng.integers(0, len(palette), (5, 16))]
        return np.kron(blocks, np.ones((40, 40, 1)))[:190, :640].astype(np.float32)

    def graphic(level: str) -> np.ndarray:
        """The tide graphic over a scene: a grey skyline, green water whose
        wavy line stands at ``level``."""
        pic = scene()
        y0 = intros.TIDE_BOX[0]
        line = (intros.TIDE_LEVELS[level] - y0) / 2
        rows, cols = np.mgrid[0:190, 0:640]
        water = rows >= line + 5 * np.sin(cols / 15.5)
        sky = (rows >= 25 + 10 * (cols // 90 % 3)) & ~water
        for where, colour, alpha in (
            (sky, (225, 225, 225), 0.5),
            (water, (20, 150, 60), 0.55),
        ):
            pic[where] = (1 - alpha) * pic[where] + alpha * np.array(colour)
        return pic.clip(0, 255).astype(np.uint8)

    for level in intros.TIDE_LEVELS:
        crops = [graphic(level) for _ in range(3)] + [None]
        read = intros.tide_read(intros.tide_steps(crops))
        assert read["key"] == level, (level, read)
    # a scene without the graphic reads no tide
    assert (
        intros.tide_read(intros.tide_steps([scene().astype(np.uint8)]))["key"] is None
    )

    # Grizzco's message: the letters' mask, alike when shifted, unlike another line
    def message(spots: list[tuple[int, int, int]], dx: int = 0) -> np.ndarray:
        crop = np.full((180, 800, 3), 35, np.uint8)
        y0, _, x0, _ = intros.TEXT
        for y, x, w in spots:
            crop[y0 + y : y0 + y + 18, x0 + x + dx : x0 + x + dx + w] = (245, 245, 245)
        return crop

    line_a = [(20, 40 + 40 * i, 24) for i in range(12)] + [
        (55, 40 + 50 * i, 30) for i in range(8)
    ]
    line_b = [(38, 60 + 70 * i, 40) for i in range(7)]
    k, mask_a = intros.best_message([None, message(line_a[:6]), message(line_a)])
    assert k == 2  # the frame typed furthest
    shifted = intros.text_mask(message(line_a, dx=4))
    mask_b = intros.text_mask(message(line_b))
    assert intros.message_similarity(shifted, mask_a) > 0.9
    assert intros.message_similarity(mask_b, mask_a) < 0.5
    refs = intros.mask_templates([mask_a, mask_b])
    assert intros.message_read(shifted, ["boss", "mothership"], refs)["key"] == "boss"
    assert (
        intros.message_read(mask_b, ["boss", "mothership"], refs)["key"] == "mothership"
    )
    blank = intros.text_mask(message([]))
    assert intros.message_read(blank, ["boss", "mothership"], refs)["key"] is None

    # the crew's icons: three weapons on tiles, one of them twice
    s = intros.HUD_SIZE
    icons = []
    for colour, shape in (
        ((220, 30, 30), "bar"),
        ((30, 60, 230), "ell"),
        ((250, 250, 250), "ring"),
    ):
        rgba = np.zeros((s, s, 4), np.uint8)
        yy, xx = np.mgrid[0:s, 0:s]
        if shape == "bar":
            on = np.abs(yy - (s - xx)) < 5
        elif shape == "ell":
            on = ((xx > 10) & (xx < 18) & (yy > 6)) | (
                (yy > 34) & (yy < 42) & (xx > 10)
            )
        else:
            r = np.hypot(yy - s / 2, xx - s / 2)
            on = (r > 12) & (r < 19)
        rgba[on] = (*colour, 255)
        rgba[on & (yy < s // 2)] = (*[c // 3 for c in colour], 255)  # a second tone
        icons.append(rgba)
    bank = intros.hud_bank(icons)

    def hud(order: list[int]) -> np.ndarray:
        h0, h1, x0, x1 = intros.HUD_BOX
        crop = np.full((h1 - h0, x1 - x0, 3), 25, np.uint8)
        for slot, weapon in enumerate(order):
            cx = intros.HUD_CENTERS[slot] - x0
            cy = intros.HUD_ROW - h0
            crop[cy - 25 : cy + 25, cx - 21 : cx + 21] = (200, 80, 30)  # the tile
            icon = icons[weapon].astype(np.float32)
            alpha = icon[..., 3:] / 255
            box = crop[cy - s // 2 : cy + s // 2, cx - s // 2 : cx + s // 2]
            box[:] = (alpha * icon[..., :3] + (1 - alpha) * box).astype(np.uint8)
        return crop

    first = intros.slot_scores(hud([1, 0, 2, 1]), bank)
    assert [int(np.argmax(row)) for row in first] == [1, 0, 2, 1]
    assert intros.holders(first, 1) == {0, 3}  # two players hold it
    second = intros.slot_scores(hud([2, 1, 1, 0]), bank)
    # wave 1's banner names weapon 1 (slots 0 and 3), wave 2's weapon 2: slot 0
    anchor = intros.player_slot({1: first, 2: second}, {1: 1, 2: 2})
    assert anchor == {"slot": 0, "wave": 1, "candidates": [0]}
    keys = ["a", "b", "c"]
    assert intros.slot_wave(second, 0, 2, keys)["agree"] is True
    third = intros.slot_scores(hud([2, 0, 1, 1]), bank)
    told = intros.slot_wave(third, 0, 0, keys)  # the banner's weapon is in slot 1
    assert told["agree"] is False and told["banner_slot"] == 1 and told["key"] == "c"
    assert intros.slot_wave(third, 0, None, keys)["agree"] is None
    # a player down: a grey cross on a dark tile, never a disagreement
    downed = hud([2, 0, 1, 1])
    h0, _, x0, _ = intros.HUD_BOX
    cx, cy = intros.HUD_CENTERS[0] - x0, intros.HUD_ROW - h0
    downed[cy - 25 : cy + 25, cx - 24 : cx + 24] = (45, 45, 48)
    downed[np.arange(cy - 20, cy + 20), np.arange(cx - 20, cx + 20)] = (150, 150, 150)
    assert intros.tiles_down(downed) == [True, False, False, False]
    scores, down = intros.wave_slots(
        np.stack([downed] * 3), np.array([1.0, 2.0, np.nan]), bank
    )
    assert down == [True, False, False, False]
    told = intros.slot_wave(scores, 0, 0, keys, down)
    assert told["agree"] is None and told["down"]

    # the labels: the tide checked against the message, the event, the weapon
    steps = {"high": 40.0, "normal": 1.0, "low": -3.0}
    assert intros.tide_label(False, {"steps": steps, "t": 1.0}, None)["key"] == "high"
    low = {"steps": {"high": 1.0, "normal": 2.0, "low": 30.0}, "t": 1.0}
    assert intros.tide_label(False, low, "low")["confidence"] == 0.99
    clash = intros.tide_label(False, {"steps": steps, "t": 1.0}, "low")
    assert clash["key"] == "low" and clash["conflict"]
    assert intros.tide_label(False, low, "not_low")["conflict"]
    assert (
        intros.tide_label(False, {"steps": steps, "t": 1.0}, "not_low")["confidence"]
        == 0.97
    )
    assert intros.message_tide("griller", "normal") == "not_low"
    assert intros.message_tide("griller", "big_run") is None
    assert intros.message_tide("cohock_charge", "big_run") == "low"
    assert intros.tide_label(True, low, None)["key"] is None
    read = {
        "key": "mothership",
        "score": 0.95,
        "second": "boss",
        "second_score": 0.4,
        "t": 9.0,
    }
    assert intros.event_label(False, read)["key"] == "CoopEvent_Hakobiya"
    assert intros.event_label(False, read | {"key": "boss"})["key"] == "none"
    assert intros.event_label(True, None)["key"] == "none"
    assert (
        intros.event_label(False, {"key": None, "score": None, "t": 9.0})["key"] is None
    )
    items = {"Shooter_Normal_Coop": {"names": {"en": "Splattershot"}}}
    slot = {
        "slot": 2,
        "key": "Shooter_Normal_Coop",
        "score": 0.9,
        "second": "x",
        "second_score": 0.5,
        "agree": None,
        "t": [1.0],
    }
    weapon = {"key": None, "class": None, "confidence": 0.0, "source": "unread"}
    assert intros.weapon_check(weapon, slot, items) == ["weapon from the HUD"]
    assert weapon["key"] == "Shooter_Normal_Coop" and weapon["confidence"] == 0.8
    banner = {"key": "Roller_Normal_Coop", "confidence": 0.99, "source": "banner"}
    assert intros.weapon_check(banner, slot | {"agree": True}, items) == []
    assert banner["confidence"] == 0.99 and banner["hud"]["agree"] is True
    assert intros.weapon_check(banner, slot | {"agree": False}, items) == [
        "slot and banner disagree"
    ]
    assert banner["confidence"] == 0.6 and banner["hud"]["slot"] == 2
    assert intros.clock(65.4) == "1:05" and intros.clock(3725) == "1:02:05"


def test_a_wave_read_with_nothing_to_read_keeps_every_array(tmp_path):
    import subprocess

    from agentzero.state import waves

    video = tmp_path / "v.mp4"
    subprocess.run(
        ["ffmpeg", "-loglevel", "error", "-y", "-f", "lavfi", "-i",
         "testsrc2=size=1280x720:rate=30", "-t", "2", "-pix_fmt", "yuv420p", str(video)],
        check=True,
    )  # fmt: skip
    # Its only wave is the extra one, after the video's end: no lead-in, no banner
    job = {"video": str(video), "waves": [{"wave": 4, "start_s": 50.0, "extra": True}]}
    arrays = waves.read_job(job, {})
    assert {"lead_t", "lead_logo", "title", "ban_wave", "box", "box_idx"} <= set(arrays)
    path = tmp_path / "job.npz"
    np.savez(path, meta=np.asarray("{}"), **arrays)
    assert waves.wave_weapons(np.load(path), [], [], {}) == {}


def test_an_unmarked_king_salmonids_wave_is_told_by_its_missing_counter():
    from agentzero.state import waves

    def job(quotas, extra=False):
        starts = [100.0, 230.0, 360.0, 490.0, 620.0][: len(quotas)]
        rows = [
            {"wave": k + 1, "start_s": s, "end_s": s + 100, "extra": False}
            for k, s in enumerate(starts)
        ]
        rows[-1]["extra"] = extra
        readings = [
            {"t": s + t, "eggs": None if q is None else [t // 5, q]}
            for s, q in zip(starts, quotas)
            for t in range(100)
        ]
        return {
            "id": "v",
            "job": 0,
            "start_s": 0,
            "end_s": 900,
            "waves": rows,
        }, readings

    assert waves.unmarked_extra(*job([30, 32, 35, None]))
    # Eggstra Work asks 10 first and shows its counter in every wave
    assert not waves.unmarked_extra(*job([10, 18, 26, 30]))
    assert not waves.unmarked_extra(*job([10, 18, 26, None]))
    # a counter hidden all job long tells nothing; marked or five waves: no
    assert not waves.unmarked_extra(*job([None, None, None, None]))
    assert not waves.unmarked_extra(*job([30, 32, 35, None], extra=True))
    assert not waves.unmarked_extra(*job([30, 32, 35, None, None]))
    # no reading of the fourth wave at all is no evidence either
    a, readings = job([30, 32, 35, None])
    assert not waves.unmarked_extra(a, [r for r in readings if r["t"] < 480])
