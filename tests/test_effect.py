"""The effect-aware scores and loss options on synthetic data: no GPU, no
dataset."""

import numpy as np
import pytest
import torch

from agentzero.data.controller import BUTTON_NAMES
from agentzero.idm.actions import (
    CAMERA_RESET_BUTTON,
    GYRO,
    STICK,
    STICK_CENTER,
    TURN,
    camera_reset,
    targets,
    turn,
)
from agentzero.idm.evaluate import (
    burst_onsets,
    effect_metrics,
    evaluate,
    hold_scores,
    match_presses,
    merge_presses,
    press_runs,
    tolerant_frames,
    tune_merge_gaps,
    turn_window_scores,
)
from agentzero.idm.model import (
    burst_gaps,
    camera_resets,
    idm_loss,
    smooth_in_time,
    window_means,
)

COEF = [7.6, -0.0092, -5.0]
"""A camera turn fit like the recorded sessions': ``a``, ``b``, ``c``."""

B = BUTTON_NAMES.index("b")
ZR = BUTTON_NAMES.index("zr")


def pressed_at(frames: int, *runs: tuple[int, int]) -> np.ndarray:
    """bool ``[frames]`` pressed over each ``[start, stop)``."""
    out = np.zeros(frames, bool)
    for start, stop in runs:
        out[start:stop] = True
    return out


def test_presses_merge_into_bursts():
    # B mashed: three taps one frame apart, then a separate press
    mash = pressed_at(40, (2, 5), (6, 9), (10, 12), (30, 34))
    starts, stops = press_runs(mash)
    assert starts.tolist() == [2, 6, 10, 30] and stops.tolist() == [5, 9, 12, 34]
    merged = merge_presses(starts, stops, 4)
    assert [a.tolist() for a in merged] == [[2, 30], [12, 34]]
    # A gap of exactly the merge gap stays a gap
    assert len(merge_presses(starts, stops, 1)[0]) == 4
    assert len(merge_presses(*press_runs(np.zeros(5, bool)), 4)[0]) == 0
    # Mashing on for 1.3 s: a new burst every 15 frames, as the jumps repeat
    long = press_runs(pressed_at(40, *[(k, k + 3) for k in range(0, 40, 4)]))
    assert merge_presses(*long, 4)[0].tolist() == [0]
    assert merge_presses(*long, 4, 15)[0].tolist() == [0, 16, 32]


def test_one_press_after_landing_finds_the_mash():
    """The player mashes B, the model predicts one press where the jump
    happens: one found burst, not one hit and two misses."""
    mash = press_runs(pressed_at(40, (2, 5), (6, 9), (10, 12)))
    assert [a.tolist() for a in burst_onsets(mash, 4)] == [[2], [10]]
    assert [a.tolist() for a in burst_onsets(mash, 1)] == [[2, 6, 10]] * 2
    one = burst_onsets(press_runs(pressed_at(40, (7, 10))), 4)
    assert match_presses(burst_onsets(mash, 4), one) == 1  # near the 2nd tap
    assert match_presses(burst_onsets(mash, 1), one) == 1  # unmerged: 1 of 3
    # A press must start near one of the burst's presses, not just overlap it
    late = burst_onsets(press_runs(pressed_at(40, (15, 20))), 4)
    assert match_presses(burst_onsets(mash, 4), late) == 0
    single = burst_onsets(press_runs(pressed_at(40, (20, 29))), 4)
    for shift, hits in ((2, 1), (-2, 1), (3, 0), (4, 0)):
        moved = burst_onsets(press_runs(pressed_at(40, (20 + shift, 29))), 4)
        assert match_presses(single, moved) == hits
    # Each press is matched once
    two = burst_onsets(press_runs(pressed_at(40, (2, 3), (6, 7))), 1)
    assert match_presses(burst_onsets(mash, 4), two) == 1


def test_holds_are_scored_by_how_well_they_are_covered():
    # A true hold predicted in two pieces, and a hold the model invents
    truth = press_runs(pressed_at(100, (10, 40)))
    predicted = press_runs(pressed_at(100, (10, 20), (22, 40), (60, 70)))
    split = hold_scores(truth, predicted)
    assert split["iou"] == pytest.approx(28 / 30)
    assert split["recall"] == 1 and split["precision"] == pytest.approx(1 / 3)
    healed = hold_scores(truth, merge_presses(*predicted, 4))  # the gap closes
    assert healed["iou"] == 1 and healed["precision"] == pytest.approx(1 / 2)


def test_tolerant_frames_forgive_a_late_press():
    truth = pressed_at(30, (10, 15))[:, None]
    late = pressed_at(30, (11, 16))[:, None]
    mask = np.ones(30, bool)
    exact = tolerant_frames(truth, late, mask, 0)[0]
    assert exact["f1"] == pytest.approx(0.8)
    assert tolerant_frames(truth, late, mask, 2)[0]["f1"] == 1
    far = pressed_at(30, (20, 25))[:, None]
    assert tolerant_frames(truth, far, mask, 2)[0]["f1"] == 0


def test_turn_windows_forgive_how_a_turn_is_spread():
    rng = np.random.default_rng(0)
    frames = 600
    true_turn = np.zeros((frames, 2))
    predicted = np.zeros((frames, 2))
    for start in rng.choice(np.arange(0, frames - 4, 20), 25, replace=False):
        size = rng.normal(0, 10)
        true_turn[start + 1] = size, size / 2
        predicted[start : start + 2] = size / 2, size / 4  # same total, earlier
    valid = np.ones(frames, bool)
    per_degree = np.tile([COEF[0], COEF[2]], (frames, 1))
    scores = turn_window_scores(true_turn, predicted, valid, per_degree, (8, 15))
    assert scores["x"][1]["corr"] < 0.8  # per frame, half of it is late
    assert scores["x"][8]["corr"] > 0.9  # a window mostly holds both frames
    assert scores["x"][15]["error"] < scores["x"][1]["error"]
    assert scores["x"][15]["gain"] == pytest.approx(1, abs=0.1)
    assert scores["y"][1]["mae_deg"] == pytest.approx(
        scores["y"][1]["mae"] / abs(COEF[2])
    )
    # A window needs every frame valid
    valid[::10] = False
    assert (
        turn_window_scores(true_turn, predicted, valid, per_degree, (15,))["x"][15][
            "windows"
        ]
        == 0
    )


def test_camera_reset_frames_are_left_out():
    buttons = np.zeros((20, len(BUTTON_NAMES)), bool)
    buttons[3:5, CAMERA_RESET_BUTTON] = True
    reset = camera_reset(buttons, 5)
    assert np.flatnonzero(reset).tolist() == list(range(3, 10))
    torch_reset = camera_resets(torch.from_numpy(buttons)[None], 5)[0]
    assert torch_reset.numpy().tolist() == reset.tolist()


def synthetic(frames=300, seed=0):
    """Truth with bursts of B, holds of ZR and a camera that turns."""
    rng = np.random.default_rng(seed)
    buttons = np.zeros((frames, len(BUTTON_NAMES)), bool)
    buttons[:, B] = pressed_at(frames, (10, 13), (14, 17), (60, 65), (200, 204))
    buttons[:, ZR] = pressed_at(frames, (30, 90), (120, 180))
    sticks = np.full((frames, 4), STICK_CENTER, np.float32)
    gyro = np.zeros((frames, 3), np.float32)
    gyro[:, 1:] = np.convolve(rng.normal(0, 1, frames), np.ones(5) / 5, "same")[:, None]
    return {
        "buttons": buttons,
        "sticks": sticks,
        "gyro": gyro,
        "turn_coef": np.tile(np.array(COEF, np.float32), (frames, 1)),
    }


def test_effect_scores_of_a_perfect_and_a_shifted_prediction():
    truth = synthetic()
    mask = np.ones(len(truth["buttons"]), bool)
    perfect = evaluate(truth, truth, mask, effect=True)["summary"]
    for key in ("frame_f1_tolerant", "onset_f1_wide", "press_f1", "hold_iou"):
        assert perfect[key] == 1
    assert perfect["turn_corr_x_500ms_components"] == pytest.approx(1)
    assert perfect["turn_error_y_500ms_components"] == pytest.approx(0, abs=1e-6)
    # Every action two frames late: frames and onsets suffer, effects hardly
    late = {
        k: np.concatenate([v[:2], v[:-2]]) if k != "turn_coef" else v
        for k, v in truth.items()
    }
    scores = evaluate(truth, late, mask, effect=True)["summary"]
    assert scores["button_f1"] < 0.9 and scores["onset_f1"] == 1
    assert scores["frame_f1_tolerant"] == 1 and scores["press_f1"] == 1
    assert scores["hold_iou"] > 0.9
    assert scores["turn_corr_x_components"] < scores["turn_corr_x_500ms_components"]
    # One press for a mash of B: a burst found, where onsets count a miss
    one = {k: v.copy() for k, v in truth.items()}
    one["buttons"][:, B] = pressed_at(len(mask), (14, 17), (60, 65), (200, 204))
    effect = effect_metrics(truth, one, mask)["buttons"]["b"]
    assert effect["presses"]["f1"] == 1 and effect["onsets"]["recall"] < 1


def test_tune_merge_gaps_finds_bursts():
    frames = 4000
    buttons = np.zeros((frames, len(BUTTON_NAMES)), bool)
    rng = np.random.default_rng(0)
    for start in range(0, frames - 40, 40):
        # B: bursts of three taps a frame or two apart
        gaps = rng.integers(1, 3, 2)
        a = start + 2 + gaps[0]
        buttons[start : start + 2, B] = True
        buttons[a : a + 2, B] = True
        buttons[a + 2 + gaps[1] : a + 4 + gaps[1], B] = True
        # ZR: long holds released for 5 to 15 frames
        buttons[start + rng.integers(5, 16) : start + 40, ZR] = True
    gaps = tune_merge_gaps(buttons, np.ones(frames, bool))
    assert gaps == {"b": 3}


def tiny_targets(b=2, t=16, seed=0):
    g = torch.Generator().manual_seed(seed)
    batch = {
        "buttons": torch.zeros(b, t, len(BUTTON_NAMES), dtype=torch.bool),
        "sticks": torch.full((b, t, 4), STICK_CENTER),
        "gyro": torch.randn(b, t, 3, generator=g),
        "turn_coef": torch.tensor([COEF] * b),
    }
    return batch


def outputs_for(values: dict[str, torch.Tensor], batch: dict) -> dict:
    """Logits that put nearly all probability on the bins of the given
    gyro, sticks and turn, and button logits as given."""

    def logits(v, bins):
        return torch.nn.functional.one_hot(bins.encode(v), bins.n).float() * 8.0

    turn_value = turn(values["gyro"], values["sticks"], batch["turn_coef"][:, None])
    return {
        "buttons": values["buttons"],
        "sticks": logits(values["sticks"], STICK),
        "gyro": logits(values["gyro"], GYRO),
        "turn": logits(turn_value, TURN),
    }


def test_loss_options_are_off_by_default():
    batch = tiny_targets()
    t = targets(batch)
    mask = torch.ones(2, 16, dtype=torch.bool)
    outputs = outputs_for(
        {
            "buttons": torch.randn(2, 16, len(BUTTON_NAMES)),
            "sticks": batch["sticks"],
            "gyro": batch["gyro"] * 0.5,
        },
        batch,
    )
    plain = idm_loss(outputs, t, mask)
    off = idm_loss(outputs, t, mask, button_sigma=0.0, turn_window=0, reset_frames=0)
    for key in plain:
        assert torch.allclose(plain[key], off[key])
    assert "turn_window" not in plain


def test_smoothed_targets_forgive_a_frame_off():
    targets_ = torch.zeros(1, 16, 1)
    targets_[0, 5:10] = 1
    soft = smooth_in_time(targets_, 1.0)
    assert soft[0, 7, 0] > 0.95 and 0.3 < soft[0, 5, 0] < 0.7
    assert soft[0, 4, 0] > 0.05 and soft[0, 0, 0] == pytest.approx(0, abs=1e-3)
    assert soft.sum() == pytest.approx(5, abs=1e-3)  # mass kept away from edges

    def loss(prediction, sigma):
        batch = tiny_targets(1, 16)
        batch["buttons"][0, 5:10, B] = True
        logits = torch.full((1, 16, len(BUTTON_NAMES)), -3.0)
        logits[0, prediction, B] = 3.0
        values = {"buttons": logits, "sticks": batch["sticks"], "gyro": batch["gyro"]}
        mask = torch.ones(1, 16, dtype=torch.bool)
        return idm_loss(
            outputs_for(values, batch), targets(batch), mask, None, button_sigma=sigma
        )["buttons"]

    exact, late = slice(5, 10), slice(6, 11)
    hard_cost = loss(late, 0.0) - loss(exact, 0.0)
    soft_cost = loss(late, 1.0) - loss(exact, 1.0)
    assert 0 < soft_cost < hard_cost


def test_releases_inside_a_burst_cost_nothing():
    pressed = torch.zeros(1, 30, 2, dtype=torch.bool)
    pressed[0, 2:4, 0] = pressed[0, 5:7, 0] = pressed[0, 20:22, 0] = True
    pressed[0, 2:4, 1] = pressed[0, 5:7, 1] = True
    gaps = torch.tensor([4, 1])
    inside = burst_gaps(pressed, gaps)[0]
    assert torch.nonzero(inside[:, 0]).flatten().tolist() == [4]
    assert not inside[:, 1].any()  # a gap of 1 needs releases of 0 frames

    batch = tiny_targets(1, 30)
    batch["buttons"][0, 2:4, B] = batch["buttons"][0, 5:7, B] = True
    t = targets(batch)
    mask = torch.ones(1, 30, dtype=torch.bool)
    merge = torch.full((len(BUTTON_NAMES),), 2)
    merge[B] = 4

    def loss(hold_through):
        logits = torch.full((1, 30, len(BUTTON_NAMES)), -4.0)
        logits[0, 2 : 7 if hold_through else 2 : 4, B] = 4.0
        if not hold_through:
            logits[0, 5:7, B] = 4.0
        values = {"buttons": logits, "sticks": batch["sticks"], "gyro": batch["gyro"]}
        return idm_loss(outputs_for(values, batch), t, mask, merge_gaps=merge)

    assert torch.allclose(loss(True)["buttons"], loss(False)["buttons"])


def test_camera_reset_frames_leave_the_aim_out():
    batch = tiny_targets(1, 16)
    batch["buttons"][0, 3:5, CAMERA_RESET_BUTTON] = True
    mask = torch.ones(1, 16, dtype=torch.bool)
    values = {
        "buttons": torch.zeros(1, 16, len(BUTTON_NAMES)),
        "sticks": batch["sticks"],
        "gyro": batch["gyro"],
    }
    outputs = outputs_for(values, batch)
    moved = dict(batch)
    moved["gyro"] = batch["gyro"].clone()
    moved["gyro"][0, 3:10] += 2.0  # the aim during the reset, and 5 frames after
    before = idm_loss(outputs, targets(batch), mask, reset_frames=5)
    after = idm_loss(outputs, targets(moved), mask, reset_frames=5)
    for key in ("gyro", "turn", "consistency"):
        assert torch.allclose(before[key], after[key])
    counted = idm_loss(outputs, targets(moved), mask)
    assert counted["gyro"] > before["gyro"]


def test_turn_window_rewards_the_right_total():
    known = torch.ones(1, 12)
    values = torch.zeros(1, 12, 2)
    values[0, 5] = torch.tensor([8.0, 4.0])
    means, whole = window_means(values, known, 4)
    assert means.shape == (1, 9, 2) and whole.all()
    assert means[0, 2].tolist() == [2.0, 1.0]
    known[0, 0] = 0
    assert not window_means(values, known, 4)[1][0, 0]

    batch = tiny_targets(1, 16)
    batch["gyro"] = torch.zeros(1, 16, 3)
    batch["gyro"][0, 8, 2] = 1.0  # one frame of yaw
    t = targets(batch)
    mask = torch.ones(1, 16, dtype=torch.bool)

    def loss(yaw):
        gyro = torch.zeros(1, 16, 3)
        gyro[0, :, 2] = yaw
        values = {
            "buttons": torch.zeros(1, 16, len(BUTTON_NAMES)),
            "sticks": batch["sticks"],
            "gyro": gyro,
        }
        return idm_loss(outputs_for(values, batch), t, mask, turn_window=8)

    spread, none = torch.zeros(16), torch.zeros(16)
    spread[7:9] = 0.5  # the same turn, half a frame early
    assert loss(spread)["turn_window"] < loss(none)["turn_window"]
    assert "turn_window" in loss(spread) and loss(spread)["total"] > 0
