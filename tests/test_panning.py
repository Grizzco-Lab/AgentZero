"""The panning loop (:mod:`agentzero.policy.panning`) on synthetic pictures,
slots and a tiny policy: no GPU, no dataset."""

import numpy as np
import torch

from agentzero.data.controller import BUTTON_NAMES
from agentzero.idm.actions import TURN, stick_rest
from agentzero.policy.event_train import EventData, Track
from agentzero.policy.events import EventConfig, build_event_policy, event_arrays
from agentzero.policy.objects import EVERY, SLOT_FEATURES
from agentzero.policy.spatial import SCALE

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


def test_pan_frames_move_the_content_and_keep_the_hud():
    from agentzero.policy.panning import hud_pixels, pan_frames

    frames = torch.zeros(1, 3, 360, 640, dtype=torch.uint8)
    frames[0, :, 100, 200] = 255
    out = pan_frames(frames, torch.tensor([[10.0, -5.0]]))
    assert out[0, 0, 95, 210] == 255 and out[0, 0, 100, 200] == 0
    frames[0, :, :, 0] = 77  # the left edge, replicated into what comes in
    assert (pan_frames(frames, torch.tensor([[12.0, 0.0]]))[0, 0, :, :12] == 77).all()
    hud = hud_pixels(360, 640)
    assert hud.shape == (360, 640) and hud.any() and not hud.all()
    noise = torch.randint(0, 256, (1, 3, 360, 640), dtype=torch.uint8)
    moved = pan_frames(noise, torch.tensor([[30.0, 0.0]]), hud)
    assert torch.equal(moved[0][:, hud], noise[0][:, hud])


def test_pan_slots_and_grid_follow_the_picture():
    from agentzero.policy.panning import pan_grid, pan_slots

    group = torch.tensor([[0, 1, -1]], dtype=torch.int8)
    box = torch.zeros(1, 3, len(SLOT_FEATURES))
    box[0, 0, :2] = torch.tensor([0.5, 0.0])
    box[0, 1, :2] = torch.tensor([0.95, 0.0])
    moved, boxes = pan_slots(group, box, torch.tensor([[32.0, -18.0]]))
    torch.testing.assert_close(boxes[0, 0, :2], torch.tensor([0.6, -0.1]))
    assert np.isclose(boxes[0, 0, 3].item(), np.hypot(0.6, 0.1), atol=1e-6)
    assert moved.tolist() == [[0, -1, -1]]  # the second off screen now
    grid = torch.zeros(1, 18, 32, 2, dtype=torch.int8)
    grid[0, 5, 10, 0] = 64
    shifted = pan_grid(grid, torch.tensor([[20.0, 40.0]]))  # a cell right, two down
    assert np.isclose(shifted[0, 7, 11, 0].item(), 64 / SCALE)
    assert np.isclose(shifted[0, 5, 10, 0].item(), 0.0)


def test_readings_say_where_the_crosshair_ends():
    from agentzero.policy.panning import own_targets, readings

    centres = np.array([[[100.0, 0.0], [-200.0, 50.0]]])
    radii = np.full((1, 2), 10.0)
    valid = np.ones((1, 2), bool)
    cross = np.zeros((1, 91, 2))
    cross[0, :, 0] = np.minimum(np.arange(91) * 2.0, 100.0)  # to the first target
    shift = -cross  # the picture moves the other way
    own = own_targets(shift, centres, radii, valid)
    assert own.tolist() == [0]
    r = readings(shift, centres, radii, valid, np.ones(1), own)
    assert r["distance"]["0"] == 100 and r["distance"]["60"] == 0
    assert r["on"]["60"] == 1 and r["on_own"]["90"] == 1
    assert np.isclose(r["speed"], 100 / 90)
    still = readings(np.zeros_like(shift), centres, radii, valid, np.ones(1), own)
    assert still["on"]["60"] == 0 and still["distance"]["90"] == 100


def test_the_loop_turns_by_its_own_decisions_a_lead_late():
    from agentzero.policy.panning import pan

    torch.manual_seed(0)
    model = build_event_policy(TINY).eval()
    centers = TURN.centers()
    right, level = (
        int(np.argmin(np.abs(centers - 2.0))),
        int(np.argmin(np.abs(centers))),
    )
    with torch.no_grad():  # the turn head says one turn whatever it sees
        for name, k in (("turn_x", right), ("turn_y", level)):
            model.heads[name].weight.zero_()
            model.heads[name].bias.fill_(-30.0)
            model.heads[name].bias[k] = 30.0
    frames, store = 60, 20
    buttons = np.zeros((frames, len(BUTTON_NAMES)), bool)
    sticks = np.tile(np.r_[stick_rest(), 2100.0, 2100.0], (frames, 1)).astype(
        np.float32
    )
    rng = np.random.default_rng(0)
    track = Track(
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
            "slot_group": np.zeros((store, TINY.slots), np.int8),
            "slot_box": np.full(
                (store, TINY.slots, len(SLOT_FEATURES)), 0.2, np.float16
            ),
            "shares": np.zeros((store, TINY.groups), np.float16),
            "signals": np.zeros((store, 1), np.float16),
        },
        raw_zr=buttons[:, 0].copy(),
    )
    assert frames // EVERY == store
    data = EventData([track], torch.device("cpu"))
    m = {"track": np.zeros(2, np.int64), "seen": np.array([20, 40])}
    pictures = torch.randint(0, 256, (2, 3, TINY.height, TINY.width), dtype=torch.uint8)
    shifts, turns = pan(model, data, m, pictures, steps=10, batch=2)
    want = np.array([centers[right], centers[level]])
    np.testing.assert_allclose(turns, np.broadcast_to(want, turns.shape), atol=1e-4)
    lead = TINY.lead
    for j in range(11):  # the turns decided at 0 .. j - lead have landed
        landed = max(0, j - lead + 1)
        np.testing.assert_allclose(
            shifts[:, j], np.tile(landed * want, (2, 1)), atol=1e-3
        )


def test_kill_moments_place_the_killed_boss_and_read_reaching_it():
    from agentzero.policy import panning as P

    frames = 400
    buttons = np.zeros((frames, len(BUTTON_NAMES)), bool)
    sticks = np.tile(np.r_[stick_rest(), 2100.0, 2100.0], (frames, 1)).astype(
        np.float32
    )
    track = Track(
        name="v/job-00",
        tokens=np.zeros((frames, 8), np.float16),
        count=np.ones(frames, bool),
        buttons=buttons,
        sticks=sticks,
        gyro=np.zeros((frames, 3), np.float32),
        turn_coef=np.zeros(3, np.float32),  # no turn at all
        ranges=[(0, frames)],
        events=event_arrays(buttons, sticks),
        features=None,
    )
    data = EventData([track], torch.device("cpu"))
    jobs = {"v/job-00": {"start_s": 10.0}}
    box = [0.75, 0.45, 0.85, 0.55]  # right of the crosshair: (0.3 - 0.5) away
    kills = {
        "v/job-00": [
            {"class": "steelhead", "t_s": 10.0 + 300 / 30, "box": box},
            {"class": "flyfish", "t_s": 10.0 + 100 / 30, "box": box},  # no context
            {
                "class": "scrapper",
                "t_s": 10.0 + 320 / 30,
                "box": [0.48, 0.48, 0.52, 0.52],
            },
        ]
    }
    m = P.kill_moments(data, kills, jobs, context=200, lead=4, steps=60, before_s=2.0)
    assert m["seen"].tolist() == [240]  # the flyfish's lacks context, the scrapper's
    assert m["boss"].tolist() == ["steelhead"]  # is on the crosshair already
    np.testing.assert_allclose(m["target"][0], [0.3 * 640, 0.0], atol=1e-3)
    shift = np.zeros((1, 61, 2), np.float32)
    shift[0, :, 0] = -np.linspace(0, 0.3 * 640, 61)  # the crosshair goes right
    r = P.kill_readings(shift, m["target"], m["radius"])
    assert r["on"]["60"] == 1.0 and r["on"]["30"] == 0.0
    assert abs(r["toward"] - 0.3 * 640 / 60) < 1e-3
    still = P.kill_readings(np.zeros_like(shift), m["target"], m["radius"])
    assert still["on"]["60"] == 0.0 and still["toward"] == 0.0


def test_deciding_every_k_frames_takes_the_chunks_later_turns():
    from dataclasses import replace

    from agentzero.policy.events import AHEAD_PARTS, ahead_width
    from agentzero.policy.panning import pan

    torch.manual_seed(0)
    model = build_event_policy(replace(TINY, ahead=4)).eval()
    centers = TURN.centers()
    right = int(np.argmin(np.abs(centers - 2.0)))
    left = int(np.argmin(np.abs(centers + 2.0)))
    level = int(np.argmin(np.abs(centers)))
    first = sum(int(np.prod(shape)) for name, shape in AHEAD_PARTS[:3])
    with torch.no_grad():  # the target turns right, every later frame left
        for name, k in (("turn_x", right), ("turn_y", level)):
            model.heads[name].weight.zero_()
            model.heads[name].bias.fill_(-30.0)
            model.heads[name].bias[k] = 30.0
        model.ahead_head.weight.zero_()
        bias = model.ahead_head.bias.view(3, ahead_width())
        bias.zero_()
        turn = bias[:, first:].view(3, 2, len(centers))
        turn.fill_(-30.0)
        turn[:, 0, left] = 30.0
        turn[:, 1, level] = 30.0
    frames, store = 60, 20
    buttons = np.zeros((frames, len(BUTTON_NAMES)), bool)
    sticks = np.tile(np.r_[stick_rest(), 2100.0, 2100.0], (frames, 1)).astype(
        np.float32
    )
    rng = np.random.default_rng(0)
    track = Track(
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
            "slot_group": np.zeros((store, TINY.slots), np.int8),
            "slot_box": np.full(
                (store, TINY.slots, len(SLOT_FEATURES)), 0.2, np.float16
            ),
            "shares": np.zeros((store, TINY.groups), np.float16),
            "signals": np.zeros((store, 1), np.float16),
        },
    )
    data = EventData([track], torch.device("cpu"))
    m = {"track": np.zeros(1, np.int64), "seen": np.array([30])}
    pictures = torch.randint(0, 256, (1, 3, TINY.height, TINY.width), dtype=torch.uint8)
    _, every_frame = pan(model, data, m, pictures, steps=9, batch=1)
    np.testing.assert_allclose(every_frame[0, :, 0], centers[right], atol=1e-4)
    _, third = pan(model, data, m, pictures, steps=9, batch=1, every=3)
    want = [centers[right] if j % 3 == 0 else centers[left] for j in range(10)]
    np.testing.assert_allclose(third[0, :, 0], want, atol=1e-4)
