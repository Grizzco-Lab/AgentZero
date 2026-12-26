"""The lessons in seeing on made-up games: the truth of a row, what the heads
are graded by, the water a plan leads into, and a policy that takes them. No
GPU, no dataset."""

import json
import shutil
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from test_ev13 import EV13, ev13_model
from test_pixels import SIZE, make_video

from agentzero.policy.lessons import (
    KINDS,
    NEAR,
    PACE,
    PIXELS_A_DEGREE,
    SAID,
    SEA_FRAMES,
    WATER_AT,
    WAYS,
    Lesson,
    Lessons,
    Truth,
    into_water,
    nowhere,
    places_loss,
    round_loss,
    shore_at,
    targets_of,
    truth_of,
)

needs_ffmpeg = pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="no ffmpeg")


class Beach:
    """Ground at 0 where x < 4, nothing past it."""

    def ground(self, x, z, feet):
        return np.where(np.asarray(x) < 4.0, 0.0, np.nan)


def row(f: int, yaw: float = 0.0, **more):
    """The player at the origin, the camera 5 behind and 2 above, looking
    level along ``yaw`` (0: along z), the water a unit below the ground."""
    forward = np.array([np.sin(yaw), 0.0, np.cos(yaw)])
    right = np.array([-np.cos(yaw), 0.0, np.sin(yaw)])  # as the game's: z ahead, x left
    given = {
        "f": f,
        "in_job": True,
        "camera_ok": True,
        "water_line": -1.0,
        "rotation": np.stack([right, [0.0, 1.0, 0.0], -forward]),
        "camera_position": -5 * forward + np.array([0.0, 2.0, 0.0]),
        "tan_half_fov": 0.5,
        "aspect": 16 / 9,
        "player": SimpleNamespace(position=np.zeros(3), hp=1000, alive=1, motion=0),
        "salmonids": [],
        "eggs": [],
        "basket": np.array([0.0, 0.0, 10.0]),
    }
    return SimpleNamespace(**(given | more))


def thing(x, z, kind=0, hp=(100,)):
    return SimpleNamespace(position=np.array([x, 0.0, z]), kind=kind, hp=hp)


@pytest.fixture(autouse=True)
def nobody_dead(monkeypatch):
    monkeypatch.setattr("agentzero.rl.reward.is_dead", lambda r: r.player.hp <= 0)


def test_the_truth_is_told_from_where_the_camera_looks():
    foes = [thing(-3.0, 3.0), thing(0.0, 8.0, kind=4), thing(0, 2, hp=(0,))]
    rows = [row(f, salmonids=foes, eggs=[thing(-3.0, 0.0)]) for f in range(100, 200)]
    rows[20].player = SimpleNamespace(position=np.zeros(3), hp=0)
    shown = np.arange(100, 200, 2)  # a picture every second frame of the game
    truth = truth_of(rows, shown, Beach())
    assert len(truth["alive"]) == len(shown[2::3])
    dead = [i for i, f in enumerate(shown[2::3]) if f == 120]
    assert not truth["alive"][dead].any() and truth["alive"].sum() == 16 - len(dead)
    # the camera looks along z and has -x to its right: the sea (x > 4) to its left
    t = targets_of(truth, np.array([0, 1, -1, 99]))
    assert t.alive.tolist() == [True, True, False, False]
    left, ahead, to_right = 18, 0, 6
    wet = t.said[0, :, : len(WATER_AT)]
    assert wet[left].tolist() == [float(d > 4) for d in WATER_AT]
    assert not wet[to_right].any() and not wet[ahead].any()
    assert t.shore[0, left] == pytest.approx(4, abs=0.3)
    assert t.shore[0, 20] == pytest.approx(4 / np.sin(np.pi / 3), abs=0.3)
    assert t.shore[0, ahead] > SEA_FRAMES * PACE
    said = t.said[0, :, len(WATER_AT) :]
    assert said[:, 0].argmax() == 3 and said[3, 0] > 0.99  # the lesser, 45 to the right
    rings = len(NEAR) - 1
    assert said[:, rings + 1].argmax() == 0  # the boss ahead, 8 away
    assert said[:, 2 * rings].argmax() == to_right  # the egg
    assert said[:, -2].argmax() == 0 and said[:, -1].max() == 0  # the basket, near
    kinds = t.kind[0].tolist()
    assert kinds.count(2) == 1 and kinds.count(3) == 1 and kinds.count(5) == 1
    x, y = t.xy[0, kinds.index(3)].tolist()
    assert abs(x) < 1e-3 and 0 < y < 0.5  # straight ahead, below the camera's level
    assert t.xy[0, kinds.index(2), 0] > 0.2  # to the right in the picture too
    assert (t.kind[2:] == -1).all()
    # turned to face the sea
    turned = targets_of(
        truth_of([row(0, np.pi / 2)], np.zeros(3), Beach()), np.zeros(1, int)
    )
    assert turned.said[0, 0, : len(WATER_AT)].tolist() == [
        float(d > 4) for d in WATER_AT
    ]


def test_a_mirrored_picture_has_its_truth_mirrored():
    truth = truth_of([row(0, salmonids=[thing(-3.0, 3.0)])], np.zeros(3), Beach())
    t = targets_of(truth, np.zeros(1, int))
    seen = t.take(slice(None))
    seen.mirror_()
    assert seen.shore[0, 6] == t.shore[0, 18] < t.shore[0, 6]
    assert seen.said[0, :, len(WATER_AT)].argmax() == WAYS - 3
    assert torch.equal(seen.xy[..., 0], -t.xy[..., 0])
    assert torch.equal(seen.xy[..., 1], t.xy[..., 1])


def sea_to_the_right() -> torch.Tensor:
    """A straight shore 3 units to the right."""
    way = torch.arange(WAYS) * 2 * np.pi / WAYS
    return torch.where(way.sin() > 0.13, 3 / way.sin(), 24.0).clamp(max=24.0)[None]


def test_the_shore_lies_between_the_ways():
    x = torch.tensor([[3.0, 0.0, 1.0, -5.0]])
    y = torch.tensor([[0.0, 5.0, 1.0, 0.0]])
    got = shore_at(sea_to_the_right(), x, y)[0]
    assert got.tolist() == pytest.approx([3, 24, 3 * 2**0.5, 24], rel=1e-3)


def truth_with(shore: torch.Tensor) -> Truth:
    n = len(shore)
    said = torch.zeros(n, WAYS, SAID)
    said[:, :, : len(WATER_AT)] = (shore[..., None] < torch.tensor(WATER_AT)).float()
    xy, kind = torch.zeros(n, 163, 2), torch.full((n, 163), -1)
    return Truth(torch.ones(n, dtype=torch.bool), said, shore, xy, kind)


def plan(x: float, y: float, turn: float = 0.0) -> torch.Tensor:
    one = torch.tensor([x, y, turn, 0.0])
    return one.expand(1, 1, 60, 4).clone()


def test_a_plan_into_the_water_costs_and_learns_to_go_round_it():
    truth = truth_with(sea_to_the_right())
    even, on = torch.zeros(1, 1), torch.ones(1)
    right, ahead = plan(1.0, 0.0), plan(0.0, 1.0)
    assert into_water(right, even, on, truth) == pytest.approx(0.5, abs=0.02)  # 3 of 6
    assert into_water(ahead, even, on, truth) == 0
    half = into_water(plan(0.5, 0.0), even, on, truth)  # played all the way too
    assert half == into_water(right, even, on, truth)
    assert into_water(right, even, 0 * on, truth) == 0  # it stands
    # ahead while the camera turns to the right (its label negative) leads there too
    turning = plan(0.0, 1.0, -90 * PIXELS_A_DEGREE / 5)
    turning[..., 5:, 2] = 0
    assert into_water(turning, even, on, truth) > 0.3
    turning[..., 2] *= -1
    assert into_water(turning, even, on, truth) == 0
    # of two plans the dry one gains
    two = torch.cat([right, ahead], 1).requires_grad_()
    scores = torch.zeros(1, 2, requires_grad=True)
    into_water(two, scores, on, truth).backward()
    assert scores.grad[0, 0] > 0 > scores.grad[0, 1]
    # and one that goes in turns off, however far in it ends
    for x, y in ((0.8, 0.6), (0.97, 0.24)):
        edge = plan(x, y).requires_grad_()
        into_water(edge, even, on, truth).backward()
        step = -edge.grad[0, 0, :SEA_FRAMES, :2].sum(0)
        assert step[0] < 0 < step[1]  # to the left and ahead
        assert (
            abs((step * torch.tensor([x, y])).sum()) < 1e-3 * step.norm()
        )  # no slower
    # no water near: nothing to learn
    assert into_water(right, even, on, truth_with(torch.full((1, WAYS), 24.0))) == 0


def test_the_heads_losses_are_least_at_the_truth():
    truth = truth_with(sea_to_the_right())
    right = (truth.said - 0.5) * 20
    assert round_loss(right, truth) < 0.1 < round_loss(-right, truth)
    truth.kind[0, :4] = torch.tensor([0, 1, 1, 0])
    truth.kind[0, 144:146] = torch.tensor([2, 4])
    truth.xy[0, 144:146] = torch.tensor([[0.5, 0.5], [-0.5, 0.5]])
    asked = nowhere(truth, 24)
    assert asked.xy.shape == (1, 187, 2)
    logits = torch.full((1, 187, len(KINDS)), -10.0)
    logits[0, 1:3, 0] = 10
    logits[0, 144, 1] = logits[0, 145, 3] = 10
    assert places_loss(logits, asked, 24) < 0.01 < places_loss(-logits, asked, 24)
    truth.alive[:] = False
    assert round_loss(right, truth) == 0


def test_a_policy_gains_the_heads_as_it_was_and_is_told_what_it_says():
    plain, told = ev13_model(), ev13_model(truth=True)
    missing, unexpected = told.load_state_dict(plain.state_dict(), strict=False)
    assert not unexpected
    assert {k.split(".")[0] for k in missing} == {
        "round_head",
        "round_in",
        "places_head",
    }
    windows, newest = torch.randn(3, EV13.context, 32), torch.randn(3, 4, 32)
    route = torch.tensor([0, 1, -1])
    want = plain.window_read(windows, newest, weapon=route)
    states, said = told.window_states(windows, newest, weapon=route)
    assert said.shape == (3, WAYS, SAID)
    assert torch.allclose(states, want, atol=1e-6)
    assert plain.window_states(windows, newest)[1] is None
    torch.nn.init.normal_(told.round_in.net[-1].weight)
    assert not torch.allclose(told.window_read(windows, newest, weapon=route), want)
    # what the plans make of it does not teach the head what to say
    told.window_read(windows, newest)[0].sum().backward()
    assert all(p.grad is None for p in told.round_head.parameters())


def lessons_in(folder, frames: int = 240):
    """A folder of one made-up game filmed for eight seconds."""
    make_video(folder / "film.mp4", frames / 30)
    rows = [row(f, salmonids=[thing(-3.0, 3.0)]) for f in range(0, 2 * frames, 2)]
    truth = truth_of(rows, np.arange(0, 2 * frames, 2), Beach())
    np.savez(folder / "one.npz", **truth)
    game = {"name": "one", "video": str(folder / "film.mp4"), "alive": [0, 79]}
    (folder / "games.json").write_text(json.dumps([game]))
    return folder


@needs_ffmpeg
def test_a_lesson_reads_the_films_and_teaches_the_trunk(tmp_path):
    lessons = Lessons(lessons_in(tmp_path), 12, 3, SIZE, 0)
    model = ev13_model(truth=True, pixel_reader_normed=True, direct=30).train()
    # a plan to where the sea is, and one to where a mirror shows it
    model.plan_anchors[:, :, :2] = torch.tensor([[[-0.8, 0.6]], [[0.8, 0.6]]])
    before = model.reader_norm.seen.clone()
    lesson = Lesson(lessons, 6, 0)
    for _ in range(2):
        out = lesson.next(model, torch.device("cpu"))
    assert set(out) == {"round", "places", "sea"}
    assert all(torch.isfinite(v) for v in out.values())
    (out["round"] + out["places"] + out["sea"]).backward()
    assert model.frame_encoder.trunk[0].weight.grad.abs().sum() > 0
    assert model.places_head.net[1].weight.grad.abs().sum() > 0
    assert model.frame_encoder.reader.queries.grad.abs().sum() > 0
    assert model.plan_head.weight.grad.abs().sum() > 0  # the sea's
    assert torch.equal(model.reader_norm.seen, before)  # its films are not the players'


def test_a_resumed_run_gains_the_lessons_with_its_optimizer_state():
    from agentzero.policy.pixel_train import (
        LESSON_PARTS,
        load_optimizer,
        make_optimizer,
    )

    model = ev13_model().train()
    optimizer = make_optimizer(model, 1e-3, 1e-3, 0.01, 3e-3)
    model.pixel_parts(torch.zeros(1, 2, 3, 3, *SIZE, dtype=torch.uint8))[
        0
    ].sum().backward()
    optimizer.step()
    grown = ev13_model(truth=True).train()
    moved = make_optimizer(grown, 1e-3, 1e-3, 0.01, 3e-3)
    new = [p for n, p in grown.named_parameters() if n.startswith(LESSON_PARTS)]
    last = [p for g in moved.param_groups[-2:] for p in g["params"]]
    assert {id(p) for p in last} == {id(p) for p in new}
    assert all(g["lr"] == 3e-3 for g in moved.param_groups[-2:])
    assert load_optimizer(moved, optimizer.state_dict()) == (len(new), 0)
