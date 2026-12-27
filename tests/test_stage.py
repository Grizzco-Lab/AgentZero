"""The stage known by heart: what a camera's cells show of it, where the camera stands by
them, and what is round the player from there."""

import math
import struct

import numpy as np
import pytest
import torch

from agentzero.policy.around import (
    CLOSE_AT,
    RAYS,
    SAID,
    STAND,
    TIDES,
    WATER_AT,
    WAYS,
    RoundHead,
    split,
    unplaced,
)
from agentzero.policy.stage import (
    NOWHERE,
    Blocks,
    Heart,
    Placed,
    Plan,
    asked,
    axes_of,
    heart_loss,
    shown,
    stage_loss,
    stand,
    standing_at,
)
from agentzero.rl.drill import SHORE, free
from agentzero.rl.terrain import Terrain


def small_stage() -> Terrain:
    """x and z from -20 to 20: ground at 10 where x < 5, nothing past it; a bridge over it
    at 16 for -10 <= x < -5; a wall from y 8 to 14 at z = 3, for -4 <= x < 0."""
    n = 80
    heights = np.full((n, n, 3), np.nan, np.float32)
    walls = np.zeros((n, n), np.uint64)
    xs = -20 + (np.arange(n) + 0.5) * 0.5
    heights[:, xs < 5, 0] = 10.0
    bridge = (xs >= -10) & (xs < -5)
    heights[:, bridge, 0], heights[:, bridge, 1] = 16.0, 10.0
    bits = sum(1 << i for i in range(16, 26))
    walls[46, (xs >= -4) & (xs < 0)] = bits
    return Terrain(heights, walls, (-20.0, -20.0), 0.5, 0.6, -1.5)


TIDE = np.float32([5.0, 9.0, 12.0]), np.float32([[0, 10, 0], [-9, 10, 4], [3, 10, 3]])
"""The tides of the small stage: the water's levels and where the basket is at each."""


def test_a_cameras_axes_are_the_games():
    ahead = axes_of(torch.tensor([0.0, math.pi / 2]), torch.zeros(2))
    # looking along +z its right is -x; along +x it is +z
    assert torch.allclose(ahead[0], torch.tensor([[-1.0, 0, 0], [0, 1, 0], [0, 0, 1]]))
    right = torch.tensor([[0.0, 0, 1], [0, 1, 0], [1, 0, 0]])
    assert torch.allclose(ahead[1], right, atol=1e-6)


def test_the_cells_asked_show_the_stage():
    cells, rays = asked(23, 40)
    assert 280 < len(cells) == len(rays) < 400
    assert torch.allclose(rays.norm(dim=-1), torch.ones(len(rays)))
    row, column = cells // 40, cells % 40
    # the first look up, the last down to the right, and none at the player
    assert rays[0, 1] > 0 > rays[-1, 1] and rays[-1, 0] > 0
    assert not ((row > 11) & (row < 20) & (column > 16) & (column < 23)).any()
    # a cell is 16 lines of the 360 high, the camera's half height 0.522 of its depth
    y = 1 - (row + 0.5) * 32 / 360
    assert torch.allclose(rays[:, 1] / rays[:, 2], y * 0.522, atol=1e-5)
    assert len(asked(4, 6)[0]) > 2


def test_a_camera_is_found_by_what_its_cells_show():
    gen = torch.Generator().manual_seed(0)
    n, rays = 40, asked(23, 40)[1]
    k = len(rays)
    yaw = torch.rand(n, generator=gen) * 2 * math.pi - math.pi
    pitch = torch.rand(n, generator=gen) * 0.6 - 0.5
    eye = torch.randn(n, 3, generator=gen) * torch.tensor([15.0, 3.0, 15.0])
    far = 4 + 20 * torch.rand(n, k, generator=gen)
    looks = torch.einsum("rk,nkj->nrj", rays, axes_of(yaw, pitch))
    points = eye[:, None] + looks * far[..., None]
    points = points + 0.5 * torch.randn(points.shape, generator=gen)
    said = torch.cat([points, far.log()[..., None], torch.zeros(n, k, 1)], -1)
    wrong = torch.rand(n, k, generator=gen) < 0.4  # they show another place
    said[..., :3] = torch.where(
        wrong[..., None], said[..., :3] + 12 * torch.randn(points.shape), said[..., :3]
    )
    place, turned, agree, left = stand(said, rays, pitch)
    assert (place - eye).norm(dim=-1).quantile(0.9) < 0.5
    out = (turned - yaw + math.pi) % (2 * math.pi) - math.pi
    assert out.abs().quantile(0.9) < math.radians(2)
    assert (agree > 0.4).all() and (left < 2).all()
    # what is said of a cell that has no say changes nothing
    use = (~wrong).float()
    said[..., :3] = torch.where(wrong[..., None], 99.0, said[..., :3])
    assert (stand(said, rays, pitch, use)[0] - eye).norm(dim=-1).max() < 0.4


def test_the_blocks_stop_a_ray_where_the_stage_does(tmp_path):
    wall = [
        [(-4, 10, 3), (0, 10, 3), (-4, 14, 3)],
        [(0, 14, 3), (0, 10, 3), (-4, 14, 3)],
    ]
    raw = struct.pack("<4sI", b"GBTS", 2) + np.array(wall, "<f4").tobytes()
    (tmp_path / "small.tris").write_bytes(raw)
    blocks = Blocks.make(small_stage(), tmp_path / "small.tris", *TIDE)
    blocks.save(tmp_path / "blocks.npz")
    again = Blocks.load(tmp_path / "blocks.npz")
    assert torch.equal(blocks.blocks, again.blocks)
    eye = torch.tensor([[-2.0, 12.0, -7.0], [6.0, 12.0, 0.0]])
    down = torch.tensor([[0.0, 0.0, 1.0], [0.0, -1.0, 0.0], [0.0, 1.0, 0.0]])
    far, water = again.meets(eye, down.expand(2, 3, 3), torch.tensor([9.0, 9.0]))
    # the wall ten units on, the ground two below, and nothing above
    assert far[0].tolist() == pytest.approx([10, 2, math.inf], abs=0.3)
    assert not water[0].any()
    # past the edge there is the water, and nothing ahead
    assert far[1].tolist() == pytest.approx([math.inf, 3, math.inf], abs=0.3)
    assert water[1].tolist() == [False, True, False]


def test_the_plan_says_what_the_rules_reckon():
    stage, gen = small_stage(), np.random.default_rng(0)
    feet = np.stack(
        [gen.uniform(-15, 4.9, 60), np.full(60, 10.0), gen.uniform(-9, 9, 60)], 1
    )
    feet[:20, 0], feet[:20, 1] = gen.uniform(-10, -5, 20), 16.0  # on the bridge
    yaw, level = gen.uniform(-3, 3, 60), np.full(60, 9.0)
    way = yaw[:, None] - np.arange(WAYS) * 2 * np.pi / WAYS
    x, y, z = torch.from_numpy(feet).float().T
    plan = Plan()
    assert not plan.known
    plan.learn(stage, *TIDE)
    assert plan.known
    water, shut = plan.round(
        x, y, z, torch.from_numpy(yaw).float(), torch.full((60,), 9.0)
    )
    assert water.shape == (60, WAYS, len(WATER_AT))
    for i in range(60):
        at = [feet[i, 0] + np.outer(np.sin(way[i]), WATER_AT)]
        at.append(feet[i, 2] + np.outer(np.cos(way[i]), WATER_AT))
        ground = stage.ground(*at, feet[i, 1])
        assert np.array_equal(water[i].numpy(), ~(ground >= 9.0))
        ways = np.stack([np.sin(way[i]), np.cos(way[i])], 1)
        room = free(stage, feet[i : i + 1], level[i : i + 1], ways, CLOSE_AT[-1] + 1)[0]
        want = room[:, None] + SHORE < np.array(CLOSE_AT)
        assert (shut[i].numpy() != want).mean() < 0.03
    # off the map there is water
    far = plan.round(*torch.tensor([[60.0], [10.0], [0.0], [0.0]]), torch.tensor([9.0]))
    assert far[0].all()


def walked(n: int, count: int, gen, out: float = 0.5):
    """The maps of windows of a player that walks and turns about the small stage, with
    where each picture shows them to stand (one in four of them somewhere else), and where
    they stand at the end and the yaw of their camera."""
    step = torch.randn(n, count, 3, generator=gen) * torch.tensor([0.15, 0.2, 0.3])
    yaw = torch.rand(n, 1, generator=gen) * 6 - step[..., 0].cumsum(1)
    ahead = torch.stack([yaw.sin(), yaw.cos()], -1)
    right = torch.stack([-yaw.cos(), yaw.sin()], -1)
    stood = (step[..., 1:2] * right + step[..., 2:] * ahead).cumsum(1)
    said = stood + out * 0.7 * torch.randn(stood.shape, generator=gen)
    wrong = torch.rand(n, count, 1, generator=gen) < 0.25
    said = torch.where(wrong, said + 15 * torch.randn(said.shape, generator=gen), said)
    rays = torch.zeros(n, count, RAYS)
    rays[..., -STAND - 11 : -STAND - 8] = step
    tide = torch.tensor([-2.0, 3.0, 0.0]).expand(n, count, TIDES)
    high, log = torch.full((n, count), 10.0), torch.full((n, count), math.log(out))
    where = [said[..., 0], high, said[..., 1], yaw.sin(), yaw.cos(), log]
    rays[..., -STAND:] = torch.cat([torch.stack(where, -1), tide], -1)
    return (
        rays,
        torch.stack([stood[:, -1, 0], high[:, -1], stood[:, -1, 1]], 1),
        yaw[:, -1],
    )


def test_where_one_stands_is_joined_from_a_windows_pictures():
    gen = torch.Generator().manual_seed(0)
    rays, stood, yaw = walked(50, 80, gen)
    assert torch.equal(split(rays)[1], rays[..., -STAND - 11 : -STAND - 8])
    heart = Heart(16)
    place, turned, _, tide = heart.where(rays)
    assert (place - stood).norm(dim=-1).quantile(0.9) < 0.6
    off = (turned - yaw + math.pi) % (2 * math.pi) - math.pi
    assert off.abs().max() < 0.02 and (tide.argmax(1) == 1).all()
    # it learns how far out that is
    camera = torch.cat([stood, yaw[:, None], torch.zeros(50, 5)], 1)
    camera[:10] = torch.nan
    optimizer = torch.optim.Adam(heart.sure.parameters(), 0.05)
    for _ in range(200):
        loss, off = heart_loss(heart, rays, camera)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    assert len(off) == 40
    assert heart.where(rays)[2].exp().median() < 2 * off.median()
    # with no picture that shows a place there is none
    nowhere = unplaced(rays, torch.ones(50, dtype=torch.bool))
    assert torch.equal(nowhere[..., :-STAND], rays[..., :-STAND])
    assert (heart.where(nowhere)[2] == NOWHERE).all()
    # nor do pictures from before the film began count
    rays[:, :40, -STAND:] = 0
    assert (heart.where(rays)[0] - stood).norm(dim=-1).quantile(0.9) < 0.8


def test_one_who_knows_the_stage_knows_what_is_behind_them():
    gen, plan = torch.Generator().manual_seed(1), Plan()
    plan.learn(small_stage(), *TIDE)
    rays, stood, yaw = walked(60, 80, gen, out=0.15)
    heart = Heart(16)
    # nothing known of the stage: nothing to say
    head = RoundHead(hidden=16)
    before = head(rays)
    heart.plan = head.heart.plan = plan
    assert torch.equal(head(rays), before)  # and nothing at first
    with torch.no_grad():
        heart.sure.of.bias[:] = -2.0
    said = heart.known(rays)[0]
    level = torch.full((60,), 9.0)
    water, shut = plan.round(*stood.T, yaw, level)
    says = said[..., : len(WATER_AT)] > 0
    assert (says != water).float().mean() < 0.02
    at = slice(len(WATER_AT), len(WATER_AT) + len(CLOSE_AT))
    assert ((said[..., at] > 0) != shut).float().mean() < 0.03
    # the basket of that tide, at -9, 4
    x, z = -9 - stood[:, 0], 4 - stood[:, 2]
    way = torch.rad2deg(yaw - torch.atan2(x, z)) / 15
    near = torch.hypot(x, z) < 12
    basket = said[..., -2:].sigmoid()
    miss = (basket.sum(-1).argmax(1) - way + WAYS / 2) % WAYS - WAYS / 2
    assert miss.abs().max() < 1
    assert ((basket[..., 0].max(1)[0] > 0.5) == near).float().mean() > 0.9
    # how it counts is learnt: the map gains it where it says so
    with torch.no_grad():
        heart.share[:] = 1.0
    more = heart(rays)[1]
    assert more.shape == (60, WAYS, SAID)
    assert torch.allclose(more[..., : len(WATER_AT)], said[..., : len(WATER_AT)])
    # with no place it says nothing
    nowhere = unplaced(rays, torch.ones(60, dtype=torch.bool))
    assert not heart(nowhere)[1].any()


def test_a_policy_keeps_the_stage_with_its_weights():
    head = RoundHead(hidden=16)
    head.heart.plan.learn(small_stage(), *TIDE)
    other = RoundHead(hidden=16)
    other.load_state_dict(head.state_dict())
    assert other.heart.plan.known
    assert torch.equal(other.heart.plan.walls, head.heart.plan.walls)
    # one from before it knows none
    old = {k: v for k, v in head.state_dict().items() if not k.startswith("heart.")}
    third = RoundHead(hidden=16)
    third.load_state_dict(old)
    assert not third.heart.plan.known


def test_what_the_cells_ought_to_say_is_the_stage(tmp_path):
    (tmp_path / "none.tris").write_bytes(struct.pack("<4sI", b"GBTS", 0))
    blocks = Blocks.make(small_stage(), tmp_path / "none.tris", *TIDE)
    placed = Placed(8, (23, 40), hidden=16, deep=1)
    gen = torch.Generator().manual_seed(0)
    yaw = torch.rand(6, generator=gen) * 6
    pitch = torch.full((6,), -0.3)
    feet = torch.tensor([[-2.0, 10.0, 0.0]]).expand(6, 3)
    back = torch.tensor([[0.0, 3.3, 6.2]]).expand(6, 3)
    camera = [feet, yaw[:, None], pitch[:, None], back, torch.full((6, 1), 9.0)]
    camera = torch.cat(camera, 1)
    eye, true, far, shows = shown(camera, placed.rays, blocks)
    axes = axes_of(yaw, pitch)
    assert torch.allclose(eye, feet + 3.3 * axes[:, 1] - 6.2 * axes[:, 2], atol=1e-5)
    # in half precision as in full
    with torch.autocast("cpu", torch.bfloat16):
        assert torch.equal(shown(camera, placed.rays, blocks)[1], true)
    right = [true, far.log()[..., None], torch.where(shows, -3.0, 3.0)[..., None]]
    right = torch.cat(right, -1)
    tide = torch.tensor([[-5.0, 9.0, -5.0]]).expand(6, 3)
    losses = []
    for aside in (0.0, 1.0):  # said right, and a unit beside it
        said = right + aside * torch.tensor([1.0, 0, 0, 0, 0])
        placed.points = lambda cells, said=said: (said[: len(cells)], tide)
        loss, off = stage_loss(
            placed, torch.zeros(6, 1, 8), camera, blocks, blocks.levels
        )
        losses.append(float(loss.detach()))
        assert off.max() < aside + 0.1 and off.min() > aside - 0.1
    assert losses[0] < losses[1] - 1
    # the place is where the feet are, before the camera
    pose = torch.tensor([[-17.2, 5.0, 5.0]]).expand(6, 3)
    level = eye[:, 1] - 5.0
    stands = standing_at(eye, yaw, torch.zeros(6), tide, pose)
    assert stands.shape == (6, STAND) and torch.allclose(stands[:, 1], level)
    assert torch.allclose(
        torch.atan2(stands[:, 3], stands[:, 4]).cos(), yaw.cos(), atol=1e-5
    )
    # what is not known teaches nothing
    camera[:] = torch.nan
    loss, off = stage_loss(placed, torch.zeros(6, 1, 8), camera, blocks, blocks.levels)
    assert loss == 0 and not len(off)
