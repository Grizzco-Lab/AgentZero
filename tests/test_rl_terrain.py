"""The height map's queries on a small map made here."""

import time

import numpy as np
import pytest

from agentzero.rl import terrain as T


def small_map() -> T.Terrain:
    """x and z from -20 to 20: a plateau at 10 for x < 5, sea past it; a wall from y 8 to
    14 at z = 3, for x < 0; a bridge at 16 over the plateau for -10 <= x < -5."""
    n = 80
    heights = np.full((n, n, 3), np.nan, np.float32)
    walls = np.zeros((n, n), np.uint64)
    xs = -20 + (np.arange(n) + 0.5) * 0.5
    heights[:, xs < 5, 0] = 10.0
    bridge = (xs >= -10) & (xs < -5)
    heights[:, bridge, 0] = 16.0
    heights[:, bridge, 1] = 10.0
    row = int((3 + 20) / 0.5)
    bits = sum(1 << i for i in range(16, 26))  # y 8 to 14 at 0.6 from -1.5
    walls[row, xs < 0] = bits
    return T.Terrain(heights, walls, (-20.0, -20.0), 0.5, 0.6, -1.5)


def test_directions_turn_clockwise_from_the_camera():
    world = small_map()
    # Looking along +x (yaw 90 degrees): direction 0 runs off the plateau at x = 5
    a = world.around((3.0, 10.0, 0.0), np.pi / 2, 9.0)
    assert a.height.shape == (T.DIRECTIONS, len(T.DISTANCES))
    assert a.height[0, 0] == 0.0 and not a.below_water[0, 0]
    assert np.isnan(a.height[0, 1]) and a.below_water[0, 1]
    assert not a.below_water[8, 2]
    # Looking along +z, the camera's right is -x with y up: on land; its left is the sea
    b = world.around((3.0, 10.0, 0.0), 0.0, 9.0)
    assert not b.below_water[4, 1]
    assert b.below_water[12, 1]


def test_camera_yaw():
    forward = np.array([1.0, 0.0, 0.0])
    rotation = np.array([[0.0, 0.0, -1.0], [0.0, 1.0, 0.0], -forward])
    assert T.camera_yaw(rotation) == pytest.approx(np.pi / 2)


def test_wall_between_only_at_body_height():
    world = small_map()
    # Looking along +z toward the wall at z = 3, from z = 0
    a = world.around((-2.0, 10.0, 0.0), 0.0, 9.0)
    assert list(a.wall[0]) == [False, False, True, True, True]
    assert not a.wall[8].any()
    # With the feet at 14 and more, the wall is under the body
    b = world.around((-2.0, 14.5, 0.0), 0.0, 9.0)
    assert not b.wall.any()


def test_layers_follow_the_feet():
    world = small_map()
    # At x = -7.5, under the bridge from y 10, on it from y 15.5
    x, z = np.array([-7.5]), np.array([0.0])
    assert world.ground(x, z, 10.0)[0] == 10.0
    assert world.ground(x, z, 15.5)[0] == 16.0
    assert world.ground(x, z, 5.0)[0] == 10.0  # none so low: the lowest above


def test_water_line_decides_what_is_below():
    world = small_map()
    assert not world.around((0.0, 10.0, 0.0), 0.0, 9.0).below_water[0, 0]
    assert world.around((0.0, 10.0, 0.0), 0.0, 15.0).below_water[0, 0]


def test_off_the_map_is_sea():
    a = small_map().around((19.0, 10.0, 19.0), 0.0, 9.0)
    assert a.below_water[:, 4].any()
    assert np.isnan(a.height[0, 4])


def test_one_call_is_well_under_a_millisecond():
    world = small_map()
    best = 1.0
    for _ in range(50):
        start = time.perf_counter()
        world.around((0.0, 10.0, 0.0), 0.3, 9.0)
        best = min(best, time.perf_counter() - start)
    assert best < 1e-3


def test_what_stands_between_an_eye_and_a_place_hides_it():
    heights = np.full((80, 80, 3), np.nan, np.float32)
    heights[..., 0] = 0.0
    heights[40, :, 0] = 3.0  # a block 3 high at z 0 to 0.5
    walls = np.zeros((80, 80), np.uint64)
    walls[20, :] = np.uint64(1) << np.uint64(4)  # a face at z -10, from 0.9 to 1.5 up
    ground = T.Terrain(heights, walls, (-20.0, -20.0), 0.5, 0.6, -1.5)
    eye = np.array([0.0, 4.0, 5.0])
    near, behind, far = [2.0, 0.0, 3.0], [0.0, 0.0, -1.5], [0.0, 0.0, -9.0]
    over = [0.0, 3.0, -9.0]
    got = ground.hides(eye, np.array([near, behind, far, over]))
    assert got.tolist() == [False, True, True, False]
    # past the face, over it and through it
    low = np.array([0.0, 1.2, -7.0])
    past = np.array([[0.0, 1.2, -13.0], [0.0, 3.0, -13.0]])
    assert ground.hides(low, past).tolist() == [True, False]
    assert not ground.hides(eye, np.zeros((0, 3))).any()


def test_a_wall_stands_in_the_way_of_a_body_at_its_height():
    world = small_map()
    x, z = np.array([-8.0, -8.0, 3.0, -8.0]), np.array([3.2, 3.2, 3.2, 6.0])
    assert world.steep(x, z, np.array([10.0, 16.0, 10.0, 10.0])).tolist() == [True, False, False, False]
