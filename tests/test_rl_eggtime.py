"""The golden egg distance on a small stage made here: a flat square of ground around the basket."""

import struct
from itertools import pairwise

import numpy as np
import pytest

from agentzero.rl import eggtime as E

GROUND = 17.0
BASKET = E.BASKETS[2]
HALF, APART, CELL = 32.0, 4.0, 1.0


def flat_stage() -> E.Stage:
    cells = int(2 * HALF / CELL)
    heights = np.full((cells, cells, 1), GROUND, np.float32)
    walls = np.zeros((cells, cells), np.uint64)
    origin = BASKET[0] - HALF, BASKET[2] - HALF
    return E.Stage(heights, walls, walls > 0, origin, CELL, 0.6, -1.5, E.WATER[2])


def flat_places():
    """Places 4 units apart, each with its eight neighbours."""
    steps = np.arange(-HALF + APART, HALF, APART)
    n = len(steps)
    x, z = np.meshgrid(BASKET[0] + steps, BASKET[2] + steps, indexing="ij")
    places = np.stack([x.ravel(), np.full(n * n, GROUND), z.ravel()], 1)
    ways = []
    for i, j in np.ndindex(n, n):
        around = [(i + a, j + b) for a in (-1, 0, 1) for b in (-1, 0, 1) if a or b]
        around = [(a, b) for a, b in around if 0 <= a < n and 0 <= b < n]
        ways.append(
            [(a * n + b, APART * np.hypot(a - i, b - j), 0.0) for a, b in around]
        )
    return places, ways


@pytest.fixture(scope="module")
def home() -> E.Home:
    return E.Home(E.build(flat_stage(), *flat_places(), BASKET), BASKET)


def at(away: float) -> np.ndarray:
    """A place this far from the basket's middle."""
    return np.array([BASKET[0] + away, GROUND, BASKET[2]])


def test_eggs_at_the_basket_cost_the_hands_alone(home):
    for n in (1, 2, 3):
        assert home.seconds(at(3), n) == pytest.approx(n * (E.SCOOP + E.BANK) / 60)


def test_one_egg_far_out_is_thrown_in_rather_than_carried(home):
    egg = at(24) + [0, E.EGG, 0]
    carried, _ = home.plan([egg], at(24), options=(E.CARRY,))
    way = (24 - E.BANK_REACH - E.TAKE) / E.SWIM
    assert carried * 60 == pytest.approx(E.START + way + E.BANK, abs=2)
    seconds, steps = home.plan([egg], at(24))
    assert seconds < carried - 0.3
    assert steps[-1][0] == "throw" and steps[-1][2] == "basket"
    # With an empty tank there is nothing to throw with
    empty, _ = home.plan([egg], at(24), tank=0.0)
    assert seconds < empty <= carried + 0.01


def test_farther_and_more_take_longer(home):
    for n in (1, 3):
        far = [home.seconds(at(d), n) for d in (4, 10, 16, 22, 28)]
        assert all(a < b + 1e-6 for a, b in pairwise(far))
    assert home.seconds(at(20), 1) < home.seconds(at(20), 2) < home.seconds(at(20), 3)


def test_haul_says_what_is_home_in_time(home):
    eggs = [at(3) + [0, E.EGG, 0], at(28) + [0, E.EGG, 0]]
    said = home.haul(eggs, at(3), left=1.0)
    assert said["near"] == 1 and said["far"] == 0
    assert said["each"] == pytest.approx(said["all"] / 2)
    assert said["next"][0] == "swim"
    assert home.haul(eggs, at(3), left=60.0)["far"] == 2
    assert home.haul([], at(3)) == {
        "all": 0.0,
        "each": 0.0,
        "near": 0,
        "far": 0,
        "next": None,
    }
    # One in the hands at the basket needs only A
    assert home.haul([], at(3), held=1)["all"] == pytest.approx(E.BANK / 60)


def test_without_ink_the_way_takes_longer():
    bare = E.Home(
        E.build(flat_stage(), *flat_places(), BASKET, bare=True), BASKET, bare=True
    )
    way = (20 - E.BANK_REACH) / E.WALK
    assert bare.plan([at(20) + [0, E.EGG, 0]], at(20), 0.0)[0] * 60 > 0.9 * way


def test_an_egg_flies_by_the_law():
    way = E.flight(np.array([0.0, 0.5]), E.THROWS["stand"], 60)
    assert np.allclose(way[:, 0], E.HAND)
    first = np.hypot(*(way[0, 1] - way[0, 0]))
    assert first == pytest.approx(np.hypot(E.SPEED, E.LIFT))
    assert way[1, :, 1].max() > way[0, :, 1].max()
    assert np.degrees(E.elevation(1.0)) == pytest.approx(50.0)


def test_the_files_the_bot_shares(tmp_path, home):
    rooms = tmp_path / "rooms"
    head = b"GROM" + struct.pack("<I6f", 2, *at(0), *at(3))
    rooms.write_bytes(head + struct.pack("<BHff", 1, 1, 3.0, 0.5) + b"\0")
    places, ways = E.read_rooms(rooms)
    assert np.allclose(places, [at(0), at(3)]) and ways == [[(1, 3.0, 0.5)], []]

    stage = flat_stage()
    x, z, floors = E.home_map(home, stage, step=12.0, n=1)
    E.write_home_map(tmp_path / "map", x, z, floors)
    data = (tmp_path / "map").read_bytes()
    nx, nz, layers, x0, z0, step = struct.unpack_from("<3I3f", data)
    assert (nx, nz, layers, step) == (*floors.shape[:3], 12.0) and (x0, z0) == (
        x[0],
        z[0],
    )
    assert len(data) == 24 + 8 * nx * nz * layers
    middle = floors[np.abs(x - BASKET[0]).argmin(), np.abs(z - BASKET[2]).argmin(), 0]
    assert middle[0] == GROUND and middle[1] < floors[0, 0, 0, 1]
