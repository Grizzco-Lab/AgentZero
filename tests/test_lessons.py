"""The lessons in seeing on made-up games: the truth of a row, what the heads
are graded by, the water a plan leads into, and a policy that takes them. No
GPU, no dataset."""

import json
import shutil
from copy import replace
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from test_ev13 import EV13, ev13_model
from test_pixels import SIZE, make_video

from agentzero.data.controller import BUTTON_NAMES
from agentzero.policy.around import (
    ASPECT,
    BASKET,
    CLOSE_AT,
    FALLS,
    HELD,
    LOOKED,
    MARK,
    MARKS,
    RAYS,
    SHUT,
    STAND,
    TAN_HALF_FOV,
    THINGS,
    TURN_REACH,
    TURN_STEP,
    WAS,
    Held,
    Mark,
    Rays,
    Turned,
    aside,
    danger_of,
    facing,
    in_picture,
    marks_aside,
    marks_of,
    places_round,
    remembered,
    turns,
)
from agentzero.policy.events import direct_width
from agentzero.policy.lessons import (
    AHEAD,
    DELAYS,
    DRILL,
    KINDS,
    NEAR,
    PACE,
    PIXELS_A_DEGREE,
    SAID,
    SEA_FRAMES,
    TELLING,
    WATER_AT,
    WAYS,
    Lesson,
    Lessons,
    Truth,
    _between,
    agreement,
    asides,
    camera_at,
    danger_loss,
    delays_of,
    faced,
    hands_of,
    held_loss,
    into_water,
    mark_loss,
    marked,
    next_inputs,
    nowhere,
    places_loss,
    round_loss,
    shore_at,
    shows,
    spots_loss,
    swung,
    targets_of,
    tides_of,
    to_come,
    truth_of,
    waters,
    wet_ahead,
)
from agentzero.policy.pixel_train import LESSON_LOSSES, LESSON_PARTS
from agentzero.policy.pixels import SHORTEST, PixelLive, cut_context
from agentzero.policy.stage import Blocks
from agentzero.policy.totals import (
    TOTAL_INDEX,
    held_runs,
    stick_vectors,
    totals_loss,
)
from agentzero.rl.drill import (
    ASIDE,
    BACK,
    BITES,
    BOMB,
    COMES,
    DOWN,
    EEL,
    EGG,
    FLEE,
    FLIPPER,
    HOVERS,
    HUNT,
    LAID,
    LID,
    LIES,
    LURE,
    MAWS,
    MISSILE,
    PAINTED,
    PRESS,
    PUT,
    PUTS,
    REAR,
    RISE,
    RISES,
    ROUND_IT,
    SCRAPPER,
    SINKS,
    SLAM,
    STEEL_EEL,
    STINGER,
    STRIKES,
    SWIM,
    TAKES,
    THROWS,
    UNDER,
    WALK,
    Drill,
    Falls,
    Sight,
    Weapon,
    ahead,
    dangers,
    film_of,
    refuge,
    towards,
    weapon_of,
    wrap,
)
from agentzero.rl.rows import Player, Row
from agentzero.rl.terrain import Terrain
from agentzero.rl.train import GYRO_LSB_DPS, GYRO_REST, STICK_FULL, STICK_REST

needs_ffmpeg = pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="no ffmpeg")


class Beach:
    """Ground at 0 where x < 4, nothing past it; what is farther off than ``sight``
    is behind something."""

    sight = 99.0

    def ground(self, x, z, feet):
        return np.where(np.asarray(x) < 4.0, 0.0, np.nan)

    def hides(self, eye, places):
        return np.linalg.norm(places - eye, axis=-1) > self.sight

    def steep(self, x, z, feet):
        return np.zeros(np.shape(x), bool)


class Endless(Beach):
    """Ground at 0 everywhere."""

    def ground(self, x, z, feet):
        return np.zeros(np.shape(x))


class Moment(SimpleNamespace):
    """A state's row, of the fields given."""

    player = property(lambda self: self.players[0])


def row(f: int, yaw: float = 0.0, **more):
    """The player at the origin, the camera 5 behind and 2 above, looking
    level along ``yaw`` (0: along z), the water a unit below the ground."""
    forward = np.array([np.sin(yaw), 0.0, np.cos(yaw)])
    right = np.array([-np.cos(yaw), 0.0, np.sin(yaw)])  # as the game's: z ahead, x left
    given = {
        "f": f,
        "in_job": True,
        "stage": 0,
        "wave": 0,
        "timer_frames": 3000,
        "camera_ok": True,
        "water_line": -1.0,
        "rotation": np.stack([right, [0.0, 1.0, 0.0], -forward]),
        "camera_position": -5 * forward + np.array([0.0, 2.0, 0.0]),
        "tan_half_fov": 0.5,
        "aspect": 16 / 9,
        "players": [SimpleNamespace(position=np.zeros(3), hp=1000, alive=1, motion=0)],
        "salmonids": [],
        "attacks": None,
        "eggs": [],
        "basket": np.array([0.0, 0.0, 10.0]),
    }
    return Moment(**(given | more))


def thing(x, z, kind=0, hp=(100,), who=None):
    record, activation = who or (round(10 * x), round(10 * z))
    return SimpleNamespace(
        position=np.array([x, 0.0, z]),
        kind=kind,
        hp=hp,
        record=record,
        activation=activation,
    )


@pytest.fixture(autouse=True)
def nobody_dead(monkeypatch):
    monkeypatch.setattr("agentzero.rl.reward.is_dead", lambda r: r.player.hp <= 0)


def test_the_truth_is_told_from_where_the_camera_looks():
    foes = [thing(-3.0, 3.0), thing(0.0, 8.0, kind=4), thing(0, 2, hp=(0,))]
    rows = [row(f, salmonids=foes, eggs=[thing(-3.0, 0.0)]) for f in range(100, 200)]
    rows[20].players = [SimpleNamespace(position=np.zeros(3), hp=0)]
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
    near, far = t.said[0, :, BASKET].T
    assert near.argmax() == 0 and far.max() == 0  # the basket, near
    kinds = t.kind[0].tolist()
    assert kinds.count(2) == 1 and kinds.count(3) == 1 and kinds.count(5) == 1
    x, y = t.xy[0, kinds.index(3)].tolist()
    assert abs(x) < 1e-3 and 0 < y < 0.5  # straight ahead, below the camera's level
    assert t.xy[0, kinds.index(2), 0] > 0.2  # to the right in the picture too
    assert (t.kind[2:] == -1).all()
    # what the picture shows of each, up its body: two ellipses of a Chum's, four of a
    # Steelhead's, the first behind the player's own figure, the last (its bomb) not
    # always there
    spots = t.spots[0][t.spots[0, :, 4] != -1]
    assert spots[:, 4].tolist() == [2, 2, -2, 3, 3, -2]
    assert spots[:, 5].tolist() == [0, 0, 1, 1, 1, 1]
    boss = spots[2:]
    assert boss[:, 0].abs().max() < 1e-3 and (boss[1:, 1] < boss[:-1, 1]).all()
    assert boss[0, 3] == pytest.approx(1.1 / (13 * 0.5), abs=0.01)  # 13 off the camera
    assert spots[0, 0] > 0.2 and (t.spots[2:, :, 4] == -1).all()
    # what the stage hides is in no place of the picture, but still round the player
    fog = Beach()
    fog.sight = 10.0
    hidden = targets_of(truth_of(rows, shown, fog), np.zeros(1, int))
    kinds = hidden.spots[0, :, 4].tolist()
    assert kinds.count(3) == 0 and kinds.count(-2) == 4  # something is where it was
    assert torch.equal(hidden.said[..., : FALLS.start], t.said[:1, :, : FALLS.start])
    assert (hidden.kind[0] == 3).sum() == 0 and (hidden.kind[0] == 2).sum() == 1
    assert (hidden.kind[0] >= 0).sum() < (t.kind[0] >= 0).sum()
    # turned to face the sea
    turned = targets_of(
        truth_of([row(0, np.pi / 2)], np.zeros(3), Beach()), np.zeros(1, int)
    )
    assert turned.said[0, 0, : len(WATER_AT)].tolist() == [
        float(d > 4) for d in WATER_AT
    ]


def test_the_tide_comes_in_during_the_countdown():
    def count(begins, w, now, wave=0, frames=range(0, 900, 50)):
        rows = [
            row(begins - 900 + f, water_line=w, wave=wave, timer_frames=6000)
            for f in frames
        ]
        return rows + [row(begins, water_line=w, wave=wave, timer_frames=5999)] * now

    high, normal, low = 15.0, 9.0, 6.5
    rows = count(2000, high, 1)
    got = dict(zip([r.f - 2000 for r in rows], waters(rows).tolist()))
    assert np.isnan(got[-900])  # still flying in
    assert got[-800] == got[-650] == normal and got[-400] == pytest.approx(12)
    assert got[-150] == got[-50] == got[0] == high
    # over before it began: the countdown from the hand-over
    cut = waters([r for r in rows if -816 <= r.f - 2000 <= -400])
    assert cut[0] == normal and cut[-1] == pytest.approx(12, abs=0.6)
    # a wave more, its tide low: how that one goes out is not known
    end = row(8000, water_line=high, timer_frames=0)
    more = [*rows, end, *count(9200, low, 1, wave=1)]
    after = waters(more)[len(rows) :]
    assert after[0] == after[1] == high and after[-1] == low
    assert np.isnan(after[8]) and after[-3] == low
    # and one as before: the same all the way
    same = [*rows, end, *count(9200, high, 1, wave=1)]
    assert (waters(same)[len(rows) :] == high).all()
    # what will be under within three seconds is called water already
    soon = dict(zip([r.f - 2000 for r in rows], to_come(rows, waters(rows)).tolist()))
    assert np.isnan(soon[-900]) and soon[-800] == normal
    assert soon[-400] == pytest.approx(12 + 6 * 150 / 500) and soon[-300] == high


def test_a_beach_about_to_go_under_is_water_on_the_map():
    class Slope(Beach):
        def ground(self, x, z, feet):
            return 11.0 - np.asarray(x) / 2  # up to the camera's right (x < 0)

    rows = [
        row(f, water_line=15.0, wave=0, timer_frames=6000 if f < 2000 else 5999)
        for f in range(1184, 2002, 2)
    ]
    for r in rows:
        r.players[0].position = np.array([0.0, 11.0, 0.0])
    truth = truth_of(rows, np.full(3, 1500), Slope())  # 10.8 high; 12.96 three on
    wet, under = (
        np.unpackbits(truth[k])[: 24 * 6].reshape(24, 6) for k in ("wet", "under")
    )
    assert wet[6].tolist() == [1, 1, 0, 0, 0, 0] and not under[6].any()
    assert wet[18].all() and under[18].tolist() == [1] * 6  # down to the left
    t = targets_of(truth, np.zeros(1, int))
    assert t.said[0, 6, :2].tolist() == [1, 1] and not (t.kind[0, 36:42] == 1).any()


def test_the_map_says_how_far_each_way_is_open_and_what_comes_down_there():
    rows = [row(f, attacks=[] if f < 100 else None) for f in range(0, 200, 2)]
    for r in rows:  # a wall 2 to the left (x = 6), an edge 9 to the right (x = -5)
        r.players[0].position = np.array([4.0, 0.0, 0.0])
    truth = truth_of(rows, np.arange(0, 200, 2), plain_land())
    falls = np.full((100, 6, 3), np.nan, np.float32)
    falls[:, 1] = 4.0, 5.0, 2.5  # 5 ahead, hurting within 2.5 of it
    t = targets_of(truth | {DRILL + "falls": falls}, np.arange(33))
    shut, coming = t.said[0, :, SHUT], t.said[0, :, FALLS]
    assert shut[18].tolist() == [float(d > 2) for d in CLOSE_AT]
    assert shut[21].tolist() == [float(d > 2 * 2**0.5) for d in CLOSE_AT]
    assert not shut[6].any() and not shut[0].any()
    assert coming[0].tolist() == [0, 1, 1, 0] and not coming[12].any()
    assert coming[1].tolist() == [0, 1, 1, 0] and coming[3].tolist() == [0, 0, 0, 0]
    # the recorder of the later rows did not tell, nor any that knows none
    told = t.said[:, :, FALLS].isfinite()
    assert told[:16].all() and not told[16:].any()
    assert t.said[:, :, : FALLS.start].isfinite().all()
    assert targets_of(truth, np.zeros(1, int)).said[..., FALLS].isnan().all()
    # and what is not known is not asked
    right = (t.said.nan_to_num(0.5) - 0.5) * 20
    loss = round_loss(right, t)
    right[16:, :, FALLS] = 9.0
    assert round_loss(right, t) == loss < 0.5
    right[0, :, FALLS] = 9.0
    assert round_loss(right, t) > loss + 0.1
    t.mirror_()
    assert t.said[0, 6, SHUT].tolist() == shut[18].tolist()


def test_one_close_by_is_at_all_the_ways_its_body_takes_up():
    def said(far, kind=0):  # straight ahead
        film = truth_of(
            [row(0, salmonids=[thing(0.0, far, kind=kind)])], np.zeros(3), Beach()
        )
        found = targets_of(film, np.zeros(1, int)).said[0, :, THINGS]
        return found[:, 3 if kind > 2 else 0]

    # a Chum's 1.6 units: 80 degrees of all there is from one unit off, 20 from 4.5
    ways = torch.arange(WAYS).float() * 15
    off = torch.minimum(ways, 360 - ways)
    assert (said(1.0)[off <= 30] == 1).all() and said(1.0)[off > 60].max() < 0.1
    assert (said(4.5)[off <= 0] == 1).all() and said(4.5)[off > 15].max() < 0.2
    assert said(4.0, kind=6)[off <= 15].min() == 1  # a Scrapper's, 3.8 wide


def test_a_mirrored_picture_has_its_truth_mirrored():
    truth = truth_of([row(0, salmonids=[thing(-3.0, 3.0)])], np.zeros(3), Beach())
    t = targets_of(truth, np.zeros(1, int))
    seen = t.take(slice(None))
    seen.mirror_()
    assert seen.mirrored.all() and not t.mirrored.any()
    assert seen.shore[0, 6] == t.shore[0, 18] < t.shore[0, 6]
    assert seen.said[0, :, len(WATER_AT)].argmax() == WAYS - 3
    assert torch.equal(seen.xy[..., 0], -t.xy[..., 0])
    assert torch.equal(seen.xy[..., 1], t.xy[..., 1])


def walk(steps: int, turn: float, x: float = 0.0, z: float = 0.0) -> list:
    """The rows of a player who walks ahead by 0.4 a row while the camera turns to the
    right by ``turn`` radians a row, past a lesser at (-3, 3)."""
    rows, yaw = [], 0.0
    for i in range(steps):
        one = row(
            6 * i, yaw, salmonids=[thing(-3.0, 3.0)], basket=np.array([0.0, 0, 10])
        )
        one.player.position = np.array([x, 0.0, z])
        one.camera_position = one.camera_position + one.player.position
        rows.append(one)
        yaw -= turn  # the camera's yaw grows to the left
        x, z = x + 0.4 * np.sin(yaw), z + 0.4 * np.cos(yaw)
    return rows


def maps_of(truth: Truth, seen: torch.Tensor) -> torch.Tensor:
    """The truth of rows as the maps of their pictures, which saw the ways ``seen``
    (``[N, WAYS]``)."""
    n = len(truth.said)
    seen = seen[..., None].float().expand(-1, -1, len(WATER_AT))
    said = (truth.said.nan_to_num() - 0.5) * 12
    looked = torch.cat([said, seen], -1).flatten(1)
    rest = torch.zeros(n, 3 + MARK + STAND)
    return torch.cat([looked, truth.moved.nan_to_num(), rest], -1)[None]


@pytest.mark.parametrize("turn", [0.0, 0.05, -0.05])
def test_what_a_picture_showed_stays_on_the_map(turn):
    shown = np.arange(0, 6 * 40, 2)
    rows = walk(40, turn, x=2.0)
    truth = truth_of(rows, shown, Beach())
    t = targets_of(truth, np.flatnonzero(truth["alive"]))
    step = t.moved[2]
    assert step[0] == pytest.approx(turn, abs=1e-4)
    assert step[2] == pytest.approx(0.4, abs=0.01) and abs(step[1]) < 0.02
    # every picture saw only the ways ahead of it, but for the last: it saw nothing
    ahead = torch.cos(torch.arange(WAYS) * 2 * torch.pi / WAYS) > 0.5
    seen = ahead.expand(len(t.said), -1).clone()
    seen[-1] = False
    said, weight = (v[0, 2] for v in remembered(maps_of(t, seen)))
    known = weight > 0.5
    water = len(WATER_AT)
    now = t.said[-1] > 0.5
    # where the pictures before had it, it is; within a step of the shore either way
    sure = known[:, :water] & (said[:, :water].abs() > 3)
    assert sure.sum() > 40
    assert ((said[:, :water] > 0) == now[:, :water])[sure].float().mean() > 0.97
    # which ways are shut there too, near enough: it is from here that they are asked now
    said, shut = said[:, SHUT], now[:, SHUT]
    sure = known[:, SHUT] & (said.abs() > 3)
    assert sure.sum() > 30 and ((said > 0) == shut)[sure].float().mean() > 0.9
    # what lies behind now was seen, and is still there
    behind = torch.cos(torch.arange(WAYS) * 2 * torch.pi / WAYS) < -0.5
    assert known[behind][:, :3].float().mean() > 0.95
    # standing still, a picture's map is what it says of now
    alone = maps_of(t.take(torch.tensor([-1] * 5)), torch.ones(5, WAYS))
    alone[..., LOOKED : LOOKED + 3] = 0
    said = remembered(alone)[0][0, 2]
    assert torch.allclose(
        said, alone[0, 0, :LOOKED].view(WAYS, -1)[:, :SAID], atol=1e-3
    )


def test_a_mirrored_game_is_remembered_mirrored():
    truth = truth_of(walk(20, 0.05, x=2.0), np.arange(0, 120, 2), Beach())
    t = targets_of(truth, np.flatnonzero(truth["alive"]))
    every = torch.ones(len(t.said), WAYS)
    want = remembered(maps_of(t, every))[0]
    other = t.take(slice(None))
    other.mirror_()
    got = remembered(maps_of(other, every))[0]
    assert torch.allclose(got, want[:, :, -torch.arange(WAYS)], atol=1e-3)


def test_the_ground_is_in_the_picture_where_the_camera_shows_it():
    """Against the truth's own projection, by the game's camera."""
    one = row(0, 0.3)
    one.tan_half_fov = 0.522
    pitch = np.radians(-20)
    flat = -one.rotation[2]
    forward = np.cos(pitch) * flat + np.array([0, np.sin(pitch), 0])
    up = np.cross(-forward, one.rotation[0])
    one.rotation = np.stack([one.rotation[0], up, -forward])
    one.camera_position = -6.2 * flat + np.array([0.0, 4.2, 0.0])
    truth = truth_of([one], np.zeros(3), Endless())
    t = targets_of(truth, np.zeros(1, int))
    assert t.pose[0].tolist() == pytest.approx([-20, 6.2, 4.2], abs=0.02)
    right, ahead = places_round(WATER_AT)
    xy, there, _ = in_picture(t.pose, right[None], ahead[None])
    places = torch.from_numpy(truth["places"][:1].astype(np.float32)).view(
        1, WAYS, -1, 2
    )
    shown = there & (places.abs() < 0.98).all(-1)
    assert shown.sum() > 25 and (there[0, 0]).all() and not there[0, 12, 3:].any()
    assert torch.allclose(xy[shown], places[shown], atol=0.02)


def sea_to_the_right() -> torch.Tensor:
    """A straight shore 3 units to the right."""
    way = torch.arange(WAYS) * 2 * np.pi / WAYS
    return torch.where(way.sin() > 0.13, 3 / way.sin(), 24.0).clamp(max=24.0)[None]


def filmed(yaws, pose=(-14.0, 6.2, 3.3), size=(180, 320)):
    """Grey pictures ``[1, len(yaws), H, W]`` of a patterned ground and sky from
    behind a player who stands still, the camera turned by ``yaws`` (degrees)."""
    rng = np.random.default_rng(5)
    v, u = np.meshgrid(*(np.linspace(-1, 1, n) for n in size), indexing="ij")
    pitch, behind, high = pose
    sin, cos = np.sin(np.radians(pitch)), np.cos(np.radians(pitch))
    right, rise = u * ASPECT * TAN_HALF_FOV, -v * TAN_HALF_FOV
    up, on = sin + rise * cos, cos - rise * sin
    ground = up < -0.02
    far = np.where(ground, high / np.where(ground, -up, 1.0), 0.0)
    waves = (
        rng.normal(0, 1.2, (12, 2)),
        rng.uniform(0, 6.3, 12),
        rng.integers(2, 25, 12),
    )
    pictures = []
    for yaw in np.radians(yaws):
        x, z = right * far, on * far - behind
        x, z = x * np.cos(yaw) + z * np.sin(yaw), z * np.cos(yaw) - x * np.sin(yaw)
        way = np.arctan2(right, on) + yaw
        picture = 0
        for (a, b), at, times in zip(*waves):
            low, sky = np.sin(a * x + b * z + at), np.sin(times * way + at)
            picture = picture + np.where(ground, low, sky)
        pictures.append(np.clip(128 + 18 * picture, 0, 255))
    return torch.from_numpy(np.stack(pictures))[None].float(), torch.tensor([pose])


@pytest.mark.parametrize("turn", [0.0, 7.5, -13.5, 24.0])
def test_the_cameras_turn_is_where_its_pictures_lie_on_one_another(turn):
    lies = turns(*filmed([0.0, turn, 2 * turn]))
    assert lies.shape == (1, 2, 4, 2 * TURN_REACH + 1)
    assert lies.min() >= -1 and lies.max() <= 1
    best = (lies.argmax(-1) - TURN_REACH) * TURN_STEP
    assert (best - turn).abs().max() <= TURN_STEP, best  # on the ground and above it


def test_a_step_is_set_right_by_its_pictures():
    turned = Turned(2)
    lies = turns(*filmed([0.0, 6.0, 15.0]))
    own = torch.tensor([[0.1, 0.3, -0.2]])
    assert torch.equal(turned(lies, own), own)  # nothing at first
    with torch.no_grad():
        turned.out[-1].bias[0] = 1.0
        turned.sharp += 3.0
    got = turned(lies, own)
    # two pairs of the three between two positions turned 15 degrees
    assert float(got[0, 0].detach()) == pytest.approx(np.radians(22.5), abs=0.03)
    assert torch.equal(got[:, 1:], own[:, 1:])
    # a policy from before it has none of its weights, and says what it said
    rays = Rays(8, 16, (4, 6), frames=3)
    older = rays.state_dict().items()
    older = {k: v.clone() for k, v in older if "turned." not in k}
    with torch.no_grad():
        rays.pose[-1].bias += 1.0
    assert not any("turned" in k for k in Rays(8, 16, (4, 6)).state_dict())
    rays.load_state_dict(older)
    assert torch.equal(rays.pose[-1].bias, older["pose.4.bias"])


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
    alive = torch.ones(n, dtype=torch.bool)
    hands = next_inputs({}, np.arange(n), alive.numpy())
    unknown = torch.full((n, 3), torch.nan)
    nothing = torch.full((n, 19, 6), -1.0)
    mark = torch.tensor([0.0, 0.0, 1.0, -1.0]).repeat(n, 1)
    danger = torch.full((n, WAYS + 1), torch.nan)
    seen = (unknown, unknown.clone(), nothing, mark, danger, mark.clone())
    seen += (torch.full((n, 9), torch.nan), torch.zeros(n, dtype=torch.bool))
    return Truth(alive, said, shore, xy, kind, *hands, *seen)


def plan(x: float, y: float, turn: float = 0.0) -> torch.Tensor:
    one = torch.tensor([x, y, turn, 0.0])
    return one.expand(1, 1, 60, 4).clone()


def test_how_far_a_plan_goes_into_the_water():
    truth = truth_with(sea_to_the_right())
    even, on = torch.zeros(1, 1), torch.ones(1)
    right, ahead = plan(1.0, 0.0), plan(0.0, 1.0)
    assert into_water(right, even, on, truth) == pytest.approx(0.5, abs=0.02)  # 3 of 6
    assert into_water(ahead, even, on, truth) == 0
    half = into_water(plan(0.5, 0.0), even, on, truth)  # played all the way too
    assert half == into_water(right, even, on, truth)
    assert into_water(right, even, 0 * on, truth) == 0  # it stands
    # ahead while the camera turns to the right (its label negative) leads there too
    assert into_water(turning(-90), even, on, truth) > 0.3
    assert into_water(turning(90), even, on, truth) == 0
    # no water near: nothing to go into
    assert into_water(right, even, on, truth_with(torch.full((1, WAYS), 24.0))) == 0


def turning(degrees: float) -> torch.Tensor:
    """Ahead, the camera turned to the left by so much in the first 5 frames."""
    p = plan(0.0, 1.0, degrees * PIXELS_A_DEGREE / 5)
    p[..., 5:, 2] = 0
    return p


def test_a_policy_knows_which_of_its_plans_lead_into_the_water_it_speaks_of():
    ways = [plan(1.0, 0.0), plan(0.0, 1.0), turning(-90), turning(90)]
    plans = torch.cat(ways, 1)
    truth = truth_with(sea_to_the_right())
    said = (truth.said - 0.5) * 20
    wet = wet_ahead(plans, said)
    assert wet.shape == (1, 4)
    assert (wet[0] > 0.4).tolist() == [True, False, True, False]
    assert wet[0, 1] < 0.01 and wet[0, 3] < 0.01
    # unsure of everything: as unsure of each plan, its loss's weight taken off
    unsure = wet_ahead(plans, torch.full((1, WAYS, SAID), np.log(3.0)))
    assert unsure[0].tolist() == pytest.approx([0.5] * 4, abs=1e-5)
    # standing still leads nowhere
    assert wet_ahead(plan(0.0, 0.0), said) < 0.01


def test_water_sooner_on_the_way_is_worse():
    def ahead_from(distance: float) -> torch.Tensor:  # the map's logits
        said = torch.full((1, WAYS, SAID), -10.0)
        for k, far in enumerate(WATER_AT):
            if far >= distance:
                said[:, [22, 23, 0, 1, 2], k] = 10.0
        return said

    straight = torch.zeros(1, 1, 60, 4)
    straight[..., 1] = 1.0
    turning = straight.clone()  # half a second straight on, then back
    turning[:, :, 15:, 1] = -1.0
    plans = torch.cat([straight, turning], 1)
    soon, later, last, far = (wet_ahead(plans, ahead_from(d))[0] for d in (3, 5, 8, 12))
    assert soon[0] > 0.95 and soon[1] > 0.95
    assert 0.6 < later[0] < 0.8  # past half a second: it can still turn round
    assert 0.1 < last[0] < 0.3 and last[1] < 0.05  # it turns in time
    assert far.amax() < 0.01  # most ways out lead there some time


def test_how_dangerous_each_way_is_is_asked_of_the_map():
    torch.manual_seed(0)
    model = ev13_model(truth=True, direct=30).eval()
    states, said = (
        torch.randn(3, 1, model.plan_head.in_features),
        torch.randn(3, WAYS, SAID),
    )
    model.plan_head.weight.data.normal_(0, 0.02)
    alone, asked = model.direct_outputs(states), model.direct_outputs(states, said)
    assert "dangers" not in alone and asked["dangers"].shape == (3, 1, WAYS + 1)
    assert not asked["risks"].any()  # nothing at first
    # turn the map, or hold it to a mirror, and what it says goes along
    head = model.danger_head
    head.go.weight.data.normal_()
    head.stay.weight.data.normal_()
    ways, stay = head(said).split([WAYS, 1], 1)
    assert ways.std() > 0.01
    mirror = -torch.arange(WAYS) % WAYS
    for other, back in (
        (said.roll(5, 1), ways.roll(5, 1)),
        (said[:, mirror], ways[:, mirror]),
    ):
        got = head(other)
        assert torch.allclose(got, torch.cat([back, stay], 1), atol=1e-4)
    # what its own way costs is said of each plan, and its score is what it was
    dangers = torch.zeros(1, WAYS + 1, requires_grad=True)
    costs = dangers + 9.0 * (torch.arange(WAYS + 1) == WAYS // 4)  # to the right
    head.forward = lambda said: costs
    model.plan_anchors[:, :, :2] = torch.tensor([[[1.0, 0.0]], [[-1.0, 0.0]]])
    model.plan_head.weight.data.zero_()
    states = torch.zeros(1, 1, model.plan_head.in_features)
    out = model.direct_outputs(states, said[:1])
    assert out["risks"][0, 0].tolist() == pytest.approx([9.0, 0.0], abs=1e-3)
    assert torch.equal(out["scores"], model.direct_outputs(states)["scores"])
    assert not out["risks"].requires_grad and out["dangers"].requires_grad


def test_the_danger_of_a_way_is_read_between_its_two():
    dangers = torch.randn(2, WAYS + 1)
    step = 2 * np.pi / WAYS
    at = torch.tensor([[0.0, 3 * step, -step, 3.5 * step]]).expand(2, 4)
    got = danger_of(dangers, at, torch.ones(2, 4))
    assert torch.allclose(got[:, :2], dangers[:, [0, 3]], atol=1e-4)
    assert torch.allclose(got[:, 2], dangers[:, WAYS - 1], atol=1e-4)
    assert torch.allclose(got[:, 3], (dangers[:, 3] + dangers[:, 4]) / 2, atol=1e-4)
    stay = dangers[:, WAYS:].expand(2, 4)  # one that hardly goes
    assert torch.equal(danger_of(dangers, at, torch.zeros(2, 4)), stay)
    half = danger_of(dangers, at, torch.full((2, 4), 0.5))
    assert torch.allclose(half, (got + stay) / 2, atol=1e-5)


def test_the_danger_is_learnt_as_the_mean_of_what_there_was():
    truth = truth_with(sea_to_the_right().expand(4, -1))
    truth.danger[:3] = 0.0  # of the last nothing is known
    truth.danger[0, 5] = 6.0  # two moments of one map, someone there in the first

    def loss(there: float) -> float:
        said = torch.zeros(4, WAYS + 1)
        said[:2, 5] = there
        return float(danger_loss(said, truth))

    assert loss(3.0) < min(loss(2.5), loss(3.5))
    truth.danger[2, WAYS] = 2.0  # it is dangerous to stay: it counts for four
    truth.danger[1:3, 7], truth.danger[0, 5] = 1.0, 80.0
    said = torch.zeros(4, WAYS + 1, requires_grad=True)
    danger_loss(said, truth).backward()
    assert said.grad[2, 7] == pytest.approx(4 * float(said.grad[1, 7]))
    assert said.grad[3].abs().sum() == 0
    most = said.grad[0, 5].clone()
    truth.danger[0, 5] = 8.0  # more is no worse
    said.grad = None
    danger_loss(said, truth).backward()
    assert said.grad[0, 5] == most


def test_live_play_shuns_the_plan_its_own_map_shows_in_the_water():
    model = ev13_model(truth=True, direct=30).eval()
    model.plan_anchors[:, :, :2] = torch.tensor([[[1.0, 0.0]], [[-1.0, 0.0]]])
    right = (truth_with(sea_to_the_right()).said - 0.5) * 20
    left = right[:, -torch.arange(WAYS)]

    def chosen(said: torch.Tensor, shun: float) -> int:
        model.round_head.forward = lambda rays: said
        live = PixelLive(model)
        live.shun = shun
        live.step(torch.zeros(3, *SIZE, dtype=torch.uint8))
        return live.chosen

    assert chosen(right, 0.0) == chosen(left, 0.0)
    assert (chosen(right, 100.0), chosen(left, 100.0)) == (1, 0)


def test_live_play_heeds_the_danger_it_says():
    model = ev13_model(truth=True, direct=30).eval()
    model.plan_anchors[:, :, :2] = torch.tensor([[[1.0, 0.0]], [[-1.0, 0.0]]])
    model.plan_head.bias.data[-2:] = torch.tensor([0.0, 2.0])  # rather to the left
    dangers = torch.zeros(1, WAYS + 1)
    dangers[:, 17:20] = 1.5  # which is the more dangerous
    model.danger_head.forward = lambda said: dangers

    def chosen(heed: float) -> int:
        live = PixelLive(model)
        live.heed = heed
        live.step(torch.zeros(3, *SIZE, dtype=torch.uint8))
        return live.chosen

    assert (chosen(1.0), chosen(3.0)) == (1, 0)
    assert PixelLive(model).heed == 0


def test_every_cell_says_whether_it_shows_an_enemy():
    truth = truth_of([row(0, salmonids=[thing(-3.0, 3.0)])], np.zeros(3), Beach())
    t = targets_of(truth, np.zeros(1, int))
    x, y = torch.meshgrid(
        (torch.arange(40) + 0.5) / 20 - 1,
        (torch.arange(23) + 0.5) / 11.5 - 1,
        indexing="xy",
    )
    on, may, counts = shows(t, x.reshape(1, -1), y.reshape(1, -1), 1 / 23)
    u, v = t.xy[0, 144].tolist()  # a place on it, and one well above it
    column, line = int((u + 1) * 20), int((v + 1) * 11.5)
    there = on[0, :, 0].view(23, 40)
    assert there[line, column] and not there[line - 6, column] and not on[..., 1].any()
    assert (on <= may).all() and may.sum() > on.sum()
    # a Chum's two ellipses, each counting by the root of its cells
    root = (int(on.sum()) / 2) ** 0.5
    assert float(counts.sum()) == pytest.approx(2 * root, rel=0.1)
    logits = torch.full((1, 23 * 40, len(KINDS)), -8.0)
    empty = spots_loss(logits, t, (23, 40))
    logits[..., 1][on[..., 0]] = 8.0
    found = spots_loss(logits, t, (23, 40))
    assert found < 0.1 * empty
    logits[0, 40 * 3 + 5, 1] = 8.0  # one more, where there is none
    assert spots_loss(logits, t, (23, 40)) > found + 0.1
    logits[0, 40 * 3 + 5, 1] = -8.0
    logits[..., 1:3] = logits[..., 1:3].flip(-1)  # a boss, it says
    assert spots_loss(logits, t, (23, 40)) > empty
    logits[..., 1:3] = logits[..., 1:3].flip(-1)
    # mirrored, the enemy is on the other side
    t.mirror_()
    mirrored = logits.unflatten(1, (23, 40)).flip(2).flatten(1, 2)
    assert spots_loss(mirrored, t, (23, 40)) == pytest.approx(float(found), rel=0.1)


def test_a_films_delay_is_measured_from_its_pictures(monkeypatch):
    def yaw(f):  # looking about, now faster and now slower
        return np.radians(20 * np.sin(f / 9) + 9 * np.sin(f / 5))

    rows = [row(f, float(yaw(f))) for f in range(1000, 1400, 2)]
    shown = np.arange(1040, 1360, 2).astype(np.uint32)
    far = np.random.default_rng(0).normal(size=(64, 256))  # the world, all round
    smooth = np.fft.ifft2(np.fft.fft2(far) * np.outer(*(fade(n) for n in far.shape)))
    world = smooth.real / smooth.real.std() * 40 + 128

    def decode(video, start, count, every, size):
        y, x = np.meshgrid(*(np.arange(n) + 0.5 for n in size), indexing="ij")
        right = (2 * x / size[1] - 1) * 0.5 * 16 / 9
        up = (1 - 2 * y / size[0]) * 0.5
        out = np.empty((count, 3, *size), np.uint8)
        for i in range(count):
            f = shown[min(round(start * 30) + i, len(shown) - 1)] - 3
            way = np.arctan2(right, 1) - yaw(f)
            high = np.arctan2(up, np.hypot(right, 1))
            a = (way * 256 / (2 * np.pi)).round().astype(int) % 256
            b = (high * 64 / np.pi).round().astype(int) % 64
            out[i] = world[b, a].clip(0, 255)
        return out, count

    monkeypatch.setattr("agentzero.policy.pixels.decode", decode)
    fits, count = agreement(None, shown, rows)
    assert count >= TELLING and DELAYS[int(fits.argmax())] == -3
    jobs = [("a+1",), ("a+2",), ("b+1",)]  # too few tell: as its run, or as all
    few = [(fits, count), (np.zeros(len(DELAYS)), 0), (-fits, 3)]
    assert delays_of(jobs, few)[:2] == [-3, -3]


def fade(n: int) -> np.ndarray:
    return 1 / (1 + (np.fft.fftfreq(n) * n / 12) ** 4)


def test_the_camera_is_where_it_was_between_two_rows():
    a, b = (
        real_row(f, camera=(f / 2, 2.0, 0.0), stood=(f / 4, 0.0, 0.0))
        for f in (100, 102)
    )
    now = _between(a, b, 101)
    assert now.camera_position[0] == 50.5 and now.player.position[0] == 25.25
    assert _between(a, b, 100) is a and _between(a, b, 102) is b


def real_row(f: int, camera, stood) -> Row:
    """A state's own row, all but these of its fields nothing."""
    given = {k: 0 for k in Player.__dataclass_fields__}
    me = Player(**given | {"position": np.array(stood)})
    given = {k: 0 for k in Row.__dataclass_fields__}
    given |= {"f": f, "players": [me], "camera_position": np.array(camera)}
    return Row(**given | {"rotation": np.eye(3)})


def test_a_place_on_an_enemy_is_never_called_empty():
    cohock = truth_of(
        [row(0, salmonids=[thing(0.0, 1.0, kind=1)])], np.zeros(3), Beach()
    )
    t = targets_of(cohock, np.zeros(1, int))
    asked = nowhere(t, 400)
    places = torch.full((1, asked.xy.shape[1], len(KINDS)), -9.0)
    x, y = asked.xy[0, -400:].T
    _, may, _ = shows(asked, x[None], y[None], 0.05)
    assert 20 < may[0, :, 0].sum() < 300  # close by it fills much of the picture
    quiet = places_loss(places, asked, 400)
    places[0, -400:, 1] = torch.where(may[0, :, 0], 9.0, -9.0)  # only said of it there
    assert places_loss(places, asked, 400) == pytest.approx(float(quiet), abs=1e-4)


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
    assert all(k.startswith(LESSON_PARTS) for k in missing)
    windows, newest = torch.randn(3, EV13.context, 32), torch.randn(3, 4, 32)
    route = torch.tensor([0, 1, -1])
    want = plain.window_read(windows, newest, weapon=route)
    rays = torch.randn(3, EV13.context, RAYS)
    states, said = told.window_states(windows, newest, weapon=route, rays=rays)
    assert said.shape == (3, WAYS, SAID)
    assert torch.allclose(states, want, atol=1e-6)
    assert plain.window_states(windows, newest)[1] is None
    torch.nn.init.normal_(told.round_in.net[-1].weight)
    got = told.window_read(windows, newest, weapon=route, rays=rays)
    assert not torch.allclose(got, want)
    # what the plans make of it does not teach the head what to say
    got[0].sum().backward()
    assert all(p.grad is None for p in told.round_head.parameters())


def aimed(foe, yaw: float, pitch: float = -0.2, back=(0.0, 3.3, 6.2)) -> tuple:
    """A film's frame with a Salmonid at ``foe``, the camera's pose as the maps have
    it, and the turn to it (right and up) by the rules."""
    one = film(4, foe, yaw=yaw)
    one["view"][:, 1] = pitch
    c, s = np.cos(pitch), np.sin(pitch)
    side, high, behind = back
    one["back"][:] = side, high * c + behind * s, behind * c - high * s
    target = one["aims"][:1, 0].astype(float)
    to_yaw, to_pitch = towards(one["back"][:1].astype(float), np.zeros((1, 3)), target)
    pose = torch.tensor([[np.degrees(pitch), behind, high]], dtype=torch.float32)
    return one, pose, -wrap(to_yaw - yaw)[0], (to_pitch - pitch)[0]


@pytest.mark.parametrize("foe", [(1.0, 0.0, 9.0), (-3.0, 0.5, 4.0), (4.0, -0.5, 13.0)])
def test_the_turn_to_what_is_at_a_place_of_the_picture(foe):
    one, pose, right, up = aimed(foe, yaw=0.1)
    truth = {f"drill_{k}": v for k, v in one.items()}
    mark = marked(truth, np.zeros(1, int), np.ones(1, bool))
    assert mark[0, 3] == 1 and mark[0, 2] == pytest.approx(np.hypot(foe[0], foe[2]))
    way, rise = facing(*torch.from_numpy(mark)[:, :3].T, pose)
    assert float(way) == pytest.approx(right, abs=0.005)
    assert float(rise) == pytest.approx(up, abs=0.005)


def test_whom_to_aim_at():
    one = film(4, (0.0, 0.0, 9.0))
    one["foes"][:, 1], one["kinds"][:, 1] = (1.0, 0.0, 6.0), 4  # a Steelhead, nearer
    one["aims"] = one["foes"] + np.array([0.0, 0.7, 0.0], np.float32)
    one["open"] = one["kinds"] >= 0
    one["shot"] = one["kinds"] == 0
    truth = {f"drill_{k}": v for k, v in one.items()}
    rows, alive = np.zeros(1, int), np.ones(1, bool)
    first = marked(truth, rows, alive)[0]
    assert first[2] == pytest.approx(9)  # no shot hurts the other now
    one["shot"][:] = one["open"]
    assert marked(truth, rows, alive)[0, 2] == pytest.approx(np.hypot(1, 6))
    one["foes"][:, 1, 2] = one["aims"][:, 1, 2] = -8.0  # behind the camera
    assert marked(truth, rows, alive)[0].tolist() == first.tolist()
    one["open"][:, 0] = False  # behind a wall
    assert marked(truth, rows, alive)[0, 3] == 0
    assert marked(truth, rows, ~alive)[0, 3] == marked({}, rows, alive)[0, 3] == -1


def test_the_mark_is_learnt_from_the_cells():
    torch.manual_seed(0)
    grid, count = (12, 20), 64
    cells, truth = torch.randn(count, 8, *grid) * 0.1, torch.zeros(count, 4)
    truth[:, 0], truth[:, 1] = (torch.rand(2, count) * 1.6 - 0.8).unbind()
    truth[:, 2], truth[:, 3] = 4 + 8 * torch.rand(count), torch.arange(count) % 4 > 0
    at = ((truth[:, 1] + 1) * 6).long(), ((truth[:, 0] + 1) * 10).long()
    there = truth[:, 3] > 0
    k = torch.arange(count)[there]
    # what the cell under it knows: that it is there, where in the cell, how far
    cells[k, 0, at[0][there], at[1][there]] = 6.0
    cells[k, 1, at[0][there], at[1][there]] = truth[there, 0] * 40 % 4 - 2
    cells[k, 2, at[0][there], at[1][there]] = truth[there, 2] - 8
    mark, pose = Mark(8, grid, 32), torch.tensor([[-10.0, 6.2, 3.3]]).expand(count, 3)
    optimizer = torch.optim.Adam(mark.parameters(), 0.01)
    first = None
    for _ in range(300):
        loss = mark_loss(*mark(cells, pose), truth, grid)
        first = first or float(loss.detach())
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    assert first > 5 and loss < 2.2
    chance, way, rise, far = mark.taken(*mark(cells, pose), pose).detach().T
    assert (chance[there] > 0.8).float().mean() > 0.9 and (chance[~there] < 0.5).all()
    want = facing(*truth[there, :3].T, pose[there])
    assert (way[there] - want[0]).abs().median() < np.radians(2)
    assert (rise[there] - want[1]).abs().median() < np.radians(2)
    assert (far[there] / truth[there, 2]).log().abs().median() < 0.2
    # of a picture it knows nothing of nothing is asked
    truth[:, 3] = -1
    assert mark_loss(*mark(cells, pose), truth, grid) == 0


def test_the_marks_of_the_newest_pictures():
    rays = torch.zeros(2, 5, RAYS)
    rays[:, :, -STAND - MARK] = torch.arange(5.0)
    got = marks_of(rays).view(2, MARKS, MARK)
    assert got[0, :, 0].tolist() == [2, 3, 4] and not got[:, :, 1:].any()
    assert marks_of(rays[:, -1:]).view(2, MARKS, MARK)[0, :, 0].tolist() == [4, 4, 4]


def held_windows(count: int, seed: int = 0) -> tuple[torch.Tensor, torch.Tensor]:
    """Windows of a player that walks and turns, half of them with a Salmonid that stands
    still, each picture's mark on it but now and then without a chance; and the truth."""
    gen = torch.Generator().manual_seed(seed)
    step = torch.randn(count, HELD, 3, generator=gen) * torch.tensor([0.15, 0.2, 0.3])
    yaw = -step[..., 0].cumsum(1)
    ahead = torch.stack([yaw.sin(), yaw.cos()], -1)
    right = torch.stack([-yaw.cos(), yaw.sin()], -1)
    stood = (step[..., 1:2] * right + step[..., 2:] * ahead).cumsum(1)
    foe = stood[:, -1] + 6 * ahead[:, -1] + 4 * torch.randn(count, 2, generator=gen)
    off = foe[:, None] - stood
    way = torch.atan2((off * right).sum(-1), (off * ahead).sum(-1))
    far = off.norm(dim=-1)
    there = torch.rand(count, generator=gen) < 0.5
    chance = torch.where(torch.rand(count, HELD, generator=gen) < 0.4, 0.05, 0.9)
    chance = torch.where(there[:, None], chance, 0.05)
    way_said = torch.where(there[:, None], way, torch.randn_like(way))
    rays = torch.zeros(count, HELD, RAYS)
    mark = [chance, chance * way_said * 2, 0 * chance, chance / (1 + far / 6), far / 10]
    at = RAYS - STAND - MARK
    rays[..., at : at + MARK] = torch.stack(mark, -1)
    rays[..., at - 6 : at - 3] = step
    true = [way[:, -1], 0 * far[:, -1], far[:, -1], there.float()]
    return rays, torch.stack(true, -1)


def test_the_one_to_face_is_held_on_to():
    rays, true = held_windows(600)
    there = true[:, 3] > 0
    places = Held.carried(rays[there])  # wherever it was seen from, it stands there now
    assert torch.allclose(places[..., 1:3], places[:, :1, 1:3], atol=1e-3)
    assert torch.allclose(places[:, 0, 1], true[there, 0].sin(), atol=1e-3)
    held = Held()
    optimizer = torch.optim.Adam(held.parameters(), 0.003)
    for _ in range(120):
        loss = held_loss(held.said(rays), true)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    rays, true = held_windows(300, seed=1)
    there = true[:, 3] > 0
    chance, way = held(rays)[:, :2].T
    assert ((chance > 0.5) == there).float().mean() > 0.95  # shown just now or not
    out = (way / 2 - true[:, 0] + np.pi) % (2 * np.pi) - np.pi
    assert out[there].abs().median() < np.radians(1)
    # turned aside with the camera, its place counts whole
    marks = torch.cat([marks_of(rays), held(rays)], 1)
    by = torch.tensor([[10.0, 0.0]]).expand(len(rays), 2)
    more = marks_aside(marks, by)[:, -MARK:] - marks[:, -MARK:]
    assert torch.allclose(more[:, 1], torch.tensor(2 * np.radians(10.0)).float())
    # nothing is asked where nothing is known
    true[:, 3] = -1
    assert held_loss(held.said(rays), true) == 0


def test_the_one_the_rules_face_is_known_out_of_the_picture():
    truth = truth_of([row(0)] * 40, np.arange(40), Beach())
    truth |= {f"drill_{k}": v for k, v in film(130, (0.0, 0.0, -6.0)).items()}
    way, rise, far, there = faced(truth, np.array([5, 39]), np.ones(2, bool)).T
    assert there.tolist() == [1, 1] and far == pytest.approx([6, 6], abs=0.1)
    assert np.abs(way) == pytest.approx([np.pi, np.pi], abs=0.01)
    assert (np.abs(rise) < 0.5).all()
    truth["drill_known"][:] = False
    assert faced(truth, np.array([5]), np.ones(1, bool))[0, 3] == 0
    assert faced(truth, np.array([5]), np.zeros(1, bool))[0, 3] == -1


def test_a_policy_that_said_which_way_to_go_loads_without():
    model = ev13_model(truth=True, direct=30)
    state = {k: v for k, v in model.state_dict().items() if "danger_head." not in k}
    state["way_head.out.weight"] = torch.ones(1, 96, 1)
    grown = ev13_model(truth=True, direct=30)
    grown.load_state_dict(state)
    assert grown.danger_head.go.weight.abs().sum() == 0


def test_a_policy_from_before_the_walls_loads_as_it_was():
    def kept(parts):  # which columns or rows it had, of these parts
        out = []
        for part in parts:  # a 0: all the answers of a way; below: none it had
            out += [True] * WAS + [False] * (SAID - WAS) if not part else []
            out += [part > 0] * abs(part)
        return torch.tensor(out)

    model = ev13_model(truth=True, direct=30)
    width = model.round_in.norm.normalized_shape[0]
    had = {
        "frame_encoder.rays.out.1.weight": (0, (0,)),
        "frame_encoder.rays.out.1.bias": (0, (0,)),
        "round_head.out.1.weight": (0, (0,)),
        "round_head.out.1.bias": (0, (0,)),
        "round_head.project.weight": (1, (0,) * 7 + (len(WATER_AT),)),
        "round_in.net.0.weight": (1, (width, *(0,) * WAYS, MARKS * MARK, -MARK)),
    }
    old = {k: v.clone() + 1.0 for k, v in model.state_dict().items()}
    for name, (dim, parts) in had.items():
        old[name] = old[name].index_select(dim, torch.nonzero(kept(parts))[:, 0])
    model.load_state_dict(old)
    now = model.state_dict()
    for name, value in old.items():
        if name not in had:
            assert torch.equal(now[name].nan_to_num(), value.nan_to_num())
            continue
        dim, parts = had[name]
        there = kept(parts)
        assert torch.equal(
            now[name].index_select(dim, torch.nonzero(there)[:, 0]), value
        )
        assert not now[name].index_select(dim, torch.nonzero(~there)[:, 0]).any()
    model.load_state_dict(now)  # and one of now as it is


def test_a_policy_from_before_the_mark_reads_none():
    model = ev13_model(truth=True).eval()
    torch.nn.init.normal_(model.round_in.net[-1].weight)
    old = {k: v for k, v in model.state_dict().items() if ".mark." not in k}
    old = {k: v for k, v in old.items() if not k.startswith("held.")}
    name = "round_in.net.0.weight"
    width = old[name].shape[1] - WAYS * SAID - (MARKS + 1) * MARK
    ways = old[name][:, width : width + WAYS * SAID].unflatten(1, (WAYS, SAID))
    old[name] = torch.cat([old[name][:, :width], ways[..., :WAS].flatten(1)], 1)
    model.load_state_dict(old)
    windows, newest = torch.randn(2, EV13.context, 32), torch.randn(2, 4, 32)
    rays = torch.randn(2, EV13.context, RAYS)
    other = rays.clone()
    other[:, -1, -STAND - MARK : -STAND] += 1
    want = model.window_read(windows, newest, rays=rays)
    assert torch.equal(model.window_read(windows, newest, rays=other), want)
    model.round_in.net[0].weight.data[:, -(MARKS + 1) * MARK :] = 1
    assert not torch.equal(model.window_read(windows, newest, rays=other), want)


def test_some_windows_are_as_short_as_a_games_first():
    gen = torch.Generator().manual_seed(0)
    assert {cut_context(80, 0.0, gen) for _ in range(20)} == {80}
    cut = [cut_context(80, 0.5, gen) for _ in range(400)]
    assert 0.4 < np.mean([c == 80 for c in cut]) < 0.6
    assert min(cut) >= SHORTEST and min(cut) < 10


def command(f: int, buttons=(), stick=(2100, 1847), mode="teacher"):
    return {"f": f, "mode": mode, "buttons": list(buttons), "left_stick": stick}


def taught(presents: int = 480):
    """The commands of a teacher, its state rows and the presents filmed: it shoots
    from present 100 on, pushes the stick to the right from 200 on, and turns the
    camera to the left by a degree a present from 300 on."""
    actions = [
        command(f, ["zr"] * (f >= 100), (3600, 1847) if f >= 200 else (2100, 1847))
        for f in range(presents)
    ]
    turned = np.radians(np.maximum(np.arange(presents) - 300, 0))
    foe = [thing(-3.0, 3.0)]
    rows = [row(f, turned[f], salmonids=foe) for f in range(0, presents, 2)]
    return actions, rows, np.arange(0, presents, 2)


def test_a_teachers_commands_are_labels_like_a_players():
    actions, rows, shown = taught()
    actions[150]["buttons"] = ["zr", "b"]  # one present alone
    for a in actions[400:]:
        a["mode"] = "prior"  # no longer the teacher's
    hands = hands_of(actions, rows, shown)
    held = np.unpackbits(hands["buttons"], 1, count=len(BUTTON_NAMES)) > 0
    zr, b = (held[:, BUTTON_NAMES.index(n)] for n in ("zr", "b"))
    # the first picture that shows a command is three presents after it
    assert shown[zr.argmax()] == 104 and zr[52:].all() and not zr[:52].any()
    assert shown[b.argmax()] == 154 and b.sum() == 1
    assert shown[(hands["sticks"][:, 0] == 3600).argmax()] == 204
    assert hands["turn"][100, 0] == 0
    assert hands["turn"][200] == pytest.approx([2 * PIXELS_A_DEGREE, 0], abs=0.01)
    assert not hands["played"][:2].any() and hands["played"][2:201].all()
    assert not hands["played"][203:].any()

    truth = truth_of(rows, shown, Beach()) | hands
    truth["run"] = held_runs(held[:, TOTAL_INDEX])
    t = targets_of(truth, np.array([10, 50, 60, 75]))  # pictures 32, 152, 182, 227
    assert t.played.shape == (4, 1 + AHEAD)
    # a chunk that runs past where the teacher plays does not count
    assert t.played.all(1).tolist() == [True, False, False, False]
    assert t.played[1].sum() == 201 - 152 + 1
    t.turn = torch.nan_to_num(t.turn)
    t.played[:] = True
    for truth in (t, t.take(torch.arange(4))):
        if truth is not t:
            truth.mirror_()
        labels = truth.labels()
        stick = stick_vectors(labels["ahead_sticks"][:, 1:])
        good = torch.cat([stick, labels["ahead_turn"][:, 1:]], -1)
        plans = torch.stack([good, torch.zeros_like(good)], 1)[:, None]
        chance = torch.zeros(4, 1, AHEAD, direct_width(totals=True, plans=True))
        outputs = {"plans": plans, "scores": torch.zeros(4, 1, 2), "direct": chance}
        losses = totals_loss(outputs, labels, AHEAD, 0, "forward")
        assert losses["totals_stick"] == losses["totals_camera"] == 0
        assert losses["totals_scores"] == pytest.approx(np.log(2))
    assert stick[3, -1, 0] < -0.8 and labels["ahead_turn"][3, -1, 0] < -4


def plain_land(side: float = 40.0) -> Terrain:
    """Level ground at 0, a wall along x = 6, nothing past x = -5."""
    cells = int(2 * side / 0.5)
    heights = np.zeros((cells, cells, 1), np.float32)
    heights[:, : int((side - 5) / 0.5)] = np.nan
    walls = np.zeros((cells, cells), np.uint64)
    walls[:, int((side + 6) / 0.5)] = np.uint64(0xFF)
    return Terrain(heights, walls, (-side, -side), 0.5, 0.25, 0.0)


def film(frames: int, foe, ink: float = 0.9, yaw: float = 0.0) -> dict:
    """The player at the origin looking along ``yaw``, a Salmonid at ``foe``."""
    n = frames
    foes = np.full((n, 8, 3), np.nan, np.float32)
    foes[:, 0] = foe
    kinds = np.full((n, 8), -1, np.int8)
    kinds[:, 0] = 0
    return {
        "feet": np.zeros((n, 3), np.float32),
        "view": np.tile(np.array([yaw, 0.0], np.float32), (n, 1)),
        "back": np.tile(np.array([0.0, 2.0, 5.0], np.float32), (n, 1)),
        "ink": np.full(n, ink, np.float32),
        "own": np.zeros(n, bool),
        "reach": np.full(n, Weapon.reach, np.float32),
        "spends": np.full(n, Weapon.spends, np.float32),
        "level": np.full(n, -1.0, np.float32),
        "foes": foes,
        "kinds": kinds,
        "who": np.where(kinds >= 0, np.arange(1, 9), 0),
        "known": kinds >= 0,
        "open": kinds >= 0,
        "shot": kinds >= 0,
        "idle": np.zeros((n, 8), bool),
        "down": np.full((n, 4), np.nan, np.float32),
        "aims": foes + np.array([0.0, 0.7, 0.0], np.float32),
        "falls": np.full((n, 6, 3), np.nan, np.float32),
        "basket": np.tile(np.array([0.0, 0.0, 30.0], np.float32), (n, 1)),
        "held": np.zeros(n, bool),
        "errand": np.zeros(n, np.int8),
        "goal": np.full((n, 3), np.nan, np.float32),
        "fit": np.ones(n, bool),
    }


def test_the_rules_turn_to_an_enemy_and_fire_once_on_it():
    # one behind and to the left, out of reach of its pan
    said = ahead(film(70, (-3.0, 0.0, -8.0)), np.array([0, 15]), 60, plain_land())
    assert said["says"].tolist() == [True, False]  # the film ends in the second's
    turned = said["turn"][0].cumsum(0)
    way = np.degrees(np.arctan2(-3.0, -8.0)) % 360  # its heading, left the short way?
    way = (way + 180) % 360 - 180
    assert turned[-1, 0] == pytest.approx(way, abs=2)
    assert not said["fires"][0, :5].any() and said["fires"][0, -20:].all()
    assert said["turn"][0, -1, 1] == pytest.approx(0, abs=0.1) and turned[-1, 1] < -5
    assert np.isnan(said["stick"][0]).all()  # nothing is near: not the rules' affair


def walked(said: dict, i: int):
    """Where the stick leads from the origin, the camera turning as it is told."""
    stick, yaw = said["stick"][i], np.radians(said["turn"][i, :, 0].cumsum())
    yaw = np.concatenate([[0], yaw[:-1]])
    pace = np.where(said["dives"][i], SWIM, WALK) / 30
    x = (np.sin(yaw) * stick[:, 1] - np.cos(yaw) * stick[:, 0]) * pace
    z = (np.cos(yaw) * stick[:, 1] + np.sin(yaw) * stick[:, 0]) * pace
    return x.cumsum(), z.cumsum()


def test_the_rules_back_off_on_dry_ground():
    # one close by on the side of the wall: away from it lies the edge
    at = np.array([0])
    for foe in ((2.0, 0.0, 0.0), (-2.0, 0.0, 0.0)):
        said = ahead(film(70, foe), at, 60, plain_land())
        x, z = walked(said, 0)
        assert (x > -5).all() and (x < 6).all()
        assert np.hypot(x - foe[0], z - foe[2])[-1] > 5


def test_how_dangerous_each_way_was_goes_by_where_the_camera_looked():
    # one to the left of who looks along z, and no one they know of
    there = film(4, (10.0, 0.0, 0.0))
    there["known"][:], there["fit"][3] = False, False
    there["view"][1:3, 0] = np.pi / 2, np.radians(7.5)
    said = dangers(there, np.arange(4), plain_land())
    assert said.shape == (4, WAYS + 1) and np.isnan(said[3]).all()
    left, right = 3 * WAYS // 4, WAYS // 4
    assert said[0, :WAYS].argmax() == left and said[1, :WAYS].argmax() == 0
    assert said[0, right] < said[0, WAYS] < said[0, left]  # away, to stay, into it
    assert said[:3, WAYS].std() < 1e-6
    ways = said[0, :WAYS]  # half a way on, it lies between
    assert said[2, :WAYS] == pytest.approx((ways + np.roll(ways, 1)) / 2, abs=1e-4)
    # to be shut in counts too: a wall to the left, the edge to the right
    there["foes"][:] = np.nan
    there["feet"][:] = 5.0, 0.0, 0.0
    said = dangers(there, np.arange(1), plain_land())[0]
    assert said[left] > said[right] == said[WAYS] == 0


def test_the_rules_know_the_weapon(tmp_path, monkeypatch):
    table = [
        {"id": 20050, "fire": "hold", "reach": 12.15, "ink": 0.013, "shot_frames": 9},
        {"id": 22010, "fire": "charge", "reach": 24.0, "ink": 0.18, "shot_frames": 0},
    ]
    (tmp_path / "weapons.json").write_text(json.dumps({"weapons": table}))
    monkeypatch.setenv("GRIZZCO_DATA", str(tmp_path))
    weapon_of.cache_clear()
    gravity, charger, unknown = (weapon_of(k) for k in (20050, 22010, 1))
    weapon_of.cache_clear()
    assert gravity.theirs and gravity.spends == pytest.approx(0.013 / 4.5)
    assert not charger.theirs and unknown == Weapon()
    # one 14 units off: only a long one reaches it
    at = np.array([0])
    far = film(70, (0.0, 0.0, 14.0))
    assert not ahead(far, at, 60, plain_land())["fires"].any()
    longer = far | {"reach": np.full(70, 17.0)}
    assert ahead(longer, at, 60, plain_land())["fires"].any()


def test_the_rules_dive_with_an_empty_tank():
    said = ahead(film(70, (0.0, 0.0, 9.0), ink=0.05), np.array([0]), 60, plain_land())
    dives, fires = said["dives"][0], said["fires"][0]
    assert dives[0] and not (dives & fires).any()
    assert 45 <= dives.sum() < 60  # full enough again, and back to it
    assert fires[-1]
    # half a tank is worth a dive only in peace, and in its own ink
    calm, at = film(70, (0.0, 0.0, 14.0), ink=0.4), np.array([0])
    own = {"own": np.ones(70, bool)}
    dives = [
        ahead(f, at, 60, plain_land())["dives"].sum()
        for f in (calm, calm | own, film(70, (0.0, 0.0, 6.0), ink=0.4) | own)
    ]
    assert dives[0] == dives[2] == 0 and dives[1] > 45


def test_the_rules_go_on_round_the_way_they_turn():
    # one almost behind, a little to the left; the camera at rest, or turning right
    back = film(70, (1.0, 0.0, -8.0))
    at, land = np.array([10]), plain_land()
    assert ahead(back, at, 60, land)["turn"][0, :, 0].sum() > 150
    view = back["view"].copy()
    view[:11, 0] = np.radians(np.arange(10, -1, -1) * 4.0)  # 120 degrees a second
    turned = ahead(back | {"view": view}, at, 60, land)["turn"][0, :, 0].sum()
    assert turned == pytest.approx(-(360 - np.degrees(np.arctan2(1.0, -8.0))), abs=2)
    # off to the side the near way round is the way, however it turns
    side = film(70, (8.0, 0.0, -2.0)) | {"view": view}
    assert ahead(side, at, 60, land)["turn"][0, :, 0].sum() > 80


def test_the_rules_look_round_where_they_know_of_nobody():
    at, land = np.array([0]), plain_land()
    round_ = np.array([-4.0] * 60)  # to the right, 120 degrees a second

    def turns_of(film):
        said = ahead(film, at, 60, land)
        assert said["says"].all()
        return said["turn"][0, :, 0]

    ahead_ = film(70, (0.0, 0.0, 12.0))
    assert np.abs(turns_of(ahead_)).max() < 1e-3
    for unknown in ("open", "known"):  # behind the stage; never seen
        nobody = ahead_ | {unknown: np.zeros((70, 8), bool)}
        assert turns_of(nobody) == pytest.approx(round_)
        turning = nobody | {"view": nobody["view"].copy()}
        turning["view"][:, 0] = np.radians(
            2.0 * np.arange(70)
        )  # 60 a second to the left
        said = ahead(turning, np.array([5]), 60, land)["turn"][0, :, 0]
        assert said == pytest.approx(-round_)  # on the way it turns
    # one near is felt behind the stage, once it was seen
    near = film(70, (0.0, 0.0, 6.0)) | {"open": np.zeros((70, 8), bool)}
    assert np.abs(turns_of(near)).max() < 1e-3
    # one that comes to be known a second later is no lesson for now
    later = film(70, (-3.0, 0.0, 9.0))
    later["known"][:30] = False
    assert turns_of(later) == pytest.approx(round_)
    # nor is another in the place of the one that is known
    other = film(70, (0.0, 0.0, 9.0))
    other["foes"][30:, 0], other["who"][30:, 0] = (-9.0, 0.0, 0.0), 7
    turned = turns_of(other)
    assert np.abs(turned[:29]).max() < 1e-3 and turned[29:] == pytest.approx(
        round_[29:]
    )


def test_what_one_who_plays_can_know_of():
    land = plain_land()
    front, behind, wide = thing(0.0, 9.0), thing(0.0, -9.0), thing(-9.0, 1.0)
    all_ = [front, behind, wide]
    sight = Sight(land)
    assert sight.see(row(0), all_).tolist() == [True, False, False]
    # turned away it knows of that one for as long as it keeps it in mind
    for f in (60, 178):
        assert sight.see(row(f, np.pi), all_).tolist() == [True, True, False]
    assert sight.see(row(182, np.pi), all_).tolist() == [False, True, False]
    # another in its place is another
    again = thing(0.0, 9.0, who=(0, 7))
    assert sight.see(row(183, np.pi), [again]).tolist() == [False]
    # a wall between (x = 6)
    over = [thing(5.0, 9.0), thing(12.0, 9.0)]
    assert Sight(land).see(row(0, np.pi / 4), over).tolist() == [True, False]
    # and who strikes from behind is known by the blow
    close = thing(1.0, -3.5)
    hurt = [SimpleNamespace(position=np.zeros(3), hp=600, alive=1, motion=0)]
    sight = Sight(land)
    assert not sight.see(row(0), [close, behind]).any()
    assert sight.see(row(2, players=hurt), [close, behind]).tolist() == [True, False]
    assert sight.see(row(4, players=hurt), [close, behind]).tolist() == [True, False]


def attack(kind, state, at, a=(np.nan,) * 3, b=(np.nan,) * 3):
    at, a, b = (np.array(v, float) for v in (at, a, b))
    return SimpleNamespace(
        kind=kind, state=state, position=at, a=a, b=b, index=0, activation=1
    )


def test_the_rules_know_where_things_come_down():
    falls, at_player = Falls(), np.array([5.0, 0.0, 5.0])
    follows = attack(MISSILE, 3, (0, 30, 0), a=(1, 0, 2))
    fixed = attack(MISSILE, 5, (0, 30, 0), a=(1, 0, 2), b=(3, 0, 4))
    rises = attack(MISSILE, 0, (0, 30, 0))
    held, thrown = attack(BOMB, 0, (9, 7, 9)), attack(BOMB, 1, (9, 9, 9))
    landed = attack(BOMB, 2, (4, 0, 7))
    seen = lambda *a: falls.see(row(0, attacks=list(a)))
    assert np.isnan(falls.see(row(0))).all() and np.isnan(seen(rises, held)).all()
    assert seen(follows)[0].tolist() == [1, 2, 6] and seen(fixed)[0].tolist() == [
        3,
        4,
        6,
    ]
    assert seen(thrown)[0].tolist() == [0, 0, 10]  # where the player stood
    moved = SimpleNamespace(position=at_player, hp=1000, alive=1, motion=0)
    assert falls.see(row(9, players=[moved], attacks=[thrown]))[0].tolist() == [
        0,
        0,
        10,
    ]
    assert seen(landed)[0].tolist() == [4, 7, 10]
    # with its Steelhead in the row: along where that one looks, by which throw it is,
    # and there it stays though the thrower turns and the player goes
    for does, far in THROWS.items():
        by = SimpleNamespace(
            kind=4, behaviour=does, position=np.array([9.0, 0, 9.0]), hp=(500, 1)
        )
        by.forward, bomb = np.array([0.0, 0.1, -2.0]), attack(BOMB, 1, (9, 9, 8))
        falls = Falls()
        told = falls.see(row(0, attacks=[bomb], salmonids=[by]))[0]
        np.testing.assert_allclose(told, (9, 9 - far, 10))
        by.forward = np.array([1.0, 0, 0])
        again = falls.see(row(9, players=[moved], attacks=[bomb], salmonids=[by]))[0]
        np.testing.assert_allclose(again, told)


def test_the_rules_run_from_what_comes_down():
    nobody = film(70, (np.nan, np.nan, np.nan)) | {"kinds": np.full((70, 8), -1)}
    falls = np.full((70, 6, 3), np.nan, np.float32)
    falls[:36, 0] = 0.0, -1.0, 6.0  # a missile a unit behind them, for 1.2 seconds
    said = ahead(nobody | {"falls": falls}, np.array([0]), 60, plain_land())
    x, z = walked(said, 0)
    assert said["says"].all() and np.hypot(x[35], z[35] + 1) > 5.9
    # a lane of ink first, then along it
    first = said["dives"][0].argmax()
    assert said["fires"][0, :first].sum() == LAID and first < 24
    swum = nobody | {"falls": falls, "own": np.ones(70, bool)}
    assert ahead(swum, np.array([0]), 60, plain_land())["dives"][0, 0]
    # nobody swims to where the ground ends, five units on
    falls[:36, 0] = 2.0, 0.0, 6.0
    said = ahead(swum | {"falls": falls}, np.array([0]), 60, plain_land())
    x, z = walked(said, 0)
    assert said["dives"][0, 0] and not said["dives"][0][x < -1.6].any() and x[35] < -3
    far = np.where(np.isfinite(falls), falls + (20.0, 0.0, 0.0), np.nan)
    said = ahead(nobody | {"falls": far}, np.array([0]), 60, plain_land())
    assert np.isnan(said["stick"]).all()


def test_the_rules_leave_a_blast_whole_and_stay_out():
    # a bomb behind them, and past it the basket they have an egg for
    film_ = film(130, (np.nan, np.nan, np.nan)) | {"kinds": np.full((130, 8), -1)}
    film_["falls"][:, 0] = 0.0, -3.0, 10.0
    film_["goal"][:] = film_["basket"][:] = 0.0, 0.0, -12.0
    film_["held"][:], film_["errand"][:] = True, PUT
    x, z = walked(ahead(film_, np.array([0]), 120, plain_land()), 0)
    assert (np.hypot(x, z + 3)[60:] > 10).all()
    landed = attack(BOMB, 2, (0.0, 0.0, -3.0))
    steps = played(4.0, held=1, basket=(0.0, 0.0, -12.0), attacks=[landed])
    assert all(np.hypot(s[0], s[2] + 3) > 10 for s in steps[60:])


def test_the_rules_step_out_of_a_stingers_jet():
    stinger = thing(0.0, 12.0, STINGER)
    stinger.forward, stinger.behaviour = np.array([0.0, 0.0, -1.0]), 7
    seen = Falls().see(row(0, salmonids=[stinger]))
    assert seen[0].tolist() == [0, 0, 2.5] and np.isnan(seen[1:]).all()
    stinger.behaviour = 4  # it does not shoot
    assert np.isnan(Falls().see(row(0, salmonids=[stinger]))).all()


def test_the_rules_fetch_an_egg_and_put_it_in():
    nobody = film(70, (np.nan, np.nan, np.nan)) | {"kinds": np.full((70, 8), -1)}
    nothing = ahead(nobody, np.array([0]), 60, plain_land())
    assert np.isnan(nothing["stick"]).all() and not nothing["puts"].any()
    # an egg in sight ahead to the left, the basket behind it
    egg = np.tile(np.array([2.0, 0.0, 3.0], np.float32), (70, 1))
    errand = np.full(70, EGG)
    said = ahead(
        nobody | {"goal": egg, "errand": errand}, np.array([0]), 60, plain_land()
    )
    assert said["says"].all() and not said["puts"].any()
    x, z = walked(said, 0)
    assert np.hypot(x - 2, z - 3).min() < 0.8 and z[-1] > 5  # and on to the basket
    assert said["turn"][0, :12, 0].sum() > 20
    # with one in hand near it: there, a press, and that is that
    basket = np.tile(np.array([0.0, 0.0, 7.0], np.float32), (70, 1))
    carries = nobody | {"goal": basket, "basket": basket, "held": np.ones(70, bool)}
    carries["errand"] = np.full(70, PUT)
    at, pressed = np.zeros(3, int), np.array([0, 2, 200])
    said = ahead(carries, at, 60, plain_land(), pressed)
    (x, z), puts = walked(said, 0), said["puts"][0]
    first = puts.argmax()
    assert puts.sum() == PRESS and puts[first : first + PRESS].all()
    assert 7 - PUTS - 0.3 < z[first] < 7 - PUTS + 0.4 and z[-1] < 7 - 2
    near = np.tile(np.array([0.0, 0.0, 3.0], np.float32), (70, 1))
    said = ahead(
        carries | {"goal": near, "basket": near}, at, 60, plain_land(), pressed
    )
    assert said["puts"][:, 0].tolist() == [True, True, False]  # held too long: again
    assert said["puts"].sum(1).tolist() == [PRESS, PRESS - 2, PRESS]


def test_a_film_says_whom_they_know_of_and_where_to_go():
    ahead_, behind = thing(0.0, 12.0), thing(0.0, -9.0)
    player = {"hp": 1000, "alive": 1, "motion": 0, "ink": 0.9, "main": 20040}

    def told(*things, basket=(0.0, 0.0, -30.0)):
        me = SimpleNamespace(position=np.zeros(3), under_feet=4, **player)
        more = {"players": [me], "basket": np.array(basket), "egg_counts": None}
        rows = [row(f, salmonids=things, **more) for f in range(0, 20, 2)]
        level = np.full(len(rows), -5.0)
        film = film_of(rows, np.arange(0, 20, 2), level, level, plain_land())
        assert film["fit"].all()
        return {k: v[-1] for k, v in film.items()}

    both = told(behind, ahead_)  # the nearer one comes last: it was never seen
    assert both["known"][:3].tolist() == [True, False, False]
    assert both["foes"][:2, 2].tolist() == [12, -9]
    assert both["errand"] == HUNT and both["goal"].tolist() == [0, 0, 12]
    assert told(behind)["errand"] == BACK
    assert told(behind, basket=(0.0, 0.0, 8.0))["errand"] == 0
    # up to it, until it is near enough to keep off
    hunt = {"goal": np.tile(both["goal"], (70, 1)), "errand": np.full(70, HUNT)}
    said = ahead(film(70, (0.0, 0.0, 12.0)) | hunt, np.array([0]), 60, plain_land())
    x, z = walked(said, 0)
    assert 5 < z.max() < 8 and np.abs(x[:20]).max() < 0.5


def test_the_rules_go_back_to_the_basket():
    nobody = film(70, (np.nan, np.nan, np.nan)) | {"kinds": np.full((70, 8), -1)}
    home = nobody | {"goal": nobody["basket"], "errand": np.full(70, BACK)}
    said = ahead(home, np.array([0]), 60, plain_land())
    x, z = walked(said, 0)
    assert said["says"].all() and z[-1] > 8 and np.abs(x).max() < 1
    near = np.tile(np.array([0.0, 0.0, 7.0], np.float32), (70, 1))
    said = ahead(home | {"goal": near}, np.array([0]), 60, plain_land())
    x, z = walked(said, 0)  # about it is near enough
    assert 0.5 < z[-1] < 2 and not said["puts"].any()


def test_the_rules_leave_the_beach_before_the_tide():
    class Slope(Beach):
        def ground(self, x, z, feet):
            return np.broadcast_to(np.asarray(z) / 5, np.shape(x)).astype(float)

        def steep(self, x, z, feet):
            return np.zeros(np.shape(x), bool)

    feet = np.array([0.0, 0.0, 0.0])
    assert refuge(Slope(), feet, -1.0) is None  # it stays dry here
    dry = refuge(Slope(), feet, 1.0)
    assert dry == pytest.approx([0.0, 1.3, 6.5], abs=0.3)
    assert refuge(Slope(), feet, 9.0) is None  # nowhere near
    # and that before all else, with a Salmonid on the way
    one = film(70, (0.0, 1.0, 5.0))
    one |= {"goal": np.tile(dry, (70, 1)), "errand": np.full(70, FLEE)}
    x, z = walked(ahead(one, np.array([0]), 60, Slope()), 0)
    assert z[-1] > 6 and np.abs(x).max() < 1


def played(seconds: float, foes=(), held: int = 0, basket=(0.0, 0.0, 30.0), attacks=()):
    """The rules at the controller on plain land, from the origin, the camera level
    along z: where they stand, how they look (yaw and pitch) and the buttons, a row
    each (30 a second)."""
    drill, feet, yaw, pitch = Drill(plain_land()), np.zeros(3), 0.0, 0.0
    out = []
    for k in range(int(30 * seconds)):
        c, s = np.cos(pitch), np.sin(pitch)
        forward = np.array([np.sin(yaw) * c, s, np.cos(yaw) * c])
        right = np.array([-np.cos(yaw), 0.0, np.sin(yaw)])
        turned = np.stack([right, np.cross(right, forward), -forward])
        me = {"position": feet, "hp": 1000, "alive": 1, "motion": 0}
        action = drill.act(
            row(
                2 * k,
                rotation=turned,
                camera_position=feet + np.array([0.0, 2.0, 5.0]) @ turned,
                players=[SimpleNamespace(**me, ink=0.9, main=20040, under_feet=4)],
                salmonids=[f if hasattr(f, "kind") else thing(*f) for f in foes],
                attacks=list(attacks),
                egg_counts=[(held, 0, 0)],
                basket=np.array(basket),
            )
        )
        out.append((*feet, yaw, pitch, action.buttons))
        _, down, left = (np.array(action.gyro) - GYRO_REST) * GYRO_LSB_DPS / 30
        yaw, pitch = yaw + np.radians(3 * left), pitch - np.radians(1.86 * down)
        x, y = (np.array(action.left_stick) - STICK_REST[0]) / STICK_FULL
        step = np.array([np.sin(yaw) * y - np.cos(yaw) * x, 0, np.cos(yaw) * y])
        step[2] += np.sin(yaw) * x
        feet = feet + step * WALK / 30
        for f in foes:
            if hasattr(f, "states"):
                go_on(f)
    return out


def go_on(foe, frames: float = 2.0) -> None:
    """Let one pass so many frames of the game: ``states``: its behaviours and how long
    each lasts."""
    foe.state_time += frames
    if foe.states and foe.state_time >= foe.states[0][1]:
        foe.state_time -= foe.states.pop(0)[1]
        foe.behaviour = foe.states[0][0] if foe.states else foe.behaviour


@pytest.mark.parametrize("foe", [(-6.0, -5.0), (-5.0, 7.0), (4.0, 6.0)])
def test_the_rules_at_the_controller_face_and_fire(foe):
    *_, (x, _, z, yaw, pitch, buttons) = played(1.5, [foe])
    way = np.arctan2(foe[0] - x, foe[1] - z)
    assert abs((yaw - way + np.pi) % (2 * np.pi) - np.pi) < np.radians(3)
    assert -0.3 < pitch < -0.02 and buttons == ["zr"]


def test_the_rules_shoot_a_steelhead_at_its_bomb():
    steelhead, bomb = (2.0, 9.0, 4), attack(BOMB, 0, (2.5, 6.8, 8.0))
    *_, (x, _, z, yaw, pitch, buttons) = played(1.0, [steelhead], attacks=[bomb])
    way = np.arctan2(2.5 - x, 8.0 - z)
    assert abs((yaw - way + np.pi) % (2 * np.pi) - np.pi) < np.radians(3)
    assert pitch > 0.2 and buttons == ["zr"]
    *_, idle = played(1.0, [steelhead])  # nothing in its hands: watched, not shot at
    assert idle[4] > 0.2 and idle[5] == []
    # a kind no shot hurts is no reason to stop looking round
    assert played(1.0, [(3.0, 14.0, 5)])[-1][3] == played(1.0)[-1][3] < -1.5
    # thrown at them: away from there
    thrown = attack(BOMB, 1, (0.0, 8.0, 5.0))
    *_, (x, _, z, *_) = played(2.5, attacks=[thrown])
    assert np.hypot(x, z) > 8


def scrapper(behaviour: int = DOWN):
    """One that stands 6 ahead of the origin and looks this way."""
    one = thing(0.0, 6.0, SCRAPPER)
    one.behaviour, one.forward = behaviour, np.array([0.0, 0.0, -1.0])
    return one


def test_the_rules_go_round_behind_a_scrapper_that_is_down():
    said = played(5.0, [scrapper()])
    x, _, z, yaw, _, buttons = said[-1]
    assert z == pytest.approx(6 + ROUND_IT, abs=0.6) and abs(x) < 1.5  # its rear
    assert abs(yaw) > np.radians(160) and buttons == ["zr"]
    # round it, never through it, and shot at all the way: that keeps it down
    assert min(np.hypot(p[0], p[2] - 6) for p in said) > 3
    assert np.mean([p[5] == ["zr"] for p in said[15:]]) > 0.9
    # up and about it is kept off
    x, _, z, *_ = played(3.0, [scrapper(behaviour=4)])[-1]
    assert np.hypot(x, z - 6) > 6

    seen = seen_by_the_rules([scrapper()])
    assert (seen["errand"] == REAR).all() and seen["idle"][:, 0].all()
    assert seen["down"][0].tolist() == pytest.approx([0, 0, 6, np.pi], abs=1e-3)
    assert not dangers(seen, np.arange(1), plain_land())[0, WAYS:].any()
    x, z = walked(ahead(seen, np.array([0]), 90, plain_land()), 0)
    off = np.hypot(x, z - 6)
    assert z[-1] > 7 and off.min() > 3 and off[-1] < 6


def seen_by_the_rules(foes: list, attacks=()) -> dict:
    """The film of a second in which the player stands at the origin."""
    me = SimpleNamespace(
        position=np.zeros(3), hp=1000, ink=0.9, main=20040, under_feet=4
    )
    more = {"players": [me], "egg_counts": None, "attacks": list(attacks)}
    rows = [row(f, salmonids=foes, **more) for f in range(0, 200, 2)]
    level = np.full(len(rows), -5.0)
    return film_of(rows, np.arange(0, 200, 2), level, level, plain_land())


def test_the_rules_go_for_a_steel_eels_driver():
    eel = thing(4.0, 24.0, STEEL_EEL, hp=(5000,), who=(1, 1))
    eel.aim = np.array([-3.0, 1.5, 13.0])
    line = np.linspace(eel.position, (-3.0, 0.0, 13.5), 9)
    body = [attack(EEL, 0, p) for p in line]
    said = played(3.0, [eel], attacks=body)
    x, _, z, yaw, _, buttons = said[-1]
    way = np.arctan2(-3 - x, 13 - z)
    assert abs((yaw - way + np.pi) % (2 * np.pi) - np.pi) < np.radians(4)
    assert np.hypot(-3 - x, 13 - z) < 12.5 and buttons == ["zr"]
    # never into its body, which bites
    assert min(np.hypot(*(np.array(p[:3]) - q)[[0, 2]]) for p in said for q in line) > 4
    seen = seen_by_the_rules([eel], body)
    assert (seen["errand"] == HUNT).all() and seen["goal"][0].tolist() == [-3, 1.5, 13]
    # its driver, the nearer, is worth a shot and harms nobody
    assert seen["shot"][0, :2].tolist() == seen["idle"][0, :2].tolist() == [True, False]


def lid(z: float, up: float, behaviour: int):
    one = thing(0.0, z, LID, hp=(5000,))
    one.position[1], one.behaviour, one.forward = up, behaviour, np.array([0, 0, 1.0])
    return one


def test_the_rules_bring_a_lid_down():
    # under its rim, and no shot wasted on it up there
    said = played(3.0, [lid(14.0, 7.0, HOVERS[-1])])
    assert np.hypot(said[-1][0], said[-1][2] - 14) == pytest.approx(UNDER, abs=0.5)
    assert said[-1][4] > 0.3  # looking up at it
    assert all(
        p[4] <= 0 for p in said if p[5]
    )  # what it shoots is the ground, for a lane
    seen = seen_by_the_rules([lid(14.0, 7.0, HOVERS[-1])])
    assert (seen["errand"] == LURE).all() and seen["goal"][0].tolist() == [0, 7, 14]
    stick = ahead(seen, np.array([0]), 90, plain_land())["stick"][0]
    assert stick[0].tolist() == pytest.approx([0, 1], abs=0.1) and not stick[-1].any()
    # out from under it as it comes
    x, _, z, *_ = played(1.2, [lid(UNDER, 9.0, COMES[0])])[-1]
    assert np.hypot(x, z - UNDER) > SLAM + 0.5
    # and its pilot shot on the ground, from where one stands
    x, _, z, _, _, buttons = played(1.0, [lid(6.0, 0.0, LIES)])[-1]
    assert np.hypot(x, z) < 1 and buttons == ["zr"]


def maws(z: float):
    """One that begins to come up."""
    one = thing(0.0, z, MAWS, hp=(12000,))
    one.behaviour, one.state_time = RISES, 0.0
    one.states = [(RISES, RISE), (BITES, 66), (SINKS, 1e9)]
    return one


def test_the_rules_throw_a_bomb_where_a_maws_comes_up():
    said = played(1.6, [maws(0.8)])
    held = np.array([p[5] == ["r"] for p in said])
    first, count = held.argmax(), held.sum()
    assert held[first : first + count].all() and 3 <= count <= 6
    let = first + count  # the row that lets go
    x, _, z, yaw, pitch, _ = said[let]
    off = np.hypot(x, z - 0.8)
    assert 56 <= 2 * let <= 68 and off > TAKES
    assert abs(wrap(np.arctan2(-x, 0.8 - z) - yaw)) < np.radians(6)
    assert pitch == pytest.approx(-0.1 + 0.045 * (off - 5), abs=0.04)
    assert not any(p[5] == ["zr"] for p in said[:let])
    # with an egg in hand R would throw that, and with little ink nothing
    assert not any(p[5] == ["r"] for p in played(1.6, [maws(0.8)], held=1))

    me = SimpleNamespace(
        position=np.zeros(3), hp=1000, ink=0.9, main=20040, under_feet=4
    )
    foe, rows = maws(0.8), []
    for f in range(0, 200, 2):
        rows.append(row(f, players=[me], egg_counts=None, salmonids=[replace(foe)]))
        go_on(foe)
    level = np.full(len(rows), -5.0)
    seen = film_of(rows, np.arange(0, 200, 2), level, level, plain_land())
    assert seen["rise"][3].tolist() == pytest.approx([0, 0, 0.8, 6])
    assert seen["open"][3, 0] and not seen["shot"][3, 0]
    told = ahead(seen, np.array([0]), 60, plain_land())
    held = told["throws"][0]
    assert 3 <= held.sum() <= 6 and 27 <= np.flatnonzero(held)[-1] <= 34
    assert not told["fires"][0, : held.argmax()].any()


def flipper(progress: float = 0.1):
    """One that has thrown its ring at the origin."""
    one = thing(0.0, 0.0, FLIPPER, hp=(12000,), who=(3, 1))
    one.position[1], one.aim, one.progress = 14.0, np.zeros(3), progress
    one.behaviour, one.state_time = 4, 0.0
    one.states = [(4, 41), (5, 161), (6, 121), (7, 9), (8, 2), (0, 1e9)]
    return one


def test_the_rules_paint_a_flipper_floppers_ring():
    said = played(5.5, [flipper()])
    fires = np.array([p[5] == ["zr"] for p in said])
    assert fires[15:120].mean() > 0.9
    # all round it, not one side of it
    yaws = np.array([p[3] for p in said])[fires] % (2 * np.pi)
    assert (np.histogram(yaws, 12, (0, 2 * np.pi))[0] > 0).all()
    x, _, z, *_ = said[-1]
    assert np.hypot(x, z) > STRIKES  # and out of it in time
    # painted it is left alone, and nobody runs from it
    done = flipper(PAINTED + 0.01)
    assert not any(p[5] for p in played(5.5, [done]))
    for foe, falls in ((done, 0), (flipper(), 1)):
        foe.behaviour, foe.state_time, foe.states = 7, 1.0, []
        me = SimpleNamespace(position=np.zeros(3))
        one = Falls().see(SimpleNamespace(player=me, attacks=[], salmonids=[foe]))
        assert np.isfinite(one[:, 2]).sum() == falls
    # on its side it is shot
    down = thing(0.0, 6.0, FLIPPER, hp=(3000,), who=(3, 1))
    down.behaviour = ASIDE
    assert played(1.0, [down])[-1][5] == ["zr"]
    seen = seen_by_the_rules([flipper()])
    assert seen["shot"][0, :2].tolist() == [True, False]  # its ring, not itself
    assert seen["idle"][0, :2].all()


def test_the_rules_at_the_controller_put_an_egg_in():
    steps = played(3.0, held=1, basket=(3.0, 0.0, 9.0))
    pressed = np.array(["a" in s[-1] for s in steps])
    x, z = np.array([(s[0], s[2]) for s in steps]).T
    off = np.hypot(x - 3, z - 9)
    assert (off[pressed] < PUTS).all() and 2 < off[-1] < PUTS
    first = pressed.argmax()
    assert pressed[first : first + PRESS].all() and not pressed[first + PRESS]
    assert not any("a" in s[-1] for s in played(1.0, basket=(0, 0, 2.0)))


def test_the_rules_hands_are_labels():
    rows = [row(f, salmonids=[thing(-3.0, 6.0)]) for f in range(0, 480, 2)]
    shown = np.arange(0, 480, 2)
    actions = [command(f, ["zr"], mode="prior") for f in range(480)]
    truth = truth_of(rows, shown, Beach()) | hands_of(actions, rows, shown)
    assert not truth["played"].any()
    truth |= {f"drill_{k}": v for k, v in film(240, (-3.0, 0.0, 6.0)).items()}
    held = np.unpackbits(truth["buttons"], 1, count=len(BUTTON_NAMES)) > 0
    truth["run"] = held_runs(held[:, TOTAL_INDEX])
    t = targets_of(truth, np.array([5, 60, -1]), plain_land())
    assert t.played.all(1).tolist() == [True, False, False]  # past the film's end
    zr = BUTTON_NAMES.index("zr")
    assert t.buttons[0, 0, zr] and not t.buttons[0, 1, zr] and t.buttons[0, -1, zr]
    assert t.run[0, 0, 0] == 16 and t.run[0, 1, 0] == 0 and t.run[0, -1, 0] > 20
    assert torch.isnan(t.sticks[0, 1:]).all() and torch.isfinite(t.turn[0]).all()
    # graded by them, only the camera, ZR and ZL count
    t = t.take(torch.tensor([0]))
    labels = t.labels() | {"ahead_graded": torch.tensor([1.0, 1, 0, 0, 0, 0, 0, 0])}
    plans = torch.zeros(1, 1, 2, AHEAD, 4)
    plans[0, 0, 1, :, 2:] = t.turn[0, 1:]
    plans.requires_grad_(True)
    logits = torch.zeros(1, 1, AHEAD, direct_width(totals=True, plans=True))
    logits.requires_grad_(True)
    outputs = {"plans": plans, "scores": torch.zeros(1, 1, 2), "direct": logits}
    losses = totals_loss(outputs, labels, AHEAD, 0, "forward", 0.0, 1.0)
    assert losses["totals_camera"] == losses["totals_stick"] == 0
    losses["totals"].backward()
    graded = logits.grad[0, 0].abs().sum(0)[: len(BUTTON_NAMES)] > 0
    assert graded.nonzero()[:, 0].tolist() == sorted([zr, BUTTON_NAMES.index("zl")])


def test_a_games_truth_says_how_dangerous_each_way_was():
    rows, shown = [row(f) for f in range(0, 480, 2)], np.arange(0, 480, 2)
    truth = truth_of(rows, shown, Beach()) | hands_of([command(0)], rows, shown)
    truth |= {f"drill_{k}": v for k, v in film(240, (10.0, 0.0, 0.0)).items()}
    truth["run"] = np.zeros((240, len(TOTAL_INDEX)), np.uint8)
    t = targets_of(truth, np.array([5, 90, -1]), plain_land())
    assert torch.isfinite(t.danger).all(1).tolist() == [True, False, False]
    assert t.danger[0, :WAYS].argmax() == 3 * WAYS // 4
    assert torch.isnan(targets_of(truth, np.array([5])).danger).all()  # no stage given
    stay = t.danger[0, WAYS].clone()
    t.mirror_()
    assert t.danger[0, :WAYS].argmax() == WAYS // 4 and t.danger[0, WAYS] == stay


def test_every_plan_aims_where_there_is_something_to_aim_at():
    truth = truth_with(sea_to_the_right())
    truth.played[:] = True
    truth.sticks[..., :] = torch.tensor([2048.0, 2048.0 + 1400])  # straight ahead
    truth.turn[:, 1:, 0] = 2.0
    walks = torch.cat([plan(0.0, 1.0), plan(1.0, 0.0)], 1)[None]  # there, elsewhere

    def learnt(**more):
        plans = walks.clone().requires_grad_(True)
        logits = torch.zeros(1, 1, AHEAD, direct_width(totals=True, plans=True))
        scores = torch.zeros(1, 1, 2, requires_grad=True)
        outputs = {"plans": plans, "scores": scores, "direct": logits}
        labels = truth.labels() | {"ahead_graded": torch.ones(8)} | more
        loss = totals_loss(outputs, labels, AHEAD, 0, "forward", 0.0, 1.0)
        loss["totals"].backward()
        way, turn = plans.grad[0, 0].abs().sum(1).split(2, -1)
        return way.sum(-1) > 0, turn[:, 0], scores.grad[0, 0]

    _, turn, _ = learnt()
    assert turn[0] > 0 and turn[1] == 0  # the nearest alone
    _, turn, better = learnt(ahead_aimed=True)
    assert turn[0] == turn[1] > 0  # whichever way it walks
    assert better[0] < 0 < better[1]  # and its walk alone says which is the nearest


@pytest.mark.parametrize("by", [(9.0, -4.0), (-21.0, 3.0), (4.0, 6.0)])
def test_the_rules_from_a_camera_swung_aside(by):
    """:func:`swung` is what the rules themselves would do from there."""
    foe = (-3.0, 0.0, 6.0)
    level = truth_of([row(f) for f in range(0, 480, 2)], np.arange(0, 480, 2), Beach())
    x, y, far = 0.2, 0.1, float(np.hypot(foe[0], foe[2]))

    def taught_from(left: float, up: float) -> Truth:
        view = film(240, foe, yaw=np.radians(left))  # yaw to the left, as the turn
        view["view"][:, 1] = np.radians(up)
        view["goal"][:] = (4.0, 0.0, 0.0)  # it walks somewhere too
        view["errand"][:] = 1
        truth = level | {f"drill_{k}": v for k, v in view.items()}
        truth["buttons"] = np.packbits(np.zeros((240, len(BUTTON_NAMES)), bool), 1)
        truth["run"] = np.zeros((240, len(TOTAL_INDEX)), np.uint8)
        t = targets_of(truth, np.array([5]), plain_land())
        t.mark[:] = torch.tensor([x, y, far, 1.0])
        return t

    there, aside_ = taught_from(0.0, 0.0), taught_from(*by)
    got = swung(there, torch.tensor([by]))
    zr = BUTTON_NAMES.index("zr")
    assert torch.allclose(got.turn, aside_.turn, atol=0.02)
    assert torch.allclose(got.sticks[:, 1:], aside_.sticks[:, 1:], atol=2.0)
    assert there.buttons[0, :, zr].any()
    worst = [t.danger[0, :WAYS].argmax() for t in (got, aside_)]
    assert (
        abs(worst[0] - worst[1]) <= 1 and got.danger[0, WAYS] == there.danger[0, WAYS]
    )
    # it fires at most a frame earlier or later
    assert (got.buttons != aside_.buttons).sum() <= 1
    assert (got.run.int() - aside_.run.int()).abs().max() <= 1
    same = swung(there, torch.zeros(1, 2))
    assert all(
        torch.equal(getattr(same, k).nan_to_num(), getattr(there, k).nan_to_num())
        for k in Truth.__dataclass_fields__
    )


def test_a_camera_swung_aside_has_its_map_and_marks_aside():
    said = torch.zeros(2, WAYS, SAID)
    said[:, 3, 6] = 1.0  # a lesser one 45 degrees to the right
    marks = torch.tensor([[1.0, 2 * np.radians(10.0), 4 * np.radians(5.0), 0.5, 0.6]])
    marks = torch.cat([marks, marks * 0], 1).repeat(2, 1)  # and a picture without one
    by = torch.tensor([[31.0, 2.0], [0.0, 0.0]])
    turned = aside(said, by)
    assert turned[0, 5, 6] == 1 and turned.sum() == 2 and turned[1, 3, 6] == 1
    assert aside(said[..., 6], by)[0].argmax() == 5
    got = marks_aside(marks, by)
    assert got[0, 1] == pytest.approx(2 * np.radians(41.0))
    assert got[0, 2] == pytest.approx(4 * np.radians(3.0))
    assert torch.equal(got[1], marks[1]) and torch.equal(got[0, 5:], marks[0, 5:])


def test_only_those_who_turn_to_the_one_they_see_are_swung():
    truth = truth_with(sea_to_the_right()).take([0] * 200)
    truth.played[:], truth.pose[:] = True, torch.tensor([-14.0, 6.2, 3.3])
    truth.mark[:] = torch.tensor([0.3, 0.0, 8.0, 1.0])
    way = facing(*truth.mark.T[:3], truth.pose)[0]
    truth.turn[:, 1:31, 0] = -torch.rad2deg(way)[:, None] * PIXELS_A_DEGREE / 30
    truth.turn[:, :, 1] = 0.0
    marks = torch.zeros(200, MARK)
    marks[:, 0], marks[:, 1] = 1.0, 2 * way
    marks[:50, 0] = 0.0  # it sees none
    marks[50:100, 1] += 0.5  # it takes another
    by = asides(truth, marks, torch.Generator().manual_seed(0))
    some = (by != 0).any(1)
    assert not some[:100].any() and 0.6 < some[100:].float().mean() < 0.95
    truth.turn[:] = 0.0  # they turn to nobody
    assert not asides(truth, marks, torch.Generator().manual_seed(0)).any()


def lessons_in(folder, frames: int = 240):
    """A folder of one made-up game filmed for eight seconds, a teacher's."""
    make_video(folder / "film.mp4", frames / 30)
    actions, rows, shown = taught(2 * frames)
    truth = truth_of(rows, shown, Beach()) | hands_of(actions, rows, shown)
    np.savez(folder / "one.npz", **truth)
    game = {"name": "one", "video": str(folder / "film.mp4"), "alive": [0, 79]}
    (folder / "games.json").write_text(json.dumps([game]))
    return folder


@needs_ffmpeg
def test_a_lesson_teaches_where_a_picture_was_taken(tmp_path):
    folder, frames = lessons_in(tmp_path), 240
    with np.load(folder / "one.npz") as z:
        truth = dict(z)
    level = np.full(frames, -5.0, np.float32)
    level[:30] = 2.0  # the water goes down
    truth |= {
        "drill_feet": np.zeros((frames, 3), np.float32),
        "drill_view": np.float32([[0.1 * k, -0.2] for k in range(frames)]),
        "drill_back": np.tile(np.float32([0, 2, 5]), (frames, 1)),
        "drill_level": level,
        "drill_basket": np.tile(np.float32([3, 0, 4]), (frames, 1)),
        "drill_fit": np.arange(frames) > 9,
    }
    np.savez(folder / "one.npz", **truth)
    levels, baskets = tides_of([truth])
    assert levels.tolist() == [-5, 2, 2] and baskets.tolist() == [[3, 0, 4]] * 3
    camera = camera_at(truth, np.array([0, 2, 30, 200]), np.ones(4, bool))
    assert np.isnan(camera[[0, 1, 3]]).any(1).tolist() == [True, True, True]
    assert camera[2] == pytest.approx([0, 0, 0, 9.2, -0.2, 0, 2, 5, -5])
    ground = np.zeros((80, 80, 1), np.float32)
    walls = np.zeros((80, 80), np.uint64)
    more = {"origin": (-20.0, -20.0), "cell": 0.5, "slice": 0.6, "y_min": -1.5}
    np.savez(folder / "terrain.npz", heights=ground, walls=walls, **more)
    (folder / "none.tris").write_bytes(b"GBTS" + bytes(4))
    terrain = Terrain.load(folder / "terrain.npz")
    blocks = Blocks.make(terrain, folder / "none.tris", levels, baskets)
    blocks.save(folder / "stage.npz")
    model = ev13_model(truth=True, pixel_reader_normed=True, direct=30).train()
    lesson = Lesson(Lessons(folder, 12, 3, SIZE, 0), 6, 0)
    seen = []
    for _ in range(6):  # mirrored ones show no stage there is
        out = lesson.next(model, torch.device("cpu"))
        seen.append((float(out["stage"]) > 0, float(out["heart"]) != 0))
    assert model.round_head.heart.plan.known
    assert any(a for a, _ in seen) and {b for _, b in seen} == {True, False}
    (out["stage"] + out["heart"]).backward()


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
    assert set(out) == {*LESSON_LOSSES, "sea", "shunned", "stage_off", "heart_off"}
    assert all(torch.isfinite(v) for v in out.values())
    assert not out["sea"].requires_grad and not out["shunned"].requires_grad
    sum(out[k] for k in LESSON_LOSSES).backward()
    assert model.frame_encoder.trunk[0].weight.grad.abs().sum() > 0
    assert model.places_head.net[1].weight.grad.abs().sum() > 0
    assert model.frame_encoder.rays.pose[-1].weight.grad.abs().sum() > 0
    assert model.frame_encoder.rays.moved[-1].weight.grad.abs().sum() > 0
    assert model.frame_encoder.rays.turned.out[-1].bias.grad.abs().sum() > 0
    assert model.plan_head.weight.grad is None  # nothing teaches it where to go
    assert torch.equal(model.reader_norm.seen, before)  # its films are not the players'
    # with a teacher's hands
    hands = (model.config.direct, 0, model.config.totals)
    out = Lesson(lessons, 6, 0, hands=hands).next(model, torch.device("cpu"))
    assert out["hands"] > 0 and not out["hands_stick"].requires_grad
    out["hands"].backward()
    assert model.plan_head.weight.grad.abs().sum() > 0
    # as few pictures behind it as in a game's first seconds
    lesson = Lesson(lessons, 6, 0, hands=hands, short=1.0)
    for _ in range(4):
        out = lesson.next(model, torch.device("cpu"))
        assert out["round"] > 0 and all(torch.isfinite(v) for v in out.values())


def test_a_resumed_run_gains_the_lessons_with_its_optimizer_state():
    from agentzero.policy.pixel_train import load_optimizer, make_optimizer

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
