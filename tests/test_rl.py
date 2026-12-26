"""The RL loop's pure parts: the row decoder, the reward table, observations."""

import json
import struct
from types import SimpleNamespace

import numpy as np
import pytest

from agentzero.rl import obs as O
from agentzero.rl import reward as W
from agentzero.rl import rows as R
from agentzero.rl.noise import pink


def player(**k):
    base = dict(
        slot=0,
        main=0,
        position=np.zeros(3, np.float32),
        ink=1.0,
        velocity=np.zeros(3, np.float32),
        normal=np.array((0, 1, 0), np.float32),
        aim=np.array((0, 0, -1), np.float32),
        aim_pitch=0.0,
        hp=1000,
        paint=0,
        tick=0,
        splatling_held=0,
        splatling_firing=0,
        motion=0x96,
        under_feet=4,
        in_enemy_ink=0,
        surge_charge=0,
        missile_lock=0,
        alive=1,
        power_eggs=0,
        defeats=0,
        boss_defeats=0,
        defeats_by_kind=(0,) * 32,
    )
    return R.Player(**(base | k))


def row(f=100, salmonids=(), eggs=(), banked=0, held=0, **k):
    p = player(**k)
    return R.Row(
        flags=R.FLAG_IN_JOB | R.FLAG_CAMERA,
        f=f,
        t_ns=f * 16_000_000,
        read_start_ns=0,
        read_ns=0,
        wave=0,
        timer_frames=5000,
        quota=1,
        error_id=0,
        egg_counts=((held, banked, banked),) + ((0, 0, 0),) * 3,
        stage=R.SPAWNING_GROUNDS,
        rotation=np.eye(3, dtype=np.float32),
        camera_position=np.array((0, 2, 5), np.float32),
        tan_half_fov=0.6,
        aspect=16 / 9,
        players=[p],
        salmonids=list(salmonids),
        eggs=list(eggs),
    )


def chum(x=5.0, hp=1000, record=1, activation=1, kind=0):
    return R.Entity(np.array((x, 0, 0), np.float32), record, kind, 0xFF, activation, (hp, -1, -1), (1000, -1, -1))


def egg(x=5.0):
    return R.Entity(np.array((x, 0, 0), np.float32), 3, 0, 5, 1)


def test_row_bytes_decode_as_the_rust_format_writes_them():
    layout = R.Layout(64, 78, 64, 201, 48, 24)
    head = bytearray(78)
    p = bytearray(201)
    struct.pack_into("<BBHHH", p, 0, 0, 4, 11, 3, 5)
    struct.pack_into("<3f", p, 8, 1.0, 2.0, 3.0)
    struct.pack_into("<2f", p, 56, 0.5, 0.25)
    struct.pack_into("<i", p, 104, 750)  # hp, past position, basis, 2 inks, 10 floats
    struct.pack_into("<H", p, 124, 0x96)
    struct.pack_into("<h", p, 131, 77)  # power eggs after the 5 u8
    sal = bytearray(48)
    struct.pack_into("<3f i H 4B H", sal, 0, 4.0, 5.0, 6.0, 9, 12, 5, 0xFF, 0xFF, 0xFF, 2)
    struct.pack_into("<6i", sal, 24, 900, 800, -1, 1000, 1000, -1)
    egg_bytes = bytearray(24)
    struct.pack_into("<3f i H 4B H", egg_bytes, 0, 7.0, 8.0, 9.0, 0, 3, 0, 5, 1, 0, 1)
    size = 78 + 64 + 201 + 48 + 24
    struct.pack_into("<H6B", head, 0, size, 0, 3, 1, 1, 1, 0)
    struct.pack_into("<QQQ I i I h h", head, 8, 500, 123, 124, 1000, 5999, 0, 0, 1)
    struct.pack_into("<3h", head, 48, 1, 2, 3)
    head[72] = 11
    head[73] = 2
    struct.pack_into("<i", head, 74, 3)
    camera = struct.pack("<16f", *range(16))
    parsed = R.parse_row(bytes(head) + camera + bytes(p) + bytes(sal) + bytes(egg_bytes), layout)
    assert parsed.f == 500 and parsed.t_ns == 123 and parsed.timer_frames == 5999
    assert parsed.quota == 1 and parsed.wave == 0 and parsed.stage == 11
    assert parsed.tide == 2 and parsed.event == 3 and parsed.water_line == 15.0
    assert parsed.egg_counts[0] == (1, 2, 3)
    assert parsed.tan_half_fov == 14.0 and parsed.aspect == 15.0
    assert parsed.player.ink == 0.5 and parsed.player.hp == 750 and parsed.player.motion == 0x96
    assert parsed.player.power_eggs == 77
    assert list(parsed.player.position) == [1.0, 2.0, 3.0]
    s = parsed.salmonids[0]
    assert (s.record, s.kind, s.activation) == (12, 5, 2) and s.hp == (900, 800, -1)
    assert parsed.eggs[0].state == 5


def test_death_counts_once_and_nothing_while_dead():
    alive, dead = row(hp=150), row(f=104, hp=0, motion=0x103)
    assert W.step(alive, dead) == {"death": W.TABLE.death}
    assert W.step(dead, row(f=108, hp=1000, motion=0x103)) == {}


def test_hp_reset_while_dead_is_no_healing_or_damage():
    assert W.step(row(hp=0, motion=0x104), row(f=104, hp=1000)) == {}


def test_a_defeat_step_is_a_kill_and_a_despawn_is_not():
    near = chum(x=5.0)
    gone = W.step(row(salmonids=[near]), row(f=104))
    assert "chum_kill" not in gone
    kills = (1,) + (0,) * 31
    out = W.step(row(salmonids=[near]), row(f=104, defeats_by_kind=kills, defeats=1))
    assert out["chum_kill"] == W.TABLE.chum_kill * W.TABLE.close_kill_factor
    far = chum(x=30.0)
    out = W.step(row(salmonids=[far]), row(f=104, defeats_by_kind=kills, defeats=1))
    assert out["chum_kill"] == W.TABLE.chum_kill


def test_boss_kill():
    assert W.step(row(), row(f=104, boss_defeats=1))["boss_kill"] == W.TABLE.boss_kill


def test_hits_only_on_the_same_salmonid():
    out = W.step(row(salmonids=[chum(hp=1000)]), row(f=104, salmonids=[chum(hp=600)]))
    assert np.isclose(out["hit"], 400 * W.TABLE.hit_per_hp)
    out = W.step(row(salmonids=[chum(hp=1000)]), row(f=104, salmonids=[chum(hp=600, activation=2)]))
    assert "hit" not in out


def test_a_boss_hit_pays_more_and_the_kill_most():
    flyfish = 5
    a = row(salmonids=[chum(hp=3000, kind=flyfish)])
    b = row(f=104, salmonids=[chum(hp=2000, kind=flyfish)])
    out = W.step(a, b)
    assert np.isclose(out["boss_hit"], 1000 * W.TABLE.boss_hit_per_hp)
    assert "hit" not in out and W.TABLE.boss_hit_per_hp > 3 * W.TABLE.hit_per_hp


def test_a_jobs_measures_name_its_bosses():
    from agentzero.rl.jobs import Measures

    m = Measures(("zr", "zl", "b", "a"))
    m.row(row(salmonids=[chum(hp=3000, kind=5), chum(record=2)]))
    by_kind = [0] * 32
    by_kind[5] = 1
    m.row(row(f=104, salmonids=[chum(hp=2000, kind=5)], defeats_by_kind=tuple(by_kind)))
    out = m.result()
    assert out["bosses_seen"] == {"SakelienCupTwins": 1}
    assert out["boss_hits"] == {"SakelienCupTwins": 1000}
    assert out["bosses_killed"] == {"SakelienCupTwins": 1}


def test_damage_per_hp():
    out = W.step(row(hp=1000), row(f=104, hp=600))
    assert np.isclose(out["damage"], -0.4)  # 40 of the 100 HP


def test_eggs():
    assert W.step(row(banked=0, held=1), row(f=104, banked=1, held=0))["egg_delivered"] == 1.0
    out = W.step(row(banked=0, held=1), row(f=104, banked=1, held=0))
    assert "egg_lost" not in out
    assert W.step(row(held=0), row(f=104, held=1))["egg_picked_up"] == W.TABLE.egg_picked_up
    assert W.step(row(held=1), row(f=104, held=0))["egg_lost"] == W.TABLE.egg_lost


def test_ink_spent_refill_and_low_ink():
    out = W.step(row(ink=1.0), row(f=104, ink=0.8))
    assert np.isclose(out["ink_spent"], -0.02)
    out = W.step(row(ink=0.5), row(f=104, ink=0.6))
    assert np.isclose(out["ink_refill"], 0.005)
    out = W.step(row(ink=0.05, salmonids=[chum()]), row(f=64 + 100, ink=0.05, salmonids=[chum()]))
    assert np.isclose(out["ink_low_threat"], W.TABLE.ink_low_threat_per_s * 64 / 60)


def test_paint_by_area():
    out = W.step(row(paint=1000), row(f=104, paint=1000 + int(W.TABLE.paint_area_pixels)))
    assert np.isclose(out["paint"], W.TABLE.paint_per_area)


def test_speed_terms_by_distance_closed():
    a = row(salmonids=[], eggs=[egg(10.0)], position=np.array((0, 0, 0), np.float32))
    b = row(f=104, eggs=[egg(10.0)], position=np.array((1, 0, 0), np.float32))
    assert np.isclose(W.step(a, b)["to_egg"], W.TABLE.to_egg_per_unit)
    basket = np.array(R.BASKETS[R.SPAWNING_GROUNDS][0], np.float32)
    a = row(held=1, position=basket + np.array((5, 0, 0), np.float32))
    b = row(f=104, held=1, position=basket + np.array((4, 0, 0), np.float32))
    assert np.isclose(W.step(a, b)["to_basket"], W.TABLE.to_basket_per_unit)
    # A jump in position (a knockback) closes at most the cap
    a = row(eggs=[egg(50.0)], position=np.zeros(3, np.float32))
    b = row(f=104, eggs=[egg(50.0)], position=np.array((40, 0, 0), np.float32))
    assert np.isclose(W.step(a, b)["to_egg"], W.TABLE.to_egg_per_unit * W.TABLE.closing_cap)


def test_mistakes():
    out = W.step(row(), row(f=160, in_enemy_ink=1, under_feet=2))
    assert np.isclose(out["enemy_ink"], W.TABLE.enemy_ink_per_s)
    out = W.step(row(), row(f=160), stick=1.0)
    assert np.isclose(out["wall_push"], W.TABLE.wall_push_per_s)
    out = W.step(row(), row(f=160, ink=0.0), zr=True)
    assert np.isclose(out["zr_no_ink"], W.TABLE.zr_no_ink_per_s)
    out = W.step(row(), row(f=160, splatling_held=85), zr=True)
    assert np.isclose(out["full_charge"], W.TABLE.full_charge_per_s)
    assert "full_charge" not in W.step(row(), row(f=160, splatling_held=85), zr=False)


def test_no_flat_penalty_for_living():
    assert set(W.step(row(), row(f=160))) == {"alive"}


def test_aim_potential_closes_on_the_same_threat():
    target = chum(x=2.0)
    target.position = np.array((2.0, 2.0, 0.0), np.float32)
    a = row(salmonids=[target])
    b = row(f=104, salmonids=[target])
    # The camera at (0, 2, 5) looks down -z; turned onto the target the angle is 0
    angle = np.arctan2(2.0, 5.0)
    c, s = np.cos(angle), np.sin(angle)
    b.rotation = np.array(((c, 0, s), (0, 1, 0), (-s, 0, c)), np.float32)
    assert np.isclose(W.step(a, b)["aim"], W.TABLE.aim_per_radian * angle, atol=1e-3)
    assert abs(W.step(b, a)["aim"] + W.TABLE.aim_per_radian * angle) < 1e-3


def test_observation_shapes_and_relative_salmonids():
    r = row(salmonids=[chum(x=3.0), chum(x=1.0, record=2)], eggs=[egg()])
    o = O.encode(r, np.zeros(O.ACTION_DIM, np.float32))
    assert o.player.shape == (O.PLAYER_DIM + O.ACTION_DIM,)
    assert o.salmonid_kinds[0] == 0 and o.salmonid_kinds[2] == O.KINDS - 1
    # Nearest first: the one at x = 1
    assert np.isclose(o.salmonids[0][0] * O.UNITS, 1.0)
    assert o.egg_mask.sum() == 1
    assert o.weapon == 0 and O.encode(row(main=24010), np.zeros(O.ACTION_DIM, np.float32)).weapon == (2401 % O.WEAPONS)


def test_attack_tokens_are_relative_and_nearest_first():
    from agentzero.rl import state as S

    r = row(salmonids=[], position=np.zeros(3, np.float32))
    nan = np.full(3, np.nan, np.float32)
    far = R.Attack(
        3, 1, 0, 1.0, np.array((30, 0, 0), np.float32), nan, np.array((20, 0, 0), np.float32), float("nan"), 1, 1
    )
    near = R.Attack(5, 0, 0, 1.0, np.array((5, 0, 0), np.float32), np.array((30, 0, 0), np.float32), nan, 2.0, 1, 1)
    r.attacks = [far, near]
    t = S.encode(r, S.Tracks())
    assert t.attack_mask.sum() == 2 and t.attack_kinds[0] == 5 and t.attack_kinds[1] == 3
    assert np.isclose(t.attacks[0, 3], 5 / O.UNITS)
    # A bomb's velocity is scaled, not moved; a missile's landing point moved, not scaled
    assert np.isclose(t.attacks[0, 4], 1.0)
    assert np.isclose(t.attacks[1, 8], 20 / O.UNITS) and t.attacks[1, 11] == 1.0
    assert S.encode(row(), S.Tracks()).attack_mask.sum() == 0


def test_a_row_without_camera_still_encodes():
    r = row()
    r.rotation = np.full((3, 3), np.nan, np.float32)
    r.camera_position = np.full(3, np.nan, np.float32)
    o = O.encode(r, np.zeros(O.ACTION_DIM, np.float32))
    assert np.isfinite(o.player).all()


def test_pink_noise_has_long_runs():
    x = pink(4096, 1, np.random.default_rng(0))[:, 0]
    white = np.random.default_rng(1).normal(size=4096)
    runs = lambda v: np.mean(np.diff(np.flatnonzero(np.diff(v > 0))))
    assert runs(x) > 2 * runs(white)


def _batch(b=4):
    import torch

    from agentzero.rl.model import CONTINUOUS

    o = {
        "player": torch.zeros(b, O.PLAYER_DIM + O.ACTION_DIM),
        "motion": torch.zeros(b, dtype=torch.long),
        "weapon": torch.zeros(b, dtype=torch.long),
        "threat": torch.zeros(b, O.THREAT),
        "water": torch.zeros(b, O.WATER),
        "salmonids": torch.zeros(b, O.SALMONIDS, O.SALMONID_DIM),
        "salmonid_kinds": torch.full((b, O.SALMONIDS), O.KINDS - 1),
        "eggs": torch.zeros(b, O.EGGS, O.EGG_DIM),
        "egg_mask": torch.zeros(b, O.EGGS),
        "vision": torch.randn(b, 33, 64),
        "ev13_continuous": torch.rand(b, CONTINUOUS) * 1.6 - 0.8,
        "ev13_buttons": (torch.rand(b, 4) > 0.5).float(),
    }
    return o


def test_a_residual_actor_at_step_0_is_ev13():
    import torch

    from agentzero.rl.model import (
        PRIOR_STD,
        Actor,
        ModelConfig,
        kl_to_prior,
        prior_logits,
        prior_mean,
    )

    actor = Actor(ModelConfig(residual=True))
    o = _batch()
    mean, log_std, logits = actor(o)
    assert torch.allclose(mean, prior_mean(o["ev13_continuous"]))
    assert torch.allclose(log_std.exp(), torch.tensor(PRIOR_STD).expand_as(log_std))
    assert torch.allclose(logits, prior_logits(o["ev13_buttons"]))
    assert torch.allclose(kl_to_prior(mean, log_std, logits, o), torch.zeros(4), atol=1e-5)
    # Off the prior the KL is positive
    assert (kl_to_prior(mean + 0.5, log_std, logits + 1.0, o) > 0).all()


def test_the_residual_learner_steps():
    import torch

    from agentzero.rl.model import ModelConfig
    from agentzero.rl.sac import Sac, SacConfig

    sac = Sac(ModelConfig(residual=True, width=32), SacConfig(actor_after=0), "cpu")
    batch = {
        "o": _batch(),
        "next": _batch(),
        "continuous": torch.zeros(4, 5),
        "buttons": torch.zeros(4, 4, dtype=torch.long),
        "reward": torch.ones(4),
        "terminal": torch.zeros(4),
        "discount": torch.full((4,), 0.99),
    }
    out = sac.update(batch)
    assert out["kl"] < 1e-3 and "beta" in out


def test_a_volley_lived_through_pays_once_and_a_death_does_not():
    v = W.Volley()
    assert v.update(row(f=100, missile_lock=2)) == 0.0
    assert v.features(130)[0] > 0 and v.features(130)[3] == 1.0
    assert v.update(row(f=150, missile_lock=0)) == 0.0
    assert v.update(row(f=100 + W.TABLE.volley_over_frames, missile_lock=0)) == W.TABLE.volley_survived
    assert (v.features(300) == 0).all() and (v.volleys, v.survived) == (1, 1)
    v = W.Volley()
    v.update(row(f=100, missile_lock=2))
    assert v.update(row(f=300, missile_lock=0, hp=0, motion=0x103)) == 0.0
    assert v.survived == 0


def test_moving_while_locked_pays_by_the_distance():
    a = row(missile_lock=1, position=np.zeros(3, np.float32))
    b = row(f=104, position=np.array((1, 0, 0), np.float32))
    assert np.isclose(W.step(a, b)["evade"], W.TABLE.evade_per_unit)
    assert "evade" not in W.step(row(position=np.zeros(3, np.float32)), b)


def test_the_basket_and_water_go_with_the_tide():
    r = row()
    r.tide = R.TIDE_LOW
    assert list(r.basket) == [27.0, 8.5, 19.5]
    r.tide = 1
    assert list(r.basket)[0] == -25.5
    o = O.encode(r, np.zeros(O.ACTION_DIM, np.float32))
    assert np.isclose(o.water[0], (0.0 - 9.0) / O.WATER_SCALE) and o.water[1] == 1.0
    r.tide = R.UNKNOWN_U8
    assert (O.encode(r, np.zeros(O.ACTION_DIM, np.float32)).water == 0).all()


def test_n_step_returns_stop_at_a_jobs_end(tmp_path):
    from agentzero.rl.replay import Replay

    r = Replay(tmp_path, 20, None)
    o = O.encode_empty()
    cont, press = np.zeros(5, np.float32), np.zeros(4, bool)
    for i, (reward, terminal, last) in enumerate(
        [(1, 0, 0), (1, 0, 0), (1, 1, 0), (0, 0, 1), (1, 0, 0), (1, 0, 0), (1, 0, 0), (1, 0, 0)]
    ):
        r.add(o, None, cont, press, float(reward), bool(terminal), bool(last))
    at = np.array([0, 1, 4])
    reward, place, terminal, factor = r.n_step(at, 3, 0.5)
    # From 0: three rewards, then the job's dying step is the third
    assert np.isclose(reward[0], 1 + 0.5 + 0.25) and terminal[0] == 1 and place[0] == 3
    # From 1: dies two steps on, its discount two steps' worth
    assert np.isclose(reward[1], 1.5) and terminal[1] == 1 and np.isclose(factor[1], 0.25)
    # From 4: all three, no job's end
    assert np.isclose(reward[2], 1.75) and terminal[2] == 0 and place[2] == 7 - 0


class _FakeMemory:
    """Guest memory as a dictionary of 8-byte pointers and written ranges."""

    def __init__(self, pointers):
        self.pointers = pointers
        self.written = []

    def read(self, ranges):
        return {"bytes": [self.pointers.get(a, b"").ljust(n, b"\0") if a in self.pointers else None for a, n in ranges]}

    def write(self, ranges):
        self.written.extend(ranges)


def test_a_jobs_choice_goes_to_the_next_scenes_setting():
    from agentzero.rl import reset as S

    setting = 0x9000
    holder, scenes, context = 0x1000, 0x2000, 0x3000
    p = lambda v: v.to_bytes(8, "little")
    memory = _FakeMemory(
        {
            S.SCENES_HOLDER: p(holder),
            holder: p(scenes),
            scenes + S.SCENE_NEXT: p(context),
            context + S.CONTEXT_SETTING: p(setting),
        }
    )
    assert S.write_choice(memory, S.JobChoice([1, 2, 3, 4])) == 7
    written = dict((a, b) for a, b in memory.written)
    assert written[setting + 0x2E0] == b"".join(v.to_bytes(4, "little") for v in (1, 2, 3, 4))
    for i in range(4):
        assert written[setting + 0xC0 + i * 0x78 + 0x70] == (20040).to_bytes(4, "little")
    assert written[setting + 0xB4] == (0).to_bytes(4, "little")
    assert written[setting + 0xB8] == (4).to_bytes(4, "little")


def test_tracks_are_relative_with_masks():
    from agentzero.rl import state as S

    tracks = S.Tracks()
    far = chum(x=6.0)
    for f in range(0, 72, 2):
        tracks.update(row(f=f, salmonids=[far], position=np.array((1.0, 0, 0), np.float32)))
    r = row(f=72, salmonids=[far], position=np.array((1.0, 0, 0), np.float32))
    tracks.update(r)
    t = S.encode(r, tracks)
    assert t.player_mask.sum() == 1 and t.kinds[0] == 0
    points = t.salmonids[0][16:].reshape(-1, 4)
    assert points[0, 3] == 1 and np.isclose(points[0, 0] * O.UNITS, 5.0)  # 0.1 s ago, 5 from the player
    assert points[-1, 3] == 0  # 6.4 s ago: none yet
    # Long after: its old points go, never all of a thing still seen
    for f in range(72, 900, 2):
        tracks.update(row(f=f, salmonids=[far]))
    assert len(tracks.salmonids.seen) == 1
    assert t.players.shape[1] == S.PLAYER_DIM and t.eggs.shape == (S.EGGS, S.EGG_DIM)


def test_table_6_multiplies_by_three():
    assert W.TABLE_VERSION == 14
    assert W.TABLE.boss_kill == 9.0 and W.TABLE.chum_kill == 0.3 and W.TABLE.cohock_kill == 0.9
    assert np.isclose(W.TABLE.boss_hit_per_hp, 0.6 / 1000)


def test_rows_with_attacks_and_the_salmonids_later_fields():
    layout = R.Layout(64, 79, 64, 201, 82, 24, 54)
    head = bytearray(79)
    sal = bytearray(82)
    struct.pack_into("<3f i H 4B H", sal, 0, 4.0, 5.0, 6.0, 9, 12, 5, 0xFF, 0xFF, 0xFF, 2)
    struct.pack_into("<6i", sal, 24, 900, 800, -1, 1000, 1000, -1)
    R.SALMONID_TAIL.pack_into(sal, 48, 0, 0, 1, 12.0, 3, 0, -1, 1, 1, 0, 0, 7, 8)
    attack = R.ATTACK_FORMAT.pack(3, 1, 0, 4.0, 1, 2, 3, 4, 5, 6, 7, 8, 9, float("nan"), 11, 2)
    size = 79 + 64 + 82 + 54 + 6  # a row may hold more than this reader knows
    struct.pack_into("<H6B", head, 0, size, 0, 3, 0, 1, 0, 0)
    head[78] = 1
    parsed = R.parse_row(bytes(head) + bytes(64) + bytes(sal) + attack + bytes(6), layout)
    s = parsed.salmonids[0]
    assert list(s.forward) == [0, 0, 1] and s.behaviour == 3 and s.target == 0 and s.flags == 1
    assert s.shots == (7, 8)
    a = parsed.attacks[0]
    assert (a.kind, a.state, a.activation) == (3, 1, 2) and list(a.b) == [7, 8, 9] and a.r != a.r


def test_older_files_have_no_attacks():
    layout = R.Layout(64, 78, 64, 201, 48, 24)
    head = bytearray(78)
    struct.pack_into("<H6B", head, 0, 78 + 64, 0, 3, 0, 0, 0, 0)
    assert R.parse_row(bytes(head) + bytes(64), layout).attacks is None


def _checkpoint():
    from pathlib import Path

    path = Path("/home/cjr/.cache/nosnap/agentzero-runs/policy/ev13/epoch15.pt")
    if not path.exists():
        pytest.skip("no ev13 checkpoint here")
    return path


def test_at_step_0_the_outputs_equal_the_frozen_copys():
    import torch

    from agentzero.rl import state as S
    from agentzero.rl.driver2 import tensors
    from agentzero.rl.policy2 import StatePolicy

    policy = StatePolicy(_checkpoint(), "cpu")
    torch.manual_seed(0)
    windows, newest = torch.randn(1, 80, 512), torch.randn(1, 32, 512)
    t = S.empty()
    t.player_mask[0] = 1
    t.players[0, :10] = 1.0
    t.kinds[0] = 3
    t.salmonids[0, :5] = 0.5
    weapon = torch.tensor([0])
    with torch.no_grad():
        a = policy.read(windows, newest, tensors(t, "cpu"), weapon)
    b = policy.frozen_read(windows, newest, tensors(t, "cpu"), weapon)
    for name in ("direct", "plans", "scores"):
        assert torch.allclose(a[name], b[name], atol=1e-6), name
    # A saved run, its state gates open: the later inputs change nothing while they start
    policy.state_gates.data.fill_(0.1)
    plain = tensors(t, "cpu")
    with torch.no_grad():
        c = policy.read(windows, newest, plain, weapon)
    t.attacks[0, :6] = 0.4
    t.attack_mask[0] = 1
    t.attack_kinds[0] = 3
    t.salmonid_extra[0] = 0.7
    t.behaviours[0] = 5
    with torch.no_grad():
        d = policy.read(windows, newest, tensors(t, "cpu"), weapon)
    for name in ("direct", "plans", "scores"):
        assert torch.allclose(c[name], d[name], atol=1e-6), name


def test_the_people_import_maps_a_controller_into_the_loops_numbers():
    import numpy as np

    from agentzero.rl.person import Controls, action_over

    c = Controls(
        time_ms=np.arange(0.0, 1000.0, 10.0),
        buttons=np.array([[i % 100 >= 50, 0, 0, 0, 0] for i in range(100)], bool),
        left=np.full((100, 2), 0.5),
        right_x=np.full(100, 200.0),
        imu_ms=np.arange(0.0, 1000.0, 5.0),
        gyro=np.tile((0.0, 20.0, 40.0), (200, 1)),
    )
    numbers, pressed = action_over(c, 600.0, 700.0, 0.05)
    assert numbers[0] == 0.5 and pressed[0]
    assert np.isclose(numbers[2], np.tanh((40 + 0.1 * 100) / 100), atol=1e-5)
    assert np.isclose(numbers[3], np.tanh(0.2), atol=1e-5)


def test_jobs_of_rows_begin_at_the_hand_over_and_end_at_a_death():
    from agentzero.rl.person import jobs_of

    rows = [row(f=0, motion=315), row(f=2), row(f=4), row(f=6, hp=0, motion=0x103), row(f=8, motion=0x103)]
    rows.append(row(f=10, motion=315))
    rows.append(row(f=12))
    assert jobs_of(rows) == [(1, 3), (6, 6)]


def test_a_mixed_batch_keeps_its_share(tmp_path):
    from agentzero.rl.replay2 import Mixed, Replay2

    def fill(path, count):
        r = Replay2(path, 400, 512, (33, 64))
        t = _empty_position()
        for i in range(count):
            t["seen"] = i
            t["last"] = False
            r.add(dict(t))
        return r

    a, b = fill(tmp_path / "a", 300), fill(tmp_path / "b", 300)
    mixed = Mixed(a, [(b, 0.25)])
    rng = np.random.default_rng(0)
    at = mixed.choose(16, rng, 3)
    assert len(at[0]) == 12 and len(at[1]) == 4
    reward, following, terminal, discount = mixed.n_step(at, 3, 0.9)
    assert reward.shape == (16,) and terminal.sum() == 0
    assert mixed.state(at, "cpu")["players"].shape[0] == 16
    assert mixed.windows(following, "cpu").shape == (16, 80, 512)


def _empty_position():
    from agentzero.rl import state as S

    t = S.empty()
    return {
        "players": t.players,
        "motions": t.motions,
        "kinds": t.kinds,
        "reward": 1.0,
        "terminal": False,
    }


def test_the_taught_copy_reads_as_the_model_that_taught_it():
    import torch

    from agentzero.rl import state as S
    from agentzero.rl.driver2 import tensors
    from agentzero.rl.policy2 import StatePolicy

    policy = StatePolicy(_checkpoint(), "cpu")
    torch.manual_seed(0)
    windows, newest = torch.randn(1, 80, 512), torch.randn(1, 32, 512)
    t = S.empty()
    t.player_mask[0] = 1
    t.players[0, :10] = 1.0
    with torch.no_grad():
        policy.state_gates.fill_(0.3)
        policy.base.direct_head.weight.mul_(1.1)
        a = policy.read(windows, newest, tensors(t, "cpu"), torch.tensor([0]))
        untaught = policy.frozen_read(windows, newest, tensors(t, "cpu"), torch.tensor([0]))
    assert not torch.allclose(a["scores"], untaught["scores"], atol=1e-6) or not torch.allclose(
        a["direct"], untaught["direct"], atol=1e-6
    )
    policy.teach({k: v.clone() for k, v in policy.state_for_save().items()})
    b = policy.frozen_read(windows, newest, tensors(t, "cpu"), torch.tensor([0]))
    assert torch.allclose(a["direct"], b["direct"], atol=1e-6)
    assert torch.allclose(a["scores"], b["scores"], atol=1e-6)


def test_each_reward_event_has_its_group():
    from agentzero.rl import reward as Wd

    parts = Wd.parts_of({"aim": 0.1, "hit": 0.2, "boss_hit": 0.3, "death": -3.3, "paint": 0.05, "chum_kill": 0.3})
    assert np.isclose(parts.sum(), 0.1 + 0.2 + 0.3 - 3.3 + 0.05 + 0.3)
    assert np.isclose(parts[Wd.GROUP_NAMES.index("shoot")], 0.8)
    assert np.isclose(parts[Wd.GROUP_NAMES.index("job")], 0.0)


def test_stages_come_in_along_a_ramp_on_their_row_and_stay():
    from agentzero.rl.stages import RAMP_UPDATES, Stages
    from agentzero.rl.reward import GROUP_NAMES

    harm = GROUP_NAMES.index("hurt")
    s = Stages()
    death = GROUP_NAMES.index("death")
    assert s.weights(0)[death] == 0.0 and s.weights(0)[harm] == 1.0
    assert not s.check({"within_10": 0.39, "kills": 3.0, "median_alive": 10.0}, 100)
    assert not s.check({"within_10": 0.5, "kills": 1.9, "median_alive": 10.0}, 100)
    assert s.check({"within_10": 0.4, "kills": 2.0, "median_alive": 10.0}, 1000)
    assert np.isclose(s.weights(1000)[death], 0.0)
    assert np.isclose(s.weights(1000 + RAMP_UPDATES // 2)[death], 0.5)
    assert np.isclose(s.weights(1000 + RAMP_UPDATES)[death], 1.0)
    assert not s.check({"within_10": 0.1, "kills": 0.0, "median_alive": 10.0}, 2000)
    assert s.index == 1
    assert s.below({"within_10": 0.1, "kills": 3.0}) == ["within_10 0.1 under 0.4"]
    costs = GROUP_NAMES.index("costs")
    assert s.check({"within_10": 0.5, "kills": 3.0, "median_alive": 40.0}, 10000)
    assert np.isclose(s.weights(10000)[costs], 0.0)
    assert np.isclose(s.weights(10000 + RAMP_UPDATES // 2)[costs], 0.5)
    assert np.isclose(s.weights(10000 + RAMP_UPDATES)[costs], 1.0)
    assert s.weights(10000 + RAMP_UPDATES)[death] == 1.0


def test_a_seed_of_our_jobs_read_its_tide_as_the_model_says():
    from agentzero.rl.reset import high_tide_seed, tides_of

    assert all(t == 2 for t in tides_of(high_tide_seed(np.random.default_rng(0))))
    assert all(t in (0, 1, 2) for t in tides_of([1, 0, 0, 0]))


def test_the_rule_turns_toward_its_target_and_shoots_on_it():
    from agentzero.rl import rule as U
    from agentzero.rl.rows import FLAG_CAMERA, FLAG_IN_JOB  # noqa: F401

    far_right = chum(x=5.0)
    r = row(salmonids=[far_right])
    r.camera_position = np.array((0, 0, 0), np.float32)
    r.rotation = np.eye(3, dtype=np.float32)
    yaw, pitch, zr = U.aim(r)
    assert yaw < 0  # a target to the right: a negative yaw
    assert not zr
    assert U.aim(row(salmonids=[])) is None


def test_the_aim_formula_pays_for_turning_toward():
    import torch

    from agentzero.rl import state as S
    from agentzero.rl.sac3 import aim_by_formula

    t = S.empty()
    o = {
        "salmonids": torch.from_numpy(t.salmonids.copy())[None],
        "kinds": torch.from_numpy(t.kinds.copy())[None].long(),
    }
    o["kinds"][0, 0] = 0
    o["salmonids"][0, 0, :4] = torch.tensor([0.1, 0.0, -0.1, 0.1])  # to the right, 45 degrees
    action = torch.zeros(1, 2, 4)
    action[0, 0, 2] = -0.3  # a negative yaw turns right, toward it
    action[0, 1, 2] = 0.3
    closed = aim_by_formula(o, action)
    assert closed[0, 0] > 0 > closed[0, 1]


def test_the_decomposed_critic_learns_a_step_through_mixed(tmp_path):
    import torch

    from agentzero.rl import state as S
    from agentzero.rl.policy2 import StatePolicy
    from agentzero.rl.replay2 import Mixed, Replay2
    from agentzero.rl.sac2 import Sac2Config
    from agentzero.rl.sac3 import Sac3
    from agentzero.rl.stages import Stages

    def fill(path):
        r = Replay2(path, 400, 512, (33, 64))
        t = S.empty()
        for i in range(300):
            r.add({"players": t.players, "motions": t.motions, "kinds": t.kinds, "reward": 0.1, "terminal": False,
                   "parts": np.full(11, 0.1, np.float32), "seen": i, "last": False})  # fmt: skip
        return r

    policy = StatePolicy(_checkpoint(), "cpu")
    config = Sac2Config(critic_batch=8, actor_batch=4, actor_after=0, actor_every=1)
    sac = Sac3(policy, config, "cpu", Stages())
    sac.indices = list(range(6))
    tok = lambda z: torch.zeros(len(z), 32, 512)
    mixed = Mixed(fill(tmp_path / "a"), [(fill(tmp_path / "b"), 0.25)])
    out = sac.update(mixed, tok, np.random.default_rng(0))
    assert out["loss_aim"] >= 0 and "kl" in out
    sac.actor_on = False
    assert "kl" not in sac.update(mixed, tok, np.random.default_rng(1))


def test_table_8_pays_for_living_and_weighs_what_was_earned():
    from agentzero.rl import reward as Wd
    from agentzero.rl.reward import GROUP_NAMES
    from agentzero.rl.stages import STAGES, vector

    a, b = row(f=100), row(f=160)
    assert np.isclose(Wd.step(a, b)["alive"], 0.1)
    assert "alive" not in Wd.step(a, row(f=160, hp=0, motion=0x103))
    weights = vector(STAGES[0])
    assert weights[GROUP_NAMES.index("death")] == 0.0 and weights[GROUP_NAMES.index("costs")] == 0.0
    assert (
        weights[GROUP_NAMES.index("hurt")] == 1.0
        and weights[GROUP_NAMES.index("danger")] == 1.0
        and weights[GROUP_NAMES.index("shoot")] == 1.0
    )
    assert Wd.group_of("ink_low_threat") == GROUP_NAMES.index("costs")


def test_a_terrain_token_is_nothing_until_its_gate_opens():
    import torch

    from agentzero.rl import state as S
    from agentzero.rl.driver2 import tensors
    from agentzero.rl.policy2 import StatePolicy

    policy = StatePolicy(_checkpoint(), "cpu")
    windows, newest = torch.randn(1, 80, 512), torch.randn(1, 32, 512)
    t = S.empty()
    t.player_mask[0] = 1
    plain = tensors(t, "cpu")
    t.terrain = np.ones(S.TERRAIN_SHAPE, np.float32)
    ground = tensors(t, "cpu")
    with torch.no_grad():
        a = policy.read(windows, newest, plain, torch.tensor([0]))
        b = policy.read(windows, newest, ground, torch.tensor([0]))
        assert torch.equal(a["direct"], b["direct"])
        policy.terrain_gates.fill_(0.5)
        c = policy.read(windows, newest, ground, torch.tensor([0]))
    assert not torch.allclose(a["direct"], c["direct"])


def test_terrain_numbers_read_sea_and_water():
    from types import SimpleNamespace

    from agentzero.rl import state as S

    height = np.zeros((16, 5))
    height[0, 0] = np.nan
    height[1, 0] = 80.0
    below = np.zeros((16, 5), bool)
    below[0, 0] = True
    n = S.terrain_numbers(SimpleNamespace(height=height, below_water=below, wall=np.zeros((16, 5), bool)))
    assert n.shape == S.TERRAIN_SHAPE
    assert n[0, 0].tolist() == [0.0, 0.0, 1.0, 0.0] and n[1, 0, 0] == 2.0


def test_a_stick_toward_the_water_comes_back_on_land():
    from types import SimpleNamespace

    from agentzero.rl import rule as U

    class World:
        def around(self, position, yaw, line):
            below = np.zeros((16, 5), bool)
            below[:4] = True  # ahead and to the right of it
            return SimpleNamespace(height=np.zeros((16, 5)), below_water=below, wall=np.zeros((16, 5), bool))

    r = row()
    r.tide = 2
    lx, ly = U.on_land(r, World(), 0.0, 1.0)  # straight at it
    assert (lx, ly) != (0.0, 1.0)
    assert ly < 0.95
    assert U.on_land(r, World(), 0.0, -1.0) == (0.0, -1.0)  # dry behind
    assert U.on_land(r, World(), 0.01, 0.02) == (0.01, 0.02)  # not moving


def test_the_small_actor_learns_a_step_and_is_small(tmp_path):
    import torch

    from agentzero.rl import state as S
    from agentzero.rl.replay2 import Mixed, Replay2
    from agentzero.rl.sac2 import Sac2Config
    from agentzero.rl.small import SmallActor, SmallSac
    from agentzero.rl.stages import Stages

    def fill(path):
        r = Replay2(path, 200, 512, (33, 64), context=1)
        t = S.empty()
        for i in range(100):
            r.add({"players": t.players, "motions": t.motions, "kinds": t.kinds, "reward": 0.1, "terminal": False,
                   "parts": np.full(11, 0.01, np.float32), "seen": i, "last": False})  # fmt: skip
        return r

    actor = SmallActor()
    assert 400_000 < sum(p.numel() for p in actor.parameters()) < 1_000_000
    config = Sac2Config(critic_batch=8, actor_batch=4, actor_after=0, actor_every=1)
    sac = SmallSac(actor, config, "cpu", Stages())
    mixed = Mixed(fill(tmp_path / "a"), [(fill(tmp_path / "b"), 0.5)])
    out = sac.update(mixed, None, np.random.default_rng(0))
    assert "entropy_camera" in out and "loss_aim" in out
    state = sac.state()
    sac.load(state)
    o = mixed.run.state(np.arange(4), "cpu")
    action, log_p, press = actor.sample(o)
    assert action.shape == (4, 4) and log_p.shape == (4, 4) and press.shape == (4, 6)
    assert torch.isfinite(log_p).all()


def test_table_9_pays_a_refill_when_it_is_needed_and_counts_empty_zr_with_paint():
    from agentzero.rl import reward as Wd
    from agentzero.rl.reward import GROUP_NAMES

    low, high = row(f=100, ink=0.2), row(f=104, ink=0.3)
    assert np.isclose(Wd.step(low, high)["ink_refill"], 0.1)
    low, high = row(f=100, ink=0.6), row(f=104, ink=0.7)
    assert np.isclose(Wd.step(low, high)["ink_refill"], 0.005)
    assert Wd.group_of("zr_no_ink") == GROUP_NAMES.index("paint")
    assert Wd.TABLE.zr_no_ink_per_s == -0.3


def test_table_10_leaving_pays_entering_costs_and_appearing_pays_nothing():
    from agentzero.rl import reward as Wd

    near, far = chum(x=1.0), chum(x=2.5)
    a, b = row(f=100, salmonids=[near]), row(f=104, salmonids=[far])
    leaving = Wd.step(a, b)["danger_bite"]
    assert leaving > 0 and np.isclose(leaving, 0.3 * ((1 - 1 / 3) - (1 - 2.5 / 3)))
    assert np.isclose(Wd.step(b, a)["danger_bite"], -leaving)  # back: nothing kept
    assert "danger_bite" not in Wd.step(row(f=100), b)  # it appeared
    assert "danger_bite" not in Wd.step(a, row(f=104))  # it vanished


def test_table_10_rent_and_the_weak_points():
    from agentzero.rl import reward as Wd

    def boss(kind, behaviour, hp=(1000,), x=1.0):
        s = chum(x=x, kind=kind)
        s.behaviour, s.hp = behaviour, hp
        return s

    a, b = row(f=100, salmonids=[boss(9, 5)]), row(f=160, salmonids=[boss(9, 5)])
    assert np.isclose(Wd.step(a, b)["danger_rent"], -0.2)
    hurt = row(f=104, salmonids=[boss(9, 7)])
    assert "maws_bombed" not in Wd.step(a, hurt)  # no throw: shots
    assert Wd.step(a, hurt, threw=True)["maws_bombed"] == 3.0
    assert "maws_bombed" not in Wd.step(row(f=100, salmonids=[boss(9, 4)]), hurt, threw=True)  # mouth shut
    up = row(f=100, salmonids=[boss(12, 8)])
    assert Wd.step(up, row(f=104, salmonids=[boss(12, 9)]))["flipper_down"] == 3.0
    fly = lambda hp: row(f=100, salmonids=[boss(5, 4, hp=hp, x=20.0)])
    assert Wd.step(fly((3600, 300, 3000)), fly((3600, 0, 3000)))["flyfish_launcher"] == 3.0
    assert "flyfish_launcher" not in Wd.step(fly((0, 0, 0)), fly((3600, 3000, 3000)))
    assert Wd.group_of("danger_rent") == Wd.GROUP_NAMES.index("danger")
    assert Wd.group_of("maws_bombed") == Wd.GROUP_NAMES.index("shoot")


def test_a_row_reads_jobs_of_a_table_with_fewer_groups():
    from agentzero.rl.stages import row_of

    job = {"near_rows": 1, "within_10": 0.5, "kills": 1, "seconds_alive": 5.0, "drowned": False, "timer_at_end": 100}
    row = row_of(
        [
            job | {"reward": 1.0, "reward_by_group": {"aim": 1.0}},
            job | {"reward": 3.0, "reward_by_group": {"danger": 2.0}},
        ]
    )
    assert row["by_group"]["aim"] == 0.5 and row["by_group"]["danger"] == 1.0 and row["score"] == 2.0


def test_table_11_the_view_a_scrappers_rear_and_the_eel():
    from agentzero.rl import reward as Wd
    from agentzero.rl import rule as U

    def looking(pitch_deg, **k):
        r = row(**k)
        c, s = np.cos(np.radians(pitch_deg)), np.sin(np.radians(pitch_deg))
        r.rotation = np.array(((1, 0, 0), (0, c, -s), (0, s, c)), np.float32)  # forward's y is s
        return r

    up, level = looking(40.0, f=100), looking(25.0, f=104)
    closed = Wd.step(up, level)["view_level"]
    assert np.isclose(closed, 0.5 * np.radians(15.0))
    assert np.isclose(Wd.step(level, up)["view_level"], -closed)
    assert np.isclose(Wd.step(up, looking(40.0, f=160))["view_rent"], -0.1)
    assert "view_rent" not in Wd.step(looking(10.0, f=100), looking(10.0, f=160))
    # Coming on screen pays what going off costs; dying or going pays nothing
    ahead, behind = chum(x=0.0), chum(x=0.0)
    ahead.position = np.array((0.0, 2.0, -5.0), np.float32)
    behind.position = np.array((0.0, 2.0, 15.0), np.float32)
    seen, unseen = looking(0.0, f=104, salmonids=[ahead]), looking(0.0, f=100, salmonids=[behind])
    assert np.isclose(Wd.step(unseen, seen)["view_seek"], 0.1)
    assert np.isclose(Wd.step(seen, looking(0.0, f=108, salmonids=[behind]))["view_seek"], -0.1)
    assert "view_seek" not in Wd.step(seen, looking(0.0, f=108))
    # The Steel Eel: no aim at it, and the rule leaves it alone
    eel = chum(x=4.0, kind=Wd.KIND_EEL)
    assert U.aim(row(salmonids=[eel])) is None
    turned = row(f=104, salmonids=[eel])
    turned.rotation = np.array(((0, 0, 1), (0, 1, 0), (-1, 0, 0)), np.float32)
    assert "aim" not in Wd.step(row(salmonids=[eel]), turned)
    # A Scrapper: its rear pays while on it, its front no aim
    shield = chum(x=0.0, kind=Wd.KIND_SCRAPPER)
    shield.position = np.array((0.0, 2.0, -5.0), np.float32)
    shield.forward = np.array((0.0, 0.0, -1.0), np.float32)  # looking away from the player, at z = 0
    assert np.isclose(Wd.step(row(f=100, salmonids=[shield]), row(f=160, salmonids=[shield]))["scrapper_rear"], 1.0)
    shield.forward = np.array((0.0, 0.0, 1.0), np.float32)
    assert "scrapper_rear" not in Wd.step(row(f=100, salmonids=[shield]), row(f=160, salmonids=[shield]))
    assert Wd.TABLE.close_kill_factor == 1.0


def test_table_12_ink_that_paints_or_hits_is_not_wasted():
    from agentzero.rl import reward as Wd

    def fired(f, ink, paint=0, hp=1000):
        return row(f=f, ink=ink, paint=paint, salmonids=[chum(x=30.0, hp=hp)])

    # Into the water: nothing comes of it, and it is charged when its time is up
    ledger = Wd.InkLedger()
    assert ledger.update(fired(100, 1.0), fired(104, 0.5)) == 0.0  # a bomb's drop is not a shot
    ledger = Wd.InkLedger()
    assert ledger.update(fired(100, 1.0), fired(104, 0.99)) == 0.0
    assert np.isclose(ledger.update(fired(104, 0.99), fired(170, 0.99)), -0.6 * 0.01, atol=1e-6)
    assert np.isclose(ledger.tanks, 0.01, atol=1e-6)
    # Painting a tank's worth of its share, or hitting for it, cancels it
    ledger = Wd.InkLedger()
    ledger.update(fired(100, 1.0), fired(104, 0.99))
    ledger.update(fired(104, 0.99), fired(120, 0.99, paint=200))
    assert ledger.update(fired(120, 0.99, paint=200), fired(180, 0.99, paint=200)) == 0.0
    ledger = Wd.InkLedger()
    ledger.update(fired(100, 1.0), fired(104, 0.99))
    ledger.update(fired(104, 0.99), fired(120, 0.99, hp=610))
    assert ledger.update(fired(120, 0.99, hp=610), fired(180, 0.99, hp=610)) == 0.0
    # In the air when the job ends: not charged
    ledger = Wd.InkLedger()
    ledger.update(fired(100, 1.0), fired(104, 0.99))
    assert ledger.update(fired(104, 0.99), row(f=108, hp=0, motion=0x103)) == 0.0
    assert not ledger.pending
    assert Wd.group_of("ink_wasted") == Wd.GROUP_NAMES.index("paint")


def test_table_13_a_closed_cycle_of_ink_sums_to_nothing():
    from agentzero.rl import reward as Wd

    levels = (1.0, 0.7, 0.45, 0.35, 0.1, 0.0, 0.3, 0.42, 0.9, 0.2, 1.0)  # shots, a bomb, crossing 40% both ways
    total = 0.0
    for i, (a, b) in enumerate(zip(levels[:-1], levels[1:])):
        events = Wd.step(row(f=100 + i * 4, ink=a), row(f=104 + i * 4, ink=b))
        total += events.get("ink_used", 0.0) + events.get("ink_refill", 0.0)
    assert abs(total) < 1e-6
    # A step across 40% priced on each side of it, not by where it began
    assert np.isclose(Wd.step(row(f=100, ink=0.3), row(f=104, ink=0.5))["ink_refill"], 0.1 + 0.005)
    # A bomb thrown from full: 0.7 of a tank down to 30%
    used = Wd.step(row(f=100, ink=1.0), row(f=104, ink=0.3))["ink_used"]
    assert np.isclose(used, -(0.03 + 0.1))
    # Guards: a death, and a row without a reading, are no refill
    assert "ink_refill" not in Wd.step(row(f=100, ink=0.1, hp=0, motion=0x103), row(f=104, ink=1.0))
    assert "ink_refill" not in Wd.step(row(f=100, ink=float("nan")), row(f=104, ink=1.0))
    assert Wd.group_of("ink_used") == Wd.GROUP_NAMES.index("paint")


def test_cloning_the_rule_where_it_has_a_target_and_ink(tmp_path):
    import torch

    from agentzero.rl import state as S
    from agentzero.rl.replay2 import Mixed, Replay2
    from agentzero.rl.sac2 import Sac2Config
    from agentzero.rl.small import SmallActor, SmallSac
    from agentzero.rl.stages import Stages

    tracks = S.Tracks()
    r = row(ink=0.37)
    tracks.update(r)
    assert np.isclose(S.encode(r, tracks).players[0, S.PLAYER_INK], 0.37)

    def fill(path, near):
        replay = Replay2(path, 200, 512, (33, 64), context=1)
        t = S.empty()
        t.players[0, S.PLAYER_INK] = 0.5
        for i in range(100):
            kinds = t.kinds.copy()
            salmonids = t.salmonids.copy()
            if near and i % 2:
                kinds[0], salmonids[0, 3] = 0, 5.0 / S.O.UNITS
            replay.add({"players": t.players, "motions": t.motions, "kinds": kinds, "salmonids": salmonids,
                        "reward": 0.0, "terminal": False, "parts": np.zeros(11, np.float32), "seen": i, "last": False,
                        "continuous": np.array((0, 0, 0.5, -0.5), np.float32), "buttons": np.zeros(6)})  # fmt: skip
        return replay

    actor = SmallActor()
    config = Sac2Config(critic_batch=8, actor_batch=4, actor_after=0, actor_every=1)
    sac = SmallSac(actor, config, "cpu", Stages())
    rule = fill(tmp_path / "rule", True)
    mixed = Mixed(fill(tmp_path / "run", False), [(rule, 0.5)])
    sac.clone_replay, sac.clone_start, sac.clone_floor, sac.clone_decay = rule, 2.0, 0.5, 100.0
    out = sac.update(mixed, None, np.random.default_rng(0))
    assert out["clone_weight"] == 2.0 and out["clone_camera"] > 0
    assert (sac._places_to_clone() % 2 == 1).all()
    sac.actor_steps = sac.clone_from + 10_000
    assert sac.clone_weight() == 0.5
    assert np.isfinite(out["loss_pi"]) and torch.isfinite(actor.mean.weight).all()


def test_a_teachers_line_becomes_the_loops_numbers_and_a_stub_answers(tmp_path):
    import stat

    from agentzero.rl import small as M

    line = {"buttons": ["zr", "y", "plus"], "left_stick": [3600, 1847], "gyro": [21, 972, 4], "task": "fight"}
    coord, pressed, action, dropped = M.numbers_of(line)
    assert np.isclose(coord[0], 1.0) and coord[1] == 0.0 and coord[2] == 0.0
    assert np.isclose(coord[3], np.tanh((972 + 28) * 0.07 / 100.0))
    assert pressed.tolist() == [True, False, False, False, False, True]
    assert action.buttons == ["zr", "y"] and dropped == ["plus"]
    action.line()  # allowed
    coord, pressed, action, _ = M.numbers_of({"buttons": [], "left_stick": None, "gyro": None})
    assert coord.tolist() == [0, 0, 0, 0] and action.left_stick == (2100, 1847)

    stub = tmp_path / "bot"
    stub.write_text(
        "#!/usr/bin/env python3\nimport struct, sys, json\n"
        "i = sys.stdin.buffer\ni.read(64)\n"
        "while True:\n"
        "    h = i.read(2)\n"
        "    if len(h) < 2: break\n"
        "    n = struct.unpack('<H', h)[0]\n"
        "    if n == 0: continue\n"
        "    i.read(n - 2)\n"
        "    print(json.dumps({'buttons': [], 'left_stick': None, 'gyro': None, 'task': 'size%d' % n}), flush=True)\n"
    )
    stub.chmod(stub.stat().st_mode | stat.S_IEXEC)
    teacher = M.Teacher(stub, tmp_path / "grid", bytes(64))
    teacher.new_job()
    assert teacher.answer((10).to_bytes(2, "little") + bytes(8))["task"] == "size10"
    assert teacher.answer((12).to_bytes(2, "little") + bytes(10))["task"] == "size12"
    teacher.close()


def test_each_lethal_zone_reads_in_or_out_and_the_way_to_it():
    import torch

    from agentzero.rl import obs as O
    from agentzero.rl import reward as Wd
    from agentzero.rl import state as S
    from agentzero.rl.driver2 import tensors
    from agentzero.rl.sac2 import ZONE_NAMES, zone_numbers

    def fresh():
        return tensors(S.empty(), "cpu")

    o = fresh()
    assert float(zone_numbers(o).abs().sum()) == 0.0
    o["kinds"][0, 0], o["behaviours"][0, 0] = Wd.KIND_FLIPPER, 8
    o["salmonid_extra"][0, 0, 7:10] = torch.tensor((3.0, 0.0, 0.0)) / O.UNITS
    n = zone_numbers(o)[0, ZONE_NAMES.index("flipper")]
    assert abs(float(n[0]) - 0.5) < 1e-5 and abs(float(n[1]) - 1.0) < 1e-5 and float(n[3]) == 1.0
    o["behaviours"][0, 0] = 1  # not aiming at a place
    assert float(zone_numbers(o).abs().sum()) == 0.0

    o = fresh()  # a bomb thrown, 5 units behind: half of 10 deep, and the way to it behind
    o["attack_mask"][0, 0], o["attack_kinds"][0, 0], o["attack_states"][0, 0] = 1.0, Wd.ATTACK_BOMB, 2
    o["attacks"][0, 0, :3] = torch.tensor((0.0, 0.0, 5.0)) / O.UNITS
    n = zone_numbers(o)[0, ZONE_NAMES.index("bomb")]
    assert abs(float(n[0]) - 0.5) < 1e-5 and abs(float(n[2]) - 1.0) < 1e-5
    o["attack_states"][0, 0] = 1  # held: not yet
    assert float(zone_numbers(o).abs().sum()) == 0.0

    o = fresh()  # of two missiles the deeper, and a landing point known only
    for i, x in enumerate((2.5, 1.0)):
        o["attack_mask"][0, i], o["attack_kinds"][0, i] = 1.0, Wd.ATTACK_MISSILE
        o["attacks"][0, i, 8:12] = torch.tensor((x / O.UNITS, 0.0, 0.0, 1.0))
    n = zone_numbers(o)[0, ZONE_NAMES.index("missile")]
    assert abs(float(n[0]) - (1 - 1.0 / Wd.ZONES["missile"].radius)) < 1e-5

    o = fresh()  # an Eel's points count only with an Eel
    o["attack_mask"][0, 0], o["attack_kinds"][0, 0] = 1.0, Wd.ATTACK_EEL
    o["attacks"][0, 0, :3] = torch.tensor((1.0, 0.0, 0.0)) / O.UNITS
    assert float(zone_numbers(o).abs().sum()) == 0.0
    o["kinds"][0, 3] = Wd.KIND_EEL
    o["salmonids"][0, 3, 3:6] = torch.tensor((20.0 / O.UNITS, 0.0, 1.0))
    n = zone_numbers(o)[0, ZONE_NAMES.index("eel")]
    assert float(n[0]) > 0.5 and abs(float(n[1]) - 1.0) < 1e-5


def test_cloning_draws_the_rare_and_the_life_saving_more():
    from types import SimpleNamespace

    import torch

    from agentzero.rl import state as S
    from agentzero.rl.sac2 import Sac2Config
    from agentzero.rl.small import SmallActor, SmallSac
    from agentzero.rl.stages import Stages

    sac = SmallSac(SmallActor(), Sac2Config(), "cpu", Stages())
    n = 100
    columns = {
        "task": np.array([0] * 80 + [1] * 10 + [2] * 10, np.uint8),
        "buttons": np.zeros((n, 6), np.uint8),
        "continuous": np.zeros((n, 4), np.float32),
        "seen": np.arange(n),
        "kinds": np.full((n, S.SALMONIDS), S.KIND_NONE, np.uint8),
        "behaviours": np.zeros((n, S.SALMONIDS), np.uint8),
        "salmonid_extra": np.zeros((n, S.SALMONIDS, S.SALMONID_EXTRA), np.float16),
        "salmonids": np.zeros((n, S.SALMONIDS, S.SALMONID_DIM), np.float16),
        "attack_numbers": np.zeros((n, S.ATTACKS, S.ATTACK_DIM), np.float16),
        "attack_mask": np.zeros((n, S.ATTACKS), np.uint8),
        "attack_kinds": np.zeros((n, S.ATTACKS), np.uint8),
        "attack_states": np.zeros((n, S.ATTACKS), np.uint8),
    }
    columns["kinds"][99, 0], columns["behaviours"][99, 0] = 12, 8
    columns["salmonid_extra"][99, 0, 7] = 0.02
    sac.clone_replay = SimpleNamespace(columns=columns, size=n)
    sac.task_names = ["opening", "patrol", "leave"]
    chances = sac._clone_chances(np.arange(n))
    assert chances[85] > chances[0]  # the rare over the common
    assert chances[95] > chances[85]  # keeping alive over the rare
    assert chances[99] > chances[95]  # in the ring over the rest
    assert np.isclose(chances.sum(), 1.0)
    assert torch.is_tensor(torch.tensor(1.0))


def test_cloning_a_person_draws_what_only_they_have_more(tmp_path):
    from agentzero.rl import reward as Wd
    from agentzero.rl import state as S
    from agentzero.rl.replay2 import Mixed, Replay2
    from agentzero.rl.sac2 import Sac2Config
    from agentzero.rl.small import SmallActor, SmallSac
    from agentzero.rl.stages import Stages

    def fill(path, delivered_at=None):
        r = Replay2(path, 300, 512, (33, 64), context=1)
        t = S.empty()
        for i in range(200):
            parts = np.zeros(len(Wd.GROUP_NAMES), np.float32)
            if i == delivered_at:
                parts[Wd.GROUP_NAMES.index("job")] = 1.0
            r.add({"players": t.players, "motions": t.motions, "kinds": t.kinds, "reward": 0.0, "terminal": False,
                   "parts": parts, "seen": i, "last": False, "continuous": np.array((0.5, 0, 0.2, 0), np.float32),
                   "buttons": np.zeros(6)})  # fmt: skip
        return r

    person = fill(tmp_path / "person", delivered_at=100)
    config = Sac2Config(critic_batch=8, actor_batch=4, actor_after=0, actor_every=1)
    sac = SmallSac(SmallActor(), config, "cpu", Stages())
    sac.person_replay, sac.person_start, sac.person_floor, sac.clone_decay = person, 2.0, 1.0, 100.0
    places, chances = sac._person_chances()
    assert np.isclose(chances.sum(), 1.0)
    assert np.isclose(chances[list(places).index(95)], 5 * chances[list(places).index(50)])
    out = sac.update(Mixed(fill(tmp_path / "run"), [(person, 0.25)]), None, np.random.default_rng(0))
    assert out["person_weight"] == 2.0 and out["person_clone_stick"] > 0
    sac.actor_steps += 10_000
    assert sac.person_weight() == 1.0


def test_table_14_escaping_pays_once_and_only_after_being_in_it():
    from agentzero.rl import reward as Wd

    def attack(state, x=0.0, activation=1):
        return R.Attack(
            Wd.ATTACK_BOMB,
            state,
            0,
            0.0,
            np.array((x, 0.0, 0.0), np.float32),
            np.full(3, np.nan),
            np.full(3, np.nan),
            0.0,
            0,
            activation,
        )

    def at(f, x, attacks, **k):
        r = row(f=f, **k)
        r.players[0].position = np.array((x, 0.0, 0.0), np.float32)
        r.attacks = attacks
        return r

    e = Wd.Escapes()
    assert e.update(at(100, 5.0, [attack(1)]), at(104, 5.0, [attack(1)])) == 0.0  # in it
    assert e.update(at(104, 5.0, [attack(1)]), at(160, 12.0, [attack(1)])) == 0.0  # out, not yet down
    assert e.update(at(160, 12.0, [attack(1)]), at(170, 12.0, [])) == 3.0  # down, and out
    assert e.update(at(170, 12.0, []), at(180, 12.0, [])) == 0.0  # once
    assert e.paid == {"bomb": 1}

    e = Wd.Escapes()  # into the water: nothing
    e.update(at(100, 5.0, [attack(1)]), at(104, 5.0, [attack(1)]))
    assert e.update(at(104, 12.0, [attack(1)]), at(110, 12.0, [attack(Wd.BOMB_FALL_WATER)])) == 0.0

    e = Wd.Escapes()  # never in it: nothing
    e.update(at(100, 20.0, [attack(1)]), at(104, 20.0, [attack(1)]))
    assert e.update(at(104, 20.0, [attack(1)]), at(110, 20.0, [])) == 0.0

    e = Wd.Escapes()  # still in it when it comes down: nothing
    e.update(at(100, 5.0, [attack(1)]), at(104, 5.0, [attack(1)]))
    assert e.update(at(104, 5.0, [attack(1)]), at(110, 5.0, [])) == 0.0

    e = Wd.Escapes()  # out, but hurt in that step: nothing
    e.update(at(100, 5.0, [attack(1)]), at(104, 5.0, [attack(1)]))
    assert e.update(at(104, 12.0, [attack(1)], hp=1000), at(110, 12.0, [], hp=500)) == 0.0

    e = Wd.Escapes()  # in it too long ago: nothing
    e.update(at(100, 5.0, [attack(1)]), at(104, 5.0, [attack(1)]))
    e.update(at(104, 12.0, [attack(1)]), at(400, 12.0, [attack(1)]))
    assert e.update(at(400, 12.0, [attack(1)]), at(410, 12.0, [])) == 0.0
    assert Wd.group_of("danger_escaped") == Wd.GROUP_NAMES.index("danger")

    def missile(index, state=1):
        return R.Attack(
            Wd.ATTACK_MISSILE,
            state,
            index,
            0.0,
            np.zeros(3, np.float32),
            np.full(3, np.nan),
            np.zeros(3, np.float32),
            0.0,
            0,
            1,
        )

    e = Wd.Escapes()  # a volley pays once
    two = [missile(0), missile(1)]
    e.update(at(100, 1.0, two), at(104, 1.0, two))
    assert e.update(at(104, 5.0, two), at(110, 5.0, two[1:])) == 3.0
    assert e.update(at(110, 5.0, two[1:]), at(116, 5.0, [])) == 0.0


def test_a_job_s_first_positions_have_a_window_filled_with_its_first():
    import tempfile
    from pathlib import Path

    import torch

    from agentzero.rl.driver2 import filled_window
    from agentzero.rl.replay2 import Replay2

    with tempfile.TemporaryDirectory() as path:
        r = Replay2(Path(path), 200, 4, (33, 64), context=1)
        for job, length in ((1, 100), (2, 50)):
            for i in range(length):
                r.add({"token": np.full(4, job * 1000 + i, np.float32), "seen": i, "last": i == length - 1})
        w = r.windows(np.array([110, 99]), "cpu").numpy()[:, :, 0]
        assert (w[0, :70] == 2000).all() and w[0, -1] == 2010 and w[0, -2] == 2009  # not the job before
        assert w[1, 0] == 1020 and w[1, -1] == 1099
        assert r._good(np.array([100]), 1)[0]
    tokens = [torch.full((1, 512), float(i)) for i in range(3)]
    live = filled_window(tokens, 80)
    assert live.shape == (1, 80, 512) and (live[0, :78] == 0).all() and live[0, 78, 0] == 1 and live[0, 79, 0] == 2


def test_the_zones_token_is_nothing_until_the_state_gates_open():
    import torch

    from agentzero.rl import reward as Wd
    from agentzero.rl import state as S
    from agentzero.rl.driver2 import tensors
    from agentzero.rl.policy2 import StatePolicy, zone_numbers

    policy = StatePolicy(_checkpoint(), "cpu")
    windows, newest = torch.randn(1, 80, 512), torch.randn(1, 32, 512)
    t = S.empty()
    t.player_mask[0] = 1
    plain = tensors(t, "cpu")
    t = S.empty()
    t.player_mask[0] = 1
    t.attack_mask[0], t.attack_kinds[0], t.attack_states[0] = 1, Wd.ATTACK_BOMB, Wd.BOMB_THROWN[0] + 1
    t.attacks[0, 0] = 2.0 / 50.0
    bomb = tensors(t, "cpu")
    assert zone_numbers(bomb)[0, 3, 0] > 0 and zone_numbers(plain)[0, 3, 0] == 0
    with torch.no_grad():
        a = policy.read(windows, newest, plain, torch.tensor([0]))
        b = policy.read(windows, newest, bomb, torch.tensor([0]))
        assert torch.equal(a["direct"], b["direct"])  # step 0 is the pretrained model
        policy.state_gates.fill_(0.5)
        nn_last = policy.tokens.zones[-1]
        torch.nn.init.normal_(nn_last.weight, std=0.1)
        c = policy.read(windows, newest, plain, torch.tensor([0]))
        d = policy.read(windows, newest, bomb, torch.tensor([0]))
    assert not torch.allclose(c["direct"], d["direct"])


def test_a_press_or_a_turn_starting_counts_ahead_of_it():
    from types import SimpleNamespace

    from agentzero.rl.small import START_LEAD, starts_ahead

    buttons = np.zeros((12, 6), np.uint8)
    buttons[5:8, 0] = 1
    continuous = np.zeros((12, 4), np.float32)
    continuous[10:, 2] = 0.5
    r = SimpleNamespace(size=12, columns={"buttons": buttons, "continuous": continuous, "seen": np.arange(12)})
    out = starts_ahead(r)
    assert np.flatnonzero(out).tolist() == [5 - START_LEAD, 4, 5, 8, 9, 10]


def test_the_large_model_s_noise_is_small_and_y_rare():
    from agentzero.rl import big as B
    from agentzero.rl import train2 as T2
    from agentzero.rl.driver2 import BUTTONS

    loop = object.__new__(B.LoopBig)
    loop.world = None
    rest = T2.T.STICK_REST[0]
    plain = np.array((rest[0], rest[1], 0.0, 0.0), np.float32)
    pressed = np.zeros(len(BUTTONS), bool)
    calm = np.full(len(BUTTONS), 0.5)
    action, coord, out = loop.act("train", plain, pressed, np.array((0.0, 0.0, 1.0, -1.0)), calm)
    assert not out.any() and abs(coord[0]) < 1e-3
    assert np.isclose(np.arctanh(coord[2]) * 100, B.CAMERA_NOISE_DPS, atol=1.0)
    u = np.full(len(BUTTONS), 0.995)
    _, _, out = loop.act("train", plain, pressed, np.zeros(4), u)
    assert out[BUTTONS.index("zr")] and not out[BUTTONS.index("y")]
    _, coord, _ = loop.act("eval", plain, pressed, np.array((1.0, 1.0, 1.0, 1.0)), u)
    assert np.abs(coord).max() < 1e-3


def test_until_the_run_has_positions_a_batch_is_the_teacher_s():
    import tempfile
    from pathlib import Path

    from agentzero.rl.replay2 import Mixed, Replay2, READY

    def filled(path, n):
        r = Replay2(Path(path), 1000, 4, (33, 64), context=1)
        for i in range(n):
            r.add({"token": np.zeros(4, np.float32), "seen": i, "last": i == n - 1})
        return r

    with tempfile.TemporaryDirectory() as a, tempfile.TemporaryDirectory() as b, tempfile.TemporaryDirectory() as c:
        run, person, teacher = filled(a, 0), filled(b, 400), filled(c, 500)
        mixed = Mixed(run, [(person, 0.25), (teacher, 0.35)])
        mixed.growing = [teacher]
        assert mixed.size == 500
        rng = np.random.default_rng(0)
        at = mixed.choose(100, rng, 5)
        assert at[0] is None and len(at[1]) == 25 and len(at[2]) == 75
        assert mixed.windows(at, "cpu").shape[0] == 100
        for i in range(READY + 50):
            run.add({"token": np.zeros(4, np.float32), "seen": i, "last": False})
        at = mixed.choose(100, rng, 5)
        assert len(at[0]) == 40 and len(at[2]) == 35


def test_the_large_run_spreads_its_jobs_over_seeds():
    from types import SimpleNamespace

    from agentzero.rl import big as B

    loop = object.__new__(B.LoopBig)
    loop.rng = np.random.default_rng(0)
    loop.sweep_seeds = [[i, 0, 0, 0] for i in range(13)]
    loop.args = SimpleNamespace(one_seed=None, person_seed_share=0.15, sweep_seed_share=0.35, weapon=20040)
    picks = [loop.next_choice("train") for _ in range(2000)]
    names = [c.tag for c in picks]
    assert abs(names.count("person") / 2000 - 0.15) < 0.03 and abs(names.count("sweep") / 2000 - 0.35) < 0.04
    assert all(c.seed == [12, 0, 0, 0] for c, n in zip(picks, names) if n == "person")
    assert all(c.seed[0] < 12 for c, n in zip(picks, names) if n == "sweep")
    assert names.count("high") > 800


def test_the_game_image_is_named_by_a_variable(tmp_path):
    from agentzero.rl import console as C

    env = tmp_path / "env"
    env.write_text("export AGENTZERO_GAME='/games/a game.img'\n")
    assert C.game({}, env) == "/games/a game.img"
    assert C.game({"AGENTZERO_GAME": " /games/b.img "}, env) == "/games/b.img"
    with pytest.raises(RuntimeError, match="AGENTZERO_GAME"):
        C.game({}, tmp_path / "none")


def test_the_accelerometer_tilts_with_the_gyro():
    from agentzero.rl.console import Action, Tilt

    tilt = Tilt()
    assert tilt.read(60.0, 100) == (0, 0, 4096)  # flat, and turning from now on
    x, _, z = tilt.read(0.0, 130)  # told 30 degrees down in half a second
    # tilted as far as the camera has to be to rest where that brought it
    assert np.degrees(np.arctan2(-x, z)) == pytest.approx(30 * 1.86 / 2.43, abs=0.05)
    assert tilt.read(-400.0, 160) == (x, 0, z)  # held there
    x, _, z = tilt.read(0.0, 220)  # no farther than the camera goes, the other way
    assert np.degrees(np.arctan2(x, z)) == pytest.approx(45 / 2.43, abs=0.05)
    line = json.loads(Action(gyro=(21, -28, 4), accel=(x, 0, z)).line())
    assert line["accel"] == [x, 0, z]
    assert not line["mix"]  # mixed with a controller lying flat, that one's would count
    assert json.loads(Action(gyro=(21, -28, 4)).line())["mix"]


def test_a_tilted_controller_turns_about_the_upright():
    """Held at a tilt, what the gyro says of a turn and what the accelerometer reads are one
    controller's: the upright, carried along by the gyro, stays where the accelerometer has
    it."""
    from agentzero.rl.console import Tilt

    tilt = Tilt()
    tilt.read(-60.0, 0)
    up = np.array(tilt.read(0.0, 20)) / Tilt.G
    assert np.degrees(np.arcsin(up[0])) == pytest.approx(20 * 1.86 / 2.43, abs=0.05)
    for f in range(21, 81):
        read = np.array(tilt.read(0.0, f)) / Tilt.G
        assert np.allclose(up, read, atol=0.01)
        roll, yaw = tilt.upright(200.0)
        for _ in range(10):
            up = up - np.cross(np.radians([roll, 0.0, yaw]), up) / 600
    assert np.hypot(roll, yaw) == pytest.approx(200.0)


def test_a_coach_takes_the_controller_in_turn():
    from agentzero.rl.console import Action
    from agentzero.rl.train import Relay

    class Teacher:
        rows = 0

        def new_job(self):
            self.rows = 0

        def act(self, row):
            self.rows += 1
            return Action(buttons=["zr"], left_stick=(2100, 3000))

    teacher = Teacher()
    relay = Relay(teacher, np.random.default_rng(0), (2.0, 2.0), (1.0, 1.0))
    rows = [SimpleNamespace(f=f) for f in range(1000, 1000 + 6 * 60)]
    actions = [relay.look(row) for row in rows]
    assert teacher.rows == len(rows)  # it sees every row, whoever plays
    held = [a is not None for a in actions]
    assert held == ([False] * 120 + [True] * 60) * 2
    assert actions[120].buttons == ["zr"] and actions[120].left_stick == (2100, 3000)
    assert relay.taken == 2 and 116 <= relay.presents <= 120


def test_the_jobs_take_the_weapons_in_turn(tmp_path):
    from agentzero.rl.train import Loop

    loop = Loop.__new__(Loop)
    loop.out, loop.jobs, loop.rng = tmp_path, 4, np.random.default_rng(0)
    loop.args = SimpleNamespace(weapon=20040, weapons=None, known_share=0.0)
    assert loop.next_choice("eval").weapon == 20040
    loop.args.weapons = [20010, 25010, 23000]
    (tmp_path / "seeds-next.json").write_text("[[1, 2, 3, 4]]")
    choices = [loop.next_choice("prior")]
    loop.jobs += 1
    choices.append(loop.next_choice("prior", fixed=True))
    assert [c.weapon for c in choices] == [25010, 23000]
    assert choices[0].seed == [1, 2, 3, 4]


def test_the_driver_keeps_the_tokens_and_not_the_map():
    import torch

    from agentzero.policy.around import RAYS
    from agentzero.rl.prior import Driver
    from agentzero.rl.vision import tokens_of

    driver = Driver.__new__(Driver)
    tokens = torch.arange(33 * 512.0)[None]
    with_map = torch.cat([tokens, torch.full((1, RAYS), -1.0)], 1)
    for output in (tokens, with_map):
        driver._keep_tokens(None, None, output)
        assert torch.equal(driver.raw, tokens.view(33, 512))
        assert torch.equal(tokens_of(output), tokens)
    driver._keep_tokens(None, None, torch.zeros(1, 33 * 256))
    assert driver.raw is None
