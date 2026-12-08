"""The reward: table v2 (agreed with the user on 11-03), a pure function
of two successive rows of ``state.bin`` and the action held between them.

The user's intent, which every number here serves: each mistake costs something
soon and small wins pay, since the eggs at a wave's end are too long a feedback
loop. Sooner is better through discounting and the by-distance terms; there is no
flat penalty per second, which would favour dying early. A kill comes from the
game's defeat counters (a step is a kill, never a despawn), a hit from a
Salmonid's HP falling. Magnitudes are in golden eggs.
"""

from collections import deque
from dataclasses import dataclass

import numpy as np

from agentzero.rl.rows import UNKNOWN_I16, Entity, Row

DEAD_MOTIONS = frozenset({0x103, 0x104})
"""``Dead`` and ``WaterDrown``: either ends a solo job."""

FRAMES_PER_S = 60.0
"""The game's own second: its logic follows the frames, however fast they come."""


TABLE_VERSION = 14
"""In every episode's row, so that a curve reads across a change of the table:
1 the first draft (paint per 2000 pixels), 2 paint per 10000 pixels (11-04, 03:00),
3 with ``evade`` and ``volley_survived`` (11-04, the 3 s warning to be taught), 4 the
basket of the wave's tide (11-04: at low tide it is elsewhere), 5 a boss's hits and
kill worth clearly more (11-04, the user: killing a boss comes first, since no egg
exists until one dies), 6 aim, hits and every kill times 3 (11-04, the design of a
policy trained on ev13's own weights), 7 stages over a decomposed critic, 8 the owner's
beginner's rule, with ``alive`` (11-04), 9 refilling at low ink pays and empty ZR costs, in
the ``paint`` group (11-04), 10 ``danger``: leaving what is about to hit pays and entering costs,
and the bosses' weak points (11-04), 11 the Steel Eel a danger and no target, kills the same near or far,
a Scrapper's rear, and ``view``: level and looking at things (11-04), 12 ``ink_wasted``, since firing into
the water and refilling earned more than painting (11-04), 13 one account for ink: ``ink_used`` costs what
``ink_refill`` pays back, shot or bomb, so that a closed cycle sums to 0 (11-04), 14 ``danger_escaped``: a big
payment for being out when a lethal attack comes down, having been in it (11-05). The current table is :class:`Table`."""


@dataclass(frozen=True)
class Table:
    """The one table of constants."""

    # Goal
    egg_delivered: float = 1.0
    egg_picked_up: float = 0.3
    # A held egg that goes without a delivery gives its pickup back, or throwing
    # one and picking it up again would pay for ever
    egg_lost: float = -0.3
    death: float = -3.3
    # Kills
    # A boss's hit pays 4 times a lesser Salmonid's by the HP it takes, and its kill 3
    # eggs: a Flyfish's 9600 HP pay about 2 and its kill 3, near a death's cost, so
    # that going for one outweighs what it risks
    boss_kill: float = 9.0
    boss_hit_per_hp: float = 0.6 / 1000
    cohock_kill: float = 0.9
    chum_kill: float = 0.3
    smallfry_kill: float = 0.15
    close_kill_factor: float = 1.0
    close_units: float = 10.0
    hit_per_hp: float = 0.15 / 1000  # raw HP; a Chum has 1000
    # Health, per raw HP (tenths): -0.01 per HP of the 100 a player has
    damage_per_hp: float = -0.001
    # Ink
    ink_spent_per_tank: float = -0.1
    ink_low_threat_per_s: float = -0.2
    ink_low: float = 0.1
    ink_refill_per_tank: float = 0.05
    # Table 14: out of a lethal attack's zone as it comes down, having been in it lately (:class:`Escapes`)
    danger_escaped: float = 3.0
    escape_within_frames: int = 180
    # Table 12: ink that within about a second neither painted nor hit (:class:`InkLedger`)
    ink_wasted_per_tank: float = -0.6
    ink_tank_px: float = 20000.0  # a tank's shots on fresh ground; the p90 of what a job's tank paints
    ink_tank_hp: float = 39000.0  # a shot's 360 raw HP at 0.92% of a tank, both in the rows
    ink_landing_frames: int = 48  # first paint after a first shot: p90 48 frames; wrongly charges 10.8% of what lands
    ink_shot_most: float = 0.1  # a drop above this at once is a bomb (0.7), which is not a shot
    # Table 11: a Scrapper from behind, while on it
    scrapper_rear_per_s: float = 1.0
    scrapper_rear_units: float = 20.0
    scrapper_rear_angle: float = 120.0  # degrees between its forward and the way to the player
    scrapper_rear_reticle: float = 10.0
    # Table 11: the view, level and with things in it
    level_per_radian: float = 0.5
    level_from: float = 20.0  # degrees off the horizon that cost nothing
    level_rent_per_s: float = -0.1
    level_rent_from: float = 30.0
    level_target_within: float = 15.0  # degrees: looking at a target is free
    seek: float = 0.1
    seek_units: float = 30.0
    seek_most: int = 4
    # Table 10: the big rewards, on top of the HP and the kills'
    flyfish_launcher: float = 3.0
    maws_bombed: float = 3.0
    flipper_down: float = 3.0
    threw_within_frames: int = 120  # a bomb in Maws' mouth was thrown about this lately
    danger_rent_per_s: float = -0.2
    danger_deep: float = 0.5  # depth from which standing inside is not free
    # Table 9: refilling pays when it is needed, while the ink before the step is under this
    ink_refill_low: float = 0.4
    ink_refill_low_per_tank: float = 1.0
    ink_full: float = 0.999
    paint_per_area: float = 0.1
    # 47 of the game's points: at 2000 pixels a job of standing still and firing
    # paid +3, nearly its death's cost, and left an empty tank when the Chums came
    paint_area_pixels: float = 10000.0
    # Speed: by the distance closed, each step's closing capped (a knockback, a
    # spawn) at this many units
    to_basket_per_unit: float = 0.02
    to_egg_per_unit: float = 0.02
    to_threat_per_unit: float = 0.005
    threat_range: float = 20.0
    closing_cap: float = 2.0
    # Mistakes
    enemy_ink_per_s: float = -0.2
    wall_push_per_s: float = -0.05
    wall_stick: float = 0.5  # how far the stick must be pushed
    wall_units_per_frame: float = 0.01  # how little it must move for that
    zr_no_ink_per_s: float = -0.3
    no_ink: float = 0.02
    full_charge_per_s: float = -0.1
    full_charge_frames: int = 80  # 87 is the most seen on the Heavy Splatling
    # The Flyfish's volley: a lock warns about 3 s ahead of the missiles, and no one
    # has yet used it. Moving while locked pays by the distance, and a volley lived
    # through pays when it is over (Volley)
    evade_per_unit: float = 0.02
    volley_survived: float = 0.5
    # Table 8: living keeps paying, from the hand-over until death, before GO too
    alive_per_s: float = 0.1
    volley_over_frames: int = 90  # no lock for this long
    # The small potential the brief allows: the reticle brought onto the nearest
    # threat, by the angle closed
    aim_per_radian: float = 0.3
    aim_range: float = 40.0
    aim_cap: float = 0.5  # radians a step


TABLE = Table()

EVENTS = (
    "egg_delivered",
    "egg_picked_up",
    "egg_lost",
    "death",
    "boss_kill",
    "cohock_kill",
    "chum_kill",
    "smallfry_kill",
    "hit",
    "boss_hit",
    "damage",
    "ink_spent",
    "ink_low_threat",
    "ink_refill",
    "paint",
    "to_basket",
    "to_egg",
    "to_threat",
    "enemy_ink",
    "wall_push",
    "zr_no_ink",
    "full_charge",
    "aim",
    "evade",
    "volley_survived",
    "alive",
    "ink_used",
    "ink_wasted",
    "flyfish_launcher",
    "maws_bombed",
    "flipper_down",
    "scrapper_rear",
    "view_level",
    "view_rent",
    "view_seek",
    "danger_escaped",
    "danger_eel",
    "danger_flipper",
    "danger_maws",
    "danger_missile",
    "danger_bomb",
    "danger_bite",
    "danger_rent",
)
"""Every event of the table, the names logged per episode."""

GROUP_NAMES = ("aim", "shoot", "alive", "paint", "job", "evade", "hurt", "death", "costs", "danger", "view")
"""A decomposed critic's reward groups. Table 8 weighs them by stage (:mod:`agentzero.rl.stages`):
what is earned counts in full from the start, costs are off or light, and living keeps paying."""
_GROUP_OF = {
    "aim": "aim",
    "hit": "shoot",
    "chum_kill": "shoot",
    "cohock_kill": "shoot",
    "smallfry_kill": "shoot",
    "boss_hit": "shoot",
    "boss_kill": "shoot",
    "flyfish_launcher": "shoot",
    "maws_bombed": "shoot",
    "flipper_down": "shoot",
    "scrapper_rear": "shoot",
    "view_level": "view",
    "view_rent": "view",
    "view_seek": "view",
    "alive": "alive",
    "paint": "paint",
    "ink_refill": "paint",
    "ink_used": "paint",
    "ink_wasted": "paint",
    "zr_no_ink": "paint",  # empty ZR is a mistake, not a cost of shooting
    "egg_delivered": "job",
    "egg_picked_up": "job",
    "egg_lost": "job",
    "to_basket": "job",
    "to_egg": "job",
    "evade": "evade",
    "volley_survived": "evade",
    "damage": "hurt",
    "enemy_ink": "hurt",
    "death": "death",
}


def group_of(event: str) -> int:
    """An event's group; ``danger_`` events are danger's, and any other not named above a cost."""
    return GROUP_NAMES.index("danger" if event.startswith("danger_") else _GROUP_OF.get(event, "costs"))


def parts_of(events: dict[str, float]) -> np.ndarray:
    """Events' values by group."""
    out = np.zeros(len(GROUP_NAMES), np.float32)
    for name, value in events.items():
        out[group_of(name)] += value
    return out


KIND_CHUM, KIND_COHOCK, KIND_SMALLFRY = 0, 1, 2
KIND_STEELHEAD, KIND_FLYFISH, KIND_SCRAPPER, KIND_EEL, KIND_MAWS, KIND_FLIPPER = 4, 5, 6, 7, 9, 12
"""``SakelienBomber``, ``SakelienCupTwins``, ``SakelienShield``, ``SakelienSnake``, ``Sakediver``, ``SakeDolphin``."""
MAWS_ABOUT_TO_BITE = (5, 6)
"""Its ``PreAttack``, ``Attack``, by its names' order in ``SALMONID_STATES``."""
MAWS_HURT = (1, 7)
"""Its ``Die``, ``Damaged``."""
FLIPPER_LUNGING = (6, 7, 8)
"""Its ``DiveSt``, ``Dive``, ``Attack``."""
FLIPPER_DOWN = 9
ATTACK_MISSILE, ATTACK_BOMB, ATTACK_EEL = 3, 5, 11
"""Kinds of :class:`Attack`: a Flyfish's missile, a Steelhead's bomb, a Steel Eel's body point."""
BOMB_THROWN = (1, 2)
BOMB_FALL_WATER = 4
"""A bomb's ``Throwed``, ``Landed``."""


@dataclass(frozen=True)
class Zone:
    """What is about to hit: ``penalty`` for full depth, ``depth = 1 - distance / radius`` on the
    ground plane, with ``cap`` on the sum over zones of its kind; ``lethal`` ones charge rent."""

    radius: float
    penalty: float
    cap: float = 1.0
    lethal: bool = False


ZONES = {
    # Codex: its boxes 2 x 3.5 x 2, so 2.25 with the player; its hits in the rows reached 2.64
    "eel": Zone(3.0, 1.0, lethal=True),
    "flipper": Zone(6.0, 1.0, lethal=True),  # HoopRadius 6.0, its Attack cylinder 5.6 (actor pack)
    "maws": Zone(3.0, 1.0, lethal=True),  # KnockBack capsule 2.5 (actor pack) and the player's 0.5
    "missile": Zone(3.0, 0.5, lethal=True),  # measured: big hits p99 2.8 from the landing point
    "bomb": Zone(10.0, 1.0, lethal=True),  # DistanceDamage's last, 300 at 10 (bomb's pack)
    "bite": Zone(3.0, 0.3),  # measured: bites' median 1.5 from the nearest lesser Salmonid
}
"""Big Shot's are left out: no hit by one in the rows to measure, and its wave grows to 25 units from
where it landed, so that distance from the centre says little."""


def _depths(row: Row) -> dict[str, dict]:
    """Each kind of zone's present ones: an id, as far as it follows one, to the player's depth."""
    p = row.player
    out: dict[str, dict] = {name: {} for name in ZONES}
    if p is None:
        return out

    def depth(name: str, x: float, z: float) -> float:
        distance = float(np.hypot(x - p.position[0], z - p.position[2]))
        return max(0.0, 1.0 - distance / ZONES[name].radius)

    for s in row.salmonids or ():
        if not any(h > 0 for h in s.hp):
            continue
        key = (s.record, s.activation)
        if s.kind in (KIND_CHUM, KIND_COHOCK, KIND_SMALLFRY):
            out["bite"][key] = depth("bite", s.position[0], s.position[2])
        elif s.kind == KIND_MAWS and s.behaviour in MAWS_ABOUT_TO_BITE:
            out["maws"][key] = depth("maws", s.position[0], s.position[2])
        elif (
            s.kind == KIND_FLIPPER and s.behaviour in FLIPPER_LUNGING and s.aim is not None and np.isfinite(s.aim).all()
        ):
            out["flipper"][key] = depth("flipper", s.aim[0], s.aim[2])
    eels = [s.position for s in row.salmonids or () if s.kind == KIND_EEL and any(h > 0 for h in s.hp)]
    if eels:
        # Its pool's points read zero while it has no use for them
        body = [a.position for a in row.attacks or () if a.kind == ATTACK_EEL and np.any(a.position)]
        out["eel"]["eel"] = max(depth("eel", q[0], q[2]) for q in eels + body)
    for a in row.attacks or ():
        key = (a.kind, a.index, a.activation)
        if a.kind == ATTACK_MISSILE and np.isfinite(a.b).all():
            out["missile"][key] = depth("missile", a.b[0], a.b[2])
        elif a.kind == ATTACK_BOMB and a.state in BOMB_THROWN:
            out["bomb"][key] = depth("bomb", a.position[0], a.position[2])
    return out


def _danger(before: Row, after: Row, dt: float, table: "Table") -> dict[str, float]:
    """Leaving pays and entering costs, equally: of each zone in both rows, the change of its
    depth. Appearing or vanishing pays nothing, so that it cannot be farmed."""
    out: dict[str, float] = {}
    a, b = _depths(before), _depths(after)
    deep = False
    for name, zone in ZONES.items():
        both = a[name].keys() & b[name].keys()
        then = min(zone.cap, zone.penalty * sum(a[name][k] for k in both))
        now = min(zone.cap, zone.penalty * sum(b[name][k] for k in both))
        if then != now:
            out[f"danger_{name}"] = then - now
        deep = deep or (zone.lethal and any(v >= table.danger_deep for v in b[name].values()))
    if deep:
        out["danger_rent"] = table.danger_rent_per_s * dt
    return out


def _behind(s: Entity, p, table: "Table") -> bool:
    """Whether the player is behind a Salmonid that has a forward, on the ground plane."""
    if s.forward is None or not np.isfinite(s.forward).all():
        return False
    way = (p.position - s.position)[[0, 2]]
    ahead = s.forward[[0, 2]]
    size = np.linalg.norm(way) * np.linalg.norm(ahead)
    if size == 0:
        return False
    return float(np.degrees(np.arccos(np.clip(np.dot(way, ahead) / size, -1.0, 1.0)))) > table.scrapper_rear_angle


def _aimable(s: Entity, p, table: "Table") -> bool:
    """No aim pays for a Steel Eel, until its driver is located, nor for a Scrapper's front."""
    if s.kind == KIND_EEL:
        return False
    return s.kind != KIND_SCRAPPER or _behind(s, p, table)


def _scrapper_rear(after: Row, dt: float, table: "Table") -> dict[str, float]:
    p = after.player
    if p is None or not after.camera_ok:
        return {}
    for s in after.salmonids or ():
        if s.kind != KIND_SCRAPPER or not any(h > 0 for h in s.hp):
            continue
        if _distance(s.position, p.position) > table.scrapper_rear_units or not _behind(s, p, table):
            continue
        if np.degrees(reticle_angle(after, s.position)) <= table.scrapper_rear_reticle:
            return {"scrapper_rear": table.scrapper_rear_per_s * dt}
    return {}


def _pitch(row: Row) -> float:
    """Degrees of the camera off the horizon."""
    return abs(float(np.degrees(np.arcsin(np.clip(-row.rotation[2][1], -1.0, 1.0)))))


def on_screen(row: Row, s: Entity) -> bool:
    v = row.rotation @ (s.position - row.camera_position)
    tan, aspect = row.tan_half_fov, row.aspect
    return bool(v[2] < 0 and abs(v[1] / -v[2]) <= tan and abs(v[0] / -v[2]) <= tan * aspect)


def _seen(row: Row, table: "Table") -> dict:
    """The live Salmonids in reach, an id to whether it is on screen."""
    p = row.player
    return {
        (s.record, s.activation): on_screen(row, s)
        for s in row.salmonids or ()
        if any(h > 0 for h in s.hp) and _distance(s.position, p.position) <= table.seek_units
    }


def _view(before: Row, after: Row, dt: float, table: "Table") -> dict[str, float]:
    """Level and with things in it: closing on the level pays what opening costs, as a Salmonid coming
    on screen pays what turning it out of view costs; one that dies or goes pays nothing either way."""
    if not before.camera_ok or not after.camera_ok:
        return {}
    out: dict[str, float] = {}
    then, now = _pitch(before), _pitch(after)
    closed = max(0.0, then - table.level_from) - max(0.0, now - table.level_from)
    if closed:
        out["view_level"] = table.level_per_radian * float(np.radians(closed))
    if now > table.level_rent_from and not any(
        any(h > 0 for h in s.hp) and np.degrees(reticle_angle(after, s.position)) <= table.level_target_within
        for s in after.salmonids or ()
    ):
        out["view_rent"] = table.level_rent_per_s * dt
    a, b = _seen(before, table), _seen(after, table)
    both = a.keys() & b.keys()
    change = min(table.seek_most, sum(b[k] for k in both)) - min(table.seek_most, sum(a[k] for k in both))
    if change:
        out["view_seek"] = table.seek * change
    return out


def _weak_points(before: Row, after: Row, threw: bool, table: "Table") -> dict[str, float]:
    """The bosses' weak points: by state and HP, on top of what the hits and the kill pay."""
    out: dict[str, float] = {}
    was = {(s.record, s.activation): s for s in before.salmonids or ()}
    for s in after.salmonids or ():
        o = was.get((s.record, s.activation))
        if o is None or o.kind != s.kind:
            continue
        if s.kind == KIND_FLYFISH:
            # Its HP is the body's, then each launcher's
            falls = sum(old > 0 and new == 0 for old, new in zip(o.hp[1:], s.hp[1:]))
            if falls:
                out["flyfish_launcher"] = out.get("flyfish_launcher", 0.0) + table.flyfish_launcher * falls
        elif s.kind == KIND_MAWS:
            # A bomb eaten: the rows do not say so, but a shot never brought this on in them, so a
            # throw just before, with its mouth open, then hurt
            if threw and o.behaviour in MAWS_ABOUT_TO_BITE and s.behaviour in MAWS_HURT:
                out["maws_bombed"] = out.get("maws_bombed", 0.0) + table.maws_bombed
        elif s.kind == KIND_FLIPPER and s.behaviour == FLIPPER_DOWN and o.behaviour != FLIPPER_DOWN:
            out["flipper_down"] = out.get("flipper_down", 0.0) + table.flipper_down
    return out


"""``SakelienStandard``, ``SakelienLarge``, ``SakelienSmall`` in the game's order."""


def is_boss(kind: int) -> bool:
    """A Salmonid other than the three lesser kinds."""
    return kind not in (KIND_CHUM, KIND_COHOCK, KIND_SMALLFRY)


def is_dead(row: Row) -> bool:
    p = row.player
    return p is not None and p.motion in DEAD_MOTIONS


def threats(row: Row) -> list[Entity]:
    """Salmonids that count: a spawn that has finished (HP read and above 0)."""
    return [s for s in row.salmonids or () if any(h > 0 for h in s.hp)]


def _distance(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.linalg.norm(a - b))


def reticle_angle(row: Row, world: np.ndarray) -> float:
    """Radians between the camera's forward (the reticle) and a world point."""
    view = row.rotation @ (world - row.camera_position)
    return float(np.arctan2(np.hypot(view[0], view[1]), -view[2]))


def _nearest(items: list[Entity], point: np.ndarray) -> Entity | None:
    return min(items, key=lambda e: _distance(e.position, point), default=None)


def _held(row: Row) -> int:
    held = row.egg_counts[0][0]
    return 0 if held == UNKNOWN_I16 else held


def _banked(row: Row) -> int:
    banked = row.egg_counts[0][2]
    return 0 if banked == UNKNOWN_I16 else banked


def step(
    before: Row,
    after: Row,
    zr: bool = False,
    stick: float = 0.0,
    table: Table = TABLE,
    threw: bool = False,
) -> dict[str, float]:
    """The events of one step, name to value, only those that happened.

    Args:
        before: the row the action was chosen on.
        after: the row the next decision reads.
        zr: whether ZR was held between them.
        stick: how far the left stick was pushed, 0 to 1.
    """
    out: dict[str, float] = {}
    a, b = before.player, after.player
    if a is None or b is None or not after.in_job:
        return out

    if is_dead(after):
        if not is_dead(before):
            out["death"] = table.death
        return out
    if is_dead(before):  # nothing is earned while dead, HP's reset above all
        return out

    frames = max(after.f - before.f, 1)
    dt = frames / FRAMES_PER_S
    if not is_dead(after):
        out["alive"] = table.alive_per_s * dt
        out |= _danger(before, after, dt, table)
        out |= _view(before, after, dt, table)
        out |= _scrapper_rear(after, dt, table)
    out |= _weak_points(before, after, threw, table)

    # Goal
    delivered = _banked(after) - _banked(before)
    if delivered > 0:
        out["egg_delivered"] = table.egg_delivered * delivered
    held_change = _held(after) - _held(before)
    if held_change > 0:
        out["egg_picked_up"] = table.egg_picked_up * held_change
    elif held_change < 0 and delivered <= 0:
        out["egg_lost"] = table.egg_lost * -held_change

    # Kills, by the counters; close when the one that went was near
    gone_kinds = {}
    for kind, (x, y) in enumerate(zip(a.defeats_by_kind, b.defeats_by_kind)):
        if y > x >= 0:
            gone_kinds[kind] = y - x
    if b.boss_defeats > a.boss_defeats >= 0:
        out["boss_kill"] = table.boss_kill * (b.boss_defeats - a.boss_defeats)
    still = {(s.record, s.activation) for s in after.salmonids or ()}
    for kind, name, value in (
        (KIND_COHOCK, "cohock_kill", table.cohock_kill),
        (KIND_CHUM, "chum_kill", table.chum_kill),
        (KIND_SMALLFRY, "smallfry_kill", table.smallfry_kill),
    ):
        count = gone_kinds.get(kind)
        if not count:
            continue
        went = [s for s in before.salmonids or () if s.kind == kind and (s.record, s.activation) not in still] or [
            s for s in before.salmonids or () if s.kind == kind
        ]
        near = _nearest(went, a.position)
        close = near is not None and _distance(near.position, a.position) <= table.close_units
        out[name] = value * count * (table.close_kill_factor if close else 1.0)

    # Hits: HP falling on a Salmonid that is still the same one
    known = {(s.record, s.activation): s for s in before.salmonids or ()}
    fallen = boss_fallen = 0
    for s in after.salmonids or ():
        was = known.get((s.record, s.activation))
        if was is None:
            continue
        for old, new in zip(was.hp, s.hp):
            if old > 0 and new >= 0 and new < old:
                if is_boss(s.kind):
                    boss_fallen += old - new
                else:
                    fallen += old - new
    if fallen:
        out["hit"] = table.hit_per_hp * fallen
    if boss_fallen:
        out["boss_hit"] = table.boss_hit_per_hp * boss_fallen

    # Health
    if a.hp >= 0 and b.hp >= 0 and b.hp < a.hp:
        out["damage"] = table.damage_per_hp * (a.hp - b.hp)

    # Ink
    spent = a.ink - b.ink
    now_threats = threats(after)
    nearest = _nearest(now_threats, b.position)
    nearest_d = _distance(nearest.position, b.position) if nearest else float("inf")
    if spent > 0:
        out["ink_spent"] = table.ink_spent_per_tank * spent
    if np.isfinite(a.ink) and np.isfinite(b.ink):
        change = ink_value(b.ink, table) - ink_value(a.ink, table)
        if change > 0:
            out["ink_refill"] = change
        elif change < 0:
            out["ink_used"] = change
    if b.ink < table.ink_low and nearest_d <= table.close_units:
        out["ink_low_threat"] = table.ink_low_threat_per_s * dt
    painted = b.paint - a.paint
    if 0 < painted < 2**31:
        out["paint"] = table.paint_per_area * painted / table.paint_area_pixels

    # Speed: from where it was to where it is, toward what matters now
    closing = lambda target: float(
        np.clip(
            _distance(a.position, target) - _distance(b.position, target),
            -table.closing_cap,
            table.closing_cap,
        )
    )
    if _held(after) > 0:
        closed = closing(after.basket)
        if closed:
            out["to_basket"] = table.to_basket_per_unit * closed
    else:
        egg = _nearest(list(after.eggs or ()), b.position)
        if egg is not None:
            closed = closing(egg.position)
            if closed:
                out["to_egg"] = table.to_egg_per_unit * closed
        elif nearest is not None and nearest_d > table.threat_range:
            closed = closing(nearest.position)
            if closed:
                out["to_threat"] = table.to_threat_per_unit * closed

    if 0 < a.missile_lock < 0xFF:
        moved_units = min(_distance(a.position, b.position), table.closing_cap)
        if moved_units:
            out["evade"] = table.evade_per_unit * moved_units

    # Mistakes
    if b.in_enemy_ink == 1 or b.under_feet == 2:
        out["enemy_ink"] = table.enemy_ink_per_s * dt
    moved = _distance(a.position, b.position) / frames
    if stick >= table.wall_stick and moved < table.wall_units_per_frame:
        out["wall_push"] = table.wall_push_per_s * dt
    if zr and b.ink < table.no_ink:
        out["zr_no_ink"] = table.zr_no_ink_per_s * dt
    if zr and b.splatling_held >= table.full_charge_frames:
        out["full_charge"] = table.full_charge_per_s * dt

    # Aim: the nearest threat that may be aimed at, the same one in both rows, the angle closed
    target = _nearest([t for t in now_threats if _aimable(t, b, table)], b.position)
    if (
        target is not None
        and _distance(target.position, b.position) <= table.aim_range
        and (target.record, target.activation) in known
        and before.camera_ok
        and after.camera_ok
    ):
        was = known[(target.record, target.activation)]
        closed = reticle_angle(before, was.position) - reticle_angle(after, target.position)
        closed = float(np.clip(closed, -table.aim_cap, table.aim_cap))
        if closed:
            out["aim"] = table.aim_per_radian * closed
    return out


def ink_value(ink: float, table: "Table" = None) -> float:
    """What a tank holding this much is worth: a step pays the change, so that using ink costs what
    refilling it pays back, whatever spent it, and a closed cycle sums to 0."""
    t = table or TABLE
    return t.ink_refill_low_per_tank * min(ink, t.ink_refill_low) + t.ink_refill_per_tank * max(
        ink - t.ink_refill_low, 0.0
    )


class Escapes:
    """A one-off for getting out: paid when a lethal attack comes down (a Steelhead's bomb bursts, a
    Flipper-Flopper strikes, a Maws bites, a missile lands), if the player was inside its zone within
    :attr:`Table.escape_within_frames`, is outside it now and was not hurt in that step. Once an attack, at
    the moment it goes off, so that walking in and out earns nothing more; a zone never entered pays nothing.
    A Flyfish's volley is one attack: its missiles pay once within that time, as their rent is capped."""

    def __init__(self, table: "Table" = None):
        self.table = table or TABLE
        self.inside: dict = {}  # an attack, to when the player was last in its zone
        self.places: dict = {}  # an attack, to its zone's centre
        self.paid: dict[str, int] = {}
        self.volley_paid = -(10**12)

    @staticmethod
    def _lethal(row: Row) -> dict:
        """The attacks about to come down: (kind of zone, id) to the zone's centre on the ground, and
        whether this row is the one it comes down in."""
        out = {}
        for s in row.salmonids or ():
            if not any(h > 0 for h in s.hp):
                continue
            key = (s.record, s.activation)
            if s.kind == KIND_MAWS and s.behaviour in MAWS_ABOUT_TO_BITE:
                out["maws", key] = ((s.position[0], s.position[2]), s.behaviour == MAWS_ABOUT_TO_BITE[-1])
            elif s.kind == KIND_FLIPPER and s.behaviour in FLIPPER_LUNGING and s.aim is not None:
                if np.isfinite(s.aim).all():
                    out["flipper", key] = ((s.aim[0], s.aim[2]), s.behaviour == FLIPPER_LUNGING[-1])
        for a in row.attacks or ():
            key = (a.kind, a.index, a.activation)
            if a.kind == ATTACK_MISSILE and np.isfinite(a.b).all():
                out["missile", key] = ((a.b[0], a.b[2]), False)
            elif a.kind == ATTACK_BOMB and a.state in BOMB_THROWN:
                out["bomb", key] = ((a.position[0], a.position[2]), False)
        return out

    def update(self, before: Row, after: Row) -> float:
        """The reward of this step."""
        a, b = before.player, after.player
        if a is None or b is None or not after.in_job or is_dead(after):
            self.inside.clear()
            self.places.clear()
            return 0.0
        now = self._lethal(after)
        dead_ends = [k for k in self.places if k not in now]  # gone: a bomb or a missile has come down
        for key, (place, _) in now.items():
            self.places[key] = place
        reward = 0.0
        unhurt = not (0 <= b.hp < a.hp)
        drowned = {(x.kind, x.index, x.activation) for x in after.attacks or () if x.state == BOMB_FALL_WATER}
        for key in {*dead_ends, *(k for k, (_, striking) in now.items() if striking)}:
            if key[1] in drowned:  # a bomb gone into the water never came down on anyone
                self.inside.pop(key, None)
                continue
            place = self.places[key]
            name = key[0]
            away = float(np.hypot(place[0] - b.position[0], place[1] - b.position[2]))
            lately = after.f - self.inside.get(key, -(10**12)) <= self.table.escape_within_frames
            again = name == "missile" and after.f - self.volley_paid <= self.table.escape_within_frames
            if lately and unhurt and not again and away >= ZONES[name].radius:
                if name == "missile":
                    self.volley_paid = after.f
                reward += self.table.danger_escaped
                self.paid[name] = self.paid.get(name, 0) + 1
            self.inside.pop(key, None)
        for key in dead_ends:
            self.places.pop(key, None)
        # Being in it: after the above, so that the strike's own row does not count as being in it
        for key, (place, striking) in now.items():
            if (
                not striking
                and float(np.hypot(place[0] - b.position[0], place[1] - b.position[2])) < ZONES[key[0]].radius
            ):
                self.inside[key] = after.f
        return reward


def _dealt(before: Row, after: Row) -> int:
    """Raw HP that fell on any Salmonid that is still the same one."""
    known = {(s.record, s.activation): s for s in before.salmonids or ()}
    dealt = 0
    for s in after.salmonids or ():
        was = known.get((s.record, s.activation))
        if was is not None:
            dealt += sum(old - new for old, new in zip(was.hp, s.hp) if old > 0 and 0 <= new < old)
    return dealt


class InkLedger:
    """Ink that neither painted nor hit: what is spent waits for its landing, the paint and the HP dealt
    cancel the oldest first, and what is left when its time is up is wasted. It never pays, so there
    is nothing to farm; what is in the air when the job ends is not charged."""

    def __init__(self, table: "Table" = None):
        self.table = table or TABLE
        self.pending: deque = deque()
        self.tanks = 0.0

    def update(self, before: Row, after: Row) -> float:
        """The reward of this step: the ink whose time is up, at its price."""
        t = self.table
        a, b = before.player, after.player
        if a is None or b is None or is_dead(after):
            self.pending.clear()
            return 0.0
        spent = a.ink - b.ink
        if 0 < spent < t.ink_shot_most:
            self.pending.append([after.f, float(spent)])
        painted = b.paint - a.paint
        credit = max(painted, 0) / t.ink_tank_px if painted < 2**31 else 0.0
        credit += _dealt(before, after) / t.ink_tank_hp
        while credit > 0 and self.pending:
            first = self.pending[0]
            taken = min(credit, first[1])
            first[1] -= taken
            credit -= taken
            if first[1] <= 1e-9:
                self.pending.popleft()
        wasted = 0.0
        while self.pending and after.f - self.pending[0][0] > t.ink_landing_frames:
            wasted += self.pending.popleft()[1]
        self.tanks += wasted
        return t.ink_wasted_per_tank * wasted


class Volley:
    """Follows a job's Flyfish volleys over its rows: a volley starts with a lock and
    is over when no lock has stood for ``volley_over_frames``. It keeps what
    :meth:`features` tells the policy, and :meth:`update` pays for one lived through."""

    FEATURES = 4
    WARNING_S = 3.0

    def __init__(self, table: Table = TABLE):
        self.table = table
        self.first_f: int | None = None
        self.last_f: int | None = None
        self.count = 0
        self.volleys = 0
        self.survived = 0

    def update(self, row: Row) -> float:
        """The reward of this row; a dead player is paid nothing."""
        p = row.player
        if p is None:
            return 0.0
        locks = p.missile_lock if p.missile_lock != 0xFF else 0
        self.count = locks
        if locks > 0:
            if self.first_f is None:
                self.first_f = row.f
                self.volleys += 1
            self.last_f = row.f
            return 0.0
        if self.last_f is not None and row.f - self.last_f >= self.table.volley_over_frames:
            self.first_f = self.last_f = None
            if not is_dead(row):
                self.survived += 1
                return self.table.volley_survived
        return 0.0

    def features(self, f: int) -> np.ndarray:
        """Seconds since the volley's first lock and its last one, in units of the
        warning (0 with none), the locks standing now, and whether one is on."""
        if self.first_f is None:
            return np.zeros(self.FEATURES, np.float32)
        return np.array(
            (
                (f - self.first_f) / FRAMES_PER_S / self.WARNING_S,
                (f - self.last_f) / FRAMES_PER_S / self.WARNING_S,
                self.count / 5.0,
                1.0,
            ),
            np.float32,
        )
