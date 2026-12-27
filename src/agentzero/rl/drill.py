"""The basics, played from the game's state by a few rules: face the nearest Salmonid and
fire while the reticle is near it, back off from what comes near along ground that stays dry,
run from where a missile or a bomb comes down and from ground the tide is about to cover,
dive while the tank is low, go round behind a Scrapper that is down, shoot a Steel Eel's
driver, bring a Slammin' Lid down, throw a bomb where a Maws comes up, paint a
Flipper-Flopper's ring, and with nothing near fetch the eggs, put them in the
basket and stay about it. They know of the Salmonids what one who plays can
(:class:`Sight`), and look round where they know of none.

It plays as :class:`Drill` where a coach does (``train --coach drill``), which is how the
rules are judged, and says for any moment of a filmed game what the next two seconds should
have been (:func:`ahead`), which is what they are for: labels for the states a policy gets
itself into, a function of what can be seen from there. The bot's own commands follow a
route in its mind and cannot be foreseen from the picture.
"""

import json
import math
import os
from copy import replace
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np

from agentzero.rl.terrain import STEP_UP, Terrain, camera_yaw

WAYS = 24
"""Ways of the world, 15 degrees apart, the first along z."""
_WAY = np.arange(WAYS) * 2 * np.pi / WAYS
_UNIT = np.stack([np.sin(_WAY), np.cos(_WAY)], 1)

WALK = 4.6
"""Units a second on foot."""
SWIM = 8.0
STRIDE = 0.25
FAR = 6.0
"""How far ahead the ground is looked at, and between two looks."""
SHORE = 0.4
"""Kept from the edge."""
CHASE = 3.0
"""Units a second a Salmonid comes on with."""
WHEN = np.array([0.25, 0.5, 0.75, 1.0, 1.25])
"""Seconds ahead the danger of a way is weighed at."""

SEES, FELT = 15.0, 8.0
"""How far off a Salmonid is faced, and how far one that the stage hides."""
WATCH = 5.0
"""How much farther off one counts that no shot hurts now."""
BODY = 0.7
"""Half its width, and how high above its place it is aimed at."""
AT_LEAST, SPRAY = 4.0, 2.0
"""Degrees off the reticle that count as on it from any distance, and how many times as far
off one is already shot at. Ten games of the rules that waited until they were on it lasted
43 seconds and took 12.9 Salmonids each, with this 51 and 14.9; and a policy that learnt from
the ones that waited, its own aim 9 degrees off in the middle case, never shot."""
AHEAD_IS = math.radians(15)
"""How far off its way one lays a lane of ink."""
PAINTS = 60.0
"""How many degrees off a place to paint is near enough: another of the ring gets it."""
LOW, FULL = 0.12, 0.6
"""The tank it dives at, and comes up at."""
CLEAR, TOP_UP, BRIM = 12.0, 0.5, 0.95
"""With nothing this near, in its own ink, it dives at a tank of :data:`TOP_UP` already, and
fills it to :data:`BRIM`."""
TOO_NEAR = 3.0
"""With one this near it comes up as soon as the tank holds :data:`ENOUGH`."""
ENOUGH = 0.25
OPEN_AT, TO_EGG = math.radians(45), 15.0
"""How far off the camera's way an egg or the basket counts as seen, and how far an egg."""
PUTS = 4.4
"""How near the basket's middle an egg goes in (the bot's, by the games: 3.5 to 4.6)."""
TALL = 3.0
"""How high above its place the basket still shows over the ground before it."""
LANE, LAID = 7.0, 8
"""How far ahead a lane of ink reaches that one lays to swim along, and for how many rows
one shoots at the ground there for it: 7 units a second so, for 4.6 on foot. In 40 games of
the rules, which walked, missiles and a Steelhead's bombs took 0.6 of all the health lost."""
GLIDES = 4.5
"""How far the ground has to go on for one to swim there: at up to 11 units a second, and on
for two more when one comes up. Three of the first ten games with lanes ended in the water."""
HOME, ABOUT = 10.0, 6.0
"""How far from the basket one with nothing to do goes back to it, and how near."""
NEAR = 7.0
"""How near the next Salmonid worth a shot one goes that has not come by itself: from there
every weapon of theirs reaches it, and a Steelhead's bomb is 45 degrees up."""
EGG, PUT, BACK, FLEE, HUNT, REAR, LURE = 1, 2, 3, 4, 5, 6, 7
"""The errands of a moment: to an egg, to the basket with one in hand, back to the basket,
to ground that stays dry, to the next Salmonid worth a shot, behind a Scrapper that is down,
and under a Slammin' Lid that hovers."""
CLEAR_OF = 0.3
"""How far above the water that comes the ground is that stays dry."""
PRESS, PRESS_AGAIN = 4, 12
"""Frames A is held, and from one press to the next."""
TURN = 5.0
"""Per second: the share of the angle closed, and the most degrees a second."""
FASTEST = 400.0
TURNS = 30.0
"""Degrees a second from which a camera counts as turning already."""
IN_MIND = 3.0
"""Seconds a Salmonid that has left the picture is reckoned with."""
STRUCK, BY = 100, 4.0
"""The loss of health at once that tells of one unseen, and how near that one is."""
LEVEL = -0.1
"""Radians: how far up it looks along its way."""
LOOK = 120.0
"""Degrees a second the camera goes round at where nothing is known of: on the way it already
turns, else to the right."""

SMALLFRY = 2
STEELHEAD, SCRAPPER, STEEL_EEL, STINGER, MAWS, FLIPPER, LID = 4, 6, 7, 8, 9, 12, 14
FRY = 0.35
"""How high over its place a Smallfry is aimed at: from seven units on a shot passes 0.6 over
where the reticle lies, and by 12,156 moments it hurts one up to 1.2 over its place."""
TAKES_AIM, SHOOTS = 6, 7
"""A Stinger's behaviour before and while its jet comes, along the way it faces: by 27 games
nothing else it does hurts from afar, and that takes 30 to 40 four times in five rows."""
JET = 2.5
"""How far from the middle of the jet one is safe."""
POTS = 2.5
"""How high over its place a Stinger is shot at: it stands on a tower of pots."""
MISSILE, BOMB, EEL = 3, 5, 11
"""Kinds of :class:`~agentzero.rl.rows.Attack`: a Flyfish's missile, a Steelhead's bomb, a
point of a Steel Eel's body."""
TRACKS, HELD, THROWN, LANDED = 3, 0, 1, 2
"""A missile's state while it follows the player; a bomb's over its thrower's head, in the
air and on the ground."""
BLAST = {MISSILE: 6.0, BOMB: 10.0, EEL: 4.0}
"""How far from where it comes down each one hurts. By 240 recorded games a missile takes 300
within 3 units and 150 to 6: it follows the player for a second, and bursts 1.2 seconds after
its landing point is fixed; a bomb takes all there is within 4 units and 300 at 10, 3 seconds
after the throw and 1.65 after it landed."""
HEAD = 6.8
"""How high over its place a Steelhead holds its bomb."""
THROWS = {5: 6.6, 6: 16.1}
"""How far from a Steelhead its bomb comes down, along where it looks as it throws, by its
behaviour: a throw to one nearer than 10 and one to further off. Of 156 bombs in 45 games that
lay within 0.7 units of it in the median and 1.6 in nine of ten, however far off the player
was; where the player stood at the throw, 4.6 and 9.7."""
UNDER_IT, PRIZE = 0.5, 4.0
"""How far under its bomb's place one aims: a shot passes 1.5 units over where the reticle
lies there, 8 units off, and by 7,240 moments of 736 games it hurts from 0.4 to 2 over that
place, most at 1. And how much nearer than it is the bomb counts among those to shoot at: it is
there for 1.4 seconds in 7, takes 9 shots, those of one time and of the next together, and in
50 games of the rules none of 17 was killed."""
DOWN = 7
"""A Scrapper's behaviour from when its armour is shot off till four seconds after the last
shot that hit it: it stands where it is, looks where it looked, harms nobody, and dies of a
second of shots from behind. In 30 games the rules shot at the front of one for 163 seconds."""
SEAT = 0.4
"""How far behind its middle its driver sits."""
ROUND_IT, ARC = 4.5, math.radians(45)
"""How far from its middle one goes round it, and how much of the way round is one goal."""
DRIVER = 1000
"""Added to a Steel Eel's record: its driver, at the end of its twenty units, whom 14 shots
kill. In 100 games of the rules and of what learnt from them none was ever hurt. And to a
Flipper-Flopper's: the place of its ring to paint now."""
RISES, BITES, SINKS, RISE = 5, 6, 8, 62
"""A Maws's behaviours: coming up, for 62 frames of the game, where it began to; biting; and
going down again."""
TAKES = 3.5
"""How far from its middle it takes what is there as it begins to bite: 9 of 9 within 2.5,
none of 14 from 3.5 on."""
CHARGE, COSTS, BOMBS = 0.72, 0.7, 8.0
"""The ink to throw a bomb with, what it takes, and from how far off: let go of so that it
comes as the Maws bites, 144 of the 146 thrown from 3.5 and more of its middle killed it."""
HOLDS = 10
"""For how many frames of the game R is held before it is let go."""
THROWN_AT = (-0.10, 0.045)
"""The camera's pitch for one five units off on the same level, and what a unit more adds."""
RING_IS_UP = {4: 0, 5: 41, 6: 202}
"""A Flipper-Flopper's behaviours with its ring on the ground, and how many frames of the
game after its throw each begins; it strikes after 330."""
STRIKES, LEAVES = 6.3, 230
"""How far from the ring's middle it kills, and when one goes out from there."""
PAINTED = 0.64
"""The share of a ring that has to be painted: 15 of 15 then fell on their side, at a
quarter of their health, and 212 of 212 with less did not."""
SWEEPS = ((5.0, 130), (2.5, 100))
"""The circles in a ring one paints along, one after the other, and for how many frames: no
faster than the camera follows from its middle."""
ASIDE = 9
"""Its behaviour when it lies on its side."""
WEAK = 4000
"""The health it has left then, and a little."""
HOVERS, COMES, LIES = (5, 6, 7), (8, 9), 10
"""A Slammin' Lid's behaviours: nine units up, where nothing hurts it; coming down, from 0.9
seconds before it is there; and on the ground, its pilot in reach for 1.7 seconds."""
SLAM, UNDER = 4.5, 3.8
"""How far from its middle it hurts as it comes down (within 3 it kills), and how near that
one steps to set it off: it did with the player 2.7 to 5.2 units from it, 25 times."""
PILOT = 1.0
"""How high over its place its pilot sits."""
FALLS = 6
"""How many of them a moment keeps, the nearest."""
CALM = 1.0
"""The danger of standing still under which the rules say nothing of where to go: one chum
five units off."""
DEEP, KEEP = 1.5, 1.0
"""The danger of being a unit inside the reach of one, and how far from that reach they keep.
Inside it nothing is calm: by the danger alone two thirds of a unit still were, the rules went
back to their errands there, and stood 9.2 units from the middle of the bombs of ten games
when they burst, which takes 300 up to 10."""
HASTE = 0.5
"""What it counts to be under one of them all the way: of two ways out of it the sooner."""
SHOT_AT = (0, 1, 2, 6, 8, 13)
"""The kinds of Salmonid a shot at their body hurts, or stops (a Scrapper). Of the others a
Steelhead's bomb is worth one, while it holds it, a Steel Eel's driver, the pilot of a
Slammin' Lid that lies on the ground, and a Flipper-Flopper on its side."""
PLAYS = 40.0
"""How far the camera may be from the player in play."""


@dataclass(frozen=True)
class Weapon:
    """What the rules know of a main weapon: how far off they fire it (a little less than
    it reaches), the share of the tank it takes in a frame of film (two of the game's) while
    it fires, and whether it is theirs to teach: it fires for as long as ZR is held, and
    from farther than they let come near."""

    reach: float = 11.0
    spends: float = 0.0092 / 3
    theirs: bool = True


@lru_cache
def weapon_of(main: int) -> Weapon:
    """The main weapon with this id, from the local table of the game's
    (``$GRIZZCO_DATA/weapons.json``); one it does not know: the Splattershot."""
    folder = os.environ.get("GRIZZCO_DATA") or Path.home() / ".local/share/grizzco-lab"
    path = Path(folder) / "weapons.json"
    table = json.loads(path.read_text())["weapons"] if path.exists() else []
    w = next((w for w in table if w["id"] == main), None)
    if w is None:
        return Weapon()
    spends = w["ink"] / max(w["shot_frames"], 1) * 2
    return Weapon(w["reach"] - 0.7, spends, w["fire"] == "hold" and w["reach"] >= 9)


def bodies(kind: np.ndarray) -> np.ndarray:
    """How far from its place a Salmonid of each kind reaches: the lesser ones a pan's
    swing, a boss its bulk."""
    return np.where(kind <= 2, 1.5, 3.0)


def reaches_over(kind: np.ndarray) -> np.ndarray:
    """How much farther than its reach a weapon hits one of each kind: its body's half
    width; a Steelhead's bomb nothing, a Steel Eel's driver and a Lid's pilot their own."""
    small = np.where(kind == STEEL_EEL, 1.5, np.where(kind == LID, 1.0, bodies(kind)))
    return np.where(kind == STEELHEAD, 0.0, small)


def foes_of(row) -> list:
    """The Salmonids of a row that live and can harm, and beside each Steel Eel its driver, and
    beside each Flipper-Flopper whose ring lies there the place of it to paint: entries of
    their own that harm nobody."""
    found = [s for s in row.salmonids or () if any(h > 0 for h in s.hp) and s.kind != 3]
    more = []
    for s in found:
        at = _aim(s)
        if not np.isfinite(at).all():
            continue
        if s.kind == FLIPPER and s.behaviour in RING_IS_UP and not _painted(s):
            more.append(replace(s, position=at + sweep(since(s)), record=s.record + DRIVER))
        elif s.kind == STEEL_EEL:
            more.append(replace(s, position=at, record=s.record + DRIVER))
    return found + more


def _aim(s) -> np.ndarray:
    aim = getattr(s, "aim", None)
    return np.full(3, np.nan) if aim is None else np.asarray(aim, float)


def _painted(s) -> bool:
    return getattr(s, "progress", math.nan) >= PAINTED


def _strikes(s) -> bool:
    """Whether a Flipper-Flopper comes down on its ring soon."""
    soon = s.behaviour == 7 or s.behaviour in RING_IS_UP and since(s) > LEAVES
    return soon and bool(np.isfinite(_aim(s)).all())


def since(s) -> float:
    """How many frames of the game ago a Flipper-Flopper threw its ring."""
    return RING_IS_UP[s.behaviour] + float(np.nan_to_num(s.state_time))


def sweep(frames: float) -> np.ndarray:
    """Where in a ring, from its middle, one paints so many frames after its throw: round and
    round along the :data:`SWEEPS`."""
    frames = frames % sum(f for _, f in SWEEPS)
    for far, takes in SWEEPS:
        if frames < takes:
            break
        frames -= takes
    turn = 2 * math.pi * frames / takes
    return np.array([far * math.sin(turn), 0.0, far * math.cos(turn)])


def added(s) -> bool:
    """Whether it is one of the entries :func:`foes_of` adds."""
    return s.record >= DRIVER


def harmless(s) -> bool:
    """Whether its body harms nobody now: a Scrapper that is down, a Steel Eel's driver, a
    Slammin' Lid, a Maws under the ground and a Flipper-Flopper in the air or on its side, but
    for how they come down, or up (:class:`Falls`)."""
    if s.kind == MAWS:
        return s.behaviour not in (BITES, SINKS)
    aloft = s.kind == FLIPPER and s.behaviour in (*RING_IS_UP, 7, ASIDE)
    return is_down(s) or added(s) or s.kind == LID or aloft


def rise_of(found: list, feet: np.ndarray) -> np.ndarray:
    """``[4]``: where the nearest Maws comes up of those ``found``, and how many frames of the
    game ago it began to; NaN: none within :data:`BOMBS`."""
    flat = lambda s: math.hypot(*(s.position - feet)[[0, 2]])
    some = [s for s in found if s.kind == MAWS and s.behaviour in (RISES, BITES) and flat(s) < BOMBS]
    if not some:
        return np.full(4, np.nan)
    s = min(some, key=flat)
    return np.append(s.position, float(np.nan_to_num(s.state_time)) + RISE * (s.behaviour == BITES))


def let_go(feet, rise, ink, held, own) -> np.ndarray:
    """``[N]``: in how many frames of the game R has to be let go of for a bomb to come to
    where a Maws ``rise``s ``[N, 4]`` (:func:`rise_of`) as it bites; NaN: there is none, or
    an egg in hand, or not the ink even if one filled the tank till then."""
    to = rise[:, :3] - feet
    off = np.hypot(to[:, 0], to[:, 2])
    left = RISE + 4 - np.maximum(off - 2.5, 0) - rise[:, 3]
    full = ink + np.where(own, FILL / 2, 0.0) * np.maximum(left - HOLDS, 0)
    can = (np.abs(to[:, 1]) < TALL) & (left > 0) & np.logical_not(held) & (full >= CHARGE)
    return np.where(can, left, np.nan)


def thrown_at(place: np.ndarray, feet: np.ndarray, back: np.ndarray) -> np.ndarray:
    """``[3]``: the point over a ``place`` to look at to throw a bomb there."""
    off = math.hypot(*(place - feet)[[0, 2]])
    pitch = THROWN_AT[0] + THROWN_AT[1] * (off - 5) + math.atan2(place[1] - feet[1], max(off, 1.0))
    up = back[1] * math.cos(pitch) - back[2] * math.sin(pitch)  # as in towards()
    behind = back[2] * math.cos(pitch) + back[1] * math.sin(pitch)
    return np.array([place[0], feet[1] + up + math.tan(pitch) * (off + behind), place[2]])


def free(terrain: Terrain, feet: np.ndarray, level: np.ndarray, ways=_UNIT, far=FAR) -> np.ndarray:
    """``[N, WAYS]``: how far one walks each of the ``ways`` (``[WAYS, 2]``, x and z; the
    world's) from ``feet`` ``[N, 3]`` before water that stands at ``level`` ``[N]``, an edge
    with nothing under it or a wall, at most ``far``."""
    steps = np.arange(1, int(far / STRIDE) + 1) * STRIDE
    x = feet[:, None, None, 0] + ways[:, 0, None] * steps
    z = feet[:, None, None, 2] + ways[:, 1, None] * steps
    y = np.broadcast_to(feet[:, None, None, 1], x.shape)
    ground = terrain.ground(x, z, y[..., None])
    before = np.concatenate([y[..., :1], ground[..., :-1]], -1)
    bad = ~(ground > level[:, None, None] + 0.1) | (ground - before > STEP_UP)
    bad |= terrain.steep(x, z, y)
    first = np.where(bad.any(-1), bad.argmax(-1), len(steps))
    return np.maximum(first * STRIDE - SHORE, 0.0)


class Sight:
    """Which Salmonids one who plays can know of, row by row: those the picture shows, for
    :data:`IN_MIND` seconds more, and those near enough to have struck a blow. The rules had
    known them all, and what learns from them sees a picture: with an enemy in it they were
    turning to another out of it in 0.46 of the moments, with none in it by more than 40
    degrees in 0.74. What cannot be seen cannot be learnt but as the mean of all it might
    have been: in its own games the policy turned to an enemy in view a third as far as they
    would have, however sure it was told where that one stood."""

    def __init__(self, terrain: Terrain):
        self.terrain, self.last, self.hp = terrain, {}, 0

    def see(self, row, found: list) -> np.ndarray:
        """bool ``[len(found)]``: which of the Salmonids ``found`` in the row it knows of."""
        struck, self.hp = self.hp - row.player.hp >= STRUCK, row.player.hp
        if not found:
            return np.zeros(0, bool)
        place = np.array([s.position for s in found], float)
        shown = struck & (np.linalg.norm(place - row.player.position, axis=1) < BY)
        tall = np.array([s.kind > 2 for s in found])
        for up in (BODY, 2.5):  # their middle, and the bosses' heads
            p = place + (0, up, 0)
            v = (p - row.camera_position) @ row.rotation.T
            far = -v[:, 2] * row.tan_half_fov
            there = (far > 0.1) & (np.abs(v[:, 1]) < far) & (np.abs(v[:, 0]) < far * row.aspect)
            there &= tall | (up == BODY)
            there[there] = ~self.terrain.hides(row.camera_position, p[there])
            shown |= there
        who = [(s.record, s.activation) for s in found]
        self.last |= {w: row.f for w, there in zip(who, shown) if there}
        return np.array([row.f - self.last.get(w, -(10**9)) <= IN_MIND * 60 for w in who])


class Falls:
    """Where what is in the air comes down, read row by row: a missile on the player for as
    long as it follows them, then where its landing point is; a bomb where its Steelhead
    throws it (:data:`THROWS`); a Stinger's jet where it passes them."""

    def __init__(self):
        self.thrown = {}

    def see(self, row) -> np.ndarray:
        """``[FALLS, 3]``: x, z and how far from there it hurts, the nearest first (NaN:
        none)."""
        me = np.asarray(row.player.position, float)
        found = []
        for a in row.attacks or ():
            if a.kind == MISSILE:
                at = a.b if np.isfinite(a.b).all() else a.a if a.state == TRACKS else None
                if at is not None and np.isfinite(at).all():
                    found.append((at[0], at[2], BLAST[MISSILE]))
            elif a.kind == EEL and np.any(a.position):
                found.append((a.position[0], a.position[2], BLAST[EEL]))
            elif a.kind == BOMB and a.state == THROWN:
                key = a.index, a.activation
                if key not in self.thrown:
                    self.thrown[key] = self.lands(a, row) or (me[0], me[2])
                found.append((*self.thrown[key], BLAST[BOMB]))
            elif a.kind == BOMB and a.state == LANDED:
                found.append((a.position[0], a.position[2], BLAST[BOMB]))
        for s in row.salmonids or ():
            aims = s.kind == STINGER and s.behaviour in (TAKES_AIM, SHOOTS)
            lives = any(h > 0 for h in s.hp)
            if s.kind == LID and s.behaviour in COMES and lives:
                found.append((s.position[0], s.position[2], SLAM))
            if s.kind == MAWS and s.behaviour == RISES and lives:
                found.append((s.position[0], s.position[2], TAKES))
            if s.kind == FLIPPER and lives and _strikes(s) and not _painted(s):
                found.append((_aim(s)[0], _aim(s)[2], STRIKES))
            if aims and s.forward is not None and any(h > 0 for h in s.hp):
                along = max(float(np.dot(me - s.position, s.forward)), 0.0)
                x, _, z = s.position + along * np.asarray(s.forward, float)
                found.append((x, z, JET))
        found = sorted(found, key=lambda f: math.hypot(f[0] - me[0], f[1] - me[2]))[:FALLS]
        return np.array(found + [(np.nan,) * 3] * (FALLS - len(found)))

    @staticmethod
    def lands(bomb, row) -> tuple[float, float] | None:
        """Where a ``bomb`` in the air comes down, x and z: from the Steelhead it came from,
        the nearest that throws; None: there is none."""
        flat = lambda v: np.asarray(v, float)[[0, 2]]
        throw = [s for s in row.salmonids or () if s.kind == STEELHEAD and s.behaviour in THROWS]
        throw = [s for s in throw if s.forward is not None and np.any(flat(s.forward))]
        if not throw:
            return None
        by = min(throw, key=lambda s: math.hypot(*flat(s.position) - flat(bomb.position)))
        ahead = flat(by.forward) / math.hypot(*flat(by.forward))
        x, z = flat(by.position) + ahead * THROWS[by.behaviour]
        return float(x), float(z)


def inside(feet, falls) -> np.ndarray:
    """``[N]``: whether one who stands at ``feet`` ``[N, 3]`` is in reach of what comes down
    at ``falls`` ``[N, FALLS, 3]``, or nearly."""
    off = np.hypot(falls[..., 0] - feet[:, None, 0], falls[..., 1] - feet[:, None, 2])
    return (off < falls[..., 2] + KEEP).any(1)


def is_down(s) -> bool:
    """Whether it is a Scrapper that is down (:data:`DOWN`)."""
    return s.kind == SCRAPPER and s.behaviour == DOWN and s.forward is not None


def down_of(found: list, feet: np.ndarray) -> np.ndarray:
    """``[4]``: where the nearest Scrapper of those ``found`` that is down stands, and the
    way it looks (radians); NaN: none within :data:`SEES`."""
    some = [s for s in found if is_down(s) and np.linalg.norm(s.position - feet) < SEES]
    if not some:
        return np.full(4, np.nan)
    s = min(some, key=lambda s: np.linalg.norm(s.position - feet))
    return np.array([*s.position, math.atan2(s.forward[0], s.forward[2])])


def behind(feet: np.ndarray, down: np.ndarray) -> np.ndarray:
    """``[N, 3]``: where to go next from ``feet`` ``[N, 3]`` to get behind the Scrappers
    ``down`` ``[N, 4]`` (:func:`down_of`): round it the shorter way, :data:`ROUND_IT` off."""
    off = feet - down[:, :3]
    rear = down[:, 3] + np.pi
    left = wrap(np.arctan2(off[:, 0], off[:, 2]) - rear)
    to = rear + left - np.clip(left, -ARC, ARC)
    return down[:, :3] + ROUND_IT * np.stack([np.sin(to), 0 * to, np.cos(to)], 1)


def lid_over(found: list, feet: np.ndarray) -> np.ndarray:
    """``[3]``: the nearest Slammin' Lid of those ``found`` that hovers; NaN: none within
    :data:`SEES` over the ground."""
    flat = lambda s: math.hypot(*(s.position - feet)[[0, 2]])
    some = [s for s in found if s.kind == LID and s.behaviour in HOVERS and flat(s) < SEES]
    return np.array(min(some, key=flat).position if some else (np.nan,) * 3, float)


def aims_of(found: list, attacks, bomb=None) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Where to look at each of the Salmonids ``found`` (``[M, 3]``), which are worth a look
    and which a shot now: a Steelhead its bomb, over its head, for as long as it holds it; a
    Scrapper that is down its driver; a Steel Eel its own; a Slammin' Lid from when it comes
    down, and a shot once it lies there; a Flipper-Flopper its ring, and itself on its side.
    With a ``bomb`` for a Maws (the feet and the camera from them) that one alone."""
    held = [a.position for a in attacks or () if a.kind == BOMB and a.state == HELD]
    aims = np.array([s.position for s in found], float).reshape(-1, 3) + (0, BODY, 0)
    shot = np.array([s.kind in SHOT_AT for s in found], bool)
    look = shot.copy()
    for i, s in enumerate(found):
        if s.kind == STEELHEAD:
            over = [p for p in held if math.hypot(*(p - s.position)[[0, 2]]) < 4.0]
            aims[i] = (over[0] if over else s.position + (0, HEAD, 0)) - (0, UNDER_IT, 0)
            look[i], shot[i] = True, bool(over)
        elif s.kind == STINGER:
            aims[i] = s.position + (0, POTS, 0)
        elif s.kind == SMALLFRY:
            aims[i] = s.position + (0, FRY, 0)
        elif added(s):
            aims[i], look[i], shot[i] = s.position, True, True
        elif s.kind == FLIPPER:
            look[i] = shot[i] = s.behaviour == ASIDE or 0 < s.hp[0] < WEAK
        elif s.kind == LID:
            aims[i] = s.position + (0, PILOT, 0)
            look[i], shot[i] = s.behaviour in (*COMES, LIES), s.behaviour == LIES
        elif is_down(s):
            aims[i] -= SEAT * np.asarray(s.forward, float)
    if bomb is not None:
        rise = rise_of(found, bomb[0])[:3]
        look = np.array([s.kind == MAWS and np.allclose(s.position, rise) for s in found], bool)
        aims[look] = thrown_at(rise, *bomb)
    return aims, look, shot


def danger(feet, foes, reach, room, speed, falls) -> np.ndarray:
    """``[N, 1 + WAYS]``: how near the Salmonids ``[N, M, 3]`` (NaN: none) would come to
    one who stands, or goes each way as far as there is ``room`` ``[N, WAYS]``, and how far
    inside the reach of what comes down at ``falls`` ``[N, FALLS, 3]`` that one would end."""
    gone = np.minimum(speed[:, None, None] * WHEN, room[..., None])  # [N, WAYS, T]
    me = feet[:, None, None, [0, 2]] + _UNIT[:, None] * gone[..., None]
    still = np.broadcast_to(feet[:, None, None, [0, 2]], (len(feet), 1, len(WHEN), 2))
    me = np.concatenate([still, me], 1)[:, :, None]  # [N, 1 + WAYS, 1, T, 2]
    apart = me - foes[:, None, :, None, [0, 2]]
    left = np.linalg.norm(apart, axis=-1) - CHASE * WHEN - reach[:, None, :, None]
    each = np.exp(-np.maximum(left, -2.0) / 1.5).max(-1)  # its nearest
    off = np.linalg.norm(me[..., -1, :] - falls[:, None, :, :2], axis=-1)
    deep = np.maximum(falls[:, None, :, 2] + KEEP - off, 0.0)
    deep = np.where(deep > 0, CALM + DEEP * deep, 0.0)
    return np.nansum(np.where(np.isfinite(each), each, 0.0), -1) + deep.sum(-1)


def costs(feet, foes, kinds, room, speed, falls) -> np.ndarray:
    """:func:`danger`, and of a way with little room what a dead end counts for."""
    cost = danger(feet, foes, bodies(kinds), room, speed, falls)
    cost[:, 1:] += 0.25 * np.clip(2.5 - room, 0, None)
    return cost


def dangers(film: dict, at: np.ndarray, terrain: Terrain) -> np.ndarray:
    """float32 ``[N, WAYS + 1]``: how dangerous it was at the moments ``at`` ``[N]`` of a
    game's film (:func:`film_of`) to walk each of the :data:`WAYS`, the first where the camera
    looked and the next ones to its right, and (the last) to stay: :func:`costs` by all the
    Salmonids there were that could harm, known of or not; NaN where the film does not say."""
    feet, foes, falls = (film[k][at].astype(float) for k in ("feet", "foes", "falls"))
    foes[film["idle"][at]] = np.nan
    room = free(terrain, feet, film["level"][at].astype(float))
    cost = costs(feet, foes, film["kinds"][at], room, np.full(len(at), WALK), falls)
    way = (film["view"][at][:, :1].astype(float) - _WAY) / _WAY[1]  # the world's of each
    first = np.floor(way).astype(int)
    side = way - first
    near, next_ = (np.take_along_axis(cost, 1 + (first + i) % WAYS, 1) for i in (0, 1))
    out = np.concatenate([near * (1 - side) + next_ * side, cost[:, :1]], 1)
    return np.where(film["fit"][at][:, None], out, np.nan).astype(np.float32)


def under_when(feet, room, speed, falls) -> np.ndarray:
    """``[N, WAYS, T]``: whether one who goes each way is in the reach of what comes down at
    ``falls`` (as :func:`danger` takes them) at each of :data:`WHEN`."""
    gone = np.minimum(speed[:, None, None] * WHEN, room[..., None])
    me = feet[:, None, None, [0, 2]] + _UNIT[:, None] * gone[..., None]
    off = np.linalg.norm(me[:, :, None] - falls[:, None, :, None, :2], axis=-1)
    return (off < falls[:, None, :, None, 2] + KEEP).any(2)


def under_it(feet, room, speed, falls) -> np.ndarray:
    """``[N, WAYS]``: whether it is at any of them."""
    return under_when(feet, room, speed, falls).any(-1)


@dataclass
class Moment:
    """N moments: the ``feet`` ``[N, 3]``, the Salmonids ``[N, M, 3]`` with their
    ``kinds`` ``[N, M]`` (NaN and -1: none), which of them harm nobody now (``idle``), can be
    shot at (``open``) and are hurt by it now (``shot``), the
    water's ``level``, the ``ink`` left and what comes down where (``falls``: :class:`Falls`)."""

    feet: np.ndarray
    foes: np.ndarray
    kinds: np.ndarray
    idle: np.ndarray
    open: np.ndarray
    shot: np.ndarray
    level: np.ndarray
    ink: np.ndarray
    falls: np.ndarray

    def harmful(self) -> np.ndarray:
        """The Salmonids that are not ``idle``."""
        return np.where(self.idle[..., None], np.nan, self.foes)

    def nearest(self) -> tuple[np.ndarray, np.ndarray]:
        """The Salmonid to face at each moment, the nearest that is ``open``, else the
        nearest (its index; -1 with none within :data:`SEES`, or hidden within
        :data:`FELT`), and how far off it is."""
        far = np.linalg.norm(self.foes - self.feet[:, None], axis=-1)
        far = np.where(np.isfinite(far) & (far < np.where(self.open, SEES, FELT)), far, np.inf)
        shut = np.where(self.open, np.where(self.shot, 0.0, WATCH), SEES)
        shut = shut - PRIZE * ((self.kinds == STEELHEAD) & self.open & self.shot)
        pick = (far + shut).argmin(1)
        far = far[np.arange(len(far)), pick]
        return np.where(np.isfinite(far), pick, -1), far


def errand(row) -> tuple[np.ndarray | None, bool]:
    """What there is to do with nothing near: where to go, the basket with an egg in hand,
    else the nearest egg (None: neither), and whether an egg is in hand."""
    held = row.egg_counts is not None and 0 < row.egg_counts[0][0] < 100
    if held:
        return row.basket, True
    me = row.player.position
    eggs = [e.position for e in row.eggs or ()]
    return min(eggs, key=lambda p: np.linalg.norm(p - me), default=None), False


def refuge(terrain: Terrain, feet: np.ndarray, coming: float) -> np.ndarray | None:
    """The nearest place straight from ``feet`` ``[3]`` that stays dry with the water at
    ``coming``, along ground no lower than here; None where it is dry here, or nowhere."""
    if not terrain.ground(feet[:1], feet[2:], feet[1:2, None])[0] < coming + CLEAR_OF:
        return None
    steps = np.arange(1, int(4 * FAR / STRIDE) + 1) * STRIDE
    x, z = (feet[i] + _UNIT[:, i // 2, None] * steps for i in (0, 2))
    y = np.full(x.shape, feet[1])
    ground = terrain.ground(x, z, y[..., None])
    before = np.concatenate([y[:, :1], ground[:, :-1]], 1)
    shut = ~(ground > feet[1] - CLEAR_OF) | (ground - before > STEP_UP) | terrain.steep(x, z, y)
    dry = ~np.maximum.accumulate(shut, 1) & (ground > coming + CLEAR_OF)
    if not dry.any():
        return None
    way = np.where(dry.any(1), dry.argmax(1), len(steps)).argmin()
    step = dry[way].argmax()
    return np.array([x[way, step], ground[way, step], z[way, step]])


def way_there(room, feet, goal, stop) -> np.ndarray:
    """Which of the :data:`WAYS` leads from ``feet`` ``[N, 3]`` to ``goal`` ``[N, 3]``, of
    those one can walk; -1 within ``stop`` ``[N]`` of it, or with none."""
    d = goal - feet
    off = np.abs(wrap(_WAY - np.arctan2(d[:, 0], d[:, 2])[:, None]))
    off = np.where(room > np.minimum(1.5, np.hypot(d[:, 0], d[:, 2]))[:, None], off, 9.0)
    there = (np.hypot(d[:, 0], d[:, 2]) < stop) | (off.min(1) > np.pi / 2)
    return np.where(there, -1, off.argmin(1))


def way_to_go(m: Moment, terrain: Terrain, before, speed) -> np.ndarray:
    """Which of the :data:`WAYS` to go, -1 to stand: least danger, soonest out from under
    what comes down, least haste to turn (``before``: the way gone so far), no dead end."""
    room = free(terrain, m.feet, m.level)
    cost = costs(m.feet, m.harmful(), m.kinds, room, speed, m.falls)
    cost[:, 1:] += HASTE * under_when(m.feet, room, speed, m.falls).mean(-1)
    turn = np.abs((np.arange(WAYS) - before[:, None] + WAYS // 2) % WAYS - WAYS // 2)
    cost[:, 1:] += np.where(before[:, None] >= 0, 0.02 * turn, 0.0)
    cost[:, 0] += 0.1
    return cost.argmin(1) - 1


def towards(back, feet, target) -> tuple[np.ndarray, np.ndarray]:
    """The camera's yaw and pitch (radians, up positive) with the reticle on ``target``
    ``[N, 3]``, the camera being ``back`` ``[N, 3]`` (right, up, behind) from the feet."""
    d = target - feet
    yaw = np.arctan2(d[:, 0], d[:, 2])
    pitch = np.zeros(len(d))
    for _ in range(4):  # it swings round the player as it turns
        c, s = np.cos(pitch), np.sin(pitch)
        up = back[:, 1] * c - back[:, 2] * s
        behind = back[:, 2] * c + back[:, 1] * s
        flat = np.hypot(d[:, 0], d[:, 2]) + behind
        pitch = np.arctan2(d[:, 1] - up, flat)
    return yaw, pitch


def camera_of(row) -> tuple[float, float, np.ndarray]:
    """The camera's yaw and pitch, radians, and where it is from the feet: to its right,
    up and behind, in its own frame."""
    ahead = -row.rotation[2]
    pitch = math.asin(float(np.clip(ahead[1], -1, 1)))
    return camera_yaw(row.rotation), pitch, row.rotation @ (row.camera_position - row.player.position)


YAW_GAIN, PITCH_GAIN = 3.0, 1.86
"""The camera's degrees a degree of the gyro, the controller tilting as it turns."""


def wrap(a):
    """An angle in radians from -pi to pi."""
    return (a + np.pi) % (2 * np.pi) - np.pi


ROUND = math.radians(150)
"""Past this an enemy is as near one way round as the other."""


def on_round(off, spin):
    """The angle left to turn, the way round one already turns (``spin``: 1 left, -1
    right, 0 neither) where it is past :data:`ROUND`."""
    return off + np.where((np.abs(off) > ROUND) & (off * spin < 0), 2 * np.pi * spin, 0.0)


class Drill:
    """The rules at the controller, a coach (:class:`agentzero.rl.train.Relay`): an action
    for each row. With nothing near it goes for the eggs, straight. ``knows_all``: of the
    Salmonids it has not seen too."""

    tilts = True

    def __init__(self, terrain: Terrain, knows_all: bool = False):
        self.terrain, self.knows_all = terrain, knows_all
        self.new_job()

    def new_job(self) -> None:
        self.way = -1
        self.spin = 0.0
        self.dives = False
        self.falls, self.sight = Falls(), Sight(self.terrain)
        self.pressed = 0  # rows since A went down
        self.laying, self.lane = 0, 0.0  # rows it has shot at the ground ahead, units left of the lane

    def act(self, row):
        from agentzero.rl.console import Action
        from agentzero.rl.train import GYRO_FULL_DPS, to_action

        me = row.player
        if me is None or not row.camera_ok or row.water_line is None:
            return Action()
        feet = np.asarray(me.position, float)[None]
        found = foes_of(row)
        known = self.sight.see(row, found)
        found = [s for s, k in zip(found, known) if k or self.knows_all]
        foes = np.array([s.position for s in found] or [[np.nan] * 3], float)[None]
        kinds = np.array([s.kind for s in found] or [-1])[None]
        head = feet[0] + (0, 1.2, 0)
        yaw, pitch, back = camera_of(row)
        goal, held = errand(row)
        own = me.under_feet == OWN_INK
        ink = np.array([me.ink])
        left = let_go(feet, rise_of(found, feet[0])[None], ink, held, own)[0]
        aims, look, shot = aims_of(found, row.attacks, (feet[0], back) if left > 0 else None)
        shut = self.terrain.hides(head, aims) | ~look if found else np.ones(1, bool)
        shot = shot if found else np.zeros(1, bool)
        idle = np.array([harmless(s) for s in found] or [False])[None]
        level, falls = np.array([row.water_line]), self.falls.see(row)[None]
        m = Moment(feet, foes, kinds, idle, ~shut[None], shot[None], level, ink, falls)
        pick, far = m.nearest()
        speed = np.array([SWIM if self.dives else WALK])
        go = way_to_go(m, self.terrain, np.array([self.way]), speed)[0]
        risk = danger(feet, m.harmful(), bodies(kinds), np.zeros((1, WAYS)), speed, falls)[0, 0]
        down, lid = down_of(found, feet[0]), lid_over(found, feet[0])
        stop, lures = PUTS - 1.0 if held else 0.3, False
        if np.isfinite(down[0]):
            goal, stop = behind(feet, down[None])[0], 0.3
        elif goal is None and np.isfinite(lid[0]):
            goal, stop, lures = lid, UNDER, True
        elif goal is None and found:  # to the next Salmonid worth it
            some, stop = foes[0][look], NEAR
            goal = min(some, key=lambda p: np.linalg.norm(p - feet[0]), default=None)
        waits = goal is None  # by the basket, looking round
        goal = row.basket if waits else goal
        room, under_one = free(self.terrain, feet, level), inside(feet, falls)[0]
        if risk < CALM and goal is not None:
            clear = np.where(under_it(feet, room, speed, falls), 0.0, room)
            go = way_there(clear, feet, np.asarray(goal, float)[None], np.array([stop]))[0]
        dry = go < 0 or room[0, go] >= GLIDES
        lays = dry and not left > 0 and self.lays(go, waits, under_one, pick[0], far[0], shot, shut, me)
        self.way = int(go)
        by = held and row.basket is not None and np.hypot(*(row.basket - feet[0])[[0, 2]]) < PUTS
        self.pressed = self.pressed % PRESS_AGAIN + 1 if by else 0
        fires, turn_yaw, turn_pitch = False, 0.0, 0.0
        if lays and not by:
            there = feet[0] + LANE * np.array([_UNIT[go, 0], 0.0, _UNIT[go, 1]])
            ground = self.terrain.ground(there[:1], there[2:], feet[0, 1:2, None])[0]
            there[1] = ground if np.isfinite(ground) else feet[0, 1]
            to_yaw, to_pitch = towards(back[None], feet, there[None])
            turn_yaw, turn_pitch = wrap(to_yaw[0] - yaw), to_pitch[0] - pitch
            fires = abs(turn_yaw) < AHEAD_IS and self.lane <= 0 and me.ink > LOW
            self.laying = self.laying + 1 if fires else 0
            if self.laying >= LAID:
                self.laying, self.lane = 0, LANE
        elif pick[0] >= 0:
            target = aims[pick]
            to_yaw, to_pitch = towards(back[None], feet, target)
            turn_yaw, turn_pitch = on_round(wrap(to_yaw[0] - yaw), self.spin), to_pitch[0] - pitch
            off = math.degrees(math.hypot(turn_yaw, turn_pitch))
            on = SPRAY * max(AT_LEAST, math.degrees(math.atan2(BODY, far[0])))
            on = PAINTS if kinds[0, pick[0]] == FLIPPER and idle[0, pick[0]] else on
            reach = weapon_of(int(me.main)).reach + reaches_over(kinds[0, pick])[0]
            near = np.linalg.norm(target - feet) < reach
            fires = off < on and near and shot[pick[0]] and not shut[pick[0]]
        elif lures:  # up at it
            to_yaw, to_pitch = towards(back[None], feet, lid[None] + (0, BODY, 0))
            turn_yaw, turn_pitch = wrap(to_yaw[0] - yaw), to_pitch[0] - pitch
        elif go >= 0 and not waits or by:
            to = _WAY[go] if go >= 0 else np.arctan2(*(row.basket - feet[0])[[0, 2]])
            turn_yaw, turn_pitch = wrap(to - yaw), LEVEL - pitch
        else:  # nothing it knows of
            turn_yaw, turn_pitch = (self.spin or -1.0) * math.radians(LOOK / TURN), LEVEL - pitch
        self.spin = np.sign(turn_yaw)
        swims = dry and (under_one or lays and self.lane > 0)
        self.dives = bool(dives(self.dives, me.ink, far[0], own) or own and swims)
        self.lane = max(self.lane - (SWIM if self.dives else WALK) / 30, 0.0) if lays else 0.0
        throws = left <= HOLDS and me.ink >= CHARGE
        if left > 0:  # a bomb to throw: under till then, and no shots
            self.dives, fires = own and left > 2 * HOLDS, False
        rate = lambda a, gain: np.clip(math.degrees(a) * TURN, -FASTEST, FASTEST) / gain
        root = lambda r: float(np.sign(r) * np.sqrt(min(abs(r) / GYRO_FULL_DPS, 1.0)))
        side = yaw - _WAY[go]
        lx, ly = (math.sin(side), math.cos(side)) if go >= 0 else (0.0, 0.0)
        numbers = np.array((lx, ly, root(rate(turn_yaw, YAW_GAIN)), root(-rate(turn_pitch, PITCH_GAIN)), 0.0))
        action = to_action(numbers, np.zeros(0))
        puts = 0 < self.pressed <= PRESS
        action.buttons = ["a"] if puts else ["r"] if throws else ["zl"] if self.dives else ["zr"] if fires else []
        return action

    def lays(self, go, waits, under_one, pick, far, shot, shut, me) -> bool:
        """Whether it goes its way by a lane of ink: out from under what comes down, and to
        an errand with nothing in reach to shoot."""
        if go < 0 or waits and not under_one:
            return False
        reach = weapon_of(int(me.main)).reach
        fights = pick >= 0 and shot[pick] and not shut[pick] and far < reach
        return bool(under_one) or not fights


MOST = 8
"""The nearest Salmonids of a moment that a game's film keeps."""


def film_of(
    rows: list, frames: np.ndarray, level: np.ndarray, coming: np.ndarray, terrain: Terrain
) -> dict[str, np.ndarray]:
    """What the rules read, for each frame of a game's film: the ``feet``, the camera's
    yaw and pitch (``view``) and where it is from them (``back``), the ``ink`` and
    whether it stands in its ``own``, the weapon's
    ``reach`` and what it ``spends`` (:class:`Weapon`), the water's
    ``level`` (given for each row, with the one ``coming``) and the :data:`MOST` nearest
    Salmonids that can harm
    (``foes`` in the world, ``kinds``, ``who`` each is and whether it is ``known``
    (:class:`Sight`; these first), ``aims``: where to look at them, ``open``: worth it and
    the stage does not stand between, ``shot``: worth a shot now, ``idle``: it harms nobody
    now), the nearest Scrapper they know of that is ``down`` (:func:`down_of`) and Maws that
    ``rise``s (:func:`rise_of`), what comes
    down where (``falls``: :class:`Falls`), the
    ``basket``, whether an egg is in hand (``held``), what there is to do with nothing near
    (``errand``: :data:`EGG` and so on, 0: nothing) and where (``goal``; NaN: nowhere): the
    :func:`errand` in sight, else under a Slammin' Lid that hovers (:func:`lid_over`), else to
    the nearest Salmonid they know of, else back to the
    basket, but before all from where the water comes (:func:`refuge`), and before the others
    :func:`behind` a Scrapper that is down; ``fit``: the row known and the player alive."""
    from agentzero.rl.reward import is_dead

    use = [i for i, r in enumerate(rows) if r.in_job and r.player is not None and r.camera_ok]
    of = np.array([rows[i].f for i in use])
    shown = frames.astype(np.int64)
    back = np.searchsorted(of, shown).clip(0, len(of) - 1)
    before = (back - 1).clip(0)
    at = np.where(np.abs(of[before] - shown) < np.abs(of[back] - shown), before, back)
    n = len(shown)
    out = {
        "feet": np.zeros((n, 3), np.float32),
        "view": np.zeros((n, 2), np.float32),
        "back": np.zeros((n, 3), np.float32),
        "ink": np.zeros(n, np.float32),
        "own": np.zeros(n, bool),
        "reach": np.zeros(n, np.float32),
        "spends": np.zeros(n, np.float32),
        "level": np.asarray(level, np.float32)[np.array(use)[at]],
        "errand": np.zeros(n, np.int8),
        "foes": np.full((n, MOST, 3), np.nan, np.float32),
        "kinds": np.full((n, MOST), -1, np.int8),
        "who": np.zeros((n, MOST), np.int64),
        "known": np.zeros((n, MOST), bool),
        "open": np.zeros((n, MOST), bool),
        "shot": np.zeros((n, MOST), bool),
        "idle": np.zeros((n, MOST), bool),
        "down": np.full((n, 4), np.nan, np.float32),
        "rise": np.full((n, 4), np.nan, np.float32),
        "aims": np.full((n, MOST, 3), np.nan, np.float32),
        "falls": np.full((n, FALLS, 3), np.nan, np.float32),
        "basket": np.full((n, 3), np.nan, np.float32),
        "held": np.zeros(n, bool),
        "goal": np.full((n, 3), np.nan, np.float32),
        "fit": (np.abs(of[at] - shown) <= 2),
    }
    falls, sight = Falls(), Sight(terrain)
    coming = np.asarray(coming, float)[np.array(use)[at]]
    for i in range(n):
        r = rows[use[at[i]]]
        me = r.player
        out["falls"][i] = falls.see(r)
        found = foes_of(r)
        known = sight.see(r, found)
        weapon = weapon_of(int(me.main))
        out["reach"][i], out["spends"][i] = weapon.reach, weapon.spends
        well = me.hp > 0 and not is_dead(r) and np.isfinite(out["level"][i])
        well = well and np.linalg.norm(r.camera_position - me.position) < PLAYS
        out["fit"][i] &= well and weapon.theirs
        if not out["fit"][i]:
            continue
        yaw, pitch, out["back"][i] = camera_of(r)
        out["feet"][i], out["view"][i] = me.position, (yaw, pitch)
        out["ink"][i], out["own"][i] = me.ink, me.under_feet == OWN_INK
        order = sorted(
            range(len(found)),
            key=lambda i: (not known[i], np.linalg.norm(found[i].position - me.position)),
        )[:MOST]
        found, known, worth = [found[i] for i in order], known[order], np.zeros(0, bool)
        lid = np.full(3, np.nan)
        if found:
            k, places = len(found), np.array([s.position for s in found], float)
            out["who"][i, :k] = [(s.record + 1 << 32) + s.activation for s in found]
            out["known"][i, :k] = known
            rise = rise_of([s for s, k in zip(found, known) if k], me.position)
            now = slice(i, i + 1)
            out["rise"][i] = rise
            left = let_go(out["feet"][now], rise[None], out["ink"][now], errand(r)[1], out["own"][now])
            bomb = (np.asarray(me.position, float), out["back"][i]) if np.isfinite(left[0]) else None
            aims, look, out["shot"][i, :k] = aims_of(found, r.attacks, bomb)
            worth = known & look
            out["foes"][i, :k], out["kinds"][i, :k] = places, [s.kind for s in found]
            out["aims"][i, :k] = aims
            out["idle"][i, :k] = [harmless(s) for s in found]
            lid = lid_over([s for s, k in zip(found, known) if k], me.position)
            out["down"][i] = down_of([s for s, k in zip(found, known) if k], me.position)
            out["open"][i, :k] = look & ~terrain.hides(me.position + (0, 1.2, 0), aims)
        goal, out["held"][i] = errand(r)
        if r.basket is not None:
            out["basket"][i] = r.basket
        if goal is not None:
            d = goal - me.position
            near = out["held"][i] or np.hypot(d[0], d[2]) < TO_EGG
            looks = abs(wrap(np.arctan2(d[0], d[2]) - yaw)) < OPEN_AT
            top = goal + (0, TALL if out["held"][i] else BODY, 0)
            if near and looks and not terrain.hides(r.camera_position, top[None])[0]:
                out["goal"][i], out["errand"][i] = goal, PUT if out["held"][i] else EGG
        dry = refuge(terrain, np.asarray(me.position, float), coming[i])
        if dry is not None:
            out["goal"][i], out["errand"][i] = dry, FLEE
        elif np.isfinite(out["down"][i, 0]):
            now = slice(i, i + 1)
            out["goal"][i] = behind(out["feet"][now], out["down"][now])[0]
            out["errand"][i] = REAR
        elif not out["errand"][i] and np.isfinite(lid[0]):
            out["goal"][i], out["errand"][i] = lid, LURE
        elif not out["errand"][i] and worth.any():
            out["goal"][i], out["errand"][i] = places[worth.argmax()], HUNT
        elif not out["errand"][i] and np.hypot(*(out["basket"][i] - out["feet"][i])[[0, 2]]) > HOME:
            out["goal"][i], out["errand"][i] = out["basket"][i], BACK
    return out


AGAIN = 6
"""Frames of film between two choices of a way."""
FILL = 0.33 / 30
"""The tank a frame of film under in one's own ink gives back."""


def ahead(film: dict, at: np.ndarray, frames: int, terrain: Terrain, pressed=None) -> dict[str, np.ndarray]:
    """What the rules would do from each moment ``at`` ``[N]`` of a game's film on, for
    ``frames`` frames (30 a second), the Salmonids moving as they did: ``turn`` (degrees a
    frame, left and up), ``stick`` (the camera's right and ahead; NaN where nothing is near
    enough to keep away from and no egg or basket in sight), ``fires``, ``dives``,
    ``puts`` (A) and ``throws`` (R), all ``[N, frames]``, and ``says`` ``[N]``: the film goes on that long. ``pressed`` ``[N]``: the frames A has been held.
    Of the Salmonids it is those known at the moment (:class:`Sight`) that they go by.
    The camera is theirs from the first frame on and the feet go where they say, so what
    the player did then does not show in them."""
    n = len(at)
    last = len(film["fit"]) - 1
    feet = film["feet"][at].astype(float)
    yaw, pitch = film["view"][at].astype(float).T
    back, ink = film["back"][at].astype(float), film["ink"][at].astype(float)
    under = np.zeros(n, bool)
    go, room = np.full(n, -1), np.zeros((n, WAYS))
    out = {
        "turn": np.zeros((n, frames, 2), np.float32),
        "stick": np.full((n, frames, 2), np.nan, np.float32),
        "fires": np.zeros((n, frames), bool),
        "dives": np.zeros((n, frames), bool),
        "puts": np.zeros((n, frames), bool),
        "throws": np.zeros((n, frames), bool),
    }
    each, threw = np.arange(n), np.zeros(n, bool)
    laying, lane = np.zeros(n, int), np.zeros(n)  # as Drill's
    rises = film.get("rise", np.full((last + 1, 4), np.nan))  # none in films from before
    goal, basket = film["goal"][at].astype(float), film["basket"][at].astype(float)
    held, errand = film["held"][at].copy(), film["errand"][at]
    wants, flees, rounds = errand > 0, errand == FLEE, errand == REAR
    turning = np.degrees(wrap(yaw - film["view"][np.maximum(at - 2, 0), 0])) * 15
    spin = np.where(np.abs(turning) > TURNS, np.sign(turning), 0.0)
    down = np.zeros(n, int) if pressed is None else np.minimum(pressed, PRESS).astype(int)
    known = np.where(film["known"][at], film["who"][at], -1)[:, None]
    for k in range(frames):
        t = np.minimum(at + 1 + k, last)
        of = (film["who"][t][..., None] == known).any(-1)
        foes = np.where(of[..., None], film["foes"][t].astype(float), np.nan)
        kinds, open_, shot = np.where(of, film["kinds"][t], -1), film["open"][t] & of, film["shot"][t]
        falls, aims = film["falls"][t].astype(float), film["aims"][t].astype(float)
        level = film["level"][t].astype(float)
        m = Moment(feet, foes, kinds, film["idle"][t], open_, shot, level, ink, falls)
        speed = np.where(under, SWIM, WALK)
        flat = np.hypot(*(goal - feet)[:, [0, 2]].T)
        got = (errand == EGG) & ~held & (flat < 0.8)  # an egg taken: on to the basket
        held, goal = held | got, np.where(got[:, None], basket, goal)
        if k % AGAIN == 0:
            lies = film["down"][t].astype(float)
            still = rounds & np.isfinite(lies[:, 0])
            goal = np.where(still[:, None], behind(feet, lies), goal)
            go = way_to_go(m, terrain, go, speed)
            room = free(terrain, feet, m.level)
            risk = danger(feet, m.harmful(), bodies(kinds), np.zeros((n, WAYS)), speed, falls)[:, 0]
            stop = np.where(held & ~flees & ~rounds, PUTS - 1.0, 0.3)
            for what, at_most in ((BACK, ABOUT), (LURE, UNDER), (HUNT, NEAR)):
                stop = np.where(errand == what, at_most, stop)
            under_one = under_it(feet, room, speed, falls) & ~flees[:, None]
            to = way_there(np.where(under_one, 0.0, room), feet, np.nan_to_num(goal), stop)
            to = np.where(np.isfinite(goal[:, 0]), to, -1)
            go = np.where(wants & (risk < CALM) | flees, to, go)
        if k == 0:  # they steer as long as they say, or not at all
            says = (risk >= CALM) | wants
        pick, far = m.nearest()
        there = pick >= 0
        faces = there | (wants & (errand != BACK) & np.isfinite(goal[:, 0]))
        target = np.where(there[:, None], aims[each, pick], goal + (0, BODY, 0))
        target = np.where(faces[:, None], target, feet)
        to_yaw, to_pitch = towards(back, feet, target)
        round_ = np.where(spin == 0, -1.0, spin) * math.radians(LOOK / TURN)  # none it knows of
        off_yaw = np.where(faces, on_round(wrap(to_yaw - yaw), spin), round_)
        off_pitch = np.where(faces, to_pitch - pitch, LEVEL - pitch)
        own = film["own"][at] & (np.hypot(*(feet - film["feet"][at])[:, [0, 2]].T) < 1.5)
        left = let_go(feet, rises[t].astype(float), ink, held, own)
        bombs, under_one = np.isfinite(left), inside(feet, falls)
        reaches = np.linalg.norm(target - feet, axis=1) < film["reach"][at] + reaches_over(kinds[each, pick])
        fights = there & (far < film["reach"][at]) & m.open[each, pick] & film["shot"][t][each, pick]
        does = wants & (errand != BACK) & np.isfinite(goal[:, 0])
        dry = (go < 0) | (room[each, go] >= GLIDES)
        lays = says & (go >= 0) & dry & ~bombs & (under_one | does & ~fights)
        there_ = feet + LANE * np.stack([_UNIT[go, 0], np.zeros(n), _UNIT[go, 1]], 1)
        ground = terrain.ground(there_[:, 0], there_[:, 2], feet[:, 1, None])
        there_[:, 1] = np.where(np.isfinite(ground), ground, feet[:, 1])
        to_yaw, to_pitch = towards(back, feet, there_)
        off_yaw = np.where(lays, wrap(to_yaw - yaw), off_yaw)
        off_pitch = np.where(lays, to_pitch - pitch, off_pitch)
        spin = np.sign(off_yaw)
        off = np.degrees(np.hypot(off_yaw, off_pitch))
        on = SPRAY * np.maximum(AT_LEAST, np.degrees(np.arctan2(BODY, far)))
        by = held & (np.hypot(*(basket - feet)[:, [0, 2]].T) < PUTS)
        down = np.where(by | (down > 0), down % PRESS_AGAIN + 1, 0)
        puts = by & (down <= PRESS)
        done = by & (down == PRESS)  # it is in
        held, goal = held & ~done, np.where(done[:, None], np.nan, goal)
        throws = bombs & (left <= HOLDS) & (ink >= CHARGE)
        under = dives(under, ink, far, own) | (own & under_one & dry) | (lays & (lane > 0))
        under = np.where(bombs, own & (left > 2 * HOLDS), under) & ~puts
        on = np.where((kinds[each, pick] == FLIPPER) & film["idle"][t][each, pick], PAINTS, on)
        fires = there & (off < on) & reaches & m.open[each, pick] & film["shot"][t][each, pick]
        fires = np.where(lays, (np.abs(off_yaw) < AHEAD_IS) & (lane <= 0) & (ink > LOW), fires)
        fires &= ~under & ~puts & ~bombs
        laying = np.where(lays & fires, laying + 1, 0)
        lane = np.where(lays, np.maximum(lane - np.where(under, SWIM, WALK) / 30, 0.0), 0.0)
        lane, laying = np.where(laying >= LAID, LANE, lane), np.where(laying >= LAID, 0, laying)
        step = np.radians(FASTEST) / 30
        d_yaw = np.clip(off_yaw * TURN / 30, -step, step)
        d_pitch = np.clip(off_pitch * TURN / 30, -step, step)
        side = yaw - _WAY[go]
        push = np.where(go[:, None] >= 0, np.stack([np.sin(side), np.cos(side)], 1), 0.0)
        out["stick"][:, k] = np.where(says[:, None], push, np.nan)
        out["turn"][:, k] = np.degrees(np.stack([d_yaw, d_pitch], 1))
        out["fires"][:, k], out["dives"][:, k], out["puts"][:, k] = fires, under, puts
        out["throws"][:, k] = throws
        yaw, pitch = yaw + d_yaw, pitch + d_pitch
        ink = np.clip(ink - film["spends"][at] * fires + FILL * under - COSTS * (threw & ~throws), 0, 1)
        threw = throws
        stride = np.where((go >= 0) & says, speed / 30, 0.0)
        stride = np.minimum(stride, room[each, go])
        room[each, go] -= stride
        feet = feet + stride[:, None] * np.stack([_UNIT[go, 0], np.zeros(n), _UNIT[go, 1]], 1)
        ground = terrain.ground(feet[:, 0], feet[:, 2], feet[:, 1, None])
        feet[:, 1] = np.where(np.isfinite(ground), ground, feet[:, 1])
    whole = film["fit"][np.minimum(at[:, None] + np.arange(frames + 1), last)].all(1)
    out["says"] = whole & (at + frames <= last)
    return out


def dives(now, ink, far, own):
    """Whether it is under to fill the tank: from :data:`LOW` to :data:`FULL`, with something
    near only to :data:`ENOUGH`; with nothing near and in its ``own`` ink, from
    :data:`TOP_UP` to :data:`BRIM`."""
    calm = own & (far > CLEAR)
    up_at = np.where(far < TOO_NEAR, ENOUGH, np.where(calm, BRIM, FULL))
    return np.where(now, ink < up_at, ink < np.where(calm, TOP_UP, LOW))


OWN_INK = 0
"""``under_feet`` of a state's player in ink of the own colour."""
