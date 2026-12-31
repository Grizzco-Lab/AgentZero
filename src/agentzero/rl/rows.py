"""The game's state as rows (``state.bin``, procon-rs ``gameplay_data::state``,
which documents every field and how far it is known).

The chains into the game's memory live only in the Rust reader, ``grizzco-lab
game-state --serve``; this module only decodes its bytes, by the sizes the file
header states, so a later version with more fields still reads. Unknown values
are the format's sentinels: NaN, :data:`UNKNOWN_I16` and so on.
"""

import struct
from dataclasses import dataclass, field

import numpy as np

MAGIC = b"GZST"
VERSION = 1
FLAG_IN_JOB = 1
FLAG_CAMERA = 2
UNKNOWN_COUNT = 0xFF
UNKNOWN_U8 = 0xFF
UNKNOWN_I16 = -32768
UNKNOWN_U16 = 0xFFFF
UNKNOWN_I32 = -(2**31)
UNKNOWN_U32 = 2**32 - 1

SALMONID_KINDS = (
    "SakelienStandard",  # Chum
    "SakelienLarge",  # Cohock
    "SakelienSmall",  # Smallfry
    "SakeFlyBagman",  # Snatcher
    "SakelienBomber",  # Steelhead
    "SakelienCupTwins",  # Flyfish
    "SakelienShield",  # Steel Head's scrapper kind and so on: the game's order
    "SakelienSnake",
    "SakelienTower",
    "Sakediver",
    "Sakerocket",
    "SakePillar",
    "SakeDolphin",
    "SakeArtillery",
    "SakeSaucer",
    "SakelienGolden",
    "SakelienGeyser",
    "Sakedozer",
    "SakeCarrier",
    "SakeCopter",
    "SakeBigMouth",
    "SakeBigMouthGold",
    "SakeShip",
    "SakelienGiant",
    "SakeRope",
    "SakeJaw",
    "SakeBigBalloon",
    "SakeGhost",
    "SakeBalloon",
    "SakeWheel",
    "Triple",
    "Random",
)
"""The game's pool order, which :attr:`Entity.kind` and a player's defeats by
kind index."""

TARGET_UNKNOWN = -128

SPAWNING_GROUNDS = 11
"""``Cop_Shakeup`` in the format's list of stages."""

SOCKEYE_STATION = 10
"""``Cop_Shakespiral``."""

LESSONS = 13
"""``Cop_Tutorial``: the game's own lessons, on Sockeye Station at normal tide's water,
whatever tide the rows say."""

GONE_FISSION_HYDROPLANT = 5
"""``Cop_Shakedent``."""

BONERATTLE_ARENA = 8
"""``Cop_Shakerail``."""

BASKETS = {
    SPAWNING_GROUNDS: ((-25.5, 18.1, 2.5), (27.0, 8.5, 19.5)),
    SOCKEYE_STATION: ((41.0, 15.5, 41.5), (-5.368, 5.5, 1.812)),
    LESSONS: ((41.0, 15.5, 41.5), (-5.368, 5.5, 1.812)),
    GONE_FISSION_HYDROPLANT: ((2.5, 9.0, 40.0), (0.0, 1.5, -24.0)),
    BONERATTLE_ARENA: ((0.0, 14.5, 0.0), (-62.5, 2.0, -37.0)),
}
"""A stage's baskets, at normal tide and on its low tide's layer, from its placement
file; the format has them all (``gameplay_data::state::baskets``)."""

WATER_LINES = {
    SPAWNING_GROUNDS: (6.5, 9.0, 15.0),
    SOCKEYE_STATION: (1.0, 5.8, 11.95),
    LESSONS: (5.8, 5.8, 5.8),
    GONE_FISSION_HYDROPLANT: (-1.0, 3.75, 7.0),
    BONERATTLE_ARENA: (-2.5, 3.5, 7.0),
}
"""A stage's water at low, normal and high tide, from its own files (Spawning Grounds'
and the lessons' seen in play)."""

TIDE_LOW = 0

PLAYER_FORMAT = struct.Struct(
    "<BBHHH 3f 9f 2f 3f 3f 3f f i I I i i H 5B 3h 32h"
)
"""A player record, in the order of ``gameplay_data::state::Player``."""

ENTITY_FORMAT = struct.Struct("<3f i H 4B H")
"""A Salmonid's or egg's first fields; a Salmonid goes on with its HP."""

ROW_HEAD = struct.Struct("<H 6B Q Q Q I i I h h")
"""The row's header up to the egg counts."""

ROW_ATTACKS_AT = 78
"""Where a row's header holds its count of attacks, in files that have them."""

SALMONID_TAIL = struct.Struct("<3f f B b b B 3f B B")
"""A Salmonid's later fields: forward, state time, behaviour's state, target, sub target,
flags, aim and shots left and right."""
SALMONID_TAIL_AT = 48
SALMONID_PROGRESS_AT = SALMONID_TAIL_AT + SALMONID_TAIL.size + 1 + 2 * 5 * 4 + 8 * 12
"""Where its progress is, past the count of its HP's receivers, five more of them with their
most, and eight weak points."""

ATTACK_FORMAT = struct.Struct("<B B H f 3f 3f 3f f i H")
"""An attack: kind, state, index, state time, position, a, b, r, generation, activation."""


@dataclass(frozen=True)
class Layout:
    """The sizes of a file's records, which it states itself."""

    file_header: int
    row_header: int
    camera: int
    player: int
    salmonid: int
    egg: int
    attack: int = 0  # 0: a file before attacks, whose rows have none


@dataclass
class Player:
    """A player; see ``gameplay_data::state::Player``."""

    slot: int
    main: int
    position: np.ndarray
    ink: float
    velocity: np.ndarray
    normal: np.ndarray
    aim: np.ndarray
    aim_pitch: float
    hp: int
    paint: int
    tick: int
    splatling_held: int
    splatling_firing: int
    motion: int
    under_feet: int
    in_enemy_ink: int
    surge_charge: int
    missile_lock: int
    alive: int
    power_eggs: int
    defeats: int
    boss_defeats: int
    defeats_by_kind: tuple[int, ...]


@dataclass
class Entity:
    """An active Salmonid or golden egg; (``record``, ``activation``) follows
    one for as long as it lives."""

    position: np.ndarray
    record: int
    kind: int
    state: int
    activation: int
    hp: tuple[int, ...] = ()
    hp_max: tuple[int, ...] = ()
    # A Salmonid's, from files that hold them (None otherwise)
    forward: np.ndarray | None = None
    state_time: float = float("nan")
    behaviour: int = UNKNOWN_U8
    target: int = TARGET_UNKNOWN  # -1 none
    sub_target: int = TARGET_UNKNOWN
    flags: int = UNKNOWN_U8  # bit 0: a Steelhead's bomb out
    aim: np.ndarray | None = None
    shots: tuple[int, int] = (UNKNOWN_U8, UNKNOWN_U8)
    progress: float = float("nan")  # the share of a Flipper-Flopper's ring that is painted


@dataclass
class Attack:
    """An object a Salmonid's attack is made of; (``kind``, ``index``, ``activation``)
    follows one. What ``a``, ``b``, ``r`` hold per kind is the table in
    ``gameplay_data::state``. NaN or 0xFF is unknown."""

    kind: int
    state: int
    index: int
    state_time: float
    position: np.ndarray
    a: np.ndarray
    b: np.ndarray
    r: float
    generation: int
    activation: int


@dataclass
class Row:
    """One row: the game at presented frame ``f``."""

    flags: int
    f: int
    t_ns: int
    read_start_ns: int
    read_ns: int
    wave: int
    timer_frames: int
    quota: int
    error_id: int
    egg_counts: tuple[tuple[int, int, int], ...]
    stage: int
    rotation: np.ndarray  # world to view, 3 x 3, rows
    camera_position: np.ndarray
    tan_half_fov: float
    aspect: float
    players: list[Player] | None
    salmonids: list[Entity] | None
    eggs: list[Entity] | None
    f_spread: int = 0
    raw: bytes = field(default=b"", repr=False)
    tide: int = UNKNOWN_U8
    event: int = UNKNOWN_I32
    attacks: list[Attack] | None = None  # none known: outside a job, or before the pools exist

    @property
    def player(self) -> Player | None:
        """The solo job's one player."""
        return self.players[0] if self.players else None

    @property
    def basket(self) -> np.ndarray:
        """The basket of this wave's tide."""
        normal, low = BASKETS.get(self.stage, BASKETS[SPAWNING_GROUNDS])
        return np.array(low if self.tide == TIDE_LOW else normal, np.float32)

    @property
    def water_line(self) -> float | None:
        """This wave's water, None with the tide or the stage's own water unknown."""
        lines = WATER_LINES.get(self.stage)
        return None if self.tide > 2 or lines is None else lines[self.tide]

    @property
    def in_job(self) -> bool:
        return bool(self.flags & FLAG_IN_JOB)

    @property
    def camera_ok(self) -> bool:
        return bool(self.flags & FLAG_CAMERA)


def parse_header(data: bytes) -> Layout:
    """A file's header; raises what it cannot read."""
    if len(data) < 64 or data[:4] != MAGIC:
        raise ValueError("no state log: wrong magic")
    version = struct.unpack_from("<I", data, 4)[0]
    if version != VERSION:
        raise ValueError(f"state log version {version}, this code reads {VERSION}")
    return Layout(*struct.unpack_from("<7H", data, 16))


def row_size(head: bytes) -> int:
    """A row's size from its first two bytes."""
    return struct.unpack_from("<H", head)[0]


def _floats(data: bytes, at: int, count: int) -> np.ndarray:
    return np.frombuffer(data, "<f4", count, at).copy()


def _player(data: bytes, at: int) -> Player:
    v = PLAYER_FORMAT.unpack_from(data, at)
    # slot, lifecycle, main, sub, special, position 3, basis 9, ink, ink_alt,
    # velocity 3, normal 3, aim 3, pitch, hp, paint, tick, held, firing, motion,
    # 5 u8, 3 i16, 32 i16
    return Player(
        slot=v[0],
        main=v[2],
        position=np.array(v[5:8], np.float32),
        ink=v[17],
        velocity=np.array(v[19:22], np.float32),
        normal=np.array(v[22:25], np.float32),
        aim=np.array(v[25:28], np.float32),
        aim_pitch=v[28],
        hp=v[29],
        paint=v[30],
        tick=v[31],
        splatling_held=v[32],
        splatling_firing=v[33],
        motion=v[34],
        under_feet=v[35],
        in_enemy_ink=v[36],
        surge_charge=v[37],
        missile_lock=v[38],
        alive=v[39],
        power_eggs=v[40],
        defeats=v[41],
        boss_defeats=v[42],
        defeats_by_kind=v[43:75],
    )


def _entity(data: bytes, at: int, with_hp: bool, size: int = 0) -> Entity:
    x, y, z, _, record, kind, state, _, _, activation = ENTITY_FORMAT.unpack_from(
        data, at
    )
    hp: tuple[int, ...] = ()
    hp_max: tuple[int, ...] = ()
    if with_hp:
        values = struct.unpack_from("<6i", data, at + ENTITY_FORMAT.size)
        hp, hp_max = values[:3], values[3:]
    entity = Entity(np.array((x, y, z), np.float32), record, kind, state, activation, hp, hp_max)
    if with_hp and size >= SALMONID_TAIL_AT + SALMONID_TAIL.size:
        v = SALMONID_TAIL.unpack_from(data, at + SALMONID_TAIL_AT)
        entity.forward = np.array(v[:3], np.float32)
        entity.state_time = v[3]
        entity.behaviour, entity.target, entity.sub_target, entity.flags = v[4], v[5], v[6], v[7]
        entity.aim = np.array(v[8:11], np.float32)
        entity.shots = (v[11], v[12])
    if with_hp and size >= SALMONID_PROGRESS_AT + 4:
        (entity.progress,) = struct.unpack_from("<f", data, at + SALMONID_PROGRESS_AT)
    return entity


def _attack(data: bytes, at: int) -> Attack:
    v = ATTACK_FORMAT.unpack_from(data, at)
    return Attack(
        kind=v[0],
        state=v[1],
        index=v[2],
        state_time=v[3],
        position=np.array(v[4:7], np.float32),
        a=np.array(v[7:10], np.float32),
        b=np.array(v[10:13], np.float32),
        r=v[13],
        generation=v[14],
        activation=v[15],
    )


def parse_row(data: bytes, layout: Layout) -> Row:
    """The row that ``data`` holds whole."""
    (size, _, flags, players, salmonids, eggs, f_spread, f, t_ns, read_start_ns,
     read_ns, timer_frames, error_id, wave, quota) = ROW_HEAD.unpack_from(data)
    at = ROW_HEAD.size
    counts = struct.unpack_from("<12h", data, at)
    egg_counts = tuple(tuple(counts[3 * i : 3 * i + 3]) for i in range(4))
    stage = data[at + 24]
    tide, event = UNKNOWN_U8, UNKNOWN_I32
    if layout.row_header >= at + 30:  # the file of an older reader has neither
        tide = data[at + 25]
        event = struct.unpack_from("<i", data, at + 26)[0]
    attacks = UNKNOWN_COUNT
    if layout.row_header > ROW_ATTACKS_AT and layout.attack > 0:
        attacks = data[ROW_ATTACKS_AT]
    at = layout.row_header
    camera = _floats(data, at, 16)
    at += layout.camera

    plist = None
    if players != UNKNOWN_COUNT:
        plist = [_player(data, at + i * layout.player) for i in range(players)]
        at += players * layout.player
    slist = None
    if salmonids != UNKNOWN_COUNT:
        slist = [_entity(data, at + i * layout.salmonid, True, layout.salmonid) for i in range(salmonids)]
        at += salmonids * layout.salmonid
    elist = None
    if eggs != UNKNOWN_COUNT:
        elist = [_entity(data, at + i * layout.egg, False) for i in range(eggs)]
        at += eggs * layout.egg
    alist = None
    if attacks != UNKNOWN_COUNT:
        alist = [_attack(data, at + i * layout.attack) for i in range(attacks)]
        at += attacks * layout.attack
    # A row may grow more at its end: its size says where the next begins
    if at > size:
        raise ValueError(f"a row of {size} bytes held {at}")
    return Row(
        flags=flags,
        f=f,
        t_ns=t_ns,
        read_start_ns=read_start_ns,
        read_ns=read_ns,
        wave=wave,
        timer_frames=timer_frames,
        quota=quota,
        error_id=error_id,
        egg_counts=egg_counts,
        stage=stage,
        rotation=camera[:9].reshape(3, 3),
        camera_position=camera[9:12],
        tan_half_fov=float(camera[14]),
        aspect=float(camera[15]),
        players=plist,
        salmonids=slist,
        eggs=elist,
        f_spread=f_spread,
        raw=bytes(data[:size]),
        tide=tide,
        event=event,
        attacks=alist,
    )
