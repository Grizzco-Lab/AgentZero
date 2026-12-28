"""From anywhere in the game into a solo job, by Flexlion's Scene Jumper
(``tools/emulator/new_job.py``'s path) with the picture checked before every
press that takes a line: the menu wraps round and a press off the path toggles
whatever it lands on, which is how Freefly once broke ZL. So nothing here counts
presses blindly: :func:`menu_cursor` reads the highlighted lines off the frame.

A job's seed and weapons are written into the next scene's setting just before the
press that jumps; that is the only thing ever written into the game. A job started from the Shoal or from a job's own scene is solo; from the Plaza
or the opening it has four players and a quota of 3. A job started from a job works
once: its death sets the communication error, and the next one from a job has the
dialog during its stage's view, whatever is pressed. So every job goes by the Shoal,
some seconds more, and no error comes.
"""

import time
from dataclasses import dataclass

import numpy as np

from agentzero.rl.console import Frames, Pad, State
from agentzero.rl.rows import SPAWNING_GROUNDS

LEFT_LINES = 9
RIGHT_LINES = 13
LINE_Y0, LINE_STEP = 134, 36
"""Lines of the menu at 1080p: centre of the first and the distance between."""
LEFT_X = (28, 280)
RIGHT_X = (292, 632)
BAND_ABOVE = (16, 10)
"""A highlighted line is a light band: rows above its text's, free of letters."""
BAND_MIN = 150.0
BAND_CONTRAST = 60.0
BAND_SD = 40.0

SCENE_JUMPER = 3
"""The Scene Jumper's line in the menu's first column."""
COOP_LINE = 2
SHOAL_LINE = 8
"""Lines of that section: Coop, and Lobby(Local/Lan), the Shoal."""

FRAMES_AFTER_A_PRESS = 4
STEADY_S = 0.15
PRESS_S = 0.10
RELEASE_S = 0.20
OPEN = ("r", "l")
TAKE = ("l",)
BACK = ("l_stick",)
DISMISS = ("a",)


def _band(gray: np.ndarray, x: tuple[int, int], lines: int) -> int | None:
    means, sds = [], []
    for i in range(lines):
        y = LINE_Y0 + LINE_STEP * i
        strip = gray[y - BAND_ABOVE[0] : y - BAND_ABOVE[1], x[0] : x[1]]
        means.append(strip.mean())
        sds.append(strip.std())
    best = int(np.argmax(means))
    if (
        means[best] >= BAND_MIN
        and means[best] - float(np.median(means)) >= BAND_CONTRAST
        and sds[best] <= BAND_SD
    ):
        return best
    return None


def menu_cursor(rgba: np.ndarray) -> tuple[int | None, int | None]:
    """A 1080p frame (``[H, W, 4]``) -> the highlighted line of the menu's first
    column and of its open section; ``(None, None)``: the menu is closed."""
    gray = rgba[:640, :640, :3].mean(2)
    left = _band(gray, LEFT_X, LEFT_LINES)
    if left is None:
        return None, None
    return left, _band(gray, RIGHT_X, RIGHT_LINES)


class ResetFailed(Exception):
    """The game did not come to a job in time: the caller restarts the emulator."""


class Stopped(Exception):
    """The run was told to stop: its STOP file or a signal."""


@dataclass
class Timing:
    """How long a reset took, for the logs."""

    menu_s: float = 0.0
    load_s: float = 0.0
    go_s: float = 0.0


@dataclass
class JobChoice:
    """What a job is to be, set before the jump that starts it (FINDINGS (d)): the
    seed, four words, and the weapon of all its rows. ``tag`` is the set it came from."""

    seed: list[int]
    weapon: int = 20040
    tag: str = "fresh"


def next_setting(memory) -> int:
    """``X(next)``, the next scene's job setting: rebuilt on a change of scene, so
    read just before each write."""

    def pointer(address: int) -> int:
        data = memory.read([[address, 8]])["bytes"][0]
        return int.from_bytes(data, "little") if data else 0

    scenes = pointer(pointer(SCENES_HOLDER))
    context = pointer(scenes + SCENE_NEXT) if scenes else 0
    return pointer(context + CONTEXT_SETTING) if context else 0


def write_choice(memory, choice: JobChoice) -> int:
    """The seed and the weapon ring into ``X(next)``; the number of ranges written.
    Nothing else of the game is ever written, and nothing during a job."""
    setting = next_setting(memory)
    if not setting:
        raise ResetFailed("no next scene's setting to write")
    ranges = [[setting + X_SEED, b"".join(w.to_bytes(4, "little") for w in choice.seed)]]
    for i in range(WEAPON_RING):
        at = setting + X_WEAPONS + i * WEAPON_ENTRY + WEAPON_ID_AT
        ranges.append([at, choice.weapon.to_bytes(4, "little")])
    ranges.append([setting + X_RING_HEAD, (0).to_bytes(4, "little")])
    ranges.append([setting + X_RING_COUNT, WEAPON_RING.to_bytes(4, "little")])
    memory.write(ranges)
    return len(ranges)


def job_seed(memory) -> list[int] | None:
    """The seed the job in play runs on, read at ``o + 0x50``."""
    data = memory.read([[SEED_HOLDER, 8]])["bytes"][0]
    holder = int.from_bytes(data, "little") if data else 0
    words = memory.read([[holder + SEED_AT, 16]])["bytes"][0] if holder else None
    return [int.from_bytes(words[i : i + 4], "little") for i in range(0, 16, 4)] if words else None


class Jumper:
    """Drives the menu by what the frames show."""

    def __init__(self, frames: Frames, pad: Pad, say=print):
        self.frames = frames
        self.pad = pad
        self.say = say
        self.stop_check = lambda: None
        """Called at every look: raises :class:`Stopped` when the run must stop."""

    def press(self, buttons: tuple[str, ...]) -> None:
        self.pad.menu(buttons)
        time.sleep(PRESS_S)
        self.pad.menu(())
        time.sleep(RELEASE_S)

    def cursor(self) -> tuple[int | None, int | None]:
        """The menu now, from a frame after any press's animation."""
        self.stop_check()
        number = self.frames.wait_newer(-1, 3.0)
        if number is None:
            raise ResetFailed("no frames")
        # A few presents on, so that the picture has any press before this look
        number = self.frames.wait_newer(number + FRAMES_AFTER_A_PRESS - 1, 3.0) or number
        slot = self.frames.slot_of(number)
        return menu_cursor(self.frames.ring[slot].copy())

    def open_section(self, deadline: float) -> None:
        """The menu open on the Scene Jumper's section."""
        while time.monotonic() < deadline:
            left, right = self.cursor()
            if left is None:
                self.press(OPEN)
            elif left != SCENE_JUMPER:
                if right is not None:
                    self.press(BACK)
                else:
                    self.press(("down",) if left < SCENE_JUMPER else ("up",))
            elif right is None:
                self.press(TAKE)
            else:
                return
            time.sleep(0.05)
        raise ResetFailed("the Scene Jumper did not open")

    def to_line(self, line: int, deadline: float) -> None:
        while time.monotonic() < deadline:
            left, right = self.cursor()
            if left != SCENE_JUMPER or right is None:
                self.open_section(deadline)
                continue
            if right == line:
                # Twice, so a line in mid-animation or a late press is never taken
                time.sleep(STEADY_S)
                if self.cursor() == (SCENE_JUMPER, line):
                    return
                continue
            self.press(("down",) if right < line else ("up",))
        raise ResetFailed(f"line {line} was not reached")

    def jump(self, line: int, patience_s: float = 15.0, before_take=lambda: None) -> None:
        """Takes ``line``, read off the picture right before the press, else raises."""
        deadline = time.monotonic() + patience_s
        self.open_section(deadline)
        self.to_line(line, deadline)
        read = self.cursor()
        if read != (SCENE_JUMPER, line):
            raise ResetFailed(f"the cursor went to {read} on its own, {line} wanted")
        before_take()
        self.press(TAKE)

    def close_menu(self, patience_s: float = 6.0) -> None:
        deadline = time.monotonic() + patience_s
        while time.monotonic() < deadline:
            if self.cursor()[0] is None:
                time.sleep(0.1)
                if self.cursor()[0] is None:
                    return
            self.press(BACK)
        raise ResetFailed("the menu did not close")


MOTIONS_OF_RESULT = frozenset({0x148})
"""``CoopResultFailure``."""

FLEXLION_CONFIG = "ryu-data/sdcard/flexlion3/config/flexlion3config_auto.json"
FLEXLION_ENABLED = frozenset(
    {"AutoSave Menu Config", "Change Boot Scene", "Custom Boot", "FX Crash Handler", "Menu Glowing"}
)
"""What must be switched on in Flexlion's saved settings, and nothing else."""
COOP_MAP = 11


def flexlion_changed(emulator_folder) -> str | None:
    """Why Flexlion's saved settings are not as they should be, else None."""
    import json

    try:
        saved = json.loads((emulator_folder / FLEXLION_CONFIG).read_text())
    except (OSError, ValueError) as error:
        return f"cannot read them: {error}"
    enabled = {
        name for name, v in saved.items() if isinstance(v, dict) and v.get("mIsEnabled")
    }
    if enabled != FLEXLION_ENABLED:
        return f"enabled {sorted(enabled ^ FLEXLION_ENABLED)} differ"
    if saved.get("Coop", {}).get("Map") != COOP_MAP:
        return f"Coop map {saved.get('Coop', {}).get('Map')}"
    return None


BOOT_SCENE = "Boot"
BOOT_FRAMES = 3000
"""The game's own name of a scene before its first change, and the frames after
which a game just booted has Flexlion's menu, with room at this speed."""
DIALOG_EVERY = 5
"""Tries of opening the menu between presses of A, only for a dialog that takes
R+L for nothing. A on the communication error's dialog sends the game to some other
scene (the Plaza, PlayerViewer, the Shooting Range were seen), which then counted as
a wrong jump: a jump is the way out of that dialog, as long as the menu opens."""

SHOAL_WAIT_S = 0.5
RETAKE_AFTER_S = 3.0
"""From the Shoal's scene to a Shoal that takes the next jump."""
JOB_WAIT_S = 45.0
GO_WAIT_S = 60.0
BOOT_WAIT_S = 90.0
DIALOG_AFTER_S = 20.0
JOB_ATTEMPTS = 4
ERROR_COMES_S = 1.0
"""How long after a job's end its error is waited for."""
JOBS_FROM_A_SHOAL = 1
"""Every job by the Shoal: about 24 s a reset, with no error ever. Two from each
Shoal gave 15 s and then a communication error, whose A sends the game on to some
other scene (DayChange, the Plaza), which costs more than it saved."""
SEED_HOLDER = 0x8506000 + 0x60487C8
SEED_AT = 0x50
SCENES_HOLDER = 0x8506000 + 0x5F351A0
SCENE_NEXT = 0xD8
CONTEXT_SETTING = 0x6690
X_SEED = 0x2E0
X_WEAPONS = 0xC0
WEAPON_ENTRY = 0x78
WEAPON_ID_AT = 0x70
WEAPON_RING = 4
X_RING_HEAD = 0xB4
X_RING_COUNT = 0xB8
"""A job's setting, ``seed-map-weapons/FINDINGS.md``: the next scene's context at
``s + 0xd8``, its setting there at ``+0x6690``, the seed and the ring of weapons."""
ENTRY_MOTIONS = frozenset({*range(312, 321), *range(191, 209)})
"""The stage's view, the wait for entry and the warp in (``CoopStageView*``,
``CoopWaitEntryCharge``, ``DokanWarp_Ar``, ``DokanWarp_Ed``)."""
SHOAL_SCENE = "LobbyLocal"
SOLO_SCENE = "Cop_"
SCENE_AFTER_ERROR = "LobbyCoop"
AFTER_NEUTRAL_S = 0.3


class Starter(Jumper):
    """A solo job from anywhere: :meth:`new_job`. ``game`` is ``new_job.py``'s
    ``Game`` (the scene and the job's memory, read only), ``state`` the rows."""

    def __init__(self, frames, pad, state: State, game, say=print):
        super().__init__(frames, pad, say)
        self.state = state
        self.game = game
        self.since_shoal = JOBS_FROM_A_SHOAL  # a console just up has been nowhere
        self.wrong_scenes = 0
        self.on_wrong_scene = lambda scene, line: None
        self.go_row = None
        self.seed = None
        self.choice: JobChoice | None = None
        self.writes_sent = 0
        self.seed_mismatches = 0

    def row(self):
        """The newest row, waiting a little for a present."""
        self.stop_check()
        for _ in range(200):
            row = self.state.row()
            if row is not None:
                return row
            time.sleep(0.005)
        raise ResetFailed("no presents")

    def open_section(self, deadline: float) -> None:
        tries = 0
        while time.monotonic() < deadline:
            left, right = self.cursor()
            if left is None:
                tries += 1
                # Never A in a game just booted, where it would play the opening on
                dialog = tries % DIALOG_EVERY == 0 and self.game.scene() != BOOT_SCENE
                self.press(DISMISS if dialog else OPEN)
                time.sleep(0.15)
            elif left != SCENE_JUMPER:
                if right is not None:
                    self.press(BACK)
                else:
                    self.press(("down",) if left < SCENE_JUMPER else ("up",))
            elif right is None:
                self.press(TAKE)
            else:
                return
        raise ResetFailed("the Scene Jumper did not open: a dialog that will not go, or no menu")

    def solo_origin(self) -> bool:
        return self.game.solo_from_here()

    def clear_error(self, wait: bool) -> None:
        """The second job in a row from a job's scene ends in the communication
        error when it fails: A clears its id at once, while the scene is still the
        job's, and the jump goes from there. Left standing, the id brings the dialog
        into the next job's stage view, whatever the route. A job from the Shoal
        ends without one."""
        deadline = time.monotonic() + (ERROR_COMES_S if wait else 0.0)
        row = self.row()
        while row.error_id == 0 and row.in_job and time.monotonic() < deadline:
            time.sleep(0.02)
            row = self.row()
        tries = 0
        while row.error_id != 0 and tries < 10:
            tries += 1
            self.press(DISMISS)
            row = self.row()
        if tries:
            self.say(f"the error cleared by A, {tries} presses, scene {self.game.scene_now()}")

    @staticmethod
    def good_scene(scene: str) -> bool:
        """A scene a jump of ours may land in."""
        return SOLO_SCENE in scene or SHOAL_SCENE in scene or SCENE_AFTER_ERROR in scene

    def wrong_scene(self, scene: str, line: int) -> None:
        """Counted and logged: a line we did not mean was taken."""
        self.wrong_scenes += 1
        self.say(f"WRONG SCENE {scene}, after taking line {line} ({self.wrong_scenes} so far), cursor now {self.cursor()}")
        self.on_wrong_scene(scene, line)

    def patience(self) -> float:
        """A game just booted takes long to show its menu."""
        return BOOT_WAIT_S if self.game.scene() == BOOT_SCENE else 20.0

    def by_the_shoal(self) -> None:
        self.say("to the Shoal, where a job is solo")
        origin = self.game.scene_now()
        self.jump(SHOAL_LINE, patience_s=self.patience())
        deadline = time.monotonic() + JOB_WAIT_S
        retake = time.monotonic() + RETAKE_AFTER_S
        counted = False
        while not self.game.scene_now() or SHOAL_SCENE not in self.game.scene_now():
            self.stop_check()
            if time.monotonic() >= deadline:
                raise ResetFailed("no Shoal")
            scene = self.game.scene_now()
            if scene and scene != origin and not self.good_scene(scene) and not counted:
                counted = True
                self.wrong_scene(scene, SHOAL_LINE)
                self.jump(SHOAL_LINE, patience_s=20.0)
            if time.monotonic() >= retake:
                # A press in a scene still loading goes nowhere (the Plaza the error
                # leaves it in, above all)
                retake = time.monotonic() + RETAKE_AFTER_S
                if self.cursor() == (SCENE_JUMPER, SHOAL_LINE):
                    self.say("the jump did not take: again")
                    self.press(TAKE)
            time.sleep(0.2)
        # The scene's name comes long before a Shoal that takes the next jump: its
        # player standing there, and a moment
        while True:
            row = self.row()
            p = row.player
            if p is not None and row.camera_ok and p.hp > 0 and p.motion != 0xFFFF:
                break
            if time.monotonic() >= deadline:
                raise ResetFailed("no player at the Shoal")
            time.sleep(0.1)
        time.sleep(SHOAL_WAIT_S)
        self.since_shoal = 0

    def new_job(self) -> Timing:
        """Into a solo job, up to GO, the menu closed by the picture. The row at
        GO comes back as :attr:`go_row`. Raises :class:`ResetFailed`."""
        timing = Timing()
        t0 = time.monotonic()
        # A game just booted: its menu comes some time after its first frames
        boot_deadline = t0 + BOOT_WAIT_S
        while self.game.starting() or (
            self.game.scene() == BOOT_SCENE and (self.game.frame() or 0) < BOOT_FRAMES
        ):
            self.stop_check()
            if time.monotonic() >= boot_deadline:
                raise ResetFailed("the game did not start")
            time.sleep(0.25)
        # The policy's last line must be gone before the menu is touched: its left
        # stick would move the cursor too
        self.pad.neutral()
        time.sleep(AFTER_NEUTRAL_S)
        # A restart of the emulator is the last resort, after every try of these
        last = None
        for attempt in range(JOB_ATTEMPTS):
            try:
                row = self._one_try(t0, timing)
            except ResetFailed as error:
                last = error
                self.say(f"try {attempt + 1} of {JOB_ATTEMPTS}: {error}")
                self.since_shoal = JOBS_FROM_A_SHOAL
                continue
            if row is not None:
                self.go_row = row
                return timing
            self.say(f"try {attempt + 1} of {JOB_ATTEMPTS}: a job that came to nothing")
            self.since_shoal = JOBS_FROM_A_SHOAL
        raise ResetFailed(f"no solo job in {JOB_ATTEMPTS} tries, the last: {last}")

    def _one_try(self, t0: float, timing: Timing):
        """One way into a job: the row of its hand-over, or None."""
        self.clear_error(wait=False)
        at_shoal = SHOAL_SCENE in (self.game.scene_now() or "")
        if not at_shoal and (self.since_shoal >= JOBS_FROM_A_SHOAL or not self.solo_origin()):
            self.by_the_shoal()
        before = self.game.job()
        origin = self.game.scene_now()
        self.jump(COOP_LINE, patience_s=20.0, before_take=self.write_job)
        timing.menu_s = time.monotonic() - t0
        t1 = time.monotonic()
        deadline = t1 + JOB_WAIT_S
        retake = t1 + RETAKE_AFTER_S
        while True:
            self.stop_check()
            if time.monotonic() >= deadline:
                raise ResetFailed("no job came")
            scene = self.game.scene_now()
            if scene and scene != origin and not self.good_scene(scene):
                self.wrong_scene(scene, COOP_LINE)
                return None
            job = self.game.job()
            if job and job != before:
                break
            if not job:
                before = 0
            if time.monotonic() >= retake:
                # A press in a scene still loading goes nowhere; the picture says
                # the cursor still stands on the line
                retake = time.monotonic() + RETAKE_AFTER_S
                if self.cursor() == (SCENE_JUMPER, COOP_LINE):
                    self.say("the jump did not take: again")
                    self.write_job()
                    self.press(TAKE)
            time.sleep(0.1)
        self.since_shoal += 1
        return self._to_go(t1, timing)

    def write_job(self) -> None:
        """This job's seed and weapons, just before the press that jumps."""
        if self.choice is not None:
            self.writes_sent += write_choice(self.game.memory, self.choice)

    def _to_go(self, t1: float, timing: Timing):
        """From a new job's memory to GO; None for a job that came to nothing: the
        error's dialog, or more than one player."""
        deadline = t1 + JOB_WAIT_S
        while True:
            row = self.row()
            if row.in_job and row.player is not None and row.quota > 0:
                break
            if time.monotonic() >= deadline:
                raise ResetFailed("the job's player did not come")
            time.sleep(0.05)
        timing.load_s = time.monotonic() - t1
        if len(row.players) != 1:
            self.say(f"{len(row.players)} players: not solo")
            return None
        if row.stage != SPAWNING_GROUNDS or SOLO_SCENE not in (self.game.scene_now() or ""):
            self.say(f"a job on stage {row.stage} in {self.game.scene_now()}: not ours")
            return None
        t2 = time.monotonic()
        self.close_menu(patience_s=30.0)
        deadline = t2 + DIALOG_AFTER_S
        # The hand-over: not at GO but as soon as the player can act, the seconds
        # before it being worth inking walls and ground in
        while True:
            row = self.row()
            # A dialog in the stage's view shows only as no hand-over in the time
            # one takes: its id may be 0, or an old one
            p = row.player
            if (
                row.wave == 0
                and p is not None
                and p.motion not in ENTRY_MOTIONS
                and p.motion != 0xFFFF
                and p.hp > 0
                and 0 < row.timer_frames <= 6000
            ):
                break
            if time.monotonic() >= deadline:
                self.say(
                    f"no hand-over: wave {row.wave}, timer {row.timer_frames}, quota {row.quota}, "
                    f"error {row.error_id}, in job {row.in_job}, motion {p.motion if p else None}, "
                    f"scene {self.game.scene_now()}"
                )
                return None
            time.sleep(0.01)
        # By the picture again: the frames the policy reads must be clean
        self.close_menu(patience_s=5.0)
        timing.go_s = time.monotonic() - t2
        self.seed = job_seed(self.game.memory)
        if self.choice is not None and self.seed != self.choice.seed:
            # Never a job on a seed we did not choose
            self.seed_mismatches += 1
            self.say(f"seed {self.seed} in the job, {self.choice.seed} written")
            return None
        return row


TIDE_SALT = 0xF7D5FEBD
TIDE_WEIGHTS = (1, 3, 1)
TIDE_HIGH = 2
WAVES = 3
EVENTS = (
    "none",
    "glowflies",
    "goldie_seeking",
    "griller",
    "mothership",
    "fog",
    "cohock_charge",
    "giant_tornado",
    "mudmouth",
)
"""The night events in the order the game draws them."""
EVENTS_FROM_HAZARD = 40.0
"""Percent: below it every wave is by day; from it on each event has a weight of 1, a day 24."""
NEVER_LOW = frozenset({1, 2, 3, 8})
"""The events that no low tide is drawn for."""


def waves_of(seed: list[int], hazard: float = 0.0) -> list[tuple[int, int]]:
    """Each wave's water (low 0, normal 1, high 2) and night event (:data:`EVENTS`) as the game's selector
    draws them from a seed at a hazard, percent: one draw for each event that has a weight, never the last
    wave's again, then the tide's. At the lowest hazard it agreed with 197 of 197 jobs' first waves, at 100
    with 10 of 10; the later waves' events rest on the same draw and are not checked."""
    mask = 0xFFFFFFFF
    first = seed[0] ^ ((seed[0] << 11) & mask)
    value = (((seed[3] >> 19) ^ (first >> 8) ^ seed[3] ^ first) + TIDE_SALT) & mask
    state = []
    for i in range(4):
        value = (((value ^ (value >> 30)) * 0x6C078965) + i + 1) & mask
        state.append(value)

    def draw() -> int:
        a, b, c, d = state
        t = (a ^ (a << 11)) & mask
        r = ((t >> 8) ^ (d >> 19) ^ t ^ d) & mask
        state[:] = [b, c, d, r]
        return r

    def pick(weights) -> int:
        picked = total = 0
        for index, weight in enumerate(weights):
            if weight:
                total += weight
                if (total * draw()) >> 32 < weight:
                    picked = index
        return picked

    events = (24,) + (1,) * 8 if hazard >= EVENTS_FROM_HAZARD else (1,) + (0,) * 8
    waves, event = [], 0
    for _wave in range(WAVES):
        event = pick([0 if index and index == event else w for index, w in enumerate(events)])
        tides = (0, *TIDE_WEIGHTS[1:]) if event in NEVER_LOW else TIDE_WEIGHTS
        waves.append((pick(tides), event))
    return waves


def tides_of(seed: list[int]) -> list[int]:
    """Each wave's water at the lowest hazard (:func:`waves_of`)."""
    return [tide for tide, _event in waves_of(seed)]


def high_tide_seed(rng, hazard: float = 0.0) -> list[int]:
    """A fresh seed with all its waves at high tide by day: about 1 in 125 at the lowest hazard."""
    while True:
        seed = [int(v) for v in rng.integers(1, 2**32, 4)]
        if all(wave == (TIDE_HIGH, 0) for wave in waves_of(seed, hazard)):
            return seed
