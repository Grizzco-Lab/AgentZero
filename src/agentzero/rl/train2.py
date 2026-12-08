"""The run of ev13's own weights with the game's state (``python -m agentzero.rl.train2``):
a position every 6 presents, 10 a game second; frames 0, 1, 2 of the chosen chunk sent at 30
Hz; the learner during the resets. See :mod:`agentzero.rl.policy2`, :mod:`agentzero.rl.sac2`.
Everything else, the console, resets, seeds by the write op, job folders, STOP and resume, is
:mod:`agentzero.rl.train`'s. A ``STOP`` file in ``--out`` saves and ends at the job's end.
"""

import argparse
import json
import time
from collections import Counter, deque
from pathlib import Path

import numpy as np
import torch

from agentzero.rl import console as C
from agentzero.rl import jobs as J
from agentzero.rl import reset as R
from agentzero.rl import reward as W
from agentzero.rl import state as S
from agentzero.rl import train as T
from agentzero.rl import vision as V
from agentzero.rl.driver2 import BUTTON_FLIP, BUTTONS, CONTINUOUS, FRAMES_PER_POSITION, Driver2
from agentzero.rl.noise import Exploration
from agentzero.rl.policy2 import weapon_expert
from agentzero.rl.replay2 import CONTEXT, Mixed, Replay2
from agentzero.rl.sac2 import Sac2, Sac2Config, camera_coord

STOP = "STOP"
NOISED = ("train", "rule")
"""The modes whose frames carry the exploration's noise."""
"""A file of this name in the run folder: save, then end at the job's end."""

FRAMES_A_ROW = 2
FRAMES_PER_DECISION = FRAMES_A_ROW * FRAMES_PER_POSITION
STICK_NOISE = 0.7
CAMERA_NOISE = 0.07
"""In the squared mapping's numbers, std of the pink noise."""
GYRO_LSB = 0.07
GYRO_FULL = 400.0


class Learner2(T.Learner):
    def __init__(self, sac, replay, args, metrics, rng, tok):
        self.tok = tok
        super().__init__(sac, replay, args, metrics, rng)

    def _run(self) -> None:
        a = self.args
        while not self.closing:
            self.idle.set()
            self.go.wait()
            self.idle.clear()
            while self.go.is_set() and not self.closing:
                if (
                    self.replay.size < a.learn_after
                    or self.sac.steps >= a.utd * self.replay.size
                    or self.replay.size < 2 * a.critic_batch + 100
                ):
                    time.sleep(0.05)
                    continue
                self.window.append(self.sac.update(self.replay, self.tok, self.rng))
                if len(self.window) >= 100:
                    self.flush()


class Loop2(T.Loop):
    def __init__(self, args):  # noqa: the parent's makes the first loop's parts
        self.args = args
        self.out = args.out
        self.out.mkdir(parents=True, exist_ok=True)
        self.device = args.device
        self.rng = np.random.default_rng(args.seed)
        torch.manual_seed(args.seed)
        self.vision = None
        self.world = None  # a stage's height map, Loop3's
        pca = torch.load(args.pca, weights_only=True)
        self.pca = V.Pca(pca, self.device)
        self.driver = self.make_driver()
        self.plain_left = 0
        self.model_config = None
        config = Sac2Config(lr_old=args.lr_old, lr_new=args.lr_new, kl_target=args.kl_target, n_step=args.n_step)
        self.sac = self.make_sac(config)
        self.sac.indices = self.driver.indices
        self.replay = Replay2(args.replay, args.capacity, 512, (V.TOKENS, pca["basis"].shape[1]), self.context())
        self.metrics_file = open(self.out / "metrics.jsonl", "a", buffering=1)
        self.episodes_file = open(self.out / "episodes.jsonl", "a", buffering=1)
        person = None
        if args.person_replay:
            vision = (V.TOKENS, pca["basis"].shape[1])
            person = Replay2(args.person_replay, args.person_capacity, 512, vision, self.context())
        mixed = Mixed(self.replay, self.shares(person, pca))
        self.learner = Learner2(self.sac, mixed, args, self.metric, np.random.default_rng(args.seed + 1), self.tok)
        self.live = T.Live(self.out.parent / "live.json", self.out.name)
        self.explore = Exploration(CONTINUOUS, len(BUTTONS), self.rng)
        self.steps = 0
        self.episodes = 0
        self.resets = 0
        self.jobs = 0
        self.started = time.time()
        self.seconds_before = 0.0
        self.crashes: list[float] = []
        self.stuck: list[float] = []
        self.xid_counted = 0
        self.evals: list[dict] = []
        self.best = -1e9
        self.next_eval = args.eval_every
        self.next_save = time.monotonic() + T.SAVE_EVERY_S
        self.raw_tokens = None
        self.sweep_at = 0
        self.sweep_seeds = json.loads(args.sweep_seeds.read_text())
        self.taught = None  # the teacher this run's weights took on, once
        if args.resume and (self.out / "resume.pt").exists():
            self.load()
        if args.teacher:
            self.take_teacher()
        if person is not None:
            self.say(f"the person's {person.size} positions, {args.person_share:.0%} of each batch")
        paths = C.Paths(
            procon=args.procon,
            lab=args.lab,
            proxy=args.proxy,
            logs=self.out / "console",
            lab_frames=C.E / "frames-lab.sock",
            resolution_scale=args.resolution_scale,
            emulator=args.emulator_build,
            textures=args.textures,
            vsync=args.vsync_mode,
        )
        self.jobs_dir = J.prepare(self.out / "jobs", args.replay.parent / f"{self.out.name}-jobs")
        self.store = J.VideoStore(
            self.jobs_dir,
            args.video_root,
            self.out.name,
            self.out / "budget.json",
            args.video_gb,
            args.video_floor_gb,
            self.say,
        )
        self.choice = None
        self.env = T.Environment(paths, args.procon, self.say)
        self.env.stop_check = self.stop_check
        self.env.on_wrong_scene = self.wrong_scene
        self.signalled = False
        import signal

        for number in (signal.SIGTERM, signal.SIGINT, signal.SIGHUP):
            signal.signal(number, self.on_signal)
        self.watch = T.Watch(time.strftime("%Y-%m-%d %H:%M:%S"))
        self.learner.env_steps = self.steps

    def seeds_to_sweep(self) -> int:
        """How many of the seeds a row goes over."""
        return len(self.sweep_seeds)

    def make_driver(self) -> Driver2:
        return Driver2(self.args.prior, self.device, self.rng)

    def context(self) -> int:
        """Positions of its job a replay's place needs behind it: a window's."""
        return CONTEXT

    def best_state(self) -> dict:
        return self.driver.policy.state_for_save()

    def make_sac(self, config: Sac2Config) -> Sac2:
        return Sac2(self.driver.policy, config, self.device)

    def shares(self, person: Replay2 | None, pca: dict) -> list:
        """The other replays of each batch, with their shares."""
        return [(person, self.args.person_share)]

    def keep_in(self, mode: str) -> Replay2 | None:
        return self.replay if mode == "train" or self.args.keep_plain else None

    def row_after(self, f: int):
        """The next row after this frame, as soon as the reader has it."""
        deadline = time.monotonic() + T.NO_FRAME_S
        while time.monotonic() < deadline:
            row = self.env.state.row()
            if row is not None and row.f > f:
                return row
            time.sleep(0.0005)
        raise T.Crash(f"no row for {T.NO_FRAME_S} s")

    def look_every(self, mode: str) -> int:
        """Presents between the loop's looks at the game."""
        return FRAMES_A_ROW

    def frame_of(self, mode: str, row, j: int) -> tuple:
        """The frame to send at this look: what :meth:`act` takes."""
        return self.steer(mode, row, *self.driver.frame_action(j))

    def position_extra(self) -> dict:
        """A run's own columns of a position."""
        return {}

    def shown(self, events: dict) -> dict:
        """Events as the rows and the overlay show them: what trains."""
        return events

    def steer(self, mode: str, row, plain: np.ndarray, pressed: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """The policy's frame before the noise: another hand may take it."""
        return plain, pressed

    def job_mode(self) -> str:
        return "plain" if self.args.plain else "train"

    def job_done(self, mode: str, result: dict) -> None:
        """After a job counted in the run."""

    def before_jobs(self) -> None:
        """Once, when the jobs begin."""

    def extra_state(self) -> dict:
        return {}

    def load_extra(self, state: dict) -> None:
        """What :meth:`extra_state` saved."""

    def tok(self, z: torch.Tensor) -> torch.Tensor:
        """The reader's tokens ``[B, 32, 512]`` back from their PCA numbers."""
        p = self.pca
        return ((z * p.pca_scale) @ p.pca_basis.T + p.pca_mean)[:, 1:]

    @torch.no_grad()
    def warm_up(self) -> None:
        frame = V.to_small(np.zeros((C.HEIGHT, C.WIDTH, 4), np.uint8), self.device)
        self.driver.position(torch.stack([frame] * 3), S.empty(), 20040, 0)
        self.pca.compress(self.driver.raw)
        self.driver.frame_action(0)
        self.driver.start()

    def save(self) -> None:
        was_on = self.learner.go.is_set()
        self.learner.go.clear()
        self.learner.idle.wait(5.0)
        self.replay.save()
        state = {
            "sac": self.sac.state(),
            "rng": self.rng.bit_generator.state,
            "steps": self.steps,
            "episodes": self.episodes,
            "resets": self.resets,
            "jobs": self.jobs,
            "seconds": self.seconds_before + time.time() - self.started,
            "evals": self.evals,
            "best": self.best,
            "next_eval": self.next_eval,
            "sweep_at": self.sweep_at,
            "taught": self.taught,
            **self.extra_state(),
        }
        temp = self.out / "resume.pt.tmp"
        torch.save(state, temp)
        temp.replace(self.out / "resume.pt")
        T.write_atomic(
            self.out / "resume.json",
            json.dumps({"step": self.steps, "episodes": self.episodes, "updates": self.sac.steps}),
        )
        if was_on:
            self.learner.go.set()

    def load(self) -> None:
        state = torch.load(self.out / "resume.pt", map_location=self.device, weights_only=False)
        self.sac.load(state["sac"])
        self.rng.bit_generator.state = state["rng"]
        self.steps, self.episodes = state["steps"], state["episodes"]
        self.resets, self.jobs = state["resets"], state["jobs"]
        self.seconds_before = state["seconds"]
        self.evals, self.best = state["evals"], state["best"]
        self.next_eval, self.sweep_at = state["next_eval"], state["sweep_at"]
        self.taught = state.get("taught")
        self.load_extra(state)
        self.say(f"resumed at step {self.steps}, job {self.jobs}, {self.sac.steps} updates")

    def take_teacher(self) -> None:
        """The KL's copy is the teacher; this run's weights become it the first time only,
        afterwards they are what the run made of them."""
        policy = self.driver.policy
        saved = torch.load(self.args.teacher, map_location=self.device, weights_only=True)
        policy.teach(saved)
        if self.taught != str(self.args.teacher):
            policy.load_state_dict(saved, strict=False)
            self.taught = str(self.args.teacher)
            self.say(f"taught by {self.args.teacher}")

    def next_choice(self, mode: str, fixed: bool = False) -> R.JobChoice:
        """An evaluation's seeds rotate over the sweep's 12; else as the first loop's."""
        if mode == "eval":
            seed = self.sweep_seeds[self.sweep_at % self.seeds_to_sweep()]
            self.sweep_at += 1
            return R.JobChoice(seed, self.args.weapon, "sweep")
        return super().next_choice(mode, fixed)

    def act(self, mode: str, plain: np.ndarray, pressed: np.ndarray, noise, uniform):
        """A frame's numbers with this position's noise; a :class:`C.Action`, and what the
        critic reads of it."""
        lx, ly = (plain[0] - T.STICK_REST[0][0]) / T.STICK_FULL, (plain[1] - T.STICK_REST[0][1]) / T.STICK_FULL
        yaw, pitch = float(plain[2]), float(plain[3])
        if mode in NOISED:
            lx = float(np.tanh(np.arctanh(np.clip(lx, -0.999, 0.999)) + STICK_NOISE * noise[0]))
            ly = float(np.tanh(np.arctanh(np.clip(ly, -0.999, 0.999)) + STICK_NOISE * noise[1]))
            root = lambda d: float(np.sign(d) * np.sqrt(min(abs(d) / GYRO_FULL, 1.0)))
            back = lambda a: float(np.sign(a) * min(a * a, 1.0) * GYRO_FULL)
            yaw = back(root(yaw) + CAMERA_NOISE * noise[2])
            pitch = back(root(pitch) + CAMERA_NOISE * noise[3])
            pressed = np.where(uniform > BUTTON_FLIP, True, np.where(uniform < 1 - BUTTON_FLIP, False, pressed))
        yaw, pitch = float(np.clip(yaw, -GYRO_FULL, GYRO_FULL)), float(np.clip(pitch, -GYRO_FULL, GYRO_FULL))
        gyro = T.GYRO_REST + np.array((0.0, pitch / GYRO_LSB, yaw / GYRO_LSB))
        stick = lambda rest, a: int(np.clip(rest + a * T.STICK_FULL, 0, 4095))
        action = C.Action(
            buttons=[name for name, on in zip(BUTTONS, pressed) if on],
            left_stick=(stick(T.STICK_REST[0][0], lx), stick(T.STICK_REST[0][1], ly)),
            gyro=tuple(int(v) for v in np.rint(gyro)),
        )
        coord = np.array(
            (
                np.clip(lx, -1, 1),
                np.clip(ly, -1, 1),
                float(camera_coord(torch.tensor(yaw))),
                float(camera_coord(torch.tensor(pitch))),
            ),
            np.float32,
        )
        return action, coord, pressed

    def episode(self, mode: str, log: J.JobLog) -> dict:
        env, frames = self.env, self.env.frames
        go = env.starter.go_row
        self.driver.start()
        measures = J.Measures(BUTTONS)
        volley = W.Volley()
        ink = W.InkLedger()
        escapes = W.Escapes()
        tracks = S.Tracks()
        attack_seen: Counter = Counter()
        live = self.live
        live.phase = mode
        live.go_t = None
        live.reward = 0.0
        live.totals = {"eggs": 0, "kills": 0, "damage": 0.0}
        live.events.clear()
        live.wave = 0
        totals: Counter = Counter()  # the table's own numbers
        earned: Counter = Counter()  # what trains: the same, as this run weighs them
        pending = 0.0
        pending_parts = np.zeros(len(W.GROUP_NAMES), np.float32)
        store = self.keep_in(mode)
        look_every = self.look_every(mode)
        row_first = look_every < FRAMES_A_ROW
        next_small = 0
        last_throw = None
        threw = lambda r: last_throw is not None and r.f - last_throw <= W.TABLE.threw_within_frames
        row_before = None
        previous = None  # the last position's row of the replay, waiting for its reward
        press_now = np.zeros(len(BUTTONS), bool)
        coords: list = []
        presses: list = []
        stick_now = 0.0
        number = max(frames.wait_newer(-1, T.NO_FRAME_S) or 0, go.f)
        next_position = number
        go_f, go_t = None, None
        seen = 0
        positions = 0
        small: deque = deque(maxlen=3)
        gaps, latencies, position_ms = [], [], []
        cleared, died = False, False
        first_wave_banked = 0
        ended = "cap"
        row = go
        j = FRAMES_PER_POSITION
        noise, uniform = None, None
        speed_at = (time.monotonic(), go.f)
        stop_seen = None
        looks = 0
        while True:
            if row_first:
                # The row as it comes and its line at once, ahead of everything: the picture
                # comes about 1.5 presents after the row, and the rest of a look takes some ms
                row = self.row_after(row.f)
                t_pick = time.monotonic()
                n = number = max(frames.numbers[frames.newest], number)
                plain, pressed = self.frame_of(mode, row, j)
                sent = self.act(mode, plain, pressed, noise, uniform)
                env.pad.send(sent[0])
            else:
                n = frames.wait_newer(number + look_every - 1, T.NO_FRAME_S)
                if n is None:
                    raise T.Crash(f"no frame for {T.NO_FRAME_S} s")
                t_pick = time.monotonic()
                number = n
                row = self.fresh_row(n)
            log.row(row)
            looks += 1
            gaps.append(row.f - n)
            measures.row(row)
            tracks.update(row)
            for a in row.attacks or ():
                attack_seen[str(a.kind)] += 1
            if go_f is None and row.wave == 0 and 0 < row.timer_frames < 6000:
                go_f, go_t = row.f, row.t_ns
                live.go_t = time.monotonic()
            if n >= next_small:  # 30 a second, as training's frames, however often it looks
                small.append(V.to_small(frames.pixels(n), self.device))
                next_small = n + FRAMES_A_ROW
            if row_before is not None:
                events = W.step(row_before, row, zr=bool(press_now[0]), stick=stick_now, threw=threw(row))
                paid = volley.update(row)
                if paid:
                    events["volley_survived"] = paid
                wasted = ink.update(row_before, row)
                if wasted:
                    events["ink_wasted"] = wasted
                escaped = escapes.update(row_before, row)
                if escaped:
                    events["danger_escaped"] = escaped
                pending += sum(events.values())
                pending_parts += W.parts_of(events)
                totals.update(events)
                shown = self.shown(events)
                earned.update(shown)
                live.reward += sum(shown.values())
                for name, value in shown.items():
                    if abs(value) >= T.EVENT_SHOWN:
                        live.note(name, value)
            row_before = row
            p = row.player
            if p is not None:
                live.wave = max(row.wave, 0)
                live.totals = {
                    "eggs": max(row.egg_counts[0][2], 0),
                    "kills": max(p.defeats, 0),
                    "damage": round(totals.get("damage", 0.0) / W.TABLE.damage_per_hp / 10.0, 1),
                }
            now = time.monotonic()
            if now - speed_at[0] >= 1.0:
                live.speed_x = (row.f - speed_at[1]) / (now - speed_at[0]) / 60.0
                live.steps_per_s = live.speed_x * 60.0 / FRAMES_PER_DECISION
                speed_at = (now, row.f)

            if row.wave == 0:
                first_wave_banked = max(first_wave_banked, row.egg_counts[0][1])
                if row.timer_frames == 0 and row.egg_counts[0][1] >= row.quota > 0 and not W.is_dead(row):
                    cleared = True
            done = None
            if W.is_dead(row):
                died = True
                done = "dead"
            elif not row.in_job or p is None:
                done = "job gone"
            elif p.motion in R.MOTIONS_OF_RESULT:
                done = "result"
            elif row.wave >= 2 and row.timer_frames == -1:
                done = "clear"
            elif row.f - go.f > T.EPISODE_FRAMES:
                done = "cap"
            if self.watch.why_stop or self.watch.why_wait:
                done = done or "watch"
            if looks % 16 == 0:
                if self.signalled:
                    done = done or "stop"
                elif (self.out / STOP).exists():
                    stop_seen = stop_seen or now
                    if now - stop_seen >= T.STOP_PATIENCE_S:
                        done = done or "stop"

            if n >= next_position or done:
                # The position that ends: its action as sent, its reward
                if previous is not None and coords:
                    previous["continuous"] = np.mean(coords, 0)
                    previous["buttons"] = np.mean(presses, 0) >= 0.5
                    previous["reward"] = pending
                    previous["parts"] = pending_parts
                    previous["terminal"] = died
                    previous["last"] = False
                    if store is not None:
                        store.add(previous)
                        if store is self.replay:
                            self.steps += 1
                            self.learner.env_steps = self.steps
                    positions += 1
                pending = 0.0
                pending_parts = np.zeros(len(W.GROUP_NAMES), np.float32)
                if done:
                    ended = done
                    break
                t_position = time.monotonic()
                tokens = S.encode(row, tracks, volley.features(row.f), self.world)
                stack = list(small)
                while len(stack) < 3:
                    stack.insert(0, stack[0])
                main = p.main if p.main != 0xFFFF else self.args.weapon
                frozen = self.driver.position(torch.stack(stack), tokens, main, n // FRAMES_A_ROW)
                vision = self.pca.compress(self.driver.raw).half().cpu().numpy()
                previous = {
                    "token": self.driver.token.half().cpu().numpy(),
                    "vision": vision,
                    "players": tokens.players,
                    "motions": tokens.motions,
                    "player_mask": tokens.player_mask,
                    "salmonids": tokens.salmonids,
                    "kinds": tokens.kinds,
                    "eggs": tokens.eggs,
                    "egg_mask": tokens.egg_mask,
                    "attack_numbers": tokens.attacks,
                    "attack_mask": tokens.attack_mask,
                    "attack_kinds": tokens.attack_kinds,
                    "attack_states": tokens.attack_states,
                    "salmonid_extra": tokens.salmonid_extra,
                    "behaviours": tokens.behaviours,
                    "terrain": tokens.terrain,
                    "weapon": weapon_expert(self.driver.policy.base, main),
                    "seen": seen,
                    "scores": frozen["scores"],
                    "plans": frozen["plans"],
                    "ev13_buttons": frozen["buttons"],
                    "pushed": frozen["pushed"],
                    **self.position_extra(),
                }
                seen += 1
                coords, presses = [], []
                noise, uniform = self.explore.next()
                j = 0
                next_position = n + FRAMES_PER_DECISION
                position_ms.append((time.monotonic() - t_position) * 1000)

            if j < FRAMES_PER_POSITION or row_first:
                if row_first:
                    action, coord, pressed = sent
                else:
                    plain, pressed = self.frame_of(mode, row, j)
                    action, coord, pressed = self.act(mode, plain, pressed, noise, uniform)
                    env.pad.send(action)
                log.action(row, action, mode)
                measures.action(pressed, look_every)
                coords.append(coord)
                presses.append(pressed)
                press_now = pressed
                if pressed[BUTTONS.index("r")]:
                    last_throw = row.f
                stick_now = float(np.hypot(coord[0], coord[1]))
                latencies.append(time.monotonic() - t_pick)
                j += 1

        if previous is not None and store is not None:
            previous["continuous"] = np.zeros(CONTINUOUS, np.float32)
            previous["buttons"] = np.zeros(len(BUTTONS), bool)
            previous["reward"] = 0.0
            previous["parts"] = np.zeros(len(W.GROUP_NAMES), np.float32)
            previous["terminal"] = False
            previous["last"] = True
            store.add(previous)

        p = row.player
        seconds_game = (row.f - go_f) / 60.0 if go_f else 0.0
        wall = (row.t_ns - go_t) / 1e9 if go_t else 0.0
        return {
            "job": log.number,
            "reward_table": W.TABLE_VERSION,
            "tide": row.tide,
            "event": row.event,
            "death_y": round(float(p.position[1]), 2) if p else None,
            "drowned": bool(p and p.motion == 0x104),
            "seed": env.starter.seed,
            "seed_set": self.choice.tag,
            "writes_sent": env.starter.writes_sent,
            "seed_mismatches": env.starter.seed_mismatches,
            "attack_kinds_seen": dict(sorted(attack_seen.items())),
            "volleys": volley.volleys,
            "volleys_survived": volley.survived,
            "weapon": p.main if p else None,
            "episode": self.episodes,
            "mode": mode,
            "ended": ended,
            "died": died,
            "cleared_wave_1": cleared,
            "seconds_alive": round(seconds_game, 2),
            "timer_at_end": row.timer_frames,
            "wave": max(row.wave, 0),
            "eggs": max(row.egg_counts[0][2], first_wave_banked, 0),
            "power_eggs": max(p.power_eggs, 0) if p else 0,
            "kills": max(p.defeats, 0) if p else 0,
            "boss_kills": max(p.boss_defeats, 0) if p else 0,
            "kills_by_kind": {str(k): v for k, v in enumerate(p.defeats_by_kind) if v > 0} if p else {},
            "damage_hp": round(totals.get("damage", 0.0) / W.TABLE.damage_per_hp / 10.0, 1),
            "paint": p.paint if p and p.paint != 2**32 - 1 else 0,
            "ink_spent_tanks": round(totals.get("ink_spent", 0.0) / W.TABLE.ink_spent_per_tank, 3),
            "reward": round(float(sum(earned.values())), 3),
            "reward_by_event": {k: round(v, 4) for k, v in sorted(earned.items())},
            "ink_wasted_tanks": round(ink.tanks, 3),
            "escaped": dict(escapes.paid),
            "raw_reward": round(float(sum(totals.values())), 3),
            "raw_reward_by_event": {k: round(v, 4) for k, v in sorted(totals.items())},
            "steps": positions,
            "speed_x": round(seconds_game / wall, 3) if wall > 0 else 0.0,
            "seconds_before_go": round((go_f - go.f) / 60.0, 2) if go_f else None,
            "state_minus_picture_frames": T._spread(gaps),
            "position_ms": T._spread(position_ms),
            "decision_ms": T._spread([v * 1000 for v in latencies]),
            **measures.result(),
        }

    def evaluate(self, jobs: int, fixed: bool = False) -> dict:
        results = []
        for _ in range(jobs):
            self.live.episode = self.episodes
            result = self.run_one("eval")
            if result is not None:
                results.append(result)
        row = {
            "step": self.steps,
            "split": "val",
            "jobs": len(results),
            "clear_rate": sum(r["cleared_wave_1"] for r in results) / max(len(results), 1),
            "seconds_alive": float(np.mean([r["seconds_alive"] for r in results])) if results else 0.0,
            "reward": float(np.mean([r["reward"] for r in results])) if results else 0.0,
            "eggs": float(np.mean([r["eggs"] for r in results])) if results else 0.0,
            "kills": float(np.mean([r["kills"] for r in results])) if results else 0.0,
        }
        self.metric(row)
        self.evals.append(row)
        self.live.eval = {"clear_rate": row["clear_rate"], "jobs": row["jobs"]}
        score = row["clear_rate"] * 1000 + row["reward"]
        if score > self.best:
            self.best = score
            torch.save({"policy": self.best_state(), "step": self.steps, "eval": row}, self.out / "best.pt")
        self.say(
            f"eval at step {self.steps}: alive {row['seconds_alive']:.1f} s, kills {row['kills']:.1f}, "
            f"eggs {row['eggs']:.1f}, reward {row['reward']:.2f}"
        )
        return row

    def run(self) -> None:
        args = self.args
        T.write_atomic(
            self.out / "args.json",
            json.dumps({k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()}, indent=1),
        )
        try:
            self.before_jobs()
            while self.steps < args.steps:
                self.stop_check()
                mode = self.job_mode()
                self.live.episode = self.episodes
                if args.stop_after_jobs and self.jobs >= args.stop_after_jobs:
                    self.finish("the jobs asked for")
                    return
                result = self.run_one(mode)
                if result is None:
                    continue
                self.episodes += 1
                self.say(
                    f"ep {self.episodes} {mode} {result['ended']}: alive {result['seconds_alive']:.1f} s, "
                    f"reward {result['reward']:.2f}, kills {result['kills']}, eggs {result['eggs']}, "
                    f"{result['steps']} positions at {result['speed_x']:.2f}x, "
                    f"reset {result['reset_menu_s'] + result['reset_load_s'] + result['reset_go_s']:.1f} s; "
                    f"{self.sac.steps} updates"
                )
                self.learner.flush()
                self.job_done(mode, result)
                if mode == "train" and self.episodes >= self.next_eval:
                    self.next_eval = self.episodes + args.eval_every
                    self.evaluate(args.eval_jobs)
                if time.monotonic() >= self.next_save:
                    self.next_save = time.monotonic() + T.SAVE_EVERY_S
                    self.save()
            self.finish("all steps done")
        except R.Stopped:
            self.finish("told to stop")
            (self.out / STOP).unlink(missing_ok=True)
        except SystemExit:
            self.finish("a stop of its own")
            raise


def parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--replay", type=Path, required=True)
    parser.add_argument("--procon", type=Path, required=True)
    parser.add_argument("--lab", type=Path, required=True)
    parser.add_argument("--proxy", type=Path, required=True)
    parser.add_argument("--pca", type=Path, required=True)
    parser.add_argument("--prior", type=Path, required=True)
    parser.add_argument("--sweep-seeds", type=Path, required=True)
    parser.add_argument("--plain", action="store_true", help="no noise and no learning")
    parser.add_argument("--person-replay", type=Path, help="a person's jobs, agentzero.rl.person's")
    parser.add_argument("--person-capacity", type=int, default=30_000)
    parser.add_argument("--person-share", type=float, default=0.25)
    parser.add_argument("--teacher", type=Path, help="the taught model, agentzero.rl.teach's: the KL's copy")
    parser.add_argument("--keep-plain", action="store_true", help="plain jobs join the replay too")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--steps", type=int, default=5_000_000)
    parser.add_argument("--capacity", type=int, default=200_000)
    parser.add_argument("--critic-batch", type=int, default=128)
    parser.add_argument("--utd", type=float, default=4.0)
    parser.add_argument("--learn-after", type=int, default=2000)
    parser.add_argument("--lr-old", type=float, default=1e-4)
    parser.add_argument("--lr-new", type=float, default=3e-4)
    parser.add_argument("--kl-target", type=float, default=1.0)
    parser.add_argument("--n-step", type=int, default=5)
    parser.add_argument("--eval-every", type=int, default=40)
    parser.add_argument("--eval-jobs", type=int, default=3)
    parser.add_argument("--stop-after-jobs", type=int, default=0)
    parser.add_argument("--resolution-scale", default="1")
    parser.add_argument("--emulator-build", default="ryubing-next3")
    parser.add_argument("--textures", type=Path, help="the emulator's texture socket")
    parser.add_argument("--vsync-mode", default="Unbounded", help="Switch: the game at its own speed")
    parser.add_argument("--weapon", type=int, default=20040)
    parser.add_argument("--known-share", type=float, default=0.5)
    parser.add_argument("--all-video", action="store_true")
    parser.add_argument("--video-root", type=Path, default=Path("/home/cjr/.cache/nosnap/backup-rl"))
    parser.add_argument("--video-gb", type=float, default=200.0)
    parser.add_argument("--video-floor-gb", type=float, default=187.0)
    parser.add_argument("--resume", action="store_true")
    # What the first loop's parts ask of a run
    parser.set_defaults(learn_during_jobs=False, lr=1e-4)
    return parser


def main() -> None:
    run_main(parser(), Loop2)


def run_main(parser: argparse.ArgumentParser, make, extra_paths: tuple = ()) -> None:
    args = parser.parse_args()
    paths = ("out", "replay", "procon", "lab", "proxy", "pca", "prior", "sweep_seeds", "person_replay", "teacher")
    for name in (*paths, *extra_paths):
        value = getattr(args, name)
        if value is not None:
            setattr(args, name, value.resolve())
    torch.set_num_threads(4)
    loop = make(args)
    try:
        loop.warm_up()
        loop.run()
    except SystemExit as stop:
        loop.say(f"stopped, code {stop.code}")
        raise
    except BaseException as error:
        loop.note(f"The run failed: {error!r}")
        raise
    finally:
        loop.env.down()


if __name__ == "__main__":
    main()
