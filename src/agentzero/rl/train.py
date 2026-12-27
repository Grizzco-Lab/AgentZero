"""The online loop (``python -m agentzero.rl.train``): a job at a time on the real
game, the policy acting at 15 decisions a game second, the learner on the replay
buffer during the resets, evaluation jobs without exploration now and then.

Run folder ``--out``: ``args.json``, ``metrics.jsonl`` as the Pipeline reads it
(``train`` rows with ``loss_total``, ``val`` rows with the evaluation's numbers),
``episodes.jsonl``, ``crashes.jsonl``, ``jobs/`` (each job as a session folder,
:mod:`agentzero.rl.jobs`), ``best.pt``, ``resume.pt``, ``resume.json``. The replay
buffer is on disk in ``--replay``. A ``STOP`` file in ``--out`` ends the run at the
job's end, at most :data:`STOP_PATIENCE_S` later, saved, with the emulator's units
stopped so the memory is really back; ``--resume`` goes on from the save, booting
the emulator itself. A signal stops it at once.

It stops by itself and leaves ``NOTE`` in the run folder for: three emulator
crashes in an hour, an NVIDIA error other than the emulator's own channel,
Flexlion's saved settings changing. Under 3 GiB of memory available or under
1 GiB of video memory free it stops the emulator and waits for room.
"""

import argparse
import json
import os
import signal
import subprocess
import threading
import time
from collections import Counter, deque
from dataclasses import asdict, replace
from pathlib import Path

# Before torch: its kernels loaded as used, about 300 MB less of the little there is
os.environ.setdefault("CUDA_MODULE_LOADING", "LAZY")

import numpy as np
import torch

from agentzero.rl import console as C
from agentzero.rl import jobs as J
from agentzero.rl import obs as O
from agentzero.rl import reset as R
from agentzero.rl import reward as W
from agentzero.rl import vision as V
from agentzero.rl.model import BUTTONS, CONTINUOUS, ModelConfig, Actor
from agentzero.rl.noise import Exploration
from agentzero.rl.replay import Replay
from agentzero.rl.drill import Drill
from agentzero.rl.terrain import Terrain
from agentzero.rl.sac import Sac, SacConfig

STOP = "STOP"
"""A file of this name in the run folder: save, then end."""

FRAMES_PER_DECISION = 4
"""15 decisions a game second, at the game's 60 frames."""
GYRO_REST = np.array((21, -28, 4))
"""``emu_proxy``'s default ``--gyro-rest``, which it takes off the gyro: lines hold
the controller's rest, as ``agentzero-play``'s do."""
GYRO_FULL_DPS = 400.0
GYRO_LSB_DPS = 0.07
STICK_FULL = 1500
STICK_REST = ((2100, 1847), (2076, 2147))
"""``uinput::STICK_REST`` and ``STICK_FULL``."""
RANDOM_BUTTONS = np.array((0.4, 0.25, 0.1, 0.1))
"""A random policy's chance of each button at a time: ZR, ZL, B, A."""
RANDOM_STD = 0.8
EPISODE_FRAMES = 60 * 400
"""A job can't be longer: three waves and their breaks."""
NO_FRAME_S = 15.0
CRASHES_LIMIT = 3
STUCK_LIMIT = 12
RELINKS = 3
CRASHES_WINDOW_S = 3600.0
MEMORY_FLOOR_MB = 3072
MEMORY_BACK_MB = 10000
"""Available: under the floor the emulator goes down, and comes back when, with it
down, there is this much: the emulator takes about 6.5 GB, so about 3.5 GB is left,
and its script refuses to start under 9 GB."""
VRAM_FLOOR_MB = 1024
VRAM_BACK_MB = 3000
WAIT_FOR_ROOM_S = 4 * 3600.0
QUIET_XID_NAME = "name=GUI.RenderLoop"
"""An error on the emulator's own channel: its device is lost, the desktop is not."""
QUIET_XIDS = {13, 31}
SAVE_EVERY_S = 180.0
"""A trainer that crashes loses this much at most; the emulator's crash nothing."""
COACH = "teacher"
"""What the log calls a coach's commands (:data:`agentzero.policy.lessons.TEACHER`)."""
STOP_PATIENCE_S = 150.0
"""How long a STOP file lets the job under way go on."""
FRAMES_PER_ROW = 2
"""A row and a video frame every 2 presents, 30 a game second."""
EVENT_SHOWN = 0.02
"""What the live overlay lists: the continuous terms are too small to list."""


def to_action(continuous: np.ndarray, buttons: np.ndarray) -> C.Action:
    """A decision in the policy's numbers -> the controller's raw numbers. The
    camera's rate goes with the square of the output, so that fine aim is near 0."""
    lx, ly, yaw, pitch, rx = continuous
    rate = lambda a: float(np.sign(a) * a * a) * GYRO_FULL_DPS / GYRO_LSB_DPS
    gyro = GYRO_REST + np.array((0.0, rate(pitch), rate(yaw)))
    stick = lambda rest, a: int(np.clip(rest + a * STICK_FULL, 0, 4095))
    return C.Action(
        buttons=[name for name, on in zip(BUTTONS, buttons) if on],
        left_stick=(stick(STICK_REST[0][0], lx), stick(STICK_REST[0][1], ly)),
        right_stick=(stick(STICK_REST[1][0], rx), STICK_REST[1][1]),
        gyro=tuple(int(v) for v in np.rint(gyro)),
    )


class Relay:
    """A game the policy shares with a coach (``--coach``: ``grizzco-bot serve``): the
    policy plays some seconds, then the coach the next, in turn. What the coach does from
    where the policy left it is what the policy lacks: recordings of good play hold few of
    the states it gets itself into. The coach sees every row, whoever plays."""

    def __init__(self, teacher, rng: np.random.Generator, policy_s, coach_s):
        self.teacher = teacher
        self.rng = rng
        self.spans = {False: policy_s, True: coach_s}
        self.holds = False  # the coach has the controller
        self.until: int | None = None  # the present of the next change
        self.taken = 0
        self.presents = 0  # held by the coach
        self.before: int | None = None
        self.tilts = getattr(teacher, "tilts", False)  # it means the controller to tilt
        teacher.new_job()

    def look(self, row) -> C.Action | None:
        """The coach's action for this row where it has the controller."""
        if self.until is None or row.f >= self.until:
            if self.until is not None:
                self.holds = not self.holds
                self.taken += self.holds
            low, high = self.spans[self.holds]
            self.until = row.f + int(60 * self.rng.uniform(low, high))
        action = self.teacher.act(row)
        if self.holds and self.before is not None:
            self.presents += min(row.f - self.before, 8)
        self.before = row.f
        return action if self.holds else None


def as_tensors(o: O.Obs, vision: torch.Tensor | None, device: str) -> dict:
    out = {
        "player": torch.from_numpy(o.player)[None].to(device),
        "motion": torch.tensor([o.motion], device=device),
        "weapon": torch.tensor([o.weapon], device=device),
        "threat": torch.from_numpy(o.threat)[None].to(device),
        "water": torch.from_numpy(o.water)[None].to(device),
        "salmonids": torch.from_numpy(o.salmonids)[None].to(device),
        "salmonid_kinds": torch.from_numpy(o.salmonid_kinds)[None].to(device),
        "eggs": torch.from_numpy(o.eggs)[None].to(device),
        "egg_mask": torch.from_numpy(o.egg_mask)[None].to(device),
    }
    if vision is not None:
        out["vision"] = vision[None]
    return out


def write_atomic(path: Path, text: str) -> None:
    temp = path.with_name(path.name + ".tmp")
    temp.write_text(text)
    temp.replace(path)


class Live:
    """``runs/rl/live.json`` for the Studio's overlay, on a thread of its own at
    5 a second, from what the acting loop leaves here: it never waits for this."""

    def __init__(self, path: Path, run: str):
        self.path = path
        self.run = run
        self.phase = "reset"
        self.episode = 0
        self.go_t: float | None = None
        self.wave = 0
        self.reward = 0.0
        self.events: deque = deque(maxlen=6)
        self.totals = {"eggs": 0, "kills": 0, "damage": 0.0}
        self.speed_x = 0.0
        self.steps_per_s = 0.0
        self.eval = None
        self.extra: dict = {}  # a run's own fields, its stage
        self.stopping = False
        self.frame_number = None  # a look at the newest frame's number, for the speed in every phase
        self.frame_seen = None
        threading.Thread(target=self._run, daemon=True, name="rl-live").start()

    def note(self, name: str, value: float) -> None:
        self.events.append((name, round(float(value), 3), time.monotonic()))

    def _speed(self, now: float) -> None:
        """The speed over the last second or so, however the acting loop is doing."""
        try:
            number = self.frame_number() if self.frame_number else None
        except AttributeError, IndexError, TypeError:
            number = None
        if number is None:
            return
        if self.frame_seen is None or number < self.frame_seen[1]:
            self.frame_seen = (now, number)
        elif now - self.frame_seen[0] >= 1.0:
            self.speed_x = (number - self.frame_seen[1]) / (now - self.frame_seen[0]) / 60.0
            self.frame_seen = (now, number)

    def _run(self) -> None:
        while not self.stopping:
            now = time.monotonic()
            self._speed(now)
            body = {
                "run": self.run,
                "phase": self.phase,
                "episode": self.episode,
                "t_s": round(now - self.go_t, 2) if self.go_t else 0.0,
                "wave": self.wave,
                "reward": round(self.reward, 3),
                "events": [{"name": n, "value": v, "age_s": round(now - t, 2)} for n, v, t in list(self.events)],
                "totals": dict(self.totals),
                "speed_x": round(self.speed_x, 3),
                "steps_per_s": round(self.steps_per_s, 2),
                "eval": self.eval,
                "updated_ms": int(time.time() * 1000),
                **self.extra,
            }
            try:
                write_atomic(self.path, json.dumps(body))
            except OSError:
                pass
            time.sleep(0.2)


class Watch:
    """Memory, video memory and the kernel's NVIDIA errors, looked at on a thread:
    ``why_stop`` and ``why_wait`` say what the loop should do at its next look."""

    def __init__(self, started_iso: str):
        self.since = started_iso
        self.seen: set[str] = set(C.xid_lines(since=started_iso))
        self.why_stop: str | None = None
        self.why_wait: str | None = None
        self.low_memory = 0
        self.xid_quiet = 0
        threading.Thread(target=self._run, daemon=True, name="rl-watch").start()

    def _look(self) -> None:
        for line in C.xid_lines(since=self.since):
            if line in self.seen:
                continue
            self.seen.add(line)
            number = line.split("):")[-1].strip().split(",")[0]
            quiet = number.isdigit() and int(number) in QUIET_XIDS and QUIET_XID_NAME in line
            if quiet:
                self.xid_quiet += 1
            else:
                self.why_stop = f"an NVIDIA error beyond the emulator's channel: {line}"
        memory = C.memory_available_mb()
        self.low_memory = self.low_memory + 1 if memory < MEMORY_FLOOR_MB else 0
        vram = C.gpu_memory_free_mb()
        if self.low_memory >= 3:
            self.why_wait = f"{memory} MB of memory available"
        elif vram is not None and vram < VRAM_FLOOR_MB:
            self.why_wait = f"{vram} MB of video memory free"
        else:
            self.why_wait = None

    def _run(self) -> None:
        while True:
            try:
                self._look()
            except Exception as error:  # a look that fails must not end the run
                print("watch:", error, flush=True)
            time.sleep(10.0)


class Learner:
    """Updates from the buffer on a thread, while told to and while the budget of
    updates per environment step allows."""

    def __init__(self, sac: Sac, replay: Replay, args, metrics, rng):
        self.sac, self.replay, self.args, self.metrics, self.rng = sac, replay, args, metrics, rng
        self.go = threading.Event()
        self.idle = threading.Event()
        self.idle.set()
        self.env_steps = 0
        self.closing = False
        self.window: list[dict] = []
        self.last_t = time.monotonic()
        threading.Thread(target=self._run, daemon=True, name="rl-learner").start()

    def _run(self) -> None:
        a = self.args
        while not self.closing:
            self.idle.set()
            self.go.wait()
            self.idle.clear()
            while self.go.is_set() and not self.closing:
                if (
                    self.env_steps < a.learn_after
                    or self.sac.steps >= a.utd * self.replay.size
                    or self.replay.size < a.batch * 2
                ):
                    time.sleep(0.05)
                    continue
                batch = self.replay.sample(a.batch, self.rng, self.sac.device, a.prior_share, a.n_step, a.gamma)
                self.window.append(self.sac.update(batch))
                if len(self.window) >= 200:
                    self.flush()

    def flush(self) -> None:
        if not self.window:
            return
        now = time.monotonic()
        keys = set().union(*self.window)
        row = {k: float(np.mean([w[k] for w in self.window if k in w])) for k in keys}
        row |= {
            "step": self.env_steps,
            "split": "train",
            "updates": self.sac.steps,
            "lr": self.args.lr,
            "loss_total": row["loss_q"],
            "s_per_step": (now - self.last_t) / max(len(self.window), 1),
            "at_ms": int(time.time() * 1000),
        }
        self.last_t = now
        self.window = []
        self.metrics(row)


class Environment:
    """The console and its links, brought up and brought back."""

    def __init__(self, paths: C.Paths, procon: Path, say):
        self.paths = paths
        self.say = say
        self.console = C.Console(paths)
        self.frames = C.Frames(paths.frames)
        self.state: C.State | None = None
        self.pad: C.Pad | None = None
        self.starter: R.Starter | None = None
        self.stop_check = lambda: None
        self.on_wrong_scene = lambda scene, line: None
        self.choice = None
        self.new_job = _load_new_job(procon)

    def up(self) -> None:
        self.close_links()
        self.console.stop()
        subprocess.run(
            ["systemctl", "--user", "reset-failed", f"{self.paths.unit}-emu", f"{self.paths.unit}-proxy"],
            stderr=subprocess.DEVNULL,
            check=False,
        )
        self.console.start()
        if not C.wait_for_socket(self.paths.mem, 120.0):
            raise R.ResetFailed("no memory socket")
        self.links()

    def links(self) -> None:
        """The state reader, game and pad on a console that runs."""
        deadline = time.monotonic() + 90.0
        while True:
            try:
                self.state = C.State(self.paths.lab, self.paths.mem)
                break
            except (OSError, ValueError) as error:
                if time.monotonic() >= deadline:
                    raise R.ResetFailed(f"no state reader: {error}") from error
                time.sleep(2.0)
        deadline = time.monotonic() + 30.0
        while True:
            try:
                self.pad = C.Pad(self.paths.port)
                break
            except OSError as error:
                if time.monotonic() >= deadline:
                    raise R.ResetFailed(f"no replay port: {error}") from error
                time.sleep(1.0)
        memory = self.new_job.connect(str(self.paths.mem))
        game = self.new_job.Game(memory)
        self.starter = R.Starter(self.frames, self.pad, self.state, game, self.say)
        self.starter.stop_check = self.stop_check
        self.starter.on_wrong_scene = self.on_wrong_scene

    def close_links(self) -> None:
        for link in (self.pad, self.state):
            if link is not None:
                try:
                    link.close()
                except OSError:
                    pass
        self.pad = self.state = self.starter = None

    def down(self) -> None:
        self.close_links()
        self.console.stop()

    def healthy(self) -> bool:
        return self.console.alive()


def _load_new_job(procon: Path):
    import importlib.util

    spec = importlib.util.spec_from_file_location("new_job", procon / "tools/emulator/new_job.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class Crash(Exception):
    """The emulator went or hung."""


class Loop:
    def __init__(self, args):
        self.args = args
        self.out = args.out
        self.out.mkdir(parents=True, exist_ok=True)
        self.device = args.device
        self.rng = np.random.default_rng(args.seed)
        torch.manual_seed(args.seed)
        self.vision = None
        self.driver = None
        self.plain_left = 0
        vision_shape = None
        if args.prior:
            # Its own encoder gives the tokens: the PCA alone is needed here
            from agentzero.rl.prior import Driver

            self.driver = Driver(args.prior, self.device, args.prior_noise, self.rng, args.prior_view, args.prior_fair, args.prior_shun, args.prior_lead, args.prior_sure, args.prior_heed)
            self.plain_left = args.plain_jobs
            pca = torch.load(args.pca, weights_only=True)
            self.vision = V.Pca(pca, self.device)
            vision_shape = (V.TOKENS, pca["basis"].shape[1])
        elif not args.no_vision:
            pca = torch.load(args.pca, weights_only=True) if args.pca else None
            self.vision = V.Vision(args.encoder, self.device, pca)
            if pca is not None:
                vision_shape = (V.TOKENS, pca["basis"].shape[1])
        self.model_config = ModelConfig(
            use_vision=vision_shape is not None,
            vision_dim=vision_shape[1] if vision_shape else V.PCA_DIM,
            residual=args.residual,
        )
        self.sac = Sac(self.model_config, SacConfig(batch=args.batch, lr=args.lr, gamma=args.gamma), self.device)
        self.replay = Replay(args.replay, args.capacity, vision_shape)
        self.metrics_file = open(self.out / "metrics.jsonl", "a", buffering=1)
        self.episodes_file = open(self.out / "episodes.jsonl", "a", buffering=1)
        self.learner = Learner(self.sac, self.replay, args, self.metric, np.random.default_rng(args.seed + 1))
        self.live = Live(self.out.parent / "live.json", self.out.name)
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
        self.next_save = time.monotonic() + SAVE_EVERY_S
        self.raw_tokens = [] if args.collect_tokens else None
        if args.resume and (self.out / "resume.pt").exists():
            self.load()
        paths = C.Paths(
            procon=args.procon,
            lab=args.lab,
            proxy=args.proxy,
            logs=self.out / "console",
            lab_frames=None if args.no_lab else C.E / "frames-lab.sock",
            resolution_scale=args.resolution_scale,
            emulator=args.emulator_build,
            textures=args.textures,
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
        self.choice: R.JobChoice | None = None
        self.env = Environment(paths, args.procon, self.say)
        self.env.stop_check = self.stop_check
        self.env.on_wrong_scene = self.wrong_scene
        self.teacher = None
        self.signalled = False
        for number in (signal.SIGTERM, signal.SIGINT, signal.SIGHUP):
            signal.signal(number, self.on_signal)
        self.watch = Watch(time.strftime("%Y-%m-%d %H:%M:%S"))
        self.learner.env_steps = self.steps

    @torch.no_grad()
    def warm_up(self) -> None:
        """The first passes through the GPU take seconds: not in a job."""
        tokens = None
        if self.driver is not None:
            self.driver.step(V.to_small(np.zeros((C.HEIGHT, C.WIDTH, 4), np.uint8), self.device), 0)
            self.vision.compress(self.driver.raw)
            self.pick(None, None, "prior")
            if not self.args.residual:
                return
            o = O.encode_empty()
            self.pick(o, self.vision.compress(self.driver.raw), "residual")
            return
        if self.vision is not None:
            frame = V.to_small(np.zeros((C.HEIGHT, C.WIDTH, 4), np.uint8), self.device)
            raw = self.vision.step(frame, frame)
            if self.vision.pca_basis is not None:
                tokens = self.vision.compress(raw)
        self.pick(O.encode_empty(), tokens, "train")

    def on_signal(self, _number, _frame) -> None:
        self.signalled = True

    def stop_check(self) -> None:
        """At every look of the reset and the waits: a pause never waits for a job."""
        if self.signalled or (self.out / STOP).exists():
            raise R.Stopped()

    # ---- logs

    def say(self, text: str) -> None:
        print(time.strftime("%H:%M:%S"), text, flush=True)

    def metric(self, row: dict) -> None:
        self.metrics_file.write(json.dumps(row) + "\n")

    def note(self, text: str) -> None:
        self.say("NOTE: " + text)
        with open(self.out / "NOTE", "a") as f:
            f.write(time.strftime("%Y-%m-%d %H:%M:%S ") + text + "\n")

    # ---- saves

    def save(self) -> None:
        # Not while the learner holds the weights half stepped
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
        }
        temp = self.out / "resume.pt.tmp"
        torch.save(state, temp)
        temp.replace(self.out / "resume.pt")
        write_atomic(
            self.out / "resume.json",
            json.dumps({"step": self.steps, "episodes": self.episodes, "updates": self.sac.steps}),
        )
        if was_on:
            self.learner.go.set()

    def load(self) -> None:
        state = torch.load(self.out / "resume.pt", map_location=self.device, weights_only=False)
        self.sac.load(state["sac"])
        self.rng.bit_generator.state = state["rng"]
        self.steps = state["steps"]
        self.episodes = state["episodes"]
        self.resets = state["resets"]
        self.jobs = state["jobs"]
        self.seconds_before = state["seconds"]
        self.evals = state["evals"]
        if self.evals:
            last = self.evals[-1]
            self.live.eval = {"clear_rate": last["clear_rate"], "jobs": last["jobs"]}
        self.best = state["best"]
        self.next_eval = state["next_eval"]
        self.say(f"resumed at step {self.steps}, episode {self.episodes}")

    # ---- acting

    def pick(self, o: O.Obs, vision: torch.Tensor | None, mode: str):
        """``continuous`` in [-1, 1] and bools for the buttons."""
        if mode in ("prior", "prior-plain"):
            noise, uniform = self.explore.next()
            plain = self.driver.plain(STICK_REST[0], STICK_FULL, GYRO_FULL_DPS)
            if mode == "prior-plain":
                return plain
            return self.driver.action(plain, noise, uniform)
        if mode == "random":
            noise, uniform = self.explore.next()
            return np.tanh(RANDOM_STD * noise).astype(np.float32), uniform < RANDOM_BUTTONS
        tensors = as_tensors(o, vision, self.device)
        if self.args.residual:
            ev13 = self.ev13_now()
            tensors["ev13_continuous"] = torch.from_numpy(ev13[0])[None].to(self.device)
            tensors["ev13_buttons"] = torch.from_numpy(ev13[1].astype(np.float32))[None].to(self.device)
        with torch.no_grad():
            mean, log_std, logits = self.sac.actor(tensors)
        mean, log_std = mean[0].cpu().numpy(), log_std[0].cpu().numpy()
        p = torch.sigmoid(logits[0]).cpu().numpy()
        if mode == "eval":
            return np.tanh(mean).astype(np.float32), p > 0.5
        noise, uniform = self.explore.next()
        return np.tanh(mean + np.exp(log_std) * noise).astype(np.float32), uniform < p

    def ev13_now(self):
        """What ev13 wants now, in the loop's numbers, the prior's run only."""
        if self.driver is None or self.driver.probs is None:
            return None
        return self.driver.plain(STICK_REST[0], STICK_FULL, GYRO_FULL_DPS)

    def fresh_row(self, least_f: int):
        """A row at least as new as the frame, waiting for the reader's next present."""
        env = self.env
        for _ in range(100):
            row = env.state.row()
            if row is not None and row.f >= least_f:
                return row
            time.sleep(0.001)
        raise Crash("no state rows")

    def relay(self) -> Relay | None:
        """Who shares the next game with the policy: with ``--coach`` its program."""
        a = self.args
        if a.coach is None:
            return None
        if self.teacher is None and a.coach == "drill":
            self.teacher = Drill(Terrain.load(a.coach_grid))
        elif self.teacher is None:
            from agentzero.rl.small import Teacher

            header = self.env.state.header_bytes
            self.teacher = Teacher(Path(a.coach), a.coach_grid, header, tuple(a.coach_args.split()))
        return Relay(self.teacher, self.rng, a.policy_seconds, a.coach_seconds)

    def send(self, action: C.Action, row, log: J.JobLog, mode: str, tilts: bool = True) -> None:
        """A command to the game, the controller tilting with it, and into the log."""
        sent = action
        if tilts:
            _, pitch, turn = (np.array(action.gyro or GYRO_REST) - GYRO_REST) * GYRO_LSB_DPS
            accel = self.tilt.read(float(pitch), row.f)
            roll, yaw = self.tilt.upright(float(turn))
            pitch *= C.Tilt.TOLD / C.Tilt.NOW
            gyro = GYRO_REST + np.array((roll, pitch, yaw)) / GYRO_LSB_DPS
            sent = replace(action, accel=accel, gyro=tuple(int(v) for v in np.rint(gyro)))
        else:
            self.tilt = C.Tilt()
        self.env.pad.send(sent)
        log.action(row, action, mode)

    def next_frame(self, number: int, relay: Relay | None, log: J.JobLog) -> int | None:
        """The next present the loop looks at. A coach looks at each before it too."""
        frames = self.env.frames
        last = number + FRAMES_PER_ROW - 1
        if relay is None:
            return frames.wait_newer(last, NO_FRAME_S)
        while True:
            n = frames.wait_newer(number, NO_FRAME_S)
            if n is None:
                return None
            row = self.fresh_row(n)
            action = relay.look(row)
            if action is not None:
                self.send(action, row, log, COACH, relay.tilts)
            if n > last:
                return n
            number = n

    def episode(self, mode: str, log: J.JobLog) -> dict:
        """One job from the hand-over to its end: dying, the job's end, or the cap. A
        row is read every 2 presents, for the job's log and the reward; the policy decides
        on every second one."""
        env, frames = self.env, self.env.frames
        go = env.starter.go_row
        if self.vision is not None:
            self.vision.start()
        if self.driver is not None:
            self.driver.start()
        measures = J.Measures(BUTTONS)
        volley = W.Volley()
        prior_ms = []
        live = self.live
        live.phase = mode
        live.go_t = None
        live.reward = 0.0
        live.totals = {"eggs": 0, "kills": 0, "damage": 0.0}
        live.events.clear()
        live.wave = 0

        totals: Counter = Counter()
        last = np.zeros(O.ACTION_DIM, np.float32)
        pending = 0.0  # reward since the last decision
        row_before = None  # the row before this one, for the reward
        o_decision = None  # what the last decision read, for the buffer
        ev13_decision = None
        vision_decision = None
        cont_before = np.zeros(CONTINUOUS, np.float32)
        press_before = np.zeros(len(BUTTONS), bool)
        number = max(frames.wait_newer(-1, NO_FRAME_S) or 0, go.f)
        next_decision = number
        go_f, go_t = None, None  # GO itself, from which seconds alive count
        steps = 0
        self.tilt = C.Tilt()
        relay = self.relay()
        gaps, latencies, skips = [], [], []
        cleared = False
        first_wave_banked = 0
        died = False
        ended = "cap"
        row = go
        speed_at = (time.monotonic(), go.f)
        stop_seen: float | None = None
        looks = 0
        while True:
            n = self.next_frame(number, relay, log)
            if n is None:
                raise Crash(f"no frame for {NO_FRAME_S} s")
            t_pick = time.monotonic()
            number = n
            row = self.fresh_row(n)
            log.row(row)
            looks += 1
            gaps.append(row.f - n)
            measures.row(row)
            if go_f is None and row.wave == 0 and 0 < row.timer_frames < 6000:
                go_f, go_t = row.f, row.t_ns
                live.go_t = time.monotonic()

            if row_before is not None:
                events = W.step(
                    row_before,
                    row,
                    zr=bool(press_before[0]),
                    stick=float(np.linalg.norm(cont_before[:2])),
                )
                paid = volley.update(row)
                if paid:
                    events["volley_survived"] = paid
                pending += sum(events.values())
                totals.update(events)
                live.reward += sum(events.values())
                for name, value in events.items():
                    if abs(value) >= EVENT_SHOWN:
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

            # What ends it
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
            elif row.f - go.f > EPISODE_FRAMES:
                done = "cap"
            if self.watch.why_stop or self.watch.why_wait:
                done = done or "watch"
            if looks % 16 == 0:
                if self.signalled:
                    done = done or "stop"
                elif (self.out / STOP).exists():
                    # A pause finishes the trial, up to a point
                    stop_seen = stop_seen or now
                    if now - stop_seen >= STOP_PATIENCE_S:
                        done = done or "stop"

            newest = None
            if self.driver is not None and not done:
                t_prior = time.monotonic()
                picture = lambda present: V.to_small(frames.pixels(present), self.device)
                newest = picture(n)
                before = [picture(n - 2 * k) for k in range(self.driver.before, 0, -1)]
                self.driver.step(newest, n // 2, before)
                prior_ms.append((time.monotonic() - t_prior) * 1000)

            if n < next_decision and not done:
                continue

            # A decision
            skips.append(n - (next_decision - self.args.frames_per_decision))
            next_decision = n + self.args.frames_per_decision
            tokens = None
            if self.driver is not None:
                if self.driver.raw is not None:
                    tokens = self.vision.compress(self.driver.raw)
            elif self.vision is not None:
                newest = V.to_small(frames.pixels(n), self.device)
                middle = V.to_small(frames.pixels(n - 2), self.device)
                raw = self.vision.step(newest, middle)
                if self.raw_tokens is not None and steps % 5 == 0:
                    self.raw_tokens.append(raw.cpu().half())
                if self.vision.pca_basis is not None:
                    tokens = self.vision.compress(raw)
            o = O.encode(row, last, volley.features(row.f))
            vision_np = tokens.half().cpu().numpy() if tokens is not None else None

            if o_decision is not None:
                steps += 1
                if mode != "eval":
                    self.replay.add(
                        o_decision,
                        vision_decision,
                        cont_before,
                        press_before,
                        pending,
                        terminal=died,
                        last=False,
                        ev13=ev13_decision,
                    )
                    self.steps += 1
                    self.learner.env_steps = self.steps
            pending = 0.0

            if done:
                ended = done
                if mode != "eval":
                    # The final observation, for the last step's next
                    self.replay.add(
                        o,
                        vision_np,
                        cont_before,
                        press_before,
                        0.0,
                        terminal=False,
                        last=True,
                        ev13=self.ev13_now(),
                    )
                break

            cont, press = self.pick(o, tokens, mode)
            action = to_action(cont, press)
            if relay is None or not relay.holds:
                self.send(action, row, log, mode)
            measures.action(press, self.args.frames_per_decision)
            latencies.append(time.monotonic() - t_pick)

            last = np.concatenate([press.astype(np.float32), cont])
            o_decision, vision_decision = o, vision_np
            ev13_decision = self.ev13_now()
            cont_before, press_before = cont, press

        p = row.player
        seconds_game = (row.f - go_f) / 60.0 if go_f else 0.0
        wall = (row.t_ns - go_t) / 1e9 if go_t else 0.0
        kills = dict(zip((k for k in range(32)), p.defeats_by_kind)) if p else {}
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
            "kills_by_kind": {str(k): v for k, v in kills.items() if v > 0},
            "damage_hp": round(totals.get("damage", 0.0) / W.TABLE.damage_per_hp / 10.0, 1),
            "paint": p.paint if p and p.paint != 2**32 - 1 else 0,
            "ink_spent_tanks": round(totals.get("ink_spent", 0.0) / W.TABLE.ink_spent_per_tank, 3),
            "reward": round(float(sum(totals.values())), 3),
            "reward_by_event": {k: round(v, 4) for k, v in sorted(totals.items())},
            "steps": steps,
            "speed_x": round(seconds_game / wall, 3) if wall > 0 else 0.0,
            "seconds_before_go": round((go_f - go.f) / 60.0, 2) if go_f else None,
            "state_minus_picture_frames": _spread(gaps),
            "frames_between_decisions": _spread(skips),
            "decision_ms": _spread([v * 1000 for v in latencies]),
            "prior_ms": _spread(prior_ms),
            **({"coach_took": relay.taken, "coach_s": round(relay.presents / 60, 1)} if relay else {}),
            **measures.result(),
        }

    # ---- the run

    def recover(self, why: str) -> None:
        """The emulator went or the game is stuck: log it, count it, bring it back;
        the buffer stays. Only its death or its GPU's error counts as a crash."""
        now = time.monotonic()
        crashed = not self.env.console.alive() or self.watch.xid_quiet > self.xid_counted
        self.xid_counted = self.watch.xid_quiet
        if crashed:
            self.crashes = [t for t in self.crashes if now - t < CRASHES_WINDOW_S] + [now]
        else:
            self.stuck = [t for t in self.stuck if now - t < CRASHES_WINDOW_S] + [now]
        with open(self.out / "crashes.jsonl", "a") as f:
            f.write(
                json.dumps({"at": time.strftime("%Y-%m-%d %H:%M:%S"), "crash": crashed, "why": why, "step": self.steps})
                + "\n"
            )
        self.say(
            f"{'crash' if crashed else 'stuck'}, {len(self.crashes)} crashes and {len(self.stuck)} stuck within the hour: {why}"
        )
        self.picture(f"crash-{int(time.time())}.png")
        self.env.down()
        if len(self.crashes) >= CRASHES_LIMIT:
            self.note(f"{CRASHES_LIMIT} emulator crashes in an hour, the last: {why}. Stopped; a --resume goes on.")
            raise SystemExit(3)
        if len(self.stuck) >= STUCK_LIMIT:
            self.note(f"The game stuck {STUCK_LIMIT} times in an hour, the last: {why}. Stopped; a --resume goes on.")
            raise SystemExit(7)
        self.wait_for_room()
        self.env.up()

    def wrong_scene(self, scene: str, line: int) -> None:
        """Flexlion's settings are what such a press could have changed."""
        with open(self.out / "wrong-scenes.jsonl", "a") as f:
            f.write(
                json.dumps({"at": time.strftime("%Y-%m-%d %H:%M:%S"), "scene": scene, "line": line, "step": self.steps})
                + "\n"
            )
        self.picture(f"wrong-{int(time.time())}.png")

    def picture(self, name: str) -> None:
        """The newest frame, so that a stuck game can be looked at later."""
        try:
            from PIL import Image

            frames = self.env.frames
            pixels = frames.ring[frames.newest].copy()
            folder = self.out / "pictures"
            folder.mkdir(exist_ok=True)
            Image.fromarray(pixels[..., :3]).resize((960, 540)).save(folder / name)
        except Exception as error:  # a picture must not end the run
            self.say(f"no picture: {error}")

    def wait_for_room(self) -> None:
        """Too little memory: the emulator stays down until there is room again."""
        waited = time.monotonic()
        while C.memory_available_mb() < MEMORY_BACK_MB or (C.gpu_memory_free_mb() or VRAM_BACK_MB) < VRAM_BACK_MB:
            if time.monotonic() - waited > WAIT_FOR_ROOM_S:
                self.note("No room for the emulator for 4 hours. Stopped; a --resume goes on.")
                raise SystemExit(4)
            for _ in range(30):
                time.sleep(1.0)
                self.stop_check()

    def reset_job(self) -> R.Timing:
        """Into a solo job, the learner running meanwhile. Comes back only with a
        job under way; every failure brings the emulator back."""
        self.live.phase = "reset"
        self.learner.go.set()
        relinked = 0
        try:
            while True:
                changed = R.flexlion_changed(C.E)
                if changed:
                    self.note(f"Flexlion's saved settings changed: {changed}. Stopped.")
                    raise SystemExit(5)
                if self.watch.why_stop:
                    self.note(self.watch.why_stop + ". Stopped.")
                    raise SystemExit(6)
                if self.watch.why_wait:
                    self.note(f"Waiting for room: {self.watch.why_wait}; the emulator goes down meanwhile.")
                    self.env.down()
                    self.wait_for_room()
                    self.env.up()
                try:
                    if self.env.starter is None or not self.env.healthy():
                        if self.env.starter is not None:
                            raise R.ResetFailed("the console went")
                        self.env.up()
                    self.env.starter.choice = self.env.choice
                    return self.env.starter.new_job()
                except OSError as error:
                    # A link broke, not the game: a restart is the last resort
                    relinked += 1
                    if self.env.healthy() and relinked <= RELINKS:
                        self.say(f"a link broke, linking again: {error}")
                        self.relink()
                    else:
                        self.recover(f"reset: {error}")
                except (R.ResetFailed, ValueError) as error:
                    self.recover(f"reset: {error}")
        finally:
            if not self.args.learn_during_jobs:
                self.learner.go.clear()
                self.learner.idle.wait(5.0)

    def relink(self) -> None:
        self.env.close_links()
        try:
            self.env.links()
        except (OSError, ValueError, R.ResetFailed) as error:
            self.recover(f"linking again: {error}")

    @property
    def weapon(self) -> int:
        """The next job's main weapon: of ``--weapons`` each in its turn."""
        several = self.args.weapons
        return several[self.jobs % len(several)] if several else self.args.weapon

    def next_choice(self, mode: str, fixed: bool = False) -> R.JobChoice:
        """The next job's seed: one asked for in ``seeds-next.json``, the fixed one the
        goal is defined on, else in training a share from the set known to open with a
        boss that takes damage (``seed-sets.json``), else fresh. An evaluation's jobs
        are on seeds never used for training."""
        forced = self.out / "seeds-next.json"
        try:
            queue = json.loads(forced.read_text())
        except OSError, ValueError:
            queue = []
        if queue:
            write_atomic(forced, json.dumps(queue[1:]))
            return R.JobChoice(queue[0], self.weapon, "asked")
        if fixed:
            return R.JobChoice([1, 0, 0, 0], self.weapon, "fixed")
        if mode != "eval":
            try:
                known = json.loads((self.out / "seed-sets.json").read_text())["known"]
            except OSError, ValueError, KeyError:
                known = []
            if known and self.rng.random() < self.args.known_share:
                return R.JobChoice(known[int(self.rng.integers(len(known)))], self.weapon, "known")
        seed = [int(v) for v in self.rng.integers(1, 2**32, 4)]
        return R.JobChoice(seed, self.weapon, "eval-fresh" if mode == "eval" else "fresh")

    def keep_in(self, mode: str):
        """The replay a job of this mode goes in, if any."""
        return None if mode == "eval" else self.replay

    def run_one(self, mode: str, fixed: bool = False) -> dict | None:
        self.choice = self.next_choice(mode, fixed)
        self.env.choice = self.choice
        timing = self.reset_job()
        self.resets += 1
        self.jobs += 1
        keeping = self.store.room() and C.memory_available_mb() >= MEMORY_FLOOR_MB + 500
        log = J.JobLog(
            self.jobs_dir / f"{self.jobs:06d}", self.jobs, self.env.frames, self.env.state.header_bytes, keeping
        )
        result = None
        try:
            result = self.episode(mode, log)
        except OSError as error:
            if self.env.healthy():
                self.say(f"a link broke in a job, linking again: {error}")
                self.relink()
            else:
                self.recover(f"episode: {error}")
            return None
        except (Crash, ValueError) as error:
            self.recover(f"episode: {error}")
            return None
        finally:
            if self.env.pad is not None:
                try:
                    self.env.pad.neutral()
                except OSError:
                    pass
            self.live.go_t = None
            self.live.phase = "reset"
            kept_in = self.keep_in(mode)
            if kept_in is not None and kept_in.size:
                # A job cut off leaves its place marked, so nothing bridges two jobs
                kept_in.columns["last"][(kept_in.at - 1) % kept_in.capacity] = 1
            keep = result is not None and (
                self.args.all_video
                or mode == "eval"
                or result["seconds_alive"] > J.LONG_JOB_S
                or self.jobs % J.ONE_IN == 0
            )
            log.close(keep_video=keep, result=result)
            if keep:
                self.store.add(log.folder, long=mode == "eval" or result["seconds_alive"] > J.LONG_JOB_S)
        result |= {
            "reset_menu_s": round(timing.menu_s, 2),
            "reset_load_s": round(timing.load_s, 2),
            "reset_go_s": round(timing.go_s, 2),
            "at_s": round(self.seconds_before + time.time() - self.started),
            "total_steps": self.steps,
            "updates": self.sac.steps,
            "memory_available_mb": C.memory_available_mb(),
            "video_kept": bool(keep),
        }
        self.episodes_file.write(json.dumps(result) + "\n")
        return result

    def evaluate(self, jobs: int, fixed: bool = False) -> dict:
        """Jobs without exploration, whose folders keep their videos."""
        results = []
        for i in range(jobs):
            self.live.episode = self.episodes
            # The goal's own seed first, then seeds never trained on
            result = self.run_one("eval", fixed=fixed or i == 0)
            if result is not None:
                results.append(result)
        clears = sum(r["cleared_wave_1"] for r in results)
        row = {
            "step": self.steps,
            "split": "val",
            "jobs": len(results),
            "clear_rate": clears / max(len(results), 1),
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
            torch.save(
                {
                    "actor": self.sac.actor.state_dict(),
                    "config": asdict(self.model_config),
                    "step": self.steps,
                    "eval": row,
                },
                self.out / "best.pt",
            )
        self.say(
            f"eval at step {self.steps}: clears {clears}/{len(results)}, alive {row['seconds_alive']:.1f} s, "
            f"reward {row['reward']:.2f}, eggs {row['eggs']:.1f}, kills {row['kills']:.1f}"
        )
        return row

    def finish(self, why: str) -> None:
        self.say(f"finishing: {why}")
        self.learner.flush()
        self.save()
        self.store.drain(10.0)
        self.env.down()
        self.live.stopping = True

    def pretrain(self) -> None:
        """Updates on what the buffer holds, before the emulator takes the GPU: the
        critics learn what ev13's jobs were worth, then the actor starts to move."""
        a = self.args
        rng = np.random.default_rng(a.seed + 2)
        while self.sac.steps < a.pretrain and self.replay.size >= a.batch * 2:
            self.stop_check()
            batch = self.replay.sample(a.batch, rng, self.device, a.prior_share, a.n_step, a.gamma)
            self.learner.window.append(self.sac.update(batch))
            if len(self.learner.window) >= 200:
                self.learner.flush()
        self.learner.flush()
        self.say(f"pretrained: {self.sac.steps} updates on {self.replay.size} steps")

    def run(self) -> None:
        args = self.args
        write_atomic(
            self.out / "args.json",
            json.dumps(
                {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()} | {"steps": args.steps},
                indent=1,
            ),
        )
        try:
            self.pretrain()
            while self.steps < args.steps:
                self.stop_check()
                random_left = args.random_minutes * 60 - (self.seconds_before + time.time() - self.started)
                mode = "random" if (random_left > 0 or args.only_random or self.steps < args.learn_after) else "train"
                if args.residual:
                    mode = "residual"
                elif self.driver is not None:
                    mode = "prior-plain" if self.plain_left > 0 else "prior"
                    self.plain_left -= 1
                if args.stop_after_jobs and self.jobs >= args.stop_after_jobs:
                    self.finish("the jobs asked for")
                    return
                self.live.episode = self.episodes
                result = self.run_one(mode)
                if result is None:
                    continue
                self.episodes += 1
                self.say(
                    f"ep {self.episodes} {mode} {result['ended']}: alive {result['seconds_alive']:.1f} s, "
                    f"reward {result['reward']:.2f}, kills {result['kills']}, eggs {result['eggs']}, "
                    f"{result['steps']} steps at {result['speed_x']:.2f}x, reset {result['reset_menu_s'] + result['reset_load_s'] + result['reset_go_s']:.1f} s; "
                    f"{self.sac.steps} updates"
                )
                self.learner.flush()
                if self.raw_tokens is not None and len(self.raw_tokens) >= args.collect_tokens:
                    torch.save(torch.stack(self.raw_tokens), self.out / "raw_tokens.pt")
                    self.say(f"kept {len(self.raw_tokens)} frames' tokens")
                    self.raw_tokens = None
                if mode in ("train", "residual") and self.episodes >= self.next_eval:
                    self.next_eval = self.episodes + args.eval_every
                    row = self.evaluate(args.eval_jobs)
                    if row["clear_rate"] >= 0.5 and row["jobs"] >= args.eval_jobs:
                        full = self.evaluate(10, fixed=True)
                        self.note(
                            f"10-job evaluation at step {self.steps}: {full['clear_rate'] * 10:.0f} of 10 cleared wave 1"
                        )
                        if full["clear_rate"] >= 0.8:
                            self.note("The goal: 8 of 10 evaluation jobs cleared wave 1.")
                            self.finish("the goal")
                            return
                if time.monotonic() >= self.next_save:
                    self.next_save = time.monotonic() + SAVE_EVERY_S
                    self.save()
            self.finish("all steps done")
        except R.Stopped:
            self.finish("told to stop")
            (self.out / STOP).unlink(missing_ok=True)
        except SystemExit:
            self.finish("a stop of its own")
            raise


def _spread(values: list[float]) -> dict:
    if not values:
        return {}
    v = np.asarray(values, np.float64)
    return {
        "median": round(float(np.median(v)), 3),
        "p99": round(float(np.percentile(v, 99)), 3),
        "max": round(float(v.max()), 3),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--replay", type=Path, required=True)
    parser.add_argument("--procon", type=Path, required=True, help="procon-rs with tools/emulator")
    parser.add_argument("--lab", type=Path, required=True, help="grizzco-lab with game-state --serve")
    parser.add_argument("--proxy", type=Path, required=True, help="emu_proxy")
    parser.add_argument("--encoder", type=Path, default=Path("/home/cjr/.cache/nosnap/rl/vision/encoder.pt"))
    parser.add_argument("--pca", type=Path, help="the vision tokens' PCA; without one no vision reaches the policy")
    parser.add_argument("--no-vision", action="store_true", help="the control: vision off")
    parser.add_argument("--no-lab", action="store_true", help="no frames for the running lab")
    parser.add_argument("--resolution-scale", default="0.5", help="the emulator's; never 0.25, which kills it")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--steps", type=int, default=2_000_000)
    parser.add_argument("--capacity", type=int, default=200_000)
    parser.add_argument("--batch", type=int, default=256)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--gamma", type=float, default=0.995)
    parser.add_argument("--n-step", type=int, default=8, help="steps of rewards before the critic's value")
    parser.add_argument("--utd", type=float, default=4.0, help="updates per environment step, at most")
    parser.add_argument("--learn-after", type=int, default=2000)
    parser.add_argument("--pretrain", type=int, default=0, help="updates before the emulator starts")
    parser.add_argument("--learn-during-jobs", action="store_true", help="and not only during resets")
    parser.add_argument("--prior-share", type=float, default=0.0)
    parser.add_argument("--random-minutes", type=float, default=0.0)
    parser.add_argument("--prior", type=Path, help="a checkpoint that drives: frozen ev13 plus noise")
    parser.add_argument("--prior-noise", type=float, default=0.3)
    parser.add_argument("--prior-view", choices=("window", "still", "bare"), default="window", help="what the prior reads")
    parser.add_argument("--prior-shun", type=float, default=0.0, help="how much the water that the prior says a plan leads into counts against it")
    parser.add_argument("--prior-heed", type=float, default=0.0, help="how much the danger that the prior says a plan goes into counts against it (3 in the tests)")
    parser.add_argument("--prior-sure", type=float, default=1.0, help="with --prior-fair, a button or push the prior finds likelier than this is done at once")
    parser.add_argument("--prior-lead", type=int, default=0, help="the frame of its plan the prior plays now: 2 as its commands show that much later")
    parser.add_argument("--prior-fair", action="store_true", help="pushes and presses as often as the prior's chances say")
    parser.add_argument("--residual", action="store_true", help="with --prior: learn a residual on it, KL to it")
    parser.add_argument("--plain-jobs", type=int, default=0, help="first these jobs of the prior with no noise")
    parser.add_argument("--stop-after-jobs", type=int, default=0)
    parser.add_argument("--coach", help="who takes the controller for a while, over and over: a bot (grizzco-bot), or 'drill', the rules of rl/drill.py")
    parser.add_argument("--coach-grid", type=Path, help="the stage's height map it reads: the bot's .grid, the drill's .npz")
    parser.add_argument("--coach-args", default="", help="its further arguments")
    parser.add_argument("--policy-seconds", type=float, nargs=2, default=(1.0, 5.0), help="how long the policy plays, from and to")
    parser.add_argument("--coach-seconds", type=float, nargs=2, default=(4.0, 8.0), help="and then the coach")
    parser.add_argument("--textures", type=Path, help="the emulator's texture socket, for a coach that reads the map of ink")
    parser.add_argument("--emulator-build", default="ryubing-next3")
    parser.add_argument("--frames-per-decision", type=int, default=FRAMES_PER_DECISION)
    parser.add_argument("--all-video", action="store_true", help="keep every job's video")
    parser.add_argument("--weapon", type=int, default=20040, help="every job's: Splattershot")
    parser.add_argument("--weapons", type=int, nargs="+", help="several, a job each in turn, instead of --weapon")
    parser.add_argument("--known-share", type=float, default=0.5, help="of training jobs, on seed-sets.json's seeds")
    parser.add_argument("--only-random", action="store_true")
    parser.add_argument("--eval-every", type=int, default=50, help="episodes")
    parser.add_argument("--eval-jobs", type=int, default=2)
    parser.add_argument(
        "--video-root", type=Path, default=Path("/home/cjr/.cache/nosnap/backup-rl"), help="the backup pool's mount"
    )
    parser.add_argument(
        "--video-gb",
        type=float,
        default=200.0,
        help="the run's video, at most; budget.json beside it may say otherwise",
    )
    parser.add_argument(
        "--video-floor-gb", type=float, default=187.0, help="free on this host below which no job encodes a video"
    )
    parser.add_argument("--collect-tokens", type=int, default=0, help="keep this many frames' raw tokens")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    for name in ("out", "replay", "procon", "lab", "proxy", "encoder", "pca", "prior", "coach_grid"):
        value = getattr(args, name)
        if value is not None:
            setattr(args, name, value.resolve())
    torch.set_num_threads(4)
    loop = Loop(args)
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
        loop.env.down()  # never an emulator left without its run
        if loop.teacher is not None and args.coach != "drill":
            loop.teacher.close()


if __name__ == "__main__":
    main()
