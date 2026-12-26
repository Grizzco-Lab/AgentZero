"""The large model with its memory (``python -m agentzero.rl.big``, queue entry ``rl-big``): ev13's own weights
and its 8 s window, the state's tokens gated from zero, with what the small actor taught: the decomposed
critics as they are, cloning from a person's jobs and from the bot's replay with no teacher jobs, and a job's
first 8 s learned too. A teacher (``grizzco-bot serve``) plays jobs of its own with frames, whose positions are
data and what is copied. It starts from ev13 and the critics of a small run's save (``--critics``), or from a model
made without a console (``--offline``, ``--start``)."""

import argparse
import json
import signal
import time
from pathlib import Path

import numpy as np
import torch

from agentzero.data.controller import BUTTON_NAMES
from agentzero.policy.events import split_direct
from agentzero.rl import obs as O
from agentzero.rl import reset as R
from agentzero.rl import reward as W
from agentzero.rl import stages as G
from agentzero.rl import state as S
from agentzero.rl import train2 as T2
from agentzero.rl import train3 as T3
from agentzero.rl import vision as V
from agentzero.rl.driver2 import BUTTONS, FRAMES_PER_POSITION, Driver2
from agentzero.rl.policy2 import StatePolicy
from agentzero.rl.regroup import rescale
from agentzero.rl.replay2 import PLANS, Mixed, Replay2
from agentzero.rl.sac2 import Sac2Config
from agentzero.rl.sac3 import Sac3
from agentzero.rl.small import TEACHER_MODE, Cloning, TeacherJobs
from agentzero.rl.stages import Stages
from agentzero.rl.teach import loss_of

CLONE_BATCH = 16
"""Each of the two: the actor's own step reads 32 at once."""
STICK_NOISE = 0.2
"""Of the stick's push, on top of the plan the model drew: its own choice among plans is most of the variety."""
CAMERA_NOISE_DPS = 15.0
"""Gyro deg/s, as the small actor's cap: more took the camera off anything it aimed at."""
BUTTON_FLIP = 0.01
"""A button against what was drawn, each way, about 1 press in 50 as the small actor's: rl-v3's 15% had it
jumping and diving all job."""
Y_FLIP = 0.001
"""Y recenters the camera: much rarer."""
BETA_START = 0.2
"""The KL's weight at first. Its target (5 nats, far above the 1 of a run with nothing else to hold it) makes it a
leash against wandering and no more: what holds this model is cloning, and ev13, the KL's copy, is a copycat."""


STOP = "STOP"
"""As the queue reads a program's source: this one stops on that file, with its state saved."""
GATES_LR = 2e-3
"""The state's gates, against 3e-4 for the rest that is new: at 20,000 updates they were at .05 and shutting them
changed a chance of firing by .02 to .06, so what it fired from was the frames, the copycat's road."""
STILL_SHARE = 0.5
"""Of each batch that is copied, its window held still at the newest position: what it just did is not in it, so that
what says to fire is the moment and the state."""
REACTS_EVERY = 5000
"""Updates between readings of whether it fires at what it sees, which go in the metrics."""


class BigDriver(Driver2):
    """A teacher's position needs only its token: the model's reading takes time the teacher's look does not have."""

    teacher = False

    @torch.no_grad()
    def position(self, frames, o, main: int, index: int) -> dict:
        if not self.teacher:
            return super().position(frames, o, main, index)
        base = self.policy.base
        with torch.autocast("cuda", torch.bfloat16):
            x = V.tokens_of(base.frame_encoder(frames[None]))
            self.raw = x.detach().float().view(33, 512)
            token = x.unflatten(-1, (-1, self.config.d_model))[:, 0]
            fused = base.fuse(token[:, None], {})[:, 0]
            self.token = fused.detach().float()[0]
            self.windows.append(fused)
        return {
            "scores": np.zeros(PLANS, np.float32),
            "plans": np.zeros((PLANS, 7, 4), np.float32),
            "buttons": np.zeros((3, len(BUTTONS)), np.float32),
            "pushed": np.zeros(3, np.float32),
        }


class BigSac(Cloning, Sac3):
    clone_batch = CLONE_BATCH

    def __init__(self, policy: StatePolicy, config: Sac2Config, device: str, stages: Stages):
        super().__init__(policy, config, device, stages)
        self.set_cloning()
        self.tok = None
        self.footage = None  # a player's who is not the teacher, for reading what it fires at
        old, new = policy.trainable()
        gates = [policy.state_gates, policy.attack_gates, policy.terrain_gates]
        rest = [p for p in new if not any(p is g for g in gates)]
        self.opt_actor = torch.optim.Adam(
            [
                {"params": old, "lr": config.lr_old},
                {"params": rest, "lr": config.lr_new},
                {"params": gates, "lr": GATES_LR},
            ]
        )

    def _copy_at(self, replay, at: np.ndarray, everything: bool) -> tuple:
        """A person's or a teacher's position: the buttons and the push, the plan nearest what they did,
        its score and its numbers."""
        o = replay.state(at, self.device)
        numbers, pressed = replay.action(at, self.device)
        windows = replay.windows(at, self.device)
        still = torch.rand(len(at), device=windows.device) < STILL_SHARE
        windows[still] = windows[still, -1:].expand(-1, windows.shape[1], -1)
        read = self.policy.read(windows, self.tok(o["vision"]), o, o["weapon"], again=True)
        parts = loss_of(self, read, numbers, pressed)
        out = {f"clone_{k}": float(v.detach()) for k, v in parts.items() if k != "total"}
        return parts["total"], out

    def actor_extra(self, tok, rng) -> tuple:
        self.tok = tok
        total, out = 0.0, {}
        weight = self.clone_weight()
        if weight:
            clone, cloned = self._clone_loss(rng)
            total = total + weight * clone
            out |= cloned | {"clone_weight": weight}
        weight = self.person_weight()
        if weight:
            places, chances = self._person_chances()
            at = np.sort(rng.choice(places, self.clone_batch, p=chances))
            clone, theirs = self._copy_at(self.person_replay, at, True)
            total = total + weight * clone
            out |= {f"person_{k}": v for k, v in theirs.items()} | {"person_weight": weight}
        return total, out

    def update(self, replay, tok, rng) -> dict:
        out = super().update(replay, tok, rng)
        if self.steps % REACTS_EVERY == 0 and self.clone_replay.size:
            # The teacher's footage is where it chose not to fire; the small actor's is where ev13 was read
            for label, footage in (("", self.clone_replay), ("small ", self.footage)):
                for where, numbers in reacts(self, footage, tok, self.device, rng).items():
                    for name, value in (numbers or {}).items():
                        out[f"reacts {label}{where} {name}"] = value
        return out

    def state(self) -> dict:
        return super().state() | {"clone_from": self.clone_from, "person_from": self.person_from}

    def load(self, state: dict) -> None:
        # A save from before the gates had their own rate: its optimizer no longer fits, and starts again
        if len(state["opt_actor"]["param_groups"]) != len(self.opt_actor.param_groups):
            state = {**state, "opt_actor": self.opt_actor.state_dict()}
        super().load(state)
        self.clone_from = state.get("clone_from")
        self.person_from = state.get("person_from")


def set_up_cloning(sac: BigSac, person, bot, args) -> None:
    sac.person_replay = person
    sac.person_start, sac.person_floor = args.person_start, args.person_floor
    sac.clone_replay, sac.clone_all = bot, True
    sac.clone_start, sac.clone_floor, sac.clone_decay = args.clone_start, args.clone_floor, args.clone_decay
    names = bot.folder / "tasks.json"
    sac.task_names = json.loads(names.read_text()) if names.exists() else []


def load_critics(sac: BigSac, path: Path) -> None:
    """A small run's critics, in the scales of now."""
    saved = torch.load(path, map_location="cpu", weights_only=False)["sac"]
    print("rescaled", rescale(saved["critic"]), rescale(saved["target"]), flush=True)
    sac.critic.load_state_dict(saved["critic"])
    sac.target.load_state_dict(saved["target"])


class LoopBig(TeacherJobs, T3.Loop3):
    def __init__(self, args):
        fresh = not (args.resume and (args.out / "resume.pt").exists())
        super().__init__(args)
        self.learner.replay.growing = [self.bot_replay]
        self.live.frame_number = lambda: self.env.frames.numbers[self.env.frames.newest]
        if fresh and args.start:
            state = torch.load(args.start, map_location=self.device, weights_only=False)
            self.sac.load(state)
            # Its updates were of the replays alone: the run's own count starts here
            self.sac.steps, self.sac.actor_steps = 0, 0
            self.sac.clone_from, self.sac.person_from = None, None
            self.say(f"the model made offline, {args.start}")
        elif fresh and args.critics:
            load_critics(self.sac, args.critics)
            self.say(f"ev13, and the critics of {args.critics}")

    def make_driver(self) -> BigDriver:
        return BigDriver(self.args.prior, self.device, self.rng)

    def context(self) -> int:
        return 1  # a job's first positions too: a window fills with its first

    def make_sac(self, config) -> BigSac:
        self.set_up()
        self.set_up_teacher()
        config.actor_after = 0  # the critics come from a save, and nothing is learned before them
        config.beta_start = BETA_START
        return BigSac(self.driver.policy, config, self.device, self.stages)

    def shares(self, person, pca) -> list:
        out = super().shares(person, pca)
        vision = (V.TOKENS, pca["basis"].shape[1])
        self.bot_replay = Replay2(self.args.bot_replay, self.args.bot_capacity, 512, vision, self.context())
        set_up_cloning(self.sac, person, self.bot_replay, self.args)
        self.sac.footage = self.rule_replay
        return [*out, (self.bot_replay, self.args.bot_share)]

    def next_choice(self, mode: str, fixed: bool = False):
        """Evaluation on the sweep's 12, as a run without ``--one-seed`` has it. Every other job: the person's seed
        (the sweep's last, ``--person-seed-share``), one of the 12 (``--sweep-seed-share``), else a fresh one."""
        if mode != "eval" and self.args.one_seed is None:
            draw = self.rng.random()
            if draw < self.args.person_seed_share:
                return R.JobChoice(self.sweep_seeds[-1], self.args.weapon, "person")
            if draw < self.args.person_seed_share + self.args.sweep_seed_share:
                seed = self.sweep_seeds[int(self.rng.integers(0, G.ROW_JOBS))]
                return R.JobChoice(seed, self.args.weapon, "sweep")
        return super().next_choice(mode, fixed)

    def keep_in(self, mode: str):
        """Evaluation's jobs too: without noise it walks into the water before the wave (rows of 11-06), the
        critics see too little of that in its noisy jobs, and it is all it has to learn from."""
        return self.replay if mode == "eval" else super().keep_in(mode)

    def job_mode(self) -> str:
        if self.args.plain:
            return "plain"
        return TEACHER_MODE if self.args.bot and self.teacher_due() else "train"

    def reset_job(self):
        """A little time for the learner before the next job, which at this model's speed a reset's seconds
        alone do not give it: up to ``--catch-up-s``, while it is under its updates per position."""
        self.live.phase = "reset"
        self.learner.go.set()
        until = time.monotonic() + self.args.catch_up_s
        while time.monotonic() < until and self.sac.steps < self.args.utd * self.learner.replay.size:
            self.stop_check()
            time.sleep(0.2)
        return super().reset_job()

    def act(self, mode, plain, pressed, noise, uniform):
        """Its own drawing among plans and of buttons, and a little on top in a training job."""
        if mode == TEACHER_MODE:
            return self.teacher_act()
        if mode == "train":
            rest, full = T2.T.STICK_REST[0], T2.T.STICK_FULL
            lx = np.clip((plain[0] - rest[0]) / full, -0.999, 0.999)
            ly = np.clip((plain[1] - rest[1]) / full, -0.999, 0.999)
            plain = plain.copy()
            plain[0] = rest[0] + full * np.tanh(np.arctanh(lx) + STICK_NOISE * noise[0])
            plain[1] = rest[1] + full * np.tanh(np.arctanh(ly) + STICK_NOISE * noise[1])
            plain[2:] += CAMERA_NOISE_DPS * noise[2:]
            flip = np.full(len(BUTTONS), BUTTON_FLIP)
            flip[BUTTONS.index("y")] = Y_FLIP
            pressed = np.where(uniform > 1 - flip, True, np.where(uniform < flip, False, pressed))
        return super().act("plain", plain, pressed, noise, uniform)


@torch.no_grad()
def measure(sac: BigSac, replay: Replay2, places: np.ndarray, tok, device: str) -> dict:
    """The model on a job's positions against what the person did: the camera, the presses, the starts of
    them (the copycat's weak point), and the KL to the frozen copy."""
    rows = {k: [] for k in ("yaw", "stick", "press", "kl")}
    for start in range(0, len(places), 32):
        at = places[start : start + 32]
        o = replay.state(at, device)
        with torch.autocast("cuda", torch.bfloat16):
            read = sac.policy.read(replay.windows(at, device), tok(o["vision"]), o, o["weapon"])
        d = sac.distribution(read)
        push = torch.stack([1 - d["pushed"], d["pushed"]], -1)[:, None, :, None]
        mean = ((d["action"] * push).sum(2) * d["pi"][..., None]).sum(1)
        parts = split_direct(read["direct"].float()[:, :FRAMES_PER_POSITION], totals=True, plans=True)
        press = torch.sigmoid(parts["buttons"][..., sac.indices]).mean(1)
        rows["yaw"].append(mean[:, 2].cpu())
        rows["stick"].append(mean[:, :2].cpu())
        rows["press"].append(press.cpu())
        rows["kl"].append(sac.kl(read, replay.frozen(at, device))["total"].cpu())
    yaw, stick, press = (torch.cat(rows[k]).numpy() for k in ("yaw", "stick", "press"))
    numbers, truth = replay.action(places, "cpu")
    numbers, truth = numbers.numpy(), truth.numpy() > 0
    out = {"yaw r": round(float(np.corrcoef(yaw, numbers[:, 2])[0, 1]), 3)}
    out["stick r"] = round(float(np.corrcoef(stick.ravel(), numbers[:, :2].ravel())[0, 1]), 3)
    down = press > 0.5
    f1 = (2 * (down & truth).sum(0)) / np.maximum(down.sum(0) + truth.sum(0), 1)
    out["F1"] = {b: round(float(f), 2) for b, f in zip(BUTTONS, f1)}
    zr = BUTTONS.index("zr")
    seen = np.array(replay.columns["seen"][places], np.int64)
    begun = truth[1:, zr] & ~truth[:-1, zr] & (seen[1:] > 0)
    off = ~truth[1:, zr] & ~truth[:-1, zr]
    out["zr chance at its starts"] = round(float(press[1:, zr][begun].mean()), 3) if begun.any() else None
    out["zr chance while off"] = round(float(press[1:, zr][off].mean()), 3)
    out["kl"] = round(float(torch.cat(rows["kl"]).mean()), 3)
    return out


@torch.no_grad()
def reacts(sac: BigSac, replay: Replay2, tok, device: str, rng) -> dict:
    """The copycat's test: on footage of a player who has not fired for 1 s, does the model fire at a lesser
    Salmonid near and on target, and less at one far off the aim? Also with the window held still at the newest
    position, which shows what it fires from besides the footage's past. A model that mirrors the footage
    does not fire: ev13 on a bot's footage predicted a player doing nothing."""
    c = replay.columns
    n = replay.size
    zr = np.array(c["buttons"][:n, BUTTONS.index("zr")]) > 0
    fired = np.convolve(zr.astype(np.int64), np.ones(10, np.int64))[:n]
    seen = np.array(c["seen"][:n], np.int64)
    numbers = np.array(c["salmonids"][:n, :, :], np.float32)[:, :, [3, 7]]
    kinds = np.array(c["kinds"][:n], np.int64)
    lesser = (kinds == W.KIND_CHUM) | (kinds == W.KIND_COHOCK) | (kinds == W.KIND_SMALLFRY)
    near = lesser & (numbers[..., 0] * O.UNITS < 10)
    on = (near & (numbers[..., 1] * 180 <= 10)).any(1)
    off = near.any(1) & ~(near & (numbers[..., 1] * 180 <= 40)).any(1)
    ink = np.array(c["players"][:n, 0, S.PLAYER_INK], np.float32) >= 0.1
    quiet = (fired == 0) & (seen >= 10) & ink
    out = {}
    for name, where in (("on target", on & quiet), ("off target", off & quiet)):
        places = np.flatnonzero(where)
        if len(places) > 128:
            places = np.sort(rng.choice(places, 128, replace=False))
        if not len(places):
            out[name] = None
            continue
        row, still = [], []
        for start in range(0, len(places), 32):
            at = places[start : start + 32]
            o = replay.state(at, device)
            windows = replay.windows(at, device)
            for keep, w in ((row, windows), (still, windows[:, -1:].expand_as(windows))):
                with torch.autocast("cuda", torch.bfloat16):
                    read = sac.policy.read(w, tok(o["vision"]), o, o["weapon"])
                parts = split_direct(read["direct"].float()[:, :FRAMES_PER_POSITION], totals=True, plans=True)
                keep.append(torch.sigmoid(parts["buttons"][..., sac.indices[BUTTONS.index("zr")]]).mean(1).cpu())
        out[name] = {
            "positions": len(places),
            "zr": round(float(torch.cat(row).mean()), 3),
            "zr still": round(float(torch.cat(still).mean()), 3),
        }
    return out


def save_atomic(sac: BigSac, path: Path) -> None:
    temp = path.with_suffix(".tmp")
    torch.save(sac.state(), temp)
    temp.replace(path)


def offline(args) -> None:
    """The first model, or with ``--hold-out`` a check of what it copies on a job it never copies: no console."""
    device = args.device
    pca_saved = torch.load(args.pca, weights_only=True)
    pca = V.Pca(pca_saved, device)
    tok = lambda z: ((z * pca.pca_scale) @ pca.pca_basis.T + pca.pca_mean)[:, 1:]
    vision = (V.TOKENS, pca_saved["basis"].shape[1])
    open_replay = lambda folder, capacity: Replay2(folder, capacity, 512, vision, 1)
    person = open_replay(args.person_replay, args.person_capacity)
    bot = open_replay(args.bot_replay, args.bot_capacity)
    small = open_replay(args.rule_replay, args.rule_capacity)
    policy = StatePolicy(args.prior, device)
    config = Sac2Config(lr_old=args.lr_old, lr_new=args.lr_new, kl_target=args.kl_target, n_step=args.n_step)
    config.actor_after, config.beta_start = 0, BETA_START
    sac = BigSac(policy, config, device, Stages())
    sac.indices = [BUTTON_NAMES.index(b) for b in BUTTONS]
    set_up_cloning(sac, person, bot, args)
    load_critics(sac, args.critics)
    # A pass stopped goes on from what it saved, its count with it
    begin = args.start or (args.out_start if args.out_start and args.out_start.exists() else None)
    if begin:
        sac.load(torch.load(begin, map_location=device, weights_only=False))
        print("from", begin, "at", sac.steps, flush=True)
    mixed = Mixed(small, [(person, args.person_share), (bot, args.bot_share)])
    rng = np.random.default_rng(args.seed)
    jobs = np.cumsum(np.array(person.columns["seen"][: person.size]) == 0) - 1
    held = np.array([], np.int64)
    if args.hold_out is not None:
        held = np.flatnonzero((jobs == args.hold_out) & person._good(np.arange(person.size), 1))
        sac.person_left_out = jobs == args.hold_out
    train = np.flatnonzero((jobs != args.hold_out) & person._good(np.arange(person.size), 1))[::4]

    def show(when) -> None:
        place = np.random.default_rng(1)
        print(when, "copied", measure(sac, person, train, tok, device), flush=True)
        if len(held):
            print(when, "held out", measure(sac, person, held, tok, device), flush=True)
        print(when, "reacts, small's footage", reacts(sac, small, tok, device, place), flush=True)
        print(when, "reacts, bot's footage", reacts(sac, bot, tok, device, place), flush=True)

    show("before")
    started = time.time()
    busy = 0.0
    window: list[dict] = []
    stop = args.out / STOP
    # The queue cancels what it cannot tell takes STOP: a cancel saves too
    signal.signal(signal.SIGTERM, lambda *_: stop.touch())
    first = sac.steps + 1
    for step in range(first, args.offline + 1):
        if stop.exists():
            if args.out_start:
                save_atomic(sac, args.out_start)
            stop.unlink(missing_ok=True)
            print("stopped at", sac.steps, flush=True)
            return
        began = time.time()
        window.append(sac.update(mixed, tok, rng))
        took = time.time() - began
        busy += took
        if args.duty < 1.0:
            time.sleep(took * (1.0 / args.duty - 1.0))
        if step % args.show_every == 0:
            keys = (
                "loss_q",
                "value",
                "kl",
                "beta",
                "state_gate",
                "person_clone_score",
                "person_clone_vector",
                "clone_score",
            )
            means = {k: round(float(np.mean([w[k] for w in window if k in w])), 3) for k in keys}
            print(
                step,
                f"{(step - first + 1) / (time.time() - started):.1f}/s, busy {(step - first + 1) / busy:.1f}/s,",
                f"GPU {torch.cuda.max_memory_allocated() / 2**30:.2f} GiB,",
                means,
                flush=True,
            )
            window = []
            show(step)
        if args.out_start and step % args.save_every == 0:
            save_atomic(sac, args.out_start)
    if args.out_start:
        save_atomic(sac, args.out_start)
        print("saved", args.out_start, flush=True)


def make_parser() -> argparse.ArgumentParser:
    parser = T3.make_parser()
    parser.add_argument("--bot", type=Path, help="a teacher: grizzco-bot, its serve; none and no jobs of its")
    parser.add_argument("--bot-grid", type=Path, help="its map of the stage")
    parser.add_argument("--bot-args", help="further arguments of its serve")
    parser.add_argument("--bot-first", type=int, default=12, help="its jobs before any of the model's")
    parser.add_argument("--bot-every", type=int, default=4, help="then one job in this many is its")
    parser.add_argument("--bot-replay", type=Path, required=True, help="its positions, a folder of their own")
    parser.add_argument("--bot-capacity", type=int, default=80_000)
    parser.add_argument("--bot-share", type=float, default=0.35)
    parser.add_argument("--person-start", type=float, default=1.0, help="a person's jobs: cloning's weight at first")
    parser.add_argument("--person-floor", type=float, default=0.5, help="and where it stays")
    parser.add_argument("--clone-start", type=float, default=2.0, help="the bot's: cloning's weight at first")
    parser.add_argument("--clone-floor", type=float, default=1.0, help="and where it stays")
    parser.add_argument("--clone-decay", type=float, default=20000.0, help="actor updates to fall by e")
    parser.add_argument("--start", type=Path, help="the model made offline: the run's start")
    parser.add_argument("--person-seed-share", type=float, default=0.15, help="of jobs on the person's seed")
    parser.add_argument("--sweep-seed-share", type=float, default=0.35, help="of jobs on the 12; the rest fresh seeds")
    parser.add_argument("--catch-up-s", type=float, default=30.0, help="most a job waits for the learner")
    parser.add_argument("--offline", type=int, default=0, help="this many updates on the replays, and no console")
    parser.add_argument("--critics", type=Path, help="offline: a small run's resume.pt, whose critics it starts from")
    parser.add_argument("--hold-out", type=int, help="offline: this job of the person's is never copied")
    parser.add_argument("--out-start", type=Path, help="offline: where the model goes")
    parser.add_argument("--duty", type=float, default=1.0, help="offline: the share of time it may use the GPU")
    parser.add_argument("--show-every", type=int, default=500)
    parser.add_argument("--save-every", type=int, default=2000, help="offline: updates between saves")
    parser.set_defaults(rule_every=0, rule_share=0.05, person_share=0.15, learn_after=500, utd=3.0, kl_target=5.0)
    return parser


def main() -> None:
    parser = make_parser()
    args = parser.parse_args()
    if args.offline:
        args.out.mkdir(parents=True, exist_ok=True)
        offline(args)
        return
    extra = ("rule_replay", "terrain", "bot", "bot_grid", "bot_replay", "start", "critics", "textures")
    T2.run_main(parser, LoopBig, extra_paths=extra)


if __name__ == "__main__":
    main()
