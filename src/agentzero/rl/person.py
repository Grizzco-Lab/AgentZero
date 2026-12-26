"""A person's recorded jobs as positions, as if the policy had played them
(``python -m agentzero.rl.person``): tokens from the same frozen encoder over the video's
frames, rows joined by the video's ``.frames.bin``, the action from ``controller.bin`` mapped
into the same 4 numbers and 5 buttons, the reward by the same table, the frozen copy's
outputs computed here. They go in a replay of their own, permanent, of which a share of each
batch is drawn (:class:`Mixed`).

The pictures' frames at 30 a second, a position every third, as live; a row is the first with
``f`` at or past its frame's, the pairing the policy sees when acting.
"""

import argparse
import json
import subprocess
from dataclasses import dataclass
from pathlib import Path

import gameplay_data
import numpy as np
import torch

from agentzero.data.controller import BUTTON_NAMES
from agentzero.rl import reset as R
from agentzero.rl import reward as W
from agentzero.rl import state as S
from agentzero.rl import vision as V
from agentzero.rl.driver2 import BUTTONS, FRAMES_PER_POSITION, frozen_summary, tensors
from agentzero.rl.policy2 import StatePolicy, weapon_expert
from agentzero.rl.replay2 import Replay2
from agentzero.rl.rows import Row, parse_header, parse_row, row_size
from agentzero.rl.terrain import Terrain

STICK_FULL = 1500.0
GYRO_REST = np.array((21.0, -28.0, 4.0))
GYRO_LSB = 0.07
"""Deg/s per raw of the gyro (``train2``)."""
LEFT_REST = np.array((2100.0, 1847.0))
RIGHT_REST_X = 2100.0
"""As the turn's fit counts it: ``x = a yaw + b (stick_x - 2100)``."""
RIGHT_DEADZONE = 0.1 * STICK_FULL
"""The emulator's own (``ryubing-controller.json``): inside it the camera does not turn."""
YAW_SCALE = 1.44
"""A person's gyro turned the camera 2.67 to 2.95 deg/s per deg/s with the right stick accounted for (r 0.89 to
0.92, the two sessions of 2026-11-05); what the loop sends turned it about 1.95. So their yaw in the numbers
that would turn the camera as much."""
YAW_PER_RIGHT = -0.088
"""Gyro deg/s, in those numbers, per raw of the right stick off rest: it turned the camera 0.171 deg/s a raw
in the same fit. A person turns with it more than the turn's fit allows for."""
FPS = 30.0
POSITION_MS = 1000.0 * FRAMES_PER_POSITION / FPS
FRAME_MS = 1000.0 / FPS


@dataclass
class Controls:
    """A session's controller, on host Unix ms."""

    time_ms: np.ndarray
    buttons: np.ndarray  # [N, 5]
    left: np.ndarray  # [N, 2], over the full push
    right_x: np.ndarray  # [N], raw off rest
    imu_ms: np.ndarray
    gyro: np.ndarray  # [S, 3] deg/s, its rest off


def read_controls(folder: Path) -> Controls:
    d = gameplay_data.read_controller(folder / "controller.bin")
    session = json.loads((folder / "session.json").read_text())
    offset = float((session.get("proxy") or {}).get("clock_offset_ms") or 0.0)
    sticks = np.asarray(d["sticks"], np.float64)
    gyro = np.asarray(d["gyro"], np.float64)
    gyro = gyro - np.median(gyro, 0)
    gyro[:, 2] *= YAW_SCALE
    right = sticks[:, 2] - RIGHT_REST_X
    return Controls(
        time_ms=np.asarray(d["time_ms"], np.float64) + offset,
        buttons=np.asarray(d["buttons"])[:, [BUTTON_NAMES.index(b) for b in BUTTONS]],
        left=(sticks[:, :2] - LEFT_REST) / STICK_FULL,
        right_x=np.where(np.abs(right) < RIGHT_DEADZONE, 0.0, right),
        imu_ms=np.asarray(d["imu_time_ms"], np.float64) + offset,
        gyro=gyro,
    )


def controls_of_actions(folder: Path, unix_minus_mono: int) -> Controls:
    """A job of the run's as if its ``actions.jsonl`` were a controller, for :func:`import_session`."""
    actions = [json.loads(line) for line in (folder / "actions.jsonl").read_text().splitlines()]
    time_ms = np.array([(a["t_ns"] + unix_minus_mono) / 1e6 for a in actions])
    gyro = (np.array([a["gyro"] for a in actions], np.float64) - GYRO_REST) * GYRO_LSB
    return Controls(
        time_ms,
        np.array([[b in a["buttons"] for b in BUTTONS] for a in actions]),
        (np.array([a["left_stick"] for a in actions]) - LEFT_REST) / STICK_FULL,
        np.zeros(len(actions)),
        time_ms,
        gyro,
    )


def action_over(c: Controls, a: float, b: float, yaw_per_right: float) -> tuple[np.ndarray, np.ndarray]:
    """What the person held over ``[a, b)`` ms: the 4 numbers (the right stick folded into
    yaw, as ``camera_as_gyro`` holds it) and the 5 buttons by majority."""
    i, j = np.searchsorted(c.time_ms, (a, b))
    if j <= i:  # no report in it: the one standing
        i = max(min(i, len(c.time_ms)) - 1, 0)
        j = i + 1
    left = c.left[i:j].mean(0)
    p, q = np.searchsorted(c.imu_ms, (a, b))
    rate = c.gyro[p:q].mean(0) if q > p else np.zeros(3)
    yaw = float(rate[2]) + yaw_per_right * float(c.right_x[i:j].mean())
    numbers = np.array(
        (np.clip(left[0], -1, 1), np.clip(left[1], -1, 1), np.tanh(yaw / 100.0), np.tanh(float(rate[1]) / 100.0)),
        np.float32,
    )
    return numbers, c.buttons[i:j].mean(0) >= 0.5


def read_state(path: Path) -> tuple[list[Row], int]:
    """A session's rows and its header's Unix less monotonic ns."""
    data = path.read_bytes()
    layout = parse_header(data[:64])
    unix_minus_mono = int.from_bytes(data[8:16], "little", signed=True)
    rows, at = [], layout.file_header
    while at + 2 <= len(data):
        size = row_size(data[at : at + 2])
        if size == 0 or at + size > len(data):
            break
        rows.append(parse_row(data[at : at + size], layout))
        at += size
    return rows, unix_minus_mono


def jobs_of(rows: list[Row]) -> list[tuple[int, int]]:
    """Each job in the rows, from the hand-over (its entry over) to its end (the first
    row of its death, its result or clear, or the last of the job), as ``(first, last)``."""
    jobs, first = [], None
    ready = True  # a job's rest after its end is not a job; the next begins with an entry
    for i, r in enumerate(rows):
        p = r.player
        gone = not r.in_job or p is None
        if first is None:
            if gone or (p is not None and p.motion in R.ENTRY_MOTIONS):
                ready = True
            elif ready and p.hp > 0 and r.quota > 0 and not W.is_dead(r) and p.motion != 0xFFFF:
                first = i
            continue
        if gone or W.is_dead(r) or p.motion in R.MOTIONS_OF_RESULT or (r.wave >= 2 and r.timer_frames == -1):
            jobs.append((first, i))
            first, ready = None, False
    if first is not None:
        jobs.append((first, len(rows) - 1))
    return jobs


class Pictures:
    """A video's frames in order at 640 x 360, on the device, the newest 3 kept."""

    def __init__(self, path: Path, device: str):
        self.process = subprocess.Popen(
            ["ffmpeg", "-loglevel", "error", "-threads", "2", "-i", str(path), "-vf", "scale=640:360:flags=bilinear",
             "-pix_fmt", "rgb24", "-f", "rawvideo", "-"],
            stdout=subprocess.PIPE,
            bufsize=1 << 24,
        )  # fmt: skip
        self.device = device
        self.index = -1
        self.kept: list[torch.Tensor] = []

    def to(self, index: int) -> torch.Tensor:
        """uint8 ``[3, 3, 360, 640]``, frames ``index - 2`` to ``index``."""
        n = 640 * 360 * 3
        while self.index < index:
            data = self.process.stdout.read(n)
            if len(data) < n:
                raise EOFError("the video ended")
            self.index += 1
            frame = torch.from_numpy(np.frombuffer(data, np.uint8).copy()).view(360, 640, 3).permute(2, 0, 1)
            self.kept = (self.kept + [frame])[-3:]
        stack = [self.kept[0]] * (3 - len(self.kept)) + self.kept
        return torch.stack(stack).to(self.device)

    def close(self) -> None:
        self.process.kill()
        self.process.wait()


def import_session(
    folder: Path, policy: StatePolicy, pca: V.Pca, replay: Replay2, device: str, weapon_id: int,
    controls: Controls | None = None,
    world=None,
) -> dict:  # fmt: skip
    """A session's jobs into ``replay``, past its end never; what went in. ``controls``:
    in place of its ``controller.bin``."""
    controls = controls or read_controls(folder)
    rows, unix_minus_mono = read_state(folder / "state.bin")
    row_f = np.array([r.f for r in rows])
    jobs = jobs_of(rows)
    yaw_per_right = YAW_PER_RIGHT
    done = {"jobs": 0, "positions": 0, "reward": 0.0, "kills": 0, "eggs": 0, "seconds": 0.0, "full": 0}
    session = json.loads((folder / "session.json").read_text())
    for segment in session["video"]["segments"]:
        video = folder / segment["file"]
        numbers = np.asarray(gameplay_data.read_video_frames(video), np.int64)
        pictures = Pictures(video, device)
        try:
            for first, last in jobs:
                in_video = np.flatnonzero((numbers >= rows[first].f) & (numbers <= rows[last].f))
                if len(in_video) < 2 * FRAMES_PER_POSITION:
                    continue
                if replay.size + len(in_video) // FRAMES_PER_POSITION + 2 > replay.capacity:
                    done["full"] += 1  # permanent places: nothing overwritten
                    continue
                done["jobs"] += 1
                job = _Job(rows, row_f, first, last, controls, unix_minus_mono, yaw_per_right, world)
                job.play(numbers, in_video, pictures, policy, pca, replay, device, weapon_id, done)
        finally:
            pictures.close()
    return done


@dataclass
class _Job:
    rows: list[Row]
    row_f: np.ndarray
    first: int
    last: int
    controls: Controls
    unix_minus_mono: int
    yaw_per_right: float
    world: object = None

    def _at(self, row: Row, length_ms: float) -> tuple[np.ndarray, np.ndarray]:
        t_ms = (row.t_ns + self.unix_minus_mono) / 1e6
        return action_over(self.controls, t_ms, t_ms + length_ms, self.yaw_per_right)

    @torch.no_grad()
    def play(self, numbers, in_video, pictures, policy, pca, replay, device, weapon_id, done) -> None:
        """As an episode of the loop's: a look at each frame, a position at every third."""
        base = policy.base
        indices = [BUTTON_NAMES.index(b) for b in BUTTONS]
        tracks, volley, ink, escapes = S.Tracks(), W.Volley(), W.InkLedger(), W.Escapes()
        windows: list[torch.Tensor] = []
        previous, row_before, row = None, None, None
        last_throw = None
        pending = 0.0
        pending_parts = np.zeros(len(W.GROUP_NAMES), np.float32)
        seen = 0
        at = self.first
        for count, v in enumerate(in_video):
            at = min(max(int(np.searchsorted(self.row_f, numbers[v])), at), self.last)
            row = self.rows[at]
            tracks.update(row)
            if row_before is not None:
                numbers_now, pressed = self._at(row_before, FRAME_MS)
                if pressed[BUTTONS.index("r")]:
                    last_throw = row_before.f
                threw = last_throw is not None and row.f - last_throw <= W.TABLE.threw_within_frames
                events = W.step(
                    row_before, row, zr=bool(pressed[0]), stick=float(np.hypot(*numbers_now[:2])), threw=threw
                )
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
            row_before = row
            died = W.is_dead(row)
            ended = died or at >= self.last
            if count % FRAMES_PER_POSITION and not ended:
                continue
            if previous is not None:
                previous |= {"reward": pending, "parts": pending_parts, "terminal": died, "last": False}
                replay.add(previous)
                done["positions"] += 1
                done["reward"] += pending
            pending = 0.0
            pending_parts = np.zeros(len(W.GROUP_NAMES), np.float32)
            if ended:
                break
            p = row.player
            main = p.main if p.main != 0xFFFF else weapon_id
            expert = weapon_expert(base, main)
            weapon = torch.tensor([expert], device=device)
            frames = pictures.to(int(v))
            tokens = S.encode(row, tracks, volley.features(row.f), self.world)
            with torch.autocast("cuda", torch.bfloat16):
                x = V.tokens_of(base.frame_encoder(frames[None]))
                raw = x.detach().float().view(33, 512)
                x = x.unflatten(-1, (-1, base.config.d_model))
                token, newest = x[:, 0], x[:, 1:]
                fused = base.fuse(token[:, None], {})[:, 0]
                windows = (windows + [fused])[-base.config.context :]
                frozen = policy.frozen_read(torch.stack(windows, 1), newest, tensors(tokens, device), weapon)
            summary = frozen_summary(frozen, indices)
            continuous, buttons = self._at(row, POSITION_MS)
            previous = {
                "token": fused.detach().float()[0].half().cpu().numpy(),
                "vision": pca.compress(raw).half().cpu().numpy(),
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
                "weapon": expert,
                "seen": seen,
                "scores": summary["scores"],
                "plans": summary["plans"],
                "ev13_buttons": summary["buttons"],
                "pushed": summary["pushed"],
                "continuous": continuous,
                "buttons": buttons,
            }
            seen += 1
        if previous is not None:  # the job's closing place, as the loop's
            previous |= {
                "reward": 0.0,
                "parts": np.zeros(len(W.GROUP_NAMES), np.float32),
                "terminal": False,
                "last": True,
            }
            replay.add(previous)
        p = row.player if row is not None else None
        if p is not None:
            done["kills"] += max(p.defeats, 0)
            done["eggs"] += max(row.egg_counts[0][2], 0)
        done["seconds"] += seen / 10.0


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("sessions", type=Path, nargs="+")
    parser.add_argument("--replay", type=Path, required=True, help="the person's own folder")
    parser.add_argument("--capacity", type=int, default=30_000)
    parser.add_argument("--pca", type=Path, required=True)
    parser.add_argument("--prior", type=Path, required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--weapon", type=int, default=20040)
    parser.add_argument("--terrain", type=Path, help="the stage's height map")
    args = parser.parse_args()
    pca_saved = torch.load(args.pca, weights_only=True)
    pca = V.Pca(pca_saved, args.device)
    policy = StatePolicy(args.prior, args.device)
    replay = Replay2(args.replay, args.capacity, 512, (V.TOKENS, pca_saved["basis"].shape[1]))
    for folder in args.sessions:
        world = Terrain.load(args.terrain) if args.terrain else None
        done = import_session(folder, policy, pca, replay, args.device, args.weapon, world=world)
        print(folder.name, done, flush=True)
    replay.save()
    print("positions", replay.size)


if __name__ == "__main__":
    main()
