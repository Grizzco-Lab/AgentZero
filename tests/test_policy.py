"""The policy's pieces on synthetic data: no GPU, no dataset, no network."""

import argparse
import io
import json
import socket
import struct
import subprocess
import sys
import time

import numpy as np
import pytest
import torch

from agentzero.data.controller import BUTTON_NAMES
from agentzero.idm.actions import STICK_CENTER, turn
from agentzero.idm.model import IDM, IDMConfig
from agentzero.policy import play
from agentzero.policy.actions import (
    GYRO_DPS_PER_LSB,
    LEAD_FRAMES,
    camera_as_gyro,
    from_replay,
    lead_frames,
    neutral_action,
    replay_action,
    replay_line,
)
from agentzero.policy.data import PolicyWindows, Track, action_prior
from agentzero.policy.evaluate import references, scored_positions
from agentzero.policy.inventory import press_counts
from agentzero.policy.model import (
    HISTORY,
    Policy,
    PolicyConfig,
    Stream,
    init_from_idm,
)

TINY = PolicyConfig(context=8, d_model=32, layers=1, heads=2, height=64, width=96)
"""A policy small enough for the CPU."""

REPLAY_KEYS = {"t_ms", "buttons", "left_stick", "right_stick", "gyro", "accel", "mix"}
"""The fields procon-rs's replay ``Action`` accepts (it refuses others)."""


def tiny_policy(seed: int = 0) -> Policy:
    torch.manual_seed(seed)
    return Policy(TINY, pretrained=False).eval()


def random_frames(b: int, t: int, seed: int = 0) -> torch.Tensor:
    g = torch.Generator().manual_seed(seed)
    return torch.randint(0, 256, (b, t, 3, 64, 96), generator=g, dtype=torch.uint8)


def test_lead_is_a_reaction_time():
    assert LEAD_FRAMES == 6
    assert lead_frames(120, 80) == 6
    assert lead_frames(0, 0) == 1  # never 0: the frames would show the action


def test_replay_round_trip():
    rng = np.random.default_rng(0)
    for _ in range(20):
        buttons = rng.random(len(BUTTON_NAMES)) < 0.3
        sticks = rng.uniform(0, 4095, 4).astype(np.float32)
        gyro = rng.uniform(-3, 3, 3).astype(np.float32)
        action = replay_action(buttons, sticks, gyro)
        line = replay_line(action, t_ms=40)
        parsed = json.loads(line)
        assert set(parsed) <= REPLAY_KEYS
        assert all(isinstance(v, int) for v in parsed["left_stick"] + parsed["gyro"])
        back = from_replay(parsed)
        np.testing.assert_array_equal(back["buttons"], buttons)
        np.testing.assert_array_equal(back["sticks"], np.rint(sticks))
        # One raw unit is 0.07 deg/s, 0.0023 degrees per frame at 30 fps
        np.testing.assert_allclose(back["gyro"], gyro, atol=GYRO_DPS_PER_LSB / 30)
    # Out-of-range values are clipped to what the report can hold
    action = replay_action(np.zeros(22, bool), [-5, 5000, 2048, 2048], [0, 0, 1e4])
    assert action["left_stick"] == [0, 4095] and action["gyro"][2] == 32767
    assert neutral_action()["buttons"] == []
    assert json_keys(replay_line(neutral_action(), mix=True)) <= REPLAY_KEYS


def test_camera_as_gyro_keeps_the_turn():
    coef = np.array([7.6, -0.0092, -5.0], np.float32)
    bias = np.array([0.05, -0.06, 0.01], np.float32)
    sticks = np.array([2500, 1800, 3400, 2100], np.float32)
    turn_px = np.array([12.5, -3.0], np.float32)
    gyro, new_sticks = camera_as_gyro(turn_px, sticks, coef, bias)
    np.testing.assert_allclose(turn(gyro - bias, new_sticks, coef), turn_px, rtol=1e-5)
    assert new_sticks[2] == STICK_CENTER and gyro[0] == bias[0]
    np.testing.assert_array_equal(new_sticks[[0, 1, 3]], sticks[[0, 1, 3]])


def json_keys(line: str) -> set[str]:
    return set(json.loads(line))


def test_policy_shapes():
    model = tiny_policy()
    out = model(random_frames(2, HISTORY + 8), HISTORY)
    assert out["buttons"].shape == (2, 8, 22)
    assert out["sticks"].shape == (2, 8, 4, 11)
    assert out["gyro"].shape == (2, 8, 3, 21)
    assert out["turn"].shape == (2, 8, 2, 21)
    # Without history, the first frame stands in for it
    assert model(random_frames(1, 5))["buttons"].shape == (1, 5, 22)


@torch.no_grad()
def test_policy_is_causal():
    model = tiny_policy()
    frames = random_frames(1, 8)
    changed = frames.clone()
    k = 5
    changed[:, k:] = 255 - changed[:, k:]
    a, b = model(frames), model(changed)
    for key in a:
        torch.testing.assert_close(a[key][:, :k], b[key][:, :k])
        assert not torch.allclose(a[key][:, k], b[key][:, k])


@torch.no_grad()
def test_stream_matches_the_whole_window():
    model = tiny_policy()
    frames = random_frames(1, 14, seed=1)
    stream = Stream(model)
    steps = [stream.step(frame) for frame in frames[0]]
    # While the stream fits in the context: the forward pass over all of it
    whole = model(frames[:, :8])
    for i in range(8):
        for key in whole:
            torch.testing.assert_close(
                steps[i][key][:, 0], whole[key][:, i], atol=1e-4, rtol=1e-4
            )
    # After that: the last context frames, with the frames before as history
    last = model(frames[:, 14 - 8 - HISTORY :], HISTORY)
    for key in last:
        torch.testing.assert_close(
            steps[-1][key][:, 0], last[key][:, -1], atol=1e-4, rtol=1e-4
        )


def test_policy_starts_from_an_idm():
    torch.manual_seed(0)
    idm = IDM(
        IDMConfig(clip_len=8, d_model=32, layers=1, heads=2, height=64, width=96),
        pretrained=False,
    )
    model = tiny_policy(seed=1)
    counts = init_from_idm(model, {"model": idm.state_dict()})
    # Everything but the camera turn fit, which the IDM keeps elsewhere
    assert counts["kept"] == 1 and counts["copied"] == len(idm.state_dict())
    torch.testing.assert_close(model.encoder.stem.weight, idm.encoder.stem.weight)
    torch.testing.assert_close(
        model.transformer.layers[0].linear1.weight,
        idm.transformer.layers[0].linear1.weight,
    )
    # The same taps, looking back instead of around
    assert model.encoder.stem.padding[0] == 0 and idm.encoder.stem.padding[0] == 2


@pytest.fixture(scope="module")
def counting_video(tmp_path_factory) -> tuple:
    """A lossless 96 x 64 video whose frame ``i`` is grey level ``3 i``."""
    frames = 80
    path = tmp_path_factory.mktemp("video") / "count.mkv"
    raw = b"".join(bytes([3 * i]) * (64 * 96) for i in range(frames))
    subprocess.run(
        ["ffmpeg", "-v", "error", "-f", "rawvideo", "-pix_fmt", "gray"]
        + ["-s", "96x64", "-r", "30", "-i", "pipe:0", "-c:v", "ffv1", str(path)],
        input=raw,
        check=True,
    )
    return path, frames


def counting_track(path, frames: int, ranges) -> Track:
    index = np.arange(frames, dtype=np.float32)
    return Track(
        name="count",
        video=path,
        constant_rate=False,
        mask=np.ones(frames, bool),
        buttons=np.zeros((frames, 22), bool),
        sticks=np.stack([index] * 4, 1),
        gyro=np.zeros((frames, 3), np.float32),
        bias=np.zeros(3, np.float32),
        turn_coef=np.full(3, np.nan, np.float32),
        ranges=ranges,
    )


def test_windows_see_only_the_past(counting_video):
    path, frames = counting_video
    track = counting_track(path, frames, [(0, 40), (50, 80)])
    length, lead = 8, 3
    windows = PolicyWindows(
        [track], length, lead, stride=1, min_context=3, height=64, width=96
    )
    # Every window's frames and targets stay inside one range
    assert len(windows) == (40 - length - lead + 1) + (30 - length - lead + 1)
    for index in (0, 1, 7, len(windows) - 1, 29):
        item = windows[index]
        seen = (item["frames"].float().mean((1, 2, 3)) / 3).round().long()
        start = int(item["frame_index"][0])
        # History: the frames before the window, the first one repeated at
        # the start of the video
        expected = [max(0, start - HISTORY + i) for i in range(HISTORY)]
        assert seen[:HISTORY].tolist() == expected
        # Position p shows frame start + p ...
        assert seen[HISTORY:].tolist() == item["frame_index"].tolist()
        # ... and is scored on the action lead frames later, which no frame
        # of the window up to p shows
        target = item["target_index"]
        assert (target == item["frame_index"] + lead).all()
        assert (item["sticks"][:, 0].long() == target).all()
        for p in range(length):
            assert seen[: HISTORY + p + 1].max() < target[p]
        assert not item["mask"][:2].any() and item["mask"][2:].all()
        in_range = [(a, b) for a, b in track.ranges if a <= start < b]
        assert len(in_range) == 1 and target.max() < in_range[0][1]


def test_lead_zero_is_refused(counting_video):
    path, frames = counting_video
    with pytest.raises(ValueError):
        PolicyWindows([counting_track(path, frames, [(0, 80)])], 8, 0)


def test_scored_positions_cover_each_target_once():
    context, stride = 64, 32
    starts = range(0, 320, stride)
    covered = []
    for s in starts:
        keep = scored_positions(context, s == 0, 16)
        covered += list(range(s + keep.start, s + keep.stop))
    assert covered == list(range(15, 320 - stride + context))


def namespace(**overrides) -> argparse.Namespace:
    values = {"send": None, "dry_run": False, "yes_control_the_switch": False}
    values |= {"video": None, "capture": None, "preview": None}
    return argparse.Namespace(**(values | overrides))


def test_sending_needs_both_flags_and_a_live_source(monkeypatch):
    assert play.send_refusal(namespace()) is None
    live = {"capture": "-f v4l2 -i /dev/video0"}
    assert play.send_refusal(namespace(send="pi:7332", **live))
    assert play.send_refusal(
        namespace(send="pi:7332", dry_run=True, yes_control_the_switch=True, **live)
    )
    assert play.send_refusal(
        namespace(send="pi:7332", yes_control_the_switch=True, video="game.mp4")
    )
    assert (
        play.send_refusal(
            namespace(send="pi:7332", yes_control_the_switch=True, **live)
        )
        is None
    )

    # The command line refuses before loading a model or opening a socket
    def no_network(*args, **kwargs):
        raise AssertionError("tried to connect")

    monkeypatch.setattr(socket, "create_connection", no_network)
    for flags in (
        ["--send", "127.0.0.1:9", "--dry-run", "--yes-control-the-switch"],
        ["--send", "127.0.0.1:9"],
    ):
        argv = ["agentzero-play", "--checkpoint", "none.pt", "--capture", "x", *flags]
        monkeypatch.setattr(sys, "argv", argv)
        with pytest.raises(SystemExit) as exit:
            play.main()
        assert exit.value.code == 2


def test_websocket_frames():
    def server_frame(opcode: int, payload: bytes, fin: bool = True) -> bytes:
        n = len(payload)
        head = bytes([(0x80 if fin else 0) | opcode])
        if n < 126:
            head += bytes([n])
        elif n < 1 << 16:
            head += bytes([126]) + struct.pack(">H", n)
        else:
            head += bytes([127]) + struct.pack(">Q", n)
        return head + payload

    payloads = [b"hello", bytes(300), bytes(range(256)) * 300]
    data = b"".join(server_frame(0x2, p) for p in payloads)
    stream = io.BytesIO(data + play.ws_frame(0x2, b"masked"))
    for payload in payloads:
        assert play.read_ws_frame(stream) == (True, 0x2, payload)
    assert play.read_ws_frame(stream) == (True, 0x2, b"masked")
    assert play.read_ws_frame(stream) is None


def test_references():
    frames = 400
    rng = np.random.default_rng(1)
    buttons = np.zeros((frames, 22), bool)
    buttons[:, BUTTON_NAMES.index("zl")] = rng.random(frames) < 0.7
    buttons[:, BUTTON_NAMES.index("zr")] = rng.random(frames) < 0.2
    sticks = rng.uniform(0, 4095, (frames, 4)).astype(np.float32)
    track = Track(
        name="t",
        video=None,
        constant_rate=True,
        mask=np.ones(frames, bool),
        buttons=buttons,
        sticks=sticks,
        gyro=rng.normal(0, 1, (frames, 3)).astype(np.float32),
        bias=np.zeros(3, np.float32),
        turn_coef=np.full(3, np.nan, np.float32),
        ranges=[(0, frames)],
    )
    prior = action_prior([track])
    np.testing.assert_allclose(prior["rates"], buttons.mean(0), rtol=1e-6)
    np.testing.assert_allclose(prior["sticks"], np.median(sticks, 0), rtol=1e-6)
    target = np.arange(10, 300)
    guess = references(track, target, 6, prior, np.random.default_rng(0))
    # Majority: held when held in most frames, the medians otherwise
    majority = guess["majority"]
    assert majority["buttons"][:, BUTTON_NAMES.index("zl")].all()
    assert not majority["buttons"][:, BUTTON_NAMES.index("zr")].any()
    np.testing.assert_array_equal(majority["sticks"][0], prior["sticks"])
    # Prior: pressed at about the training rate
    pressed = guess["prior"]["buttons"].mean(0)
    for name in ("zl", "zr"):
        i = BUTTON_NAMES.index(name)
        assert abs(pressed[i] - prior["rates"][i]) < 0.07
    # Repeat last: the true action lead frames before the target
    np.testing.assert_array_equal(guess["repeat_last"]["buttons"], buttons[target - 6])
    np.testing.assert_array_equal(guess["repeat_last"]["sticks"], sticks[target - 6])


def test_press_summary():
    actions = []
    for i in range(60):  # 2 s: ZR held in frames 0-9 and 30-49, the stick pushed
        held = (i < 10) or (30 <= i < 50)
        actions.append(
            {
                "buttons": ["zr"] if held else [],
                "left_stick": [2048, 4000] if i < 15 else [2048, 2048],
                "right_stick": [2048, 2048],
                "gyro": [0, 0, 1000],
            }
        )
    lines = play.press_summary(actions, fps=30)
    assert lines[0].startswith("zr") and "50.0%" in lines[0]
    assert "60.0 presses a minute" in lines[0]  # 2 presses in 2 s
    assert "pushed 25.0%" in lines[1] and "yaw 70 deg/s" in lines[1]
    assert play.press_summary([]) == []


def test_press_counts():
    buttons = np.zeros((10, 22), bool)
    buttons[2:5, 0] = True  # one press held 3 frames
    buttons[7, 0] = True  # a second press, in a frame that does not count
    buttons[:, 1] = True  # held throughout: one press, at frame 0
    mask = np.ones(10, bool)
    mask[7] = False
    presses, held = press_counts(buttons, mask)
    assert (presses[0], held[0]) == (1, 3)
    assert (presses[1], held[1]) == (1, 9)
    assert not presses[2:].any() and not held[2:].any()


def test_json_lines_for_the_studio():
    """``--json``: a label per frame, for the frame ``lead`` after the one
    seen, with what would be sent and when."""
    model = tiny_policy()
    lead = model.config.lead
    frames = [
        (frame, time.monotonic(), 10 + 2 * i)
        for i, frame in enumerate(random_frames(1, 4)[0])
    ]
    events, log = io.StringIO(), io.StringIO()
    result = play.run(model, frames, events=events, log=log, paced=True)
    rows = [json.loads(line) for line in events.getvalue().splitlines()]
    assert len(rows) == len(result["actions"]) == 4
    for (_, _, index), row in zip(frames, rows):
        assert row["event"] == "action" and row["valid"] is True
        assert row["seen"] == index and row["frame"] == index + lead
        assert set(row["send"]) <= REPLAY_KEYS
        assert len(row["left_stick"]) == 2 and len(row["gyro_deg"]) == 3
        assert "camera_turn" in row and isinstance(row["button_probs"], dict)
        # Unix times, the studio's clock
        assert abs(row["ready_ms"] / 1000 - time.time()) < 60
        assert row["arrived_ms"] <= row["ready_ms"] and row["model_ms"] >= 0
    assert len(result["age_ms"]) == 4


def test_video_frames_paced_as_if_live(counting_video, monkeypatch):
    path, _ = counting_video
    # The tiny test video stands for a 640 x 360 one
    monkeypatch.setattr(play, "HEIGHT", 64)
    monkeypatch.setattr(play, "WIDTH", 96)
    fast = play.VideoFrames(path, 0.0, 1.0, realtime=False)
    frames = list(fast)
    assert [i for _, _, i in frames] == list(range(30)) and fast.skipped == 0
    # In order: frame i is a little brighter than frame i - 1
    levels = [f.float().mean().item() for f, _, _ in frames]
    assert levels == sorted(levels) and levels[-1] > levels[0]
    paced = play.VideoFrames(path, 0.0, 1.0, realtime=True)
    seen, began = [], time.monotonic()
    for frame, due, index in paced:
        seen.append(index)
        if index == 5:  # a slow step: the frames due meanwhile are skipped
            time.sleep(0.2)
    assert time.monotonic() - began > 0.9  # paced at 30 fps
    assert paced.read == 30 and len(seen) + paced.skipped == 30
    assert 4 <= paced.skipped <= 8 and seen == sorted(seen) and seen[-1] == 29


def test_latest_frame_reads_whole_frames():
    """ffmpeg's frames arrive through an unbuffered pipe in pieces."""
    size = play.HEIGHT * play.WIDTH * 3
    writer = (
        "import sys\n"
        f"data = bytes(range(256)) * ({3 * size} // 256)\n"
        "for i in range(0, len(data), 10000):\n"
        "    sys.stdout.buffer.write(data[i:i + 10000]); sys.stdout.buffer.flush()\n"
    )
    process = subprocess.Popen(
        [sys.executable, "-c", writer], stdout=subprocess.PIPE, bufsize=0
    )
    frames = play.LatestFrame(process)
    seen = list(frames)
    process.wait()
    assert frames.read == 3 and len(seen) + frames.skipped == 3
    frame, _, index = seen[-1]
    assert frame.shape == (3, play.HEIGHT, play.WIDTH) and frame.dtype == torch.uint8
    # Numbered in the stream, skipped frames included
    assert index == 2 and [i for _, _, i in seen] == sorted({i for _, _, i in seen})
