"""The pixel policy (ev12) on synthetic data: its encoder, the frames'
decoding from a small video ffmpeg makes, the clips, their labels and the
scorer's reading of a window against training's. No GPU, no dataset."""

import itertools
import json
import shutil
import subprocess
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from agentzero.data.controller import BUTTON_NAMES
from agentzero.idm.actions import stick_rest
from agentzero.policy.events import (
    EventConfig,
    EventPolicy,
    event_arrays,
    load_event_policy,
)
from agentzero.policy.pixels import (
    Clip,
    FrameEncoder,
    WaveTokens,
    clip_source,
    clip_windows,
    decode,
    epoch_clips,
    idm_tokens,
    rgb_frames,
    val_stretches,
    wave_tokens,
)

SIZE = (64, 96)
"""The tests' frames: 2 x 3 cells at stride 32."""

TINY = EventConfig(
    context=8,
    d_model=32,
    layers=1,
    heads=2,
    height=64,
    width=96,
    rope=True,
    lead=1,
    actions=False,
    direct=12,
    window=True,
    totals="forward",
    plans=2,
    weapon_head=True,
    pixels="resnet18-half",
    pixel_every=3,
    pixel_size=SIZE,
    idm_input=True,
)

needs_ffmpeg = pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="no ffmpeg")


def make_video(path, seconds: float = 4.0) -> None:
    """A 30 fps H.264 video of ffmpeg's moving test pattern at :data:`SIZE`,
    with B-frames and a keyframe every half second, as the corpus's are."""
    subprocess.run(
        ["ffmpeg", "-loglevel", "error", "-y", "-f", "lavfi", "-i",
         f"testsrc2=size={SIZE[1]}x{SIZE[0]}:rate=30", "-t", str(seconds),
         "-c:v", "libx264", "-g", "15", "-bf", "2", "-pix_fmt", "yuv420p", str(path)],
        check=True,
    )  # fmt: skip


def toy_data(
    frames: int = 120,
    val: tuple[int, int] | None = None,
    tracks: int = 1,
    device: str = "cpu",
):
    """An :class:`EventData` of toy tracks whose frame ``f`` holds ``f`` in its
    sticks' right x (to read back which frame a strip took), random IDM
    tokens, the weapon class 1 throughout, and ``val`` its validation wave;
    kept in host memory, its batches on ``device``."""
    from agentzero.policy.event_train import EventData, Track

    rng = np.random.default_rng(0)
    out = []
    for k in range(tracks):
        buttons = np.zeros((frames, len(BUTTON_NAMES)), bool)
        buttons[30:45, BUTTON_NAMES.index("zr")] = True
        sticks = np.tile(np.r_[stick_rest(), 2100.0, 2100.0], (frames, 1))
        sticks[:, 3] = np.arange(frames)
        sticks = sticks.astype(np.float32)
        wave = np.zeros(frames, bool)
        if val is not None:
            wave[val[0] : val[1]] = True
        out.append(
            Track(
                name=f"toy{k}",
                tokens=rng.normal(size=(frames, TINY.d_model)).astype(np.float16),
                count=np.ones(frames, bool),
                buttons=buttons,
                sticks=sticks,
                gyro=np.zeros((frames, 3), np.float32),
                turn_coef=np.array([7.7, -0.01, -4.9], np.float32),
                ranges=[(0, frames)],
                events=event_arrays(buttons, sticks),
                features=None,
                weapon=np.ones(frames, np.int8),
                val=wave,
                held=buttons[:, :8].copy(),
                held_run=np.zeros((frames, 8), np.uint8),
            )
        )
    return EventData(out, torch.device(device), torch.device("cpu"))


def tiny_model(**changes) -> EventPolicy:
    torch.manual_seed(0)
    config = EventConfig(**(TINY.to_dict() | changes))
    model = EventPolicy(config)
    return model.eval()


def test_trunks_end_at_a_map_read_cell_by_cell():
    for trunk, imagenet in (("resnet18-half", False), ("resnet18", True)):
        encoder = FrameEncoder(32, SIZE, trunk, imagenet, pretrained=False)
        frames = torch.randint(0, 255, (2, 5, 3, *SIZE), dtype=torch.uint8)
        assert encoder.eval()(frames).shape == (2, 5, 32)
        encoder.train()
        norms = [m for m in encoder.modules() if isinstance(m, torch.nn.BatchNorm2d)]
        assert bool(norms) == imagenet  # ImageNet's trunk keeps its statistics
        assert all(not m.training for m in norms)


def test_grad_share_encodes_alike_and_learns_from_the_chosen_frames():
    encoder = FrameEncoder(16, SIZE, "resnet18-half").train()
    frames = torch.randint(0, 255, (1, 6, 3, *SIZE), dtype=torch.uint8)
    grad = torch.tensor([[True, False, False, True, False, False]])
    whole = encoder(frames)
    part = encoder(frames, grad)
    assert torch.allclose(whole, part, atol=1e-5)
    part.sum().backward()
    some = [p.grad.clone() for p in encoder.parameters()]
    encoder.zero_grad()
    encoder(frames[grad][None]).sum().backward()  # the chosen frames alone
    alone = [p.grad for p in encoder.parameters()]
    for a, b in zip(some, alone):
        assert torch.allclose(a, b, atol=1e-4)


def test_rgb_frames_is_live_plays_matrix():
    from agentzero.policy.play import yuyv_to_rgb

    for y, u, v in ((16, 128, 128), (235, 128, 128), (81, 90, 240), (145, 54, 34)):
        planes = (
            torch.tensor([y, u, v], dtype=torch.uint8).view(3, 1, 1).expand(3, 36, 64)
        )
        yuyv = torch.tensor([y, u, y, v], dtype=torch.uint8).repeat(36, 32)
        live = yuyv_to_rgb(yuyv, (36, 64))
        assert torch.equal(rgb_frames(planes.contiguous()), live)


@needs_ffmpeg
def test_decode_seeks_to_the_frame_and_keeps_every_third(tmp_path):
    video = tmp_path / "v.mp4"
    make_video(video)
    every_frame, got = decode(video, 0.0, 120, 1, SIZE)
    assert got == 120
    assert not np.array_equal(every_frame[40], every_frame[41])  # it moves
    for first in (0, 31, 47):
        frames, got = decode(video, first / 30, 20, 3, SIZE)
        assert got == 20
        assert np.array_equal(frames, every_frame[first : first + 60 : 3]), first
    frames, got = decode(video, 100 / 30, 10, 3, SIZE)  # past the end
    assert got == 7 and np.array_equal(frames[7:], np.repeat(frames[6:7], 3, 0))


def test_epoch_clips_tile_each_range_on_a_phase():
    ranges = [[(0, 100), (200, 400)], [(5, 50)]]
    clips = epoch_clips(ranges, 10, np.random.default_rng(0), 3)
    assert clips
    by_range: dict = {}
    for clip in clips:
        frames = clip.frame(np.arange(clip.length))
        inside = [
            (a, b)
            for a, b in ranges[clip.track]
            if a + 2 <= frames[0] and frames[-1] < b
        ]
        assert inside, clip  # with the two frames before the first (the IDM's)
        by_range.setdefault((clip.track, inside[0]), []).append(clip.first)
    for firsts in by_range.values():  # on one phase, one after another
        firsts.sort()
        assert len({f % 3 for f in firsts}) == 1
        assert all(b - a == 30 for a, b in itertools.pairwise(firsts))


def test_clip_labels_strip_each_window_from_its_newest_frame():
    from agentzero.policy.pixel_train import clip_labels

    data = toy_data(200, val=(150, 200))
    clips = [Clip(0, 2, 12), Clip(0, 41, 12), Clip(0, 110, 12)]
    got = (12, 9, 12)
    labels = clip_labels(data, clips, np.array(got), TINY)
    windows = 12 - TINY.context + 1
    assert labels["ahead_sticks"].shape[:2] == (3 * windows, TINY.direct + 1)
    for b, clip in enumerate(clips):
        for w in range(windows):
            newest = clip.frame(TINY.context - 1 + w)
            row = b * windows + w
            assert labels["ahead_sticks"][row, 0, 3] == newest
            assert labels["ahead_sticks"][row, -1, 3] == newest + TINY.direct
            touches = newest + TINY.direct >= 150  # the validation wave
            short = TINY.context - 1 + w >= got[b]  # frames the decoder lacked
            assert bool(labels["ahead_valid"][row].any()) == (not touches and not short)
    assert labels["clip_weapon"].shape == (3, 12)
    assert (labels["clip_weapon"] == 1).all()


def test_idm_tokens_of_each_frame_and_the_two_before():
    data = toy_data(60)
    tokens = data.token_maps[0] if data.token_maps is not None else data.tokens
    got = idm_tokens(data, 0, np.array([0, 10]), 3).view(2, 3, -1)
    assert torch.equal(got[0, :2], torch.zeros(2, TINY.d_model, dtype=torch.float16))
    assert torch.equal(got[0, 2], torch.as_tensor(tokens[0]))
    assert torch.equal(got[1], torch.as_tensor(tokens[8:11]))


def test_wave_tokens_rows_follow_the_stretches():
    tokens = WaveTokens(every=1)
    tokens.stretches = {0: [(10, 20, 0), (40, 60, 10)], 3: [(0, 5, 30)]}
    rows = tokens.rows(np.array([0, 0, 3]), np.array([[10, 19], [45, 50], [1, 4]]))
    assert rows.tolist() == [[0, 9], [15, 20], [31, 34]]
    with pytest.raises(ValueError):
        tokens.rows(np.array([0]), np.array([[19, 21]]))  # past the stretch


@needs_ffmpeg
def test_the_scorer_reads_a_window_as_training_does(tmp_path):
    from agentzero.policy.chunk_eval import pixel_outputs
    from agentzero.policy.pixel_train import forward_clips

    video = tmp_path / "v.mp4"
    make_video(video)
    data = toy_data(120, val=(0, 120))
    model = tiny_model()
    source = clip_source([(video, 0.0)])
    clip = Clip(0, 4, 20)
    planes, _ = decode(video, clip.first / 30, clip.length, 3, SIZE)
    rgb = rgb_frames(torch.from_numpy(planes))[None]
    frames = clip.frame(np.arange(clip.length))
    idm = idm_tokens(data, 0, frames, 3)[None]
    with torch.no_grad(), torch.autocast("cpu", torch.bfloat16):
        trained, _ = forward_clips(model, rgb, idm)
    tokens = wave_tokens(model, data, source, val_stretches(data), 1, 2, piece=50)
    windows = clip.length - TINY.context + 1
    # The scorer's targets, a frame apart: those one after each window's newest
    newest = clip.frame(TINY.context - 1)
    chosen = torch.zeros(1, 3 * (windows - 1) + 1, dtype=torch.bool)
    chosen[0, ::3] = True
    scored = pixel_outputs(model, tokens, data, np.array([[0, newest]]), chosen, 0, 1)
    assert scored["direct"].shape == (windows, TINY.direct, trained["direct"].shape[-1])
    assert torch.allclose(scored["direct"], trained["direct"][:, 0].float(), atol=0.1)
    assert torch.allclose(scored["plans"], trained["plans"][:, 0].float(), atol=0.1)
    assert scored["weapon"][1] == windows * TINY.context  # every frame's class known


def test_a_pixel_step_trains_its_encoder_and_starts_blind_to_the_idm():
    from agentzero.policy.event_train import weapon_loss
    from agentzero.policy.pixel_train import clip_labels, forward_clips
    from agentzero.policy.totals import totals_loss

    data = toy_data(200)
    model = tiny_model().train()
    clips = [Clip(0, 2, 12), Clip(0, 60, 12)]
    labels = clip_labels(data, clips, np.array([12, 12]), TINY)
    rgb = torch.randint(0, 255, (2, 12, 3, *SIZE), dtype=torch.uint8)
    idm = torch.stack([idm_tokens(data, 0, c.frame(np.arange(12)), 3) for c in clips])
    with torch.autocast("cpu", torch.bfloat16):
        blind = model.pixel_tokens(rgb, None if model.idm_proj is None else idm * 0)
        seeing = model.pixel_tokens(rgb, idm)
    assert torch.allclose(blind.float(), seeing.float())  # idm_proj starts at zero
    with torch.autocast("cpu", torch.bfloat16):
        outputs, weapon = forward_clips(model, rgb, idm)
    losses = totals_loss(outputs, labels, TINY.direct, 0, "forward", 1.0, 1.0)
    total = losses["totals"] + weapon_loss(weapon, labels["clip_weapon"])["weapon"]
    total.backward()
    assert model.frame_encoder.trunk[0].weight.grad.abs().sum() > 0
    assert model.idm_proj[1].weight.grad.abs().sum() > 0


def test_a_pixel_checkpoint_loads_without_the_idm(tmp_path):
    from agentzero.policy.event_train import save_weights

    model = tiny_model(idm_input=False)
    assert model.encoder is None and model.flow is None
    path = tmp_path / "epoch1.pt"
    save_weights(path, model, 1, 0.0, SimpleNamespace(out=tmp_path))
    loaded = load_event_policy(path)
    assert loaded.config.pixel_size == SIZE and loaded.encoder is None
    frames = torch.randint(0, 255, (3, 3, *SIZE), dtype=torch.uint8)
    with torch.no_grad():
        assert torch.equal(model.pixel_tokens(frames), loaded.pixel_tokens(frames))


def test_clip_windows_share_the_clips_frames():
    tokens = torch.arange(10.0).view(1, 10, 1)
    windows = clip_windows(tokens, 4)
    assert windows.shape == (1, 7, 4, 1)
    assert windows[0, 3, :, 0].tolist() == [3, 4, 5, 6]


def test_live_play_reads_the_window_training_reads():
    from agentzero.policy.future import stream_for
    from agentzero.policy.pixel_train import forward_clips
    from agentzero.policy.pixels import PixelLive

    model = tiny_model(idm_input=False)
    stream = stream_for(model)
    assert isinstance(stream, PixelLive)
    frames = torch.randint(0, 255, (30, 3, *SIZE), dtype=torch.uint8)
    with torch.autocast("cpu", torch.bfloat16):
        for frame in frames:
            live = stream.step(frame)
        # the newest frame and every third before it: frames 8, 11, ..., 29
        trained, _ = forward_clips(model, frames[8::3][None], None)
    assert live["direct"].shape == (1, 1, TINY.direct, trained["direct"].shape[-1])
    assert torch.allclose(
        live["direct"][0, 0].float(), trained["direct"][0, 0].float(), atol=0.05
    )
    # the plan it plays: the best scored one, as the only plan
    best = trained["scores"][0, 0].float().argmax()
    assert live["plans"].shape[2] == 1 and stream.chosen == int(best)
    assert torch.allclose(
        live["plans"][0, 0, 0].float(), trained["plans"][0, 0, best].float(), atol=0.05
    )


@needs_ffmpeg
@pytest.mark.parametrize(
    "device",
    [
        "cpu",
        pytest.param(
            "cuda",
            marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="no GPU"),
        ),
    ],
)
def test_the_scorer_reads_a_set_kept_in_host_memory(tmp_path, device):
    from agentzero.policy.chunk_eval import score_set

    video = tmp_path / "v.mp4"
    make_video(video)
    data = toy_data(
        120, val=(0, 120), device=device
    )  # kept on the host, read on device
    model = tiny_model().to(device)
    tokens = wave_tokens(
        model, data, clip_source([(video, 0.0)]), val_stretches(data), 1, 2
    )
    args = SimpleNamespace(frames=TINY.direct, span=0, batch=4)
    rows = score_set({"m": model}, data, args, {"toy0": "azu"}, {"m": tokens})
    assert {"m", "m:best2", "m|azu", "prior", "persistence"} <= set(rows)
    assert np.isfinite(rows["m"]["rt_forward_buttons"]) and rows["m"]["weapon_acc"] >= 0


def test_a_warm_start_takes_the_weights_and_the_moments_by_name(tmp_path):
    from agentzero.policy.pixel_train import make_optimizer, warm_start

    frames_only = tiny_model(idm_input=False).train()
    optimizer = make_optimizer(frames_only, 1e-3, 1e-3, 0.01)
    rgb = torch.randint(0, 255, (1, 4, 3, *SIZE), dtype=torch.uint8)
    frames_only.pixel_tokens(rgb).sum().backward()
    optimizer.step()
    path = tmp_path / "resume.pt"
    torch.save(
        {
            "model": frames_only.state_dict(),
            "optimizer": optimizer.state_dict(),
            "step": 7,
        },
        path,
    )
    motion = tiny_model(idm_input=True)
    fresh = make_optimizer(motion, 1e-3, 1e-3, 0.01)
    said = warm_start(motion, fresh, path)
    assert "optimizer state" in said
    mine = dict(motion.named_parameters())
    for name, value in frames_only.named_parameters():
        assert torch.equal(mine[name], value), name
    assert not motion.idm_proj[1].weight.any()  # the IDM's map still starts at zero
    old = {
        n: optimizer.state[p]
        for n, p in frames_only.named_parameters()
        if p in optimizer.state
    }
    for name, p in motion.named_parameters():
        if name in old:
            assert torch.equal(fresh.state[p]["exp_avg"], old[name]["exp_avg"]), name
        elif name.startswith("idm_proj."):
            assert p not in fresh.state  # new: its moments start fresh


def test_a_window_stride_keeps_labels_and_windows_together():
    from agentzero.policy.pixel_train import clip_labels, forward_clips

    data = toy_data(200)
    model = tiny_model(idm_input=False)
    clips = [Clip(0, 2, 20, every=1), Clip(0, 50, 20, every=1)]
    labels = clip_labels(data, clips, np.array([20, 20]), TINY, stride=3)
    rgb = torch.randint(0, 255, (2, 20, 3, *SIZE), dtype=torch.uint8)
    with torch.no_grad():
        outputs, _ = forward_clips(model, rgb, None, stride=3)
    windows = (20 - TINY.context) // 3 + 1
    assert outputs["direct"].shape[0] == labels["ahead_sticks"].shape[0] == 2 * windows
    for b, clip in enumerate(clips):
        for w in range(windows):
            newest = clip.frame(TINY.context - 1 + 3 * w)
            assert labels["ahead_sticks"][b * windows + w, 0, 3] == newest


def test_videos_from_an_http_server_keep_their_corpus_folder(tmp_path):
    from agentzero.policy.pixels import track_videos

    corpus = tmp_path / "TopPlayers"
    corpus.mkdir()
    row = {
        "video": "新月-c7p/x.mp4",
        "id": "x",
        "job": 1,
        "start_s": 12.5,
        "end_s": 100.0,
    }
    (corpus / "segments.jsonl").write_text(json.dumps(row) + "\n")
    got = track_videos(
        ["x/job-01", "s1/video-01.mkv"], [corpus], tmp_path / "Dataset", "http://h:1/"
    )
    assert got == [
        ("http://h:1/TopPlayers/%E6%96%B0%E6%9C%88-c7p/x.mp4", 12.5),
        (tmp_path / "Dataset/s1/video-01.mkv", 0.0),
    ]
