"""The IDM's pieces on synthetic data: no GPU, no dataset, no downloads."""

import numpy as np
import pytest
import torch

from agentzero.data.controllable import (
    controllable_mask,
    moving_median,
    ranges,
)
from agentzero.data.controller import BUTTON_NAMES
from agentzero.data.labels import read_labels, write_labels
from agentzero.idm.actions import (
    GYRO,
    GYRO_BINS,
    STICK,
    STICK_BINS,
    decode,
    decode_probabilities,
    gyro_bias,
    label_arrays,
    prediction_labels,
    probabilities,
    targets,
)
from agentzero.idm.audio import COLUMNS_PER_FRAME, MEL_BANDS, frame_log_mel
from agentzero.idm.evaluate import evaluate, match_onsets, onsets
from agentzero.idm.model import (
    IDM,
    LOSS_WEIGHTS,
    CellMotion,
    IDMConfig,
    button_pos_weight,
    idm_loss,
    inflate_conv,
)
from agentzero.idm.predict import centre_weights, predict_frames, window_starts
from agentzero.idm.split import FrameRange, session_split, time_split
from agentzero.idm.train import tune_thresholds

TINY = IDMConfig(clip_len=8, d_model=32, layers=1, heads=2, height=64, width=96)
"""A model small enough for the CPU: 64x96 frames, one narrow layer."""


def probs_dict(buttons):
    """Probabilities with the given button probabilities ``[F, n]`` (padded
    to 22 buttons) and uniform sticks and gyro."""
    f = len(buttons)
    padded = np.zeros((f, len(BUTTON_NAMES)), np.float32)
    padded[:, : buttons.shape[1]] = buttons
    return {
        "buttons": padded,
        "sticks": np.full((f, 4, STICK_BINS), 1 / STICK_BINS, np.float32),
        "gyro": np.full((f, 3, GYRO_BINS), 1 / GYRO_BINS, np.float32),
    }


def tiny_batch(b=2, t=8, seed=0):
    g = torch.Generator().manual_seed(seed)
    return {
        "frames": torch.randint(0, 256, (b, t, 3, 64, 96), generator=g).byte(),
        "mask": torch.rand(b, t, generator=g) > 0.2,
        "buttons": torch.rand(b, t, len(BUTTON_NAMES), generator=g) > 0.8,
        "sticks": 400 + 3400 * torch.rand(b, t, 4, generator=g),
        "gyro": 4 * torch.randn(b, t, 3, generator=g),
    }


@pytest.mark.parametrize("bins", [STICK, GYRO])
def test_bins_round_trip(bins):
    centers = bins.centers()
    assert len(centers) == bins.n
    assert np.array_equal(bins.encode(centers), np.arange(bins.n))
    edges = bins.edges()
    assert np.all(np.diff(edges) > 0)
    # Just below and above each edge fall into neighbouring bins
    assert np.array_equal(bins.encode(edges - 1e-3), np.arange(bins.n - 1))
    assert np.array_equal(bins.encode(edges + 1e-3), np.arange(1, bins.n))
    # Finer near the centre: the central bin is the narrowest
    widths = np.diff(edges)
    assert widths[len(widths) // 2] == pytest.approx(widths.min(), rel=1e-4)
    assert bins.encode(bins.center) == bins.n // 2
    # Out of range values clip into the outer bins; torch and numpy agree
    values = np.array([-1e6, bins.center, 1e6], np.float32)
    assert list(bins.encode(values)) == [0, bins.n // 2, bins.n - 1]
    assert bins.encode(torch.from_numpy(values)).tolist() == [
        0,
        bins.n // 2,
        bins.n - 1,
    ]


def test_decode_to_labels_round_trip(tmp_path):
    batch = tiny_batch(1, 5)
    t = targets(batch)
    # Logits that put all weight on the true classes
    outputs = {
        "buttons": (t["buttons"] * 2 - 1) * 20,
        "sticks": torch.nn.functional.one_hot(t["sticks"], STICK_BINS).float() * 50,
        "gyro": torch.nn.functional.one_hot(t["gyro"], GYRO_BINS).float() * 50,
    }
    decoded = decode(outputs)
    assert decoded["buttons"].shape == (1, 5, len(BUTTON_NAMES))
    assert np.array_equal(decoded["buttons"], batch["buttons"].numpy())
    assert np.array_equal(decoded["stick_bins"], t["sticks"].numpy())
    assert np.array_equal(GYRO.encode(decoded["gyro"]), t["gyro"].numpy())

    labels = prediction_labels({k: v[0] for k, v in decoded.items()}, first_frame=10)
    path = tmp_path / "pred.jsonl"
    write_labels(path, labels)
    read = read_labels(path)
    assert sorted(read) == list(range(10, 15))
    assert "button_probs" in read[10]  # extra keys survive the round trip
    arrays = label_arrays(read, 15)
    assert not arrays["present"][:10].any() and arrays["present"][10:].all()
    assert np.array_equal(arrays["buttons"][10:], batch["buttons"][0].numpy())


def test_log_mel_shape():
    rate, fps, frames = 48_000, 30.0, 10
    sound = torch.randn(2, round(frames / fps * rate))
    mel = frame_log_mel(sound, rate, frames, fps)
    assert mel.shape == (frames, COLUMNS_PER_FRAME, MEL_BANDS)
    assert torch.isfinite(mel).all()


@pytest.mark.parametrize("motion", [False, True])
def test_inflated_stem_matches_2d_on_still_video(motion):
    conv2d = torch.nn.Conv2d(3, 4, 7, stride=2, padding=3, bias=False)
    diff = 3 if motion else 0
    conv3d = inflate_conv(conv2d, 5, 0.2 if motion else 0.0, diff)
    image = torch.randn(1, 3, 16, 16)
    still = image[:, :, None].repeat(1, 1, 9, 1, 1)  # 9 identical frames
    # Frame differences of a still video are 0
    still = torch.cat([still, torch.zeros(1, diff, 9, 16, 16)], 1)
    out = conv3d(still)
    assert out.shape == (1, 4, 9, 8, 8)
    # Away from the clip's ends (zero padding in time), same as the 2D conv
    assert torch.allclose(out[:, :, 4], conv2d(image), atol=1e-5)
    if motion:  # the temporal difference taps answer to change over time
        ramp = still.clone()
        ramp[:, :3] *= torch.linspace(0.5, 1.5, 9).view(1, 1, 9, 1, 1)
        up, down = conv3d(ramp)[:, :, 4], conv3d(ramp.flip(2))[:, :, 4]
        assert not torch.allclose(up, down, atol=1e-3)


@pytest.mark.parametrize(
    "audio,motion,pool",
    [(False, True, "grid"), (True, True, "grid"), (False, False, "attention")],
)
def test_model_shapes(audio, motion, pool):
    config = IDMConfig(
        **(TINY.to_dict() | {"audio": audio, "motion": motion, "pool": pool})
    )
    model = IDM(config, pretrained=False).eval()
    batch = tiny_batch()
    mel = torch.randn(2, 8, COLUMNS_PER_FRAME, MEL_BANDS) if audio else None
    has_audio = torch.tensor([True, False]) if audio else None
    with torch.no_grad():
        out = model(batch["frames"], mel, has_audio)
    assert out["buttons"].shape == (2, 8, len(BUTTON_NAMES))
    assert out["sticks"].shape == (2, 8, 4, STICK_BINS)
    assert out["gyro"].shape == (2, 8, 3, GYRO_BINS)
    with torch.no_grad():  # shorter windows work too
        assert model(batch["frames"][:, :5])["buttons"].shape == (2, 5, 22)


def test_checkpointing_gives_the_same_output():
    model = IDM(TINY, pretrained=False).train()
    model.transformer.eval()  # no dropout, so outputs compare
    frames = tiny_batch()["frames"]
    plain = model(frames)["buttons"]
    model.encoder.checkpointing = True
    assert torch.allclose(model(frames)["buttons"], plain, atol=1e-5)


def test_loss_ignores_masked_frames():
    batch = tiny_batch()
    model = IDM(TINY, pretrained=False).eval()
    with torch.no_grad():
        outputs = model(batch["frames"])
    losses = idm_loss(outputs, targets(batch), batch["mask"])
    assert set(losses) == {"buttons", "sticks", "gyro", "total"}
    assert losses["total"] > 0
    # Changing the actions of masked frames changes nothing
    changed = dict(batch)
    changed["buttons"] = batch["buttons"] | ~batch["mask"][..., None]
    changed["sticks"] = torch.where(batch["mask"][..., None], batch["sticks"], 0.0)
    again = idm_loss(outputs, targets(changed), batch["mask"])
    assert torch.allclose(again["total"], losses["total"])
    # No frame counts: zero loss, no division by zero
    none = idm_loss(outputs, targets(batch), torch.zeros_like(batch["mask"]))
    assert none["total"] == 0


def test_loss_is_a_mean_over_buttons_and_axes():
    batch = tiny_batch()
    t = targets(batch)
    mask = torch.ones(2, 8, dtype=torch.bool)
    # Uniform logits: log 2 per button, log(bins) per axis, whatever the count
    outputs = {
        "buttons": torch.zeros(2, 8, len(BUTTON_NAMES)),
        "sticks": torch.zeros(2, 8, 4, STICK_BINS),
        "gyro": torch.zeros(2, 8, 3, GYRO_BINS),
    }
    losses = idm_loss(outputs, t, mask)
    assert losses["buttons"].item() == pytest.approx(np.log(2), rel=1e-5)
    assert losses["sticks"].item() == pytest.approx(np.log(STICK_BINS), rel=1e-5)
    assert losses["gyro"].item() == pytest.approx(np.log(GYRO_BINS), rel=1e-5)
    expected = sum(LOSS_WEIGHTS[k] * losses[k] for k in LOSS_WEIGHTS)
    assert losses["total"].item() == pytest.approx(expected.item())
    # Pressed frames weigh more with a pos_weight; batch size does not matter
    weighted = idm_loss(outputs, t, mask, torch.full((len(BUTTON_NAMES),), 3.0))
    assert weighted["buttons"] > losses["buttons"]
    first = {k: v[:1] for k, v in t.items()}
    half = idm_loss({k: v[:1] for k, v in outputs.items()}, first, mask[:1])
    assert half["gyro"].item() == pytest.approx(losses["gyro"].item(), rel=1e-5)


def test_pos_weight_and_thresholds():
    rate = torch.tensor([0.5, 0.2, 0.001, 0.0])
    assert button_pos_weight(rate, cap=10).tolist() == pytest.approx(
        [1.0, 4.0, 10.0, 10.0]
    )
    rng = np.random.default_rng(0)
    truth = rng.random((500, 2)) < 0.1
    # Button 0: pressed frames get 0.3, others 0.1; button 1 never pressed
    probs = np.where(truth, 0.3, 0.1)
    truth[:, 1] = False
    thresholds = tune_thresholds(probs, truth, np.ones(500, bool))
    assert 0.1 <= thresholds[0] < 0.3 and thresholds[1] == 0.5
    full = np.full(len(BUTTON_NAMES), 0.5, np.float32)
    full[:2] = thresholds
    decoded = decode_probabilities(probs_dict(probs), full)
    assert np.array_equal(decoded["buttons"][:, 0], truth[:, 0])


def test_cell_motion_finds_shifts():
    g = torch.Generator().manual_seed(0)
    image = torch.nn.functional.avg_pool2d(
        torch.rand(1, 3, 72, 112, generator=g), 3, 1, 1
    )
    moved = torch.roll(image, shifts=(-2, 3), dims=(2, 3))  # 3 right, 2 up
    frames = (torch.stack([image[0], moved[0]])[None] * 255).byte()
    shift = CellMotion(64, 96, (2, 2))(frames[..., :64, :96])
    assert shift.shape == (1, 2, 8)
    assert torch.all(shift[0, 0] == 0)
    assert torch.allclose(shift[0, 1, 0::2], torch.full((4,), 3.0), atol=0.3)
    assert torch.allclose(shift[0, 1, 1::2], torch.full((4,), -2.0), atol=0.3)


def test_gyro_bias_is_removed_and_added_back():
    rng = np.random.default_rng(0)
    gyro = rng.normal(0, 0.05, (200, 3)).astype(np.float32) + [0.05, -0.06, 0.01]
    gyro[:50] += 2.0  # turning frames do not count
    bias = gyro_bias(gyro, np.ones(200, bool))
    assert np.allclose(bias, [0.05, -0.06, 0.01], atol=0.02)
    assert gyro_bias(gyro, np.zeros(200, bool)).tolist() == [0, 0, 0]
    probs = probs_dict(np.zeros((4, 1)))
    raw = decode_probabilities(probs, gyro_bias=bias)["gyro"]
    assert np.allclose(raw - decode_probabilities(probs)["gyro"], bias)


def test_controllable_ranges():
    flags = np.array([0, 1, 1, 0, 0, 1], bool)
    assert ranges(flags) == [[1, 3], [5, 6]]
    entries = {"s": {"video-01.mkv": {"ignored": [[1, 3], [5, 6]]}}}
    assert controllable_mask("s", "video-01.mkv", 6, entries).tolist() == [
        True,
        False,
        False,
        True,
        True,
        False,
    ]
    assert controllable_mask("t", "video-01.mkv", 3, entries).all()
    assert moving_median(np.array([1, 1, 0, 1, 1, 0, 0, 0], bool), 3).tolist() == [
        True,
        True,
        True,
        True,
        True,
        False,
        False,
        False,
    ]


def test_time_split_leaves_gaps():
    split = time_split([("s1", "video-01.mkv", 1000), ("s2", "video-01.mkv", 100)], 64)
    train, val = split["train"], split["val"]
    assert val == [FrameRange("s1", "video-01.mkv", 850, 1000)]
    assert FrameRange("s1", "video-01.mkv", 0, 786) in train  # 64-frame gap
    assert FrameRange("s2", "video-01.mkv", 0, 100) in train  # too short to cut
    assert split["test"] == []

    with_test = time_split([("s1", "video-01.mkv", 1000)], 64, 0.15, 0.1)
    (test,), (val,), (train,) = with_test["test"], with_test["val"], with_test["train"]
    assert test.stop == 1000 and val.stop + 64 == test.start
    assert train.stop + 64 == val.start


def test_session_split():
    segments = [("a", "v", 5000), ("b", "v", 3000), ("c", "v", 500), ("d", "v", 1000)]
    split = session_split(segments)  # latest sessions until 15% of 9500 frames
    assert {r.session for r in split["val"]} == {"d", "c"}
    split = session_split(segments, val=["b"], test=["d"])
    assert [r.session for r in split["train"]] == ["a", "c"]
    assert [r.session for r in split["test"]] == ["d"]
    with pytest.raises(ValueError):
        session_split(segments, val=["x"])


def test_window_starts_cover_every_frame():
    assert window_starts(100, 64, 32) == [0, 32, 36]
    assert window_starts(64, 64, 32) == [0]
    assert window_starts(10, 64, 32) == [0]
    w = centre_weights(64)
    assert w.min() > 0 and w[31] == w[32] == w.max()
    assert np.allclose(w, w[::-1])


def test_predict_averages_windows_by_centrality():
    torch.manual_seed(0)
    model = IDM(TINY, pretrained=False).eval()
    video = tiny_batch(1, 21)["frames"][0]  # 21 frames, windows of 8
    decoded = predict_frames(model, lambda a, b: video[a:b], len(video), stride=4)
    assert decoded["gyro"].shape == (21, 3)
    starts = window_starts(21, 8, 4)
    w = centre_weights(8)
    for frame in (0, 9, 20):
        total, weight = 0, 0
        for start in starts:
            if start <= frame < start + 8:
                with torch.no_grad(), torch.autocast("cpu", torch.bfloat16):
                    probs = probabilities(model(video[None, start : start + 8]))
                total += w[frame - start] * probs["buttons"][0, frame - start]
                weight += w[frame - start]
        assert np.allclose(decoded["button_probs"][frame], total / weight, atol=1e-5)


def test_onsets_and_metrics():
    pressed = np.array([0, 1, 1, 0, 1, 0, 0, 0], bool)
    assert np.flatnonzero(onsets(pressed)).tolist() == [1, 4]
    assert match_onsets(np.array([1, 4]), np.array([3, 5]), 2) == 2
    assert match_onsets(np.array([1, 4]), np.array([4]), 2) == 1
    assert match_onsets(np.array([1]), np.array([4]), 2) == 0

    frames = 50
    rng = np.random.default_rng(0)
    truth = {
        "buttons": rng.random((frames, len(BUTTON_NAMES))) > 0.7,
        "sticks": rng.uniform(400, 3800, (frames, 4)).astype(np.float32),
        "gyro": rng.normal(0, 1, (frames, 3)).astype(np.float32),
    }
    perfect = evaluate(truth, truth, np.ones(frames, bool))["summary"]
    assert perfect["button_f1"] == 1 and perfect["onset_f1"] == 1
    assert perfect["stick_bin_accuracy"] == 1 and perfect["gyro_mae"] == 0
    assert perfect["gyro_corr"] == pytest.approx(1)
    assert perfect["right_stick_corr"] == pytest.approx(1)
    assert perfect["gyro_corr_yaw"] == pytest.approx(1)
    nothing = {k: np.zeros_like(v) for k, v in truth.items()}
    bad = evaluate(truth, nothing, np.ones(frames, bool))["summary"]
    assert bad["button_f1"] == 0 and bad["gyro_corr"] == 0
