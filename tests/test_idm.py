"""The IDM's pieces on synthetic data: no GPU, no dataset, no downloads."""

import itertools
from dataclasses import replace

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
from agentzero.data.session import practice_sessions, read_sessions
from agentzero.idm.actions import (
    GYRO,
    GYRO_BINS,
    STICK,
    STICK_BINS,
    STICK_CENTER,
    TURN,
    TURN_BINS,
    decode,
    decode_probabilities,
    gyro_bias,
    label_arrays,
    prediction_labels,
    probabilities,
    targets,
    turn,
)
from agentzero.idm.audio import COLUMNS_PER_FRAME, MEL_BANDS, frame_log_mel
from agentzero.idm.augment import augment
from agentzero.idm.evaluate import evaluate, match_onsets, onsets
from agentzero.idm.model import (
    IDM,
    LOSS_WEIGHTS,
    CellMotion,
    IDMConfig,
    button_pos_weight,
    idm_loss,
    implied_turn,
    inflate_conv,
)
from agentzero.idm.predict import (
    TIME_SLACK_S,
    ReadAhead,
    centre_weights,
    predict_frames,
    sample_times,
    window_starts,
)
from agentzero.idm.split import FrameRange, session_split, time_split
from agentzero.idm.train import (
    GIB,
    compile_model,
    load_model,
    tune_thresholds,
    use_checkpointing,
)
from agentzero.idm.turn import fit, huber_fit

TINY = IDMConfig(clip_len=8, d_model=32, layers=1, heads=2, height=64, width=96)
"""A model small enough for the CPU: 64x96 frames, one narrow layer."""

COEF = [7.6, -0.0092, -5.0]
"""A camera turn fit like the recorded sessions': ``a``, ``b``, ``c``."""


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
        "turn_coef": torch.tensor([COEF] * b),
    }


@pytest.mark.parametrize("bins", [STICK, GYRO, TURN])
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
        "turn": torch.nn.functional.one_hot(t["turn"], TURN_BINS).float() * 50,
    }
    decoded = decode(outputs)
    assert decoded["buttons"].shape == (1, 5, len(BUTTON_NAMES))
    assert np.array_equal(decoded["buttons"], batch["buttons"].numpy())
    assert np.array_equal(decoded["stick_bins"], t["sticks"].numpy())
    # Roll is not predicted: it decodes to rest, unless the model trained it
    assert np.all(decoded["gyro"][..., 0] == 0)
    assert np.array_equal(GYRO.encode(decoded["gyro"][..., 1:]), t["gyro"][..., 1:])
    with_roll = decode(outputs, roll=True)["gyro"]
    assert np.array_equal(GYRO.encode(with_roll), t["gyro"].numpy())
    assert np.array_equal(TURN.encode(decoded["turn"]), t["turn"].numpy())

    labels = prediction_labels({k: v[0] for k, v in decoded.items()}, first_frame=10)
    path = tmp_path / "pred.jsonl"
    write_labels(path, labels)
    read = read_labels(path)
    assert sorted(read) == list(range(10, 15))
    assert "button_probs" in read[10]  # extra keys survive the round trip
    assert len(read[10]["camera_turn"]) == 2
    arrays = label_arrays(read, 15)
    assert not arrays["present"][:10].any() and arrays["present"][10:].all()
    assert np.array_equal(arrays["buttons"][10:], batch["buttons"][0].numpy())
    assert np.isnan(arrays["turn"][:10]).all()
    assert np.allclose(arrays["turn"][10:], decoded["turn"][0], atol=0.01)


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
    assert out["turn"].shape == (2, 8, 2, TURN_BINS)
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
    keys = {"buttons", "sticks", "gyro", "turn", "consistency", "total"}
    assert set(losses) == keys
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
    # Roll is not in the loss (unless asked for)
    rolled = dict(batch)
    rolled["gyro"] = batch["gyro"].clone()
    rolled["gyro"][..., 0] += 2.0
    again = idm_loss(outputs, targets(rolled), batch["mask"])
    assert torch.allclose(again["total"], losses["total"])
    with_roll = idm_loss(outputs, targets(rolled), batch["mask"], roll=True)
    assert not torch.allclose(with_roll["gyro"], losses["gyro"])
    # Clips without a turn fit add nothing to the turn losses
    unknown = dict(batch)
    unknown["turn_coef"] = torch.full((2, 3), torch.nan)
    blind = idm_loss(outputs, targets(unknown), batch["mask"])
    assert blind["turn"] == 0 and blind["consistency"] == 0
    assert torch.allclose(blind["gyro"], losses["gyro"])


def test_loss_is_a_mean_over_buttons_and_axes():
    batch = tiny_batch()
    t = targets(batch)
    mask = torch.ones(2, 8, dtype=torch.bool)
    # Uniform logits: log 2 per button, log(bins) per axis, whatever the count
    outputs = {
        "buttons": torch.zeros(2, 8, len(BUTTON_NAMES)),
        "sticks": torch.zeros(2, 8, 4, STICK_BINS),
        "gyro": torch.zeros(2, 8, 3, GYRO_BINS),
        "turn": torch.zeros(2, 8, 2, TURN_BINS),
    }
    losses = idm_loss(outputs, t, mask, component_weight=1.0)
    assert losses["buttons"].item() == pytest.approx(np.log(2), rel=1e-5)
    assert losses["sticks"].item() == pytest.approx(np.log(STICK_BINS), rel=1e-5)
    assert losses["gyro"].item() == pytest.approx(np.log(GYRO_BINS), rel=1e-5)
    assert losses["turn"].item() == pytest.approx(np.log(TURN_BINS), rel=1e-5)
    expected = sum(LOSS_WEIGHTS[k] * losses[k] for k in LOSS_WEIGHTS)
    assert losses["total"].item() == pytest.approx(expected.item())
    # Yaw and the right stick x weigh less: (1 + 1 + w + 1) / 4, (1 + w) / 2
    halved = idm_loss(outputs, t, mask, component_weight=0.5)
    assert halved["sticks"].item() == pytest.approx(np.log(STICK_BINS) * 3.5 / 4)
    assert halved["gyro"].item() == pytest.approx(np.log(GYRO_BINS) * 1.5 / 2)
    # Pressed frames weigh more with a pos_weight; batch size does not matter
    weighted = idm_loss(outputs, t, mask, torch.full((len(BUTTON_NAMES),), 3.0))
    assert weighted["buttons"] > losses["buttons"]
    first = {k: v[:1] for k, v in t.items()}
    half = idm_loss(
        {k: v[:1] for k, v in outputs.items()}, first, mask[:1], component_weight=1.0
    )
    assert half["gyro"].item() == pytest.approx(losses["gyro"].item(), rel=1e-5)


def test_turn_is_the_fit_of_gyro_and_stick():
    gyro = np.array([[0.0, 0.5, 1.0], [0.0, 0.0, 0.0]], np.float32)
    sticks = np.full((2, 4), STICK_CENTER, np.float32)
    sticks[1, 2] = STICK_CENTER - 1000  # stick left
    coef = np.array(COEF, np.float32)
    assert turn(gyro, sticks, coef) == pytest.approx(
        np.array([[7.6, -2.5], [9.2, 0.0]])
    )
    # torch and numpy agree, with one fit per clip broadcast over frames
    t = turn(
        torch.from_numpy(gyro)[None],
        torch.from_numpy(sticks)[None],
        torch.tensor([COEF])[:, None],
    )
    assert torch.allclose(t[0], torch.from_numpy(turn(gyro, sticks, coef)))


def logits_with_mean(values: torch.Tensor, bins) -> torch.Tensor:
    """Logits whose distribution sits on the two bin centres around each
    value, with the value as its expected value."""
    centers = torch.from_numpy(bins.centers()).double()
    values = values.double().clamp(centers[0], centers[-1])
    upper = torch.searchsorted(centers, values).clamp(1, bins.n - 1)
    low, high = centers[upper - 1], centers[upper]
    share = (values - low) / (high - low)
    probs = torch.zeros(*values.shape, bins.n, dtype=torch.float64)
    probs.scatter_(-1, (upper - 1)[..., None], (1 - share)[..., None])
    probs.scatter_add_(-1, upper[..., None], share[..., None])
    return probs.clamp(min=1e-12).log().float()


def test_consistency_accepts_any_mix_with_the_same_turn():
    """Yaw alone and yaw plus stick that turn the camera alike cost the same
    consistency loss and turn loss, although their component losses differ."""
    a, b, _ = COEF
    batch = tiny_batch(1, 4)
    batch["mask"] = torch.ones(1, 4, dtype=torch.bool)
    batch["sticks"] = torch.full((1, 4, 4), STICK_CENTER)
    batch["gyro"] = torch.zeros(1, 4, 3)
    batch["gyro"][..., 2] = 0.8  # turning right with the gyro alone
    t = targets(batch)

    def outputs(yaw, stick_x):
        gyro = torch.zeros(1, 4, 3)
        gyro[..., 2] = yaw
        sticks = torch.full((1, 4, 4), STICK_CENTER)
        sticks[..., 2] = STICK_CENTER + stick_x
        return {
            "buttons": torch.zeros(1, 4, len(BUTTON_NAMES)),
            "sticks": logits_with_mean(sticks, STICK),
            "gyro": logits_with_mean(gyro, GYRO),
            "turn": logits_with_mean(t["turn_value"], TURN),
        }

    same = outputs(0.8, 0.0)
    # Less yaw, and the stick makes up for it: a * yaw' + b * stick = a * 0.8
    stick = -300.0
    mixed = outputs(0.8 - b * stick / a, stick)
    assert torch.allclose(implied_turn(mixed, t["turn_coef"]), t["turn_value"])
    exact, other = idm_loss(same, t, batch["mask"]), idm_loss(mixed, t, batch["mask"])
    assert other["consistency"].item() == pytest.approx(0, abs=1e-6)
    assert exact["consistency"].item() == pytest.approx(0, abs=1e-6)
    assert other["turn"].item() == pytest.approx(exact["turn"].item())
    assert other["gyro"] > exact["gyro"] and other["sticks"] > exact["sticks"]


def test_augment_mirrors_the_controller():
    batch = tiny_batch(2, 4)
    batch["frames"][:] = 100
    batch["frames"][..., :48] = 200  # left half bright
    g = torch.Generator().manual_seed(0)
    flipped = None
    for _ in range(20):  # until one clip is mirrored and one is not
        out = augment(batch, g)
        # Colour and crop change frames, but alike across a clip's frames
        assert torch.equal(out["frames"][:, 0], out["frames"][:, -1])
        left = out["frames"][..., :48].float().mean((1, 2, 3, 4))
        right = out["frames"][..., 48:].float().mean((1, 2, 3, 4))
        flipped = left < right
        if flipped.any() and not flipped.all():
            break
    before = turn(batch["gyro"], batch["sticks"], batch["turn_coef"][:, None])
    after = turn(out["gyro"], out["sticks"], batch["turn_coef"][:, None])
    for i, mirrored in enumerate(flipped.tolist()):
        sign = -1 if mirrored else 1
        assert torch.allclose(out["gyro"][i, :, 1], batch["gyro"][i, :, 1])
        assert torch.allclose(
            out["gyro"][i, :, [0, 2]], sign * batch["gyro"][i, :, [0, 2]]
        )
        assert torch.allclose(
            out["sticks"][i, :, [1, 3]], batch["sticks"][i, :, [1, 3]]
        )
        assert torch.allclose(
            out["sticks"][i, :, [0, 2]] - STICK_CENTER,
            sign * (batch["sticks"][i, :, [0, 2]] - STICK_CENTER),
            atol=1e-3,
        )
        # The sideways turn mirrors, the vertical one stays
        assert torch.allclose(after[i, :, 0], sign * before[i, :, 0], atol=1e-3)
        assert torch.allclose(after[i, :, 1], before[i, :, 1], atol=1e-3)
    # A crop zooms in: motion in pixels, and so the fit, grow
    assert (out["turn_coef"].abs() >= batch["turn_coef"].abs() - 1e-6).all()
    assert torch.equal(out["buttons"], batch["buttons"])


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


def test_old_checkpoints_load(tmp_path):
    """A v1 checkpoint (no turn heads, roll trained, config without the new
    keys) loads and decodes roll from its head."""
    config = IDMConfig(**(TINY.to_dict() | {"turn": False, "roll": True}))
    model = IDM(config, pretrained=False)
    saved = {
        k: v
        for k, v in config.to_dict().items()
        if k not in ("turn", "roll", "token_dropout")
    }
    path = tmp_path / "v1.pt"
    torch.save({"model": model.state_dict(), "config": saved}, path)
    loaded = load_model(path)
    assert not loaded.config.turn and loaded.config.roll
    with torch.no_grad():
        out = loaded(tiny_batch()["frames"])
    assert "turn" not in out


def test_a_checkpoint_from_the_other_system_loads(tmp_path):
    """The trainer's ``args`` hold paths of the system it ran on, which
    pathlib refuses to build on the other (win11's labeller failed so on
    v4's ``PosixPath``): they load as pure paths."""
    import os
    import pathlib

    other = pathlib.WindowsPath if os.name != "nt" else pathlib.PosixPath

    class Saved:  # an argument as the other system pickles it
        def __reduce__(self):
            return other, ("runs/v4",)

    model = IDM(TINY, pretrained=False)
    path = tmp_path / "other.pt"
    saved = {"model": model.state_dict(), "config": TINY.to_dict()}
    torch.save(saved | {"args": {"out": Saved()}}, path)
    with pytest.raises(pathlib.UnsupportedOperation):
        torch.load(path, map_location="cpu", weights_only=False)
    assert list(load_model(path).state_dict()) == list(model.state_dict())


def test_compiled_checkpoints_load_uncompiled(tmp_path):
    """A compiled model saves the plain model's keys (no ``_orig_mod.``)."""
    model = IDM(TINY, pretrained=False)
    keys = list(model.state_dict())
    compile_model(model)  # lazy: nothing compiles until it runs
    assert list(model.state_dict()) == keys
    path = tmp_path / "compiled.pt"
    torch.save({"model": model.state_dict(), "config": TINY.to_dict()}, path)
    assert list(load_model(path).state_dict()) == keys


def test_checkpointing_choice():
    assert use_checkpointing("on", 2, None, True)
    assert not use_checkpointing("off", 2, 1.0, False)
    assert not use_checkpointing("auto", 2, None, False)  # CPU
    # Compiled: checkpointing saves nothing, whatever the room
    assert not use_checkpointing("auto", 2, 2 * GIB, True)
    # Eager: 2 clips per pass need about 9.5 GiB without it
    assert not use_checkpointing("auto", 2, 12 * GIB, False)
    assert use_checkpointing("auto", 2, 8 * GIB, False)
    assert use_checkpointing("auto", 64, 12 * GIB, False)


def test_huber_fit_ignores_outliers():
    rng = np.random.default_rng(0)
    yaw = rng.normal(0, 0.5, 2000)
    stick = rng.choice([0.0, 1200.0, -1200.0], 2000, p=[0.8, 0.1, 0.1])
    pitch = rng.normal(0, 0.4, 2000)
    dx = 7.6 * yaw - 0.0092 * stick + rng.normal(0, 0.5, 2000)
    dy = -5.0 * pitch + rng.normal(0, 0.5, 2000)
    dx[:200] = rng.uniform(-20, 20, 200)  # cuts and hits
    a, b = huber_fit(np.stack([yaw, stick], 1), dx)
    assert a == pytest.approx(7.6, rel=0.05) and b == pytest.approx(-0.0092, rel=0.05)
    samples = {
        "yaw": yaw,
        "pitch": pitch,
        "stick": stick,
        "dx": dx,
        "dy": dy,
        "frame_s": np.full(2000, 1 / 30),
        "burst": np.arange(2000) // 20,
    }
    result = fit(samples, bootstrap=50)
    assert result["c"] == pytest.approx(-5.0, rel=0.05)
    assert result["aiming_s"] == pytest.approx(66.7, abs=0.1)
    low, high = result["interval"]["b_over_a"]
    assert low < -0.0092 / 7.6 < high and high - low < 0.0005


def test_practice_sessions(tmp_path):
    path = tmp_path / "sessions.json"
    path.write_text(
        '{"a": {"practice": true}, "b": {"turn": {}}, "c": {"practice": false}}'
    )
    assert practice_sessions(read_sessions(path)) == {"a"}
    assert read_sessions(tmp_path / "none.json") == {}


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


def test_aim_read_by_mean_mode_or_draw():
    # A turn split between hard left and hard right: the mean says no turn,
    # the mode and every draw turn one way or the other
    probs = {
        "buttons": np.zeros((1000, 22), np.float32),
        "sticks": np.full((1000, 4, STICK_BINS), 1 / STICK_BINS, np.float32),
        "gyro": np.zeros((1000, 3, GYRO_BINS), np.float32),
        "turn": np.zeros((1000, 2, TURN_BINS), np.float32),
    }
    probs["gyro"][..., GYRO_BINS // 2] = 1.0
    probs["turn"][..., 2] = 0.45
    probs["turn"][..., TURN_BINS - 3] = 0.55
    left, right = TURN.centers()[[2, TURN_BINS - 3]]
    mean = decode_probabilities(probs)["turn"]
    assert np.allclose(mean, 0.45 * left + 0.55 * right, atol=1e-4)
    assert np.allclose(decode_probabilities(probs, aim="mode")["turn"], right)
    rng = np.random.default_rng(0)
    drawn = decode_probabilities(probs, aim="sample", rng=rng)
    assert set(np.unique(drawn["turn"]).tolist()) == {left, right}
    assert abs((drawn["turn"] == right).mean() - 0.55) < 0.05
    assert drawn["stick_bins"].min() == 0 and drawn["stick_bins"].max() == 10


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


def test_plain_videos_are_sampled_at_30_fps():
    slack = TIME_SLACK_S
    # The whole of a 2 s file: 60 frames, whatever its own rate
    times = sample_times(0.0, 2.0, 0.0, None)
    assert len(times) == 60 and times[1] == pytest.approx(1 / 30 + slack)
    # A range: frame 0 at the start, none at or past the end
    times = sample_times(0.5, 10.0, 1.0, 2.0)
    assert times[0] == pytest.approx(1.5 + slack) and len(times) == 30
    assert sample_times(0.0, 2.0, 1.9, 5.0).tolist() == pytest.approx(
        [1.9 + slack, 1.9 + 1 / 30 + slack, 1.9 + 2 / 30 + slack]
    )
    assert len(sample_times(0.0, 2.0, 3.0, None)) == 0
    # Frames stamped in whole milliseconds (Matroska) are each on screen at
    # their sampled time: none repeats, none is skipped
    stamps = np.round(np.arange(300) / 30, 3)
    times = sample_times(0.0, 10.0, 0.0, None)
    shown = np.searchsorted(stamps, times, side="right") - 1
    assert shown.tolist() == list(range(300))


def test_predict_averages_windows_by_centrality():
    torch.manual_seed(0)
    model = IDM(TINY, pretrained=False).eval()
    video = tiny_batch(1, 21)["frames"][0]  # 21 frames, windows of 8
    reports = []
    decoded = predict_frames(
        model,
        lambda a, b: video[a:b],
        len(video),
        stride=4,
        progress=lambda done, total: reports.append((done, total)),
    )
    assert decoded["gyro"].shape == (21, 3)
    assert decoded["turn"].shape == (21, 2)
    assert reports[-1] == (21, 21) and len(reports) == 2  # 5 windows, 4 per pass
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


def test_predict_encodes_each_frame_once():
    # Frames decoded in consecutive ranges and each token computed once give
    # every window's own outputs, edges included, with and without frame
    # differences and cell motion
    video = tiny_batch(1, 30)["frames"][0]
    calls = []

    def get(a, b):
        calls.append((a, b))
        return video[a:b]

    for config in (TINY, replace(TINY, motion=False, pool="attention", flow=False)):
        torch.manual_seed(0)
        model = IDM(config, pretrained=False).eval()
        for stride in (3, 4, 8):
            calls.clear()
            shared = predict_frames(model, get, len(video), stride=stride, batch=2)
            assert calls[0][0] == 0 and calls[-1][1] == len(video)
            assert all(b == a for (_, b), (a, _) in itertools.pairwise(calls))
            alone = predict_frames(
                model, lambda a, b: video[a:b], len(video), stride, batch=2, reuse=False
            )
            for key in ("button_probs", "gyro", "sticks"):
                assert np.allclose(shared[key], alone[key], atol=1e-5), key


def test_read_ahead_serves_consecutive_ranges():
    video = torch.arange(50)
    read = ReadAhead(lambda a, b: video[a:b], 50, chunk=7, ahead=2)
    assert read(0, 3).tolist() == [0, 1, 2]
    assert read(3, 20).tolist() == list(range(3, 20))
    with pytest.raises(ValueError):
        read(25, 30)

    def broken(a, b):
        raise RuntimeError("no such frame")

    with pytest.raises(RuntimeError):
        ReadAhead(broken, 10)(0, 5)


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
        "turn_coef": np.tile(np.array(COEF, np.float32), (frames, 1)),
    }
    predicted = truth | {
        "turn": turn(truth["gyro"], truth["sticks"], truth["turn_coef"])
    }
    perfect = evaluate(truth, predicted, np.ones(frames, bool))["summary"]
    assert perfect["button_f1"] == 1 and perfect["onset_f1"] == 1
    assert perfect["stick_bin_accuracy"] == 1 and perfect["gyro_mae"] == 0
    assert perfect["gyro_corr"] == pytest.approx(1)
    assert perfect["right_stick_corr"] == pytest.approx(1)
    assert perfect["gyro_corr_yaw"] == pytest.approx(1)
    assert perfect["turn_corr_x"] == pytest.approx(1)
    assert perfect["turn_corr_y_components"] == pytest.approx(1)
    assert "gyro_corr_roll" not in perfect  # the game ignores roll
    # Another mix of yaw and stick with the same turn: components off,
    # the turn still perfect
    a, b, _ = COEF
    mixed = dict(predicted)
    mixed["sticks"] = predicted["sticks"].copy()
    mixed["sticks"][:, 2] = STICK_CENTER
    mixed["gyro"] = predicted["gyro"].copy()
    mixed["gyro"][:, 2] += b * (truth["sticks"][:, 2] - STICK_CENTER) / a
    other = evaluate(truth, mixed, np.ones(frames, bool))["summary"]
    assert other["turn_corr_x_components"] == pytest.approx(1)
    assert other["gyro_corr_yaw"] < 0.9
    nothing = {k: np.zeros_like(v) for k, v in truth.items()}
    bad = evaluate(truth, nothing, np.ones(frames, bool))["summary"]
    assert bad["button_f1"] == 0 and bad["gyro_corr"] == 0
    assert "turn_corr_x" not in bad  # no turn head
