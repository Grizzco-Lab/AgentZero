"""Tests of v2, the predict-then-act policy (agentzero.policy.future)."""

import numpy as np
import pytest
import torch

from agentzero.idm.model import IDM, IDMConfig
from agentzero.idm.predict import predict_frames
from agentzero.policy.corpus import policy_tokens
from agentzero.policy.future import (
    LAG,
    READ_WINDOW,
    FutureConfig,
    FutureStream,
    PredictThenAct,
    init_from_idm,
    load_v2,
    read_position,
    save_v2,
)
from agentzero.policy.future_train import FeatureStore, predictor_batch, readout_batch

TINY = FutureConfig(
    context=8, d_model=32, layers=1, heads=2, horizon=6, ahead=5, height=64, width=96
)
"""A v2 policy small enough for the CPU."""


def tiny_idm(seed: int = 0) -> IDM:
    torch.manual_seed(seed)
    config = IDMConfig(
        clip_len=READ_WINDOW, d_model=32, layers=1, heads=2, height=64, width=96
    )
    return IDM(config, pretrained=False).eval()


def random_video(frames: int, seed: int = 0) -> torch.Tensor:
    """A picture that drifts: each frame the one before shifted a pixel,
    plus noise, so the cell motion has something to measure."""
    g = torch.Generator().manual_seed(seed)
    base = torch.randint(0, 256, (3, 64, 128), generator=g, dtype=torch.uint8)
    video = torch.stack([base[:, :, i % 32 : i % 32 + 96] for i in range(frames)])
    noise = torch.randint(0, 8, video.shape, generator=g, dtype=torch.uint8)
    return video + noise


def cached_job(tmp_path, idm: IDM, video: torch.Tensor):
    """What ``agentzero-label-corpus`` keeps for a job: policy tokens and
    cell motion, plus the IDM's own frame vectors to compare with."""
    kept = {}
    predict_frames(idm, lambda a, b: video[a:b], len(video), stride=16, tokens=kept)
    tokens, valid = policy_tokens(idm, kept, len(video))
    path = tmp_path / "job-00.npz"
    np.savez(
        path,
        tokens=tokens,
        valid=valid,
        in_wave=np.ones(len(video), bool),
        motion=kept["motion"].float().numpy().astype(np.float16),
    )
    return path, kept


def test_read_position():
    # The window's newest token is `ahead` frames after the newest seen;
    # the action read is `lead` frames after it
    assert read_position(8, 4) == 59
    assert read_position(4, 4) == READ_WINDOW - 1
    with pytest.raises(ValueError):
        read_position(3, 4)


def test_v2_starts_from_an_idm():
    idm = tiny_idm()
    model = PredictThenAct(TINY)
    counts = init_from_idm(model, {"model": idm.state_dict()})
    assert counts["copied"] > len(idm.state_dict())  # the time model twice
    torch.testing.assert_close(model.encoder.stem.weight, idm.encoder.stem.weight)
    for part in (model.readout, model.predictor):
        torch.testing.assert_close(
            part.transformer.layers[0].linear1.weight,
            idm.transformer.layers[0].linear1.weight,
        )
    torch.testing.assert_close(
        model.readout.heads["buttons"].weight, idm.heads["buttons"].weight
    )
    assert model.encoder.stem.padding[0] == 0


@torch.no_grad()
def test_predictor_is_causal_and_starts_as_a_copy():
    model = PredictThenAct(TINY).eval()
    g = torch.Generator().manual_seed(0)
    tokens, last, motion = (torch.randn(1, 8, d, generator=g) for d in (32, 32, 32))
    frames, shift = model.predictor(tokens, last, motion)
    assert frames.shape == (1, 8, LAG + 6, 32) and shift.shape == (1, 8, 6, 32)
    # Zero heads: every frame ahead is the newest known one
    torch.testing.assert_close(frames, last[:, :, None].expand_as(frames))
    torch.nn.init.normal_(model.predictor.frame_head.weight)
    changed = tokens.clone()
    changed[:, 5:] += 1
    a, _ = model.predictor(tokens, last, motion)
    b, _ = model.predictor(changed, last, motion)
    torch.testing.assert_close(a[:, :5], b[:, :5])
    assert not torch.allclose(a[:, 5], b[:, 5])


def test_store_recovers_the_idms_frame_vectors(tmp_path):
    idm = tiny_idm()
    model = PredictThenAct(TINY)
    init_from_idm(model, {"model": idm.state_dict()})
    video = random_video(40)
    path, kept = cached_job(tmp_path, idm, video)
    store = FeatureStore([("job", path, None)], model, torch.device("cpu"))
    # Frames 3 to 37 have a vector (the stem needs 2 frames on each side)
    np.testing.assert_allclose(
        store.frame[3:38].float().numpy(),
        kept["frame"][3:38].float().numpy(),
        atol=0.03,
        rtol=0.02,
    )
    assert store.frame[:3].abs().sum() == 0 and not store.count[:5].any()
    # A predictor window's inputs are the policy's tokens
    batch = predictor_batch(store, model, torch.tensor([5]), 8)
    tokens, _ = policy_tokens(idm, kept, len(video))
    np.testing.assert_allclose(
        batch["tokens"][0].numpy(),
        tokens[5:13].astype(np.float32),
        atol=0.03,
        rtol=0.02,
    )


@torch.no_grad()
def test_stream_reads_what_the_evaluation_reads(tmp_path):
    # Live, frame by frame, the stream builds the readout's window from the
    # causal frame encoder; the evaluation builds it from the IDM's cached
    # features: the same window, so the same action
    idm = tiny_idm(seed=1)
    model = PredictThenAct(TINY)
    init_from_idm(model, {"model": idm.state_dict()})
    torch.manual_seed(2)
    for p in model.predictor.parameters():
        torch.nn.init.normal_(p, std=0.05)
    model.eval()
    video = random_video(90, seed=3)
    path, _ = cached_job(tmp_path, idm, video)
    store = FeatureStore([("job", path, None)], model, torch.device("cpu"))
    stream = FutureStream(model)
    for n, frame in enumerate(video):
        live = stream.step(frame)
        if n == 80:
            break
    window = readout_batch(store, model, torch.tensor([80]))
    read = read_position(TINY.ahead, TINY.lead)
    expected = model.readout.temporal(window)
    assert window.shape[1] == READ_WINDOW
    for key in live:
        torch.testing.assert_close(
            live[key][:, 0], expected[key][:, read], atol=0.05, rtol=0.05
        )


def test_checkpoint_round_trip(tmp_path):
    model = PredictThenAct(TINY)
    model.button_hold.fill_(3)
    save_v2(tmp_path / "v2.pt", model, step=5)
    loaded = load_v2(tmp_path / "v2.pt")
    assert loaded.config == TINY and int(loaded.button_hold[0]) == 3
    for key, value in model.state_dict().items():
        torch.testing.assert_close(loaded.state_dict()[key], value, equal_nan=True)
