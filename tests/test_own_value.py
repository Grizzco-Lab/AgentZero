"""The own-event value (agentzero.policy.own_value) and the event policy's
frame weights (event_train --frame-weights)."""

import json

import numpy as np
import pytest
import torch

from agentzero.data.controller import BUTTON_NAMES
from agentzero.idm.actions import stick_rest
from agentzero.policy import own_value as ov
from agentzero.policy.objects import EVERY


def test_returns_discount_within_each_wave_and_stop_at_its_end():
    r = np.array([0, 1, 0, 0, 2, 0, 5, 1], np.float32)
    wave = np.array([-1, 0, 0, 0, 0, -1, 1, 1], np.int16)
    g = ov.returns(r, wave, gamma=0.5)
    assert g[0] == 0 and g[5] == 0  # outside the waves
    np.testing.assert_allclose(g[1:5], [1 + 0.5**3 * 2, 0.25 * 2, 0.5 * 2, 2])
    np.testing.assert_allclose(g[6:], [5 + 0.5 * 1, 1])  # the next wave alone


def test_gae_is_zero_on_the_true_return_and_the_return_less_v_at_lambda_one():
    rng = np.random.default_rng(0)
    r = (rng.random(50) < 0.2).astype(np.float32)
    wave = np.r_[np.zeros(25), np.ones(25)].astype(np.int16)
    g = ov.returns(r, wave, 0.9)
    np.testing.assert_allclose(ov.gae(r, g, wave, 0.9, 0.7), 0, atol=1e-5)
    v = rng.random(50).astype(np.float32)
    np.testing.assert_allclose(ov.gae(r, v, wave, 0.9, 1.0), g - v, atol=1e-5)


def test_store_rewards_and_the_record_count_only_what_came_before():
    job = {
        "id": "vid",
        "start_s": 10.0,
        "waves": [
            {"wave": 1, "start_s": 10.5, "end_s": 12.0},
            {"wave": 2, "start_s": 13.0, "end_s": 15.0, "extra": True},
        ],
    }
    frames = 15 * 30 // 1 - 300  # 5 s from the job's start
    wave, into = ov.wave_clock(job, frames)
    assert wave[0] == -1 and wave[5] == 0 and wave[30] == 1 and wave[25] == -1
    assert abs(into[6] - 0.1) < 1e-6
    events = [(EVERY * 7 + 1, "pickup", 1.0), (EVERY * 9, "death", -2.0)]
    r = ov.store_rewards(events, len(wave))
    assert r[7] == 1 and r[9] == -2 and r.sum() == -1
    x = ov.clock_features(job, wave, into, r)
    assert x[7, 10] == 0 and abs(x[8, 10] - 0.1) < 1e-6  # the pickup counts after
    assert x[9, 11] == pytest.approx(2 / ov.HZ / 30)  # 0.2 s since it
    assert x[10, 13] == 1 and x[9, 13] == 0  # a death just before
    assert x[30, 10] == 0 and x[30, 8] == 1 and x[30, 4] == 1  # wave 2, extra
    assert (x[25] == 0).all()  # outside the waves: nothing but the job's kind


def test_windows_value_every_store_frame_once_with_context():
    for samples in (5, 128, 129, 300, 1000):
        rows = ov.window_rows(samples, 128)
        seen = np.zeros(samples, int)
        for start, lo, hi in rows:
            assert 0 <= start and start + hi <= max(samples, 128)
            seen[start + lo : start + hi] += 1
            if start:
                assert lo >= 64
        assert (seen == 1).all()


def test_frame_weights_clip_scale_and_leave_the_held_out_alone():
    reward = np.zeros(40, np.float32)
    reward[[5, 25]] = 1.0
    wave = np.r_[np.zeros(18), [-1, -1], np.zeros(20)].astype(np.int16)
    jobs = [
        {"name": "a/job-00", "row": 0, "samples": 20, "frames": 59, "held": False,
         "events": [[5, "pickup", 1.0]]},
        {"name": "b/job-00", "row": 20, "samples": 20, "frames": 60, "held": True,
         "events": [[5, "pickup", 1.0]]},
    ]  # fmt: skip
    values = np.zeros(40, np.float32)
    weights, summary = ov.frame_weights(jobs, reward, wave, values, 1.0, 3.0, 0.9, 0.9)
    assert list(weights) == ["a/job-00"]
    w = weights["a/job-00"]
    assert len(w) == 59 and w.dtype == np.float32
    inside = np.repeat(wave[:20] >= 0, EVERY)[:59]
    assert abs(w[inside].mean() - 1) < 1e-5
    assert (w[~inside] == 1).all()
    assert w[: EVERY * 5].min() > w[EVERY * 6 :][inside[EVERY * 6 :]].max()  # before it
    assert summary["before_events"]["pickup"] > 1
    assert w.max() <= 3.0 + 1e-5  # the advantages are all >= 0: a mean >= 1


def test_event_curves_read_a_rise_before_and_a_step_after():
    samples = 300
    jobs = [
        {
            "row": 0,
            "samples": samples,
            "events": [[150, "kill", 1.0], [290, "death", -1.0]],
        }
    ]
    wave = np.zeros(samples, np.int16)
    g = ov.returns(ov.store_rewards([(150 * EVERY, "kill", 1.0)], samples), wave, 0.95)
    out = ov.event_curves(jobs, {"return": g, "flat": np.zeros(samples)}, wave)
    assert out["kill"]["return"]["rise"] > 0.5 and out["kill"]["return"]["step"] < -0.5
    assert out["kill"]["flat"]["rise"] == 0
    assert "death" not in out  # its offsets run past the job


def toy_corpus(root, videos=5, jobs_each=2, k_frames=300):
    """A corpus of ``videos`` videos (the last held out) with labelled jobs:
    its segment index, token cache entries, features and rewards; a
    golden egg's share of the screen comes up a second before each pickup."""
    rng = np.random.default_rng(0)
    corpus, cache, features, rewards = (root / n for n in ("c", "t", "f", "r"))
    rows = []
    for v in range(videos):
        for j in range(jobs_each):
            vid, name = f"v{v}", f"v{v}/job-{j:02d}"
            frames = k_frames * EVERY
            rows.append(
                {"id": vid, "job": j, "channel": "Azu", "start_s": 0.0,
                 "end_s": frames / 30, "dive": False,
                 "waves": [{"wave": 1, "start_s": 1.0, "end_s": frames / 30 - 1}]}
            )  # fmt: skip
            (cache / vid).mkdir(parents=True, exist_ok=True)
            np.savez(cache / f"{name}.npz", valid=np.ones(frames, bool))
            shares = np.zeros((k_frames, 3), np.float16)
            events = []
            for k in range(30, k_frames - 20, 40):
                k = k + int(rng.integers(0, 10))
                shares[k - 10 : k, 1] = 0.5
                events.append({"frame": k * EVERY, "kind": "pickup", "reward": 1.0})
            (features / vid).mkdir(parents=True, exist_ok=True)
            np.savez(
                features / f"{name}.npz",
                state=rng.normal(size=(k_frames, 8)).astype(np.float16),
                shares=shares,
                signals=np.zeros((k_frames, 1), np.float16),
                slot_group=np.full((k_frames, 2), -1, np.int8),
                slot_box=np.zeros((k_frames, 2, 5), np.float16),
            )
            (rewards / vid).mkdir(parents=True, exist_ok=True)
            (rewards / f"{name}.jsonl").write_text(
                "".join(json.dumps(e) + "\n" for e in events)
            )
    corpus.mkdir()
    (corpus / "segments.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    return corpus, cache, features, rewards


def test_build_fit_check_and_weights_on_a_toy_corpus(tmp_path):
    corpus, cache, features, rewards = toy_corpus(tmp_path)
    data = tmp_path / "data"
    ov.build(data, rewards, [features], [cache], [corpus], {"v4"})
    jobs = json.loads((data / "jobs.json").read_text())
    assert len(jobs) == 10 and sum(j["held"] for j in jobs) == 2
    samples = ov.Samples(data, torch.device("cpu"), 0.95)
    half, held = ov.folds(jobs)
    assert set(half.values()) == {0, 1} and len(held) == 2
    train = [i for i, j in enumerate(jobs) if not j["held"]]
    model, _ = ov.fit(samples, train[:-1], train[-1:], steps=20, seed=0)
    values = ov.predict(model, samples, list(range(len(jobs))))
    assert all(len(values[i]) == jobs[i]["samples"] for i in values)
    flat = np.concatenate([values[i] for i in range(len(jobs))])
    base = ov.baselines(data, jobs, samples.g, samples.wave)
    (data / "fit.json").write_text(json.dumps({"gamma": 0.95}))
    report = ov.check(data, flat, base)
    assert report["held"]["ridge"]["auc_positive"] > 0.6  # the egg shows it
    assert set(report["events"]) == {"pickup", "positive"}
    assert report["events"]["pickup"]["return"]["rise"] > 0
    weights, summary = ov.frame_weights(
        jobs, samples.reward, samples.wave, base["const"], 1.0, 5.0, 0.95, 0.9
    )
    assert len(weights) == 8 and summary["before_events"]["pickup"] > 1
    _, summary = ov.frame_weights(
        jobs, samples.reward, samples.wave, base["ridge"], 1.0, 5.0, 0.95, 0.9
    )  # the egg on screen foretells the pickup: little advantage left before it
    assert summary["before_events"]["pickup"] < 1.05


def test_event_train_weighs_a_job_by_its_frame_weights(tmp_path):
    from agentzero.policy import event_train as et

    frames = 30
    probs = np.zeros((frames, len(BUTTON_NAMES)), np.float16)
    sticks = np.tile(np.r_[stick_rest(), 2100.0, 2100.0], (frames, 1))
    (tmp_path / "v").mkdir()
    np.savez(
        tmp_path / "v" / "job-00.npz",
        tokens=np.zeros((frames, 8), np.float16),
        valid=np.ones(frames, bool),
        in_wave=np.ones(frames, bool),
        button_probs=probs,
        sticks=sticks.astype(np.float32),
        gyro=np.zeros((frames, 3), np.float32),
        turn=np.zeros((frames, 2), np.float32),
    )
    weights = np.linspace(0.5, 2.0, frames - 3).astype(np.float16)  # short: padded
    np.savez(tmp_path / "w.npz", **{"v__job-00": weights})
    weighed = et.FrameWeights([tmp_path / "w.npz"])
    assert weighed.get("v/job-01") is None
    pos_weight = np.ones(len(BUTTON_NAMES), np.float32)
    coef = np.zeros(3, np.float32)
    plain = et.corpus_track([tmp_path], "v/job-00", None, coef, pos_weight)
    assert plain.weight is None
    track = et.corpus_track(
        [tmp_path], "v/job-00", None, coef, pos_weight,
        frame_weight=weighed.get("v/job-00"),
    )  # fmt: skip
    np.testing.assert_allclose(track.weight[:-3], weights.astype(np.float32))
    assert (track.weight[-3:] == 1).all()
    data = et.EventData([track], torch.device("cpu"))
    batch = data.batch(np.array([[0, 2]]), 8, 4)
    np.testing.assert_allclose(
        batch["weight"][0].float().numpy(), track.weight[6:14], rtol=1e-3
    )
    assert "frame weights: 1 of 1 training jobs" in et.weights_summary([track], weighed)


def test_job_events_read_the_rewards_labelling(tmp_path):
    (tmp_path / "v").mkdir()
    rows = [
        {"job": 3, "own": 2, "start_s": 100.0, "end_s": 400.0, "waves": []},
        {"t": 110.5, "k": 105, "wave": 1, "type": "pickup", "value": 0.3,
         "confidence": 0.9},
        {"t": 112.0, "k": 120, "wave": 1, "type": "delivery", "value": 1.0,
         "confidence": 0.4},
        {"t": 111.0, "k": 110, "wave": 1, "type": "team_delivery", "value": 0.0},
        {"t": 113.0, "k": 130, "wave": 1, "type": "delivery", "value": 1.0,
         "who": "slot1"},
    ]  # fmt: skip
    (tmp_path / "v" / "job-03.jsonl").write_text(
        "".join(json.dumps(r) + "\n" for r in rows)
    )
    assert ov.job_events(tmp_path, "v/job-04", 100.0) is None
    got = ov.job_events(tmp_path, "v/job-03", 100.0, min_confidence=0.5)
    assert got == [
        (315, "pickup", 0.3),
        (330, "team_delivery", 0.0),
        (360, "delivery", 0.0),
        (390, "delivery", 0.0),  # a teammate's: no reward
    ]
    assert ov.job_events(tmp_path, "v/job-03", 100.0)[-2] == (360, "delivery", 1.0)


def test_a_goal_reads_beside_the_tokens_and_defaults_to_the_checkpoints(tmp_path):
    from dataclasses import replace

    from test_events import TINY, tiny_inputs

    from agentzero.policy.events import (
        build_event_policy,
        goal_features,
        load_event_policy,
        to_config_dict,
    )

    torch.manual_seed(0)
    model = build_event_policy(replace(TINY, goal=2)).eval()
    tokens, inputs = tiny_inputs(2, 8)
    with torch.no_grad():
        base = model.event_states(tokens, inputs)
        given = model.event_states(tokens, inputs | {"goal": torch.ones(2, 8, 2)})
    torch.testing.assert_close(base, given)  # a new input starts at zero
    torch.nn.init.normal_(model.goal_proj.weight)
    asked = torch.from_numpy(goal_features(3.0))
    with torch.no_grad():
        model.goal_default.copy_(asked)
        default = model.event_states(tokens, inputs)
        explicit = model.event_states(tokens, inputs | {"goal": asked.expand(2, 8, 2)})
        none = model.event_states(tokens, inputs | {"goal": torch.zeros(2, 8, 2)})
    torch.testing.assert_close(default, explicit)
    assert not torch.allclose(default, none)
    path = tmp_path / "run" / "best.pt"
    path.parent.mkdir()
    config = replace(TINY, goal=2)
    torch.save({"config": to_config_dict(config), "model": model.state_dict()}, path)
    (tmp_path / "run" / "args.json").write_text("{}")
    ov.set_goal(path, tmp_path / "hi" / "best.pt", 4.0)
    ov.set_goal(path, tmp_path / "off" / "best.pt", None)
    hi = load_event_policy(tmp_path / "hi" / "best.pt")
    off = load_event_policy(tmp_path / "off" / "best.pt")
    np.testing.assert_allclose(hi.goal_default.numpy(), goal_features(4.0))
    assert (off.goal_default == 0).all() and (tmp_path / "hi" / "args.json").exists()


def test_goal_frames_and_their_batches(tmp_path):
    from agentzero.policy import event_train as et
    from agentzero.policy.events import GOAL_SCALE

    g = et.goal_frames(np.array([1.0, 2.0, 4.0], np.float16), 5)
    np.testing.assert_allclose(
        g[:, 0], [1 / GOAL_SCALE, 2 / GOAL_SCALE, 4 / GOAL_SCALE, 0, 0]
    )
    assert g[:, 1].tolist() == [1, 1, 1, 0, 0]  # unknown past its end
    assert (et.goal_frames(None, 4) == 0).all()
    frames = 30
    probs = np.zeros((frames, len(BUTTON_NAMES)), np.float16)
    sticks = np.tile(np.r_[stick_rest(), 2100.0, 2100.0], (frames, 1))
    (tmp_path / "v").mkdir()
    np.savez(
        tmp_path / "v" / "job-00.npz",
        tokens=np.zeros((frames, 8), np.float16),
        valid=np.ones(frames, bool),
        in_wave=np.ones(frames, bool),
        button_probs=probs,
        sticks=sticks.astype(np.float32),
        gyro=np.zeros((frames, 3), np.float32),
        turn=np.zeros((frames, 2), np.float32),
    )
    pos_weight = np.ones(len(BUTTON_NAMES), np.float32)
    coef = np.zeros(3, np.float32)
    a = et.corpus_track([tmp_path], "v/job-00", None, coef, pos_weight)
    b = et.corpus_track([tmp_path], "v/job-00", None, coef, pos_weight)
    a.goal = et.goal_frames(np.arange(frames, dtype=np.float32), frames)
    data = et.EventData([a, b], torch.device("cpu"))
    batch = data.batch(np.array([[0, 2], [1, 2]]), 8, 4)
    np.testing.assert_allclose(
        batch["goal"][0, :, 0].float().numpy(), np.arange(6, 14) / GOAL_SCALE, rtol=1e-2
    )
    assert (batch["goal"][1] == 0).all()  # a job without one: unknown
    assert "goal" in et.model_inputs(batch)
    data.set_goal_drop(1.0)
    assert (data.batch(np.array([[0, 2]]), 8, 4)["goal"] == 0).all()


def test_goals_are_each_jobs_return_to_come_per_frame():
    reward = np.zeros(20, np.float32)
    reward[[4, 15]] = 1.0
    wave = np.r_[np.zeros(10), -np.ones(2), np.ones(8)].astype(np.int16)
    jobs = [
        {"name": "a/job-00", "row": 0, "samples": 10, "frames": 29, "held": False},
        {"name": "b/job-00", "row": 10, "samples": 10, "frames": 30, "held": True},
    ]
    out = ov.job_returns(jobs, reward, wave, 0.5)
    assert list(out) == ["a/job-00"] and len(out["a/job-00"]) == 29
    np.testing.assert_allclose(
        out["a/job-00"][[0, 3, 6, 9, 12, 15]], [1 / 16, 1 / 8, 1 / 4, 1 / 2, 1, 0]
    )
