"""The running totals' loss (:mod:`agentzero.policy.totals`) on synthetic
keys: no GPU, no dataset."""

import json
from dataclasses import replace

import numpy as np
import torch

from agentzero.policy.totals import (
    TECHNIQUES,
    TOTAL_BUTTONS,
    TOTALS,
    button_series,
    distance,
    held_runs,
    label_series,
    path_distance,
    release_lengths,
    soft_techniques,
    techniques,
    time_weights,
    totals_loss,
)


def run_of(held: torch.Tensor) -> torch.Tensor:
    return torch.from_numpy(held_runs(held.numpy()[:, None])[:, 0].astype(np.int64))


def test_hard_predictions_give_the_labels_totals():
    held = torch.tensor([1, 1, 0, 0, 1, 1, 1, 0, 1, 0, 0], dtype=torch.bool)
    run = run_of(held)  # frame 0 is the frame before the chunk, held 1 frame
    want = label_series(held[None], run[None])
    got = button_series(held[None, 1:].float(), held[None, 0], run[None, 0])
    for total in TOTALS:
        torch.testing.assert_close(got[total], want[total])
    assert want["presses"].sum() == 2  # starts at frames 4 and 8 of the strip
    assert want["released"].tolist()[0] == [0, 2, 0, 0, 0, 0, 3, 0, 1, 0]


def test_a_press_k_frames_late_costs_about_k():
    h = 60
    w = time_weights(h, "forward")
    base = torch.zeros(h)
    base[10:20] = 1
    starts = torch.zeros(h)
    starts[10] = 1
    for k in (1, 3, 6):  # the presses' total: k; the time held's: k times the hold
        late = torch.roll(starts, k)
        assert torch.isclose(
            distance(late[None], starts[None], w, False) * h, torch.tensor(float(k))
        )
        late = torch.roll(base, k)
        held = distance(late[None], base[None], w, False) * h
        assert torch.isclose(held, torch.tensor(10.0 * k))
    missing = distance(torch.zeros(1, h), base[None], w, False) * h
    early = torch.zeros(h)
    early[0:10] = 1
    missing_early = distance(torch.zeros(1, h), early[None], w, False) * h
    assert missing_early > missing  # forward totals: an early miss costs more
    both = time_weights(h, "both")
    a = distance(torch.zeros(1, h), base[None], both, True)
    late_base = torch.zeros(h)
    late_base[40:50] = 1
    b = distance(torch.zeros(1, h), late_base[None], both, True)
    torch.testing.assert_close(a, b)  # forward + backward: wherever it falls


def test_the_early_weights_fall_by_e_a_second():
    w = time_weights(60, "early")
    assert torch.isclose(w.mean(), torch.tensor(1.0))
    assert torch.isclose(w[30] / w[0], torch.tensor(np.exp(-1.0), dtype=torch.float32))


def test_paths_compare_places_not_steps():
    h = 10
    w = time_weights(h, "forward")
    want = torch.zeros(1, h, 2)
    want[0, :4, 0] = 1.0  # right four frames, then still
    slow = torch.zeros(1, h, 2)
    slow[0, :8, 0] = 0.5  # the same place, more slowly
    away = -want
    assert path_distance(want, want, 3.0, w, False) == 0
    assert path_distance(slow, want, 3.0, w, False) < path_distance(
        away, want, 3.0, w, False
    )


def keys(frames: int) -> tuple[dict, torch.Tensor]:
    held = {n: torch.zeros(1, frames, dtype=torch.bool) for n in TOTAL_BUTTONS}
    return held, torch.zeros(1, frames, 2)


def test_techniques_from_the_keys():
    held, stick = keys(30)
    held["zl"][0, 0:14] = True  # a swim forward ...
    stick[0, 0:12, 1] = 1.0
    stick[0, 12:15, 1] = -1.0  # ... the stick flicked back, and B
    held["b"][0, 13:15] = True
    held["zl"][0, 18:26] = True  # R pressed in squid form while swimming
    stick[0, 18:26, 0] = 1.0
    held["r"][0, 20:30] = True
    held["zr"][0, 27:29] = True  # shooting while moving sideways
    stick[0, 26:30, 0] = -1.0
    events = techniques(held, stick)
    assert events["squid_roll"][0].nonzero().flatten().tolist() == [13]
    assert events["inertia_cancel"][0].nonzero().flatten().tolist() == [20]
    assert events["squid_jump"][0, 13]
    assert events["strafe"][0].nonzero().flatten().tolist() == [27]
    soft = soft_techniques(
        {n: x.float() for n, x in held.items()},
        stick,
        {n: torch.zeros(1) for n in held},
    )
    assert set(soft) == set(TECHNIQUES)
    for name, at in (("squid_roll", 13), ("inertia_cancel", 20), ("strafe", 27)):
        assert soft[name][0, at] > 0.5, name
        assert soft[name][0].sum() < 1.5, name


def test_the_totals_loss_trains_a_window_policy():
    from test_chunks import TINY, toy_batch

    from agentzero.policy.events import build_event_policy, direct_width, split_direct

    frames, t = 6, 5
    config = replace(TINY, direct=frames, totals="both", window=True, lead=1)
    model = build_event_policy(config)
    assert model.direct_head.out_features == frames * direct_width(totals=True)
    tokens, inputs, batch = toy_batch(t, frames)
    batch["ahead_held"] = torch.zeros(
        2, t + frames, len(TOTAL_BUTTONS), dtype=torch.bool
    )
    batch["ahead_held"][0, 3:, 0] = True  # ZR from strip frame 3 on
    batch["ahead_run"] = torch.zeros(
        2, t + frames, len(TOTAL_BUTTONS), dtype=torch.uint8
    )
    states = model.event_states(tokens, inputs)
    first = 1
    outputs = {"direct": model.direct(states[:, first:])}
    losses = totals_loss(outputs, batch, frames, first, "both", techniques_weight=0.5)
    for key in (
        "totals",
        "totals_buttons",
        "totals_stick",
        "totals_camera",
        "totals_techniques",
    ):
        assert torch.isfinite(losses[key]), key
    losses["totals"].backward()
    assert model.direct_head.weight.grad.abs().sum() > 0
    # Outputs at the labels do better than none
    good = torch.zeros_like(outputs["direct"])
    parts = split_direct(good, totals=True)
    held = batch["ahead_held"][:, first:].unfold(1, frames + 1, 1).movedim(-1, 2)
    parts["buttons"][..., 7] = held[:, : t - first, 1:, 0].float() * 18 - 9  # ZR
    parts["buttons"][..., [k for k in range(22) if k != 7]] = -9
    a = totals_loss({"direct": good}, batch, frames, first, "both")
    b = totals_loss({"direct": torch.zeros_like(good)}, batch, frames, first, "both")
    assert a["totals_zr_held"] < b["totals_zr_held"]


def close(a: float, b: float) -> bool:
    return abs(a - b) < 1e-3


def series_distance(got: torch.Tensor, want: torch.Tensor, variant: str = "forward"):
    """The distance in frames (the sum over the chunk, not the mean)."""
    h = got.shape[-1]
    w = time_weights(h, variant)
    return float(distance(got[None], want[None], w, variant == "both")) * h


def held_strip(spans: list[tuple[int, int]], h: int = 60) -> torch.Tensor:
    """bool ``[h + 1]``: the frame before the chunk (released), then holds over
    ``spans`` of the chunk's frames."""
    x = torch.zeros(h + 1, dtype=torch.bool)
    for a, b in spans:
        x[1 + a : 1 + b] = True
    return x


def totals_of(spans):
    held = held_strip(spans)
    return label_series(held[None], run_of(held)[None])


def test_the_distances_cost_what_the_user_expects():
    one = totals_of([(20, 26)])  # a 6-frame shot at frame 20
    late = totals_of([(23, 29)])  # three frames late
    assert close(series_distance(late["presses"][0], one["presses"][0]), 3.0)
    assert close(series_distance(late["held"][0], one["held"][0]), 18.0)  # 3 x 6 frames
    missed = totals_of([(13, 19)])  # a missed shot at frame 13
    none = totals_of([])
    assert close(series_distance(none["presses"][0], missed["presses"][0]), 47.0)
    extra = totals_of([(20, 26), (40, 46)])  # an extra shot at frame 40
    assert close(series_distance(extra["presses"][0], one["presses"][0]), 20.0)
    for k in (1, 4, 9):  # a hold shifted by k frames: k frames for each frame held
        shifted_run = totals_of([(10 + k, 30 + k)])
        base = totals_of([(10, 30)])
        assert close(series_distance(shifted_run["held"][0], base["held"][0]), 20.0 * k)
    # One 30-frame hold against two 15-frame holds: alike in time held, apart
    # in presses (one extra) and in the lengths released
    long = totals_of([(10, 40)])
    two = totals_of([(10, 25), (26, 41)])
    assert close(series_distance(two["held"][0], long["held"][0]), 1.0 * 15)
    assert close(series_distance(two["presses"][0], long["presses"][0]), 34.0)
    released = series_distance(two["released"][0], long["released"][0])
    assert close(released, 15.0 * 15 + 15.0)  # 15 short for frames 25-39, then 15 at 40
    # Forward and backward: a miss costs the same at either end
    early, late_miss = totals_of([(2, 8)]), totals_of([(50, 56)])
    a = series_distance(none["presses"][0], early["presses"][0], "both")
    b = series_distance(none["presses"][0], late_miss["presses"][0], "both")
    assert abs(a - b) <= 1.0


def test_the_buttons_at_once_are_each_button_alone():
    g = torch.Generator().manual_seed(0)
    n, h = 5, 20
    held = torch.rand(n, h + 1, generator=g) > 0.6
    run = torch.from_numpy(held_runs(held.T.numpy()).T.astype(np.int64))
    q = torch.rand(n, h, generator=g)
    together = button_series(
        torch.stack([q, q.flip(0)], 1),
        torch.stack([held[:, 0], held.flip(0)[:, 0]], 1),
        torch.stack([run[:, 0], run.flip(0)[:, 0]], 1),
    )
    alone = button_series(q.flip(0), held.flip(0)[:, 0], run.flip(0)[:, 0])
    for total in TOTALS:
        torch.testing.assert_close(together[total][:, 1], alone[total])
    # B's holds' lengths from a strip give the techniques counted from the keys
    keys_held = {name: torch.zeros(1, h, dtype=torch.bool) for name in TOTAL_BUTTONS}
    keys_held["b"][0, 2:5] = True
    keys_held["b"][0, 8 : min(h, 22)] = True
    strip = torch.cat([torch.zeros(1, 1, dtype=torch.bool), keys_held["b"]], 1)
    b_run = torch.from_numpy(held_runs(strip.T.numpy()).T.astype(np.int64))
    stick = torch.zeros(1, h, 2)
    a = techniques(keys_held, stick)
    b = techniques(keys_held, stick, b_run)
    for name in TECHNIQUES:
        assert torch.equal(a[name], b[name]), name


def test_the_release_lengths_at_once_follow_the_frames_recurrence():
    def by_frames(q, before, run):  # the recurrence frame by frame
        held = before.to(q.dtype)
        length = run.to(q.dtype) * held
        out = []
        for s in range(q.shape[-1]):
            now = q[..., s]
            out.append(torch.relu(held - now) * length)
            length = 1 + torch.minimum(held, now) / now.clamp(min=1e-6) * length
            held = now
        return torch.stack(out, -1)

    g = torch.Generator().manual_seed(1)
    n, h = 6, 60
    before = torch.rand(n, 8, generator=g) > 0.5
    run = torch.randint(0, 40, (n, 8), generator=g) * before
    logits = torch.randn(n, 8, h, generator=g) * 4
    logits[0, 0] = torch.where(torch.arange(h) % 9 < 4, 30.0, -30.0)  # nearly hard
    a = logits.clone().requires_grad_()
    b = logits.clone().requires_grad_()
    got = release_lengths(torch.sigmoid(a), before, run)
    want = by_frames(torch.sigmoid(b), before, run)
    torch.testing.assert_close(got, want, rtol=1e-4, atol=1e-4)
    weights = torch.rand(n, 8, h, generator=g)
    (got * weights).sum().backward()
    (want * weights).sum().backward()
    torch.testing.assert_close(a.grad, b.grad, rtol=1e-3, atol=1e-3)


def test_the_windows_are_the_shifts_they_stand_for():
    from agentzero.policy.totals import shifted, window_min, window_sum

    g = torch.Generator().manual_seed(2)
    x = torch.rand(4, 30, generator=g)
    v = torch.rand(4, 30, 2, generator=g)
    torch.testing.assert_close(
        window_sum(x, 3, 10), sum(shifted(x, k) for k in range(3, 11))
    )
    torch.testing.assert_close(
        window_sum(v, 3, 10), sum(shifted(v, k) for k in range(3, 11))
    )
    for near, far in ((1, 7), (1, 12)):
        want = torch.ones_like(x)
        for k in range(near, far + 1):
            want = torch.minimum(want, shifted(x, k))
        torch.testing.assert_close(window_min(x, near, far), want)
    short = x[:, :5]  # a chunk shorter than the windows
    torch.testing.assert_close(
        window_sum(short, 3, 10), sum(shifted(short, k) for k in range(3, 11))
    )
    torch.testing.assert_close(window_min(short, 1, 12), torch.zeros_like(short))


def test_the_graphed_loss_is_the_loss():
    import pytest

    if not torch.cuda.is_available():
        pytest.skip("no GPU")
    from agentzero.policy.events import direct_width
    from agentzero.policy.totals import LOSS_BATCH, GraphedTotals

    g = torch.Generator().manual_seed(3)
    b, t, h = 4, 8, 60
    held = torch.rand(b, t + h, 8, generator=g) > 0.7
    run = torch.from_numpy(
        np.stack([held_runs(x.numpy()) for x in held]).astype(np.uint8)
    )
    batch = {
        "mask": torch.ones(b, t, dtype=torch.bool),
        "ahead_valid": torch.ones(b, t + h, dtype=torch.bool),
        "ahead_from": torch.arange(t) >= t - 1,
        "ahead_held": held,
        "ahead_run": run,
        "ahead_buttons": torch.rand(b, t + h, 22, generator=g),
        "ahead_sticks": torch.rand(b, t + h, 4, generator=g) * 4000,
        "ahead_turn": torch.randn(b, t + h, 2, generator=g),
    }
    batch = {k: v.cuda() for k, v in batch.items() if k in LOSS_BATCH}
    args = (h, t - 1, "both", 1.0, 1.0)
    graphed = GraphedTotals(*args)
    for step in range(3):  # each step new values through the same graphs
        direct = torch.randn(b, 1, h, direct_width(totals=True), generator=g)
        a = direct.cuda().requires_grad_()
        c = direct.cuda().requires_grad_()
        want = totals_loss({"direct": a}, batch, *args)
        got = graphed({"direct": c}, batch)
        want["totals"].backward()
        got["totals"].backward()
        for key, value in want.items():
            torch.testing.assert_close(got[key], value.float(), rtol=1e-4, atol=1e-5)
        torch.testing.assert_close(c.grad, a.grad, rtol=1e-4, atol=1e-6)
        batch["ahead_turn"] = batch["ahead_turn"] + 1.0


def test_a_metrics_file_is_cut_back_to_the_resumed_step(tmp_path):
    from agentzero.policy.event_train import keep_rows_until

    path = tmp_path / "metrics.jsonl"
    rows = [{"step": s, "split": "train"} for s in (50, 100, 150)]
    rows.insert(2, {"step": 100, "split": "val_waves"})
    path.write_text("".join(json.dumps(r) + "\n" for r in rows) + '{"step": 2')
    keep_rows_until(path, 100)
    kept = [json.loads(line) for line in path.read_text().splitlines()]
    assert kept == rows[:3]


def two_ways_batch(b: int = 16, t: int = 8, h: int = 60) -> dict:
    """A batch whose chunks go left in half the windows and right in the
    other half (the stick pushed that way, the camera turning with it), with
    nothing to tell which: the case where one path regressed shrinks."""
    from agentzero.idm.actions import STICK_RANGE, stick_rest

    way = torch.where(torch.arange(b) % 2 == 0, -1.0, 1.0)[:, None]
    sticks = torch.zeros(b, t + h, 4)
    sticks[..., :2] = torch.as_tensor(stick_rest(), dtype=torch.float32)
    sticks[..., 0] += way * 0.9 * STICK_RANGE
    turn = torch.zeros(b, t + h, 2)
    turn[..., 0] = way * 10.0
    held = torch.zeros(b, t + h, 8, dtype=torch.bool)
    return {
        "mask": torch.ones(b, t, dtype=torch.bool),
        "ahead_valid": torch.ones(b, t + h, dtype=torch.bool),
        "ahead_from": torch.arange(t) >= t - 1,
        "ahead_held": held,
        "ahead_run": torch.zeros(b, t + h, 8, dtype=torch.uint8),
        "ahead_buttons": torch.zeros(b, t + h, 22),
        "ahead_sticks": sticks,
        "ahead_turn": turn,
    }


def test_plans_keep_both_ways_where_one_path_shrinks_to_the_middle():
    from agentzero.policy.events import direct_width
    from agentzero.policy.totals import plan_anchors, stick_vectors

    torch.manual_seed(0)
    b, t, h = 16, 8, 60
    batch = two_ways_batch(b, t, h)
    args = (h, t - 1, "forward", 0.0, 1.0)

    one = torch.zeros(1, 1, h, direct_width(totals=True), requires_grad=True)
    opt = torch.optim.Adam([one], lr=0.05)
    for _ in range(150):
        loss = totals_loss({"direct": one.expand(b, -1, -1, -1)}, batch, *args)
        opt.zero_grad()
        loss["totals"].backward()
        opt.step()
    regressed = one[0, 0, :, 22:24].detach()
    assert regressed.norm(dim=-1).mean() < 0.3  # the middle of left and right

    chunk = batch["ahead_sticks"][:, t:]
    anchors = plan_anchors(stick_vectors(chunk), batch["ahead_turn"][:, t:], 2)
    direct = torch.zeros(1, 1, h, direct_width(totals=True, plans=True))
    residual = torch.zeros(1, 1, 2, h, 4)
    scores = torch.zeros(1, 1, 2)
    params = [p.requires_grad_() for p in (direct, residual, scores)]
    opt = torch.optim.Adam(params, lr=0.05)
    for _ in range(150):
        outputs = {
            "direct": direct.expand(b, -1, -1, -1),
            "plans": (anchors + residual).expand(b, -1, -1, -1, -1),
            "scores": scores.expand(b, -1, -1),
        }
        loss = totals_loss(outputs, batch, *args)
        opt.zero_grad()
        loss["totals"].backward()
        opt.step()
    plans = (anchors + residual)[0, 0].detach()
    xs = plans[..., 0].mean(-1)  # each plan's stick, left or right
    assert sorted(xs.sign().tolist()) == [-1.0, 1.0]
    assert plans[..., :2].norm(dim=-1).mean() > 0.8  # each the whole push
    assert (plans[..., 2].mean(-1).sign() == xs.sign()).all()  # turning with it
    assert abs(float(loss["totals_plan_top"]) - 0.5) < 1e-6  # each wins half
    assert torch.softmax(scores[0, 0], -1).min() > 0.4  # nothing to choose by


def test_the_graphed_loss_with_plans_is_the_loss():
    import pytest

    if not torch.cuda.is_available():
        pytest.skip("no GPU")
    from agentzero.policy.events import direct_width
    from agentzero.policy.totals import LOSS_BATCH, GraphedTotals

    g = torch.Generator().manual_seed(4)
    b, t, h, k = 4, 8, 60, 3
    batch = {
        key: v.cuda() for key, v in two_ways_batch(b, t, h).items() if key in LOSS_BATCH
    }
    args = (h, t - 1, "forward", 1.0, 1.0)
    graphed = GraphedTotals(*args)
    for step in range(3):
        made = {
            "direct": torch.randn(
                b, 1, h, direct_width(totals=True, plans=True), generator=g
            ),
            "plans": torch.randn(b, 1, k, h, 4, generator=g),
            "scores": torch.randn(b, 1, k, generator=g),
        }
        mine = {key: v.cuda().requires_grad_() for key, v in made.items()}
        theirs = {key: v.cuda().requires_grad_() for key, v in made.items()}
        want = totals_loss(mine, batch, *args)
        got = graphed(theirs, batch)
        want["totals"].backward()
        got["totals"].backward()
        for key, value in want.items():
            torch.testing.assert_close(got[key], value.float(), rtol=1e-4, atol=1e-5)
        for key in made:
            torch.testing.assert_close(
                theirs[key].grad, mine[key].grad, rtol=1e-4, atol=1e-6
            )
