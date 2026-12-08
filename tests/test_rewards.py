"""The reward labels: the results screen's digits, the full-rate icon pass
and the own events."""

import numpy as np
import torch

from agentzero.rewards import events as E
from agentzero.rewards import hud as H
from agentzero.rewards import results as R


def test_runs_and_steady():
    flags = np.array([0, 1, 1, 0, 1, 1, 1, 0, 0, 0, 1], bool)
    assert E.runs(flags) == [(1, 3), (4, 7), (10, 11)]
    # a one-frame gap and a one-frame blip are flicker
    steady = E.steady(np.array([1, 1, 1, 0, 1, 1, 1, 0, 0, 0, 0, 1, 0, 0], bool))
    assert steady.astype(int).tolist() == [1, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0]


def test_downs_through_unread_frames():
    # standing, then down: the cross reads in a few frames, the rest unread
    icon = np.array([1] * 10 + [0, -1, -1, 0, -1, -1, 0, -1] * 6 + [1] * 40, np.int8)
    found = E.downs(icon)
    assert found == [(10, 58)]
    # a lone misread is no down
    assert E.downs(np.array([1] * 10 + [0] + [1] * 60, np.int8)) == []


def test_ncc_finds_the_badge_template():
    rng = np.random.default_rng(0)
    template = H.load_template()
    corners = rng.uniform(40, 60, (3, H.CORNER[0], H.CORNER[1])).astype(np.float32)
    patch = (template - template.min()) / (np.ptp(template) + 1e-6) * 200 + 20
    r = H.BADGE_HALF
    y, x = H.BADGE_ROW, H.BADGE_CENTRES[2]
    corners[1, y - r + 2 : y + r + 2, x - r - 1 : x + r - 1] = patch  # shifted a little
    scores = H.badge_scores(corners, template)
    assert scores[1, 2] > 0.99
    assert scores[0].max() < H.BADGE_ON and scores[2].max() < H.BADGE_ON
    assert scores[1, [0, 1, 3]].max() < H.BADGE_ON


def test_flat_windows_correlate_with_nothing():
    kernel = torch.ones(1, 1, 4, 4, dtype=torch.float64)
    kernel = (kernel - kernel.mean()) + torch.arange(16, dtype=torch.float64).reshape(
        1, 1, 4, 4
    )
    kernel = kernel - kernel.mean()
    kernel = kernel / kernel.norm()
    windows = np.full((2, 8, 8), 200.0, np.float32)
    windows[1] += np.random.default_rng(1).normal(0, 0.01, (8, 8)).astype(np.float32)
    out = H.best_ncc(windows, kernel, torch.ones_like(kernel), 16.0)
    assert np.all(np.abs(out) <= 1.0) and np.all(out == 0.0)


def test_digit_glyphs_read_back():
    templates = R.load_digits()
    # each template, drawn as a glyph mask, reads as its own digit (the 1
    # by its narrowness)
    for digit in (0, 2, 3, 4, 5, 6, 7, 8, 9):
        glyph = (templates[digit] > templates[digit].mean()).astype(np.float32)
        scores = (templates * R.glyph_vector(glyph)).sum((1, 2))
        scores[1] = -1
        assert int(np.argmax(scores)) == digit


def test_card_bands_find_four_cards():
    pic = np.zeros((720, 1280, 3), np.uint8)
    orange = (255, 110, 10)
    for top in (150, 292, 434, 575):
        for y0, y1 in ((top, top + 5), (top + 28, top + 32), (top + 55, top + 58)):
            pic[y0:y1, 760:1170] = orange
    assert R.card_tops(R.card_bands(pic, *R.CARD_X)) == [150, 292, 434, 575]


def synthetic_job():
    """Ten seconds at 30 fps: the recorder (icon 1) carries an egg from 2 s
    and delivers it at 4 s (the prompt shows, then goes out after the
    count rises), a teammate (icon 0) throws one in at 6 s; the recorder
    goes down at 7 s and is back at 8.5 s."""
    fps, n = 30, 300
    t = np.arange(n) / fps
    badge = np.full((n, 4), 0.3, np.float32)
    badge[(t >= 2.25) & (t < 4.05), 1] = 0.95
    badge[(t >= 5.0) & (t < 5.6), 0] = 0.95
    prompt = np.full(n, 0.4, np.float32)
    prompt[(t >= 3.8) & (t < 4.15)] = 0.95
    icon = np.ones((n, 4), np.int8)
    down = (t >= 7.0) & (t < 8.5)
    icon[down, 1] = np.where(np.arange(down.sum()) % 3 == 0, 0, -1)
    hud = {"t_s": t, "badge": badge, "icon": icon, "prompt": prompt}
    ts = np.arange(100) / 10
    delivered = np.where(ts >= 4.0, 1, 0) + np.where(ts >= 6.0, 1, 0)
    signals = {
        "t_s": ts,
        "delivered": delivered.astype(np.int16),
        "quota": np.full(100, 20, np.int16),
        "wave": np.ones(100, np.int16),
    }
    meta = {
        "start_s": 0.0,
        "waves": [{"wave": 1, "start_s": 0.5, "end_s": 9.8, "to_zero": True}],
    }
    return hud, signals, meta


def test_label_attributes_the_eggs_and_the_down():
    hud, signals, meta = synthetic_job()
    events = E.label(hud, signals, meta, own=1)
    own = [e for e in events if e["who"] == "own"]
    kinds = [e["type"] for e in own]
    assert kinds.count("delivery") == 1 and kinds.count("pickup") == 1
    assert kinds.count("death") == 1 and kinds.count("rescued") == 1
    delivery = next(e for e in own if e["type"] == "delivery")
    assert abs(delivery["t"] - 4.0) < 0.05 and delivery["value"] == E.VALUES["delivery"]
    team = [e for e in events if e["type"] == "team_delivery"]
    assert len(team) == 1 and team[0]["who"] == "slot0"
    pickup = next(e for e in own if e["type"] == "pickup")
    assert abs(pickup["t"] - (2.25 - E.BADGE_DELAY)) < 0.05
    # the dense reward holds every own value at its frame
    dense = E.dense(events, 0.0, 10.0, fps=10)
    assert np.isclose(dense.sum(), sum(e["value"] for e in own))


def test_constrain_moves_the_least_sure_eggs():
    hud, signals, meta = synthetic_job()
    events = E.label(hud, signals, meta, own=1)
    # the screen says the recorder delivered both eggs: the teammate's one,
    # the only team egg, becomes theirs
    done = E.constrain(events, hud, own=1, golden=2)
    assert done == {"golden": 2, "read": 1, "moved": 1}
    own = [e for e in events if e["type"] == "delivery" and e["who"] == "own"]
    assert len(own) == 2 and any(e["evidence"].get("promoted") for e in own)
    # and none: both go back to the team
    done = E.constrain(events, hud, own=1, golden=0)
    assert done["moved"] == -2
    assert not [e for e in events if e["type"] == "delivery"]
