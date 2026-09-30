"""The block bootstrap that tells real differences between policies from
noise (agentzero.policy.score)."""

import json

import numpy as np

from agentzero.policy.score import (
    BLOCK,
    blocks,
    compare,
    read_blocks,
    seed_spread,
    summary,
    verdict,
)


def test_blocks_leave_out_a_short_tail():
    assert blocks(2 * BLOCK + 200) == [slice(0, BLOCK), slice(BLOCK, 2 * BLOCK)]
    assert blocks(2 * BLOCK + BLOCK // 3)[-1] == slice(
        2 * BLOCK, 2 * BLOCK + BLOCK // 3
    )
    assert blocks(100) == []


def rows_of(values: dict[str, np.ndarray]) -> dict:
    """One set's blocks: each policy's F1 per block, on the same blocks."""
    return {
        "player": {
            run: {
                ("job", i * BLOCK, (i + 1) * BLOCK): {"frame_f1_tolerant": float(v)}
                for i, v in enumerate(vs)
            }
            for run, vs in values.items()
        }
    }


def test_a_shift_on_every_block_is_real_and_noise_is_not():
    rng = np.random.default_rng(1)
    base = rng.normal(0.5, 0.05, 40)
    rows = rows_of(
        {"f12-yes": base, "better": base + 0.03, "same": base + rng.normal(0, 0.01, 40)}
    )
    res = compare(rows, keys=("frame_f1_tolerant",), resamples=500)
    better, same = (
        res["player"]["better"]["frame_f1_tolerant"],
        res["player"]["same"]["frame_f1_tolerant"],
    )
    assert abs(better["diff"] - 0.03) < 1e-9 and better["diff_ci"][0] > 0
    assert verdict(better, 0.01) == "+"
    assert verdict(better, 0.05) == "="  # a seed spread larger than the shift
    assert verdict(same, 0.0) == "="
    assert verdict(res["player"]["f12-yes"]["frame_f1_tolerant"], 0.0) == ""
    assert res["player"]["better"]["waves"] == 40


def test_the_seed_spread_is_the_largest_gap_within_a_recipe():
    res = {
        "player": {
            r: {"k": {"mean": m}}
            for r, m in (
                ("f12-yes", 0.50),
                ("f12-yes-s1", 0.52),
                ("pd25", 0.40),
                ("pd25-s1", 0.45),
                ("advbs", 0.9),
            )
        }
    }
    assert abs(seed_spread(res, keys=("k",))["player"]["k"] - 0.05) < 1e-12
    assert (
        seed_spread({"azu": {"advbs": {"k": {"mean": 1.0}}}}, keys=("k",))["azu"]["k"]
        is None
    )


def test_scoring_files_are_read_by_block_and_summarised(tmp_path):
    per_wave = [
        {"track": "t", "range": [0, BLOCK], "frame_f1_tolerant": 0.5},
        {"track": "t", "range": [BLOCK, 2 * BLOCK], "frame_f1_tolerant": 0.6},
    ]
    path = tmp_path / "decode.json"
    path.write_text(
        json.dumps(
            {
                "player": {
                    "f12-yes": {"mean": {"per_wave": per_wave}},
                    "pd25": {"mean": {"per_wave": per_wave}},
                }
            }
        )
    )
    rows = read_blocks([path])
    assert sorted(rows["player"]["pd25"]) == [("t", 0, BLOCK), ("t", BLOCK, 2 * BLOCK)]
    res = compare(rows, resamples=50)
    line = summary(res, seed_spread(res))
    assert "pd25 (yours, 2 blocks): F1±2 +0.000=" in line
