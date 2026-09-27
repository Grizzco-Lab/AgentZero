"""The vtext pair building and metrics, without models or videos."""

import random

import torch
from torch.nn import functional as F

from agentzero.vtext.entities import Entity, Tagger, auroc
from agentzero.vtext.model import Contrastive, info_nce
from agentzero.vtext.pairs import clean_text, negative_times, segments
from agentzero.vtext.train import make_folds, ranks_of, same_clip, summarize


def moment(raw: str, aligned: bool = True, kind: str = "wave_timer") -> dict:
    return {"raw": raw, "kind": kind, "aligned": aligned, "needs_hud": not aligned}


def test_segments_cut_at_moments():
    text = "W1\n94s - dove too early\n86s - grabbed an egg by accident"
    pieces = segments(text, [moment("W1\n94s"), moment("86s")])
    assert [m["raw"] for _, m in pieces] == ["W1\n94s", "86s"]
    assert pieces[0][0].startswith("W1\n94s - dove")
    assert pieces[1][0] == "86s - grabbed an egg by accident"


def test_segments_lead_in_and_alone():
    # A short lead-in on the moment's line joins it
    pieces = segments("at 1:20 you jumped", [moment("1:20", kind="video_time")])
    assert pieces == [("at 1:20 you jumped", moment("1:20", kind="video_time"))]
    # Text before the first moment on its own line is a piece without one
    pieces = segments("Nice run overall.\n1:20 jumped", [moment("1:20")])
    assert pieces[0] == ("Nice run overall.", None)
    # A moment alone on its line joins the next
    pieces = segments("W2\n50s stalled", [moment("W2", kind="unknown"), moment("50s")])
    assert len(pieces) == 1 and pieces[0][0] == "W2 50s stalled"


def test_clean_text():
    assert clean_text("94s - dove too early", "94s") == "dove too early"
    assert clean_text("** 24s** = small window", "24s") == "small window"
    assert (
        clean_text("see <:Flyfish:5296834> at https://youtu.be/x?t=5 <@123>", "x")
        == "see Flyfish at"
    )


def test_negative_times_keep_away_from_moments():
    rng = random.Random(0)
    times = negative_times(60.0, [10.0, 30.0], 5, rng)
    assert len(times) == 5
    assert all(abs(t - m) >= 6.0 for t in times for m in (10.0, 30.0))
    assert all(3.0 <= t <= 58.0 for t in times)
    assert negative_times(4.0, [], 3, rng) == []


def test_make_folds_balance():
    groups = ["a"] * 10 + ["b"] * 5 + ["c"] * 5 + ["d"] * 1
    folds = make_folds(groups, 3, random.Random(0))
    assert sorted(g for f in folds for g in f) == ["a", "b", "c", "d"]
    assert ["a"] in folds  # the largest group gets a fold of its own


def test_ranks_and_summary():
    sim = torch.tensor([[0.9, 0.1, 0.0], [0.5, 0.6, 0.0], [0.7, 0.8, 0.9]])
    assert ranks_of(sim, torch.tensor([0, 0, 2])).tolist() == [1, 2, 1]
    ranks = {"t2v": [1, 2, 1], "v2t": [3, 3, 3], "within": [1, 2], "within_n": [2, 4]}
    s = summarize(ranks, 3)
    assert s["t2v_r1"] == 2 / 3 and s["t2v_median"] == 1
    assert s["v2t_r1"] == 0 and s["chance_r1"] == 1 / 3
    assert s["within_r1"] == 0.5 and s["within_chance_r1"] == (1 / 2 + 1 / 4) / 2


def test_heads_and_loss():
    torch.manual_seed(0)
    model = Contrastive({"siglip": 8, "idm": 4}, 6, embed_dim=5, pool="attention")
    features = {"siglip": torch.randn(3, 10, 8), "idm": torch.randn(3, 12, 4)}
    video = model.video(features)
    text = model.text(torch.randn(3, 6))
    assert video.shape == (3, 5) and text.shape == (3, 5)
    assert torch.allclose(video.norm(dim=-1), torch.ones(3))
    loss = info_nce(video, text, model.scale(), model.video(features)[:1])
    assert loss.ndim == 0 and loss.item() > 0


def test_multi_positive_info_nce():
    torch.manual_seed(0)
    video = F.normalize(torch.randn(4, 5), dim=-1)
    text = F.normalize(torch.randn(4, 5), dim=-1)
    scale = torch.tensor(10.0)
    # Only the diagonal as positives is the plain InfoNCE
    eye = torch.eye(4, dtype=torch.bool)
    plain = info_nce(video, text, scale, video[:2])
    assert torch.allclose(plain, info_nce(video, text, scale, video[:2], eye))
    # Two comments on one clip: the copy of its clip is no longer a negative
    video[1] = video[0]
    shared = same_clip(["a", "a", "b", "c"])
    assert shared[0, 1] and shared[1, 0] and not shared[0, 2]
    assert info_nce(video, text, scale, None, shared) < info_nce(video, text, scale)


def test_tagger_and_auroc():
    tagger = Tagger(
        {
            "slammin-lid": Entity(
                "slammin-lid", "Slammin' Lid", "boss", {"Slammin' Lid", "lid"}
            ),
            "stinger": Entity("stinger", "Stinger", "boss", {"Stinger", "タワー"}),
        }
    )
    assert tagger("kill the slammin lids first") == {"slammin-lid"}
    assert tagger("two Stingers and a lid") == {"stinger", "slammin-lid"}
    assert tagger("タワーを倒す") == {"stinger"}
    assert tagger("stingray and valid points") == set()
    labels = torch.tensor([True, False, True, False])
    assert auroc(torch.tensor([0.9, 0.1, 0.8, 0.2]), labels) == 1.0
    assert auroc(torch.tensor([0.5, 0.5, 0.5, 0.5]), labels) == 0.5
