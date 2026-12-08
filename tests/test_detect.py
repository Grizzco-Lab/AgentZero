"""Helpers of the detector that need neither a model nor a video."""

import json

import pytest
import torch
from torchvision.io import write_png

from agentzero.detect import augment, data
from agentzero.detect.metrics import evaluate, summary
from agentzero.detect.model import postprocess
from agentzero.detect.serve import parse_request


def frame(n: int, *boxes: tuple[str, str]) -> dict:
    return {
        "frame": n,
        "boxes": [
            {"class": cls, "x": 0.1, "y": 0.1, "w": 0.2, "h": 0.2, "by": by}
            for cls, by in boxes
        ],
    }


def test_labeled_frames(tmp_path):
    (tmp_path / "classes.json").write_text(
        json.dumps([{"name": "chum"}, {"name": "stinger"}])
    )
    session = tmp_path / "2026-09-25_13-06-16"
    session.mkdir()
    lines = [
        frame(3, ("chum", "user"), ("stinger", "model")),
        frame(1, ("chum", "user")),
        frame(2, ("chum", "model")),
        {"frame": 4, "boxes": []},
        {"frame": 5, "boxes": [{"class": "chum", "x": 0, "y": 0, "w": 1, "h": 1}]},
    ]
    (session / "video-01.objects.jsonl").write_text(
        "\n".join(json.dumps(l) for l in lines)
    )
    frames = data.labeled_frames(tmp_path)
    # Frame 2 holds only a model box; frame 4 is a reviewed negative; a
    # missing `by` is a person's
    assert [f.frame for f in frames] == [1, 3, 4, 5]
    assert frames[1].pending == 1 and [b.cls for b in frames[1].boxes] == ["chum"]
    assert [b.cls for b in frames[1].unreviewed] == ["stinger"]
    assert frames[2].boxes == [] and frames[3].boxes[0].by == "user"
    boxes, with_class = data.count_boxes(frames)
    assert boxes == {"chum": 3} and with_class == {"chum": 3}
    assert data.read_classes(tmp_path) == ["chum", "stinger"]


def test_split_frames():
    frames = [
        data.LabeledFrame(f"s{s}", "video-01", n)
        for s in range(5)
        for n in range(10 * (s + 1))
    ]
    train, val, mode = data.split_frames(frames)
    # The smallest sessions until a fifth of the frames is held out
    assert mode == "session" and {f.session for f in val} == {"s0", "s1"}
    assert len(train) + len(val) == len(frames)
    train, val, mode = data.split_frames(frames, ["s4"])
    assert mode == "session" and {f.session for f in val} == {"s4"} and len(val) == 50
    # An empty list holds nothing out
    train, val, mode = data.split_frames(frames, [])
    assert mode == "none" and val == [] and len(train) == len(frames)
    # Two sessions: the smaller is held out, the larger always trains
    two = [f for f in frames if f.session in ("s3", "s4")]
    train, val, mode = data.split_frames(two)
    assert mode == "session" and {f.session for f in val} == {"s3"}
    assert {f.session for f in train} == {"s4"}
    # One session: the tail of each segment, in frame order
    one = [f for f in frames if f.session == "s4"]
    train, val, mode = data.split_frames(one)
    assert mode == "tail" and len(val) == 10
    assert max(f.frame for f in train) < min(f.frame for f in val)


def test_merge_model_boxes():
    existing = [
        frame(1, ("chum", "user")),
        frame(2, ("chum", "model")),
        {"frame": 4, "boxes": []},
    ]
    predicted = [
        frame(1, ("stinger", "model")),
        frame(2, ("stinger", "model")),
        frame(3, ("stinger", "model")),
        frame(4, ("stinger", "model")),
        frame(5),
    ]
    stats = data.merge_model_boxes(existing, predicted)
    assert stats == {"added": 1, "replaced": 1, "kept": 2}
    by_frame = {line["frame"]: line for line in existing}
    assert by_frame[1]["boxes"][0]["class"] == "chum"
    assert by_frame[2]["boxes"][0]["class"] == "stinger"
    assert by_frame[3]["boxes"][0]["by"] == "model"
    assert by_frame[4]["boxes"] == [] and 5 not in by_frame


def test_write_objects_sorted(tmp_path):
    path = tmp_path / "video-01.objects.jsonl"
    data.write_objects(path, [frame(5), frame(2)])
    assert [line["frame"] for line in data.read_objects(path)] == [2, 5]
    assert data.read_objects(tmp_path / "missing.jsonl") == []


def test_recording_in_progress(tmp_path):
    (tmp_path / "a").mkdir()
    (tmp_path / "a" / "session.json").write_text(json.dumps({"stopped_at_unix_ms": 1}))
    assert data.recording_in_progress(tmp_path) is None
    (tmp_path / "b").mkdir()
    (tmp_path / "b" / "session.json").write_text(json.dumps({"started_at_unix_ms": 1}))
    assert data.recording_in_progress(tmp_path) == "b"


def test_postprocess():
    logits = torch.full((1, 3, 2), -10.0)
    logits[0, 1, 0] = 3.0  # query 1 is class 0, surely
    logits[0, 2, 1] = 0.0  # query 2 is class 1 at 0.5
    boxes = torch.tensor(
        [[[0.5, 0.5, 0.2, 0.2], [0.1, 0.1, 0.4, 0.4], [0.9, 0.9, 0.4, 0.4]]]
    )
    found = postprocess(logits, boxes, ["chum", "stinger"], min_score=0.3)
    assert [b["class"] for b in found[0]] == ["chum", "stinger"]
    first = found[0][0]
    assert first["by"] == "model" and first["score"] > 0.95
    assert (first["x"], first["y"], first["w"], first["h"]) == (0.0, 0.0, 0.3, 0.3)
    # The second box is clipped at the frame's edge
    assert found[0][1]["x"] + found[0][1]["w"] <= 1.0
    assert postprocess(logits, boxes, ["chum", "stinger"], min_score=0.99) == [[]]


def test_average_precision():
    truths = [[(0, [0, 0, 10, 10]), (0, [20, 20, 30, 30])], [(1, [0, 0, 10, 10])]]
    detections = [
        [(0, 0.9, [0, 0, 10, 10]), (0, 0.8, [50, 50, 60, 60])],
        [(1, 0.7, [1, 1, 10, 10]), (0, 0.6, [0, 0, 10, 10])],
    ]
    results = evaluate(detections, truths, ["chum", "stinger", "maws"])
    chum, stinger, maws = results
    # One hit at recall 0.5, then two misses: AP50 is about 0.5
    assert chum.truths == 2 and chum.detections == 3
    assert chum.ap50 == pytest.approx(0.5, abs=0.01)
    assert stinger.ap50 == pytest.approx(1.0) and stinger.ap < 1.0
    assert maws.truths == 0 and maws.ap50 != maws.ap50  # NaN without truth
    means = summary(results)
    assert means["classes"] == 2 and means["map50"] == pytest.approx(0.75, abs=0.01)
    # A miss on an unreviewed box counts neither way
    dets = [
        [
            (0, 0.9, [0, 0, 10, 10]),
            (0, 0.8, [50, 50, 60, 60]),
            (0, 0.5, [20, 20, 30, 30]),
        ]
    ]
    gts = [[(0, [0, 0, 10, 10]), (0, [20, 20, 30, 30])]]
    plain = evaluate(dets, gts, ["chum"])[0]
    assert plain.ap50 == pytest.approx((51 + 50 * 2 / 3) / 101, abs=0.01)
    ignored = evaluate(dets, gts, ["chum"], [[(0, [50, 50, 60, 60])]])[0]
    assert ignored.ap50 == pytest.approx(1.0) and ignored.detections == 3
    # Counted from a score: right and wrong boxes, precision and recall
    at = evaluate(dets, gts, ["chum"], threshold=0.7)[0]
    assert (at.tp, at.fp) == (1, 1)
    assert at.precision == pytest.approx(0.5) and at.recall == pytest.approx(0.5)
    assert evaluate(dets, gts, ["chum"], threshold=0.95)[0].precision != 0.5


def test_gate_scores_a_boxed_class_only():
    from agentzero.detect.data import Box, LabeledFrame
    from agentzero.detect.gate import boxed_only

    frame = LabeledFrame(
        "s", "video-01", 3, [Box("stinger", 0.4, 0.2, 0.2, 0.5)], unlabeled=["chum"]
    )
    held = boxed_only(frame)
    assert "stinger" not in held.unlabeled
    assert {"player", "golden_egg", "chum"} <= set(held.unlabeled)


def test_degrade():
    torch.manual_seed(0)
    image = torch.randint(0, 256, (3, 72, 128), dtype=torch.uint8)
    out = augment.degrade(image)
    assert out.shape == image.shape and out.dtype == torch.uint8
    # Detail is lost: noise averages out towards its mean
    assert out.float().std() < image.float().std() / 2


def test_paint_unreviewed(tmp_path):
    frame = data.LabeledFrame(
        "s",
        "video-01",
        1,
        [data.Box("chum", 0.0, 0.0, 0.5, 0.5)],
        [
            data.Box("chum", 0.5, 0.5, 0.25, 0.25, "model"),
            data.Box("chum", 0.05, 0.0, 0.5, 0.5, "model"),
        ],
    )
    path = data.cache_path(tmp_path, frame)
    path.parent.mkdir(parents=True)
    write_png(torch.zeros((3, 8, 8), dtype=torch.uint8), str(path))
    plain = data.DetectionDataset([frame], ["chum"], tmp_path, 8)
    image, _, _ = plain.load(0)
    assert image.max() == 0
    _, _, meta = plain[0]
    assert [(k, rule) for k, _, rule in meta["ignore"]] == [(0, "iou"), (0, "iou")]
    painted = data.DetectionDataset([frame], ["chum"], tmp_path, 8, paint=True)
    image, _, _ = painted.load(0)
    # The free model box is painted over; the one on the person's box is not
    assert (image[:, 4:6, 4:6] == augment.FILL).all()
    assert image[:, :4, :4].max() == 0 and image.sum() == 3 * 4 * augment.FILL


def dfine_outputs(config, queries=6, denoising=4, seed=0):
    """Stacked decoder outputs as D-FINE gives them in training: logits and
    boxes with the pre-decoder prediction first, corners and reference
    points per layer, the denoising queries in front of the real ones."""
    g = torch.Generator().manual_seed(seed)
    layers, n, classes = config.decoder_layers, denoising + queries, config.num_labels
    bins = 4 * (config.max_num_bins + 1)
    boxes = torch.rand(1, layers + 1, n, 4, generator=g) * 0.4 + 0.3
    return {
        "outputs_class": torch.randn(1, layers + 1, n, classes, generator=g),
        "outputs_coord": boxes,
        "predicted_corners": torch.randn(1, layers, n, bins, generator=g),
        "initial_reference_points": boxes[:, 1:].clone(),
        "enc_topk_logits": torch.randn(1, queries, classes, generator=g),
        "enc_topk_bboxes": torch.rand(1, queries, 4, generator=g) * 0.4 + 0.3,
        "denoising_meta_values": {
            "dn_positive_idx": [torch.tensor([0, 1])],
            "dn_num_group": 1,
            "dn_num_split": [denoising, queries],
        },
    }


def test_dfine_loss():
    from transformers import DFineConfig

    from agentzero.detect.loss import dfine_loss

    config = DFineConfig(num_labels=3, decoder_layers=3)
    labels = [
        {
            "class_labels": torch.tensor([0, 2]),
            "boxes": torch.tensor([[0.4, 0.4, 0.2, 0.2], [0.6, 0.5, 0.1, 0.2]]),
        }
    ]

    def loss(outputs):
        logits, boxes = outputs["outputs_class"][:, -1], outputs["outputs_coord"][:, -1]
        return dfine_loss(logits, labels, "cpu", boxes, config, **outputs)[1]

    outputs = dfine_outputs(config)
    terms = loss(outputs)
    # The last layer with its localization term (no distillation: it is the
    # teacher), layers 0 and 1, the pre-decoder and encoder outputs, and the
    # denoising queries' three layers and pre-decoder output
    assert terms["loss_fgl"] > 0 and terms["loss_ddf"] == 0
    assert {
        "loss_fgl_aux_0",
        "loss_fgl_aux_1",
        "loss_vfl_aux_2",
        "loss_vfl_aux_3",
    } <= set(terms)
    assert "loss_fgl_aux_2" not in terms and "loss_vfl_aux_4" not in terms
    assert {"loss_fgl_dn_2", "loss_vfl_dn_3"} <= set(terms)
    # The last layer's matching sees the real queries only: denoising
    # queries made perfect change nothing there
    perfect = dfine_outputs(config)
    perfect["outputs_coord"][0, -1, :2] = labels[0]["boxes"]
    perfect["outputs_class"][0, -1, :2] = -10.0
    perfect["outputs_class"][0, -1, 0, 0] = perfect["outputs_class"][0, -1, 1, 2] = 10.0
    changed = loss(perfect)
    assert (
        changed["loss_vfl"] == terms["loss_vfl"]
        and changed["loss_bbox"] == terms["loss_bbox"]
    )
    assert changed["loss_vfl_dn_2"] != terms["loss_vfl_dn_2"]
    # Layer 1's scores are its own auxiliary output's (not dropped, not shifted)
    shifted = dfine_outputs(config)
    shifted["outputs_class"][:, 2] += 1.0
    moved = loss(shifted)
    assert moved["loss_vfl_aux_1"] != terms["loss_vfl_aux_1"]
    assert moved["loss_vfl_aux_0"] == terms["loss_vfl_aux_0"]


def test_parse_request(tmp_path):
    video = tmp_path / "video-01.mkv"
    video.write_bytes(b"")
    args = parse_request({"video": str(video), "start": 5, "count": 60})
    assert args["step"] == 1 and args["device"] == "auto" and args["min_score"] == 0.3
    for bad in (
        {"video": str(tmp_path / "missing.mkv")},
        {"video": str(video), "count": 0},
        {"video": str(video), "step": 0},
        {"video": str(video), "min_score": 2},
        {"video": str(video), "device": "tpu"},
    ):
        with pytest.raises(ValueError):
            parse_request(bad)


def test_ignore_regions_loss():
    from transformers import DFineConfig

    from agentzero.detect.loss import COVER, covered, dfine_loss

    regions = torch.tensor([[0.5, 0.5, 0.2, 0.2]])
    boxes = torch.tensor(
        [[0.5, 0.5, 0.4, 0.4], [0.55, 0.5, 0.1, 0.2], [0.1, 0.1, 0.1, 0.1]]
    )
    # The first holds the whole region, the second half of it, the third none
    assert covered(boxes, regions).tolist() == [True, COVER <= 0.5, False]
    assert not covered(boxes, regions[:0]).any()

    config = DFineConfig(num_labels=3, decoder_layers=3)
    truth = {
        "class_labels": torch.tensor([0, 2]),
        "boxes": torch.tensor([[0.4, 0.4, 0.2, 0.2], [0.6, 0.5, 0.1, 0.2]]),
    }

    def loss(ignore):
        labels = [truth | {"ignore": ignore}]
        outputs = dfine_outputs(config)
        logits, out = outputs["outputs_class"][:, -1], outputs["outputs_coord"][:, -1]
        return dfine_loss(logits, labels, "cpu", out, config, **outputs)[1]

    plain = loss(torch.zeros(0, 4))
    # A region far from every predicted box changes nothing
    assert (
        loss(torch.tensor([[0.02, 0.02, 0.01, 0.01]]))["loss_vfl"] == plain["loss_vfl"]
    )
    # A region inside every predicted box (they lie in 0.3-0.7) spares the
    # unmatched queries' background term: the classification loss drops,
    # the box terms (matched queries only) stay
    spared = loss(torch.tensor([[0.5, 0.5, 0.01, 0.01]]))
    assert spared["loss_vfl"] < plain["loss_vfl"]
    assert spared["loss_bbox"] == plain["loss_bbox"]


def test_any_class_ignore_in_evaluation():
    gts = [[(0, [0, 0, 10, 10])]]
    dets = [[(0, 0.8, [0, 0, 10, 10]), (0, 0.9, [40, 40, 60, 60])]]
    assert evaluate(dets, gts, ["chum"])[0].ap50 < 1.0
    # The false detection covers a region of any class (a thing nobody
    # labeled): not counted; a region it covers only a corner of is
    held = evaluate(dets, gts, ["chum"], [[(-1, [45, 45, 50, 50])]])[0]
    assert held.ap50 == pytest.approx(1.0)
    corner = evaluate(dets, gts, ["chum"], [[(-1, [55, 55, 70, 70])]])[0]
    assert corner.ap50 < 1.0


def test_pseudo_frames(tmp_path):
    picture = tmp_path / "frames" / "abc" / "job-00" / "00020.jpg"
    picture.parent.mkdir(parents=True)
    from torchvision.io import write_jpeg

    write_jpeg(torch.zeros((3, 36, 64), dtype=torch.uint8), str(picture))
    line = {
        "entry": "abc/job-00",
        "frame": 20,
        "source": "video:abc",
        "split": "val",
        "picture": "frames/abc/job-00/00020.jpg",
        "size": [64, 36],
        "boxes": [
            {
                "class": "scrapper",
                "x": 0.1,
                "y": 0.1,
                "w": 0.2,
                "h": 0.3,
                "by": "pseudo",
            }
        ],
        "ignore": [[0.5, 0.5, 0.25, 0.25], [0.0, 0.5, 0.1, 0.1]],
    }
    (tmp_path / "pseudo.jsonl").write_text(json.dumps(line) + "\n")
    train, val = data.pseudo_frames(tmp_path)
    assert not train and len(val) == 1 and val[0].picture == picture
    assert data.cache_path(tmp_path / "elsewhere", val[0]) == picture
    dataset = data.DetectionDataset(val, ["chum", "scrapper"], tmp_path, 32)
    _, target, meta = dataset[0]
    assert target["class_labels"].tolist() == [1]
    assert target["ignore"].shape == (2, 4)
    assert target["ignore"][0].tolist() == pytest.approx([0.625, 0.625, 0.25, 0.25])
    assert [k for k, _, _ in meta["ignore"]] == [data.IGNORE, data.IGNORE]
    assert target["ignore_spare"].all()
    # Ignore regions follow the augmentation (a flip moves them too)
    flipped = data.DetectionDataset(
        val, ["chum", "scrapper"], tmp_path, 32, augment.v2.RandomHorizontalFlip(1.0)
    )
    _, target, _ = flipped[0]
    assert target["ignore"][0].tolist() == pytest.approx([0.375, 0.625, 0.25, 0.25])
    assert target["boxes"][0, 0].item() == pytest.approx(0.8)


def test_recall_at_precision():
    from agentzero.detect.metrics import recall_at

    # Hits at ranks 1, 2, 4, 5 of 5, 6 truths: precision 1, 1, 2/3, 3/4, 4/5
    scores, matched = [0.9, 0.8, 0.7, 0.6, 0.5], [True, True, False, True, True]
    assert recall_at(scores, matched, 6, 0.8) == pytest.approx(4 / 6)
    assert recall_at(scores, matched, 6, 0.9) == pytest.approx(2 / 6)
    assert recall_at([], [], 6, 0.8) == 0.0
    assert recall_at(scores, matched, 0, 0.8) != recall_at(scores, matched, 0, 0.8)


def test_check_page_helpers():
    import random

    from agentzero.detect.check import card, one_a_place, page, pick

    boxes = [
        {"class": "chum", "x": 0.1, "y": 0.1, "w": 0.2, "h": 0.2, "score": 0.5},
        {"class": "cohock", "x": 0.1, "y": 0.1, "w": 0.2, "h": 0.21, "score": 0.6},
        {"class": "scrapper", "x": 0.6, "y": 0.6, "w": 0.2, "h": 0.2, "score": 0.4},
    ]
    # One place, two classes: the better one stays
    assert [b["class"] for b in one_a_place(boxes)] == ["cohock", "scrapper"]
    frames = [
        {"source": f"s{i}", "frame": i, "boxes": boxes[2:] if i < 3 else []}
        for i in range(10)
    ]
    chosen = pick(random.Random(0), frames, 4)
    assert len(chosen) == 4 and sum(1 for f in chosen if f["boxes"]) >= 2
    item = {
        "set": "test",
        "source": "video:x",
        "t": 61.5,
        "boxes": one_a_place(boxes),
        "size": [1280, 720],
        "jpeg": "",
    }
    html = page([item], "ckpt", 0.4, "run")
    assert html.count('name="wrong-') == 2 and 'name="missed"' in html
    assert "1:01.50" in card(0, item)


def test_weak_point_helpers():
    import numpy as np

    from agentzero.detect import weakpoints as W

    anchor = np.array([100.0, 100.0, 200.0, 300.0])
    box = np.array([[140.0, 50.0, 160.0, 70.0], [100.0, 100.0, 200.0, 300.0]])
    rel = W.relative(box, anchor)
    # The first sits above the box's middle (y -0.2), a fiftieth of its area
    assert rel[0].tolist() == pytest.approx([0.5, -0.2, 0.02])
    assert W.iou_with(box, anchor).tolist() == pytest.approx([0.0, 1.0])

    def line(frame, *boxes):
        return {
            "frame": frame,
            "boxes": [
                {"class": c, "x": x, "y": 0.4, "w": 0.1, "h": 0.1, "score": 0.9}
                for c, x in boxes
            ],
        }

    # A Steelhead seen in frames 0-1, lost for 2 frames, seen at 4: one
    # track (the gap is within GAP); another far away: a track of its own
    lines = [
        line(0, ("steelhead", 0.40)),
        line(1, ("steelhead", 0.41)),
        line(4, ("steelhead", 0.42), ("steelhead", 0.80)),
    ]
    found = sorted(W.tracks(lines), key=lambda t: t["frames"][0])
    assert [t["frames"] for t in found] == [[0, 1, 4], [4]]

    kills = [
        {"class": "stinger", "aim": [[0.5, 0.9], [0.52, 0.94]], "eggs": True},
        {"class": "stinger", "aim": [[0.48, 0.88]], "eggs": False},
    ]
    weak = W.offsets(kills)["stinger"]
    assert weak["kills"] == 2 and not weak["confirmed"]
    assert weak["aim"] == pytest.approx([0.495, 0.9], abs=0.01)
    x0, y0, x1, y1 = W.proposed([0.2, 0.2, 0.4, 0.6], weak["box"])
    assert y0 < y1
    assert 0.2 < x0 < x1 < 0.4 and y1 > 0.5


def test_spared_classes(tmp_path):
    from agentzero.detect.loss import spared
    from agentzero.detect.metrics import evaluate

    picture = tmp_path / "f.png"
    write_png(torch.zeros((3, 36, 64), dtype=torch.uint8), str(picture))
    classes = ["chum", "steelhead", "golden_egg"]
    frame = data.LabeledFrame(
        "video:x",
        "x/job-00",
        0,
        [],
        picture=picture,
        ignore=[[0.1, 0.1, 0.2, 0.2], [0.6, 0.6, 0.2, 0.2], [0.4, 0.1, 0.1, 0.1]],
        spare=[["chum"], "small", None],
        unlabeled=["golden_egg"],
    )
    _, target, meta = data.DetectionDataset([frame], classes, tmp_path, 32)[0]
    # The Chum region spares chum only; "small" spares chum and golden_egg;
    # the third spares every class
    assert target["ignore_spare"].tolist() == [
        [True, False, False],
        [True, False, True],
        [True, True, True],
    ]
    assert (2, None, "frame") in meta["ignore"]
    # A query covering the Chum region: no background term for chum, still
    # one for steelhead
    boxes = torch.tensor([[0.2, 0.2, 0.3, 0.3], [0.9, 0.1, 0.05, 0.05]])
    assert spared(boxes, target, 3).tolist() == [[True, False, False], [False] * 3]
    # In the evaluation: a steelhead on the Chum region counts as false, a
    # chum there does not, nor a golden egg anywhere (one was missed)
    dets = [
        [
            (1, 0.9, [0.1, 0.1, 0.3, 0.3]),
            (0, 0.8, [0.1, 0.1, 0.3, 0.3]),
            (2, 0.7, [0.9, 0.9, 1.0, 1.0]),
        ]
    ]
    gts = [
        [(1, [0.5, 0.5, 0.6, 0.6]), (0, [0.0, 0.0, 0.05, 0.05]), (2, [0, 0.9, 0.1, 1])]
    ]
    results = evaluate(dets, gts, classes, [meta["ignore"]])
    chum, steelhead, egg = results
    assert steelhead.ap50 == 0.0
    assert chum.ap50 == 0.0 and egg.ap50 == 0.0
    # (their only detections are spared: nothing is counted for them)
    assert chum.detections == 1 and egg.detections == 1


def test_targeted_check_choice():
    from agentzero.detect.check import choose, wanted

    rows = [
        {"class": "golden_egg", "boxes": 12, "sources": 5},
        {"class": "goldie", "boxes": 0, "sources": 0},
        {"class": "chum", "boxes": 32, "sources": 4},
        {"class": "steelhead_bomb", "boxes": 0, "sources": 0},
    ]
    need = wanted(rows)
    # measured classes and classes no click can mark are not wanted
    assert need == {"golden_egg": (8, 5), "goldie": (20, 0)}

    def item(source, *classes):
        return {"source": source, "boxes": [{"class": c} for c in classes]}

    items = [
        item("a", "chum", "chum"),
        item("a", "goldie"),
        item("b", "golden_egg", "golden_egg", "golden_egg"),
        item("c", "goldie", "golden_egg"),
    ]
    picked = choose(items, need, 3)
    # The frame with both first; then a Goldie from a source new to Goldies
    # (a box and 3 for the source) before three eggs (egg sources are enough)
    assert picked[0] is items[3] and picked[1] is items[1] and picked[2] is items[2]


def test_dense_window_and_examples():
    import numpy as np

    from agentzero.detect.dense import window_of
    from agentzero.detect.selfcheck import examples

    # A Steelhead's window reaches a box above it (its bomb)
    box = np.array([100.0, 100.0, 140.0, 180.0])
    x0, y0, x1, y1 = window_of("steelhead", box)
    assert y0 == 20.0 and y1 < 180.0 and x0 < 100.0 and x1 > 140.0
    boxes = [{"entry": e} for e in ["a", "a", "a", "b", "c"]]
    # One a job first, then a second
    assert examples({"members": [0, 1, 2, 3, 4]}, boxes)[:3] == [0, 3, 4]


def test_selfcheck_kept_boxes():
    from agentzero.detect.selfcheck import kept_boxes

    boxes = [{"entry": "e", "frame": k, "class": "chum"} for k in range(5)]
    card = {"boxes": boxes, "shown": [0, 1, 2]}
    assert kept_boxes(card | {"answer": "yes"}) == boxes
    assert kept_boxes(card | {"answer": "yes", "wrong": [1]}) == [
        boxes[0],
        *boxes[2:],
    ]
    # A no keeps only the pictures looked at and not marked wrong
    assert kept_boxes(card | {"answer": "no", "wrong": [1]}) == [boxes[0], boxes[2]]
    assert kept_boxes(card | {"answer": "no"}) == []
    assert kept_boxes(card | {"answer": None}) == []


def test_add_named():
    from agentzero.detect.pseudo import add_named

    frame = {
        "entry": "e",
        "frame": 1,
        "split": "train",
        "size": [1280, 720],
        "boxes": [],
        "ignore": [[0.1, 0.1, 0.05, 0.08], [0.5, 0.5, 0.05, 0.08]],
        "spare": [["golden_egg"], "small"],
    }
    egg = {
        "class": "golden_egg",
        "x": 0.09,
        "y": 0.09,
        "w": 0.06,
        "h": 0.1,
        "score": 0.4,
    }
    found = [
        {
            "entry": "e",
            "frame": 1,
            "boxes": [
                egg,
                # over a mask nobody named an egg
                egg | {"x": 0.49, "y": 0.49},
                # too low
                egg | {"score": 0.1},
                # two eggs wide
                egg | {"w": 0.12},
            ],
        }
    ]
    assert add_named([frame], found) == 1
    assert frame["boxes"] == [egg | {"by": "named"}]


def test_selfcheck_wrong_boxes():
    from agentzero.detect.selfcheck import wrong_boxes

    boxes = [{"entry": "e", "frame": k, "class": "scrapper"} for k in range(4)]
    assert wrong_boxes({"boxes": boxes, "answer": "no", "wrong": [2]}) == [boxes[2]]
    assert wrong_boxes({"boxes": boxes, "answer": "yes"}) == []
