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
    assert [k for k, _ in meta["ignore"]] == [0, 0]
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
