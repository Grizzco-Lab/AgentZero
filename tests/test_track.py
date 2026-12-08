"""Helpers of the box follower that need neither a model nor a video."""

import pytest
import torch

from agentzero.track.sam2 import (
    GIB,
    box_of_mask,
    choose_device,
    fitted,
    frame_order,
    jumped,
    margins,
)
from agentzero.track.serve import parse_request


def test_frame_order():
    assert frame_order(10, 3, "forward", 100) == [10, 11, 12, 13]
    assert frame_order(10, 3, "backward", 100) == [10, 9, 8, 7]
    # Clipped at both ends of the video
    assert frame_order(98, 5, "forward", 100) == [98, 99]
    assert frame_order(1, 5, "backward", 100) == [1, 0]
    assert frame_order(0, 5, "backward", 100) == [0]
    with pytest.raises(ValueError):
        frame_order(0, 1, "sideways", 100)


def test_box_of_mask():
    mask = torch.zeros(10, 20, dtype=torch.bool)
    assert box_of_mask(mask) is None
    mask[2:5, 4:10] = True
    assert box_of_mask(mask) == (0.2, 0.2, 0.3, 0.3)


def test_jumped():
    box = (0.1, 0.1, 0.1, 0.1)
    assert not jumped(box, (0.2, 0.2, 0.15, 0.15))
    assert jumped(box, (0.0, 0.0, 0.2, 0.2))
    assert jumped(box, (0.1, 0.1, 0.05, 0.05))


def test_fitted_keeps_the_drawn_margins():
    prompt = (0.1, 0.1, 0.2, 0.4)
    mask = (0.15, 0.1, 0.1, 0.2)  # the top of the thing shows
    margin = margins(prompt, mask)
    assert fitted(mask, margin) == pytest.approx(prompt)
    # The mask moved right and grew to twice its size: so does the box
    moved = fitted((0.35, 0.1, 0.2, 0.4), margin)
    assert moved == pytest.approx((0.25, 0.1, 0.4, 0.8))
    # Clipped to the frame
    assert fitted((0.9, 0.5, 0.1, 0.3), margin)[2] == pytest.approx(0.15)


def test_choose_device():
    assert choose_device("cpu", 10 * GIB, 1)[0] == "cpu"
    assert choose_device("auto", None, 1) == ("cpu", "no CUDA GPU")
    assert choose_device("auto", 8 * GIB, 3)[0] == "cuda"
    device, reason = choose_device("auto", GIB // 2, 3)
    assert device == "cpu" and reason.startswith("GPU busy")
    # Asked for by name, the GPU is used even when short of memory
    assert choose_device("cuda", GIB // 2, 3)[0] == "cuda"


def test_parse_request(tmp_path):
    video = tmp_path / "video-01.mkv"
    video.write_bytes(b"")
    body = {
        "video": str(video),
        "start": 5,
        "count": 60,
        "boxes": [{"id": 3, "x": 0.1, "y": 0.2, "w": 0.3, "h": 0.4}],
    }
    args = parse_request(body)
    assert args["direction"] == "forward" and args["device"] == "auto"
    assert args["prompts"][0].id == 3 and args["prompts"][0].h == 0.4
    for bad in (
        {"video": str(tmp_path / "missing.mkv")},
        {"count": 0},
        {"boxes": []},
        {"boxes": [{"id": 1, "x": 0, "y": 0, "w": 0, "h": 0.1}]},
        {"direction": "up"},
    ):
        with pytest.raises(ValueError):
            parse_request(body | bad)
