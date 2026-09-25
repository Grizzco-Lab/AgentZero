"""The per-frame labels format on a synthetic table."""

import json

import numpy as np

from agentzero.data.controller import BUTTON_NAMES
from agentzero.data.labels import frame_labels, read_labels, write_labels
from agentzero.data.session import FrameActions


def test_labels_round_trip(tmp_path):
    buttons = np.zeros((3, len(BUTTON_NAMES)), bool)
    buttons[1, BUTTON_NAMES.index("zr")] = True
    buttons[1, BUTTON_NAMES.index("sr_left")] = True
    actions = FrameActions(
        time_ms=np.array([0.0, 33.3, 66.7]),
        mask=np.array([True, True, False]),
        buttons=buttons,
        buttons_held=buttons,
        sticks=np.array([[2048, 2048, 100, 4000]] * 3, np.float32),
        gyro=np.array([[0.0, 0.0, 0.0], [0.1, -0.25, 1.5], [0, 0, 0]], np.float32),
        accel=np.zeros((3, 3), np.float32),
    )
    labels = frame_labels(actions)
    assert labels[1] == {
        "frame": 1,
        "valid": True,
        "buttons": ["zr", "sr_left"],
        "left_stick": [2048.0, 2048.0],
        "right_stick": [100.0, 4000.0],
        "gyro_deg": [0.1, -0.25, 1.5],
    }
    assert labels[2]["valid"] is False
    assert frame_labels(actions, 1, 2) == labels[1:2]

    path = tmp_path / "labels.jsonl"
    write_labels(path, labels)
    lines = path.read_text().splitlines()
    assert [json.loads(line)["frame"] for line in lines] == [0, 1, 2]
    assert read_labels(path) == {label["frame"]: label for label in labels}
