"""Shared fixtures: the recorded sessions, if present on this machine."""

import json
import os
from pathlib import Path

import pytest
from torchcodec.decoders import VideoDecoder

from agentzero.data.session import find_sessions
from agentzero.refresh import is_recording

DATASET = Path(
    os.environ.get("AGENTZERO_DATASET", "/home/cjr/DropboxRemote/SalmonRun/Dataset")
)
"""Folder of recorded sessions; override with ``AGENTZERO_DATASET``."""

SOUND_SESSION = Path(
    os.environ.get(
        "AGENTZERO_SOUND_SESSION",
        "/tmp/claude-1000/-home-cjr-Developing-procon-rs/"
        "ae38eb30-188d-52a4-b9b1-f1f946151cb1/scratchpad/rec/2026-09-25_13-52-21",
    )
)
"""A session with a sound track and an empty ``controller.bin``; override
with ``AGENTZERO_SOUND_SESSION``."""


@pytest.fixture(scope="session")
def session_dirs() -> list[Path]:
    """Finished session folders of the dataset (not one being recorded, nor
    the bot's own runs, whose aborted ones may hold a frame or an empty
    video, nor the software console's, which training leaves out), skipping
    the test when there are none."""
    dirs = find_sessions(DATASET) if DATASET.is_dir() else []
    dirs = [d for d in dirs if not is_recording(d) and not is_bot_run(d) and not is_emulator(d)]
    if not dirs:
        pytest.skip(f"no sessions in {DATASET}")
    return dirs


def is_bot_run(path: Path) -> bool:
    """A session the lab recorded while the bot played (``bot`` in its
    ``session.json``)."""
    return "bot" in json.loads((path / "session.json").read_text())


def is_emulator(path: Path) -> bool:
    """A session recorded on the software console (its input ``frames:...``)."""
    video = json.loads((path / "session.json").read_text()).get("video") or {}
    return (video.get("input") or "").startswith("frames:")


@pytest.fixture(scope="session")
def sound_session_dir() -> Path:
    """The sound session folder, skipping the test when it is missing."""
    if not (SOUND_SESSION / "session.json").is_file():
        pytest.skip(f"no session at {SOUND_SESSION}")
    return SOUND_SESSION


@pytest.fixture(scope="session")
def sessions_by_height(session_dirs) -> dict[int, Path]:
    """The first session folder recorded at each video height."""
    found = {}
    for path in session_dirs:
        info = json.loads((path / "session.json").read_text())
        video = path / info["video"]["segments"][0]["file"]
        height = VideoDecoder(video, seek_mode="approximate").metadata.height
        found.setdefault(height, path)
    return found
