"""The inspector's HTTP endpoints on a real session."""

import io
import json
import threading
from urllib.error import HTTPError
from urllib.request import urlopen

import pytest
from PIL import Image

from agentzero.data.inspector import Inspector, make_server
from agentzero.data.labels import frame_labels
from agentzero.data.session import load_session


@pytest.fixture(scope="module")
def server(sessions_by_height):
    """A running inspector on the first 360p session, and its base URL."""
    if 360 not in sessions_by_height:
        pytest.skip("no 360p session")
    session = load_session(sessions_by_height[360])
    predictions = {1: {"frame": 1, "valid": True, "buttons": ["zr"]}}
    inspector = Inspector(session, session.segment(), predictions=predictions)
    server = make_server(inspector, "127.0.0.1", 0)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield inspector, f"http://127.0.0.1:{server.server_address[1]}"
    server.shutdown()


def get(url: str) -> bytes:
    with urlopen(url) as response:
        return response.read()


def test_page_and_info(server):
    inspector, url = server
    assert b"<script>" in get(url + "/")
    info = json.loads(get(url + "/api/info"))
    assert info["frames"] == len(inspector.segment)
    assert info["predictions"] is True
    assert "calibration" in info


def test_frame(server):
    _, url = server
    for overlay in (0, 1):
        jpeg = get(f"{url}/api/frame?n=3&delay=0&overlay={overlay}")
        assert Image.open(io.BytesIO(jpeg)).size == (640, 360)
    with pytest.raises(HTTPError) as error:
        get(f"{url}/api/frame?n=-1")
    assert error.value.code == 400


def test_labels(server):
    inspector, url = server
    labels = json.loads(get(f"{url}/api/labels?start=0&stop=5&delay=0"))
    # The same lines as the exported ground truth
    assert labels["truth"] == frame_labels(inspector.segment.actions, 0, 5)
    assert labels["predictions"][1]["buttons"] == ["zr"]
    assert labels["predictions"][0] is None
    # Another delay realigns the truth but keeps the frames
    delayed = json.loads(get(f"{url}/api/labels?start=0&stop=5&delay=100"))
    assert [label["frame"] for label in delayed["truth"]] == [0, 1, 2, 3, 4]
    frame = json.loads(get(f"{url}/api/random?active=1"))["frame"]
    assert 0 <= frame < len(inspector.segment)
