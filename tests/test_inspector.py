"""The inspector's HTTP endpoints on a real session."""

import io
import json
import threading
from urllib.error import HTTPError
from urllib.request import urlopen

import pytest
from PIL import Image

from agentzero.data.inspector import Library, make_server
from agentzero.data.labels import frame_labels
from agentzero.data.session import load_session


@pytest.fixture(scope="module")
def server(sessions_by_height):
    """A running inspector over every session, the first 360p one's
    inspector, and the base URL with that session and segment chosen."""
    if 360 not in sessions_by_height:
        pytest.skip("no 360p session")
    path = sessions_by_height[360]
    segment = load_session(path).segment().video.name
    predictions = {1: {"frame": 1, "valid": True, "buttons": ["zr"]}}
    library = Library(
        list(sessions_by_height.values()),
        predictions=(path.name, segment, predictions),
    )
    server = make_server(library, "127.0.0.1", 0)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    url = f"http://127.0.0.1:{server.server_address[1]}"
    yield library.inspector(path.name), url, f"s={path.name}&seg={segment}"
    server.shutdown()


def get(url: str) -> bytes:
    with urlopen(url) as response:
        return response.read()


def test_page_and_sessions(server):
    _, url, _ = server
    page = get(url + "/")
    assert b"<script>" in page
    assert b"studio.css" in page
    assert get(url + "/studio.css").startswith(b"/* Copied verbatim")
    assert b".strip" in get(url + "/inspector.css")
    sessions = json.loads(get(url + "/api/sessions"))
    assert sessions["single"] is False
    for summary in sessions["sessions"]:
        assert summary["height"] > 0
        assert summary["fps"] > 0
        assert summary["segments"]


def test_info(server):
    inspector, url, query = server
    info = json.loads(get(f"{url}/api/info?{query}"))
    assert info["frames"] == len(inspector.segment)
    assert info["predictions"] is True
    assert info["summary"]["name"] == inspector.session.name
    assert "calibration" in info
    with pytest.raises(HTTPError) as error:
        get(f"{url}/api/info?s=no-such-session")
    assert error.value.code == 400


def test_frame(server):
    _, url, query = server
    for overlay in (0, 1):
        jpeg = get(f"{url}/api/frame?{query}&n=3&delay=0&overlay={overlay}")
        assert Image.open(io.BytesIO(jpeg)).size == (640, 360)
    with pytest.raises(HTTPError) as error:
        get(f"{url}/api/frame?{query}&n=-1")
    assert error.value.code == 400


def test_labels(server):
    inspector, url, query = server
    labels = json.loads(get(f"{url}/api/labels?{query}&start=0&stop=5"))
    # The same lines as the exported ground truth at the session's delay
    assert labels["truth"] == frame_labels(inspector.segment.actions, 0, 5)
    assert labels["predictions"][1]["buttons"] == ["zr"]
    assert labels["predictions"][0] is None
    # Another delay realigns the truth but keeps the frames
    delayed = json.loads(get(f"{url}/api/labels?{query}&start=0&stop=5&delay=100"))
    assert [label["frame"] for label in delayed["truth"]] == [0, 1, 2, 3, 4]
    frame = json.loads(get(f"{url}/api/random?{query}&active=1"))["frame"]
    assert 0 <= frame < len(inspector.segment)
