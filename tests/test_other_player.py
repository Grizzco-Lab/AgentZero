"""The program that plays in a policy's place (``player.json``)."""

import json
import subprocess
import sys

from agentzero.policy.play import other_player


def test_none_without_a_file(tmp_path):
    assert other_player(tmp_path / "best.pt") is None


def test_takes_over_with_the_arguments_and_the_frames(tmp_path):
    says = "import os, sys; print(sys.argv[1:], os.read(3, 9), sys.stdin.read())"
    named = {"command": [sys.executable, "-c", says]}
    (tmp_path / "player.json").write_text(json.dumps(named))
    (tmp_path / "frames").write_bytes(b"PCFRAME1!")
    asked = ["--checkpoint", str(tmp_path / "best.pt"), "--shared-frames", "--json"]
    play = [sys.executable, "-m", "agentzero.policy.play", *asked]
    out = subprocess.run(
        ["sh", "-c", 'exec 3< "$0"; exec "$@"', str(tmp_path / "frames"), *play],
        input="notices",
        capture_output=True,
        text=True,
        check=True,
    )
    assert out.stdout == f"{asked} {b'PCFRAME1!'} notices\n"
