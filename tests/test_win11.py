"""The win11 runner's pure parts: what a command reads and writes, the job
script, and what the VM's answers mean."""

from pathlib import Path

import pytest

from agentzero import win11


def test_a_command_names_its_inputs_and_outputs(tmp_path, monkeypatch):
    monkeypatch.setattr(win11, "root", lambda: tmp_path)
    (tmp_path / ".cache/corpus/v4").mkdir(parents=True)
    (tmp_path / ".cache/corpus/stream-v4").mkdir()
    (tmp_path / "runs/v4").mkdir(parents=True)
    (tmp_path / "runs/v4/best.pt").write_bytes(b"x")
    (tmp_path / "runs/v4/args.json").write_text("{}")
    (tmp_path / "runs/policy/old-azu").mkdir(parents=True)
    (tmp_path / "runs/policy/old-azu/last.pt").write_bytes(b"y")
    (tmp_path / "splits.json").write_text("{}")
    command = (
        "python -m agentzero.policy.tokens --splits splits.json"
        " --cache .cache/corpus/v4 --out runs/policy/new-azu --init-idm runs/v4/best.pt"
        " --stream --steps 12000 --seed 0 && python -m agentzero.policy.tokens"
        f" --out {tmp_path}/runs/policy/new --init runs/policy/old-azu/last.pt"
        " --context 240"
    )
    assert [p.relative_to(tmp_path).as_posix() for p in win11.inputs_of(command)] == [
        "splits.json",
        ".cache/corpus/v4",
        "runs/v4/best.pt",
        "runs/v4/args.json",
        "runs/policy/old-azu/last.pt",
        ".cache/corpus/stream-v4",
    ]
    assert win11.out_dirs_of(command) == [
        tmp_path / "runs/policy/new-azu",
        tmp_path / "runs/policy/new",
    ]
    # --out folders are outputs even when they exist; a missing path is
    # not an input
    (tmp_path / "runs/policy/new-azu").mkdir()
    assert tmp_path / "runs/policy/new-azu" not in win11.inputs_of(command)
    assert win11.inputs_of("python -m x --init runs/none.pt") == []


def test_the_job_script_and_the_vm_paths(tmp_path, monkeypatch):
    monkeypatch.setattr(win11, "root", lambda: tmp_path)
    text = win11.job_script("python -m agentzero.policy.tokens --out runs/policy/a")
    assert text.startswith("@echo off\r\n")
    assert 'call "C:\\Users\\cjr\\AgentZero\\runs\\win11\\job-env.cmd"\r\n' in text
    assert text.endswith(
        "--out runs/policy/a\r\necho == exit %errorlevel% %date% %time%\r\n"
    )
    assert win11.vm_path(tmp_path) == "C:\\Users\\cjr\\AgentZero"
    assert (
        win11.vm_path(tmp_path / "runs/win11/jobs/a.cmd")
        == "C:\\Users\\cjr\\AgentZero\\runs\\win11\\jobs\\a.cmd"
    )
    assert (
        win11.vm_path(
            Path("/home/cjr/DropboxRemote/SalmonRun/TopPlayers/segments.jsonl")
        )
        == "C:\\Users\\cjr\\agentzero-data\\SalmonRun\\TopPlayers\\segments.jsonl"
    )
    (tmp_path / "runs/policy/a").mkdir(parents=True)
    assert win11.vm_relative(tmp_path / "runs/policy/a") == "runs/policy/a"


def test_what_the_vm_answers():
    alive, code, lines = win11.parse_state(
        "step 250/300 loss 3.2\nstep 300/300 loss 3.1\n--alive--\nTrue\n"
    )
    assert (alive, code) == (True, None) and lines[-1] == "step 300/300 loss 3.1"
    alive, code, lines = win11.parse_state(
        "done; best validation loss 5.240 (step 150); runs\\policy\\s\n"
        "== exit 0 Tue 09/29/2026 23:59:30.36\n--alive--\nFalse\n"
    )
    assert (alive, code) == (False, 0)
    assert win11.results(lines) == ["s: best val loss 5.240 at step 150"]
    assert (
        win11.parse_state("Traceback\n== exit -1073741819 x\n--alive--\nFalse")[1] < 0
    )
    doc = win11.parse_gpu(
        "NVIDIA GeForce RTX 4080 SUPER, 97, 8123, 16376, 61, 250.12\n"
        "--apps--\n5120, C:\\Users\\cjr\\AgentZero\\.venv\\Scripts\\python.exe, 7900\n"
        "1864, C:\\Windows\\System32\\dwm.exe, [N/A]\n"
        "23272, C:\\Users\\cjr\\AgentZero\\.venv\\Scripts\\python.exe, [N/A]\n"
    )
    assert doc["gpu"]["name"] == "NVIDIA GeForce RTX 4080 SUPER"
    assert doc["gpu"]["utilization_percent"] == 97 and doc["gpu"]["power_w"] == 250.12
    assert doc["processes"] == [
        {"pid": 5120, "name": "python.exe", "memory_mib": 7900},
        {"pid": 23272, "name": "python.exe", "memory_mib": None},
    ]
    # That answer is an older runner's: no power limit, fan, clock, CPU,
    # memory or disk
    assert doc["gpu"]["power_limit_w"] is None and doc["gpu"]["pstate"] is None
    assert doc["cpu"] is None and doc["memory"] is None and doc["disk"] is None
    assert win11.parse_gpu("--apps--\n")["gpu"]["name"] == ""


def test_the_vm_reads_its_gpu_cpu_memory_and_disk_alike():
    doc = win11.parse_gpu(
        "NVIDIA GeForce RTX 4080 SUPER, 93, 4916, 16376, 89, 242.14, 320.00, 99,"
        " 2580, P2\n--apps--\n"
        "5120, C:\\Users\\cjr\\AgentZero\\.venv\\Scripts\\python.exe, [N/A]\n"
        "--disk--\n360326991872 175611731968\n"
        "--cpu--\n35 16\n"
        "--memory--\n33516540 19389304\n"
    )
    gpu = doc["gpu"]
    assert (gpu["power_w"], gpu["power_limit_w"]) == (242.14, 320)
    assert (gpu["fan_percent"], gpu["sm_clock_mhz"], gpu["pstate"]) == (99, 2580, "P2")
    assert doc["processes"] == [{"pid": 5120, "name": "python.exe", "memory_mib": None}]
    assert doc["disk"] == {"free": 360326991872, "total": 535_938_723_840}
    assert doc["cpu"] == {"percent": 35.0, "cores": 16}
    assert doc["memory"] == {
        "used": (33516540 - 19389304) * 1024,
        "total": 33516540 * 1024,
    }
    # Fields nvidia-smi does not support, a VM that gives no load
    unsupported = win11.parse_gpu("A, 1, 2, 3, 4, 5, [N/A], [N/A], 7, [N/A]\n")
    assert unsupported["gpu"]["fan_percent"] is None
    assert unsupported["gpu"]["pstate"] is None
    assert win11.parse_cpu(" 16\n") is None
    assert win11.parse_cpu("x 16") is None
    assert win11.parse_memory("0 0") is None
    assert win11.parse_memory("") is None


def test_runs_through_a_link(tmp_path, monkeypatch):
    # runs/ may be a link out of the checkout (2026-09-30: out of /home's
    # snapshots): paths resolved through it are mapped back under the
    # checkout, for the VM's paths, the tar members and the inputs
    checkout, elsewhere = tmp_path / "checkout", tmp_path / "nosnap"
    (elsewhere / "policy/a").mkdir(parents=True)
    (elsewhere / "policy/a/last.pt").write_bytes(b"x")
    checkout.mkdir()
    (checkout / "runs").symlink_to(elsewhere)
    monkeypatch.setattr(win11, "root", lambda: checkout)
    resolved = (checkout / "runs/win11/jobs/a.cmd").resolve()
    assert not resolved.is_relative_to(checkout)
    assert win11.unresolved(resolved) == checkout / "runs/win11/jobs/a.cmd"
    assert (
        win11.vm_path(resolved) == "C:\\Users\\cjr\\AgentZero\\runs\\win11\\jobs\\a.cmd"
    )
    assert win11.vm_relative(checkout / "runs/policy/a") == "runs/policy/a"
    assert win11.inputs_of("python -m x --init runs/policy/a/last.pt") == [
        checkout / "runs/policy/a/last.pt"
    ]


def test_the_vm_is_named_by_a_variable(tmp_path):
    env = tmp_path / "env"
    env.write_text("AGENTZERO_WIN11_HOST=user@vm\n")
    assert win11.host({}, env) == "user@vm"
    with pytest.raises(RuntimeError, match="AGENTZERO_WIN11_HOST"):
        win11.host({}, tmp_path / "none")


def test_a_status_query_that_hangs_is_given_up(tmp_path, monkeypatch):
    monkeypatch.setattr(win11, "ssh_command", lambda: ["sleep"])
    monkeypatch.setattr(win11, "STATUS_WITHIN", 0.2)
    real = win11.remote
    monkeypatch.setattr(win11, "remote", lambda _, within: real("30", within=within))
    status = win11.gpu_status()
    assert not status["ok"] and "timed out" in status["error"]
