"""Pause and Start (``agentzero-queue stop`` and ``launch``) on a queue file
and a checkout of their own: what a command runs and where its STOP goes,
the refusals, a job of this host started, stopped with its state saved and
started again from it (real processes, the unit faked), and the win11 side
on a fake ssh and runner."""

import json
import signal
import subprocess
import threading
import time
from datetime import datetime
from pathlib import Path

import pytest

from agentzero import jobs, queue, space, win11

TRAINER = """\
# A fake trainer: a step every 20 ms; on its STOP file it saves and exits
import json, sys, time
from datetime import datetime
from pathlib import Path
STOP = "STOP"
out = Path(sys.argv[sys.argv.index("--out") + 1])
out.mkdir(parents=True, exist_ok=True)
step = 0
if "--resume" in sys.argv and (out / "resume.pt").exists():
    step = json.loads((out / "resume.pt").read_text())["step"]
    print(f"resumed after step {step}", flush=True)
while True:
    time.sleep(0.02)
    step += 1
    if (out / STOP).exists():
        (out / "resume.pt").write_text(json.dumps({"step": step}))
        saved = datetime.now().astimezone().isoformat(timespec="seconds")
        (out / "resume.json").write_text(
            json.dumps({"saved_at": saved, "step": step, "why": "stopped on request"})
        )
        (out / STOP).unlink()
        print(f"stopped on request after step {step}; --resume goes on", flush=True)
        break
"""


@pytest.fixture(autouse=True)
def room(monkeypatch):
    """Storage is fine (no ssh); the SIGTERM handler as it was after."""
    ok = space.Check(space.Settings(), [space.Reading("disk", 900 * space.GB, 10)])
    monkeypatch.setattr(space, "check", lambda path: ok)
    monkeypatch.setattr(jobs, "POLL", 0.05)
    monkeypatch.setattr(jobs, "CLOSE_WAIT", 1.0)
    monkeypatch.delenv("AGENTZERO_UNIT_PREFIX", raising=False)
    handler = signal.getsignal(signal.SIGTERM)
    yield
    signal.signal(signal.SIGTERM, handler)


@pytest.fixture
def checkout(tmp_path, monkeypatch):
    """A checkout of its own: the commands' paths start there."""
    base = tmp_path / "checkout"
    (base / "runs" / "win11").mkdir(parents=True)
    monkeypatch.setattr(queue, "checkout", lambda: base)
    monkeypatch.setattr(win11, "root", lambda: base)
    return base


def queue_with(path, *entries):
    path.write_text(json.dumps({"version": 1, "entries": list(entries)}))


def entries(path):
    return {e["id"]: e for e in json.loads(path.read_text())["entries"]}


def runner_says(path, job=None, at=None, hold=True):
    """The win11 runner's gpu.json beside the queue, written ``at`` (now)."""
    at = at or datetime.now().astimezone().isoformat(timespec="seconds")
    (path.parent / "win11").mkdir(parents=True, exist_ok=True)
    (path.parent / "win11" / "gpu.json").write_text(
        json.dumps(
            {
                "host": "win11",
                "at": at,
                "ok": True,
                "job": {"id": job, "host_pid": 5120} if job else None,
                "runner": {"pid": 1, "hold": hold, "space": None},
            }
        )
    )


class Units:
    """systemctl, systemd-run and journalctl faked: a unit is the unit's
    own process (:func:`jobs.run_here`) on a thread of this one."""

    def __init__(self, path):
        self.path = path
        self.threads = {}
        self.started = []

    def __call__(self, command, **_):
        if command[0] == "systemd-run":
            unit = next(w for w in command if w.startswith("--unit=")).split("=", 1)[1]
            assert "--property=CPUSchedulingPolicy=idle" in command
            assert "--property=OOMScoreAdjust=800" in command
            mine = command[command.index("--here") - 2 :]
            assert mine[:2] == ["launch", mine[1]] and "--by" in command
            self.started.append(unit)
            thread = threading.Thread(
                target=jobs.run_here, args=(self.path, mine[1], 0, "by a test")
            )
            thread.start()
            self.threads[unit] = thread
            return subprocess.CompletedProcess(command, 0, "", "")
        if command[:3] == ["systemctl", "--user", "is-active"]:
            thread = self.threads.get(command[-1])
            code = 0 if thread and thread.is_alive() else 3
            return subprocess.CompletedProcess(command, code, b"", b"")
        if command[0] == "journalctl":
            return subprocess.CompletedProcess(command, 0, "", "")
        raise AssertionError(command)

    def wait(self):
        for thread in self.threads.values():
            thread.join(timeout=30)


def test_where_a_stop_file_stops_a_command(checkout):
    snapshot = checkout / "runs/chunks/code-abc/agentzero/policy"
    snapshot.mkdir(parents=True)
    (snapshot / "pixel_train.py").write_text('STOP = "STOP"\n')
    (snapshot / "corpus.py").write_text("def main(): ...\n")
    (checkout / "src/agentzero/policy").mkdir(parents=True)
    (checkout / "src/agentzero/policy/event_train.py").write_text('STOP = "STOP"\n')
    (checkout / "fake.py").write_text('STOP = "STOP"\n')
    run = "python runs/chunks/run.py OMP_NUM_THREADS=4 runs/chunks/code-abc"
    assert (
        jobs.stop_file(
            f"{run} agentzero.policy.pixel_train --out runs/policy/a", checkout
        )
        == checkout / "runs/policy/a/STOP"
    )
    # The IDM labelling saves no state: it is cancelled
    assert (
        jobs.stop_file(f"{run} agentzero.policy.corpus --out runs/l", checkout) is None
    )
    # This checkout's own module, and a script of one's own
    assert (
        jobs.stop_file("python -m agentzero.policy.event_train --out runs/b", checkout)
        == checkout / "runs/b/STOP"
    )
    assert jobs.stop_file(f"python {checkout}/fake.py --out /x/y", checkout) == Path(
        "/x/y/STOP"
    )
    # Two stages, no --out, cmd.exe's prefixes: cancelled
    two = "python -m agentzero.policy.event_train --out a"
    assert jobs.stop_file(f"{two} && {two}", checkout) is None
    assert jobs.stop_file("python -m agentzero.policy.event_train", checkout) is None
    assert jobs.stop_file("set A=1&& python fake.py --out a", checkout) is None
    assert jobs.stop_file("python 'unclosed", checkout) is None


def test_machines_and_units(monkeypatch):
    assert jobs.machine({"host": "win11", "device": "gpu"}) == "win11"
    assert jobs.machine({"device": "gpu:win11"}) == "win11"
    assert jobs.machine({"device": "gpu"}) == jobs.machine({"device": "cpu"}) == "linux"
    assert jobs.unit_name("ev13-30hz") == "agentzero-ev13-30hz"
    assert jobs.unit_name("a/b c") == "agentzero-a-b-c"
    monkeypatch.setenv("AGENTZERO_UNIT_PREFIX", "plb-test-")
    assert jobs.unit_name("x") == "plb-test-x"
    monkeypatch.setenv("PYTHONPATH", "/somewhere/src")
    monkeypatch.setattr(queue, "checkout", lambda: Path("/c"))
    env = jobs.unit_environment()
    assert (
        env["PATH"].startswith("/c/.venv/bin:")
        and env["PYTHONPATH"] == "/somewhere/src"
    )


def test_launch_refuses_with_a_reason(tmp_path, checkout, monkeypatch, capsys):
    path = checkout / "runs" / "queue.json"
    trainer = checkout / "train.py"
    trainer.write_text('STOP = "STOP"\n')
    ran = "2026-10-29T10:00:00-07:00"
    queue_with(
        path,
        {"id": "run", "status": "running", "command": "x", "started": ran},
        {"id": "over", "status": "done", "command": "x"},
        {"id": "bare", "status": "queued"},
        {"id": "first", "status": "queued", "command": "x"},
        {"id": "then", "status": "queued", "command": "x", "after": ["first"]},
        {"id": "t", "status": "paused", "started": ran,
         "command": f"python {trainer} --resume --out {checkout}/runs/t"},
        {"id": "anew", "status": "paused", "started": ran,
         "command": f"python {trainer} --out {checkout}/runs/anew"},
    )  # fmt: skip

    def refused(entry_id):
        with pytest.raises(jobs.Refused) as e:
            jobs.launch_entry(path, entry_id, "by a test")
        return e.value.kind, e.value.reason

    assert refused("run")[0] == "running"
    assert refused("over")[0] == "status"
    assert refused("bare")[0] == "command"
    assert refused("then") == ("waits", "then waits for first")
    # It ran and saves its state: nothing to go on from, or no --resume
    assert refused("t") == (
        "resume",
        f"nothing to resume t from: no resume.pt in {checkout}/runs/t",
    )
    assert "would start over" in refused("anew")[1]
    (checkout / "runs/t").mkdir()
    (checkout / "runs/t/resume.pt").write_bytes(b"x")
    monkeypatch.setattr(jobs, "unit_active", lambda unit, run=None: unit.endswith("t"))
    assert refused("t") == ("running", "its unit agentzero-t runs")
    held = space.Check(space.Settings(), [space.Reading("disk", 100 * space.GB, 10)])
    monkeypatch.setattr(space, "check", lambda path: held)
    assert refused("t")[0] == "storage"
    # The command line: exit 75 while storage holds, 3 for the rest, the
    # reason in its JSON
    with pytest.raises(SystemExit) as stop:
        queue.main(["--file", str(path), "launch", "t", "--json"])
    assert stop.value.code == space.HELD_EXIT
    out = json.loads(capsys.readouterr().out)
    assert out["refused"] == "storage" and out["reason"].startswith("storage critical")
    with pytest.raises(SystemExit) as stop:
        queue.main(["--file", str(path), "stop", "over", "--json"])
    assert stop.value.code == jobs.REFUSED
    assert json.loads(capsys.readouterr().out)["refused"] == "not-running"
    # Nothing was written
    assert (
        entries(path)["t"]["status"] == "paused" and "notes" not in entries(path)["t"]
    )


def test_a_job_here_stops_with_its_state_saved_and_goes_on_from_it(tmp_path, checkout):
    # A scratch queue of its own, its fake trainer and run folder in it
    path = tmp_path / "lab" / "runs" / "queue.json"
    path.parent.mkdir(parents=True)
    trainer = path.parent / "train.py"
    trainer.write_text(TRAINER)
    out = path.parent / "policy" / "t"
    queue_with(
        path,
        {"id": "t", "status": "queued", "device": "gpu:linux",
         "command": f"python {trainer} --resume --out {out}"},
    )  # fmt: skip
    units = Units(path)
    entry = entries(path)["t"]
    plan = jobs.launch_here(path, entry, "by a test", 0, True, run=units)
    assert plan["unit"] == "agentzero-t" and not units.started
    started = jobs.launch_here(path, entry, "by a test", 0, False, run=units)
    assert started["done"] == "running" and started["pgid"]
    e = entries(path)["t"]
    assert e["status"] == "running" and e["pgid"] == started["pgid"]
    assert e["notes"][-1]["text"] == "started by a test as the user unit agentzero-t"
    # A second copy is never started
    with pytest.raises(jobs.Refused) as again:
        jobs.launch_here(path, e, "by a test", 0, False, run=units)
    assert again.value.kind == "running"
    time.sleep(0.3)
    plan = jobs.stop_here(path, e, "by a test", 20, True, run=units)
    assert plan["how"] == "STOP" and plan["stop_file"] == str(out / "STOP")
    stopped = jobs.stop_here(path, e, "by a test", 20, False, run=units)
    units.wait()
    e = entries(path)["t"]
    step = json.loads((out / "resume.json").read_text())["step"]
    assert stopped["how"] == "STOP" and stopped["saved"] == f"saved at step {step:,}"
    assert stopped["step"] == step
    assert e["status"] == "paused" and "stopping" not in e and "ended" not in e
    assert e["result_summary"].startswith(f"stopped on request after step {step}")
    assert e["notes"][-1]["text"] == f"paused by a test: saved at step {step:,} (STOP)"
    # Start goes on from the save, in the same log
    resumed = jobs.launch_here(path, e, "by a test", 0, False, run=units)
    assert resumed["resume"] == step
    assert resumed["text"].endswith(f"on from its save at step {step:,}")
    time.sleep(0.3)
    jobs.stop_here(path, entries(path)["t"], "by a test", 20, False, run=units)
    units.wait()
    log = (path.parent / "jobs/t.log").read_text()
    assert f"resumed after step {step}" in log
    assert entries(path)["t"]["status"] == "paused"


def test_a_job_that_saves_nothing_is_cancelled(tmp_path, checkout):
    path = tmp_path / "lab" / "queue.json"
    path.parent.mkdir()
    sleeper = subprocess.Popen(
        ["sleep", "300"], cwd=path.parent, start_new_session=True
    )
    try:
        queue_with(
            path,
            {"id": "label", "status": "running", "pgid": sleeper.pid,
             "command": "python -m agentzero.policy.corpus --out runs/labels"},
        )  # fmt: skip
        out = jobs.stop_here(
            path, entries(path)["label"], "by a test", 5, False, run=Units(path)
        )
        assert sleeper.wait(timeout=10) == -signal.SIGTERM
        assert out["how"].startswith("cancelled")
        e = entries(path)["label"]
        assert e["status"] == "paused" and e["notes"][-1]["text"].startswith(
            "paused by a test: cancelled"
        )
    finally:
        sleeper.kill()
        sleeper.wait()


def test_a_frozen_job_gets_its_stop_and_one_with_nothing_left_is_paused(
    tmp_path, checkout
):
    path = tmp_path / "lab" / "queue.json"
    lab = path.parent
    lab.mkdir()
    (lab / "train.py").write_text('STOP = "STOP"\n')
    sleeper = subprocess.Popen(["sleep", "300"], cwd=lab, start_new_session=True)
    try:
        sleeper.send_signal(signal.SIGSTOP)
        time.sleep(0.2)
        queue_with(
            path,
            {"id": "f", "status": "running", "pgid": sleeper.pid,
             "command": f"python {lab}/train.py --out {lab}/runs/f"},
            {"id": "gone", "status": "running", "pgid": 999999999, "command": "x"},
        )  # fmt: skip
        out = jobs.stop_here(path, entries(path)["f"], "by a test", 5, False)
        assert out["done"] == "stopping" and (lab / "runs/f/STOP").exists()
        e = entries(path)["f"]
        assert e["status"] == "running" and e["stopping"]
        assert "frozen" in e["notes"][-1]["text"]
    finally:
        sleeper.kill()
        sleeper.wait()
    out = jobs.stop_here(
        path, entries(path)["gone"], "by a test", 5, False, run=Units(path)
    )
    assert out["how"] == "mark"
    assert entries(path)["gone"]["status"] == "paused"


def test_the_units_process_restarts_and_closes_its_entry(tmp_path, checkout):
    path = tmp_path / "lab" / "queue.json"
    path.parent.mkdir()
    flag = path.parent / "second"
    command = (
        f"if [ -e {flag} ]; then echo all good; else touch {flag}; "
        "echo 'RuntimeError: once'; exit 3; fi"
    )
    queue_with(path, {"id": "r", "status": "running", "command": command})
    assert jobs.run_here(path, "r", 1, "by a test", sleep=lambda s: None) == 0
    e = entries(path)["r"]
    assert e["status"] == "done" and e["result_summary"] == "all good"
    assert e["notes"][0]["text"] == "restart 1 of 1 after exit 3: RuntimeError: once"
    assert e["log"] == str(path.parent / "jobs/r.log")
    flag.unlink()
    queue_with(path, {"id": "r", "status": "running", "command": command})
    assert jobs.run_here(path, "r", 0, "by a test") == 3
    e = entries(path)["r"]
    assert (
        e["status"] == "failed" and e["result_summary"] == "exit 3: RuntimeError: once"
    )
    # A pause asked before it starts: it never does
    flag.unlink()
    queue_with(
        path, {"id": "r", "status": "running", "command": command, "stopping": "x"}
    )
    assert jobs.run_here(path, "r", 0, "by a test") == 0
    assert entries(path)["r"]["status"] == "paused" and flag.exists() is False


def test_a_copy_of_the_queue_acts_only_in_its_own_folder(
    tmp_path, checkout, monkeypatch, capsys
):
    # The checkout's run folder with a job working in the checkout, and a
    # copy of the queue as a test lab keeps one: a link to that run folder,
    # the real entries' commands, the real job's process group
    real = checkout / "runs/policy/ev12"
    real.mkdir(parents=True)
    (checkout / "train.py").write_text('STOP = "STOP"\n')
    lab = tmp_path / "lab" / "runs"
    (lab / "policy").mkdir(parents=True)
    (lab / "policy/ev12").symlink_to(real)
    (lab / "train.py").write_text('STOP = "STOP"\n')
    path = lab / "queue.json"
    monkeypatch.setattr(jobs, "unit_active", lambda unit, run=None: False)
    job = subprocess.Popen(["sleep", "300"], cwd=checkout, start_new_session=True)
    mine = f"python {lab}/train.py"
    try:
        queue_with(
            path,
            {"id": "linked", "status": "running", "pgid": job.pid,
             "command": f"{mine} --resume --out policy/ev12"},
            {"id": "real", "status": "running", "pgid": job.pid,
             "command": f"python {checkout}/train.py --resume --out {real}"},
            {"id": "its-job", "status": "running", "pgid": job.pid,
             "command": f"{mine} --resume --out policy/mine"},
            {"id": "start-linked", "status": "queued",
             "command": f"{mine} --out policy/ev12"},
            {"id": "start-real", "status": "queued",
             "command": f"python {checkout}/train.py --out policy/x"},
            {"id": "start-log", "status": "queued", "command": f"{mine} --out policy/x",
             "log": str(checkout / "ev12.log")},
            {"id": "start-ok", "status": "queued", "command": f"{mine} --out policy/x"},
            {"id": "w", "status": "paused", "device": "gpu:win11",
             "command": f"{mine} --out policy/w"},
            {"id": "w-run", "status": "running", "host": "win11",
             "command": f"{mine} --out policy/w"},
        )  # fmt: skip
        before = path.read_text()

        def refused(do, entry_id, queue_file=path):
            with pytest.raises(jobs.Refused) as e:
                do(queue_file, entry_id, "from a test", dry_run=True)
            return e.value.kind

        def stop(queue_file, entry_id, by, dry_run):
            return jobs.stop_entry(queue_file, entry_id, by, 5, dry_run)

        # Its STOP through the link or at the real path, or the real job's
        # group: never, not even asked how
        for entry_id in ("linked", "real", "its-job", "w-run"):
            assert refused(stop, entry_id) == "outside"
            with pytest.raises(jobs.Refused):
                jobs.stop_entry(path, entry_id, "from a test", 5, False)
        # Its command or log reaching the real files, or the win11 runner
        for entry_id in ("start-linked", "start-real", "start-log", "w"):
            assert refused(jobs.launch_entry, entry_id) == "outside"
        assert jobs.launch_entry(path, "start-ok", "from a test", dry_run=True)[
            "unit"
        ] == ("agentzero-start-ok")
        # The page hears why
        with pytest.raises(SystemExit) as exit:
            queue.main(["--file", str(path), "stop", "linked", "--json"])
        assert exit.value.code == jobs.REFUSED
        said = json.loads(capsys.readouterr().out)
        assert said["refused"] == "outside" and str(real.resolve()) in said["reason"]
        # Nothing was touched: the job runs, no STOP, the copy as it was
        assert job.poll() is None and not (real / "STOP").exists()
        assert path.read_text() == before
        # A copy in a folder that holds the checkout acts nowhere
        whole = tmp_path / "queue.json"
        whole.write_text(before)
        assert refused(jobs.launch_entry, "start-ok", whole) == "outside"
        # The checkout's own queue acts on its own runs as before
        own = checkout / "runs/queue.json"
        own.write_text(before)
        assert jobs.stop_entry(own, "real", "from a test", 5, True)["how"] == "STOP"
    finally:
        job.kill()
        job.wait()


def test_a_job_on_win11_stops_through_its_runner(tmp_path, checkout):
    path = checkout / "runs/queue.json"
    snapshot = checkout / "runs/chunks/code-abc/agentzero/policy"
    snapshot.mkdir(parents=True)
    (snapshot / "pixel_train.py").write_text('STOP = "STOP"\n')
    run = "python runs/chunks/run.py runs/chunks/code-abc agentzero.policy.pixel_train"
    saves = f"{run} --resume --out runs/policy/w"
    labels = "python runs/chunks/run.py runs/chunks/code-abc agentzero.policy.corpus"

    def running(command):
        queue_with(
            path,
            {"id": "w", "status": "running", "host": "win11", "device": "gpu:win11",
             "command": command, "host_pid": 5120},
        )  # fmt: skip
        return entries(path)["w"]

    class Remote:
        """ssh, the job's state and its cancel faked, and the runner, which
        closes the entry once the job ended (as its finish does)"""

        def __init__(self, ends_after=2, closes=True):
            self.calls, self.cancelled, self.t = [], [], 0.0
            self.ends_after, self.closes = ends_after, closes

        def ssh(self, command):
            self.calls.append(command)
            return ""

        def state(self, job_id):
            self.ends_after -= 1
            return self.ends_after > 0, (0 if self.ends_after <= 0 else None), []

        def cancel(self, job_id):
            self.cancelled.append(job_id)
            self.ends_after = 0

        def sleep(self, seconds):
            self.t += seconds
            if self.ends_after <= 0 and self.closes:
                e = entries(path)["w"]
                if e["status"] == "running":
                    out = checkout / "runs/policy/w"
                    out.mkdir(parents=True, exist_ok=True)
                    saved = datetime.now().astimezone().isoformat(timespec="seconds")
                    (out / "resume.json").write_text(
                        json.dumps({"saved_at": saved, "step": 59470})
                    )
                    jobs.edit(path, "w", status="paused", stopping=None)

        def clock(self):
            return self.t

        def stop(self, entry, wait=300, word=600):
            return jobs.stop_remote(
                path, entry, "by a test", wait, False, ssh=self.ssh,
                job_state=self.state, cancel=self.cancel, sleep=self.sleep,
                clock=self.clock, word=word,
            )  # fmt: skip

    # A runner that has said nothing for long: refused
    runner_says(path, "w", at="2026-10-29T08:00:00-07:00")
    with pytest.raises(jobs.Refused) as quiet:
        Remote().stop(running(saves))
    assert quiet.value.kind == "runner"
    runner_says(path, "w")
    fake = Remote()
    out = fake.stop(running(saves))
    assert fake.calls == [
        'type nul > "C:\\Users\\cjr\\AgentZero\\runs\\policy\\w\\STOP"'
    ]
    assert out["how"] == "STOP" and out["saved"] == "saved at step 59,470"
    assert out["step"] == 59470 and not fake.cancelled
    e = entries(path)["w"]
    assert e["status"] == "paused" and "stopping" not in e
    assert e["notes"][-1]["text"] == "paused by a test: saved at step 59,470 (STOP)"
    # A program that saves nothing is cancelled; one whose STOP does not end
    # it in time is cancelled after it
    fake = Remote()
    assert fake.stop(running(labels))["how"] == "cancelled"
    assert fake.cancelled == ["w"] and not fake.calls
    fake = Remote(ends_after=1000)
    out = fake.stop(running(saves))
    assert out["how"] == "STOP, then cancelled after 300 s without an end"
    assert fake.cancelled == ["w"]
    # No word from the runner: it stays stopping, for the runner to close
    fake = Remote(closes=False)
    with pytest.raises(jobs.Failed):
        fake.stop(running(saves))
    assert entries(path)["w"]["stopping"]
    # The runner runs another job: nothing of it runs there
    runner_says(path, "other")
    out = Remote().stop(running(saves))
    assert out["how"] == "mark" and entries(path)["w"]["status"] == "paused"


def test_start_on_win11_is_a_request_the_runner_honours_even_while_held(
    tmp_path, checkout, monkeypatch
):
    path = checkout / "runs/queue.json"
    (checkout / "runs/win11/HOLD").touch()
    queue_with(
        path,
        {"id": "other", "status": "queued", "device": "gpu", "command": "c",
         "priority": 9},
        {"id": "w", "status": "paused", "device": "gpu", "host": "win11",
         "command": "python -m x --out runs/policy/w", "started": "2026-10-29"},
        {"id": "x", "status": "paused", "device": "gpu:win11", "command": "y"},
    )  # fmt: skip
    runner_says(path, "other")
    with pytest.raises(jobs.Refused) as busy:
        jobs.launch_entry(path, "w", "from a test")
    assert busy.value.reason == "win11 runs other: one job at a time there"
    runner_says(path)
    asked = jobs.launch_entry(path, "w", "from a test")
    assert asked["done"] == "requested" and asked["hold"]
    assert win11.read_request(path)["id"] == "w"
    assert entries(path)["w"]["status"] == "paused"
    assert (
        "start asked of the win11 runner from a test"
        in (entries(path)["w"]["notes"][-1]["text"])
    )
    for entry_id, kind in (("w", "running"), ("x", "runner")):
        with pytest.raises(jobs.Refused) as again:
            jobs.launch_entry(path, entry_id, "from a test")
        assert again.value.kind == kind
    # The runner takes exactly that entry, HOLD or not, and uses the
    # request up
    runner = win11.Runner(path, None, once=False)
    monkeypatch.setattr(runner, "space_hold", lambda: None)
    taken, was = runner.take_requested()
    assert (taken["id"], was) == ("w", "paused")
    assert not win11.request_path(path).exists() and runner.take_requested() is None
    e = entries(path)
    assert e["w"]["status"] == "running" and e["w"]["host"] == "win11"
    assert e["other"]["status"] == "queued"
    # Its stale STOP goes before it starts; a storage hold then puts it back
    calls = []
    monkeypatch.setattr(win11, "push_code", lambda: "code up to date")
    monkeypatch.setattr(win11, "push", lambda paths: (0, 0))
    monkeypatch.setattr(win11, "remote", lambda command, **_: calls.append(command))
    monkeypatch.setattr(win11, "start_job", lambda job_id, command: 4242)
    job = runner.launch(taken, was)
    assert job["pid"] == 4242 and entries(path)["w"]["host_pid"] == 4242
    assert calls == [
        'del /q "C:\\Users\\cjr\\AgentZero\\runs\\policy\\w\\STOP" 2>nul & echo.'
    ]
    monkeypatch.setattr(runner, "space_hold", lambda: "storage hold: a test")
    assert runner.launch(taken, was) is None
    e = entries(path)["w"]
    assert (e["status"], e["host"]) == ("paused", "win11") and "started" not in e
    # A request it cannot take, or one while storage holds, is noted
    win11.write_request(path, {"id": "other", "at": "x", "by": "from a test"})
    jobs.edit(path, "other", status="done")
    monkeypatch.setattr(runner, "space_hold", lambda: None)
    assert runner.take_requested() is None
    assert entries(path)["other"]["notes"][-1]["text"] == (
        "start request from a test dropped: it is done"
    )
    win11.write_request(path, {"id": "w", "at": "x", "by": "from a test"})
    monkeypatch.setattr(runner, "space_hold", lambda: "storage hold: a test")
    assert runner.take_requested() is None and not win11.request_path(path).exists()


def test_the_runner_closes_a_stopped_job_as_paused(tmp_path, checkout, monkeypatch):
    path = checkout / "runs/queue.json"
    queue_with(
        path,
        {"id": "w", "status": "running", "host": "win11", "command": "c",
         "stopping": "2026-10-29T15:20:00-07:00"},
        {"id": "v", "status": "running", "host": "win11", "command": "c"},
    )  # fmt: skip
    monkeypatch.setattr(win11, "sync_job", lambda *args: None)
    monkeypatch.setattr(win11, "pull", lambda dirs: dirs)
    runner = win11.Runner(path, None, once=False)
    lines = [
        "step 59470/80000",
        "stopped on request after step 59470 (epoch 9); --resume goes on from here",
        "== exit 0 Thu 10/29/2026 15:21:30.36",
    ]
    for job_id in ("w", "v"):
        runner.job = {"id": job_id, "pid": 1, "out_dirs": [], "started": time.time()}
        runner.finish(0, lines)
    w, v = entries(path)["w"], entries(path)["v"]
    assert w["status"] == "paused" and "stopping" not in w and "ended" not in w
    assert w["result_summary"].startswith("stopped on request after step 59470")
    assert v["status"] == "done"
