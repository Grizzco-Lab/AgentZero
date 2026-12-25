"""Pause and Start: a queue entry's job stopped with its state saved, and
launched again on its own machine (``agentzero-queue stop`` and
``launch``, the Pipeline's Pause and Start buttons).

**Its machine** (:func:`machine`) is the ``host`` it ran on, where its save
is, else the one its ``device`` names (``gpu:win11``), else this host.

**Stop** (Pause) takes a running entry. A job whose program saves on a
``STOP`` file (:func:`stop_file`: one stage with one ``--out``, whose
program's source names ``STOP = "STOP"``: pixel_train and event_train since
0d842d3, in the code snapshot the command runs or in this checkout) gets
that file in its ``--out``: it writes ``resume.pt`` (and ``resume.json``,
its step and why) at its next check, every ten steps for pixel_train and a
hundred for event_train, and exits. Any other job, or one not ended within
``--wait`` (:data:`STOP_WAIT`), is cancelled: on this host its process
group gets ``SIGTERM``, then ``SIGKILL`` after :data:`KILL_AFTER`; on win11
its process tree is killed (:func:`agentzero.win11.cancel_job`). A job
without a save step, such as the IDM labelling, goes on where it left off
next time. On win11 the ``STOP`` goes over ssh, and the stop then waits for
the runner's word, which pulls the run folder back and closes the entry
(at most :data:`WORD_WAIT`). Meanwhile the entry carries ``stopping`` (when
it was asked), so the job's end closes it as ``paused`` (:func:`run_here`,
the runner's ``finish``) with no restart; then ``stop`` marks it paused if
that end did not (an older runner, step.sh) and notes how it stopped and
what it saved. A job the recording watchdog or the storage guard froze gets
its ``STOP`` and saves once it goes on.

**Launch** (Start) takes a paused or queued entry with a ``command``. It
refuses (:class:`Refused`) while the entry runs, while it waits for another
(``after``), when it ran before with a program that saves and has nothing to
resume from (its command without ``--resume``, or no ``resume.pt`` in its
``--out``), and while the storage guard holds (exit 75, as ``next``; for
win11 its ``C:`` too). The recording check is the caller's: the Pipeline
refuses while the Studio records, as its Vision run does (reading every
session's ``session.json`` on the Dropbox mount takes a minute).

- On this host it runs as a systemd user unit named after it
  (:func:`unit_name`), at the priority ev13 ran at (:data:`UNIT_PROPERTIES`),
  in the checkout with its venv first on ``PATH``. The unit runs ``launch ID
  --here`` (:func:`run_here`, what step.sh did): the command in a process
  group of its own, appended to the entry's ``log`` (else ``jobs/<id>.log``
  beside the queue), the entry marked with that group, then done (exit 0,
  the log's last line as the result), paused (``stopping``) or failed, after
  ``--restarts`` restarts a minute apart, each once storage allows. Launch
  marks the entry running under the queue's lock first, so no runner takes
  it meanwhile, and answers once the unit has started its job.
- On win11 it is a request for the runner beside its ``HOLD``
  (:func:`agentzero.win11.request_path`, ``win11/START`` beside the queue,
  naming the entry), honoured at the runner's next look even while ``HOLD``
  holds everything else: it takes exactly that entry. Refused while the
  runner is quiet (its ``gpu.json`` older than :data:`RUNNER_QUIET`), runs a
  job, or has a request already.

**A copy of the queue** (any queue file but the checkout's own
``runs/queue.json``: a test lab's, say) acts only in its own folder
(:func:`scope`, symlinks followed): its commands run there and their
relative paths start there; every path it would act on (a ``STOP`` file, a
run folder, a log, any file or folder its command names) and the working
directory of every process it would signal must lie in it; it never reaches
the win11 runner. Anything else is refused (``outside``), so a copy whose
run folders are links to the real ones shows them but never stops or starts
a real run. A folder that holds the checkout or its ``runs``, or lies in
them, is no such folder.

Each says what it did in a line (``--json``: one object; a refusal's kind
``refused`` and ``reason``, exit :data:`REFUSED`) and in a note on the entry
naming who asked (``--by``: "from the Pipeline page").
"""

import contextlib
import json
import os
import re
import shlex
import signal
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

from agentzero import queue, space, win11

HERE = queue.LOCAL_GPU.split(":", 1)[1]
"""This host's name in the queue (``gpu:linux``)."""

REFUSED = 3
"""Exit code of a refusal (75, :data:`agentzero.space.HELD_EXIT`, while the
storage guard holds)."""

STOP_FILE = "STOP"
"""The file in a run's ``--out`` on which its trainer saves and exits."""

STOP_MARK = 'STOP = "STOP"'
"""What the source of a program that stops on :data:`STOP_FILE` holds."""

RESUME_FILE = "resume.pt"
"""A run's saved state in its ``--out``, for ``--resume``."""

RESUME_INFO = "resume.json"
"""What :data:`RESUME_FILE` holds: ``saved_at``, ``step``, ``why``."""

UNIT_PREFIX = "agentzero-"
"""What a unit's name starts with (``AGENTZERO_UNIT_PREFIX`` names another)."""

UNIT_PROPERTIES = (
    "LimitNOFILE=524288",
    "Nice=19",
    "CPUSchedulingPolicy=idle",
    "IOSchedulingClass=idle",
    "OOMScoreAdjust=800",
    "MemoryMax=70%",
    "MemorySwapMax=0",
    "OOMPolicy=continue",
)
"""ev13's unit (the user's word of 10-19): other agents' work comes first
(only the cores nobody else wants, idle I/O), and the kernel kills it
first when memory runs out (its ``resume.pt`` keeps its place). A job that
grows is killed at 70 % of the machine's memory, before the desktop feels
it, and that process alone: systemd's own way (``OOMPolicy=stop``) took the
unit down with the restarts it was to make (25 December: ev13r3 lay dead for
23 minutes with three restarts left)."""

STOP_WAIT = 300.0
"""Seconds a job may take to save and exit on its ``STOP`` before it is
cancelled (``--wait``)."""

WORD_WAIT = 600.0
"""Seconds the win11 runner may take to say a job it ran ended: it notices
within a minute, then pulls the run folder back."""

KILL_AFTER = 30.0
"""Seconds from ``SIGTERM`` to ``SIGKILL`` when a job is cancelled."""

CLOSE_WAIT = 15.0
"""Seconds a stopped job's own end may take to close its entry."""

LAUNCH_WAIT = 30.0
"""Seconds a unit may take to start its job (it writes the job's group)."""

RESTART_PAUSE = 60.0
"""Seconds before a restart (``--restarts``)."""

SPACE_PAUSE = 300.0
"""Seconds between looks at the storage while it holds a restart."""

RUNNER_QUIET = 120.0
"""A win11 runner whose ``gpu.json`` is older than this many seconds is
quiet: it writes one every 10 s, except while it copies a job's data."""

POLL = 1.0
"""Seconds between looks at a job on this host."""

REMOTE_POLL = 10.0
"""Seconds between looks at a job on win11 (each one an ssh round trip)."""

ERROR = re.compile(r"Error|error|Killed|Traceback")
"""A line of a log that says why a job failed."""

MODULE = re.compile(r"^agentzero(\.\w+)+$")
"""A module of ours on a command line (``agentzero.policy.pixel_train``)."""


class Refused(Exception):
    """Not done, and why: its ``kind`` (``running``, ``not-running``,
    ``status``, ``command``, ``waits``, ``resume``, ``storage``, ``runner``,
    ``machine``, ``missing``, ``outside``) and the ``reason``, a sentence."""

    def __init__(self, kind: str, reason: str) -> None:
        super().__init__(reason)
        self.kind = kind
        self.reason = reason


class Failed(Exception):
    """Tried, and it did not work (exit 1)."""


# the queue


def find(doc: dict, entry_id: str) -> dict:
    """The entry ``entry_id`` of ``doc``, refused when there is none."""
    for entry in doc["entries"]:
        if entry.get("id") == entry_id:
            return entry
    raise Refused("missing", f"no entry {entry_id!r} in the queue")


def entry_now(path: Path, entry_id: str) -> dict | None:
    """The entry as the file has it now, None when it is gone."""
    doc = queue.load(path)
    return next((e for e in doc["entries"] if e.get("id") == entry_id), None)


def edit(path: Path, entry_id: str, note: str | None = None, **fields) -> None:
    """Set an entry's fields under the queue's lock (None removes one) and
    add ``note``; nothing when it is gone."""
    with queue.locked(path):
        doc = queue.load(path)
        entry = next((e for e in doc["entries"] if e.get("id") == entry_id), None)
        if entry is None:
            return
        for key, value in fields.items():
            if value is None:
                entry.pop(key, None)
            else:
                entry[key] = value
        if note:
            entry.setdefault("notes", []).append({"at": queue.now(), "text": note})
        queue.save(path, doc)


def close_paused(path: Path, entry_id: str, text: str) -> None:
    """Mark an entry paused, whatever its job's end said (an older runner
    or step.sh marks a stopped run done or failed), and note ``text``."""
    edit(path, entry_id, note=text, status="paused", stopping=None, ended=None)


def machine(entry: dict) -> str:
    """Where an entry runs and keeps its save: its ``host``, else the host
    its ``device`` names (``gpu:win11``), else this one."""
    host = str(entry.get("host") or "").strip()
    if host:
        return host
    device = str(entry.get("device") or "").strip()
    return device[4:] if device.startswith("gpu:") else HERE


# a copy of the queue


def inside(path: Path, tree: Path) -> bool:
    """Whether ``path``, symlinks followed, lies in ``tree`` (resolved)."""
    real = path.resolve()
    return real == tree or tree in real.parents


def scope(path: Path) -> Path | None:
    """The folder a queue file may act in (see the module docs): None for
    the checkout's own ``runs/queue.json``, which acts anywhere, else the
    file's own folder, symlinks followed; refused when that folder holds the
    checkout or its ``runs``, or lies in them."""
    checkout = queue.checkout()
    file = path.resolve()
    if file == (checkout / "runs" / "queue.json").resolve():
        return None
    tree = file.parent
    for real in (checkout.resolve(), (checkout / "runs").resolve()):
        if inside(real, tree) or inside(tree, real):
            raise Refused(
                "outside",
                f"{path} is not the checkout's own queue, and its folder {tree} "
                f"overlaps {real}: a copy of the queue acts only in a folder of its own",
            )
    return tree


def base_of(path: Path) -> Path:
    """Where a queue's commands run and their relative paths start: the
    checkout for its own queue, a copy's own folder for a copy."""
    return scope(path) or queue.checkout()


def reaches(command: str, base: Path) -> list[Path]:
    """What a command reaches: its ``--out`` folders, and every file or
    folder it names that exists (absolute, or relative to ``base``; an
    option's value too)."""
    found = out_dirs(command, base)
    for word in words_of(command):
        value = word.split("=", 1)[1] if word.startswith("--") and "=" in word else word
        if not value or value.startswith(("-", "/dev/")):
            continue
        named = Path(value) if value.startswith("/") else base / value
        with contextlib.suppress(OSError, ValueError):
            if named.exists() and named not in found:
                found.append(named)
    return found


def own_paths(entry: dict, path: Path, tree: Path | None) -> None:
    """Refuse a copy's entry whose command or log reaches outside the
    copy's folder ``tree`` (nothing for the checkout's own queue)."""
    if tree is None:
        return
    log = Path(entry.get("log") or path.parent / "jobs" / f"{entry['id']}.log")
    for reached in [*reaches(entry.get("command") or "", tree), log]:
        if not inside(reached, tree):
            real = reached.resolve()
            leads = f", which leads to {real}," if real != reached else ""
            raise Refused(
                "outside",
                f"{entry['id']} reaches {reached}{leads} outside {tree}: "
                "a copy of the queue acts only in its own folder",
            )


def group_cwds(pgid: int, proc: Path = Path("/proc")) -> dict[int, str]:
    """The working directory of each live process of group ``pgid`` (empty
    where it cannot be read)."""
    found = {}
    for entry in proc.iterdir():
        if not entry.name.isdigit():
            continue
        try:
            stat = (entry / "stat").read_text()
        except OSError:
            continue
        # pid (comm) state ppid pgrp ...: comm may hold spaces and parens
        fields = stat.rpartition(")")[2].split()
        if len(fields) > 2 and fields[2] == str(pgid) and fields[0] not in ("Z", "X"):
            try:
                found[int(entry.name)] = os.readlink(entry / "cwd")
            except OSError:
                found[int(entry.name)] = ""
    return found


def own_group(pgid: int | None, tree: Path | None, proc: Path) -> None:
    """Refuse to signal a group with a process that works outside a copy's
    folder ``tree`` (nothing for the checkout's own queue)."""
    if tree is None or not pgid:
        return
    for pid, cwd in group_cwds(pgid, proc).items():
        if not cwd or not inside(Path(cwd), tree):
            raise Refused(
                "outside",
                f"its process {pid} works in {cwd or 'a folder it cannot read'}, "
                f"outside {tree}: a copy of the queue signals only its own jobs",
            )


# what a command runs


def words_of(command: str) -> list[str]:
    """A command line's words, none when it does not split."""
    try:
        return shlex.split(command)
    except ValueError:
        return []


def out_dirs(command: str, base: Path) -> list[Path]:
    """A command's ``--out`` folders, absolute (relative to ``base``)."""
    words = words_of(command)
    return [base / words[i + 1] for i, w in enumerate(words[:-1]) if w == "--out"]


def program_source(words: list[str], base: Path) -> Path | None:
    """The source of the program a command's ``words`` run: a module of
    ours (in the code snapshot named before it, as ``run.py CODE MODULE``
    has it, else this checkout's ``src``), else its one ``.py`` script."""
    for i, word in enumerate(words):
        if MODULE.match(word):
            rel = Path(*word.split(".")).with_suffix(".py")
            for code in reversed(words[:i]):
                if (base / code / "agentzero").is_dir():
                    return base / code / rel
            return base / "src" / rel
    scripts = [base / word for word in words if word.endswith(".py")]
    return scripts[0] if len(scripts) == 1 else None


def stop_file(command: str, base: Path) -> Path | None:
    """Where a ``STOP`` file stops ``command`` with its state saved: its
    ``--out``, when it runs one stage with one ``--out`` whose program's
    source holds :data:`STOP_MARK`; None when it cannot be (it is cancelled
    instead)."""
    words = words_of(command)
    stages = any(w in ("&&", "||", ";", "|") or w.endswith(("&&", ";")) for w in words)
    outs = out_dirs(command, base)
    source = program_source(words, base)
    if stages or len(outs) != 1 or source is None:
        return None
    try:
        saves = STOP_MARK in source.read_text()
    except OSError:
        return None
    return outs[0] / STOP_FILE if saves else None


def resume_info(out: Path | None) -> dict | None:
    """A run folder's ``resume.json``, None without one."""
    try:
        info = json.loads((out / RESUME_INFO).read_text()) if out else None
    except OSError, ValueError:
        return None
    return info if isinstance(info, dict) else None


def nothing_to_resume(entry: dict, base: Path) -> str | None:
    """Why launching an entry would start a run that saves its state over:
    it ran before, and its command has no ``--resume`` or its ``--out`` no
    ``resume.pt``; None when it would not."""
    command = entry.get("command") or ""
    stop = stop_file(command, base)
    if stop is None or not entry.get("started"):
        return None
    if "--resume" not in words_of(command):
        return f"its command has no --resume, so {stop.parent} would start over"
    if not (stop.parent / RESUME_FILE).is_file():
        return f"no {RESUME_FILE} in {stop.parent}"
    return None


def saved(out: Path | None, since: str) -> tuple[str, int | None]:
    """What a run folder's ``resume.json`` says was saved, in words: at
    which step, when written since ``since`` (RFC 3339), else its last save;
    and that step when it is since; empty and None without one."""
    info = resume_info(out)
    if not info or not isinstance(info.get("step"), int):
        return "", None
    try:
        fresh = datetime.fromisoformat(info["saved_at"]) >= datetime.fromisoformat(
            since
        )
    except KeyError, TypeError, ValueError:
        fresh = False
    if fresh:
        return f"saved at step {info['step']:,}", info["step"]
    when = str(info.get("saved_at"))[5:16]
    return f"its last save is step {info['step']:,} of {when}", None


# the win11 runner


def runner_file(path: Path) -> dict:
    """What the win11 runner wrote last, ``win11/gpu.json`` beside the
    queue; {} without one."""
    try:
        doc = json.loads((path.parent / win11.NAME / "gpu.json").read_text())
    except OSError, ValueError:
        return {}
    return doc if isinstance(doc, dict) else {}


def runner_quiet(doc: dict) -> str | None:
    """Why the runner of ``doc`` (:func:`runner_file`) cannot be counted on
    now: it wrote nothing within :data:`RUNNER_QUIET`; None when it did."""
    try:
        age = time.time() - datetime.fromisoformat(doc["at"]).timestamp()
    except KeyError, TypeError, ValueError:
        age = None
    if age is not None and age <= RUNNER_QUIET:
        return None
    said = f"since {str(doc['at'])[5:16]}" if doc.get("at") else "yet"
    return f"the win11 runner has said nothing {said} (win11/gpu.json)"


def runner_job(doc: dict) -> str | None:
    """The entry the runner of ``doc`` runs, None when it is idle."""
    job = doc.get("job")
    return job.get("id") if isinstance(job, dict) else None


# this host


def unit_name(entry_id: str) -> str:
    """The systemd user unit an entry runs in here: ``agentzero-<id>``
    (``AGENTZERO_UNIT_PREFIX`` names another prefix), each character a unit
    name cannot hold as ``-``."""
    prefix = os.environ.get("AGENTZERO_UNIT_PREFIX", UNIT_PREFIX)
    return prefix + re.sub(r"[^A-Za-z0-9_.-]", "-", entry_id)


def unit_active(unit: str, run=subprocess.run) -> bool:
    """Whether the user unit ``unit`` runs."""
    result = run(
        ["systemctl", "--user", "is-active", "--quiet", unit],
        capture_output=True,
        check=False,
    )
    return result.returncode == 0


def unit_environment() -> dict[str, str]:
    """What a unit's job takes of this environment: ``PATH`` with the
    checkout's venv first (a copy of the queue's commands too), and the
    variables that point this helper elsewhere (another source, unit
    prefix, VM or storage host)."""
    venv = queue.checkout() / ".venv"
    env = {
        "PATH": f"{venv / 'bin'}{os.pathsep}{os.environ.get('PATH', '/usr/bin')}",
        "VIRTUAL_ENV": str(venv),
    }
    for key in (
        "PYTHONPATH",
        "AGENTZERO_UNIT_PREFIX",
        "AGENTZERO_WIN11_HOST",
        "AGENTZERO_SPACE_HOST",
        "AGENTZERO_SPACE_POOL",
    ):
        if os.environ.get(key):
            env[key] = os.environ[key]
    return env


def group_of(entry: dict) -> int | None:
    """An entry's process group: its ``pgid``, else its ``pid``'s."""
    pgid = entry.get("pgid")
    if isinstance(pgid, int) and pgid > 1:
        return pgid
    pid = entry.get("pid")
    if isinstance(pid, int) and pid > 1:
        with contextlib.suppress(OSError):
            return os.getpgid(pid)
    return None


def alive(pgid: int | None, proc: Path = Path("/proc")) -> list[str]:
    """The states of group ``pgid``'s processes that have not ended (a
    zombie waits only for its parent to read its exit)."""
    states = space.group_states(pgid, proc) if pgid else []
    return [state for state in states if state not in ("Z", "X")]


def wait_gone(pgid: int, seconds: float, sleep, clock, proc: Path) -> bool:
    """Wait at most ``seconds`` for group ``pgid`` to have no process left;
    whether it has none."""
    deadline = clock() + seconds
    while alive(pgid, proc):
        if clock() >= deadline:
            return False
        sleep(POLL)
    return True


def cancel_group(pgid: int, sleep, clock, proc: Path, kill=os.killpg) -> None:
    """``SIGTERM`` to group ``pgid``, ``SIGKILL`` after :data:`KILL_AFTER`."""
    with contextlib.suppress(ProcessLookupError):
        kill(pgid, signal.SIGTERM)
    if not wait_gone(pgid, KILL_AFTER, sleep, clock, proc):
        with contextlib.suppress(ProcessLookupError):
            kill(pgid, signal.SIGKILL)
        wait_gone(pgid, 10, sleep, clock, proc)


# stop


def stop_entry(path: Path, entry_id: str, by: str, wait=STOP_WAIT, dry_run=False):
    """Pause a running entry (see the module docs): what was done, or with
    ``dry_run`` what would be."""
    entry = find(queue.load(path), entry_id)
    if queue.status(entry) != "running":
        raise Refused(
            "not-running", f"{entry_id} is {queue.status(entry)}, not running"
        )
    tree = scope(path)
    where = machine(entry)
    if where == win11.NAME:
        not_remote(tree)
        return stop_remote(path, entry, by, wait, dry_run)
    if where == HERE:
        return stop_here(path, entry, by, wait, dry_run)
    raise Refused(
        "machine", f"{entry_id} runs on {where}, which no runner here reaches"
    )


def not_remote(tree: Path | None) -> None:
    """Refuse the win11 runner to a copy of the queue (its ``tree``)."""
    if tree is not None:
        raise Refused(
            "outside",
            "only the checkout's own queue reaches the win11 runner, "
            f"not a copy in {tree}",
        )


def plan_text(plan: dict) -> str:
    """A stop's plan in a sentence."""
    entry_id, how = plan["id"], plan["how"]
    if how == "mark":
        return f"nothing of {entry_id} runs: it is marked paused"
    where = " on win11" if plan["machine"] == win11.NAME else ""
    if how == "STOP":
        frozen = (
            "; it is frozen now, and saves once it goes on"
            if plan.get("frozen")
            else ""
        )
        return (
            f"{entry_id} saves its state{where} at its next check ({plan['stop_file']}), "
            f"then stops{frozen}"
        )
    return f"{entry_id} saves no state{where}: it is cancelled"


def stop_here(
    path: Path,
    entry: dict,
    by: str,
    wait: float,
    dry_run: bool,
    sleep=time.sleep,
    clock=time.monotonic,
    proc: Path = Path("/proc"),
    kill=os.killpg,
    run=subprocess.run,
) -> dict:
    """Stop a job of this host: its ``STOP``, else (or after ``wait``) its
    process group cancelled; then the entry paused, with a note. A copy of
    the queue touches only its own STOP files and jobs (:func:`scope`)."""
    entry_id = entry["id"]
    tree = scope(path)
    base = tree or queue.checkout()
    stop = stop_file(entry.get("command") or "", base)
    if stop and tree and not inside(stop, tree):
        raise Refused(
            "outside",
            f"its STOP file would be {stop.resolve()}, outside {tree}: "
            "a copy of the queue acts only in its own folder",
        )
    pgid = group_of(entry)
    if pgid is None and unit_active(unit_name(entry_id), run):
        # A unit started a moment ago writes its job's group soon
        deadline = clock() + LAUNCH_WAIT
        while pgid is None and clock() < deadline:
            sleep(POLL)
            pgid = group_of(entry_now(path, entry_id) or {})
    states = alive(pgid, proc)
    if states:
        own_group(pgid, tree, proc)
    frozen = bool(states) and all(s == "T" for s in states)
    plan = {
        "id": entry_id,
        "machine": HERE,
        "how": ("STOP" if stop else "cancel") if states else "mark",
        "stop_file": str(stop) if stop else None,
        "pgid": pgid,
        "frozen": frozen,
    }
    if dry_run:
        return plan | {"dry_run": True, "text": plan_text(plan)}
    asked = queue.now()
    if not states:
        gone = f" (its group {pgid} is gone)" if pgid else ""
        text = f"paused {by}: nothing of it ran here{gone}"
        close_paused(path, entry_id, text)
        return plan | {"done": "paused", "text": text}
    edit(path, entry_id, stopping=asked)
    if stop:
        stop.parent.mkdir(parents=True, exist_ok=True)
        stop.touch()
        if frozen:
            text = (
                f"pause asked {by}: STOP written; its job is frozen (the recording "
                "watchdog or the storage guard) and saves and stops once it goes on"
            )
            edit(path, entry_id, note=text)
            return plan | {"done": "stopping", "text": text}
        how = "STOP"
        if not wait_gone(pgid, wait, sleep, clock, proc):
            how = f"STOP, then cancelled after {wait:.0f} s without an end"
            cancel_group(pgid, sleep, clock, proc, kill)
            stop.unlink(missing_ok=True)
    else:
        how = "cancelled (it saves no state; a job such as the IDM labelling goes on where it left off)"
        cancel_group(pgid, sleep, clock, proc, kill)
    # Its own end closes it (run_here); an older wrapper says done or failed
    deadline = clock() + CLOSE_WAIT
    while (now := entry_now(path, entry_id)) and queue.status(now) == "running":
        if clock() >= deadline:
            break
        sleep(POLL)
    said, step = saved(stop.parent if stop else None, asked)
    text = f"paused {by}: {said} ({how})" if said else f"paused {by}: {how}"
    close_paused(path, entry_id, text)
    return plan | {
        "done": "paused",
        "how": how,
        "saved": said,
        "step": step,
        "text": text,
    }


def stop_remote(
    path: Path,
    entry: dict,
    by: str,
    wait: float,
    dry_run: bool,
    ssh=None,
    job_state=None,
    cancel=None,
    sleep=time.sleep,
    clock=time.monotonic,
    word: float = WORD_WAIT,
) -> dict:
    """Stop a job of the win11 runner, as stop-win11.sh did: its ``STOP``
    over ssh, else (or after ``wait``) its process tree killed; then the
    runner's word that it ended, within ``word`` seconds, and the entry
    paused, with a note."""
    ssh = ssh or win11.remote
    job_state = job_state or win11.job_state
    cancel = cancel or win11.cancel_job
    entry_id = entry["id"]
    not_remote(scope(path))
    base = queue.checkout()
    doc = runner_file(path)
    if quiet := runner_quiet(doc):
        raise Refused("runner", f"{quiet}: start it, then pause {entry_id} again")
    job = runner_job(doc)
    stop = stop_file(entry.get("command") or "", base)
    plan = {
        "id": entry_id,
        "machine": win11.NAME,
        "how": ("STOP" if stop else "cancel") if job == entry_id else "mark",
        "stop_file": str(stop) if stop else None,
        "job": job,
    }
    if dry_run:
        return plan | {"dry_run": True, "text": plan_text(plan)}
    if job != entry_id:
        text = f"paused {by}: the win11 runner runs {job or 'nothing'}, nothing of it"
        close_paused(path, entry_id, text)
        return plan | {"done": "paused", "text": text}
    asked = queue.now()
    edit(path, entry_id, stopping=asked)
    how, ended, trouble = "cancelled", False, ""
    if stop:
        try:
            ssh(f'type nul > "{win11.vm_path(stop)}"')
            how = "STOP"
        except (win11.RemoteError, subprocess.SubprocessError, ValueError) as e:
            trouble = f"; its STOP could not be written ({str(e)[:160]})"
    if how == "STOP":
        deadline = clock() + wait
        while not ended and clock() < deadline:
            sleep(REMOTE_POLL)
            with contextlib.suppress(win11.RemoteError, subprocess.SubprocessError):
                alive, code, _ = job_state(entry_id)
                ended = code is not None or not alive
    if not ended:
        try:
            cancel(entry_id)
        except (SystemExit, win11.RemoteError, subprocess.SubprocessError) as e:
            trouble += f"; cancelling failed ({str(e)[:160]})"
        if how == "STOP":
            how = f"STOP, then cancelled after {wait:.0f} s without an end"
    # The runner's word: it pulls the run folder back and closes the entry
    deadline = clock() + word
    while (now := entry_now(path, entry_id)) and queue.status(now) == "running":
        if clock() >= deadline:
            raise Failed(
                f"{how}{trouble}, but the win11 runner has not closed {entry_id} within "
                f"{word:.0f} s; it closes it as paused once it notices its end"
            )
        sleep(REMOTE_POLL)
    said, step = saved(stop.parent if stop else None, asked)
    text = f"paused {by}: " + (f"{said} ({how})" if said else how) + trouble
    close_paused(path, entry_id, text)
    return plan | {
        "done": "paused",
        "how": how,
        "saved": said,
        "step": step,
        "text": text,
    }


# launch


def launch_entry(
    path: Path, entry_id: str, by: str, restarts: int = 0, dry_run: bool = False
) -> dict:
    """Start a paused or queued entry on its machine (see the module docs):
    what was done, or with ``dry_run`` what would be."""
    doc = queue.load(path)
    entry = find(doc, entry_id)
    tree = scope(path)
    base = tree or queue.checkout()
    status = queue.status(entry)
    if status == "running":
        where = f" on {entry['host']}" if entry.get("host") else ""
        raise Refused("running", f"{entry_id} runs{where} since {entry.get('started')}")
    if status not in queue.WAITING:
        raise Refused(
            "status",
            f"{entry_id} is {status}; `agentzero-queue pause {entry_id}` makes it wait first",
        )
    if not (entry.get("command") or "").strip():
        raise Refused(
            "command", f"{entry_id} has no command: its owner's job files run it"
        )
    where = machine(entry)
    if where == win11.NAME:
        not_remote(tree)
    own_paths(entry, path, tree)
    if held := queue.waits_for(doc, entry):
        raise Refused("waits", f"{entry_id} waits for {', '.join(held)}")
    if why := nothing_to_resume(entry, base):
        raise Refused("resume", f"nothing to resume {entry_id} from: {why}")
    if where not in (HERE, win11.NAME):
        raise Refused(
            "machine", f"{entry_id} runs on {where}, which no runner here reaches"
        )
    found = space.check(path)
    if found.held:
        raise Refused("storage", found.reason())
    warning = found.reason() if found.unknown else None
    if where == win11.NAME:
        runner = runner_file(path)
        if why := space.vm_disk_reason(runner.get("disk"), found.config):
            raise Refused("storage", why)
        return launch_remote(path, entry, by, dry_run, runner) | {"warning": warning}
    return launch_here(path, entry, by, restarts, dry_run) | {"warning": warning}


def launch_here(
    path: Path,
    entry: dict,
    by: str,
    restarts: int,
    dry_run: bool,
    run=subprocess.run,
    sleep=time.sleep,
    clock=time.monotonic,
) -> dict:
    """Start an entry on this host as its user unit, never a second copy."""
    entry_id = entry["id"]
    unit = unit_name(entry_id)
    if unit_active(unit, run):
        raise Refused("running", f"its unit {unit} runs")
    pgid = group_of(entry)
    if alive(pgid):
        raise Refused("running", f"its process group {pgid} still runs")
    tree = scope(path)
    own_paths(entry, path, tree)
    base = tree or queue.checkout()
    stop = stop_file(entry["command"], base)
    resume = resume_info(stop.parent) if stop and entry.get("started") else None
    plan = {
        "id": entry_id,
        "machine": HERE,
        "unit": unit,
        "resume": resume.get("step") if resume else None,
    }
    from_save = f", on from its save at step {resume['step']:,}" if resume else ""
    if dry_run:
        return plan | {
            "dry_run": True,
            "text": f"{entry_id} would start as the user unit {unit}{from_save}",
        }
    # Taken under the lock first: no runner takes it meanwhile
    with queue.locked(path):
        doc = queue.load(path)
        taken = find(doc, entry_id)
        if queue.status(taken) not in queue.WAITING:
            raise Refused("running", f"{entry_id} is {queue.status(taken)} now")
        before = json.loads(json.dumps(taken))
        queue.take(taken)
        for field in ("pgid", "pid", "result_summary", "stopping"):
            taken.pop(field, None)
        queue.save(path, doc)
    command = [
        "systemd-run",
        "--user",
        f"--unit={unit}",
        "--collect",
        "--quiet",
        *(f"--property={p}" for p in UNIT_PROPERTIES),
        f"--working-directory={base}",
        *(f"--setenv={k}={v}" for k, v in unit_environment().items()),
        sys.executable,
        "-m",
        "agentzero.queue",
        "--file",
        str(path.resolve()),
        "launch",
        entry_id,
        "--here",
        "--restarts",
        str(restarts),
        "--by",
        by,
    ]
    result = run(command, capture_output=True, text=True, check=False)
    if result.returncode:
        said = (result.stderr or result.stdout or "").strip().splitlines()
        said = said[-1] if said else f"exit {result.returncode}"
        restore(path, entry_id, before, f"could not start {by}: {said}")
        if "already" in said:
            raise Refused("running", f"its unit {unit} runs ({said})")
        raise Failed(f"systemd-run: {said}")
    # The unit's own process writes its job's group as it starts it
    deadline = clock() + LAUNCH_WAIT
    while not group_of(entry_now(path, entry_id) or {}):
        if not unit_active(unit, run) or clock() >= deadline:
            if group_of(entry_now(path, entry_id) or {}):
                break
            said = journal(unit, run)
            restore(path, entry_id, before, f"could not start {by}: {said}")
            raise Failed(f"the unit {unit} did not start its job: {said}")
        sleep(POLL)
    text = f"started {by} as the user unit {unit}{from_save}"
    edit(path, entry_id, note=text)
    started = entry_now(path, entry_id) or {}
    return plan | {"done": "running", "pgid": started.get("pgid"), "text": text}


def restore(path: Path, entry_id: str, before: dict, text: str) -> None:
    """Put an entry back as it was before a launch that failed, and note
    ``text``."""
    with queue.locked(path):
        doc = queue.load(path)
        for i, entry in enumerate(doc["entries"]):
            if entry.get("id") == entry_id:
                notes = entry.get("notes") or []
                doc["entries"][i] = before | {
                    "notes": notes + [{"at": queue.now(), "text": text}]
                }
                queue.save(path, doc)
                return


def journal(unit: str, run=subprocess.run) -> str:
    """The last lines a unit wrote, in one line."""
    result = run(
        ["journalctl", "--user", "-u", unit, "-n", "5", "--no-pager", "-o", "cat"],
        capture_output=True,
        text=True,
        check=False,
    )
    lines = [line.strip() for line in result.stdout.splitlines() if line.strip()]
    return " | ".join(lines)[-300:] or "it wrote nothing"


def launch_remote(path: Path, entry: dict, by: str, dry_run: bool, doc: dict) -> dict:
    """Ask the win11 runner to take exactly this entry at its next look,
    held or not (``doc``: its :func:`runner_file`)."""
    entry_id = entry["id"]
    not_remote(scope(path))
    if quiet := runner_quiet(doc):
        raise Refused("runner", quiet)
    job = runner_job(doc)
    if job == entry_id:
        raise Refused("running", f"{entry_id} runs on win11")
    if job:
        raise Refused("runner", f"win11 runs {job}: one job at a time there")
    if not queue.fits(entry.get("device"), f"gpu:{win11.NAME}"):
        raise Refused(
            "machine", f"{entry_id}'s device {entry.get('device')} is not win11's"
        )
    asked = win11.read_request(path)
    if asked and asked.get("id") == entry_id:
        raise Refused(
            "running",
            f"{entry_id} was asked of the win11 runner at {str(asked.get('at'))[11:16]} already",
        )
    if asked:
        raise Refused(
            "runner", f"the win11 runner has a start request for {asked.get('id')}"
        )
    runner = doc.get("runner") if isinstance(doc.get("runner"), dict) else {}
    plan = {"id": entry_id, "machine": win11.NAME, "hold": bool(runner.get("hold"))}
    held = ", its HOLD left for the rest" if plan["hold"] else ""
    if dry_run:
        return plan | {
            "dry_run": True,
            "text": f"the win11 runner would take {entry_id} at its next look{held}",
        }
    win11.write_request(path, {"id": entry_id, "at": queue.now(), "by": by})
    text = (
        f"start asked of the win11 runner {by}: it takes it at its next look, "
        f"within a minute{held}"
    )
    edit(path, entry_id, note=text)
    return plan | {"done": "requested", "text": text}


# the unit's own process


def log_lines(log: Path, offset: int) -> list[str]:
    """The lines a job wrote to ``log`` after ``offset`` (at most its last
    64 KB), without the empty ones."""
    try:
        with log.open("rb") as f:
            size = f.seek(0, os.SEEK_END)
            f.seek(max(offset, size - 65536))
            text = f.read().decode(errors="replace")
    except OSError:
        return []
    lines = text.replace("\r", "\n").splitlines()
    return [line.strip() for line in lines if line.strip()]


def run_here(
    path: Path, entry_id: str, restarts: int = 0, by: str = "", sleep=time.sleep
) -> int:
    """``launch ID --here``, what an entry's unit runs (step.sh's loop): its
    command in a process group of its own, its group in the entry, and its
    end in the entry (:func:`end_of_run`); restarted ``restarts`` times
    after a failure, a minute later and once storage allows. Its exit
    code. A copy of the queue's command runs in the copy's own folder."""
    base = base_of(path)
    entry = entry_now(path, entry_id)
    if entry is None or not (entry.get("command") or "").strip():
        print(f"{entry_id}: no such entry with a command in {path}", file=sys.stderr)
        return 1
    command = entry["command"]
    log = Path(entry.get("log") or path.parent / "jobs" / f"{entry_id}.log")
    log.parent.mkdir(parents=True, exist_ok=True)
    env = os.environ | unit_environment()
    job: list[subprocess.Popen] = []
    terminated: list[int] = []

    def on_term(signum, _frame) -> None:
        # systemd stopping the unit: the job ends, and its entry says so
        terminated.append(signum)
        for child in job:
            with contextlib.suppress(OSError):
                os.killpg(child.pid, signal.SIGTERM)

    # The unit's process is its own main thread (a test's may not be)
    with contextlib.suppress(ValueError):
        signal.signal(signal.SIGTERM, on_term)
    for attempt in range(restarts + 1):
        while attempt and space.check(path).held and not terminated:
            now = entry_now(path, entry_id)
            if now is None or now.get("stopping"):
                break
            print(
                f"{queue.now()} {entry_id}: the restart waits for storage", flush=True
            )
            sleep(SPACE_PAUSE)
        now = entry_now(path, entry_id)
        if now is None:
            return 0
        if now.get("stopping") or terminated:
            # Paused before it started
            edit(path, entry_id, status="paused", stopping=None)
            return 0
        for out in out_dirs(command, base):
            (out / STOP_FILE).unlink(missing_ok=True)
        offset = log.stat().st_size if log.exists() else 0
        with log.open("ab") as out:
            child = subprocess.Popen(
                ["bash", "-c", command],
                cwd=base,
                env=env,
                stdin=subprocess.DEVNULL,
                stdout=out,
                stderr=subprocess.STDOUT,
                start_new_session=True,
            )
        job[:] = [child]
        edit(path, entry_id, pgid=child.pid, pid=None, log=str(log))
        print(
            f"{queue.now()} {entry_id}: runs as process group {child.pid}", flush=True
        )
        code = child.wait()
        job.clear()
        verdict = end_of_run(
            path, entry_id, code, log_lines(log, offset), attempt, restarts, terminated
        )
        print(f"{queue.now()} {entry_id}: exit {code}, {verdict}", flush=True)
        if verdict != "again":
            return 0 if verdict in ("done", "paused", "gone") else (code or 1)
        sleep(RESTART_PAUSE)
    return 1


def end_of_run(
    path: Path,
    entry_id: str,
    code: int,
    lines: list[str],
    attempt: int,
    restarts: int,
    terminated: list[int],
) -> str:
    """Close an entry at its job's end, under the queue's lock: ``paused``
    when a stop asked for it, ``done`` on exit 0 (the log's last line as the
    result), ``again`` for a restart (noted), else ``failed``; or ``gone``."""
    last = lines[-1][:280] if lines else ""
    why = next((line for line in reversed(lines) if ERROR.search(line)), last)[:200]
    with queue.locked(path):
        doc = queue.load(path)
        entry = next((e for e in doc["entries"] if e.get("id") == entry_id), None)
        if entry is None:
            return "gone"
        # A stop asked for its end (and may have closed it already)
        if entry.get("stopping") or queue.status(entry) == "paused":
            verdict = "paused"
            entry["status"] = "paused"
            entry.pop("stopping", None)
            if last:
                entry["result_summary"] = last
        elif code == 0:
            verdict = "done"
            entry |= {"status": "done", "ended": queue.now(), "result_summary": last}
        elif attempt < restarts and not terminated:
            verdict = "again"
            entry.setdefault("notes", []).append(
                {
                    "at": queue.now(),
                    "text": f"restart {attempt + 1} of {restarts} after exit {code}: {why}",
                }
            )
        else:
            verdict = "failed"
            after = f" after {attempt} restarts" if attempt else ""
            stopped = " (its unit was stopped)" if terminated else ""
            entry |= {
                "status": "failed",
                "ended": queue.now(),
                "result_summary": f"exit {code}{after}{stopped}: {why}",
                "next_step": f"see {entry.get('log')}",
            }
        queue.save(path, doc)
    return verdict


# the command line


def command(args, path: Path) -> int:
    """``stop`` and ``launch``: what was done, or why not, in a line (with
    ``--json`` one object: on stdout, a refusal's too); the exit code."""
    try:
        if args.command == "stop":
            out = stop_entry(path, args.id, args.by, args.wait, args.dry_run)
        elif args.here:
            return run_here(path, args.id, args.restarts, args.by)
        else:
            out = launch_entry(path, args.id, args.by, args.restarts, args.dry_run)
    except Refused as e:
        out = {"id": args.id, "refused": e.kind, "reason": e.reason}
        say(out, f"refused: {e.reason}", args.json)
        return space.HELD_EXIT if e.kind == "storage" else REFUSED
    except Failed as e:
        say({"id": args.id, "error": str(e)}, f"failed: {e}", args.json)
        return 1
    say(out, out["text"], args.json, sys.stdout)
    return 0


def say(out: dict, text: str, as_json: bool, stream=sys.stderr) -> None:
    """``out`` as one JSON line on stdout, or ``text`` on ``stream``."""
    if as_json:
        print(json.dumps(out, ensure_ascii=False), flush=True)
    else:
        print(text, file=stream, flush=True)
