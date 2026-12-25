"""The experiment queue: what runs on the GPUs, what waits and why, and
what came out.

The schedule lives in one JSON file, never in code: ``runs/queue.json`` in
the main checkout (every worktree's ``runs`` is that same folder; the
``AGENTZERO_QUEUE`` environment variable or ``--file`` names another). The
procon-rs studio shows it live in its **Pipeline** app: the GPU and the
machine, each running entry's processes and progress (read from its run
folder or its log), the waiting entries in the order they will run, and
the results. The user reorders the waiting entries there by dragging them,
which writes their ``priority``; so the queue's order is the user's, and
agents follow it.

The file::

    {
      "version": 1,
      "updated": "2026-09-29T13:20:00-07:00",
      "entries": [
        {
          "id": "d-f8-no",
          "title": "D · rotary 8 s, scene off, seed 0: stage 3 on your jobs",
          "why": "Does the scene help once all of Azu trains the policy?",
          "status": "queued",
          "priority": 3,
          "after": ["d-f8-no-azu"],
          "group": "D",
          "owner": "day agent",
          "device": "gpu",
          "host": "win11",
          "command": "python -m agentzero.policy.tokens ... --out runs/policy/f8-no",
          "pgid": 884470,
          "host_pid": 5120,
          "match": "--out /home/cjr/Developing/AgentZero/runs/policy/f8-no",
          "run_dir": "/home/cjr/Developing/AgentZero/runs/policy/f8-no",
          "log": "/home/cjr/.cache/claude-scratch/day-agent/logs/f8-no.log",
          "queued": "2026-09-29T10:48:00-07:00",
          "started": null, "ended": null, "eta": null,
          "result_summary": "one line: what came out",
          "next_step": "what to do about it",
          "notes": [{"at": "2026-09-29T13:05:00-07:00", "text": "..."}]
        }
      ]
    }

- ``id`` (unique, short), ``title`` (what runs) and ``why`` (the question
  it answers: the Pipeline shows it with the entry) are what a reader needs
  first.
- ``status``: ``queued``, ``running``, ``done``, ``failed`` or ``paused``
  (waiting, but skipped by ``next``).
- ``priority``: the waiting entries run highest first, ties in file order;
  none counts as 0. Reordering (the Pipeline, or ``move``) numbers them
  from their count down to 1.
- ``after``: the ids of the entries this one waits for (``next`` skips it
  until every one of them is ``done``; a failed one holds it back, an id
  no longer in the queue does not).
- ``group`` ties the steps of one experiment together (``D``); ``owner``
  says who runs it (an agent).
- ``device`` is where it can run: ``cpu``, ``gpu:linux`` (the RTX 4070
  SUPER of the Linux host, where this helper runs), ``gpu:win11`` (the RTX
  4080 SUPER of the win11 VM, see :mod:`agentzero.win11`) or ``gpu``
  (either GPU). A runner asks ``next --device gpu:win11`` (or
  ``gpu:linux``; plain ``gpu`` means the Linux one) and gets the first
  queued entry that fits: its own GPU's or either's. What needs the Linux
  host (video decoding of Dropbox files, the studio, SAM2) is
  ``gpu:linux``; token training on the cached tokens and scene packs runs
  on either.
- ``command``: the command line that runs the entry, in the checkout with
  its venv on PATH (``python -m agentzero.policy.tokens ...``); steps
  joined by ``&&``; paths relative to the checkout or Linux absolute ones
  (the VM's ``C:\\home\\cjr`` junctions resolve them). Only entries with a
  command can run on another host: an entry without one is run by its
  owner's own job files on the Linux host, so ``next --device gpu:win11``
  skips it.
- ``host`` names the machine an entry runs on (``win11``; none is the
  Linux host), ``host_pid`` its process there (the studio looks up ``pid``
  and ``pgid`` here, so a remote pid never goes in those).
- ``pgid`` (a job started with ``setsid``), ``pid`` (a process and its
  children) or ``match`` (a piece of its command line, for a job whose pid
  is not known when it is queued, such as ``--out <run_dir>``) let the
  studio find its processes: their CPU, memory and GPU memory, and when it
  runs although the file still says ``queued``.
- ``run_dir``: a run folder with ``metrics.jsonl`` (rows with ``step`` and
  ``split``: ``train`` rows with ``loss_total``, ``lr`` and
  ``s_per_step``, ``val*`` rows with their scores) and ``args.json``
  (``steps``): the progress, the ETA and the loss curves come from there.
  Without one, the last ``N/M`` in the ``log`` is the progress.
- Times are RFC 3339 with the offset; ``eta`` is the owner's guess, for
  entries whose run folder cannot tell.
- ``result_summary`` (one line: what came out, with its numbers) and
  ``next_step`` close a done or failed entry; ``notes`` hold remarks on
  the way.

Relative paths start at the file's folder; this helper writes absolute
ones. Every write holds ``queue.json.lock`` (an exclusive ``flock``, the
lock the studio takes too) and replaces the file atomically, fields in the
order above, and keeps the fields it does not know.

For agents: queue what you plan before it runs (``add``, with its
question); take the next entry with ``next`` instead of an order of your
own; mark it ``start`` with its process group as it starts (``start``
refuses an entry that is already running, so two runners never take one
entry; ``next --take`` picks and starts in one step, under the lock), then
``done`` or ``fail`` with a one-line result and the next step.

``stop`` and ``launch`` are the Pipeline's Pause and Start
(:mod:`agentzero.jobs`): ``stop`` saves a running entry's state and stops
it (its trainer's ``STOP`` file, else cancelled), here or through the win11
runner, and leaves it ``paused``; ``launch`` starts a paused or queued entry
on its own machine, from its save: here as a systemd user unit at a low
priority, on win11 as a request its runner honours even while held. Both
refuse with a reason (exit 3; 75 while the storage guard holds), and note
what they did and who asked (``--by``).

Usage::

    agentzero-queue list [--all]
    agentzero-queue next [--owner NAME] [--device DEV] [--json]
        [--take [--host NAME]]
    agentzero-queue add ID --title T --why W [--group G] [--owner O]
        [--device DEV] [--after ID[,ID]] [--command LINE] [--run-dir D]
        [--log L] [--match TEXT] [--eta TIME] [--first | --priority N]
    agentzero-queue start ID [--pgid N | --pid N] [--host NAME --host-pid N]
        [--run-dir D] [--log L] [--eta TIME]
    agentzero-queue done ID --result TEXT [--next TEXT]
    agentzero-queue fail ID --result TEXT [--next TEXT]
    agentzero-queue pause ID
    agentzero-queue resume ID
    agentzero-queue stop ID [--wait S] [--by WHO] [--dry-run] [--json]
    agentzero-queue launch ID [--restarts N] [--by WHO] [--dry-run] [--json]
    agentzero-queue move ID (--first | --last | --before ID | --after ID)
    agentzero-queue note ID TEXT
    agentzero-queue edit ID [--title T] [--why W] [--status S]
        [--started TIME] [--ended TIME] ...
    agentzero-queue rm ID
    agentzero-queue space [--json]
    agentzero-queue guard [--every S] [--once]

**Storage** (:mod:`agentzero.space`): ``next`` hands out nothing while the
Proxmox host's pool or this host's disk runs low; it prints why on stderr
and exits with :data:`agentzero.space.HELD_EXIT` (75; 1 still means nothing
to run), so a runner waits and asks again. A pool it cannot read is allowed,
with a warning on stderr. ``space`` prints the readings (exit 75 while
held); ``guard`` is the watchdog that stops this host's running entries'
process groups when the pool is critical and resumes them after.
"""

import argparse
import contextlib
import fcntl
import json
import os
import re
import subprocess
import sys
import tempfile
import time
from datetime import datetime
from pathlib import Path

from agentzero import space

FIELDS = (
    "id",
    "title",
    "why",
    "status",
    "priority",
    "after",
    "group",
    "owner",
    "device",
    "host",
    "command",
    "pid",
    "pgid",
    "host_pid",
    "match",
    "run_dir",
    "log",
    "queued",
    "started",
    "ended",
    "eta",
    "result_summary",
    "next_step",
    "notes",
)
"""An entry's fields in the order they are written (the studio's too)."""

STATUSES = ("queued", "running", "done", "failed", "paused")

WAITING = ("queued", "paused")
"""Statuses of the entries that wait their turn, in the queue's order."""

LOCAL_GPU = "gpu:linux"
"""The GPU of the machine this helper runs on: what plain ``gpu`` asks for."""

DEVICE = re.compile(r"^(cpu|gpu|gpu:[a-z0-9-]+)$")
"""What ``device`` may be: ``cpu``, ``gpu`` (either GPU) or a host's GPU."""


def device(text: str) -> str:
    """A ``--device`` argument, checked against :data:`DEVICE`."""
    if not DEVICE.match(text):
        raise argparse.ArgumentTypeError(f"{text!r}: cpu, gpu or gpu:<host>")
    return text


def fits(entry_device: str | None, asked: str) -> bool:
    """Whether an entry with ``entry_device`` (none: ``gpu``) can run on
    ``asked``, a runner's device: ``cpu`` on ``cpu``, a host's GPU on that
    host, either's (``gpu``) on any GPU."""
    have = entry_device or "gpu"
    asked = LOCAL_GPU if asked == "gpu" else asked
    if have == "cpu" or asked == "cpu":
        return have == asked
    return have == "gpu" or have == asked


def waits_for(doc: dict, entry: dict) -> list[str]:
    """The ids in the entry's ``after`` that are still in the queue and not
    done: what holds it back."""
    ids = entry.get("after") or []
    if isinstance(ids, str):
        ids = [ids]
    known = {e.get("id"): e for e in doc["entries"]}
    return [i for i in ids if i in known and status(known[i]) != "done"]


def checkout() -> Path:
    """The main checkout, where ``.venv`` and ``runs`` live and the entries'
    commands run (a worktree's git common directory's parent)."""
    here = Path(__file__).resolve().parent
    try:
        common = subprocess.run(
            [
                "git",
                "-C",
                str(here),
                "rev-parse",
                "--path-format=absolute",
                "--git-common-dir",
            ],
            capture_output=True,
            text=True,
            check=True,
        ).stdout.strip()
        return Path(common).parent
    except OSError, subprocess.CalledProcessError:
        return here.parents[1]


def default_path() -> Path:
    """``AGENTZERO_QUEUE``, else ``runs/queue.json`` in the main checkout
    (a worktree's own ``runs`` may be missing or a link to it)."""
    if os.environ.get("AGENTZERO_QUEUE"):
        return Path(os.environ["AGENTZERO_QUEUE"])
    return checkout() / "runs" / "queue.json"


def now() -> str:
    """The local time, RFC 3339 to the second."""
    return datetime.now().astimezone().isoformat(timespec="seconds")


def lock_path(path: Path) -> Path:
    """The lock every writer of ``path`` holds."""
    return path.with_name(path.name + ".lock")


@contextlib.contextmanager
def locked(path: Path):
    """Hold the queue's lock (an exclusive flock)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(lock_path(path), "a+") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(lock, fcntl.LOCK_UN)


def load(path: Path) -> dict:
    """The queue in ``path``, or an empty one."""
    if not path.exists():
        return {"version": 1, "entries": []}
    try:
        doc = json.loads(path.read_text())
    except json.JSONDecodeError as e:
        raise SystemExit(f"{path} is not valid JSON ({e}); fix it by hand first")
    if not isinstance(doc, dict) or not isinstance(doc.get("entries", []), list):
        raise SystemExit(f"{path} is not a queue file")
    doc.setdefault("entries", [])
    return doc


def ordered(entry: dict) -> dict:
    """An entry with its fields in :data:`FIELDS` order, the fields the
    helper does not know after them, and without empty ones."""
    known = {k: entry[k] for k in FIELDS if entry.get(k) not in (None, "", [])}
    rest = {
        k: entry[k] for k in sorted(entry) if k not in FIELDS and entry[k] is not None
    }
    return known | rest


def save(path: Path, doc: dict) -> None:
    """Write ``doc`` to ``path`` atomically (hold :func:`locked`)."""
    doc["updated"] = now()
    head = {k: doc[k] for k in ("version", "updated") if k in doc}
    rest = {k: doc[k] for k in doc if k not in ("version", "updated", "entries")}
    out = head | {"entries": [ordered(e) for e in doc["entries"]]} | rest
    text = json.dumps(out, indent=2, ensure_ascii=False) + "\n"
    # The file keeps its mode (a new one is readable by all, as files are)
    mode = path.stat().st_mode & 0o777 if path.exists() else 0o644
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.", suffix=".tmp")
    try:
        os.fchmod(fd, mode)
        with os.fdopen(fd, "w") as f:
            f.write(text)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)
    except BaseException:
        with contextlib.suppress(OSError):
            os.unlink(tmp)
        raise


def status(entry: dict) -> str:
    return str(entry.get("status", "queued")).strip().lower()


def priority(entry: dict) -> int:
    value = entry.get("priority")
    return int(value) if isinstance(value, (int, float)) else 0


def run_order(entries: list[dict]) -> list[dict]:
    """The waiting entries in the order they run: highest priority first,
    ties in file order (the studio's ``run_order``)."""
    waiting = [e for e in entries if status(e) in WAITING]
    return sorted(waiting, key=lambda e: -priority(e))


def renumber(entries: list[dict], order: list[dict]) -> None:
    """Give the waiting entries in ``order`` priorities from their count
    down to 1, as the studio does when the user drags them."""
    for rank, entry in enumerate(order):
        entry["priority"] = len(order) - rank


def find(doc: dict, entry_id: str) -> dict:
    for entry in doc["entries"]:
        if entry.get("id") == entry_id:
            return entry
    raise SystemExit(f"no entry {entry_id!r} in the queue")


def next_entry(
    doc: dict, owner: str | None = None, device: str | None = None
) -> dict | None:
    """The entry to run next: the first queued one in the queue's order
    (paused ones wait, and so does one whose ``after`` is not all done),
    of ``owner`` and for ``device`` (:func:`fits`) when given. Another
    host's GPU takes only entries with a ``command``."""
    for entry in run_order(doc["entries"]):
        if status(entry) != "queued":
            continue
        if owner and entry.get("owner") != owner:
            continue
        if device and not fits(entry.get("device"), device):
            continue
        remote = device and ":" in device and device != LOCAL_GPU
        if remote and not entry.get("command"):
            continue
        if waits_for(doc, entry):
            continue
        return entry
    return None


def take(entry: dict, host: str | None = None) -> None:
    """Mark ``entry`` running now, on ``host`` (none: this machine); an
    entry already running is refused (a runner took it first)."""
    if status(entry) == "running":
        where = f" on {entry['host']}" if entry.get("host") else ""
        raise SystemExit(
            f"entry {entry['id']!r} is already running{where} since "
            f"{entry.get('started')}; `edit --status queued` to start it again"
        )
    entry["status"] = "running"
    entry["started"] = now()
    for field in ("ended", "host", "host_pid"):
        entry.pop(field, None)
    if host:
        entry["host"] = host


def gpu_line(path: Path) -> str | None:
    """One line on the win11 GPU from ``runs/win11/gpu.json`` beside the
    queue file (:mod:`agentzero.win11` refreshes it), or None."""
    file = path.parent / "win11" / "gpu.json"
    try:
        doc = json.loads(file.read_text())
    except OSError, ValueError:
        return None
    at = str(doc.get("at", ""))[11:19]
    if not doc.get("ok"):
        return f"  win11 GPU: unreachable at {at} ({doc.get('error', '')})"
    gpu = doc.get("gpu", {})
    job = doc.get("job")
    return (
        f"  win11 GPU: {gpu.get('name', '')} {gpu.get('utilization_percent', 0)} %,"
        f" {gpu.get('memory_used_mib', 0)}/{gpu.get('memory_total_mib', 0)} MiB"
        f" at {at}" + (f", running {job['id']}" if job else "")
    )


def space_doc(path: Path, found: space.Check) -> dict:
    """``space --json``: the level, whether held, each reading."""
    return {
        "level": found.level,
        "held": found.held,
        "reason": found.reason(),
        "readings": [
            {
                "name": r.name,
                "level": space.level(r, found.config),
                "free": r.free,
                "percent": r.percent,
                "error": r.error,
            }
            for r in found.readings
        ],
        "win11_disk": win11_disk(path),
    }


def win11_disk(path: Path) -> dict | None:
    """The win11 VM's ``C:`` from ``runs/win11/gpu.json`` (``free`` and
    ``total`` bytes, and when it was read), or None."""
    try:
        doc = json.loads((path.parent / "win11" / "gpu.json").read_text())
    except OSError, ValueError:
        return None
    disk = doc.get("disk")
    return disk | {"at": doc.get("at")} if isinstance(disk, dict) else None


def vm_disk_line(path: Path, config: space.Settings) -> str | None:
    """One line on the win11 VM's ``C:`` (it holds only that runner)."""
    disk = win11_disk(path)
    if not disk or not isinstance(disk.get("free"), (int, float)):
        return None
    held = space.vm_disk_reason(disk, config)
    return (
        f"{'hold' if held else 'ok':<8} win11 C: {disk['free'] / space.GB:.0f} GB "
        f"free of {disk.get('total', 0) / space.GB:.0f} GB at "
        f"{str(disk.get('at', ''))[11:19]} (holds only the win11 runner)"
    )


def run_beside(command: list[str]) -> None:
    """``command`` started on its own; ours (``agentzero-...``) from beside
    this interpreter, the unit's ``PATH`` may not have it."""
    program = Path(sys.executable).parent / command[0]
    if program.exists():
        command = [str(program), *command[1:]]
    subprocess.Popen(command, stdin=subprocess.DEVNULL, start_new_session=True)


def run_guard(path: Path, every: float, once: bool) -> None:
    """The storage watchdog (:func:`agentzero.space.guard_tick`), one look
    every ``every`` seconds; what it does goes to stdout, what it sees to
    ``space-state.json`` beside the queue."""
    last, trend, asked = None, space.Trend(), set()
    while True:
        found = space.check(path)
        said = found.reason()
        if said != last:
            print(f"{now()} {said}", flush=True)
            last = said
        with locked(path):
            doc = load(path)
            before = json.dumps(doc, sort_keys=True)
            done = space.guard_tick(doc, now(), found)
            if json.dumps(doc, sort_keys=True) != before:
                save(path, doc)
        if found.level == "critical":  # each saves for minutes: not waited for
            for command in space.others_writing(doc, found.config, asked):
                done.append("stops what else writes: " + " ".join(command))
                run_beside(command)
        elif found.level == "ok":
            asked.clear()
        pool = next((r for r in found.readings if r.pool), None)
        trend.see(time.monotonic(), pool.free if pool else None)
        state = space.state_doc(found, trend, doc, now())
        part = path.parent / (space.STATE + ".part")
        part.write_text(json.dumps(state, indent=1) + "\n")
        part.replace(path.parent / space.STATE)
        for line in done:
            print(f"{now()} {line}", flush=True)
        if once:
            return
        time.sleep(every)


def absolute(path: str | None) -> str | None:
    return str(Path(path).expanduser().resolve()) if path else None


def process_group(pid: int) -> int | None:
    try:
        return os.getpgid(pid)
    except OSError:
        return None


def show(doc: dict, everything: bool) -> str:
    """The queue as text: what runs, what waits in order, what came out."""
    entries = doc["entries"]
    lines = []
    for entry in entries:
        if status(entry) == "running":
            where = f" pgid {entry['pgid']}" if entry.get("pgid") else ""
            if entry.get("host"):
                where = f" on {entry['host']}" + (
                    f" pid {entry['host_pid']}" if entry.get("host_pid") else ""
                )
            lines.append(f"  running  {entry['id']}: {entry.get('title', '')}{where}")
    for rank, entry in enumerate(run_order(entries), 1):
        mark = "paused " if status(entry) == "paused" else f"{rank:>6} "
        held = waits_for(doc, entry)
        after = f" (after {', '.join(held)})" if held else ""
        where = f" [{entry['device']}]" if entry.get("device", "gpu") != "gpu" else ""
        lines.append(f"  {mark} {entry['id']}: {entry.get('title', '')}{where}{after}")
    finished = [e for e in entries if status(e) in ("done", "failed")]
    finished.sort(key=lambda e: e.get("ended") or "", reverse=True)
    for entry in finished if everything else finished[:5]:
        summary = entry.get("result_summary") or ""
        lines.append(
            f"  {status(entry):>7}  {entry['id']}: {summary or entry.get('title', '')}"
        )
    return "\n".join(lines) or "  (empty)"


def main(argv: list[str] | None = None) -> None:
    """Command line entry point."""
    # Pause and Start: their module uses this one's
    from agentzero import jobs

    parser = argparse.ArgumentParser(
        prog="agentzero-queue",
        description="Keep the experiment queue the studio's Pipeline app shows.",
    )
    parser.add_argument(
        "--file", type=Path, help="the queue file (default: runs/queue.json)"
    )
    commands = parser.add_subparsers(dest="command", required=True)

    listing = commands.add_parser("list", help="what runs, waits and came out")
    listing.add_argument("--all", action="store_true", help="every finished entry too")

    nxt = commands.add_parser("next", help="the entry to run next")
    nxt.add_argument("--owner")
    nxt.add_argument("--device", type=device, help="cpu, gpu (either) or gpu:<host>")
    nxt.add_argument("--json", action="store_true", help="the whole entry as JSON")
    nxt.add_argument(
        "--take", action="store_true", help="mark it running too, in one step"
    )
    nxt.add_argument("--host", help="with --take: the machine it runs on")

    def details(p: argparse.ArgumentParser) -> None:
        p.add_argument("--title")
        p.add_argument("--why", help="the question it answers")
        p.add_argument("--group", help="the experiment it belongs to")
        p.add_argument("--owner", help="who runs it")
        p.add_argument(
            "--device", type=device, help="cpu, gpu (either GPU) or gpu:<host>"
        )
        p.add_argument("--after", help="ids it waits for, comma-separated")
        p.add_argument("--command", dest="line", help="the command line that runs it")
        p.add_argument("--run-dir", help="its run folder (metrics.jsonl, args.json)")
        p.add_argument("--log", help="its log file")
        p.add_argument("--match", help="a piece of its command line")
        p.add_argument("--eta", help="when it should end, RFC 3339")

    add = commands.add_parser("add", help="queue an entry")
    add.add_argument("id")
    details(add)
    first = add.add_mutually_exclusive_group()
    first.add_argument("--first", action="store_true", help="ahead of the others")
    first.add_argument("--priority", type=int)

    start = commands.add_parser("start", help="mark an entry running")
    start.add_argument("id")
    start.add_argument("--pgid", type=int, help="its process group")
    start.add_argument("--pid", type=int, help="its process (its group is found)")
    start.add_argument("--host", help="the machine it runs on (none: this one)")
    start.add_argument("--host-pid", type=int, help="its process on that machine")
    start.add_argument("--run-dir")
    start.add_argument("--log")
    start.add_argument("--eta")

    for name, word in (("done", "done"), ("fail", "failed")):
        end = commands.add_parser(name, help=f"mark an entry {word}")
        end.add_argument("id")
        end.add_argument("--result", required=True, help="one line: what came out")
        end.add_argument("--next", help="what to do about it")

    for name, what in (
        ("pause", "keep an entry waiting, skipped by next"),
        ("resume", "queue a paused entry again"),
        ("rm", "remove an entry"),
    ):
        commands.add_parser(name, help=what).add_argument("id")

    def asked(p: argparse.ArgumentParser) -> None:
        p.add_argument("id")
        p.add_argument(
            "--by",
            default="from the command line",
            help='who asks, as its note says it ("from the Pipeline page")',
        )
        p.add_argument(
            "--dry-run", action="store_true", help="say what it would do, do nothing"
        )
        p.add_argument("--json", action="store_true", help="the answer as JSON")

    stop = commands.add_parser(
        "stop", help="pause a running entry: its state saved, then stopped"
    )
    asked(stop)
    stop.add_argument(
        "--wait",
        type=float,
        default=jobs.STOP_WAIT,
        help=f"seconds a STOP may take before it is cancelled ({jobs.STOP_WAIT:.0f})",
    )
    launch = commands.add_parser(
        "launch", help="start a paused or queued entry on its machine, from its save"
    )
    asked(launch)
    launch.add_argument(
        "--restarts", type=int, default=0, help="after failures, a minute apart (0)"
    )
    launch.add_argument(
        "--here", action="store_true", help="run it in this process (its unit's)"
    )

    move = commands.add_parser(
        "move", help="put a waiting entry elsewhere in the order"
    )
    move.add_argument("id")
    where = move.add_mutually_exclusive_group(required=True)
    where.add_argument("--first", action="store_true")
    where.add_argument("--last", action="store_true")
    where.add_argument("--before", metavar="ID")
    where.add_argument("--after", metavar="ID")

    note = commands.add_parser("note", help="add a remark to an entry")
    note.add_argument("id")
    note.add_argument("text")

    edit = commands.add_parser("edit", help="change an entry's fields")
    edit.add_argument("id")
    details(edit)
    edit.add_argument("--status", choices=STATUSES)
    edit.add_argument("--priority", type=int)
    edit.add_argument("--pid", type=int)
    edit.add_argument("--pgid", type=int)
    edit.add_argument("--host", help="the machine it runs on")
    edit.add_argument("--host-pid", type=int)
    edit.add_argument("--result", help="result_summary")
    edit.add_argument("--next", help="next_step")
    edit.add_argument("--started", help="when it started, RFC 3339")
    edit.add_argument("--ended", help="when it ended, RFC 3339")

    room = commands.add_parser("space", help="the storage readings (exit 75: held)")
    room.add_argument("--json", action="store_true")

    guard = commands.add_parser(
        "guard", help="stop this host's running jobs while the pool is critical"
    )
    guard.add_argument("--every", type=float, default=60, help="seconds (60)")
    guard.add_argument("--once", action="store_true", help="one look, then exit")

    args = parser.parse_args(argv)
    path = args.file or default_path()

    if args.command == "space":
        found = space.check(path)
        if args.json:
            print(json.dumps(space_doc(path, found), indent=2))
        else:
            print(found.text())
            vm = vm_disk_line(path, found.config)
            if vm:
                print(vm)
        sys.exit(space.HELD_EXIT if found.held else 0)
    if args.command == "guard":
        run_guard(path, args.every, args.once)
        return
    if args.command in ("stop", "launch"):
        sys.exit(jobs.command(args, path))
    if args.command == "next":
        found = space.check(path)
        if found.held:
            print(f"held: {found.reason()}", file=sys.stderr)
            sys.exit(space.HELD_EXIT)
        if found.unknown:
            print(f"WARNING: {found.reason()}", file=sys.stderr)

    if args.command == "list" or (args.command == "next" and not args.take):
        doc = load(path)
        if args.command == "list":
            gpu = gpu_line(path)
            print(show(doc, args.all) + (f"\n{gpu}" if gpu else ""))
            return
        entry = next_entry(doc, args.owner, args.device)
        if entry is None:
            sys.exit(1)
        print(
            json.dumps(ordered(entry), ensure_ascii=False) if args.json else entry["id"]
        )
        return

    with locked(path):
        doc = load(path)
        entries = doc["entries"]
        if args.command == "next":
            entry = next_entry(doc, args.owner, args.device)
            if entry is None:
                sys.exit(1)
            take(entry, args.host)
            save(path, doc)
            print(
                json.dumps(ordered(entry), ensure_ascii=False)
                if args.json
                else entry["id"]
            )
            return
        if args.command == "add":
            if any(e.get("id") == args.id for e in entries):
                raise SystemExit(f"entry {args.id!r} is already in the queue")
            waiting = run_order(entries)
            entry = {"id": args.id, "status": "queued", "queued": now()}
            if args.priority is not None:
                entry["priority"] = args.priority
            elif args.first and waiting:
                entry["priority"] = priority(waiting[0]) + 1
            elif waiting and priority(waiting[-1]):
                # Last: as low as the last one, and after it in the file
                entry["priority"] = priority(waiting[-1])
            entries.append(entry)
        else:
            entry = find(doc, args.id)
        if args.command in ("add", "edit"):
            for field in ("title", "why", "group", "owner", "device", "match", "eta"):
                if getattr(args, field) is not None:
                    entry[field] = getattr(args, field)
            if args.line is not None:
                entry["command"] = args.line
            if args.after is not None:
                entry["after"] = [i for i in args.after.split(",") if i.strip()]
            if args.run_dir is not None:
                entry["run_dir"] = absolute(args.run_dir)
            if args.log is not None:
                entry["log"] = absolute(args.log)
        if args.command == "edit":
            for field, value in (
                ("status", args.status),
                ("priority", args.priority),
                ("pid", args.pid),
                ("pgid", args.pgid),
                ("host", args.host),
                ("host_pid", args.host_pid),
                ("result_summary", args.result),
                ("next_step", args.next),
                ("started", args.started),
                ("ended", args.ended),
            ):
                if value is not None:
                    entry[field] = value
        elif args.command == "start":
            take(entry, args.host)
            if args.host_pid is not None:
                entry["host_pid"] = args.host_pid
            if args.pid is not None:
                entry["pid"] = args.pid
            pgid = (
                args.pgid
                if args.pgid is not None
                else (args.pid and process_group(args.pid))
            )
            if pgid:
                entry["pgid"] = pgid
            if args.run_dir is not None:
                entry["run_dir"] = absolute(args.run_dir)
            if args.log is not None:
                entry["log"] = absolute(args.log)
            if args.eta is not None:
                entry["eta"] = args.eta
        elif args.command in ("done", "fail"):
            entry["status"] = "done" if args.command == "done" else "failed"
            entry["ended"] = now()
            entry["result_summary"] = args.result
            if args.next is not None:
                entry["next_step"] = args.next
        elif args.command == "pause":
            entry["status"] = "paused"
        elif args.command == "resume":
            entry["status"] = "queued"
        elif args.command == "rm":
            entries.remove(entry)
        elif args.command == "note":
            entry.setdefault("notes", []).append({"at": now(), "text": args.text})
        elif args.command == "move":
            order = run_order(entries)
            if entry not in order:
                raise SystemExit(f"entry {args.id!r} is not waiting ({status(entry)})")
            order.remove(entry)
            if args.first:
                order.insert(0, entry)
            elif args.last:
                order.append(entry)
            else:
                other = find(doc, args.before or args.after)
                if other not in order:
                    raise SystemExit(f"entry {other['id']!r} is not waiting")
                order.insert(order.index(other) + (1 if args.after else 0), entry)
            renumber(entries, order)
        save(path, doc)
    if args.command in ("add", "move"):
        print(show(doc, False))


if __name__ == "__main__":
    main()
