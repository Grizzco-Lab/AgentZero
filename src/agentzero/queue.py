"""The experiment queue: what runs on this machine, what waits and why, and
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
          "group": "D",
          "owner": "day agent",
          "device": "gpu",
          "pgid": 884470,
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
- ``group`` ties the steps of one experiment together (``D``); ``owner``
  says who runs it (an agent), ``device`` is ``gpu`` or ``cpu``.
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
own; mark it ``start`` with its process group as it starts, then ``done``
or ``fail`` with a one-line result and the next step.

Usage::

    agentzero-queue list [--all]
    agentzero-queue next [--owner NAME] [--device gpu|cpu] [--json]
    agentzero-queue add ID --title T --why W [--group G] [--owner O]
        [--device gpu|cpu] [--run-dir D] [--log L] [--match TEXT]
        [--eta TIME] [--first | --priority N]
    agentzero-queue start ID [--pgid N | --pid N] [--run-dir D] [--log L]
        [--eta TIME]
    agentzero-queue done ID --result TEXT [--next TEXT]
    agentzero-queue fail ID --result TEXT [--next TEXT]
    agentzero-queue pause ID
    agentzero-queue resume ID
    agentzero-queue move ID (--first | --last | --before ID | --after ID)
    agentzero-queue note ID TEXT
    agentzero-queue edit ID [--title T] [--why W] [--status S]
        [--started TIME] [--ended TIME] ...
    agentzero-queue rm ID
"""

import argparse
import contextlib
import fcntl
import json
import os
import subprocess
import sys
import tempfile
from datetime import datetime
from pathlib import Path

FIELDS = (
    "id",
    "title",
    "why",
    "status",
    "priority",
    "group",
    "owner",
    "device",
    "pid",
    "pgid",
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


def default_path() -> Path:
    """``AGENTZERO_QUEUE``, else ``runs/queue.json`` in the main checkout
    (a worktree's own ``runs`` may be missing or a link to it)."""
    if os.environ.get("AGENTZERO_QUEUE"):
        return Path(os.environ["AGENTZERO_QUEUE"])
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
        return Path(common).parent / "runs" / "queue.json"
    except OSError, subprocess.CalledProcessError:
        return here.parents[1] / "runs" / "queue.json"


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
    (paused ones wait), of ``owner`` and for ``device`` when given."""
    for entry in run_order(doc["entries"]):
        if status(entry) != "queued":
            continue
        if owner and entry.get("owner") != owner:
            continue
        if device and entry.get("device", "gpu") != device:
            continue
        return entry
    return None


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
            lines.append(f"  running  {entry['id']}: {entry.get('title', '')}{where}")
    for rank, entry in enumerate(run_order(entries), 1):
        mark = "paused " if status(entry) == "paused" else f"{rank:>6} "
        lines.append(f"  {mark} {entry['id']}: {entry.get('title', '')}")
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
    nxt.add_argument("--device", choices=("gpu", "cpu"))
    nxt.add_argument("--json", action="store_true", help="the whole entry as JSON")

    def details(p: argparse.ArgumentParser) -> None:
        p.add_argument("--title")
        p.add_argument("--why", help="the question it answers")
        p.add_argument("--group", help="the experiment it belongs to")
        p.add_argument("--owner", help="who runs it")
        p.add_argument("--device", choices=("gpu", "cpu"))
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
    edit.add_argument("--result", help="result_summary")
    edit.add_argument("--next", help="next_step")
    edit.add_argument("--started", help="when it started, RFC 3339")
    edit.add_argument("--ended", help="when it ended, RFC 3339")

    args = parser.parse_args(argv)
    path = args.file or default_path()

    if args.command in ("list", "next"):
        doc = load(path)
        if args.command == "list":
            print(show(doc, args.all))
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
                ("result_summary", args.result),
                ("next_step", args.next),
                ("started", args.started),
                ("ended", args.ended),
            ):
                if value is not None:
                    entry[field] = value
        elif args.command == "start":
            entry["status"] = "running"
            entry["started"] = now()
            entry.pop("ended", None)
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
