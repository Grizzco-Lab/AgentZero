"""The storage guard: no new jobs while the disks run low, and the running
ones frozen before the Proxmox host's pool fills up.

Both VMs' disks are thin zvols on the Proxmox host's ZFS pool (``rpool`` on
``pve``): what a VM frees stays taken on the pool while its snapshots keep
it (7 days on ZFS, 31 days in this VM's btrfs snapshots), and a full pool
hangs every VM at once. So what the pool can still take is what counts, read
with ``ssh pve zfs get available rpool`` (:func:`pool_reading`), beside this
host's free space for the runs folder (:func:`local_reading`). Not ``zpool
list``'s free space: ZFS keeps a thirty-second of the pool to itself, and on
25 December it was full with 133 GB "free".

Levels (:func:`level`), the worst reading deciding:

- ``ok``;
- ``hold``: the pool under :data:`POOL_HOLD` usable, or this host under
  :data:`HOLD_FREE` free or at :data:`HOLD_PERCENT` % used or more:
  ``agentzero-queue next`` hands out nothing (exit :data:`HELD_EXIT`) and
  ``agentzero-win11 run`` starts nothing;
- ``critical``: the pool under :data:`POOL_CRITICAL`, or this host under
  :data:`CRITICAL_FREE`: the guard (``agentzero-queue guard``,
  :func:`guard_tick`) also stops the process groups of this host's running
  entries with ``SIGSTOP`` and lets them go on (``SIGCONT``) once every
  reading is back to ``ok``; and what else writes to the pool
  (:func:`others_writing`): the entries running on the other VM, saved and
  paused as by hand (they do not go on by themselves), and the user units
  ``stop_units`` names. On 25 December the run here was frozen for an hour
  while win11's went on filling a cache here;
- ``unknown``: a reading that failed (the host unreachable): it holds
  nothing, but every report says so loudly.

The win11 VM's ``C:`` (``disk`` in ``runs/win11/gpu.json``) holds its own
runner under :data:`VM_HOLD_FREE` (:func:`vm_disk_reason`).

Settings: ``runs/space.json`` beside the queue file (every key optional)::

    {"host": "pve", "pool": "rpool", "pool_hold_gb": 100,
     "pool_critical_gb": 50, "hold_free_gb": 300, "hold_percent": 85,
     "critical_free_gb": 150, "vm_hold_free_gb": 50, "stop_units": [],
     "recordings": "/home/cjr/DropboxRemote/SalmonRun/Dataset"}

``AGENTZERO_SPACE_HOST`` and ``AGENTZERO_SPACE_POOL`` override the host and
the pool.

**Before it is critical.** The guard keeps the pool's last hour
(:class:`Trend`) and writes what it sees to ``space-state.json`` beside the
queue at every look (:func:`state_doc`): the level, what the pool can take,
how fast that falls and the hours left at that rate, and what is stopped. A
notifier reads it there; one older than a few minutes says that nobody
guards.

**The guard and the recording watchdog.** The studio's recording watchdog
(the runners start one per job) freezes a job's group while the user
records. The guard never resumes a group it did not stop: an entry it
stopped carries ``space_stopped`` (when), which it removes as it resumes; a
group whose processes are all stopped already when it would stop it is
someone else's freeze and left alone. A group it stopped that runs again
(the recording watchdog let it go when the recording ended) is stopped
again while the level is not ``ok``; and it resumes nothing while a session
under ``recordings`` is being recorded (``session.json`` without
``stopped_at_unix_ms``), since the recording watchdog then counts on the
group staying frozen.
"""

import json
import os
import shutil
import signal
import subprocess
from dataclasses import dataclass
from pathlib import Path

GB = 1_000_000_000

POOL_HOLD = 100 * GB
"""Bytes the pool can take under which nothing new starts."""

POOL_CRITICAL = 50 * GB
"""Bytes the pool can take under which everything that writes is stopped (the
night of 25 December took 1.2 GB a minute: forty minutes)."""

TREND_S = 3600.0
"""Seconds of the pool's past the guard judges its fall by: a copy of some
gigabytes is over within it, a leak is not."""

STATE = "space-state.json"
"""What the guard last saw, beside the queue file (:func:`state_doc`)."""

HOLD_FREE = 300 * GB
"""Bytes free on this host under which nothing new starts."""

HOLD_PERCENT = 85
"""Percent used at which nothing new starts."""

CRITICAL_FREE = 150 * GB
"""Bytes free under which the guard stops this host's running jobs."""

VM_HOLD_FREE = 50 * GB
"""Bytes free on the win11 VM's ``C:`` under which its runner starts nothing."""

HELD_EXIT = 75
"""``agentzero-queue next``'s exit code while held (``EX_TEMPFAIL``: wait
and ask again); 1 still means nothing to run."""

LEVELS = ("ok", "hold", "critical")
"""The known levels, mildest first."""

RECORDINGS = Path("/home/cjr/DropboxRemote/SalmonRun/Dataset")
"""The studio's session folders (``recordings`` in ``space.json``)."""


@dataclass
class Settings:
    """What ``space.json`` may set (:func:`settings`)."""

    host: str = "pve"
    pool: str = "rpool"
    pool_hold: int = POOL_HOLD
    pool_critical: int = POOL_CRITICAL
    stop_units: tuple[str, ...] = ()
    hold_free: int = HOLD_FREE
    hold_percent: float = HOLD_PERCENT
    critical_free: int = CRITICAL_FREE
    vm_hold_free: int = VM_HOLD_FREE
    recordings: Path | None = RECORDINGS


def settings(queue_file: Path) -> Settings:
    """The settings from ``space.json`` beside ``queue_file`` and the
    environment, the defaults for what they leave out."""
    found = Settings()
    try:
        doc = json.loads((queue_file.parent / "space.json").read_text())
    except OSError, ValueError:
        doc = {}
    if not isinstance(doc, dict):
        doc = {}
    for key in ("host", "pool"):
        if doc.get(key):
            setattr(found, key, str(doc[key]))
    for key in (
        "pool_hold",
        "pool_critical",
        "hold_free",
        "critical_free",
        "vm_hold_free",
    ):
        if isinstance(doc.get(f"{key}_gb"), (int, float)):
            setattr(found, key, int(doc[f"{key}_gb"] * GB))
    if isinstance(doc.get("stop_units"), list):
        found.stop_units = tuple(str(u) for u in doc["stop_units"])
    if isinstance(doc.get("hold_percent"), (int, float)):
        found.hold_percent = doc["hold_percent"]
    if "recordings" in doc:
        found.recordings = Path(doc["recordings"]) if doc["recordings"] else None
    found.host = os.environ.get("AGENTZERO_SPACE_HOST") or found.host
    found.pool = os.environ.get("AGENTZERO_SPACE_POOL") or found.pool
    return found


@dataclass
class Reading:
    """One disk's space: ``free`` bytes (of a ``pool``, those it can still
    take) and ``percent`` used, or the ``error`` that kept it from being
    read."""

    name: str
    free: int | None = None
    percent: float | None = None
    error: str | None = None
    pool: bool = False


def pool_reading(config: Settings, run=None) -> Reading:
    """The bytes the ZFS pool can still take and its capacity, over ssh
    (``run``: ``subprocess.run``, or a fake)."""
    run = run or subprocess.run
    name = f"{config.pool} on {config.host}"
    command = [
        "ssh",
        "-o",
        "BatchMode=yes",
        "-o",
        "ConnectTimeout=10",
        config.host,
        (
            f"zfs get -Hp -o value available {config.pool} && "
            f"zpool list -Hp -o cap {config.pool}"
        ),
    ]
    try:
        result = run(command, capture_output=True, text=True, timeout=30, check=False)
    except (OSError, subprocess.SubprocessError) as e:
        return Reading(name, error=str(e)[:200])
    if result.returncode:
        return Reading(
            name, error=f"exit {result.returncode}: {result.stderr.strip()[-200:]}"
        )
    return parse_pool(name, result.stdout)


def parse_pool(name: str, output: str) -> Reading:
    """The pool's two lines: the bytes it can take, the percent used."""
    fields = output.split()
    try:
        return Reading(name, int(fields[0]), float(fields[1].rstrip("%")), pool=True)
    except IndexError, ValueError:
        return Reading(name, error=f"unexpected output: {output.strip()[:200]!r}")


def local_reading(path: Path) -> Reading:
    """This host's free space where ``path`` lives."""
    name = f"this host ({path})"
    try:
        usage = shutil.disk_usage(path)
    except OSError as e:
        return Reading(name, error=str(e)[:200])
    return Reading(name, free=usage.free, percent=100 * usage.used / usage.total)


def level(reading: Reading, config: Settings) -> str:
    """A reading's level (see the module docs)."""
    if reading.error is not None or reading.free is None:
        return "unknown"
    if reading.pool:
        if reading.free < config.pool_critical:
            return "critical"
        return "hold" if reading.free < config.pool_hold else "ok"
    if reading.free < config.critical_free:
        return "critical"
    if reading.free < config.hold_free or (reading.percent or 0) >= config.hold_percent:
        return "hold"
    return "ok"


def describe(reading: Reading, config: Settings) -> str:
    """One line on a reading, its level first."""
    lvl = level(reading, config)
    if lvl == "unknown":
        return f"UNKNOWN  {reading.name}: could not read it ({reading.error})"
    return (
        f"{lvl:<8} {reading.name}: {reading.free / GB:.0f} GB "
        f"{'usable' if reading.pool else 'free'}, {reading.percent:.0f} % used"
    )


@dataclass
class Check:
    """Every reading and the worst level among the known ones."""

    config: Settings
    readings: list[Reading]

    @property
    def level(self) -> str:
        known = [level(r, self.config) for r in self.readings]
        known = [lvl for lvl in known if lvl != "unknown"]
        return max(known, key=LEVELS.index) if known else "ok"

    @property
    def held(self) -> bool:
        return self.level != "ok"

    @property
    def unknown(self) -> list[Reading]:
        return [r for r in self.readings if level(r, self.config) == "unknown"]

    def reason(self) -> str:
        """Why nothing starts (the readings that hold), or what is unknown."""
        if self.held:
            worst = [
                describe(r, self.config)
                for r in self.readings
                if level(r, self.config) in ("hold", "critical")
            ]
            return "storage " + self.level + ": " + "; ".join(worst)
        if self.unknown:
            return "storage UNKNOWN (allowed): " + "; ".join(
                describe(r, self.config) for r in self.unknown
            )
        return "storage ok"

    def text(self) -> str:
        """Every reading, one per line, and the thresholds."""
        c = self.config
        lines = [describe(r, c) for r in self.readings]
        lines.append(
            f"hold: the pool under {c.pool_hold / GB:.0f} GB usable, this host "
            f"under {c.hold_free / GB:.0f} GB free or at {c.hold_percent:g} % used; "
            f"critical: {c.pool_critical / GB:.0f} and {c.critical_free / GB:.0f} GB: "
            f"{self.level.upper()}"
            + (" (unknown readings allowed, look at them)" if self.unknown else "")
        )
        return "\n".join(lines)


def check(queue_file: Path, run=None) -> Check:
    """The pool and the runs folder (beside ``queue_file``) now."""
    config = settings(queue_file)
    return Check(config, [pool_reading(config, run), local_reading(queue_file.parent)])


def vm_disk_reason(disk: dict | None, config: Settings) -> str | None:
    """Why the win11 runner holds for its ``C:`` (``disk`` of gpu.json:
    ``free`` and ``total`` bytes), or None."""
    if not disk or not isinstance(disk.get("free"), (int, float)):
        return None
    if disk["free"] < config.vm_hold_free:
        return (
            f"win11 C: has {disk['free'] / GB:.0f} GB free "
            f"(hold under {config.vm_hold_free / GB:.0f} GB)"
        )
    return None


# the guard


def recording(folder: Path | None) -> str | None:
    """The session the studio is recording under ``folder`` (its
    ``session.json`` has no ``stopped_at_unix_ms``), or None; as the
    studio's own ``recording_in_progress``."""
    if folder is None or not folder.is_dir():
        return None
    for name in sorted(os.listdir(folder)):
        try:
            info = json.loads((folder / name / "session.json").read_text())
        except OSError, ValueError:
            continue
        if isinstance(info, dict) and info.get("stopped_at_unix_ms") is None:
            return name
    return None


def group_states(pgid: int, proc: Path = Path("/proc")) -> list[str]:
    """The states (``R``, ``S``, ``T``...) of the processes in group
    ``pgid``; empty when none is left."""
    states = []
    for entry in proc.iterdir():
        if not entry.name.isdigit():
            continue
        try:
            stat = (entry / "stat").read_text()
        except OSError:
            continue
        # pid (comm) state ppid pgrp ...: comm may hold spaces and parens
        fields = stat.rpartition(")")[2].split()
        if len(fields) > 2 and fields[2] == str(pgid):
            states.append(fields[0])
    return states


def signal_group(pgid: int, sig: int) -> bool:
    """Send ``sig`` to group ``pgid``; whether it was there to get it."""
    try:
        os.killpg(pgid, sig)
    except ProcessLookupError:
        return False
    return True


def guard_tick(
    doc: dict,
    now_text: str,
    readings: Check,
    states=group_states,
    send=signal_group,
    recording_now=recording,
) -> list[str]:
    """One look of the guard at the queue ``doc`` (held under its lock):
    stop this host's running groups when critical, keep stopping those it
    stopped while not ok, resume them when ok; the entries it changes carry
    ``space_stopped`` and a note. What it did, one line each."""
    lvl = readings.level
    done = []
    resume_blocked = None
    for entry in doc["entries"]:
        # Its own stay its own when marked done or failed meanwhile
        ours = bool(entry.get("space_stopped"))
        running = str(entry.get("status", "")).lower() == "running"
        if entry.get("host") or not (running or ours):
            continue
        pgid = entry.get("pgid")
        if not isinstance(pgid, int) or pgid <= 1:
            continue
        found = states(pgid)
        if not found:
            if ours:
                entry.pop("space_stopped", None)
                note(entry, now_text, f"space guard: group {pgid} is gone")
            continue
        if lvl == "critical" and not ours:
            if all(s == "T" for s in found):
                continue  # frozen by someone else (the recording watchdog)
            if not send(pgid, signal.SIGSTOP):
                continue
            entry["space_stopped"] = now_text
            note(
                entry,
                now_text,
                f"space guard: stopped group {pgid}: {readings.reason()}",
            )
            done.append(f"stopped {entry.get('id')} (group {pgid})")
        elif ours and lvl != "ok":
            if any(s != "T" for s in found) and send(pgid, signal.SIGSTOP):
                done.append(f"stopped {entry.get('id')} again (group {pgid})")
        elif ours and lvl == "ok":
            if readings.unknown:
                continue  # a reading failed: wait for a sure one
            if resume_blocked is None:
                resume_blocked = recording_now(readings.config.recordings) or ""
            if resume_blocked:
                continue  # the recording watchdog counts on it staying frozen
            send(pgid, signal.SIGCONT)  # gone meanwhile: nothing to resume
            entry.pop("space_stopped", None)
            note(entry, now_text, f"space guard: resumed group {pgid}: storage ok")
            done.append(f"resumed {entry.get('id')} (group {pgid})")
    if resume_blocked:
        done.append(f"resuming waits: the studio records {resume_blocked}")
    return done


def others_writing(doc: dict, config: Settings, asked: set[str]) -> list[list[str]]:
    """What else to stop while critical, each a command, once a spell
    (``asked`` keeps what was): the entries running on another host through
    ``agentzero-queue stop`` (saved, then left paused) and the user units
    ``stop_units`` names."""
    commands = []
    for entry in doc["entries"]:
        running = str(entry.get("status", "")).lower() == "running"
        name = str(entry.get("id"))
        if entry.get("host") and running and name not in asked:
            asked.add(name)
            commands.append(["agentzero-queue", "stop", name])
    for unit in config.stop_units:
        if unit not in asked:
            asked.add(unit)
            commands.append(["systemctl", "--user", "stop", unit])
    return commands


class Trend:
    """How fast the pool fills, over its last hour (:data:`TREND_S`)."""

    def __init__(self):
        self.seen: list[tuple[float, int]] = []

    def see(self, at: float, free: int | None) -> None:
        """Another look: ``free`` bytes at ``at`` (seconds)."""
        if free is not None:
            self.seen.append((at, free))
        self.seen = [s for s in self.seen if at - s[0] <= TREND_S]

    @property
    def falling(self) -> float:
        """Bytes an hour the pool loses; 0 while it gains, or before half an
        hour of it was seen."""
        if not self.seen or self.seen[-1][0] - self.seen[0][0] < TREND_S / 2:
            return 0.0
        (began, first), (ended, last) = self.seen[0], self.seen[-1]
        return max(0.0, (first - last) / (ended - began) * 3600)

    @property
    def hours_left(self) -> float | None:
        """Hours until the pool can take nothing at that rate; None while it
        does not fall by a gigabyte an hour."""
        if self.falling < GB:
            return None
        return self.seen[-1][1] / self.falling


def state_doc(found: Check, trend: Trend, doc: dict, now_text: str) -> dict:
    """:data:`STATE`: what the guard sees now."""
    pool = next((r for r in found.readings if r.pool), None)
    left = trend.hours_left
    return {
        "at": now_text,
        "level": found.level,
        "reason": found.reason(),
        "usable_gb": round(pool.free / GB, 1) if pool and pool.free else None,
        "falling_gb_h": round(trend.falling / GB, 1),
        "hours_left": None if left is None else round(left, 1),
        "stopped": [e.get("id") for e in doc["entries"] if e.get("space_stopped")],
    }


def note(entry: dict, at: str, text: str) -> None:
    entry.setdefault("notes", []).append({"at": at, "text": text})
