"""The storage guard: no new jobs while the disks run low, and the running
ones frozen before the Proxmox host's pool fills up.

Both VMs' disks are thin zvols on the Proxmox host's ZFS pool (``rpool`` on
``pve``): what a VM frees stays taken on the pool while its snapshots keep
it (7 days on ZFS, 31 days in this VM's btrfs snapshots), and a full pool
hangs every VM at once. So the pool's own free space is what counts, read
with ``ssh pve zpool list -Hp -o free,cap rpool`` (:func:`pool_reading`),
beside this host's free space for the runs folder (:func:`local_reading`).

Levels (:func:`level`), the worst reading deciding:

- ``ok``;
- ``hold``: under :data:`HOLD_FREE` free, or at :data:`HOLD_PERCENT` % used
  or more: ``agentzero-queue next`` hands out nothing (exit
  :data:`HELD_EXIT`) and ``agentzero-win11 run`` starts nothing;
- ``critical``: under :data:`CRITICAL_FREE` free: the guard
  (``agentzero-queue guard``, :func:`guard_tick`) also stops the process
  groups of this host's running entries with ``SIGSTOP`` and lets them go
  on (``SIGCONT``) once every reading is back to ``ok``;
- ``unknown``: a reading that failed (the host unreachable): it holds
  nothing, but every report says so loudly.

The win11 VM's ``C:`` (``disk`` in ``runs/win11/gpu.json``) holds its own
runner under :data:`VM_HOLD_FREE` (:func:`vm_disk_reason`).

Settings: ``runs/space.json`` beside the queue file (every key optional)::

    {"host": "pve", "pool": "rpool", "hold_free_gb": 300,
     "hold_percent": 85, "critical_free_gb": 150, "vm_hold_free_gb": 50,
     "recordings": "/home/cjr/DropboxRemote/SalmonRun/Dataset"}

``AGENTZERO_SPACE_HOST`` and ``AGENTZERO_SPACE_POOL`` override the host and
the pool.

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

HOLD_FREE = 300 * GB
"""Bytes free under which nothing new starts."""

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
    for key in ("hold_free", "critical_free", "vm_hold_free"):
        if isinstance(doc.get(f"{key}_gb"), (int, float)):
            setattr(found, key, int(doc[f"{key}_gb"] * GB))
    if isinstance(doc.get("hold_percent"), (int, float)):
        found.hold_percent = doc["hold_percent"]
    if "recordings" in doc:
        found.recordings = Path(doc["recordings"]) if doc["recordings"] else None
    found.host = os.environ.get("AGENTZERO_SPACE_HOST") or found.host
    found.pool = os.environ.get("AGENTZERO_SPACE_POOL") or found.pool
    return found


@dataclass
class Reading:
    """One disk's space: ``free`` bytes and ``percent`` used, or the
    ``error`` that kept it from being read."""

    name: str
    free: int | None = None
    percent: float | None = None
    error: str | None = None


def pool_reading(config: Settings, run=None) -> Reading:
    """The ZFS pool's free bytes and capacity, over ssh (``run``:
    ``subprocess.run``, or a fake)."""
    run = run or subprocess.run
    name = f"{config.pool} on {config.host}"
    command = [
        "ssh",
        "-o",
        "BatchMode=yes",
        "-o",
        "ConnectTimeout=10",
        config.host,
        "zpool",
        "list",
        "-Hp",
        "-o",
        "free,cap",
        config.pool,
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
    """``zpool list -Hp -o free,cap``'s line: bytes free, percent used."""
    fields = output.split()
    try:
        return Reading(name, free=int(fields[0]), percent=float(fields[1].rstrip("%")))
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
        f"{lvl:<8} {reading.name}: {reading.free / GB:.0f} GB free, "
        f"{reading.percent:.0f} % used"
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
            f"hold under {c.hold_free / GB:.0f} GB free or at {c.hold_percent:g} % "
            f"used; critical under {c.critical_free / GB:.0f} GB: "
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


def note(entry: dict, at: str, text: str) -> None:
    entry.setdefault("notes", []).append({"at": at, "text": text})
