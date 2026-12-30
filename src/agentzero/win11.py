"""The second GPU: AgentZero jobs on the win11 VM (an RTX 4080 SUPER, passed
through to a Windows 11 VM on the same LAN), run from the Linux host, and
the runner that feeds it from the experiment queue (:mod:`agentzero.queue`).

**The VM.** Native Windows with uv, in the user's profile only (no admin):
the checkout ``C:\\Users\\cjr\\AgentZero`` with its venv, the corpus caches
under it, the sessions in ``C:\\Users\\cjr\\agentzero-data\\SalmonRun``.
Directory junctions ``C:\\home\\cjr\\Developing\\AgentZero`` and
``C:\\home\\cjr\\DropboxRemote\\SalmonRun`` point at those, so a command
line with Linux paths runs there unchanged (:data:`ROOTS`). It is reached
with ``ssh`` (:func:`host`, the LAN address: bulk copies avoid Tailscale),
whose default shell there is ``cmd.exe``; PowerShell reads its scripts
from stdin. Token training is 1.30x faster there than on the 4070 SUPER;
the studio's video decoding of Dropbox files, SAM2 and the studio itself
stay on Linux (``device: gpu:linux`` in the queue).

**A job** is a command line of the queue entry's ``command``, run in the
VM's checkout with its venv on PATH by a hidden ``cmd.exe`` that outlives
the ssh session (``scripts/win11/detach.ps1``: WMI ``Win32_Process.Create``;
``scripts/win11/job-env.cmd`` is the environment; both are copied to
``runs/win11/`` on the VM with each job, so its checkout may be at any
commit). Its script and log live in ``runs/win11/jobs/<id>.cmd`` and
``.log`` on both machines; ``runs/`` is never in git. Before it starts, the runner pushes the code (the committed
HEAD of :data:`CODE`, the checkout the runner runs from or the one
``--code`` names, as a git bundle of what the VM lacks; the VM's checkout
is left detached at it) and the data the command
reads (:func:`inputs_of`: every argument that is a file or folder here, an
``args.json`` beside a checkpoint, the stream pack beside ``--cache`` with
``--stream``, the corpus index with ``--corpus``; only the files missing
there or of another size or mtime go, as a tar stream; the sessions were
copied at the VM's setup and never change). Every minute it copies the
job's log and the ``metrics.jsonl`` and ``args.json`` of every ``--out``
folder back into the same places here, so the Pipeline's card reads them
as for a local run (``run_dir`` follows the stage that runs); when the job
ends it pulls the ``--out`` folders whole and marks the entry ``done`` (the
trainer's ``done;`` lines as the result) or ``failed`` (the exit code and
the log's last error). One job at a time.

**The runner** (``agentzero-win11 run``) loops: every 10 s it writes the
VM's GPU (``nvidia-smi``), its CPU, memory and ``C:`` to
``runs/win11/gpu.json`` (:func:`gpu_status`, what the Pipeline reads for
win11: name, utilization, memory, temperature, power and its limit, fan,
SM clock, P-state, its processes, ``cpu`` (``percent`` busy over the last
second, ``cores``: logical processors), ``memory`` (``used`` and
``total`` bytes), ``disk`` (``free`` and ``total`` bytes), the job and the
runner; the CPU and memory come from the same PowerShell as the disk,
about a second more, the load's own sampling); every minute it syncs the
running job or, idle, takes the next entry (``next --device gpu:win11
--take --host win11``: an entry with a ``command`` tagged ``gpu:win11`` or
``gpu``, in the user's order, marked running under the queue's lock so the
Linux runners never take the same one). ``runs/win11/HOLD`` pauses the
taking (a running job goes on); a start request beside it,
``runs/win11/START`` (:data:`REQUEST`, written by ``agentzero-queue
launch``: the Pipeline's Start), names one entry, which the runner takes at
its next look while idle, held or not, and nothing else while held (the
request is used up either way, and why it was not taken is noted on the
entry). A STOP left in a job's ``--out`` folders on the VM is deleted
before it starts, and an entry marked ``stopping`` (``agentzero-queue
stop``: the Pipeline's Pause) is closed as ``paused`` when its job ends,
not done or failed. The storage guard pauses the taking too
(:mod:`agentzero.space`): the Proxmox pool or this host's disk low, or the
VM's ``C:`` under 50 GB, checked before each entry is taken and again
before its data is pushed (an entry taken meanwhile goes back to
``queued``); the reason is ``runner.space`` in gpu.json; ``runs/win11/runner.pid`` is its pid (kill
it to stop; the job on the VM goes on and the next runner adopts it from
``runs/win11/jobs/<id>.pid``). The studio's recording watchdog does not
apply: the 4080 SUPER is not the studio's GPU (its NVENC and preview use
the 4070 SUPER), and the runner's own work here is ssh and tar, niced.

Usage::

    agentzero-win11 run [--queue FILE] [--owner NAME] [--once] [--code DIR]
    agentzero-win11 gpu                       the VM's GPU, CPU, memory and C:, and runs/win11/gpu.json
    agentzero-win11 push-code                 this checkout's HEAD onto the VM
    agentzero-win11 push PATH...              files or folders, the missing or changed ones
    agentzero-win11 pull DIR...               folders of the VM's checkout back here
    agentzero-win11 start ID -- COMMAND...    a job outside the queue; prints its pid
    agentzero-win11 status ID                 running or exited, the log's last lines
    agentzero-win11 log ID [N]                the last N lines of its log
    agentzero-win11 cancel ID                 kill its process tree (and fail its entry)
"""

import argparse
import contextlib
import functools
import json
import os
import re
import shlex
import shutil
import signal
import subprocess
import tempfile
import time
from datetime import datetime
from pathlib import Path

from agentzero import queue, space
from agentzero.corpus.youtube import setting

HOST_VAR = "AGENTZERO_WIN11_HOST"
"""The variable naming the VM for ssh, ``user@address`` with its LAN address
(``ssh win11`` goes over Tailscale), in the environment or the env file
(:func:`agentzero.corpus.youtube.env_file`)."""

NAME = "win11"
"""The host's name in the queue (``host``, ``device: gpu:win11``)."""

VM_HOME = "C:\\Users\\cjr"
VM_CHECKOUT = VM_HOME + "\\AgentZero"

NOISE = ("post-quantum", "store now", "openssh.com/pq")
"""ssh's warnings on stderr that are not errors."""

CORPUS_INDEX = Path("/home/cjr/DropboxRemote/SalmonRun/TopPlayers/segments.jsonl")
"""What ``--corpus`` reads (``agentzero.policy.corpus.CORPUS``, whose
module needs torch; ``--corpus-dir`` names another folder)."""

GPU_EVERY = 10
"""Seconds between GPU readings."""

SYNC_EVERY = 60
"""Seconds between a job's syncs, and between looks at the queue."""

MTIME_TOLERANCE = 2.0
"""Seconds of mtime difference a copied file may show."""

REQUEST = "START"
"""A start request, ``win11/START`` beside the queue (beside ``HOLD``):
JSON with the entry's ``id``, when it was asked (``at``) and who asked
(``by``)."""


class RemoteError(Exception):
    """ssh, or what it ran, failed."""


@functools.cache
def root() -> Path:
    """The main checkout: ``runs/`` and ``.cache/`` live there (a worktree's
    are the same folders)."""
    return queue.default_path().parent.parent


PACKAGE = Path(__file__).resolve().parents[2]
"""The checkout this module runs from: its ``scripts/win11`` go to the VM."""

CODE = Path(os.environ.get("AGENTZERO_WIN11_CODE") or PACKAGE)
"""The checkout whose committed HEAD the VM runs (``run --code``): this one,
or a worktree whose branch has what the queued commands need."""


def roots() -> dict[Path, str]:
    """The Linux folders the VM holds a copy of, and where (the
    ``C:\\home\\cjr`` junctions point there too)."""
    return {
        root(): VM_CHECKOUT,
        Path("/home/cjr/DropboxRemote/SalmonRun"): VM_HOME
        + "\\agentzero-data\\SalmonRun",
    }


def state_dir() -> Path:
    return root() / "runs" / NAME


def now() -> str:
    return datetime.now().astimezone().isoformat(timespec="seconds")


def unresolved(path: Path) -> Path:
    """``path`` with the target of one of the checkout's links (``runs``
    and ``.cache``: on 2026-09-30 ``runs`` became a link to a folder outside
    the snapshotted /home) put back as the link, so a resolved path is
    under :func:`root` again."""
    for name in ("runs", ".cache"):
        link = root() / name
        if link.is_symlink():
            target = link.resolve()
            if path == target or target in path.parents:
                return link / path.relative_to(target)
    return path


def vm_path(path: Path) -> str:
    """Where ``path`` (absolute, under a synced root) is on the VM."""
    path = unresolved(path)
    for here, there in roots().items():
        if path == here or here in path.parents:
            rel = path.relative_to(here)
            return there + ("\\" + str(rel).replace("/", "\\") if rel.parts else "")
    raise ValueError(f"{path} is not under a folder the VM holds")


def vm_relative(path: Path) -> str:
    """``path`` relative to the VM's checkout, with forward slashes (tar's
    member names)."""
    return unresolved(path.resolve()).relative_to(root()).as_posix()


# ssh


def host(env=None, file: Path | None = None) -> str:
    """The VM for ssh (:data:`HOST_VAR`); a RuntimeError naming the variable
    when it is not set."""
    found = setting(HOST_VAR, env, file)
    if not found:
        raise RuntimeError(
            f"no VM: set {HOST_VAR} to its ssh destination (user@address), in the "
            "environment or the env file ($PROCON_ENV, else ~/.config/procon/env)"
        )
    return found


def ssh_command() -> list[str]:
    state_dir().mkdir(parents=True, exist_ok=True)
    return [
        "ssh",
        "-o",
        "BatchMode=yes",
        "-o",
        "ConnectTimeout=15",
        "-o",
        "ControlMaster=auto",
        "-o",
        f"ControlPath={state_dir()}/ssh-%C",
        "-o",
        "ControlPersist=120",
        host(),
    ]


def errors(stderr: bytes) -> str:
    lines = stderr.decode(errors="replace").replace("\r", "").splitlines()
    return "\n".join(line for line in lines if not any(n in line for n in NOISE))


# A status query takes two seconds; one that hung on the shared connection on
# 2026-12-30 held the runner, and with it every start, under the hour a job's
# commands may take
STATUS_WITHIN = 30


def remote(
    command: str,
    stdin: bytes | None = None,
    check: bool = True,
    within: float = 3600,
) -> str:
    """Run ``command`` on the VM (cmd.exe) and give its output; ended when it
    takes more than ``within`` seconds (``subprocess.TimeoutExpired``)."""
    result = subprocess.run(
        ssh_command() + [command],
        input=stdin,
        capture_output=True,
        timeout=within,
        check=False,
    )
    if check and result.returncode:
        raise RemoteError(
            f"{command[:100]}: exit {result.returncode}: "
            f"{errors(result.stderr)[-800:] or result.stdout[-800:].decode(errors='replace')}"
        )
    return result.stdout.decode(errors="replace").replace("\r", "")


def powershell(script: str) -> str:
    """Run a PowerShell script on the VM (read from stdin: no quoting; the
    ``exit`` makes it run a script of several lines)."""
    return remote(
        "powershell -NoProfile -Command -", stdin=f"{script}\nexit\n".encode()
    )


# copying


def listing(paths: list[Path]) -> dict[Path, tuple[int, float]]:
    """The files under ``paths`` (files or folders here) as the VM has
    them: size and mtime (Unix seconds), by their path here."""
    if not paths:
        return {}
    quoted = ", ".join("'" + vm_path(p).replace("'", "''") + "'" for p in paths)
    script = f"""
foreach ($p in @({quoted})) {{
  if (Test-Path -LiteralPath $p -PathType Leaf) {{ $items = @(Get-Item -LiteralPath $p) }}
  elseif (Test-Path -LiteralPath $p -PathType Container) {{
    $items = Get-ChildItem -LiteralPath $p -Recurse -File
  }} else {{ $items = @() }}
  foreach ($f in $items) {{ "$($f.Length)|$($f.LastWriteTimeUtc.Ticks)|$($f.FullName)" }}
}}
"""
    found = {}
    by_vm = {vm_path(here).lower(): here for here in roots()}
    for line in powershell(script).splitlines():
        size, ticks, full = line.split("|", 2)
        for prefix, here in by_vm.items():
            if full.lower().startswith(prefix + "\\"):
                rel = full[len(prefix) + 1 :].replace("\\", "/")
                unix = (int(ticks) - 621355968000000000) / 1e7
                found[here / rel] = (int(size), unix)
                break
    return found


def local_files(paths: list[Path]) -> list[Path]:
    files = []
    for path in paths:
        if path.is_file():
            files.append(path)
        elif path.is_dir():
            for parent, _, names in os.walk(path):
                files.extend(Path(parent) / name for name in names)
    return files


def stale(paths: list[Path]) -> list[Path]:
    """The files under ``paths`` the VM lacks, or has with another size or
    mtime."""
    there = listing(paths)
    wanted = []
    for file in local_files(paths):
        st = file.stat()
        have = there.get(file)
        if (
            have is None
            or have[0] != st.st_size
            or abs(have[1] - st.st_mtime) > MTIME_TOLERANCE
        ):
            wanted.append(file)
    return wanted


def push(paths: list[Path]) -> tuple[int, int]:
    """Copy the files under ``paths`` the VM lacks (:func:`stale`) there, as
    a tar stream per root; the files and bytes sent."""
    files = stale([unresolved(p.resolve()) for p in paths])
    total = 0
    for here, there in roots().items():
        mine = [f for f in files if here in f.parents]
        if not mine:
            continue
        with tempfile.NamedTemporaryFile("w", suffix=".list", delete=False) as names:
            names.write("".join(f"{f.relative_to(here)}\n" for f in mine))
        try:
            tar = subprocess.Popen(
                ["tar", "-cf", "-", "-C", str(here), "-T", names.name],
                stdout=subprocess.PIPE,
            )
            result = subprocess.run(
                ssh_command() + [f'tar -xf - -C "{there}"'],
                stdin=tar.stdout,
                capture_output=True,
                check=False,
            )
            tar.stdout.close()
            if tar.wait() or result.returncode:
                raise RemoteError(f"copying to {there}: {errors(result.stderr)[-800:]}")
        finally:
            os.unlink(names.name)
        total += sum(f.stat().st_size for f in mine)
    return len(files), total


def pull(dirs: list[Path]) -> list[Path]:
    """Copy folders of the VM's checkout back here, whole (their files
    replace ours); the folders it had."""
    dirs = [unresolved(d.resolve()) for d in dirs]
    there = listing(dirs)
    found = [d for d in dirs if any(d in f.parents for f in there)]
    if not found:
        return []
    members = " ".join(f'"{vm_relative(d)}"' for d in found)
    ssh = subprocess.Popen(
        ssh_command() + [f'tar -cf - -C "{VM_CHECKOUT}" {members}'],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    tar = subprocess.run(
        ["tar", "-xf", "-", "-C", str(root())], stdin=ssh.stdout, check=False
    )
    ssh.stdout.close()
    err = errors(ssh.stderr.read())
    if ssh.wait() or tar.returncode:
        raise RemoteError(f"pulling {members}: {err[-800:]}")
    return found


def push_code() -> str:
    """Put :data:`CODE`'s committed HEAD on the VM (a bundle of the commits
    it lacks; its checkout detached there); one line on what happened."""
    git = ["git", "-C", str(CODE)]
    head = subprocess.run(
        git + ["rev-parse", "HEAD"], capture_output=True, text=True, check=True
    ).stdout.strip()
    dirty = subprocess.run(
        git + ["status", "--porcelain", "--untracked-files=no"],
        capture_output=True,
        text=True,
        check=False,
    ).stdout.strip()
    theirs = remote(f'cd /d "{VM_CHECKOUT}" && git rev-parse HEAD').strip()
    if theirs == head:
        return f"code at {head[:10]} already" + (
            " (uncommitted changes stay here)" if dirty else ""
        )
    known = (
        subprocess.run(
            git + ["merge-base", "--is-ancestor", theirs, head],
            capture_output=True,
            check=False,
        ).returncode
        == 0
    )
    state_dir().mkdir(parents=True, exist_ok=True)
    bundle = state_dir() / "push.bundle"
    subprocess.run(
        git
        + [
            "bundle",
            "create",
            "-q",
            str(bundle),
            f"{theirs}..HEAD" if known else "HEAD",
        ],
        check=True,
    )
    push([bundle])
    there = vm_path(bundle)
    out = remote(
        f'cd /d "{VM_CHECKOUT}" && git fetch -q "{there}" HEAD'
        " && git checkout -q --detach FETCH_HEAD && git log --oneline -1"
    ).strip()
    return f"code {theirs[:10]} -> {out}" + (
        " (uncommitted changes stay here)" if dirty else ""
    )


# jobs


def job_dir() -> Path:
    return state_dir() / "jobs"


def job_script(command: str) -> str:
    """A job's ``.cmd``: the environment, the command, the exit line."""
    return (
        "@echo off\r\n"
        f'call "{VM_CHECKOUT}\\runs\\{NAME}\\job-env.cmd"\r\n'
        f"{command}\r\n"
        "echo == exit %errorlevel% %date% %time%\r\n"
    )


def start_job(job_id: str, command: str) -> int:
    """Start ``command`` on the VM as job ``job_id``; its cmd.exe's pid."""
    job_dir().mkdir(parents=True, exist_ok=True)
    script = job_dir() / f"{job_id}.cmd"
    script.write_text(job_script(command), newline="")
    # The VM-side scripts go along, so the VM's checkout may be at any commit
    helpers = []
    for name in ("job-env.cmd", "detach.ps1"):
        helpers.append(state_dir() / name)
        shutil.copy2(PACKAGE / "scripts" / NAME / name, helpers[-1])
    push([script, *helpers])
    for name in (f"{job_id}.log", f"{job_id}.pid"):
        (job_dir() / name).unlink(missing_ok=True)
    cmd, log = vm_path(script), vm_path(job_dir() / f"{job_id}.log")
    remote(f'del /q "{log}" 2>nul & echo.')
    out = remote(
        f'powershell -NoProfile -ExecutionPolicy Bypass -File "{vm_path(state_dir() / "detach.ps1")}"'
        f' -Command "{cmd}" -Log "{log}"'
    ).strip()
    if not out.isdigit():
        raise RemoteError(f"detach.ps1 gave no pid: {out[-300:]}")
    (job_dir() / f"{job_id}.pid").write_text(out + "\n")
    return int(out)


def job_pid(job_id: str) -> int | None:
    try:
        return int((job_dir() / f"{job_id}.pid").read_text().strip())
    except OSError, ValueError:
        return None


EXIT_LINE = re.compile(r"^== exit (-?\d+)")


def parse_state(output: str) -> tuple[bool, int | None, list[str]]:
    """What :func:`job_state`'s script printed: whether the process is
    alive, the exit code from the log's ``== exit N`` line, and the log's
    last lines."""
    tail, _, alive = output.rpartition("--alive--")
    lines = [line for line in tail.splitlines() if line.strip()]
    code = None
    for line in reversed(lines):
        if match := EXIT_LINE.match(line):
            code = int(match.group(1))
            break
    return alive.strip().lower() == "true", code, lines


def job_state(job_id: str) -> tuple[bool, int | None, list[str]]:
    """Whether the job's process is alive, its exit code once its log has
    the exit line, and the log's last lines."""
    log = vm_path(job_dir() / f"{job_id}.log")
    pid = job_pid(job_id) or 0
    script = f"""
Get-Content -LiteralPath '{log}' -Tail 15 -ErrorAction SilentlyContinue
'--alive--'
[bool](Get-Process -Id {pid} -ErrorAction SilentlyContinue)
"""
    return parse_state(powershell(script))


def sync_job(job_id: str, out_dirs: list[Path]) -> None:
    """Copy the job's log and its run folders' ``metrics.jsonl`` and
    ``args.json`` (those that exist) into the same places here."""
    members = [f"runs/{NAME}/jobs/{job_id}.log"]
    for out in out_dirs:
        members += [f"{vm_relative(out)}/{n}" for n in ("metrics.jsonl", "args.json")]
    quoted = " ".join(f'"{m}"' for m in members)
    ssh = subprocess.Popen(
        ssh_command() + [f'tar -cf - -C "{VM_CHECKOUT}" {quoted} 2>nul'],
        stdout=subprocess.PIPE,
    )
    subprocess.run(
        ["tar", "-xf", "-", "-C", str(root())], stdin=ssh.stdout, check=False
    )
    ssh.stdout.close()
    ssh.wait()


def cancel_job(job_id: str) -> str:
    pid = job_pid(job_id)
    if not pid:
        raise SystemExit(f"no pid for {job_id} in {job_dir()}")
    return remote(f"taskkill /PID {pid} /T /F", check=False).strip()


# commands


def out_dirs_of(command: str, base: Path | None = None) -> list[Path]:
    """The ``--out`` folders of a command, absolute (relative to ``base``,
    the checkout), in its order."""
    base = base or root()
    args = shlex.split(command)
    return [base / args[i + 1] for i, a in enumerate(args[:-1]) if a == "--out"]


def inputs_of(command: str, base: Path | None = None) -> list[Path]:
    """What a command reads that lives here (see the module docs), to
    copy to the VM before it runs: the ``--out`` folders are its outputs
    and stay."""
    base = base or root()
    args = shlex.split(command)
    holders = {unresolved(here.resolve()) for here in roots()} | {base.resolve()}

    def held(path: Path) -> bool:
        return any(h == path or h in path.parents for h in holders)

    found: list[Path] = []

    def add(path: Path) -> None:
        path = unresolved(path.resolve())
        if path.exists() and held(path) and path not in found:
            found.append(path)
            if path.is_file() and (path.parent / "args.json").is_file():
                add(path.parent / "args.json")

    skip = False
    for i, arg in enumerate(args):
        if skip:
            skip = False
            continue
        if arg == "--out":
            skip = True
            continue
        value = arg.split("=", 1)[1] if arg.startswith("--") and "=" in arg else arg
        if value.startswith("-") or value in ("&&", "||", ";"):
            continue
        add(Path(value) if value.startswith("/") else base / value)
    if "--stream" in args and "--cache" in args:
        cache = base / args[args.index("--cache") + 1]
        add(cache.parent / f"stream-{cache.name}")
    if "--corpus" in args:
        index = CORPUS_INDEX
        if "--corpus-dir" in args:
            index = Path(args[args.index("--corpus-dir") + 1]) / "segments.jsonl"
        add(index)
    return found


# the GPU


def parse_gpu(output: str) -> dict:
    """nvidia-smi's two CSV parts (the GPU, then ``--apps--`` and its
    compute processes), then PowerShell's (``--disk--``, ``--cpu--``,
    ``--memory--``), as the ``gpu``, ``processes`` (the python processes,
    and any whose memory is known), ``disk``, ``cpu`` and ``memory`` of
    gpu.json; a part missing is None (an older answer)."""
    gpu_part, _, apps_part = output.partition("--apps--")
    rows = gpu_part.strip().splitlines()
    fields = [f.strip() for f in rows[-1].split(",")] if rows else []
    name, util, used, total, temp, power, limit, fan, clock, pstate = (
        fields + [""] * 10
    )[:10]

    def number(text: str) -> float | None:
        try:
            return float(text)
        except ValueError:
            return None

    apps_part, _, host_part = apps_part.partition("--disk--")
    disk_part, _, host_part = host_part.partition("--cpu--")
    cpu_part, _, memory_part = host_part.partition("--memory--")
    processes = []
    for line in apps_part.strip().splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) < 3 or not parts[0].isdigit():
            continue
        app, memory = parts[1].rsplit("\\", 1)[-1], number(parts[2])
        # Windows lists every app that touches the GPU, its memory unknown
        # (WDDM): keep the python processes and any with a figure
        if memory is not None or app.lower().startswith("python"):
            processes.append({"pid": int(parts[0]), "name": app, "memory_mib": memory})
    return {
        "gpu": {
            "name": name,
            "utilization_percent": number(util),
            "memory_used_mib": number(used),
            "memory_total_mib": number(total),
            "temperature_c": number(temp),
            "power_w": number(power),
            "power_limit_w": number(limit),
            "fan_percent": number(fan),
            "sm_clock_mhz": number(clock),
            "pstate": pstate if pstate.startswith("P") else None,
        },
        "processes": processes,
        "disk": parse_disk(disk_part),
        "cpu": parse_cpu(cpu_part),
        "memory": parse_memory(memory_part),
    }


def parse_disk(output: str) -> dict | None:
    """``Get-PSDrive C``'s free and used bytes (one line, space-separated)
    as ``{free, total}``, or None."""
    fields = output.split()
    try:
        free, used = int(fields[0]), int(fields[1])
    except IndexError, ValueError:
        return None
    return {"free": free, "total": free + used}


def parse_cpu(output: str) -> dict | None:
    """``Win32_Processor``'s load (%, over the last second, the mean of its
    sockets) and logical processors (one line, space-separated) as
    ``{percent, cores}``, or None (also when Windows gives no load)."""
    fields = output.split()
    if len(fields) != 2:
        return None
    try:
        return {"percent": float(fields[0]), "cores": int(fields[1])}
    except ValueError:
        return None


def parse_memory(output: str) -> dict | None:
    """``Win32_OperatingSystem``'s visible and free physical memory, in KiB
    (one line, space-separated), as ``{used, total}`` bytes, or None."""
    fields = output.split()
    try:
        total, free = int(fields[0]) * 1024, int(fields[1]) * 1024
    except IndexError, ValueError:
        return None
    return {"used": total - free, "total": total} if total > 0 else None


def gpu_status() -> dict:
    """The VM's GPU, CPU, memory and ``C:`` now, from nvidia-smi and one
    PowerShell over ssh (``ok`` false with the error when it cannot be
    asked)."""
    query = (
        "nvidia-smi --query-gpu=name,utilization.gpu,memory.used,memory.total,"
        "temperature.gpu,power.draw,power.limit,fan.speed,clocks.sm,pstate"
        " --format=csv,noheader,nounits"
        " & echo --apps-- & nvidia-smi --query-compute-apps=pid,process_name,"
        "used_memory --format=csv,noheader,nounits"
        " & echo --disk-- & powershell -NoProfile -Command"
        " \"$d = Get-PSDrive C; [string]$d.Free + ' ' + [string]$d.Used;"
        " '--cpu--'; $p = @(Get-CimInstance Win32_Processor);"
        " [string]($p | Measure-Object LoadPercentage -Average).Average + ' '"
        " + [string]($p | Measure-Object NumberOfLogicalProcessors -Sum).Sum;"
        " '--memory--'; $o = Get-CimInstance Win32_OperatingSystem;"
        " [string]$o.TotalVisibleMemorySize + ' ' + [string]$o.FreePhysicalMemory\""
    )
    try:
        doc = parse_gpu(remote(query, within=STATUS_WITHIN))
    except (RemoteError, subprocess.SubprocessError, IndexError) as e:
        return {"host": NAME, "at": now(), "ok": False, "error": str(e)[:300]}
    return {"host": NAME, "at": now(), "ok": True} | doc


def write_json(path: Path, doc: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(doc, indent=2) + "\n")
    os.replace(tmp, path)


def request_path(queue_file: Path) -> Path:
    """Where the start request for the runner of ``queue_file`` lives
    (:data:`REQUEST`)."""
    return queue_file.parent / NAME / REQUEST


def read_request(queue_file: Path) -> dict | None:
    """The start request waiting for the runner, None without one (or one
    that does not read)."""
    try:
        doc = json.loads(request_path(queue_file).read_text())
    except OSError, ValueError:
        return None
    return doc if isinstance(doc, dict) and doc.get("id") else None


def write_request(queue_file: Path, doc: dict) -> None:
    """Ask the runner to take the entry ``doc`` names at its next look."""
    write_json(request_path(queue_file), doc)


def request_refusal(doc: dict, entry: dict | None) -> str | None:
    """Why the runner cannot take a requested entry now, None when it can:
    waiting (queued or paused), with a command, for this GPU, and waiting
    for no other entry."""
    if entry is None:
        return "it is no longer in the queue"
    if queue.status(entry) not in queue.WAITING:
        return f"it is {queue.status(entry)}"
    if not entry.get("command"):
        return "it has no command"
    if not queue.fits(entry.get("device"), f"gpu:{NAME}"):
        return f"its device {entry.get('device')} is not this GPU's"
    if held := queue.waits_for(doc, entry):
        return f"it waits for {', '.join(held)}"
    return None


# the runner


class Runner:
    """The loop of the module docs, on one queue file."""

    def __init__(self, queue_file: Path, owner: str | None, once: bool) -> None:
        self.queue_file = queue_file
        self.owner = owner
        self.once = once
        self.job: dict | None = None
        self.stopping = False
        self.held = False
        self.disk: dict | None = None
        self.space_said: str | None = None
        self.log_file = state_dir() / "runner.log"

    def log(self, text: str) -> None:
        line = f"== {datetime.now().astimezone():%F %T} {text}"
        print(line, flush=True)
        with self.log_file.open("a") as f:
            f.write(line + "\n")

    def edit(self, job_id: str, **fields) -> None:
        """Change an entry's fields under the lock (None removes one)."""
        with queue.locked(self.queue_file):
            doc = queue.load(self.queue_file)
            entry = next((e for e in doc["entries"] if e.get("id") == job_id), None)
            if entry is None:
                self.log(f"{job_id} is no longer in the queue")
                return
            for key, value in fields.items():
                if value is None:
                    entry.pop(key, None)
                else:
                    entry[key] = value
            queue.save(self.queue_file, doc)

    def entry(self, job_id: str) -> dict | None:
        doc = queue.load(self.queue_file)
        return next((e for e in doc["entries"] if e.get("id") == job_id), None)

    def note(self, job_id: str | None, text: str) -> None:
        """Log ``text`` and note it on the entry, if it is there."""
        self.log(f"{job_id}: {text}")
        with queue.locked(self.queue_file):
            doc = queue.load(self.queue_file)
            entry = next((e for e in doc["entries"] if e.get("id") == job_id), None)
            if entry is not None:
                entry.setdefault("notes", []).append({"at": now(), "text": text})
                queue.save(self.queue_file, doc)

    def take_next(self) -> dict | None:
        with queue.locked(self.queue_file):
            doc = queue.load(self.queue_file)
            entry = queue.next_entry(doc, self.owner, f"gpu:{NAME}")
            if entry is None:
                return None
            queue.take(entry, NAME)
            queue.save(self.queue_file, doc)
            return dict(entry)

    def take_requested(self) -> tuple[dict, str] | None:
        """The entry the start request names (:data:`REQUEST`), taken even
        while ``HOLD`` holds the rest, with its status before; the request
        is used up whether it is taken or not (why not is noted)."""
        path = request_path(self.queue_file)
        if not path.exists():
            return None
        request = read_request(self.queue_file) or {}
        path.unlink(missing_ok=True)
        job_id = request.get("id")
        by = request.get("by") or "by a request"
        if held := self.space_hold():
            self.note(job_id, f"start request {by} dropped: {held}")
            return None
        with queue.locked(self.queue_file):
            doc = queue.load(self.queue_file)
            entry = next((e for e in doc["entries"] if e.get("id") == job_id), None)
            why = request_refusal(doc, entry)
            if why is None:
                was = queue.status(entry)
                queue.take(entry, NAME)
                for field in ("result_summary", "stopping"):
                    entry.pop(field, None)
                queue.save(self.queue_file, doc)
                taken = dict(entry)
        if why is not None:
            self.note(job_id, f"start request {by} dropped: {why}")
            return None
        held = " (held for the rest)" if (state_dir() / "HOLD").exists() else ""
        self.log(f"start request {by}: take {job_id}{held}")
        return taken, was

    def space_hold(self) -> str | None:
        """Why the storage guard holds (:mod:`agentzero.space`: the pool,
        this host, the VM's ``C:``), or None; a change is logged, and a
        reading that failed loudly."""
        found = space.check(self.queue_file)
        reason = found.reason() if found.held else None
        reason = reason or space.vm_disk_reason(self.disk, found.config)
        said = reason or (f"WARNING: {found.reason()}" if found.unknown else None)
        if said != self.space_said:
            self.log(f"held: {said}" if reason else (said or "storage ok"))
        self.space_said = said
        return reason

    def launch(self, entry: dict, was: str = "queued") -> dict | None:
        """Push the code and the command's inputs, start it, record it;
        ``was``: its status before it was taken, which a storage hold
        puts back (a paused one stays this host's)."""
        job_id, command = entry["id"], entry["command"]
        self.log(f"take {job_id}: {command}")
        try:
            self.log(push_code())
            if held := self.space_hold():
                self.log(f"{job_id} goes back to the queue: {held}")
                self.edit(
                    job_id,
                    status=was,
                    started=None,
                    host=NAME if was == "paused" else None,
                )
                return None
            started = time.time()
            files, size = push(inputs_of(command))
            if files:
                self.log(
                    f"pushed {files} files, {size / 1e9:.2f} GB in "
                    f"{time.time() - started:.0f} s"
                )
            else:
                self.log("data up to date")
            # A STOP left in its run folders (a stop of the run before)
            # would end it at its first check
            stale = " ".join(
                f'"{vm_path(out / "STOP")}"' for out in out_dirs_of(command)
            )
            if stale:
                remote(f"del /q {stale} 2>nul & echo.")
            pid = start_job(job_id, command)
        except (RemoteError, subprocess.SubprocessError, OSError, ValueError) as e:
            self.log(f"{job_id} could not start: {e}")
            self.edit(
                job_id,
                status="failed",
                ended=now(),
                result_summary=f"could not start on {NAME}: {str(e)[:200]}",
                next_step=f"look at {self.log_file}",
            )
            return None
        out_dirs = out_dirs_of(command)
        log = job_dir() / f"{job_id}.log"
        self.edit(
            job_id,
            host_pid=pid,
            log=str(log),
            run_dir=str(out_dirs[0]) if out_dirs else None,
        )
        self.log(f"{job_id} runs on {NAME} as pid {pid}")
        return {"id": job_id, "pid": pid, "out_dirs": out_dirs, "started": time.time()}

    def adopt(self) -> dict | None:
        """A job a previous runner left running on the VM."""
        doc = queue.load(self.queue_file)
        for entry in doc["entries"]:
            if queue.status(entry) != "running" or entry.get("host") != NAME:
                continue
            pid = job_pid(entry["id"])
            if pid is None:
                self.log(f"{entry['id']} was running here but its pid is unknown")
                self.edit(
                    entry["id"],
                    status="failed",
                    ended=now(),
                    result_summary="the runner restarted without the job's pid",
                    next_step="queue it again (edit --status queued)",
                )
                continue
            self.log(f"adopt {entry['id']} (pid {pid})")
            return {
                "id": entry["id"],
                "pid": pid,
                "out_dirs": out_dirs_of(entry.get("command", "")),
                "started": time.time(),
            }
        return None

    def sync(self) -> None:
        """Copy the running job's progress here; move ``run_dir`` to the
        stage that runs."""
        job = self.job
        sync_job(job["id"], job["out_dirs"])
        current = None
        for out in job["out_dirs"]:
            metrics = out / "metrics.jsonl"
            if metrics.is_file() and metrics.stat().st_mtime >= job["started"] - 60:
                current = out
        entry = self.entry(job["id"])
        if current and entry and entry.get("run_dir") != str(current):
            self.edit(job["id"], run_dir=str(current))

    def finish(self, exit_code: int | None, lines: list[str]) -> None:
        """The job ended: pull its folders, close its entry."""
        job = self.job
        self.job = None
        pulled = []
        try:
            sync_job(job["id"], job["out_dirs"])
            pulled = pull(job["out_dirs"])
        except (RemoteError, subprocess.SubprocessError) as e:
            self.log(f"{job['id']}: pulling its folders failed: {e}")
        entry = self.entry(job["id"])
        if entry is None or queue.status(entry) != "running":
            self.log(
                f"{job['id']} ended (exit {exit_code}); its entry was closed elsewhere"
            )
            return
        if entry.get("stopping"):
            # A pause asked for its end: it waits to go on from its save
            said = next(
                (line for line in reversed(lines) if not EXIT_LINE.match(line)), ""
            )
            self.edit(
                job["id"],
                status="paused",
                stopping=None,
                result_summary=said[:300] or None,
            )
            self.log(
                f"{job['id']} ended (exit {exit_code}); paused, as its stop asked; "
                f"pulled {len(pulled)} folders"
            )
            return
        doc = queue.load(self.queue_file)
        then = [e["id"] for e in doc["entries"] if job["id"] in (e.get("after") or [])]
        if exit_code == 0:
            result = "; ".join(results(lines)) or (lines[-2] if len(lines) > 1 else "")
            self.edit(
                job["id"],
                status="done",
                ended=now(),
                result_summary=result[:300],
                next_step=(
                    f"{', '.join(then)} (queued after it)"
                    if then
                    else f"look at {', '.join(str(p) for p in pulled) or 'its log'}"
                ),
            )
        else:
            error = next(
                (
                    line
                    for line in reversed(lines)
                    if re.search(r"Error|error|Traceback", line)
                    and not EXIT_LINE.match(line)
                ),
                lines[-2] if len(lines) > 1 else "",
            )
            self.edit(
                job["id"],
                status="failed",
                ended=now(),
                result_summary=(
                    f"exit {exit_code}: {error}"
                    if exit_code is not None
                    else f"gone without an exit line: {error}"
                )[:300],
                next_step=f"look at {job_dir() / (job['id'] + '.log')}",
            )
        self.log(
            f"{job['id']} ended (exit {exit_code}); pulled {len(pulled)} folders; "
            f"{'then ' + ', '.join(then) if then else 'nothing waits for it'}"
        )

    def status_file(self) -> None:
        doc = gpu_status()
        if doc.get("ok"):
            self.disk = doc.get("disk")
        doc["job"] = (
            {"id": self.job["id"], "host_pid": self.job["pid"]} if self.job else None
        )
        doc["runner"] = {
            "pid": os.getpid(),
            "hold": (state_dir() / "HOLD").exists(),
            "space": self.space_said,
        }
        write_json(state_dir() / "gpu.json", doc)

    def stop(self, *_) -> None:
        self.stopping = True

    def run(self) -> None:
        vm = host()
        pid_file = state_dir() / "runner.pid"
        state_dir().mkdir(parents=True, exist_ok=True)
        with contextlib.suppress(OSError, ValueError):
            other = int(pid_file.read_text())
            os.kill(other, 0)
            raise SystemExit(f"a runner is up already (pid {other}, {pid_file})")
        pid_file.write_text(f"{os.getpid()}\n")
        with contextlib.suppress(OSError):
            os.nice(10)
        signal.signal(signal.SIGTERM, self.stop)
        signal.signal(signal.SIGINT, self.stop)
        self.log(
            f"runner starts: queue {self.queue_file}, host {vm}, code {CODE}"
            + (f", owner {self.owner}" if self.owner else "")
        )
        taken = 0
        try:
            self.job = self.adopt()
            last_look = 0.0
            while not self.stopping:
                self.status_file()
                if time.time() - last_look >= SYNC_EVERY:
                    last_look = time.time()
                    if self.job:
                        try:
                            self.sync()
                            alive, code_, lines = job_state(self.job["id"])
                        except (RemoteError, subprocess.SubprocessError) as e:
                            self.log(f"{self.job['id']}: sync failed: {e}")
                        else:
                            if code_ is not None or not alive:
                                self.finish(code_, lines)
                    elif requested := self.take_requested():
                        taken += 1
                        self.job = self.launch(*requested)
                        last_look = 0.0
                    elif (state_dir() / "HOLD").exists():
                        if not self.held:
                            self.log("held (HOLD)")
                        self.held = True
                    else:
                        if self.held:
                            self.log("released")
                        self.held = False
                        if self.once and taken:
                            break
                        entry = None if self.space_hold() else self.take_next()
                        if entry:
                            taken += 1
                            self.job = self.launch(entry)
                            last_look = 0.0
                time.sleep(GPU_EVERY)
        finally:
            pid_file.unlink(missing_ok=True)
            self.log(
                "runner stops"
                + (
                    f" ({self.job['id']} goes on; the next runner adopts it)"
                    if self.job
                    else ""
                )
            )


DONE_LINE = re.compile(r"^done; best validation loss ([\d.]+) \(step (\d+)\); (\S+)")


def results(lines: list[str]) -> list[str]:
    """The trainer's ``done;`` lines as short results, one per stage."""
    found = []
    for line in lines:
        if match := DONE_LINE.match(line):
            name = match.group(3).replace("\\", "/").rstrip("/").rsplit("/", 1)[-1]
            found.append(
                f"{name}: best val loss {match.group(1)} at step {match.group(2)}"
            )
    return found


# command line


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        prog="agentzero-win11", description="AgentZero jobs on the win11 VM."
    )
    commands = parser.add_subparsers(dest="command", required=True)
    run = commands.add_parser("run", help="the runner on the queue")
    run.add_argument("--queue", type=Path, help="the queue file (runs/queue.json)")
    run.add_argument("--owner", help="take only this owner's entries")
    run.add_argument("--once", action="store_true", help="one job, then stop")
    run.add_argument(
        "--code", type=Path, help="the checkout whose HEAD the VM runs (this one)"
    )
    commands.add_parser("gpu", help="the VM's GPU, CPU, memory and C: now")
    commands.add_parser("push-code", help="this checkout's HEAD onto the VM")
    commands.add_parser("push", help="files or folders onto the VM").add_argument(
        "paths", nargs="+", type=Path, help="relative to the checkout, or absolute"
    )
    commands.add_parser("pull", help="folders of the VM's checkout back").add_argument(
        "dirs", nargs="+", type=Path, help="relative to the checkout, or absolute"
    )
    start = commands.add_parser("start", help="a job outside the queue")
    start.add_argument("id")
    start.add_argument("words", nargs=argparse.REMAINDER, help="-- COMMAND...")
    for name, what in (
        ("status", "running or exited, the log's last lines"),
        ("cancel", "kill the job's process tree"),
    ):
        commands.add_parser(name, help=what).add_argument("id")
    log = commands.add_parser("log", help="the last lines of a job's log")
    log.add_argument("id")
    log.add_argument("n", nargs="?", type=int, default=20)
    args = parser.parse_args(argv)

    if args.command == "run":
        if args.code:
            global CODE
            CODE = args.code.resolve()
        Runner(args.queue or queue.default_path(), args.owner, args.once).run()
    elif args.command == "gpu":
        doc = gpu_status()
        write_json(state_dir() / "gpu.json", doc)
        print(json.dumps(doc, indent=2))
    elif args.command == "push-code":
        print(push_code())
    elif args.command == "push":
        files, size = push([root() / p for p in args.paths])
        print(f"pushed {files} files, {size / 1e9:.2f} GB")
    elif args.command == "pull":
        for folder in pull([root() / d for d in args.dirs]):
            print(f"pulled {folder}")
    elif args.command == "start":
        words = args.words[1:] if args.words[:1] == ["--"] else args.words
        if not words:
            parser.error("start ID -- COMMAND...")
        pid = start_job(args.id, " ".join(words))
        print(
            f"started {args.id} on {NAME}: pid {pid}, log {job_dir() / (args.id + '.log')}"
        )
    elif args.command == "status":
        alive, code_, lines = job_state(args.id)
        state = "running" if alive and code_ is None else f"exited {code_}"
        print(f"{args.id}: {state} (pid {job_pid(args.id)})")
        print("\n".join(lines[-5:]))
    elif args.command == "log":
        log = vm_path(job_dir() / f"{args.id}.log")
        print(powershell(f"Get-Content -LiteralPath '{log}' -Tail {args.n}"), end="")
    elif args.command == "cancel":
        print(cancel_job(args.id))
        path = queue.default_path()
        doc = queue.load(path)
        entry = next((e for e in doc["entries"] if e.get("id") == args.id), None)
        if entry and queue.status(entry) == "running" and entry.get("host") == NAME:
            queue.main(
                [
                    "--file",
                    str(path),
                    "fail",
                    args.id,
                    "--result",
                    "cancelled",
                    "--next",
                    "queue it again if wanted",
                ]
            )


if __name__ == "__main__":
    main()
