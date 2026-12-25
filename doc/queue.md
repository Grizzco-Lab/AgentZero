# Experiment queue

This page covers the queue every GPU or long CPU job goes through: the queue
file and its helper `agentzero-queue`, Pause and Start, the storage guard that
keeps the host's pool from filling, and the runner that feeds the second GPU
in a Windows VM. Grizzco Lab's Pipeline app shows it live.

What runs on the GPU (and any long CPU job), what waits and why, and what came
out, live in the procon-rs studio's **Pipeline** app
(`http://<studio host>:8090/pipeline`). The schedule is never in code: it is
one JSON file, `runs/queue.json` in the main checkout (every worktree's `runs`
is that folder; `AGENTZERO_QUEUE` or `--file` names another), kept with
`agentzero-queue`. The user reorders the waiting entries in the Pipeline by
dragging them, which writes their `priority`, so the order is the user's:
**run the queued entry with the highest priority next** (`next`), never an
order of your own.

Every agent that runs experiments here:

1. queues what it plans before it runs, with the question it answers
   (`add`); the steps of one experiment share a `group`; a step that needs
   another's output waits for it (`--after ID`);
2. takes the next entry with `next` (`--owner`, `--device` to take only its
   own: `gpu:linux`, or plain `gpu`, is the 4070 SUPER here, `gpu:win11` the
   VM's 4080 SUPER, and either takes entries tagged `gpu`), and marks it
   `start` with the process group it runs in (a job started with `setsid`
   leads its own group) as it starts; `start` refuses an entry already
   running, and `next --take` picks and starts in one step under the lock,
   so two runners never share one;
3. marks it `done` or `fail` with a one-line result, numbers included, and the
   next step, as soon as it ends; `note` for remarks on the way.

```bash
agentzero-queue add d-f8-no --title "Rotary 8 s, scene off: stage 3 on your jobs" \
    --why "How much of all of Azu carries over to your own jobs?" \
    --group D --owner "day agent" --device gpu \
    --run-dir runs/policy/f8-no --log logs/f8-no.log \
    --match "runs/policy/f8-no --init"
agentzero-queue next --owner "day agent" --device gpu    # prints d-f8-no
setsid uv run agentzero-policy-tokens ... --out runs/policy/f8-no > logs/f8-no.log 2>&1 &
agentzero-queue start d-f8-no --pgid $!                 # setsid: its pid leads its group
agentzero-queue done d-f8-no --result "val loss 4.46 at step 200 (v1c 4.52)" \
    --next "the scene on (d-f8-yes)"
agentzero-queue list                                     # what runs, waits, came out
agentzero-queue move a-v5b --first                       # or --last, --before/--after ID
```

The file (`src/agentzero/queue.py` documents every field):

```json
{
  "version": 1,
  "updated": "2026-09-29T13:20:00-07:00",
  "entries": [
    {
      "id": "d-f8-no",
      "title": "Rotary 8 s, scene off, seed 0: stage 3 on your jobs",
      "why": "How much of all of Azu carries over to your own jobs?",
      "status": "running",
      "priority": 3,
      "group": "D",
      "owner": "day agent",
      "device": "gpu",
      "pgid": 884470,
      "match": "runs/policy/f8-no --init",
      "run_dir": "/home/<user>/Developing/AgentZero/runs/policy/f8-no",
      "log": "/home/<user>/.cache/claude-scratch/day-agent/logs/f8-no.log",
      "queued": "2026-09-29T10:48:00-07:00",
      "started": "2026-09-29T13:52:56-07:00",
      "eta": "2026-09-29T14:10:00-07:00",
      "result_summary": "one line: what came out, with its numbers",
      "next_step": "what to do about it",
      "notes": [{"at": "2026-09-29T13:55:00-07:00", "text": "..."}]
    }
  ]
}
```

- `status`: `queued`, `running`, `done`, `failed` or `paused` (waiting, but
  `next` skips it). Waiting entries run highest `priority` first, ties in file
  order (none counts as 0); `add` puts a new entry last (`--first` ahead of the
  rest), and reordering numbers them from their count down to 1.
- `device`: `cpu`, `gpu:linux` (the host's GPU: video decoding of Dropbox
  files, the studio, SAM2), `gpu:win11` (the VM's, below) or `gpu` (either
  GPU: token training on the cached tokens and scene packs). `after` lists
  the ids it waits for (`next` skips it until they are done; a failed one
  holds it back). `command` is the command line that runs it, in the
  checkout with its venv on PATH, steps joined by `&&`, paths relative to
  the checkout or Linux absolute ones; only entries with one can run on
  another host. `host` is where it runs (`win11`; none is the Linux host)
  and `host_pid` its process there.
- `pgid`, `pid` or `match` (a piece of the command line, for a job whose pid
  is not known when it is queued) let the studio find its processes: their
  CPU, RSS and GPU memory, and that it runs even while the file still says
  `queued`; a remote pid never goes in them.
- `run_dir` holds `metrics.jsonl` (rows with `step` and `split`; `train` rows
  with `loss_total`, `lr` and `s_per_step`, `val*` rows with their scores) and
  `args.json` (`steps`): the progress, ETA and loss curves come from there.
  Without one, the last `N/M` in the `log` is the progress.
- Times are RFC 3339 with the offset; `eta` is a guess for what the run folder
  cannot tell. Relative paths start at the file's folder; the helper writes
  absolute ones.

Every write, the helper's and the studio's, holds `runs/queue.json.lock`
(`flock`) and replaces the file atomically, fields in the order above; fields
the helper does not know are kept, and a file that does not parse is never
overwritten.

## Pause and Start

The Pipeline's **Pause** (on a running card) and **Start** (on a waiting or
paused entry) are two helper commands, `stop` and `launch`
(`src/agentzero/jobs.py`), which agents and scripts use too:

```bash
agentzero-queue stop ev13                    # save, then stop; the entry is left paused
agentzero-queue launch ev13 --restarts 2     # on from its save, on its own machine
agentzero-queue stop ev13 --dry-run --json   # how it would stop: {"how": "STOP"|"cancel", ...}
```

`stop` takes a running entry. A job whose program saves on a `STOP` file (one
stage, one `--out`, its program's source naming `STOP = "STOP"`: pixel_train
and event_train since 0d842d3, read in the code snapshot the command runs)
gets that file in its `--out` and writes `resume.pt` and `resume.json` at its
next check; anything else, or a job not ended within `--wait` (300 s), is
cancelled (its process group: `SIGTERM`, `SIGKILL` 30 s later), and a job
without a save step, such as the IDM labelling, goes on where it left off
next time. On win11 the `STOP` goes over ssh, else the job's process tree is
killed, and `stop` waits for the runner's word that it ended (it pulls the
run folder back and closes the entry). Meanwhile the entry carries `stopping`
(when it was asked), so the job's end leaves it `paused`, with no restart and
not `done`; a note says how it stopped and what it saved, and who asked
(`--by`, "from the Pipeline page").

`launch` takes a paused or queued entry with a `command` on its machine (its
`host`, else the one its `device` names, else this host) and refuses, with a
reason (exit 3; 75 while the storage guard holds, as `next`), while it runs,
while it waits for another (`after`), and when it ran before with a program
that saves and has nothing to resume from (no `--resume` in its command, or no
`resume.pt`). Callers check the recording themselves: the Pipeline refuses
while the studio records.

- Here it runs as the systemd user unit `agentzero-<id>` (`AGENTZERO_UNIT_PREFIX`
  names another prefix), never a second one, at ev13's priority (nice 19, the
  idle CPU and I/O classes, `OOMScoreAdjust` 800), in the checkout with its
  venv on `PATH`. The unit's own process (`launch ID --here`, what step.sh
  did) appends the command's output to the entry's `log` (else
  `runs/jobs/<id>.log`), marks the entry with its process group, and closes it
  done (the log's last line), paused or failed, after `--restarts` restarts a
  minute apart.
- On win11 it writes **`runs/win11/START`** (`{"id", "at", "by"}`), a request
  its runner takes at its next look while idle, even while `runs/win11/HOLD`
  holds everything else: exactly that entry, and the request is used up.
  Refused while the runner is quiet (its `gpu.json` older than two minutes),
  runs a job, or has a request already.

A copy of the queue (any queue file but the checkout's own `runs/queue.json`,
such as a test lab's) acts only in its own folder, symlinks followed: its
commands run there, every STOP file, run folder, log and file its command names
must resolve inside it, every process it would signal must work there, and it
never reaches the win11 runner. Anything else is refused (`outside`), so a copy
whose run folders link to the real ones shows them but never stops or starts a
real run.

## Storage: the pool must not fill

Both VMs' disks are thin zvols on the Proxmox host's ZFS pool (`rpool` on
`pve`), and what a VM deletes stays on the pool while snapshots keep it (3 days
on ZFS, 31 days in this VM's btrfs snapshots); a full pool hangs every VM at
once. `src/agentzero/space.py` reads over ssh what the pool can still take
(`zfs get available rpool`) and this host's free space for `runs/`, and the
queue follows it:

| level | when | what happens |
| --- | --- | --- |
| `hold` | the pool under 100 GB usable; this host under 300 GB free or 85 % used | `next` hands out nothing: why on stderr, **exit 75** (1 still means nothing to run); the win11 runner starts nothing |
| `critical` | the pool under 50 GB usable; this host under 150 GB free | also: the guard `SIGSTOP`s this host's running entries' process groups, has the entries running on win11 saved and paused, and stops the user units `stop_units` names |
| `unknown` | the host did not answer | allowed, with a warning on stderr every time |

**What went wrong on 25 December.** The pool filled at 07:23 and both VMs
hung until they were restarted at 10:43. The guard had counted `zpool list`'s
free space, of which ZFS keeps a thirty-second to itself: it was full with
133 GB "free". It froze the training here, but win11's went on for an hour,
and its videos came through a cache on this VM's disk. That cache was small
beside the videos, so it threw out and fetched again all night, up to 1.2 GB
a minute, and every byte was new to a pool whose snapshots keep the old ones.
So: a cache smaller than what is read at random is a leak, not a bound, and a
long run reads its data from where no snapshot is taken.

```bash
agentzero-queue space            # the readings and the level (exit 75 while held); --json
agentzero-queue guard            # the watchdog: one look a minute (--every S, --once)
id=$(agentzero-queue next --owner "night agent" --device gpu:linux --take)
case $? in 0) run "$id" ;; 75) sleep 300 ;; *) sleep 60 ;; esac   # 75: storage holds
```

A runner treats exit 75 like an empty queue, only longer. Run one `guard` per
host next to the runners (`nohup agentzero-queue guard >> runs/space-guard.log
2>&1 &`): when the pool is critical it stops the running entries of this host
that have a `pgid` and notes it on the entry (`space_stopped` with the time,
and a note), keeps them stopped while any reading holds, and resumes them
(`SIGCONT`, note) once every reading is back to `ok`. It never resumes a group
it did not stop: a group whose processes are all stopped already is the
recording watchdog's and left alone, and nothing resumes while the studio
records (a `session.json` without `stopped_at_unix_ms` under `recordings`),
since that watchdog counts on its group staying frozen. An entry running on
win11 it has stopped once, as `agentzero-queue stop` does by hand; it stays
paused until somebody launches it. At every look it writes
`runs/space-state.json`: the level, what the pool can take, how fast that has
fallen over the last hour and the hours left at that rate, and what is
stopped, for whoever tells people. The win11 runner checks before taking each entry
and again before pushing its data (an entry taken meanwhile goes back to
`queued`), and holds too while the VM's `C:` has under 50 GB (`disk` in
`runs/win11/gpu.json`). Settings in `runs/space.json`, every key optional:

```json
{"host": "pve", "pool": "rpool", "pool_hold_gb": 100, "pool_critical_gb": 50,
 "hold_free_gb": 300, "hold_percent": 85, "critical_free_gb": 150,
 "vm_hold_free_gb": 50, "stop_units": [],
 "recordings": "/home/<user>/DropboxRemote/SalmonRun/Dataset"}
```

(`AGENTZERO_SPACE_HOST`, `AGENTZERO_SPACE_POOL` override the host and pool.)

## The second GPU: the win11 VM

The RTX 4080 SUPER lives in a Windows 11 VM on the LAN (`ssh win11`;
`src/agentzero/win11.py` documents the setup: native Windows and uv in the
user's profile, the checkout `C:\Users\<user>\AgentZero`, the sessions in
`C:\Users\<user>\agentzero-data\SalmonRun`, and `C:\home\<user>` junctions so a
command with Linux paths runs there unchanged). Token training is 1.3x faster
there than on the 4070 SUPER; whatever decodes video from Dropbox, drives the
studio or SAM2 stays `gpu:linux`. `agentzero-win11 run` is the runner that
feeds it from the queue, one job at a time, over ssh to `AGENTZERO_WIN11_HOST`
(`user@address`, the VM's LAN address, from the environment or procon-rs's env
file; there is no default):

```bash
nohup agentzero-win11 run > runs/win11/runner.out 2>&1 &   # takes gpu:win11 and gpu entries with a command
agentzero-win11 run --code .worktrees/night                 # the VM runs that checkout's HEAD (default: the runner's own)
touch runs/win11/HOLD                                       # pause taking new entries (the job goes on); rm to resume
                                                            # (storage holds it too: see above)
agentzero-queue launch ev13-30hz                            # one entry, HOLD or not (runs/win11/START)
kill "$(cat runs/win11/runner.pid)"                         # stop it; the VM's job goes on, the next runner adopts it
agentzero-win11 gpu | status ID | log ID [N] | cancel ID   # the VM's GPU, a job's state, its log, kill it
agentzero-win11 push-code | push PATH... | pull DIR...     # by hand: the code, data, run folders
```

For each entry it takes (`next --device gpu:win11 --take --host win11`) it
pushes the committed HEAD of the checkout it runs from, or of `--code` (a
branch with what the queued commands need, on top of the Windows portability
commits; a git bundle of what the VM lacks), and the data the `command` reads (every argument that is a file
or folder here, an `args.json` beside a checkpoint, the stream pack beside
`--cache` with `--stream`, the corpus index with `--corpus`; only what is
missing there or differs in size or mtime), starts it detached
(`scripts/win11/detach.ps1`, `scripts/win11/job-env.cmd`; script and log in
`runs/win11/jobs/<id>.cmd|.log` on both machines), then every minute copies
the log and each `--out` folder's `metrics.jsonl` and `args.json` back into
the same places here (the Pipeline's card reads them as for a local run;
`run_dir` follows the stage that runs), and when it ends pulls the `--out`
folders whole and marks the entry done (the trainer's `done;` lines) or failed
(the exit code and the last error), or paused when a `stop` asked for its end
(`stopping`). A `STOP` left in its `--out` folders on the VM (a stop of the
run before) is deleted before it starts. Every 10 s it writes the VM's GPU to
**`runs/win11/gpu.json`** (`ok`, `gpu`: name, `utilization_percent`,
`memory_used_mib`, `memory_total_mib`, `temperature_c`, `power_w`,
`power_limit_w`, `fan_percent`, `sm_clock_mhz`, `pstate`; `processes`;
`cpu`: `percent` busy over the last second and `cores`, its logical
processors; `memory`: `used` and `total` bytes; `disk`: the VM's `C:` as
`free` and `total` bytes; `job`; `runner`, whose `space` says why storage
holds it; the CPU and memory cost the reading about a second, the load's
own sampling), which the Pipeline reads for win11 and
`agentzero-queue list` shows in its last line. The studio's recording watchdog
does not apply: the VM's GPU is not the studio's, and the runner's own work
here is ssh and tar at nice 10.

An experiment whose evaluation needs the Linux host is two entries: the
training with a `command` on `gpu:win11` (or `gpu`), and the evaluation on
`gpu:linux` with `--after` the training, whose job skips the stages it finds
trained (the night agent's `stage2`/`stage3` do).
