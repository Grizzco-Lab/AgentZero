"""``agentzero-rewards``: the steps of :mod:`agentzero.rewards`.

Every step takes ``--corpus top`` (the top players, the default), ``own``
(the player's own archive) or ``sessions`` (the player's stored sessions)
where it reads jobs, and skips what it wrote before (``--redo`` labels
again). Usage::

    agentzero-rewards results [--corpus ...] [--channel Azu] [--limit N]
    agentzero-rewards hud [--corpus ...] [--channel Azu] [--store-only] [--workers 2]
    agentzero-rewards kills            # the detector's kills (rw-det-azu's boxes)
    agentzero-rewards label [--corpus ...] [--channel Azu] [--redo]
    agentzero-rewards check [--corpus ...] [--channel Azu]
    agentzero-rewards ready [--force]  # runs/rewards/READY-azu
    agentzero-rewards coverage         # jobs and hours labelled
    agentzero-rewards page             # the review page

``agentzero-rewards`` is ``python -m agentzero.rewards.cli`` until the venv is
synced. Jobs the state store lacks need procon-rs's HUD reader
(``GAMEPLAY_VISION``) for their egg counter.
"""

import argparse
import json
import subprocess
import time
import traceback
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from agentzero.corpus import hud as corpus_hud
from agentzero.policy.corpus import CORPUS, OWN_ARCHIVE, corpus_jobs
from agentzero.rewards import HUD, RESULTS, REWARDS, ROOT
from agentzero.rewards import events as E
from agentzero.rewards import hud as H
from agentzero.rewards import results as R
from agentzero.state.store import STORE, read_index

CORPORA = {"top": CORPUS, "own": OWN_ARCHIVE, "sessions": Path("/")}
"""The corpora by the short name their outputs live under (the player's
sessions name their videos by absolute path)."""


def video_size(video: Path) -> tuple[int, int]:
    """A video's width and height (ffprobe)."""
    out = subprocess.run(
        [
            "ffprobe", "-v", "error", "-select_streams", "v:0",
            "-show_entries", "stream=width,height", "-of", "csv=p=0", str(video),
        ],
        capture_output=True,
        text=True,
        check=False,
    ).stdout.strip()  # fmt: skip
    width, _, height = out.partition(",")
    return int(width), int(height)


def session_jobs() -> list[dict]:
    """The player's session segments the state store holds (bot runs and
    sessions whose controller lay idle were never stored), as jobs: the
    segment's whole video, its waves from the store's record."""
    jobs = []
    for meta_path in sorted((STORE / "sessions").glob("*/*/meta.json")):
        meta = json.loads(meta_path.read_text())
        video = Path(meta["video"])
        width, height = video_size(video)
        waves = meta.get("waves", [])
        jobs.append(
            {
                "id": meta["session"],
                "job": video.stem,
                "video": str(video),
                "channel": "you",
                "start_s": 0.0,
                "end_s": meta["frames"] / meta["fps"],
                "waves": [{**w, "to_zero": True} for w in waves],
                "width": width,
                "height": height,
                "results_after_s": max((w["end_s"] for w in waves), default=0.0) + 8.0,
            }
        )
    return jobs


def jobs_of(corpus: str, channel: str | None = None) -> list[dict]:
    """The corpus's jobs (dives left out), Azu's first, each video's in
    order."""
    if corpus == "sessions":
        return session_jobs()
    jobs = [j for js in corpus_jobs(CORPORA[corpus]).values() for j in js]
    if channel:
        jobs = [j for j in jobs if j.get("channel") == channel]
    return sorted(jobs, key=lambda j: (j.get("channel") != "Azu", j["video"], j["job"]))


def store_dir(corpus: str, job: dict) -> Path:
    """A job's state store entry (a session's under ``sessions/``)."""
    prefix = "sessions/" if corpus == "sessions" else ""
    return STORE / f"{prefix}{job_key(job)}"


def job_key(job: dict) -> str:
    """``<video id>/job-NN``, a session's ``sessions/<session>/<stem>``."""
    if isinstance(job["job"], str):
        return f"{job['id']}/{job['job']}"
    return f"{job['id']}/job-{job['job']:02d}"


def cmd_results(args: argparse.Namespace) -> None:
    cuda = R.has_cuda()
    root = CORPORA[args.corpus]
    made = 0
    for job in jobs_of(args.corpus, args.channel):
        out = RESULTS / args.corpus / f"{job_key(job)}.json"
        if out.is_file():
            continue
        started = time.time()
        try:
            anchor = job.get("results_after_s", job["end_s"])
            record = R.read_job(root / job["video"], anchor, out, cuda)
        except OSError, ValueError, RuntimeError, IndexError:
            traceback.print_exc()
            continue
        made += 1
        cards = [(c["golden"], c["rescues"], c["rescued"]) for c in record["cards"]]
        print(
            f"{job_key(job)} {job.get('channel')}: t {record['t']}, own {record['own']}, "
            f"cards {cards}, {time.time() - started:.1f} s",
            flush=True,
        )
        if args.limit and made >= args.limit:
            break
    print("done", flush=True)


def hud_job(corpus: str, job: dict, cuda: bool) -> str:
    """One job's full-rate icon pass (:mod:`agentzero.rewards.hud`)."""
    root = CORPORA[corpus]
    out = HUD / corpus / f"{job_key(job)}.npz"
    started = time.time()
    region = corpus_hud.picture(root, job)
    stored = (store_dir(corpus, job) / "signals.npz").is_file()
    arrays = H.read_range(
        root / job["video"],
        job["start_s"],
        job["end_s"],
        region,
        job["width"],
        job["height"],
        cuda,
        job=None if stored else job,
    )
    H.save(out, arrays)
    seconds = job["end_s"] - job["start_s"]
    return (
        f"{job_key(job)} {job.get('channel')}: {len(arrays['t_s'])} frames, "
        f"{seconds / max(time.time() - started, 1e-6):.1f}x real time"
    )


def cmd_hud(args: argparse.Namespace) -> None:
    import torch

    torch.set_num_threads(args.threads)
    cuda = R.has_cuda()
    todo = [
        job
        for job in jobs_of(args.corpus, args.channel)
        if not (HUD / args.corpus / f"{job_key(job)}.npz").is_file()
        and (
            not args.store_only
            or (store_dir(args.corpus, job) / "signals.npz").is_file()
        )
    ]
    if args.limit:
        todo = todo[: args.limit]
    print(f"{len(todo)} jobs to read", flush=True)
    with ThreadPoolExecutor(args.workers) as pool:
        futures = [pool.submit(hud_job, args.corpus, job, cuda) for job in todo]
        for job, future in zip(todo, futures):
            try:
                print(future.result(), flush=True)
            except (OSError, ValueError, RuntimeError) as error:
                print(f"{job_key(job)}: failed: {error}", flush=True)
    print("done", flush=True)


SLOTS = Path.home() / ".cache" / "nosnap" / "waves" / "intros" / "slots.json"
"""The weapon banner's slot per job (:mod:`agentzero.state.intros`)."""


def own_slots(corpus: str) -> dict[str, tuple[int, str, dict]]:
    """The recorder's icon per job (by :func:`job_key`): the results
    screen's arrow, else the banner's slot, else the throws; with its
    source and every reading. The banner's and the store's names of a
    session carry a ``sessions/`` prefix the session's key lacks."""
    prefix = "sessions/" if corpus == "sessions" else ""
    banner = json.loads(SLOTS.read_text()) if SLOTS.is_file() else {}
    throws = {}
    if (STORE / "index.json").is_file():
        throws = {e["name"]: e.get("own_icon") for e in read_index(STORE)}
    names = {n[len(prefix) :] for n in (*banner, *throws) if n.startswith(prefix)}
    names |= {
        str(p.relative_to(RESULTS / corpus).with_suffix(""))
        for p in (RESULTS / corpus).glob("**/*.json")
    }
    out = {}
    for name in names:
        readings = {
            "arrow": None,
            "banner": (banner.get(prefix + name) or {}).get("anchor", {}).get("slot"),
            "throws": throws.get(prefix + name),
        }
        path = RESULTS / corpus / f"{name}.json"
        if path.is_file():
            readings["arrow"] = json.loads(path.read_text()).get("own")
        for source in ("arrow", "banner", "throws"):
            if readings[source] is not None:
                out[name] = (int(readings[source]), source, readings)
                break
    return out


def cmd_label(args: argparse.Namespace) -> None:
    from agentzero.rewards import check
    from agentzero.rewards import kills as K

    owns = own_slots(args.corpus)
    found = K.load() if args.corpus == "top" else {}
    made = skipped = 0
    for job in jobs_of(args.corpus, args.channel):
        name = job_key(job)
        hud_path = HUD / args.corpus / f"{name}.npz"
        store = store_dir(args.corpus, job)
        out = REWARDS / args.corpus / f"{name}.jsonl"
        if out.is_file() and not args.redo:
            if name not in found:
                continue
            header, _ = E.read(out)
            if header.get("kills"):
                continue
        if not hud_path.is_file():
            skipped += 1
            continue
        hud = dict(np.load(hud_path))
        if (store / "signals.npz").is_file():
            signals = dict(np.load(store / "signals.npz"))
            meta = {**json.loads((store / "meta.json").read_text()), **job}
        elif "delivered" in hud:
            signals = {
                "t_s": hud["counter_t_s"],
                "delivered": hud["delivered"],
                "quota": hud["quota"],
                "wave": hud["wave"],
                "alive": hud["alive"],
            }
            meta = dict(job)
        else:
            skipped += 1
            continue
        if name not in owns:
            print(f"{name}: no own icon", flush=True)
            skipped += 1
            continue
        own, source, readings = owns[name]
        events = E.label(hud, signals, meta, own)
        constrained = None
        truth = check.truth_of(args.corpus, name)
        team_read = sum(e["type"] in ("delivery", "team_delivery") for e in events)
        if (
            truth is not None
            and truth["own"] == own
            and abs(team_read - truth["team_golden"])
            <= max(1, 0.02 * truth["team_golden"])
        ):
            constrained = E.constrain(events, hud, own, truth["golden"])
        if name in found:
            events += K.events_of(found[name], job["start_s"], job.get("waves", []))
            events.sort(key=lambda e: e["t"])
        header = {
            "job": name,
            "corpus": args.corpus,
            "channel": job.get("channel"),
            "video": job["video"],
            "start_s": job["start_s"],
            "end_s": job["end_s"],
            "own": own,
            "own_source": source,
            "own_readings": readings,
            "waves": job.get("waves", []),
            "kills": "det-x" if name in found else None,
            "deliveries": constrained,
            "results": None
            if truth is None
            else {
                k: truth[k]
                for k in ("own", "golden", "rescues", "rescued", "team_golden")
            },
            "counts": E.counts([e for e in events if e["who"] == "own"]),
            "values": E.VALUES,
        }
        E.write(out, header, events)
        made += 1
    print(f"labelled {made} jobs, {skipped} without their inputs", flush=True)


def cmd_kills(args: argparse.Namespace) -> None:
    from agentzero.rewards import kills as K

    found = K.find(finished=args.finished)
    total = sum(len(v) for v in found.values())
    eggs = sum(k["eggs"] for v in found.values() for k in v)
    print(
        f"{total} kills in {len(found)} jobs ({total / max(1, len(found)):.1f} a job), "
        f"{eggs} with golden eggs seen after",
        flush=True,
    )


def coverage() -> dict:
    """Jobs and hours labelled per corpus and channel, and of those the
    jobs with kills read."""
    out: dict = {}
    for corpus in ("top", "sessions", "own"):
        for path in sorted((REWARDS / corpus).glob("**/*.jsonl")):
            header, _ = E.read(path)
            key = f"{corpus}/{header.get('channel')}"
            row = out.setdefault(key, {"jobs": 0, "hours": 0.0, "with_kills": 0})
            row["jobs"] += 1
            row["hours"] += (header["end_s"] - header["start_s"]) / 3600
            row["with_kills"] += bool(header.get("kills"))
    for row in out.values():
        row["hours"] = round(row["hours"], 1)
    return out


def cmd_coverage(args: argparse.Namespace) -> None:
    table = coverage()
    (REWARDS / "coverage.json").write_text(json.dumps(table, indent=1) + "\n")
    for key, row in table.items():
        print(
            f"{key}: {row['jobs']} jobs, {row['hours']} h, kills read in {row['with_kills']}"
        )


EVENTS_DIR = ROOT / "runs" / "events"
"""The event policy's job lists (``all-train-jobs.txt``,
``val-azu-videos.txt``, ``test-jobs.txt``)."""


READY_MISSING = 0.02
"""Share of the training jobs that may lack labels (no own icon found)
for READY-azu to be written; they are listed in it."""


def cmd_ready(args: argparse.Namespace) -> None:
    """``runs/rewards/READY-azu``: written once every one of Azu's jobs the
    event policy trains on is labelled, with what the labels hold, how
    they check against the results screens and how to read them."""
    from agentzero.rewards import check

    train = (EVENTS_DIR / "all-train-jobs.txt").read_text().split()
    held_videos = (EVENTS_DIR / "val-azu-videos.txt").read_text().split()
    held_videos += (EVENTS_DIR / "test-jobs.txt").read_text().split()
    labelled = {
        f"{p.parent.name}/{p.stem}" for p in (REWARDS / "top").glob("*/job-*.jsonl")
    }
    missing = [j for j in train if j not in labelled]
    held = [j for j in labelled if j.split("/")[0] in held_videos]
    azu = [job_key(j) for j in jobs_of("top", "Azu")]
    if len(missing) > READY_MISSING * len(train) and not args.force:
        print(f"{len(missing)} of {len(train)} training jobs unlabelled: {missing[:5]}")
        return
    result = check.report("top", "Azu")
    lines = [
        "Azu's reward labels are ready (the rewards agent, agentzero.rewards).",
        "",
        (
            f"Labelled: {len(train) - len(missing)} of the {len(train)} training jobs "
            f"(runs/events/all-train-jobs.txt), {len(held)} jobs of the held-out "
            f"videos {', '.join(held_videos)}, {len([j for j in azu if j in labelled])} "
            f"of Azu's {len(azu)} non-dive jobs in all."
        ),
        "",
        (
            "Where: runs/rewards/top/<video id>/job-NN.jsonl, a header line, then one "
            "event a line (schema: the docstring of src/agentzero/rewards/events.py)."
        ),
        (
            "Read: from agentzero.rewards.events import read, dense; header, events = "
            "read(path); dense(events, header['start_s'], header['end_s'], fps=10) is "
            "the recorder's reward per store frame (k = round((t - start_s) * 10), the "
            "token cache's frame 3 k)."
        ),
        "Values (golden eggs): " + json.dumps(E.VALUES),
        (
            "Kills: only jobs whose header has kills: 'det-x' carry boss_kill events "
            "(365 of Azu's jobs, 8.1 a job), a lower bound (the detector sees a "
            "minority of the bosses) with a confidence by how each was found "
            "(agentzero.rewards.kills.CONFIDENCE); a job without it says nothing "
            "about kills."
        ),
        "",
        "Against the results screens (labels minus truth per job):",
        check.format_table(result),
        "",
        f"Unlabelled training jobs ({len(missing)}): {' '.join(missing) or 'none'}",
        "",
        (
            "Kinds: delivery = the player's golden eggs; rescued = times the player was "
            "revived; revivals = all four players' revivals against the cards' rescues "
            "summed; team = the HUD counter against the cards' golden eggs summed."
        ),
    ]
    (REWARDS / "READY-azu").write_text("\n".join(lines) + "\n")
    print("\n".join(lines), flush=True)


def cmd_check(args: argparse.Namespace) -> None:
    from agentzero.rewards import check

    result = check.report(args.corpus, args.channel)
    print(check.format_table(result), flush=True)
    if args.corpus == "sessions":
        timing = check.session_timing()
        (REWARDS / "timing-sessions.json").write_text(
            json.dumps(timing, indent=1) + "\n"
        )
        for by, row in timing.items():
            print(f"deliveries read by {by}: {row}", flush=True)


PAGE = Path.home() / ".cache" / "claude-scratch" / "agentone" / "reward-check.html"
"""Where the review page goes (beside the earlier check pages)."""


def cmd_page(args: argparse.Namespace) -> None:
    from agentzero.rewards import page

    corpora = [(name, REWARDS / name) for name in ("top", "sessions", "own")]
    note = (
        f"Up to {page.PER_TYPE} moments of each kind of event the reward labels "
        "read, drawn at random from different jobs (8 of Azu's, 4 each of the other "
        "top players', your own archive's and your sessions'). Each card shows frames around the moment (its time in the "
        "corner of each), the HUD's top-left corner with the player's icon framed, "
        "what the labels read it from and the job's results-screen numbers. Tick "
        "Right or Wrong, pick what it really is when wrong, add a note. Marks stay "
        "in this browser; Save writes reward-check.json."
    )
    count = page.build(args.out, corpora, CORPORA, note, args.seed)
    print(f"{count} cards in {args.out}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("results", help="read every job's results screen")
    p.add_argument("--corpus", choices=sorted(CORPORA), default="top")
    p.add_argument("--channel")
    p.add_argument("--limit", type=int, default=0)
    p.set_defaults(run=cmd_results)
    p = sub.add_parser("hud", help="the crew's icons at the full frame rate")
    p.add_argument("--corpus", choices=sorted(CORPORA), default="top")
    p.add_argument("--channel")
    p.add_argument("--limit", type=int, default=0)
    p.add_argument("--workers", type=int, default=2)
    p.add_argument(
        "--store-only",
        action="store_true",
        help="only jobs the state store holds (their egg counter is read)",
    )
    p.add_argument("--threads", type=int, default=4)
    p.set_defaults(run=cmd_hud)
    p = sub.add_parser("label", help="the own events of every job read")
    p.add_argument("--corpus", choices=sorted(CORPORA), default="top")
    p.add_argument("--channel")
    p.add_argument("--redo", action="store_true")
    p.set_defaults(run=cmd_label)
    p = sub.add_parser("kills", help="the detector's kills (rw-det-azu's boxes)")
    p.add_argument(
        "--finished",
        action="store_true",
        help="the detection run has ended: its last job is whole too",
    )
    p.set_defaults(run=cmd_kills)
    p = sub.add_parser("coverage", help="jobs and hours labelled")
    p.set_defaults(run=cmd_coverage)
    p = sub.add_parser("ready", help="runs/rewards/READY-azu once Azu's are labelled")
    p.add_argument("--force", action="store_true")
    p.set_defaults(run=cmd_ready)
    p = sub.add_parser("check", help="the labels against the results screens")
    p.add_argument("--corpus", choices=sorted(CORPORA), default="top")
    p.add_argument("--channel")
    p.set_defaults(run=cmd_check)
    p = sub.add_parser("page", help="the review page")
    p.add_argument("--out", type=Path, default=PAGE)
    p.add_argument("--seed", type=int, default=0)
    p.set_defaults(run=cmd_page)
    args = parser.parse_args()
    args.run(args)


if __name__ == "__main__":
    main()
