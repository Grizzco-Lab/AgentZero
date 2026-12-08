"""``agentzero-corpus``: the top-player video corpus, step by step.

- ``list [URL or NAME ...]``: list channels (a bare channel URL gives its
  ``/streams`` and ``/videos`` tabs; a tab or playlist URL is listed as
  is; a name is a channel of the corpus's ``channels.toml``) into the
  manifest; without arguments, the active channels of ``channels.toml``;
- ``filter``: the metadata rules (:mod:`agentzero.corpus.rules`) on every
  video: candidate or excluded, with the reason;
- ``check``: the visual check of the candidates not checked yet
  (:func:`agentzero.corpus.pipeline.check_video`);
- ``download``: kept videos into the corpus until the Salmon Run hours
  reach ``--target-hours``, each cut and moved as it finishes;
- ``cut``: finish staged videos, and cut older cuts again; ``--redo`` all
  of the corpus's videos (from the HUD files next to them, else scanning);
- ``run``: ``check`` and ``download`` at once (downloads start with the
  first kept videos and wait for more while the check runs);
- ``status``: counts and hours at each stage;
- ``dives``: the jobs thrown on purpose (:mod:`agentzero.corpus.dives`),
  with ``--all`` every lost job, with ``--clips DIR`` a short low-resolution
  clip around the loss of the cases the timing does not settle, nearest
  the line first (:func:`borderline`), to judge by eye;
- ``eggs``: the team's golden eggs and the players standing through each
  job, ten times a second (:mod:`agentzero.corpus.eggs`), into
  ``<channel>/eggs/<video id>/job-NN.jsonl``; jobs whose file holds their
  range are skipped unless ``--redo`` (a new cut may renumber a video's
  jobs: :func:`agentzero.corpus.eggs.covers`), dives unless ``--dives``;
- ``local SOURCE ...``: video files on disk (a folder's, or files named)
  instead of YouTube videos, such as the player's own recordings, into a
  corpus of their own, each job marked with who plays and where it comes
  from (:mod:`agentzero.corpus.local`);
- ``teams``: whether each job is played with a fixed team or random
  teammates, from the name plates of its intro (:mod:`agentzero.corpus.teams`),
  into ``<channel>/<video id>.teams.json``; videos done are skipped unless
  ``--redo``.

``check``, ``download``, ``cut``, ``local`` and ``run`` hold a lock in the staging
folder (``check.lock``, ``download.lock``) that names their process id:
``kill <pid>`` stops them cleanly, and running them again resumes.
"""

import argparse
import fcntl
import os
import subprocess
import textwrap
import threading
import time
from collections import Counter
from contextlib import ExitStack, contextmanager
from pathlib import Path

from agentzero.corpus import dives, eggs, hud, local, pipeline, rules, teams, youtube
from agentzero.corpus.store import (
    DEFAULT_ROOT,
    DEFAULT_STAGING,
    GB,
    MIN_FREE_GB,
    Corpus,
    free_gb,
    now,
    read_segments,
)


@contextmanager
def run_lock(corpus: Corpus, name: str):
    """Hold ``<staging>/<name>.lock`` (with this process's id in it), or
    exit when another process holds it."""
    corpus.staging.mkdir(parents=True, exist_ok=True)
    path = corpus.staging / f"{name}.lock"
    with path.open("a+") as f:
        try:
            fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            f.seek(0)
            raise SystemExit(
                f"another {name} is running (pid {f.read().strip()}, {path})"
            ) from None
        f.seek(0)
        f.truncate()
        f.write(f"{os.getpid()}\n")
        f.flush()
        try:
            yield
        finally:
            fcntl.flock(f, fcntl.LOCK_UN)


def hours(entries: list[dict]) -> float:
    return sum(e.get("duration_s") or 0 for e in entries) / 3600


def list_urls(corpus: Corpus, names: list[str]) -> list[str]:
    """What ``list`` lists: each argument as a URL or the name of a channel
    of ``channels.toml``; without arguments its active channels, else the
    sources listed before."""
    channels = {c["name"]: c for c in corpus.channels()}
    if names:
        urls = []
        for name in names:
            if name in channels:
                urls.append(channels[name]["url"])
            elif name.startswith("http"):
                urls.append(name)
            else:
                raise SystemExit(
                    f"{name}: not a URL nor a channel of {corpus.channels_path}"
                )
        return urls
    if channels:
        return [c["url"] for c in channels.values() if c["state"] == "active"]
    return sorted({e["source"] for e in corpus.entries() if e.get("source")})


def list_command(corpus: Corpus, args) -> None:
    urls = list_urls(corpus, args.urls)
    if not urls:
        raise SystemExit("nothing to list: give a URL or a channel name")
    existing = corpus.by_id()
    new, changes = [], {}
    for url in urls:
        for tab in youtube.channel_tabs(url):
            try:
                videos = youtube.listing(tab)
            except youtube.Refused:
                raise
            except (youtube.Transient, youtube.Unavailable) as error:
                corpus.log(f"list {tab}: failed: {error}")
                continue
            fresh = 0
            for video in videos:
                old = existing.get(video["id"])
                if old is None:
                    existing[video["id"]] = video
                    new.append({**video, "listed": now()})
                    fresh += 1
                    continue
                fields = {
                    k: video[k]
                    for k in ("title", "duration_s", "live_status")
                    if video.get(k) is not None
                }
                if old.get("date_approx", True) and video.get("date"):
                    fields["date"] = video["date"]
                changes[video["id"]] = fields
            corpus.log(
                f"list {tab}: {len(videos)} videos ({hours(videos):.0f} h), {fresh} new"
            )
    entries = corpus.update(changes, new)
    corpus.log(f"manifest: {len(entries)} videos, {hours(entries):.0f} h")


def filter_command(corpus: Corpus, args) -> None:
    entries = corpus.entries()
    changes = {e["id"]: {"filter": rules.classify(e)} for e in entries}
    entries = corpus.update(changes)
    by_kind: dict[tuple[str, str], list[dict]] = {}
    for entry in entries:
        verdict = entry["filter"]
        by_kind.setdefault((verdict["status"], verdict["kind"]), []).append(entry)
    for (status, kind), group in sorted(by_kind.items()):
        print(f"{status:<10}{kind:<11}{len(group):>5} videos {hours(group):8.1f} h")
    if args.verbose:
        for entry in entries:
            verdict = entry["filter"]
            print(
                f"{entry['id']} {verdict['status'][:4]} {verdict['kind']:<9} "
                f"{verdict['reason'][:60]:<60} | {entry.get('title')}"
            )


def status_command(corpus: Corpus, args) -> None:
    entries = corpus.entries()
    print(
        f"Corpus {corpus.root}\nStaging {corpus.staging} "
        f"({free_gb(corpus.staging):.0f} GB free on the local disk)"
    )
    if not entries:
        print("Nothing listed yet: agentzero-corpus list <channel URL>")
        return
    channels = Counter(e.get("folder") or "?" for e in entries)
    print(
        f"Listed     {len(entries):>5} videos {hours(entries):8.1f} h  "
        + ", ".join(f"{name} {count}" for name, count in channels.most_common())
    )
    filtered = [e for e in entries if e.get("filter")]
    candidates = [e for e in filtered if e["filter"]["status"] == "candidate"]
    excluded = [e for e in filtered if e["filter"]["status"] == "excluded"]
    kinds = Counter(e["filter"]["kind"] for e in candidates)
    reasons = Counter(e["filter"]["kind"] for e in excluded)
    print(
        f"Candidates {len(candidates):>5} videos {hours(candidates):8.1f} h  "
        + ", ".join(f"{k} {n}" for k, n in kinds.most_common())
    )
    print(
        f"Excluded   {len(excluded):>5} videos {hours(excluded):8.1f} h  "
        + ", ".join(f"{k} {n}" for k, n in reasons.most_common())
    )
    if len(filtered) < len(entries):
        print(f"           {len(entries) - len(filtered)} not filtered yet")
    checks = [e for e in candidates if (e.get("check") or {}).get("status")]
    state = Counter(e["check"]["status"] for e in checks)
    kept = [e for e in checks if e["check"]["status"] == "kept"]
    estimate = sum(e["check"].get("salmon_h") or 0 for e in kept)
    todo = len(pipeline.check_order(entries))
    print(
        f"Checked    {len(checks):>5} videos {hours(checks):8.1f} h  "
        + ", ".join(f"{k} {n}" for k, n in state.most_common())
        + f"; {todo} to check"
    )
    print(
        f"Kept       {len(kept):>5} videos {hours(kept):8.1f} h  "
        f"~{estimate:.0f} h Salmon Run estimated"
    )
    unavailable = [e for e in entries if e.get("unavailable")]
    downloads = Counter((e.get("download") or {}).get("status") for e in entries)
    done = [e for e in entries if (e.get("download") or {}).get("status") == "done"]
    staged = [
        e for e in entries if (e.get("download") or {}).get("status") == "downloaded"
    ]
    size = sum(e["download"].get("bytes") or 0 for e in done)
    salmon = sum(pipeline.salmon_hours(e) for e in done)
    print(
        f"Downloaded {len(done):>5} videos {hours(done):8.1f} h  "
        f"{size / GB:.1f} GB in the corpus, {salmon:.1f} h Salmon Run (cut)"
    )
    transcoded = [e for e in done if (e.get("transcode") or {}).get("status") == "done"]
    before = sum(e["transcode"]["source"]["bytes"] for e in transcoded)
    after = sum(e["download"].get("bytes") or 0 for e in transcoded)
    print(
        f"Transcoded {len(transcoded):>5} videos to 30 fps ({before / GB:.1f} GB "
        f"became {after / GB:.1f} GB), {len(pipeline.convert_order(entries))} to convert"
    )
    others = {k: n for k, n in downloads.items() if k not in (None, "done")}
    if others or unavailable:
        print(
            "           "
            + ", ".join(f"{k} {n}" for k, n in sorted(others.items()))
            + (", " if others and unavailable else "")
            + (f"unavailable {len(unavailable)}" if unavailable else "")
        )
    if staged:
        print(
            f"           staged, waiting to be cut: {' '.join(e['id'] for e in staged)}"
        )
    jobs = [j for e in done for j in (e.get("cut") or {}).get("jobs") or []]
    thrown = [j for j in jobs if j.get("dive")]
    print(
        f"Segments   {len(jobs):>5} jobs ({corpus.segments_path.name}), "
        f"{len(thrown)} dives ({sum(j['end_s'] - j['start_s'] for j in thrown) / 3600:.1f} h), "
        f"{sum('dive' not in j for j in jobs)} not judged yet"
    )
    for name in ("check", "download"):
        lock = corpus.staging / f"{name}.lock"
        if lock.is_file() and lock.read_text().strip():
            try:
                with lock.open() as f:
                    fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                print(f"Running    {name} (pid {lock.read_text().strip()})")


def clock(seconds: float) -> str:
    """``h:mm:ss`` of a video time."""
    seconds = int(seconds)
    return f"{seconds // 3600}:{seconds // 60 % 60:02d}:{seconds % 60:02d}"


def lost_jobs(corpus: Corpus) -> tuple[Counter, list[dict]]:
    """How the corpus's jobs ended, and those lost (a wipe or out of time)
    as segment lines, in video order."""
    kinds, lost = Counter(), []
    for job in read_segments(corpus.segments_path, dives=True):
        end = job.get("ending") or {}
        kind = "dive" if job.get("dive") else end.get("kind", "not judged")
        kinds[kind] += 1
        if end.get("kind") in ("wipe", "quota"):
            lost.append(job)
    return kinds, lost


def clip(corpus: Corpus, job: dict, out: Path, before_s: float = 16.0) -> None:
    """A 640 x 360 clip from ``before_s`` before a job's loss to 4 s after,
    with its score and reason written on it."""
    end = job["ending"]["at_s"]
    start = max(job["start_s"], end - before_s)
    verdict = "DIVE" if job["dive"] else "kept"
    note = out.with_suffix(".txt")
    note.write_text(
        f"{job['id']} job {job['job']} at {clock(end)}: {verdict} "
        f"(score {job['dive_score']:.2f})\n{textwrap.fill(job['dive_reason'], 58)}"
    )
    text = f"textfile={note}:x=10:y=h-th-10:fontsize=18:fontcolor=white:box=1:boxcolor=black@0.6"
    subprocess.run(
        ["ffmpeg", "-hide_banner", "-loglevel", "error", "-nostdin", "-y"]
        + ["-ss", f"{start:.2f}", "-i", str(corpus.root / job["video"])]
        + ["-t", f"{end + 4 - start:.2f}", "-vf", f"scale=640:360,drawtext={text}"]
        + ["-c:v", "libx264", "-preset", "veryfast", "-crf", "30"]
        + ["-c:a", "aac", "-b:a", "64k", str(out)],
        check=True,
    )
    note.unlink()


def borderline(lost: list[dict]) -> list[dict]:
    """The lost jobs the timing alone does not settle (lost more than
    :data:`agentzero.corpus.dives.FAST_S` into a countdown), nearest the
    line first; as far from it, dives before kept jobs, the later lost
    first."""
    doubtful = [j for j in lost if j["ending"]["after_s"] > dives.FAST_S]
    return sorted(
        doubtful,
        key=lambda j: (
            abs(j["dive_score"] - dives.DIVE_SCORE),
            -j["dive_score"],
            -j["ending"]["after_s"],
        ),
    )


def dives_command(corpus: Corpus, args) -> None:
    kinds, lost = lost_jobs(corpus)
    print(
        f"{sum(kinds.values())} jobs: "
        + ", ".join(f"{kind} {n}" for kind, n in kinds.most_common())
    )
    shown = lost if args.all else [j for j in lost if j.get("dive")]
    for job in shown:
        end = job["ending"]["at_s"]
        print(
            f"{'DIVE' if job['dive'] else 'kept'} {job['dive_score']:.2f} "
            f"{job['id']} job {job['job']:>2} {clock(job['start_s'])}-{clock(end)} "
            f"{job['dive_reason']}"
        )
    if args.clips:
        args.clips.mkdir(parents=True, exist_ok=True)
        for job in borderline(lost)[: args.count]:
            out = args.clips / f"{job['id']}-job{job['job']:02d}.mp4"
            clip(corpus, job, out)
            print(f"{out}: score {job['dive_score']:.2f}, {job['dive_reason']}")


def eggs_command(corpus: Corpus, args) -> None:
    jobs = read_segments(corpus.segments_path, dives=args.dives)
    if args.channels:
        jobs = [j for j in jobs if j["channel"] in args.channels]
    if args.jobs:
        jobs = [j for j in jobs if f"{j['id']}:{j['job']}" in args.jobs]
    todo = [
        j
        for j in jobs
        if args.redo or not eggs.covers(eggs.eggs_path(corpus.root, j), j)
    ]
    todo = todo[: args.limit]
    print(f"{len(todo)} of {len(jobs)} jobs to read", flush=True)
    failed = 0
    for n, job in enumerate(todo, 1):
        started = time.monotonic()
        region = hud.picture(corpus.root, job)
        try:
            samples = eggs.read_job(
                job, corpus.root / job["video"], region, args.every,
                args.gameplay_vision, corpus.staging, args.clips,
            )  # fmt: skip
        except (RuntimeError, OSError, subprocess.CalledProcessError) as e:
            failed += 1
            print(f"[{n}/{len(todo)}] {job['id']} job {job['job']:>2}: failed: {e}")
            continue
        rows = eggs.timeline(job, samples)
        eggs.write_job(eggs.eggs_path(corpus.root, job), rows)
        totals = " ".join(
            "X" if d is None else f"{d}/{q}" for _, d, q in eggs.wave_totals(job, rows)
        )
        print(
            f"[{n}/{len(todo)}] {job['id']} job {job['job']:>2}: {totals} "
            f"({time.monotonic() - started:.0f} s)",
            flush=True,
        )
    if failed:
        print(f"{failed} job(s) failed")


def teams_command(corpus: Corpus, args) -> None:
    by_video: dict[str, list[dict]] = {}
    for job in read_segments(corpus.segments_path, dives=True):
        by_video.setdefault(job["id"], []).append(job)
    todo = [
        jobs
        for vid, jobs in by_video.items()
        if (not args.ids or vid in args.ids)
        and (args.redo or not teams.teams_path(corpus.root, jobs[0]["video"]).exists())
    ]
    print(f"{len(todo)} of {len(by_video)} videos to label", flush=True)
    for n, jobs in enumerate(todo, 1):
        started = time.monotonic()
        try:
            labels = teams.label_video(corpus.root, jobs)
        except (OSError, subprocess.CalledProcessError) as e:
            print(f"[{n}/{len(todo)}] {jobs[0]['id']}: failed: {e}")
            continue
        kinds = Counter(label["team"] for label in labels.values())
        print(
            f"[{n}/{len(todo)}] {jobs[0]['id']} ({jobs[0]['channel']}): "
            + ", ".join(f"{kind} {count}" for kind, count in kinds.most_common())
            + f" ({time.monotonic() - started:.0f} s)",
            flush=True,
        )


REFUSED_EXIT = 75
"""The exit code after YouTube refused us (:class:`agentzero.corpus.youtube.Refused`):
try again the next day."""


def main() -> None:
    try:
        commands()
    except youtube.Refused as error:
        print(f"YouTube refused: {error}", flush=True)
        raise SystemExit(REFUSED_EXIT) from None


def commands() -> None:
    parser = argparse.ArgumentParser(
        prog="agentzero-corpus", description=__doc__.split("\n")[0]
    )
    parser.add_argument(
        "--corpus", type=Path, default=DEFAULT_ROOT, help="corpus folder"
    )
    parser.add_argument(
        "--staging", type=Path, default=DEFAULT_STAGING, help="local staging folder"
    )
    parser.add_argument(
        "--gameplay-vision", type=Path, default=hud.GAMEPLAY_VISION, help="HUD reader"
    )
    commands = parser.add_subparsers(dest="command", required=True)

    listing = commands.add_parser("list", help="list channels into the manifest")
    listing.add_argument(
        "urls", nargs="*", help="channel, tab or playlist URLs, or channel names"
    )

    filtering = commands.add_parser("filter", help="apply the metadata rules")
    filtering.add_argument(
        "-v", "--verbose", action="store_true", help="one line per video"
    )

    def check_args(p):
        p.add_argument("--limit", type=int, help="check at most this many videos")
        p.add_argument(
            "--recheck", action="store_true", help="check checked videos again"
        )

    def download_args(p):
        p.add_argument(
            "--target-hours",
            type=float,
            default=100.0,
            help="Salmon Run hours to reach",
        )
        p.add_argument(
            "--min-free-gb",
            type=float,
            default=MIN_FREE_GB,
            help="free space the local disk keeps",
        )
        p.add_argument(
            "--limit-rate",
            default=pipeline.LIMIT_RATE,
            help="yt-dlp's rate limit, bytes/s ('' for none)",
        )
        p.add_argument(
            "--format", default=youtube.DOWNLOAD_FORMAT, help="yt-dlp format"
        )
        p.add_argument("--max", type=int, help="download at most this many videos")

    checking = commands.add_parser("check", help="visual check of the candidates")
    checking.add_argument("--ids", nargs="+", help="check these videos (again)")
    check_args(checking)

    downloading = commands.add_parser(
        "download", help="download kept videos, cut and move them"
    )
    downloading.add_argument("--ids", nargs="+", help="download these videos")
    download_args(downloading)

    cutting = commands.add_parser(
        "cut", help="finish staged videos; --redo cuts the corpus again"
    )
    cutting.add_argument("--ids", nargs="+", help="only these videos")
    cutting.add_argument(
        "--redo", action="store_true", help="cut videos already cut again"
    )

    localling = commands.add_parser(
        "local", help="video files on disk into the corpus, marked"
    )
    localling.add_argument("sources", nargs="+", type=Path, help="folders or files")
    localling.add_argument("--folder", default="own", help="folder in the corpus")
    localling.add_argument("--channel", default="own archive")
    localling.add_argument("--player", required=True, help="who plays")
    localling.add_argument("--dataset", required=True, help="the dataset's name")
    localling.add_argument(
        "--provenance", required=True, help="where the videos come from"
    )
    localling.add_argument("--prefix", default="own-", help="the ids' prefix")
    localling.add_argument("--ids", nargs="+", help="only these videos")
    localling.add_argument("--max", type=int, help="finish at most this many")
    localling.add_argument(
        "--min-free-gb",
        type=float,
        default=MIN_FREE_GB,
        help="free space the local disk keeps",
    )

    running = commands.add_parser("run", help="check and download at once")
    check_args(running)
    download_args(running)

    commands.add_parser("status", help="counts and hours at each stage")

    diving = commands.add_parser("dives", help="the jobs thrown on purpose")
    diving.add_argument("--all", action="store_true", help="every lost job")
    diving.add_argument(
        "--clips", type=Path, help="write clips of the borderline cases here"
    )
    diving.add_argument("--count", type=int, default=6, help="clips to write")

    egging = commands.add_parser(
        "eggs", help="golden eggs and players standing per job"
    )
    egging.add_argument("--channels", nargs="+", help="only these channels")
    egging.add_argument(
        "--jobs", nargs="+", help="only these jobs, as <video id>:<job>"
    )
    egging.add_argument("--dives", action="store_true", help="the dives too")
    egging.add_argument("--redo", action="store_true", help="read jobs read before")
    egging.add_argument("--limit", type=int, help="read at most this many jobs")
    egging.add_argument(
        "--every", type=float, default=eggs.EVERY_S, help="seconds between samples"
    )
    egging.add_argument("--clips", type=Path, help="keep the HUD clips here")

    teaming = commands.add_parser(
        "teams", help="fixed team or random teammates per job"
    )
    teaming.add_argument("--ids", nargs="+", help="only these videos")
    teaming.add_argument("--redo", action="store_true", help="label videos again")
    args = parser.parse_args()  # fmt: skip

    corpus = Corpus(args.corpus, args.staging)
    corpus.make_dirs()
    if args.command == "list":
        return list_command(corpus, args)
    if args.command == "filter":
        return filter_command(corpus, args)
    if args.command == "status":
        return status_command(corpus, args)
    if args.command == "dives":
        return dives_command(corpus, args)
    if args.command == "eggs":
        return eggs_command(corpus, args)
    if args.command == "teams":
        return teams_command(corpus, args)

    stop = pipeline.Stop()
    stop.install()
    binary = args.gameplay_vision
    with ExitStack() as locks:
        if args.command in ("check", "run"):
            locks.enter_context(run_lock(corpus, "check"))
        if args.command in ("download", "cut", "local", "run"):
            locks.enter_context(run_lock(corpus, "download"))
        if args.command == "check":
            pipeline.check_all(corpus, stop, binary, args.ids, args.limit, args.recheck)
        elif args.command == "cut":
            pipeline.cut_all(corpus, stop, binary, args.ids, args.redo)
        elif args.command == "local":
            marks = {"player": args.player, "dataset": args.dataset}
            marks["provenance"] = args.provenance
            local.import_all(
                corpus, stop, args.sources, args.folder, args.channel, marks,
                args.prefix, binary, args.min_free_gb, args.ids, args.max,
            )  # fmt: skip
        elif args.command == "download":
            pipeline.download_all(
                corpus, stop, args.target_hours, args.min_free_gb,
                args.limit_rate or None, args.format, binary, args.max, args.ids,
            )  # fmt: skip
        elif args.command == "run":
            checker = threading.Thread(
                target=pipeline.check_all,
                args=(corpus, stop, binary, None, args.limit, args.recheck),
                name="check",
                daemon=True,
            )
            checker.start()
            pipeline.download_all(
                corpus, stop, args.target_hours, args.min_free_gb,
                args.limit_rate or None, args.format, binary, args.max,
                checking=checker.is_alive,
            )  # fmt: skip
            while checker.is_alive():
                checker.join(1)


if __name__ == "__main__":
    main()
