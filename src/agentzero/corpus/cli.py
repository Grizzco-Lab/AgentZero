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
- ``cut``: finish staged videos; ``--redo`` scans the corpus's videos again;
- ``run``: ``check`` and ``download`` at once (downloads start with the
  first kept videos and wait for more while the check runs);
- ``status``: counts and hours at each stage.

``check``, ``download``, ``cut`` and ``run`` hold a lock in the staging
folder (``check.lock``, ``download.lock``) that names their process id:
``kill <pid>`` stops them cleanly, and running them again resumes.
"""

import argparse
import fcntl
import os
import threading
from collections import Counter
from contextlib import ExitStack, contextmanager
from pathlib import Path

from agentzero.corpus import hud, pipeline, rules, youtube
from agentzero.corpus.store import (
    DEFAULT_ROOT,
    DEFAULT_STAGING,
    GB,
    MIN_FREE_GB,
    Corpus,
    free_gb,
    now,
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
    jobs = sum(len((e.get("cut") or {}).get("jobs") or []) for e in done)
    print(f"Segments   {jobs:>5} jobs ({corpus.segments_path.name})")
    for name in ("check", "download"):
        lock = corpus.staging / f"{name}.lock"
        if lock.is_file() and lock.read_text().strip():
            try:
                with lock.open() as f:
                    fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                print(f"Running    {name} (pid {lock.read_text().strip()})")


def main() -> None:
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
        "cut", help="finish staged videos; --redo scans the corpus again"
    )
    cutting.add_argument("--ids", nargs="+", help="only these videos")
    cutting.add_argument(
        "--redo", action="store_true", help="scan videos already cut again"
    )

    running = commands.add_parser("run", help="check and download at once")
    check_args(running)
    download_args(running)

    commands.add_parser("status", help="counts and hours at each stage")
    args = parser.parse_args()  # fmt: skip

    corpus = Corpus(args.corpus, args.staging)
    corpus.make_dirs()
    if args.command == "list":
        return list_command(corpus, args)
    if args.command == "filter":
        return filter_command(corpus, args)
    if args.command == "status":
        return status_command(corpus, args)

    stop = pipeline.Stop()
    stop.install()
    binary = args.gameplay_vision
    with ExitStack() as locks:
        if args.command in ("check", "run"):
            locks.enter_context(run_lock(corpus, "check"))
        if args.command in ("download", "cut", "run"):
            locks.enter_context(run_lock(corpus, "download"))
        if args.command == "check":
            pipeline.check_all(corpus, stop, binary, args.ids, args.limit, args.recheck)
        elif args.command == "cut":
            pipeline.cut_all(corpus, stop, binary, args.ids, args.redo)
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
