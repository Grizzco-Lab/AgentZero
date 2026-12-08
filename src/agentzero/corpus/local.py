"""Video files on disk as a corpus of their own: the player's own recordings.

``agentzero-corpus --corpus DIR --staging DIR local SOURCE ...`` takes video
files (a folder's, or files named) instead of YouTube videos: each is a
manifest entry (:func:`register`) with its file (``local``: ``path``,
``bytes``, ``modified``) and the marks every job of it carries into the
segment index (:data:`agentzero.corpus.store.MARK_FIELDS`: ``player``,
``dataset``, ``provenance``), so training can take the corpus in, leave it
out or weigh it. A corpus of such files is kept apart from the top players'
(its own folder: only top players' public videos go into ``TopPlayers``).

Each file is then copied into the staging folder (:func:`fetch`; from an
rclone mount through ``rclone copyto``, so the mount's cache does not fill
with the source) and finished as a download is
(:meth:`agentzero.corpus.pipeline.Finisher.finish`): transcoded to 720p30,
cut into jobs by the HUD, its dives marked, moved into the corpus as
``<folder>/<id>.mp4`` and indexed. The source is only read. A file that
fails is recorded (``download.status`` ``failed``, ``attempts``) and left
after :data:`agentzero.corpus.pipeline.MAX_FAILURES` attempts; one at a
time, oldest first, resumable (a file done is skipped).

Ids are ``<prefix><date>_<time>`` for files named by their start time
(``2024-01-02_18-59-53.mkv``, ``2025-04-05 15-07-55.mkv``), else the name's
ASCII letters and digits, a hash of the name when they are too few, shortened
with one when too many
(:func:`video_id`); ``date`` comes from the name, else from the file's
modification time (``date_from``).
"""

import hashlib
import re
import shutil
import subprocess
from datetime import datetime
from pathlib import Path

from agentzero.corpus import hud, pipeline, transcode
from agentzero.corpus.store import GB, MIN_FREE_GB, Corpus, now, rclone_remote

SUFFIXES = (".mkv", ".mp4", ".mov", ".webm", ".flv", ".ts")
"""File types taken from a folder."""

STAMP = re.compile(r"(\d{4}-\d{2}-\d{2})[_ ](\d{2}-\d{2}-\d{2})")
"""A file name that is its start time (OBS's default)."""

MIN_ID, MAX_ID = 4, 32
"""Shortest and longest id made from a name: a shorter one is the name's
hash, a longer one is shortened with it."""


def video_id(path: Path, prefix: str) -> str:
    """The corpus id of a file (see the module)."""
    stamp = STAMP.fullmatch(path.stem)
    if stamp:
        return f"{prefix}{stamp[1]}_{stamp[2]}"
    slug = re.sub(r"[^A-Za-z0-9]+", "-", path.stem).strip("-")
    digest = hashlib.sha1(path.name.encode()).hexdigest()[:8]
    if len(slug) < MIN_ID:
        return f"{prefix}{digest}"
    if len(slug) > MAX_ID:
        return f"{prefix}{slug[: MAX_ID - 9].rstrip('-')}-{digest}"
    return f"{prefix}{slug}"


def file_date(path: Path, modified: float) -> tuple[str, str]:
    """A file's date (``YYYY-MM-DD``) and where it comes from: its name when
    that is a start time, else its modification time."""
    stamp = STAMP.search(path.stem)
    if stamp:
        return stamp[1], "file name"
    return datetime.fromtimestamp(modified).astimezone().date().isoformat(), "modified"


def source_files(sources: list[Path]) -> list[Path]:
    """The video files of ``sources`` (folders' files of :data:`SUFFIXES`,
    hidden ones left out, and files named), by name."""
    files = []
    for source in sources:
        if source.is_dir():
            files += [
                p
                for p in source.iterdir()
                if p.is_file()
                and p.suffix.lower() in SUFFIXES
                and not p.name.startswith(".")
            ]
        else:
            files.append(source)
    return sorted(set(files), key=lambda p: p.name)


def register(
    corpus: Corpus,
    files: list[Path],
    folder: str,
    channel: str,
    marks: dict,
    prefix: str,
) -> list[dict]:
    """Add the files to the manifest (an entry already there gets its file
    and marks again, its steps kept); the manifest's entries."""
    new = []
    for path in files:
        stat = path.stat()
        date, date_from = file_date(path, stat.st_mtime)
        new.append(
            {
                "id": video_id(path, prefix),
                "title": path.name,
                "date": date,
                "date_from": date_from,
                "channel": channel,
                "folder": folder,
                **marks,
                "local": {
                    "path": str(path),
                    "bytes": stat.st_size,
                    "modified": datetime.fromtimestamp(stat.st_mtime)
                    .astimezone()
                    .isoformat(timespec="seconds"),
                },
            }
        )
    ids = [e["id"] for e in new]
    clashes = {i for i in ids if ids.count(i) > 1}
    if clashes:
        raise SystemExit(f"files share an id: {', '.join(sorted(clashes))}")
    return corpus.update(new=new)


def pending(entries: list[dict]) -> list[dict]:
    """The local entries still to finish, by date and name: not done, not
    failed :data:`~agentzero.corpus.pipeline.MAX_FAILURES` times."""
    todo = [
        e
        for e in entries
        if e.get("local")
        and (e.get("download") or {}).get("status") != "done"
        and (e.get("download") or {}).get("attempts", 0) < pipeline.MAX_FAILURES
    ]
    return sorted(todo, key=lambda e: (e.get("date") or "", e["title"]))


def copy_command(source: Path, target: Path) -> list[str] | None:
    """``rclone copyto`` from the remote behind ``source`` when it lies on an
    rclone mount (reading through the mount would fill its cache), else
    None."""
    remote = rclone_remote(source)
    if remote is None or shutil.which("rclone") is None:
        return None
    return ["rclone", "copyto", remote, str(target)]


def fetch(
    corpus: Corpus,
    source: Path,
    staged: Path,
    stop: pipeline.Stop,
    min_free_gb: float = MIN_FREE_GB,
) -> None:
    """Copy a source file into the staging folder as ``staged`` (unless a
    copy of its size is there), under a temporary name."""
    size = source.stat().st_size
    if staged.is_file() and staged.stat().st_size == size:
        return
    needed = min_free_gb + 3 * size / GB
    if not pipeline.wait_for_space(corpus, needed, stop):
        raise RuntimeError(f"less than {needed:.0f} GB free to stage it")
    tmp = staged.with_name(f".{staged.name}.partial")
    tmp.unlink(missing_ok=True)
    command = copy_command(source, tmp)
    corpus.log(f"{staged.stem}: copying {size / GB:.1f} GB from {source}")
    if command is None:
        with source.open("rb") as f, tmp.open("wb") as out:
            while chunk := f.read(64 << 20):
                if stop.stopped:
                    raise pipeline.Stopped
                out.write(chunk)
    else:
        child = subprocess.Popen(
            command,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
            text=True,
        )
        stop.track(child)
        _, error = child.communicate()
        if stop.stopped:
            tmp.unlink(missing_ok=True)
            raise pipeline.Stopped
        if child.returncode != 0:
            tmp.unlink(missing_ok=True)
            raise RuntimeError(f"rclone copyto: {error.strip()[-300:]}")
    if tmp.stat().st_size != size:
        raise OSError(f"{tmp} does not have the size of {source}")
    tmp.replace(staged)


def finish_one(
    corpus: Corpus, finisher: pipeline.Finisher, entry: dict, min_free_gb: float
) -> None:
    """Stage one local file and finish it (see the module); a failure is
    recorded in the manifest and the staged copy removed."""
    source = Path(entry["local"]["path"])
    staged = corpus.staged_path(entry)
    attempts = (entry.get("download") or {}).get("attempts", 0)
    try:
        fetch(corpus, source, staged, finisher.stop, min_free_gb)
        info = pipeline.probe(staged)
        if not transcode.needed(info) and source.suffix.lower() != ".mp4":
            raise RuntimeError(f"a {source.suffix} file needs no transcode")
        download = {"status": "downloaded", "format": "local", "at": now()}
        corpus.update({entry["id"]: {"download": download}})
        finisher.finish(corpus.by_id()[entry["id"]])
    except pipeline.Stopped:
        raise
    except Exception as error:  # noqa: BLE001 - recorded, the next file goes on
        if finisher.stop.stopped:
            raise pipeline.Stopped from None
        corpus.log(f"{entry['id']}: failed: {error}")
        failed = {"status": "failed", "error": str(error)[-300:]}
        failed |= {"attempts": attempts + 1, "at": now()}
        corpus.update({entry["id"]: {"download": failed}})
        pipeline.remove_partial(corpus, entry["id"])
        staged.unlink(missing_ok=True)


def import_all(
    corpus: Corpus,
    stop: pipeline.Stop,
    sources: list[Path],
    folder: str,
    channel: str,
    marks: dict,
    prefix: str,
    binary: Path = hud.GAMEPLAY_VISION,
    min_free_gb: float = MIN_FREE_GB,
    ids: list[str] | None = None,
    limit: int | None = None,
) -> int:
    """Register the sources' files and finish those still to finish (only
    ``ids`` when given, at most ``limit``); the number finished or failed
    in this run."""
    entries = register(corpus, source_files(sources), folder, channel, marks, prefix)
    todo = [e for e in pending(entries) if not ids or e["id"] in ids]
    corpus.log(f"local: {len(todo)} file(s) to finish of {len(entries)}")
    finisher = pipeline.Finisher(corpus, stop, binary, min_free_gb)
    count = 0
    try:
        for entry in todo[:limit]:
            if stop.stopped:
                break
            finish_one(corpus, finisher, entry, min_free_gb)
            count += 1
    except pipeline.Stopped:
        corpus.log("local: stopped")
    corpus.write_segments()
    return count
