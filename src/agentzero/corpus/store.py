"""The corpus folder and the local staging folder.

The corpus folder (:data:`DEFAULT_ROOT`, a Dropbox folder through its
rclone mount; ``AGENTZERO_CORPUS`` or ``--corpus`` elsewhere) holds

- ``manifest.jsonl``: one line per video listed (see :mod:`agentzero.corpus`
  for the fields), rewritten whole under a lock (:meth:`Corpus.update`), so
  several commands may run at once;
- ``segments.jsonl``: the segment index, rebuilt from the manifest
  (:meth:`Corpus.write_segments`), read with :func:`read_segments`;
- ``channels.toml``: the channels (``[[channel]]`` with ``name``, ``url``
  and ``state``: ``active`` ones are what ``list`` lists by default,
  ``queued`` ones wait until listed by name or made active);
- ``<channel>/<id>.mp4``, with ``<id>.wave_starts.json``,
  ``<id>.sightings.json`` and ``<id>.track.jsonl.gz``: the downloaded
  videos, one folder per channel (its handle), with the HUD reader's wave
  table, sightings and track.

Nothing is written there half done: files are copied under a hidden
temporary name and renamed (:meth:`Corpus.publish`). Downloads, the HUD
scan and the visual check's samples happen in the staging folder on the
local disk (:data:`DEFAULT_STAGING`), which also keeps ``corpus.log``;
a finished video is moved into the corpus and deleted there. On an rclone
mount, :meth:`Corpus.uploaded` asks the remote whether a moved file has
arrived, so that the mount's cache on the local disk does not pile up.
"""

try:
    import fcntl
except ImportError:  # Windows: the corpus is read there, never written
    fcntl = None
import json
import os
import shutil
import subprocess
import time
import tomllib
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path
from urllib.parse import quote

DEFAULT_ROOT = Path(
    os.environ.get("AGENTZERO_CORPUS", "/home/cjr/DropboxRemote/SalmonRun/TopPlayers")
)
"""The corpus folder (``AGENTZERO_CORPUS`` overrides it)."""

DEFAULT_STAGING = Path(
    os.environ.get(
        "AGENTZERO_CORPUS_STAGING", Path.home() / ".cache" / "agentzero" / "corpus"
    )
)
"""The local staging folder (``AGENTZERO_CORPUS_STAGING`` overrides it)."""

MIN_FREE_GB = 100.0
"""Free space the local disk keeps, the downloads and the rclone mount's
cache of files being uploaded included."""

GB = 1e9

DIVE_FIELDS = ("ending", "dive", "dive_score", "dive_reason", "dive_at_s")
"""What a segment line carries from :func:`agentzero.corpus.dives.mark`."""

MARK_FIELDS = ("player", "dataset", "provenance")
"""What a segment line carries from its video's entry when the entry has
them: who plays, the dataset it belongs to and where it comes from (the
player's own recordings, :mod:`agentzero.corpus.local`), so training can
take a corpus in, leave it out or weigh it."""


def now() -> str:
    """The local time, to the second."""
    return datetime.now().astimezone().isoformat(timespec="seconds")


def write_atomic(path: Path, data: bytes) -> None:
    """Write a file under a hidden temporary name, then rename it."""
    tmp = path.with_name(f".{path.name}.tmp")
    tmp.write_bytes(data)
    os.replace(tmp, path)


def free_gb(path: Path) -> float:
    """Free space on the file system that holds ``path``, in GB."""
    return shutil.disk_usage(path).free / GB


def rclone_remote(path: Path, mounts: str | None = None) -> str | None:
    """The rclone remote path behind a path on an rclone mount, else None
    (``mounts``: the text of ``/proc/mounts``, read when not given)."""
    if mounts is None:
        try:
            mounts = Path("/proc/mounts").read_text()
        except OSError:
            return None
    path = Path(os.path.abspath(path))
    best = None
    for line in mounts.splitlines():
        fields = line.split()
        if len(fields) < 3 or fields[2] != "fuse.rclone":
            continue
        remote, point = (f.replace("\\040", " ") for f in fields[:2])
        if (path == Path(point) or Path(point) in path.parents) and (
            best is None or len(point) > len(best[1])
        ):
            best = (remote, point)
    if best is None:
        return None
    rest = path.relative_to(best[1]).as_posix()
    return best[0].rstrip("/") + ("" if rest == "." else "/" + rest)


class Corpus:
    """The corpus folder, its manifest and segment index, and the staging
    folder."""

    def __init__(self, root: Path = DEFAULT_ROOT, staging: Path = DEFAULT_STAGING):
        self.root = Path(root)
        self.staging = Path(staging)
        self.manifest_path = self.root / "manifest.jsonl"
        self.segments_path = self.root / "segments.jsonl"
        self.channels_path = self.root / "channels.toml"
        self.log_path = self.staging / "corpus.log"

    def make_dirs(self) -> None:
        self.root.mkdir(parents=True, exist_ok=True)
        self.staging.mkdir(parents=True, exist_ok=True)

    def log(self, message: str) -> None:
        """Print a line with the time and append it to ``corpus.log``."""
        line = f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {message}"
        print(line, flush=True)
        self.staging.mkdir(parents=True, exist_ok=True)
        with self.log_path.open("a") as f:
            f.write(line + "\n")

    @contextmanager
    def locked(self):
        """Hold the manifest's lock (flock; the rclone mount keeps it for the
        processes of this machine)."""
        if fcntl is None:
            raise OSError("the manifest's lock needs fcntl: write the corpus on Linux")
        self.root.mkdir(parents=True, exist_ok=True)
        with (self.root / ".manifest.lock").open("a") as f:
            fcntl.flock(f, fcntl.LOCK_EX)
            try:
                yield
            finally:
                fcntl.flock(f, fcntl.LOCK_UN)

    def channels(self) -> list[dict]:
        """The channels of ``channels.toml``: ``name``, ``url`` and
        ``state`` (``active``, the default, or ``queued``)."""
        if not self.channels_path.is_file():
            return []
        data = tomllib.loads(self.channels_path.read_text())
        return [{"state": "active", **c} for c in data.get("channel", [])]

    def entries(self) -> list[dict]:
        """The manifest's entries, in listing order."""
        if not self.manifest_path.is_file():
            return []
        return [
            json.loads(line)
            for line in self.manifest_path.read_text().splitlines()
            if line.strip()
        ]

    def by_id(self) -> dict[str, dict]:
        return {e["id"]: e for e in self.entries()}

    def update(
        self, changes: dict[str, dict] | None = None, new: list[dict] = ()
    ) -> list[dict]:
        """Under the lock, read the manifest, merge ``changes`` (id to
        fields, replacing those fields), append the ``new`` entries whose
        ids it lacks (or merge them into the entry of the same id), write
        it back and return it."""
        with self.locked():
            entries = self.entries()
            index = {e["id"]: e for e in entries}
            for entry in new:
                if entry["id"] in index:
                    index[entry["id"]].update(entry)
                else:
                    entries.append(entry)
                    index[entry["id"]] = entry
            for video_id, fields in (changes or {}).items():
                if video_id in index:
                    index[video_id].update(fields)
            text = "".join(json.dumps(e, ensure_ascii=False) + "\n" for e in entries)
            write_atomic(self.manifest_path, text.encode())
            return entries

    def video_path(self, entry: dict) -> Path:
        """Where a video lives in the corpus."""
        return self.root / entry["folder"] / f"{entry['id']}.mp4"

    def staged_path(self, entry: dict) -> Path:
        """Where a video is downloaded to."""
        return self.staging / f"{entry['id']}.mp4"

    def publish(self, source: Path, target: Path) -> None:
        """Copy a finished file into the corpus under a hidden temporary
        name, rename it into place, and check its size."""
        target.parent.mkdir(parents=True, exist_ok=True)
        tmp = target.with_name(f".{target.name}.partial")
        shutil.copyfile(source, tmp)
        os.replace(tmp, target)
        if target.stat().st_size != source.stat().st_size:
            raise OSError(f"{target} does not have the size of {source}")

    def uploaded(self, path: Path) -> bool | None:
        """Whether a file on an rclone mount is on the remote with its local
        size (None when the folder is not an rclone mount, or rclone cannot
        tell)."""
        remote = rclone_remote(path)
        if remote is None or shutil.which("rclone") is None:
            return None
        try:
            proc = subprocess.run(
                ["rclone", "lsjson", "--files-only", "--no-mimetype", remote],
                check=False,
                capture_output=True,
                text=True,
                timeout=120,
            )
            listed = json.loads(proc.stdout) if proc.returncode == 0 else []
        except subprocess.TimeoutExpired, json.JSONDecodeError:
            return None
        return bool(listed) and listed[0].get("Size") == path.stat().st_size

    def write_segments(self, entries: list[dict] | None = None) -> int:
        """Rebuild ``segments.jsonl`` from the manifest: one line per job of
        every video in the corpus, with how it ended and whether it was a
        dive (:mod:`agentzero.corpus.dives`); returns the number of
        lines."""
        lines = []
        for entry in entries if entries is not None else self.entries():
            cut = entry.get("cut") or {}
            if (entry.get("download") or {}).get("status") != "done":
                continue
            video = entry["download"]["file"]
            for number, job in enumerate(cut.get("jobs") or []):
                lines.append(
                    {
                        "video": video,
                        "id": entry["id"],
                        "channel": entry.get("channel"),
                        "date": entry.get("date"),
                        "job": number,
                        "start_s": job["start_s"],
                        "end_s": job["end_s"],
                        "waves": job["waves"],
                        "width": entry["download"].get("width"),
                        "height": entry["download"].get("height"),
                        "fps": entry["download"].get("fps"),
                        **{k: job[k] for k in DIVE_FIELDS if k in job},
                        **{k: entry[k] for k in MARK_FIELDS if k in entry},
                    }
                )
        text = "".join(json.dumps(line, ensure_ascii=False) + "\n" for line in lines)
        write_atomic(self.segments_path, text.encode())
        return len(lines)


def read_segments(path: Path, dives: bool = False) -> list[dict]:
    """The jobs of a segment index (``segments.jsonl``) in order, the dives
    (``dive``: thrown on purpose) left out unless ``dives``; a line cut
    short (the file being rewritten) is skipped."""
    jobs = []
    for line in Path(path).read_text().splitlines():
        try:
            job = json.loads(line)
        except json.JSONDecodeError:
            continue
        if dives or not job.get("dive"):
            jobs.append(job)
    return jobs


def video_url(url: str, corpus: Path, video: str) -> str:
    """Where an HTTP server of the corpora's parent folder (``url``, e.g.
    this host's Dropbox mount served to win11 through an ssh tunnel) serves
    a video of the corpus folder ``corpus`` (``video``, as its
    ``segments.jsonl`` names it): ``<url>/<corpus folder's name>/<video>``,
    percent-encoded (channel folders are often not ASCII)."""
    return f"{url.rstrip('/')}/{quote(f'{Path(corpus).name}/{video}')}"
