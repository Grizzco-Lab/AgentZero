"""The corpus's long steps: the visual check, the downloads and the cut.

Each is resumable (the manifest says what is done; a partial download
continues), paced (pauses between requests and videos, a rate limit) and
stops cleanly on SIGTERM or Ctrl-C (:class:`Stop`): child processes are
ended, a partial download stays for the next run, and a file being moved
into the corpus is finished first.

**Visual check** (:func:`check_video`). The video's metadata is read again
(exact date, description, tags) and the filter decides once more; then
:func:`sample_points` spreads points over the video, and at each one
the HLS segment of the 360p format that holds it (about 5 s, a few hundred
kB) is fetched and read by the HUD reader at one frame per second. A point
shows Salmon Run when its readings show a wave's countdown running
(:func:`agentzero.corpus.hud.salmon_point`). A video with at least one
such point is kept; its share of the readable points estimates how much of
it is in a job's waves (the lobby, loading and results are not).

**Downloads** (:func:`download_all`). Kept videos, most Salmon Run first
(share in tenths), newest first within, go to the staging folder with
yt-dlp (:data:`~agentzero.corpus.youtube.DOWNLOAD_FORMAT`), one at a time
with a pause between them, until the Salmon Run hours downloaded reach the
target (cut hours where known, else the check's estimate). The local disk
keeps :data:`~agentzero.corpus.store.MIN_FREE_GB` free: a download starts
only with room for it twice (the staged copy and the rclone mount's cache
of it), and is stopped if the disk runs low. At most two videos are in the
staging folder: one downloading, one being finished.

**Finishing** (:class:`Finisher`, and the ``cut`` command). A video
faster than 30 fps is transcoded to 30 fps
(:func:`agentzero.corpus.transcode.transcode`). The HUD reader scans the
video (:func:`agentzero.corpus.hud.scan`); a transcode's HUD is also read
at a few moments of its waves in both files, which must agree, before it
replaces the download. The jobs (:func:`agentzero.corpus.hud.jobs`) go to
the manifest and the segment index, and the video with its HUD files
(:data:`CUT_FILES`) is moved into the corpus once the video moved before it
has reached the remote (at most :data:`UPLOAD_WAIT_S`), so that the mount's
cache holds one video at a time.

**Converting** (:func:`convert_order`). While the downloads leave it
nothing to finish, the finisher converts the corpus's videos faster than
30 fps (downloaded before the transcode existed) one at a time: each is
copied into the staging folder, finished as a download is, and replaces
the corpus's file (a temporary name, then renamed over it).
"""

import gzip
import json
import os
import queue
import random
import shutil
import signal
import subprocess
import tempfile
import threading
import time
from collections.abc import Callable
from pathlib import Path

from agentzero.corpus import dives, hud, rules, transcode, youtube
from agentzero.corpus.store import GB, MIN_FREE_GB, Corpus, free_gb, now

CHECK_METHOD = 3
"""Bumped when the visual check changes, so that ``check`` runs again."""

CUT_METHOD = 4
"""Bumped when the cut changes (``cut`` recomputes older cuts from the
stored HUD files); 3: dives (:mod:`agentzero.corpus.dives`); 4: jobs by
their pauses and the HUD seen between waves, numbers not read counted
within a job, endings from the cleaned counter."""

CHECK_EVERY_S = 1200.0
"""A sample point every 20 minutes of video..."""

CHECK_MIN_POINTS = 6
"""... but at least this many..."""

CHECK_MAX_POINTS = 16
"""... and at most this many."""

SEGMENT_PAUSE_S = (0.4, 1.2)
"""Pause between two segment requests (seconds, drawn evenly)."""

VIDEO_PAUSE_S = (2.0, 5.0)
"""Pause between two videos' checks."""

DOWNLOAD_PAUSE_S = (60.0, 180.0)
"""Pause between two downloads."""

LIMIT_RATE = "5M"
"""yt-dlp's download rate limit (bytes per second)."""

GB_PER_HOUR = 1.5
"""Disk a video takes per hour at 720p60 H.264 with AAC (YouTube's are
about 1.36), for the space check before its download: the download, its
transcode and the mount's cache of that take less than three times it."""

MAX_FAILURES = 3
"""Transient failures in a row (the network, a bot check) that end a run,
and failed downloads after which a video is left alone."""

FLUSH_EVERY_S = 120.0
"""How often the check writes its results to the manifest."""

UPLOAD_WAIT_S = 3 * 3600.0
"""Longest wait for the previous video to reach the remote."""

SPACE_WAIT_S = 2 * 3600.0
"""Longest wait for disk space (the mount's cache empties an hour after
an upload) before a run stops."""

MIN_AVAILABLE_GB = 8.0
"""Memory the host must have available before a step starts (a check, a
download, a HUD scan); below it the run waits. The run itself stays
under 1 GB (yt-dlp, ffmpeg and the HUD reader one at a time)."""

PARTIAL = ("downloading", "failed", "disk")
"""Download states that leave partial files in the staging folder."""


class Stopped(Exception):
    """The run was told to stop."""


class Stop:
    """Stopping on SIGTERM or Ctrl-C: a flag the loops look at, and the child
    processes to end at once."""

    def __init__(self):
        self.event = threading.Event()
        self.children: set[subprocess.Popen] = set()
        self.lock = threading.Lock()

    def install(self) -> None:
        for sig in (signal.SIGTERM, signal.SIGINT):
            signal.signal(sig, self.handle)

    def handle(self, signum, frame) -> None:
        self.event.set()
        with self.lock:
            for child in self.children:
                if child.poll() is None:
                    child.terminate()

    def track(self, child: subprocess.Popen) -> None:
        """Remember a child process, to end it on a stop."""
        with self.lock:
            self.children = {c for c in self.children if c.poll() is None}
            self.children.add(child)
        if self.stopped:
            child.terminate()

    @property
    def stopped(self) -> bool:
        return self.event.is_set()

    def wait(self, seconds: float) -> None:
        """Sleep, unless stopped (then raise :class:`Stopped`)."""
        if self.event.wait(max(0.0, seconds)):
            raise Stopped


def ffmpeg(args: list[str], stop: Stop, timeout: float = 300) -> None:
    """Run ffmpeg quietly, raising with its stderr on failure."""
    child = subprocess.Popen(
        ["ffmpeg", "-hide_banner", "-loglevel", "error", "-nostdin", "-y", *args],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.PIPE,
        text=True,
    )
    stop.track(child)
    try:
        _, stderr = child.communicate(timeout=timeout)
    except subprocess.TimeoutExpired:
        child.kill()
        child.communicate()
        raise RuntimeError(f"ffmpeg took more than {timeout:.0f} s") from None
    if child.returncode != 0:
        raise RuntimeError(f"ffmpeg: {stderr.strip()[-300:]}")


def probe(path: Path) -> dict:
    """A video's ``duration_s``, ``width``, ``height``, ``fps`` and codecs."""
    out = subprocess.run(
        ["ffprobe", "-v", "error", "-show_entries"]
        + ["stream=codec_type,codec_name,width,height,avg_frame_rate:format=duration"]
        + ["-of", "json", str(path)],
        capture_output=True,
        text=True,
        check=True,
    )
    data = json.loads(out.stdout)
    video = next(s for s in data["streams"] if s.get("codec_type") == "video")
    audio = next((s for s in data["streams"] if s.get("codec_type") == "audio"), {})
    num, _, den = video.get("avg_frame_rate", "0/1").partition("/")
    fps = float(num) / float(den) if float(den or 0) else None
    return {
        "duration_s": float(data["format"]["duration"]),
        "width": video.get("width"),
        "height": video.get("height"),
        "fps": None if fps is None else round(fps, 3),
        "vcodec": video.get("codec_name"),
        "acodec": audio.get("codec_name"),
    }


def sample_points(
    duration_s: float,
    every_s: float = CHECK_EVERY_S,
    min_points: int = CHECK_MIN_POINTS,
    max_points: int = CHECK_MAX_POINTS,
) -> list[float]:
    """Video times to sample: one every ``every_s`` (between the bounds),
    each in the middle of its share of the video."""
    count = min(max(round(duration_s / every_s), min_points), max_points)
    return [round((k + 0.5) * duration_s / count, 1) for k in range(count)]


def point_codes(readings: list[dict], counts: list[int]) -> tuple[str, list[int]]:
    """Each point's code from the readings of the sample video (frame ``i``
    at ``t = i``; point ``k`` has ``counts[k]`` frames, -1 when it could
    not be fetched): ``S`` Salmon Run (:func:`agentzero.corpus.hud.salmon_point`),
    ``h`` some reading but not that, ``.`` nothing, ``x`` not fetched; and
    the wave numbers read at the ``S`` points."""
    by_frame = {round(r["t"]): r for r in readings}
    codes, waves, first = [], set(), 0
    for count in counts:
        if count < 0:
            codes.append("x")
            continue
        seen = [by_frame[i] for i in range(first, first + count) if i in by_frame]
        first += count
        if hud.salmon_point(seen):
            codes.append("S")
            waves |= {r["wave"] for r in seen if r["wave"] is not None}
        elif any(r["timer"] is not None for r in seen):
            codes.append("h")
        else:
            codes.append(".")
    return "".join(codes), sorted(waves)


def check_result(codes: str, times: list[float], duration_s: float) -> dict:
    """The ``check`` fields from the points' codes."""
    readable = [c for c in codes if c != "x"]
    salmon = codes.count("S")
    share = salmon / len(readable) if readable else None
    if not readable:
        status = "failed"
    else:
        status = "kept" if salmon else "dropped"
    return {
        "status": status,
        "method": CHECK_METHOD,
        "at": now(),
        "points": codes,
        "times_s": times,
        "salmon_points": salmon,
        "share": None if share is None else round(share, 3),
        "salmon_h": None if share is None else round(share * duration_s / 3600, 2),
    }


def _frames(source: str, folder: Path, first: int, stop: Stop, **seek) -> int:
    """Decode one frame per second of a segment file (or of 5 s of a URL
    from ``seek['at']``) into ``folder`` as PNGs numbered from ``first``;
    returns how many."""
    before = len(list(folder.glob("*.png")))
    args = []
    if seek:
        headers = "".join(f"{k}: {v}\r\n" for k, v in seek["headers"].items())
        args = ["-headers", headers, "-ss", str(seek["at"])]
    args += ["-i", source]
    if seek:
        args += ["-t", "5"]
    args += ["-vf", "fps=1", "-start_number", str(first), str(folder / "%06d.png")]
    ffmpeg(args, stop, timeout=120)
    return len(list(folder.glob("*.png"))) - before


def check_video(
    corpus: Corpus, entry: dict, stop: Stop, binary: Path = hud.GAMEPLAY_VISION
) -> dict:
    """The visual check of one video: the manifest fields to change (its
    metadata, the filter's new verdict, and ``check`` unless the filter now
    excludes it)."""
    info = youtube.video_info(entry["id"])
    fields = youtube.metadata(info)
    fields["filter"] = rules.classify({**entry, **fields})
    if fields["filter"]["status"] != "candidate":
        return fields
    duration = fields["duration_s"] or entry.get("duration_s") or 0
    fmt = youtube.check_format(info)
    if fmt is None:
        fields["check"] = {
            "status": "failed",
            "method": CHECK_METHOD,
            "at": now(),
            "error": f"no {youtube.CHECK_HEIGHT}p format",
        }
        return fields
    hls = str(fmt.get("protocol", "")).startswith("m3u8")
    times = sample_points(duration)
    with tempfile.TemporaryDirectory(dir=corpus.staging, prefix="check-") as tmp:
        folder = Path(tmp) / "frames"
        folder.mkdir()
        segments, init = youtube.hls_segments(fmt) if hls else ([], b"")
        counts, total = [], 0
        for number, t in enumerate(times):
            if number:
                stop.wait(random.uniform(*SEGMENT_PAUSE_S))
            try:
                if hls:
                    segment = youtube.segment_at(segments, t)
                    data = youtube.http_get(segment.url, fmt.get("http_headers"))
                    path = Path(tmp) / "segment"
                    path.write_bytes(init + data)
                    got = _frames(str(path), folder, total, stop)
                else:
                    headers = {
                        **(fmt.get("http_headers") or {}),
                        "User-Agent": youtube.browser_user_agent(),
                    }
                    got = _frames(
                        fmt["url"], folder, total, stop, at=t, headers=headers
                    )
            except youtube.Transient as error:
                if "HTTP 429" in str(error):
                    raise
                got = -1
            except RuntimeError:
                if stop.stopped:
                    raise Stopped from None
                got = -1
            if got < 0:
                for png in folder.glob("*.png"):
                    if int(png.stem) >= total:
                        png.unlink()
            counts.append(got)
            total += max(got, 0)
        readings = []
        if total:
            samples = Path(tmp) / "samples.mkv"
            ffmpeg(["-framerate", "1", "-i", str(folder / "%06d.png")]
                   + ["-c:v", "ffv1", str(samples)], stop)  # fmt: skip
            readings = hud.sample_readings(samples, binary, stop.track)
    codes, waves = point_codes(readings, counts)
    fields["check"] = check_result(codes, times, duration)
    fields["check"]["waves"] = waves
    fields["check"]["format"] = fmt.get("format_id")
    return fields


def check_order(entries: list[dict], recheck: bool = False) -> list[dict]:
    """Candidates the check has not done (or all with ``recheck``), Salmon
    Run titles first, newest first within."""
    todo = [
        e
        for e in entries
        if (e.get("filter") or {}).get("status") == "candidate"
        and not e.get("unavailable")
        and (
            recheck
            or (e.get("check") or {}).get("method") != CHECK_METHOD
            or (e.get("check") or {}).get("status") == "failed"
        )
    ]
    todo.sort(key=lambda e: e.get("date") or "", reverse=True)
    todo.sort(key=lambda e: e["filter"]["kind"] != "salmon")
    return todo


def check_all(
    corpus: Corpus,
    stop: Stop,
    binary: Path = hud.GAMEPLAY_VISION,
    ids: list[str] | None = None,
    limit: int | None = None,
    recheck: bool = False,
) -> None:
    """Check every candidate not checked yet (or those of ``ids``)."""
    entries = corpus.entries()
    if ids:
        wanted = set(ids)
        todo = [e for e in entries if e["id"] in wanted]
    else:
        todo = check_order(entries, recheck)
    if limit is not None:
        todo = todo[:limit]
    corpus.log(f"check: {len(todo)} video(s) to check")
    changes, flushed, failures, refusal = {}, time.monotonic(), 0, None
    try:
        for number, entry in enumerate(todo, 1):
            if number > 1:
                stop.wait(random.uniform(*VIDEO_PAUSE_S))
            wait_for_memory(corpus, stop)
            started = time.monotonic()
            label = f"[{number}/{len(todo)}] {entry['id']}"
            try:
                fields = check_video(corpus, entry, stop, binary)
                failures = 0
            except youtube.Unavailable as error:
                fields = {"unavailable": str(error)}
                corpus.log(f"{label}: unavailable: {error}")
            except youtube.Refused as error:
                corpus.log(f"{label}: YouTube refused: {error}; check: stopping")
                refusal = error
                break
            except (youtube.Transient, RuntimeError, OSError, ValueError) as error:
                failures += 1
                corpus.log(f"{label}: failed ({failures} in a row): {error}")
                if failures >= MAX_FAILURES or "HTTP 429" in str(error):
                    corpus.log("check: stopping; run it again later")
                    break
                continue
            changes[entry["id"]] = fields
            check = fields.get("check")
            if check:
                share = check.get("share")
                corpus.log(
                    f"{label}: {check['status']} {check.get('points', '')} "
                    + (f"{share:.0%}, ~{check['salmon_h']:.1f} h Salmon Run " if share is not None else "")
                    + f"({time.monotonic() - started:.0f} s) {fields.get('title') or entry.get('title')}"
                )  # fmt: skip
            elif "filter" in fields:
                corpus.log(
                    f"{label}: now {fields['filter']['kind']}: {fields['filter']['reason']}"
                )
            if time.monotonic() - flushed >= FLUSH_EVERY_S:
                corpus.update(changes)
                changes, flushed = {}, time.monotonic()
    except Stopped:
        corpus.log("check: stopped")
    finally:
        if changes:
            corpus.update(changes)
    done = [e for e in corpus.entries() if (e.get("check") or {}).get("status")]
    kept = [e for e in done if e["check"]["status"] == "kept"]
    corpus.log(
        f"check: {len(done)} checked, {len(kept)} kept, "
        f"~{sum(e['check']['salmon_h'] or 0 for e in kept):.0f} h Salmon Run estimated"
    )
    if refusal is not None:
        raise refusal


def salmon_hours(entry: dict) -> float:
    """Salmon Run hours of a video: its jobs once cut, else the check's
    estimate."""
    cut = entry.get("cut")
    if cut:
        return cut["salmon_s"] / 3600
    return (entry.get("check") or {}).get("salmon_h") or 0.0


def download_order(entries: list[dict]) -> list[dict]:
    """Kept videos not downloaded yet (nor failed :data:`MAX_FAILURES`
    times): one whose download was interrupted or failed first (its partial
    files are there), then most Salmon Run first (share in tenths), newest
    first within."""
    todo = [
        e
        for e in entries
        if (e.get("check") or {}).get("status") == "kept"
        and not e.get("unavailable")
        and (e.get("download") or {}).get("status") not in ("done", "downloaded")
        and (e.get("download") or {}).get("attempts", 0) < MAX_FAILURES
    ]
    todo.sort(key=lambda e: e.get("date") or "", reverse=True)
    todo.sort(key=lambda e: -round(10 * (e["check"].get("share") or 0)))
    todo.sort(key=lambda e: (e.get("download") or {}).get("status") not in PARTIAL)
    return todo


def remove_partial(corpus: Corpus, video_id: str) -> None:
    """Delete a video's files in the staging folder (a download given up),
    its transcode included."""
    for path in corpus.staging.glob(f"{video_id}.*"):
        if path.is_file():
            path.unlink()
    (corpus.staging / f"{transcode.FPS}fps" / f"{video_id}.mp4").unlink(missing_ok=True)


def available_gb() -> float:
    """Memory the host has available (``MemAvailable``), in GB."""
    for line in Path("/proc/meminfo").read_text().splitlines():
        if line.startswith("MemAvailable:"):
            return int(line.split()[1]) * 1024 / GB
    return float("inf")


def wait_for_memory(corpus: Corpus, stop: Stop) -> None:
    """Wait until the host has :data:`MIN_AVAILABLE_GB` of memory available."""
    told = False
    while available_gb() < MIN_AVAILABLE_GB:
        if not told:
            corpus.log(
                f"waiting for memory: {available_gb():.1f} GB available, "
                f"{MIN_AVAILABLE_GB:.0f} GB wanted"
            )
            told = True
        stop.wait(30)


def wait_for_space(corpus: Corpus, needed_gb: float, stop: Stop) -> bool:
    """Wait (at most :data:`SPACE_WAIT_S`) until the local disk has
    ``needed_gb`` free; whether it has."""
    deadline = time.monotonic() + SPACE_WAIT_S
    told = False
    while free_gb(corpus.staging) < needed_gb:
        if time.monotonic() > deadline:
            return False
        if not told:
            corpus.log(
                f"waiting for disk space: {free_gb(corpus.staging):.0f} GB free, "
                f"{needed_gb:.0f} GB needed"
            )
            told = True
        stop.wait(60)
    return True


CUT_FILES = ("wave_starts.json", "sightings.json", "track.jsonl.gz")
"""What a cut leaves next to a video, as ``<id>.<name>``: the HUD reader's
wave table, the HUD's sightings (:func:`agentzero.corpus.hud.sightings`)
and its track (every sample's reading, gzipped), from which ``cut --redo``
recomputes the jobs without scanning the video again."""


def cut_video(
    corpus: Corpus,
    entry: dict,
    video: Path,
    duration_s: float | None,
    stop: Stop,
    binary: Path = hud.GAMEPLAY_VISION,
    stored: Path | None = None,
) -> dict:
    """The ``cut`` fields of a video (its jobs and their total ``salmon_s``)
    from the :data:`CUT_FILES` in the folder ``stored`` when they are
    there, else by scanning it, which writes them into the staging folder."""
    video_id = entry["id"]
    started = time.monotonic()
    files = [(stored or corpus.staging) / f"{video_id}.{name}" for name in CUT_FILES]
    if stored is None or not all(f.is_file() for f in files):
        wait_for_memory(corpus, stop)
        files = [corpus.staging / f"{video_id}.{name}" for name in CUT_FILES]
        track = corpus.staging / f"{video_id}.track.jsonl"
        hud.scan(video, files[0], hud.CUT_EVERY_S, binary, stop.track, track)
        with track.open("rb") as f, gzip.open(files[2], "wb") as out:
            shutil.copyfileobj(f, out)
        track.unlink()
        seen = hud.sightings(files[2], hud.CUT_EVERY_S)
        files[1].write_text(json.dumps({"every_s": hud.CUT_EVERY_S, "seen": seen}))
    table = json.loads(files[0].read_text())
    seen = json.loads(files[1].read_text())["seen"]
    jobs = hud.jobs(table["waves"], duration_s, seen)
    jobs = dives.mark(jobs, table["waves"], hud.track_readings(files[2]), duration_s)
    salmon_s = round(sum(j["end_s"] - j["start_s"] for j in jobs), 1)
    thrown = [j for j in jobs if j["dive"]]
    corpus.log(
        f"{video_id}: {len(jobs)} job(s), {len(thrown)} dive(s), "
        f"{salmon_s / 3600:.2f} h Salmon Run of {(duration_s or 0) / 3600:.2f} h "
        f"({time.monotonic() - started:.0f} s)"
    )
    return {
        "method": CUT_METHOD,
        "at": now(),
        "every_s": hud.CUT_EVERY_S,
        "jobs": jobs,
        "salmon_s": salmon_s,
        "dive_s": round(sum(j["end_s"] - j["start_s"] for j in thrown), 1),
        "hud_samples": table.get("hud_samples"),
        "samples": table.get("samples"),
    }


def publish_cut(corpus: Corpus, video_id: str, folder: Path) -> None:
    """Move a scan's :data:`CUT_FILES` from the staging folder into
    ``folder``."""
    for name in CUT_FILES:
        path = corpus.staging / f"{video_id}.{name}"
        corpus.publish(path, folder / path.name)
        path.unlink()


class Finisher(threading.Thread):
    """Finishes staged videos one at a time (transcodes them to 30 fps when
    faster, cuts them and moves them into the corpus), and with nothing to
    finish converts the videos of ``convert`` (ids, from
    :func:`convert_order`) the same way; after :meth:`close`, it ends once
    those are done too."""

    def __init__(
        self,
        corpus: Corpus,
        stop: Stop,
        binary: Path = hud.GAMEPLAY_VISION,
        min_free_gb: float = MIN_FREE_GB,
        convert: list[str] = (),
    ):
        super().__init__(name="finisher", daemon=True)
        self.corpus, self.stop, self.binary = corpus, stop, binary
        self.min_free_gb = min_free_gb
        self.convert = list(convert)
        self.queue: queue.Queue = queue.Queue()
        self.pending = 0
        self.lock = threading.Lock()
        self.previous: Path | None = None
        self.error: str | None = None

    def put(self, entry: dict) -> None:
        with self.lock:
            self.pending += 1
        self.queue.put(entry)

    def close(self) -> None:
        self.queue.put(None)

    def run(self) -> None:
        closed = False
        while not self.stop.stopped:
            try:
                entry = self.queue.get(timeout=10)
            except queue.Empty:
                entry = self.next_conversion()
                if entry is None and closed:
                    return
                if entry is not None:
                    self.work(entry, download=False)
                continue
            if entry is None:
                closed = True
            else:
                self.work(entry, download=True)

    def work(self, entry: dict, download: bool) -> None:
        """Finish a staged download, or convert a video of the corpus; a
        download that fails stays staged and stops the run (``error``), a
        conversion that fails is recorded and left alone after
        :data:`MAX_FAILURES` attempts."""
        try:
            if not self.stop.stopped:
                self.finish(entry)
        except Stopped:
            pass
        except Exception as error:  # noqa: BLE001 - reported, the run goes on
            if download:
                self.error = (
                    f"{entry['id']}: finishing failed, left in staging: {error}"
                )
                self.corpus.log(self.error)
            elif not self.stop.stopped:
                self.corpus.log(f"{entry['id']}: converting failed: {error}")
                attempts = (entry.get("transcode") or {}).get("attempts", 0) + 1
                failed = {"status": "failed", "error": str(error)[-300:]}
                failed |= {"attempts": attempts, "at": now()}
                self.corpus.update({entry["id"]: {"transcode": failed}})
                remove_partial(self.corpus, entry["id"])
        finally:
            if download:
                with self.lock:
                    self.pending -= 1

    def next_conversion(self) -> dict | None:
        """The next video of ``convert`` still to convert, as the manifest
        has it now."""
        while self.convert and not self.stop.stopped:
            entry = self.corpus.by_id().get(self.convert.pop(0))
            if entry is not None and convert_order([entry]):
                return entry
        return None

    def wait_upload(self) -> None:
        """Wait until the video moved before has reached the remote."""
        if self.previous is None:
            return
        deadline = time.monotonic() + UPLOAD_WAIT_S
        told = False
        while self.corpus.uploaded(self.previous) is False:
            if time.monotonic() > deadline:
                self.corpus.log(f"{self.previous.name}: still uploading, moving on")
                return
            if not told:
                self.corpus.log(f"waiting for {self.previous.name} to reach the remote")
                told = True
            self.stop.wait(60)

    def fetch(self, source: Path, staged: Path) -> None:
        """Copy a video of the corpus into the staging folder (unless a copy
        of its size is there), under a temporary name, a chunk at a time."""
        size = source.stat().st_size
        if staged.is_file() and staged.stat().st_size == size:
            return
        needed = self.min_free_gb + 3 * size / GB
        if not wait_for_space(self.corpus, needed, self.stop):
            raise RuntimeError(f"less than {needed:.0f} GB free to convert it")
        tmp = staged.with_name(f".{staged.name}.partial")
        with source.open("rb") as f, tmp.open("wb") as out:
            while chunk := f.read(64 << 20):
                if self.stop.stopped:
                    raise Stopped
                out.write(chunk)
        if tmp.stat().st_size != size:
            raise OSError(f"{tmp} does not have the size of {source}")
        os.replace(tmp, staged)

    def to_30fps(self, entry: dict, staged: Path, info: dict) -> tuple[Path, dict]:
        """Transcode a staged video (:func:`agentzero.corpus.transcode.transcode`)
        into a folder of the staging folder, under its own name (which the
        wave table keeps); the transcode and the manifest's ``transcode``
        record."""
        corpus, video_id = self.corpus, entry["id"]
        out = staged.parent / f"{transcode.FPS}fps" / staged.name
        out.parent.mkdir(exist_ok=True)
        corpus.log(
            f"{video_id}: transcoding {info['duration_s'] / 3600:.2f} h "
            f"at {info['fps']:g} fps to {transcode.FPS} fps"
        )
        wait_for_memory(corpus, self.stop)
        try:
            record = transcode.transcode(
                staged,
                out,
                self.stop.track,
                lambda: self.stop.stopped,
                corpus.log,
                height=info.get("height"),
            )
        except Exception:
            out.unlink(missing_ok=True)
            if self.stop.stopped:
                raise Stopped from None
            raise
        source = {k: info[k] for k in ("fps", "vcodec", "acodec")}
        record |= {"status": "done", "at": now()}
        record["source"] = source | {"bytes": staged.stat().st_size}
        return out, record

    def check_hud(self, video_id: str, source: Path, out: Path) -> str:
        """Read the HUD at a few moments of the waves the cut found
        (:func:`agentzero.corpus.transcode.hud_times`) in a video and its
        transcode; raise if the timers differ at half of those both read (a
        shift in time changes them all; a misread digit, one)."""
        table = self.corpus.staging / f"{video_id}.{CUT_FILES[0]}"
        times = transcode.hud_times(json.loads(table.read_text())["waves"])
        if not times:
            return "no waves to compare"
        before = hud.read_at(source, times, self.binary, self.stop.track)
        after = hud.read_at(out, times, self.binary, self.stop.track)
        both, differ = transcode.compare_hud(before, after)
        if differ and 2 * len(differ) >= both:
            raise RuntimeError(f"the HUD moved in the transcode: {'; '.join(differ)}")
        alike = f"{both - len(differ)} of {len(times)} moments read alike"
        return alike + "".join(f"; {d}" for d in differ)

    def finish(self, entry: dict) -> None:
        """Finish one video: a staged download, or a video of the corpus to
        convert (its download ``done``), which is copied into the staging
        folder first. One faster than 30 fps is transcoded, the transcode
        cut and its HUD compared with its source's (:meth:`check_hud`)
        before it replaces the staged file; the video and its
        :data:`CUT_FILES` then go into the corpus (over its old file)."""
        corpus, video_id = self.corpus, entry["id"]
        staged = corpus.staged_path(entry)
        download = entry.get("download") or {}
        converting = download.get("status") == "done"
        target = corpus.video_path(entry)
        if converting:
            target = corpus.root / download["file"]
            self.fetch(target, staged)
        info = probe(staged)
        video, record = staged, None
        if transcode.needed(info):
            video, record = self.to_30fps(entry, staged, info)
            info = probe(video)
        cut = cut_video(
            corpus, entry, video, info["duration_s"], self.stop, self.binary
        )
        if record is not None:
            record["hud"] = self.check_hud(video_id, staged, video)
            os.replace(video, staged)
            corpus.update({video_id: {"transcode": record}})
            corpus.log(
                f"{video_id}: transcoded with {record['encoder']} in "
                f"{record['seconds'] / 60:.0f} min, {record['source']['bytes'] / GB:.2f} "
                f"to {staged.stat().st_size / GB:.2f} GB; HUD: {record['hud']}"
            )
        self.wait_upload()
        size_gb = staged.stat().st_size / GB
        if not wait_for_space(corpus, self.min_free_gb + size_gb, self.stop):
            raise RuntimeError("no disk space for the mount's cache")
        publish_cut(corpus, video_id, target.parent)
        corpus.publish(staged, target)
        self.previous = target
        fields = {
            "download": {
                **download,
                **info,
                "status": "done",
                "file": target.relative_to(corpus.root).as_posix(),
                "bytes": staged.stat().st_size,
                "at": now(),
            },
            "cut": cut,
        }
        corpus.write_segments(corpus.update({video_id: fields}))
        staged.unlink()
        if converting:
            was = len((entry.get("cut") or {}).get("jobs") or [])
            corpus.log(
                f"{video_id}: converted, {len(cut['jobs'])} job(s) (were {was}), "
                f"replaced {target}"
            )
        else:
            corpus.log(f"{video_id}: moved to {target}")


def convert_order(entries: list[dict]) -> list[dict]:
    """Videos of the corpus faster than 30 fps, whose conversion has not
    failed :data:`MAX_FAILURES` times, shortest first."""
    todo = [
        e
        for e in entries
        if (e.get("download") or {}).get("status") == "done"
        and transcode.needed(e["download"])
        and (e.get("transcode") or {}).get("attempts", 0) < MAX_FAILURES
    ]
    return sorted(todo, key=lambda e: e["download"].get("duration_s") or 0)


def staged_entries(corpus: Corpus, entries: list[dict]) -> list[dict]:
    """Videos downloaded into the staging folder but not finished."""
    return [
        e
        for e in entries
        if (e.get("download") or {}).get("status") == "downloaded"
        and corpus.staged_path(e).is_file()
    ]


def download_all(
    corpus: Corpus,
    stop: Stop,
    target_hours: float = 100.0,
    min_free_gb: float = MIN_FREE_GB,
    limit_rate: str | None = LIMIT_RATE,
    fmt: str = youtube.DOWNLOAD_FORMAT,
    binary: Path = hud.GAMEPLAY_VISION,
    max_videos: int | None = None,
    ids: list[str] | None = None,
    checking: Callable[[], bool] = lambda: False,
) -> None:
    """Download kept videos (or those of ``ids``) until the Salmon Run
    hours reach ``target_hours``; each is finished by a :class:`Finisher`
    thread, which also converts the corpus's videos faster than 30 fps
    (unless ``ids`` are given). While ``checking()`` says the check still
    runs, an empty queue is waited on instead of ending the run."""
    convert = [] if ids else [e["id"] for e in convert_order(corpus.entries())]
    if convert:
        corpus.log(f"download: {len(convert)} video(s) of the corpus to convert")
    finisher = Finisher(corpus, stop, binary, min_free_gb, convert)
    finisher.start()
    for entry in staged_entries(corpus, corpus.entries()):
        corpus.log(f"{entry['id']}: downloaded before, finishing it")
        finisher.put(entry)
    downloaded, failures, first, refusal = 0, 0, True, None
    try:
        while not stop.stopped:
            entries = corpus.entries()
            have = [
                e
                for e in entries
                if (e.get("download") or {}).get("status") in ("done", "downloaded")
            ]
            hours = sum(salmon_hours(e) for e in have)
            if hours >= target_hours:
                corpus.log(f"download: {hours:.1f} h of Salmon Run, target reached")
                break
            if max_videos is not None and downloaded >= max_videos:
                break
            todo = [e for e in download_order(entries) if not ids or e["id"] in ids]
            if not todo:
                if checking():
                    stop.wait(60)
                    continue
                corpus.log("download: nothing left to download")
                break
            while finisher.pending > 1 and not finisher.error:
                stop.wait(10)
            if finisher.error:
                corpus.log("download: stopping, a video could not be finished")
                break
            if not first:
                stop.wait(random.uniform(*DOWNLOAD_PAUSE_S))
            first = False
            entry = todo[0]
            wait_for_memory(corpus, stop)
            need = min_free_gb + 3 * GB_PER_HOUR * (entry.get("duration_s") or 0) / 3600
            if not wait_for_space(corpus, need, stop):
                corpus.log(
                    f"download: stopping, the disk keeps less than {need:.0f} GB free"
                )
                break
            try:
                result = download_one(
                    corpus, stop, entry, fmt, limit_rate, min_free_gb, hours
                )
            except youtube.Refused as error:
                corpus.log(f"download: YouTube refused ({error}), stopping")
                refusal = error
                break
            except (RuntimeError, OSError, ValueError) as error:
                corpus.log(f"{entry['id']}: download failed: {error}")
                result = "failed"
            if result == "done":
                downloaded += 1
                failures = 0
                finisher.put(
                    {**entry, "download": corpus.by_id()[entry["id"]]["download"]}
                )
            elif result == "failed":
                failures += 1
                if failures >= MAX_FAILURES:
                    corpus.log(
                        f"download: {failures} failures in a row, stopping; run again later"
                    )
                    break
            elif result == "disk":
                if not wait_for_space(corpus, need, stop):
                    break
    except Stopped:
        pass
    finally:
        finisher.close()
        while finisher.is_alive():
            finisher.join(1)
        corpus.log("download: stopped" if stop.stopped else "download: done")
    if refusal is not None:
        raise refusal


def download_one(
    corpus: Corpus,
    stop: Stop,
    entry: dict,
    fmt: str,
    limit_rate: str | None,
    min_free_gb: float,
    hours: float,
) -> str:
    """Download one video into the staging folder; ``done``, ``failed``,
    ``unavailable`` or ``disk`` (stopped because the disk ran low)."""
    video_id = entry["id"]
    corpus.log(
        f"{video_id}: downloading ({hours:.1f} h of Salmon Run so far) "
        f"{(entry.get('duration_s') or 0) / 3600:.1f} h, share "
        f"{(entry.get('check') or {}).get('share')}: {entry.get('title')}"
    )
    attempts = (entry.get("download") or {}).get("attempts", 0) + 1
    download = {"status": "downloading", "started": now(), "attempts": attempts}
    corpus.update({video_id: {"download": download}})
    child: list[subprocess.Popen] = []
    low = threading.Event()

    def started(process: subprocess.Popen) -> None:
        child.append(process)
        stop.track(process)

    def report(line: str) -> None:
        corpus.log(f"  {video_id}: {line}")
        if free_gb(corpus.staging) < min_free_gb and child:
            low.set()
            child[0].terminate()

    begun = time.monotonic()
    try:
        printed = youtube.download(
            entry["url"], corpus.staging, video_id, fmt, limit_rate, report, started
        )
    except youtube.Unavailable as error:
        corpus.update(
            {
                video_id: {
                    "unavailable": str(error),
                    "download": {"status": "unavailable"},
                }
            }
        )
        corpus.log(f"{video_id}: unavailable: {error}")
        return "unavailable"
    except youtube.Refused:
        # Not the video's fault: the attempt does not count
        corpus.update(
            {
                video_id: {
                    "download": {
                        **download,
                        "status": "failed",
                        "attempts": attempts - 1,
                    }
                }
            }
        )
        raise
    except youtube.Transient as error:
        if stop.stopped:
            corpus.update(
                {video_id: {"download": {**download, "attempts": attempts - 1}}}
            )
            raise Stopped from None
        state = "disk" if low.is_set() else "failed"
        download = {"status": state, "error": str(error), "at": now()}
        download["attempts"] = attempts - 1 if state == "disk" else attempts
        corpus.update({video_id: {"download": download}})
        corpus.log(f"{video_id}: download {state}: {error}")
        if download["attempts"] >= MAX_FAILURES:
            corpus.log(f"{video_id}: {MAX_FAILURES} failed downloads, giving it up")
            remove_partial(corpus, video_id)
        return state
    path = Path(printed.get("filepath") or corpus.staged_path(entry))
    if path != corpus.staged_path(entry):
        path.rename(corpus.staged_path(entry))
    size = corpus.staged_path(entry).stat().st_size
    corpus.update(
        {
            video_id: {
                "download": {
                    "status": "downloaded",
                    "format": printed.get("format_id"),
                    "bytes": size,
                    "seconds": round(time.monotonic() - begun),
                    "at": now(),
                }
            }
        }
    )
    corpus.log(
        f"{video_id}: downloaded {size / GB:.1f} GB in "
        f"{(time.monotonic() - begun) / 60:.0f} min ({printed.get('format_id')})"
    )
    return "done"


def cut_all(
    corpus: Corpus,
    stop: Stop,
    binary: Path = hud.GAMEPLAY_VISION,
    ids: list[str] | None = None,
    redo: bool = False,
) -> None:
    """Finish the staged videos, and cut again the corpus's videos whose cut
    is older than :data:`CUT_METHOD` (all of them with ``redo``): from the
    HUD files next to the video, else by scanning it (reading it through
    the mount). Videos faster than 30 fps are left to their conversion."""
    entries = corpus.entries()
    if ids:
        entries = [e for e in entries if e["id"] in ids]
    finisher = Finisher(corpus, stop, binary)
    try:
        for entry in staged_entries(corpus, entries):
            finisher.finish(entry)
        for entry in entries:
            download = entry.get("download") or {}
            cut = entry.get("cut") or {}
            if (
                download.get("status") != "done"
                or transcode.needed(download)
                or (cut.get("method") == CUT_METHOD and not redo)
            ):
                continue
            video = corpus.root / download["file"]
            duration = download.get("duration_s")
            cut = cut_video(corpus, entry, video, duration, stop, binary, video.parent)
            if (corpus.staging / f"{entry['id']}.{CUT_FILES[0]}").is_file():
                publish_cut(corpus, entry["id"], video.parent)
            corpus.write_segments(corpus.update({entry["id"]: {"cut": cut}}))
    except Stopped:
        corpus.log("cut: stopped")
    corpus.write_segments()
