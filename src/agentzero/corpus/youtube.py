"""YouTube through yt-dlp and plain HTTP, without cookies or an account.

- :func:`listing`: every video under a channel tab or playlist
  (``--flat-playlist``, dates approximate), as manifest fields;
- :func:`video_info`: one video's metadata (``yt-dlp -J``): exact date,
  description, tags, and its formats with URLs valid for a few hours;
- :func:`hls_segments`: the HLS playlist of a low format, whose segments
  (about 5 s each, a few hundred kB at 360p) the visual check fetches one
  at a time instead of the stream;
- :func:`download`: a video into a folder with yt-dlp, resumable (its
  ``.part`` files) and rate limited.

What a failure is decides what is remembered: the video itself
(:func:`unavailable_reason`: private, removed, members only, age-gated)
raises :class:`Unavailable`, which the manifest keeps so the video is not
asked for again; anything else (the network, a bot check, a rate limit)
raises :class:`Transient`, and the next run tries again.

``YT_DLP`` names the yt-dlp binary (default ``yt-dlp`` on the ``PATH``);
keep it recent, YouTube changes often.

Every request, yt-dlp's (``--user-agent``), ffmpeg's and :func:`http_get`'s,
sends the user's own browser's User-Agent (:func:`browser_user_agent`:
``BROWSER_USER_AGENT``, else ``DISCORD_USER_AGENT``, from the environment or
procon-rs's env file), never a tool's own or a made-up one; without one
nothing goes out.
"""

import gzip
import http.client
import json
import os
import re
import subprocess
import time
import urllib.error
import urllib.parse
import urllib.request
from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

YT_DLP = os.environ.get("YT_DLP", "yt-dlp")

DOWNLOAD_FORMAT = (
    "bv*[height=720][vcodec^=avc1][protocol=https]+ba[acodec^=mp4a][protocol=https]"
    "/bv*[height<=720][vcodec^=avc1]+ba[acodec^=mp4a]"
    "/bv*[height<=720]+ba/b[height<=720]"
)
"""720p H.264 with AAC sound, merged into MP4: the fastest and most widely
decoded codec (torchcodec on the CPU or NVDEC, browsers). YouTube offers
720p only at 60 fps for a 60 fps stream, so that is what those get; the
IDM samples 30 fps by timestamps. Else H.264 below 720p, else any codec."""

CHECK_HEIGHT = 360
"""The visual check's frames: the HUD reader was tuned on 360p."""

DESCRIPTION_CHARS = 4000
"""Kept of a description (the filter reads it; the rest is links)."""

PERMANENT = (
    "Video unavailable",
    "video is unavailable",
    "Private video",
    "This video is private",
    "has been removed",
    "This video is not available",
    "members-only",
    "members on level",
    "Join this channel",
    "has been terminated",
    "This video is no longer available",
    "not available in your country",
    "Sign in to confirm your age",
    "age-restricted",
)
"""yt-dlp errors that are about the video itself."""

BROWSER_USER_AGENT_VAR = "BROWSER_USER_AGENT"
"""The user's own browser's User-Agent, copied from its DevTools."""

DISCORD_USER_AGENT_VAR = "DISCORD_USER_AGENT"
"""Read when ``BROWSER_USER_AGENT`` is not set: the same browser's, as
procon-rs's Discord fetcher reads it."""

RETRIES = 300
"""yt-dlp's retries per file (each continues where the last stopped)."""


class Unavailable(Exception):
    """The video itself cannot be had (private, removed, members only)."""


class Transient(Exception):
    """A failure that may pass: the network, a bot check, a rate limit."""


class Refused(Transient):
    """YouTube refused us (a bot check, HTTP 429): a run stops at once and
    asks nothing more that day."""


REFUSALS = (
    "confirm you’re not a bot",
    "confirm you're not a bot",
    "HTTP Error 429",
    "HTTP 429",
    "Too Many Requests",
)
"""What YouTube's refusals say, in yt-dlp's errors and :func:`http_get`'s."""


def refused(text: str) -> bool:
    """Whether an error is one of YouTube's refusals (:data:`REFUSALS`)."""
    return any(r.lower() in text.lower() for r in REFUSALS)


def env_file() -> Path | None:
    """The env file procon-rs's tools read: ``$PROCON_ENV``, else
    ``~/.config/procon/env``, else ``.env`` here; None when there is none."""
    if os.environ.get("PROCON_ENV"):
        return Path(os.environ["PROCON_ENV"])
    paths = [Path.home() / ".config/procon/env", Path(".env")]
    return next((p for p in paths if p.is_file()), None)


def parse_env(text: str) -> dict[str, str]:
    """The ``KEY=value`` pairs of an env file, as its shell script reads
    them (``#`` comments, an optional ``export``, one pair of quotes)."""
    pairs = {}
    for line in text.splitlines():
        match = re.fullmatch(r"(?:export )?([A-Za-z_]\w*)=(.*)", line.rstrip("\r"))
        if match:
            value = match[2]
            if len(value) >= 2 and value[0] == value[-1] and value[0] in "\"'":
                value = value[1:-1]
            pairs[match[1]] = value
    return pairs


def setting(name: str, env=None, file: Path | None = None) -> str:
    """Variable ``name`` from the environment, else from the env file
    (:func:`env_file`); empty when neither sets it."""
    env = os.environ if env is None else env
    value = (env.get(name) or "").strip()
    if value:
        return value
    file = env_file() if file is None else file
    from_file = parse_env(file.read_text()) if file and file.is_file() else {}
    return from_file.get(name, "").strip()


def browser_user_agent(env=None, file: Path | None = None) -> str:
    """The user's browser's User-Agent: ``BROWSER_USER_AGENT``, else
    ``DISCORD_USER_AGENT``, from the environment, else from the env file
    (:func:`env_file`); a RuntimeError naming the variable when neither is
    given, never a made-up one."""
    env = os.environ if env is None else env
    file = env_file() if file is None else file
    from_file = parse_env(file.read_text()) if file and file.is_file() else {}
    for name in (BROWSER_USER_AGENT_VAR, DISCORD_USER_AGENT_VAR):
        value = (env.get(name) or from_file.get(name) or "").strip()
        if value:
            return value
    raise RuntimeError(
        f"no browser User-Agent: set {BROWSER_USER_AGENT_VAR} (or "
        f"{DISCORD_USER_AGENT_VAR}) in the env file ($PROCON_ENV, else "
        "~/.config/procon/env) to your own browser's, as its DevTools show it "
        "(navigator.userAgent); requests never go out with a made-up one"
    )


def unavailable_reason(stderr: str) -> str | None:
    """yt-dlp's error line when the video itself is the reason, else None."""
    for line in stderr.splitlines():
        if line.startswith("ERROR") and any(p in line for p in PERMANENT):
            return line.removeprefix("ERROR:").strip()
    return None


def failure(stderr: str) -> Exception:
    """The exception for a failed yt-dlp run, from its stderr."""
    reason = unavailable_reason(stderr)
    if reason:
        return Unavailable(reason)
    errors = [line for line in stderr.splitlines() if line.startswith("ERROR")]
    last = (errors or stderr.strip().splitlines() or ["yt-dlp failed"])[-1]
    last = last.removeprefix("ERROR:").strip()
    return Refused(last) if refused(stderr) else Transient(last)


def run(args: list[str], timeout: float) -> subprocess.CompletedProcess:
    """Run yt-dlp with these arguments, capturing its output."""
    try:
        return subprocess.run(
            [YT_DLP, "--user-agent", browser_user_agent(), *args],
            check=False,
            capture_output=True,
            text=True,
            timeout=timeout,
            stdin=subprocess.DEVNULL,
        )
    except subprocess.TimeoutExpired as error:
        raise Transient(f"yt-dlp took more than {timeout:.0f} s") from error
    except FileNotFoundError as error:
        raise RuntimeError(f"{YT_DLP} not found; install yt-dlp") from error


def watch_url(video_id: str) -> str:
    return f"https://www.youtube.com/watch?v={video_id}"


def channel_tabs(url: str) -> list[str]:
    """A channel's live and uploads tabs (``/streams``, ``/videos``); any
    other URL (a tab, a playlist, a video) as it is."""
    url = url.strip().rstrip("/")
    channel = re.fullmatch(
        r"(https?://(?:www\.|m\.)?youtube\.com/(?:@[^/?#]+|channel/[^/?#]+|c/[^/?#]+|user/[^/?#]+))",
        url,
    )
    if channel:
        return [f"{channel[1]}/streams", f"{channel[1]}/videos"]
    return [url]


def utc_date(timestamp: float) -> str:
    return datetime.fromtimestamp(timestamp, UTC).strftime("%Y-%m-%d")


def _flat_entries(data: dict):
    """The videos of a flat listing, nested playlists (a channel's tabs)
    flattened."""
    for entry in data.get("entries") or []:
        if entry.get("_type") == "playlist" or entry.get("entries") is not None:
            yield from _flat_entries(entry)
        elif entry.get("id"):
            yield entry


def listing(url: str) -> list[dict]:
    """Every video under a URL as manifest fields: ``id``, ``url``,
    ``title``, ``duration_s``, ``live_status``, ``date`` (approximate,
    ``date_approx``), ``channel``, ``channel_id``, ``folder`` (the channel
    handle without ``@``, else its id: the channel's folder in the corpus)
    and ``source`` (the URL listed)."""
    proc = run(
        ["--flat-playlist", "-J", "--extractor-args", "youtubetab:approximate_date"]
        + [url],
        timeout=900,
    )
    if proc.returncode != 0:
        raise failure(proc.stderr)
    data = json.loads(proc.stdout)
    channel = data.get("channel") or data.get("uploader")
    channel_id = data.get("channel_id")
    folder = (data.get("uploader_id") or channel_id or "unknown").lstrip("@")
    videos = []
    for entry in _flat_entries(data):
        timestamp = entry.get("timestamp") or entry.get("release_timestamp")
        videos.append(
            {
                "id": entry["id"],
                "url": watch_url(entry["id"]),
                "title": entry.get("title"),
                "duration_s": entry.get("duration"),
                "live_status": entry.get("live_status"),
                "date": utc_date(timestamp) if timestamp else None,
                "date_approx": True,
                "channel": channel,
                "channel_id": channel_id,
                "folder": folder,
                "source": url,
            }
        )
    return videos


def video_info(video_id: str) -> dict:
    """yt-dlp's metadata of one video (formats included)."""
    proc = run(["-J", "--no-playlist", watch_url(video_id)], timeout=300)
    if proc.returncode != 0:
        raise failure(proc.stderr)
    return json.loads(proc.stdout)


def metadata(info: dict) -> dict:
    """The manifest fields of a video's metadata."""
    day = info.get("upload_date")
    timestamp = info.get("release_timestamp") or info.get("timestamp")
    if day and len(day) == 8:
        date = f"{day[:4]}-{day[4:6]}-{day[6:]}"
    else:
        date = utc_date(timestamp) if timestamp else None
    fields = {
        "title": info.get("title"),
        "duration_s": info.get("duration"),
        "live_status": info.get("live_status"),
        "date": date,
        "date_approx": date is None,
        "description": (info.get("description") or "")[:DESCRIPTION_CHARS],
        "tags": info.get("tags") or [],
        "availability": info.get("availability"),
        "source_height": info.get("height"),
        "source_fps": info.get("fps"),
    }
    if info.get("channel_id"):
        fields["channel"] = info.get("channel") or info.get("uploader")
        fields["channel_id"] = info["channel_id"]
    return fields


def http_get(
    url: str, headers: dict | None = None, timeout: float = 30, tries: int = 3
) -> bytes:
    """GET a URL (gzip accepted), trying again after network errors; a
    refusal (403, 404, 410, 429) is :class:`Transient` at once. The
    User-Agent is the browser's (:func:`browser_user_agent`), over any of
    ``headers``."""
    headers = {
        **(headers or {}),
        "User-Agent": browser_user_agent(),
        "Accept-Encoding": "gzip",
    }
    for attempt in range(tries):
        try:
            request = urllib.request.Request(url, headers=headers)
            with urllib.request.urlopen(request, timeout=timeout) as response:
                data = response.read()
                if response.headers.get("Content-Encoding") == "gzip":
                    data = gzip.decompress(data)
                return data
        except urllib.error.HTTPError as error:
            if error.code in (403, 404, 410, 429) or attempt == tries - 1:
                kind = Refused if error.code == 429 else Transient
                raise kind(
                    f"HTTP {error.code} from {urllib.parse.urlsplit(url).netloc}"
                ) from error
        except (
            urllib.error.URLError,
            http.client.HTTPException,
            TimeoutError,
            ConnectionError,
        ) as error:
            if attempt == tries - 1:
                raise Transient(f"network: {error}") from error
        time.sleep(2 * (attempt + 1))
    raise AssertionError("unreachable")


@dataclass
class Segment:
    """One HLS segment: where it starts in the video, its length, its URL."""

    start_s: float
    duration_s: float
    url: str


def parse_m3u8(text: str, base: str) -> tuple[list[Segment], str | None]:
    """The segments of an HLS media playlist and its initialization
    segment's URL (fMP4 playlists; None for MPEG-TS)."""
    segments, start, duration, init = [], 0.0, None, None
    for line in text.splitlines():
        line = line.strip()
        if line.startswith("#EXTINF:"):
            duration = float(line.split(":", 1)[1].split(",", 1)[0])
        elif line.startswith("#EXT-X-MAP:"):
            uri = re.search(r'URI="([^"]+)"', line)
            init = urllib.parse.urljoin(base, uri[1]) if uri else None
        elif line and not line.startswith("#"):
            length = duration or 0.0
            segments.append(Segment(start, length, urllib.parse.urljoin(base, line)))
            start += length
            duration = None
    return segments, init


def check_format(info: dict, height: int = CHECK_HEIGHT) -> dict | None:
    """The format the visual check reads: HLS at this height if any (H.264
    first), else a direct (DASH) video format at this height, else None."""
    formats = [
        f
        for f in info.get("formats") or []
        if f.get("height") == height and f.get("vcodec") not in (None, "none")
    ]

    def rank(f: dict) -> tuple:
        hls = str(f.get("protocol", "")).startswith("m3u8")
        return (hls, str(f.get("vcodec", "")).startswith("avc1"), f.get("tbr") or 0)

    return max(formats, key=rank, default=None)


def hls_segments(fmt: dict) -> tuple[list[Segment], bytes]:
    """The segments of an HLS format and its initialization segment's bytes
    (empty for MPEG-TS), to put before each segment."""
    headers = fmt.get("http_headers") or {}
    text = http_get(fmt["url"], headers).decode()
    segments, init = parse_m3u8(text, fmt["url"])
    if not segments:
        raise Transient("empty HLS playlist")
    return segments, (http_get(init, headers) if init else b"")


def segment_at(segments: list[Segment], t: float) -> Segment:
    """The segment that holds video time ``t`` (the last one past the end)."""
    for segment in segments:
        if t < segment.start_s + segment.duration_s:
            return segment
    return segments[-1]


def download(
    url: str,
    folder: Path,
    stem: str,
    fmt: str = DOWNLOAD_FORMAT,
    limit_rate: str | None = "5M",
    report: Callable[[str], None] = print,
    started: Callable[[subprocess.Popen], None] = lambda child: None,
    every_s: float = 60.0,
) -> dict:
    """Download a video as ``<folder>/<stem>.mp4``, continuing partial
    files, and return what yt-dlp printed about it (``filepath``,
    ``format_id``, ``width``, ``height``, ``fps``, ``vcodec``, ``acodec``).
    ``started`` gets the yt-dlp process (to stop it); progress goes to
    ``report`` every ``every_s`` seconds, and every other line yt-dlp
    prints (retries, warnings, errors) at once.

    YouTube cuts long downloads every few hundred MB; each cut is a retry
    that continues where it stopped, and yt-dlp counts them per file, so
    :data:`RETRIES` is large and the pause between them short."""
    folder.mkdir(parents=True, exist_ok=True)
    fields = "filepath,format_id,width,height,fps,vcodec,acodec,duration"
    command = [
        YT_DLP, "--user-agent", browser_user_agent(), "-f", fmt, "--merge-output-format", "mp4", "--remux-video", "mp4",
        "--no-playlist", "--continue", "--newline", "--progress",
        "--retries", str(RETRIES), "--fragment-retries", str(RETRIES),
        "--retry-sleep", "http:3", "--retry-sleep", "fragment:3",
        "--socket-timeout", "30", "--no-mtime",
        "--print", f"after_move:%(.{{{fields}}})j",
        "-o", str(folder / f"{stem}.%(ext)s"),
    ]  # fmt: skip
    if limit_rate:
        command += ["--limit-rate", limit_rate]
    try:
        # One pipe for both (with --print, the progress goes to stdout), read
        # as bytes: yt-dlp writes \r inside lines, which text mode splits on
        child = subprocess.Popen(
            [*command, url],
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            stdin=subprocess.DEVNULL,
        )
    except FileNotFoundError as error:
        raise RuntimeError(f"{YT_DLP} not found; install yt-dlp") from error
    started(child)
    errors, printed, last = [], [], 0.0
    for raw in child.stdout:
        line = raw.decode("utf-8", "replace").replace("\r", " ").strip()
        if line.startswith("{"):
            printed.append(line)
        elif line.startswith("[download]") and "%" in line and "error" not in line:
            if time.monotonic() - last >= every_s:
                report(line)
                last = time.monotonic()
        elif line:
            report(line)
            if line.startswith("ERROR"):
                errors.append(line)
    if child.wait() != 0:
        raise failure("\n".join(errors) or f"yt-dlp exited with {child.returncode}")
    if not printed:
        raise Transient("yt-dlp printed nothing about the file")
    return json.loads(printed[-1])
