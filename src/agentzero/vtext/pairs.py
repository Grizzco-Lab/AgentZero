"""Clip-comment pairs from the VOD-review corpus.

``cuttlefish corpus build`` writes ``corpus/vod-review.jsonl`` in the
knowledge folder: one reviewed VOD per line with its messages, each with
the moments it points at. A moment that is ``aligned`` has ``t_s``, seconds
into the video. A message is cut at its moments the way the corpus's
reviews are (:func:`segments`, a port of cuttlefish's
``corpus_reviews::segments``): the text from one moment to the next is the
comment about that moment. Each aligned moment of a VOD whose video is on
disk becomes one :class:`Pair`; the times are also used to draw
hard-negative clips from the same video, away from every moment.
"""

import json
import random
import re
from collections.abc import Iterable, Iterator
from dataclasses import asdict, dataclass
from pathlib import Path

from torchcodec.decoders import VideoDecoder

CLIP_BEFORE_S = 3.0
"""Seconds of video before the moment in its clip."""

CLIP_AFTER_S = 2.0
"""Seconds of video after the moment in its clip."""

CLIP_FPS = 2.0
"""Frames per second sampled from a clip for the frame features."""

LEAD_IN_CHARS = 40
"""Text before the first moment this short, on the same line, leads into
it ("at 1:20 ...") rather than standing on its own (as in cuttlefish)."""

NEGATIVE_GAP_S = 6.0
"""A hard-negative clip's time is at least this far from every aligned
moment of its video."""

NEGATIVES_PER_PAIR = 2
"""Hard-negative clips drawn per pair of a video (at least
:data:`MIN_NEGATIVES` per video)."""

MIN_NEGATIVES = 4
"""Fewest hard-negative clips per video with pairs."""

MIN_TEXT_CHARS = 8
"""A comment with fewer letters and digits than this after cleaning is not a
pair (a bare "W2" or a link)."""


@dataclass
class Pair:
    """One clip of a video and the comment about it."""

    id: str
    """``<vod id>-<message id>-<k>``, unique in the file."""
    vod: str
    """The conversation's id in the corpus."""
    video_key: str
    """The corpus's video key (``youtube-<id>``, ``discord-<attachment>``);
    several VODs can share a video, so folds are cut on it."""
    video: str
    """Absolute path of the video file."""
    duration_s: float
    """Length of the video."""
    t_s: float
    """The moment, seconds into the video."""
    text: str | None
    """The comment about the moment (:func:`clean_text`); None for a
    hard-negative clip."""
    author: str | None
    message_id: str | None
    placed_by: str | None
    """``text``, ``link`` or ``hud``: how the corpus placed the moment."""
    confidence: float | None
    """The wave table's agreement for ``hud`` placements."""
    kind: str | None
    """The moment's kind: ``video_time``, ``wave_timer`` or ``unknown``."""
    wave: int | None
    game: str
    """``S2`` or ``S3``."""
    negative: bool = False
    """A clip without a comment, drawn from the video away from its
    moments."""

    @property
    def clip_key(self) -> str:
        """Names the clip's cached features: the video and the time."""
        return f"{self.video_key}@{self.t_s:.2f}"

    def to_json(self) -> str:
        return json.dumps(asdict(self), ensure_ascii=False)

    @classmethod
    def from_json(cls, line: str) -> Pair:
        return cls(**json.loads(line))


def splits(moment: dict) -> bool:
    """Whether a moment starts a piece of its own: placed in the video, or
    waiting to be (a timer, a wave without a time); a time of another
    video is text."""
    return bool(moment.get("aligned") or moment.get("needs_hud")) or (
        moment.get("kind") == "unknown"
    )


def segments(text: str, moments: list[dict]) -> list[tuple[str, dict | None]]:
    """A message's text cut at its moments: the text before the first as a
    piece without one (a short lead-in on the moment's line joins it),
    then one per moment. A piece that is only its moment ("W1" on a line
    of its own) joins the next. The same cut as cuttlefish's reviews."""
    starts: list[tuple[int, dict]] = []
    cursor = 0
    for moment in moments:
        if not splits(moment):
            continue
        raw = moment["raw"]
        found = text.find(raw, cursor)
        at = found if found >= 0 else cursor
        starts.append((at, moment))
        cursor = min(at + len(raw), len(text))
    out: list[tuple[str, dict | None]] = []
    first = starts[0][0] if starts else len(text)
    lead = text[:first].strip()
    carry = ""
    if lead:
        if starts and len(lead) <= LEAD_IN_CHARS and "\n" not in text[:first]:
            carry = lead + " "
        else:
            out.append((lead, None))
    for i, (at, moment) in enumerate(starts):
        end = starts[i + 1][0] if i + 1 < len(starts) else len(text)
        piece = text[at:end].strip()
        raw = moment["raw"]
        rest = piece[len(raw) :] if piece.startswith(raw) else None
        alone = rest is not None and not re.sub(r"[^0-9A-Za-z]+", "", rest)
        if alone and i + 1 < len(starts):
            carry += piece + " "
            continue
        out.append((carry + piece, moment))
        carry = ""
    return out


EMOJI = re.compile(r"<a?:(\w+):\d+>")
"""A Discord custom emoji, ``<:Flyfish:529683420943613963>``."""

MENTION = re.compile(r"<@!?\d+>|<#\d+>")

LINK = re.compile(r"https?://\S+")


def clean_text(piece: str, raw: str) -> str:
    """The comment's text for the text encoder: the moment as written
    (``raw``) is cut from the front with its separator, so the text does
    not name the time or the timer the HUD shows; links, mentions and
    emoji ids go, an emoji keeps its name; whitespace is collapsed."""
    text = piece
    at = text.find(raw)
    if at >= 0 and at <= LEAD_IN_CHARS:
        text = text[:at] + " " + text[at + len(raw) :]
    text = LINK.sub(" ", text)
    text = MENTION.sub(" ", text)
    text = EMOJI.sub(r"\1", text)
    text = re.sub(r"\*\*\s*\*\*", " ", text)
    text = text.strip().lstrip("-:–—=.,;)]|* ").strip()
    return re.sub(r"\s+", " ", text)


def meaningful(text: str) -> bool:
    """Whether a cleaned comment says enough to be a pair."""
    return len(re.sub(r"[^0-9A-Za-z぀-ヿ一-鿿]", "", text)) >= (MIN_TEXT_CHARS)


def video_duration(path: Path) -> float:
    """Seconds of video in the file (its header)."""
    meta = VideoDecoder(str(path), seek_mode="approximate").metadata
    return float(meta.duration_seconds or 0.0)


def negative_times(
    duration_s: float, moments: list[float], count: int, rng: random.Random
) -> list[float]:
    """``count`` clip times in a video, away from every moment by
    :data:`NEGATIVE_GAP_S` and with a whole clip inside the video; fewer
    when the video has no room."""
    lo, hi = CLIP_BEFORE_S, duration_s - CLIP_AFTER_S
    if hi <= lo:
        return []
    out: list[float] = []
    for _ in range(count * 50):
        if len(out) >= count:
            break
        t = round(rng.uniform(lo, hi), 1)
        if all(abs(t - m) >= NEGATIVE_GAP_S for m in [*moments, *out]):
            out.append(t)
    return sorted(out)


def read_corpus(path: Path) -> Iterator[dict]:
    with open(path, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                yield json.loads(line)


def build_pairs(corpus: Path, knowledge: Path, seed: int = 0) -> list[Pair]:
    """Every aligned moment of every VOD whose video is on disk as a
    :class:`Pair`, then that video's hard negatives (``negative`` set).

    Args:
        corpus: the ``vod-review.jsonl`` file.
        knowledge: the knowledge folder its ``local`` video paths are
            relative to.
        seed: for the hard negatives' times.
    """
    rng = random.Random(seed)
    pairs: list[Pair] = []
    durations: dict[str, float] = {}
    for vod in read_corpus(corpus):
        local = vod["video"].get("local")
        if not local:
            continue
        video = (knowledge / local).resolve()
        if not video.is_file():
            continue
        key = vod["video"]["key"]
        if key not in durations:
            durations[key] = video_duration(video)
        found: list[Pair] = []
        for message in vod["messages"]:
            n = 0
            for piece, moment in segments(message["text"], message.get("moments", [])):
                if moment is None or not moment.get("aligned"):
                    continue
                text = clean_text(piece, moment["raw"])
                if not meaningful(text):
                    continue
                found.append(
                    Pair(
                        id=f"{vod['id']}-{message['id']}-{n}",
                        vod=vod["id"],
                        video_key=key,
                        video=str(video),
                        duration_s=durations[key],
                        t_s=float(moment["t_s"]),
                        text=text,
                        author=message["author"],
                        message_id=message["id"],
                        placed_by=moment.get("placed_by"),
                        confidence=moment.get("confidence"),
                        kind=moment.get("kind"),
                        wave=moment.get("wave"),
                        game=vod["game"],
                    )
                )
                n += 1
        pairs.extend(found)
    # Hard negatives per video, away from every moment of every VOD on it
    by_video: dict[str, list[Pair]] = {}
    for p in pairs:
        by_video.setdefault(p.video_key, []).append(p)
    negatives: list[Pair] = []
    for key, found in by_video.items():
        first = found[0]
        count = max(MIN_NEGATIVES, NEGATIVES_PER_PAIR * len(found))
        moments = [p.t_s for p in found]
        for i, t in enumerate(negative_times(first.duration_s, moments, count, rng)):
            negatives.append(
                Pair(
                    id=f"{key}-neg-{i}",
                    vod=first.vod,
                    video_key=key,
                    video=first.video,
                    duration_s=first.duration_s,
                    t_s=t,
                    text=None,
                    author=None,
                    message_id=None,
                    placed_by=None,
                    confidence=None,
                    kind=None,
                    wave=None,
                    game=first.game,
                    negative=True,
                )
            )
    return pairs + negatives


def write_pairs(path: Path, pairs: Iterable[Pair]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        f.writelines(p.to_json() + "\n" for p in pairs)


def read_pairs(path: Path) -> list[Pair]:
    with open(path, encoding="utf-8") as f:
        return [Pair.from_json(line) for line in f if line.strip()]


def summary(pairs: list[Pair]) -> str:
    """Counts: pairs, negatives, videos, by placement and by game."""
    real = [p for p in pairs if not p.negative]
    videos = {p.video_key for p in real}
    placed = {}
    games = {}
    for p in real:
        placed[p.placed_by] = placed.get(p.placed_by, 0) + 1
        games[p.game] = games.get(p.game, 0) + 1
    return (
        f"{len(real)} pairs on {len(videos)} videos "
        f"({', '.join(f'{k}: {v}' for k, v in sorted(placed.items()))}; "
        f"{', '.join(f'{k}: {v}' for k, v in sorted(games.items()))}), "
        f"{len(pairs) - len(real)} hard-negative clips"
    )
