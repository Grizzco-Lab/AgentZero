"""Which listed videos may hold Splatoon 3 Salmon Run, from their metadata.

:func:`classify` decides in this order:

1. **Excluded without looking at the words**: live or upcoming (not
   downloadable yet; listing again later re-decides), shorter than
   :data:`MIN_DURATION_S`, or published before Splatoon 3 came out
   (:data:`SPLATOON3_RELEASE`, only with an exact date: the listing's dates
   are approximate until the video's own metadata is read).
2. **The title.** Splatoon 2 by name (and not 3) excludes; so do watch
   and review streams (:data:`WATCHING_TERMS`: the player replays footage,
   not playing). A Salmon Run term (:data:`SALMON_TERMS`: Japanese,
   English, Chinese and the romaji streamers type) makes a ``salmon``
   candidate, even next to a battle term (streams often do both, and some
   channels put a Salmon Run tag on every title). Battle terms alone
   (:data:`BATTLE_TERMS`: X Battle, Splatfest, the ranked modes) exclude.
   A Splatoon term without a mode leaves an ``ambiguous`` candidate; a
   term of another game or of no game (:data:`OTHER_TERMS`) excludes.
3. **The description and tags**, only when the title has none of these
   terms, the same way, except that a Salmon Run term there only makes
   the video ``ambiguous`` (descriptions carry boilerplate).
4. Nothing at all: ``ambiguous``.

Every candidate goes through the visual check, which decides; so the terms
lean towards keeping. Text is compared after NFKC (full-width letters and
digits become ASCII), in lower case and with hiragana turned into
katakana, so a stage name matches in either script. Latin terms shorter than
:data:`WORD_START_BELOW` letters must start a word (``damu`` matches
``damuyaruo`` but not ``adamu``); longer ones match anywhere
(``yurukuadofai``). ``ran``, which would match ``ranked``, is not a term;
the kanji streamers shorten "overfishing" (Salmon Run grinding) to is.
"""

import re
import unicodedata

METHOD = 1
"""Bumped when the rules change, so that ``filter`` decides again."""

MIN_DURATION_S = 180
"""Shorter videos are excluded (aborted streams, shorts); a job takes
about six minutes, and uploads of one job are kept."""

SPLATOON3_RELEASE = "2022-09-09"
"""Videos published before this date are Splatoon 2 or older."""

SALMON_TERMS = (
    # Japanese: the mode, its events and slang
    "サーモンラン", "サモラン", "バイト", "ビッグラン", "ビッグ乱", "乱獲", "乱",
    "らんかく", "オル乱", "乱ナー", "バチコン", "カンスト", "でんせつ", "納品",
    "イクラ", "シャケ", "鮭", "クマサン", "クマフェス", "クマブキ", "クマチャー",
    "シナリオ", "シナーリオ", "オカシラ", "ヨコヅナ", "キンシャケ", "ハコビヤ",
    "ドスコイ", "グリル", "ドロシャケ", "ヒカリバエ", "タツマキ", "干潮", "満潮",
    "危険度", "オオモノ",
    # Japanese: the stages
    "シェケナダム", "ダム", "アラマキ", "ムニ・エール", "ムニエール", "ムニエル",
    "ドンブラコ", "難破船", "沈没船", "ふねらん", "すじこ", "トキシ", "どんぴこ",
    "ピコピコ", "ピコ乱", "ピコラン",
    # English
    "salmon run", "salmonrun", "next wave", "big run", "eggstra", "grizzco",
    "hazard level", "xtrawave", "xtra wave", "cohozuna", "horrorboros",
    "megalodontia", "triumvirate", "golden egg", "salmonid", "profreshional",
    "eggsecutive", "spawning grounds", "sockeye station", "gone fission",
    "marooner", "jammin", "smokeyard", "bonerattle",
    # Chinese
    "打工", "鲑鱼跑", "鮭魚跑", "大型跑", "鲑鱼", "鮭魚",
    # Romaji
    "rankaku", "damu", "suziko", "sujiko", "sjk", "toki", "piko", "aramaki",
    "muni", "donbura", "bati", "baito", "kansuto", "densetsu",
)  # fmt: skip
"""Words for Salmon Run, its events, stages, bosses and slang."""

BATTLE_TERMS = (
    "xマッチ", "エックスマッチ", "バンカラ", "ナワバリ", "フェス", "トリカラ",
    "エリア", "ヤグラ", "ホコ", "アサリ", "ガチマ", "リグマ", "リーグマッチ",
    "イベマ", "イベントマッチ", "プラベ", "計測",
    "x battle", "x match", "anarchy", "turf war", "splatfest", "tricolor",
    "splat zones", "tower control", "rainmaker", "clam blitz", "ranked",
    "x比赛", "x对战", "蛮颓", "占地", "祭典", "真格", "涂地",
)  # fmt: skip
"""Words for Splatoon's battles (turf, ranked, X, Splatfest, events)."""

SPLATOON_TERMS = (
    "スプラトゥーン", "スプラ", "splatoon", "斯普拉遁", "喷射战士", "噴射戰士",
)  # fmt: skip
"""Words for Splatoon itself."""

SPLATOON2_TERMS = ("スプラトゥーン2", "スプラ2", "splatoon 2", "splatoon2")
"""Splatoon 2 by name."""

SPLATOON3_TERMS = (
    "スプラトゥーン3", "スプラ3", "splatoon 3", "splatoon3", "サーモンランnw",
    "next wave",
)  # fmt: skip
"""Splatoon 3 by name (a title naming both is not excluded as Splatoon 2)."""

WATCHING_TERMS = ("振り返り", "視点を見", "視点見", "同時視聴", "視聴会", "watch party")
"""Streams that watch footage instead of playing."""

OTHER_TERMS = (
    "adofai", "アドファイ", "a dance of fire and ice", "太鼓", "たいこ", "taiko", "ピクロス",
    "picross", "電波人間", "アンダーテール", "undertale", "無限食堂", "レイダーズ",
    "マイクラ", "マインクラフト", "minecraft", "apex", "valorant", "ヴァロラント",
    "フォートナイト", "fortnite", "スマブラ", "smash bros", "ポケモン", "pokemon",
    "マリカ", "マリオカート", "mario kart", "ナワバトラー", "tableturf", "雑談",
    "歌枠",
)  # fmt: skip
"""Other games, and streams of no game (chat, singing)."""


HIRAGANA, HIRAGANA_END = "\u3041", "\u3096"
"""The hiragana block's letters, which :func:`normalize` shifts by 0x60 into
katakana."""


def normalize(text: str) -> str:
    """NFKC, lower case, hiragana as katakana."""
    text = unicodedata.normalize("NFKC", text).lower()
    return "".join(
        chr(ord(c) + 0x60) if HIRAGANA <= c <= HIRAGANA_END else c for c in text
    )


WORD_START_BELOW = 5
"""Latin terms shorter than this must start a word."""


def _pattern(term: str) -> re.Pattern:
    term = normalize(term)
    latin = term[0].isascii() and term[0].isalpha()
    start = r"(?<![a-z])" if latin and len(term) < WORD_START_BELOW else ""
    return re.compile(start + re.escape(term))


_PATTERNS: dict[str, re.Pattern] = {}


def find_terms(text: str, terms: tuple[str, ...]) -> list[str]:
    """The terms that occur in the text (normalized first), in list order."""
    text = normalize(text or "")
    found = []
    for term in terms:
        pattern = _PATTERNS.get(term)
        if pattern is None:
            pattern = _PATTERNS[term] = _pattern(term)
        if pattern.search(text):
            found.append(term)
    return found


def _verdict(status: str, kind: str, reason: str) -> dict:
    return {"status": status, "kind": kind, "reason": reason, "method": METHOD}


def _words(text: str, where: str) -> dict | None:
    """The verdict one text gives, or None when it names nothing."""
    s2 = find_terms(text, SPLATOON2_TERMS)
    if s2 and not find_terms(text, SPLATOON3_TERMS):
        return _verdict("excluded", "splatoon2", f"{where}: {', '.join(s2)}")
    watching = find_terms(text, WATCHING_TERMS)
    if watching:
        return _verdict("excluded", "watching", f"{where}: {', '.join(watching)}")
    salmon = find_terms(text, SALMON_TERMS)
    battle = find_terms(text, BATTLE_TERMS)
    if salmon:
        kind = "salmon" if where == "title" else "ambiguous"
        reason = f"{where}: {', '.join(salmon)}"
        if battle:
            reason += f" (also battle: {', '.join(battle)})"
        return _verdict("candidate", kind, reason)
    if battle:
        return _verdict("excluded", "battle", f"{where}: {', '.join(battle)}")
    splatoon = find_terms(text, SPLATOON_TERMS)
    if splatoon:
        return _verdict(
            "candidate", "ambiguous", f"{where}: {', '.join(splatoon)}, no mode"
        )
    other = find_terms(text, OTHER_TERMS)
    if other:
        return _verdict("excluded", "other", f"{where}: {', '.join(other)}")
    return None


def classify(entry: dict) -> dict:
    """The filter's verdict on a manifest entry: ``status`` (``candidate``
    or ``excluded``), ``kind`` (``salmon``, ``ambiguous``; ``live``,
    ``short``, ``splatoon2``, ``watching``, ``battle``, ``other``), a
    readable ``reason`` and the rules' ``method``."""
    if entry.get("live_status") in ("is_live", "is_upcoming"):
        return _verdict("excluded", "live", f"{entry['live_status']}: list again later")
    duration = entry.get("duration_s")
    if duration is not None and duration < MIN_DURATION_S:
        return _verdict("excluded", "short", f"{duration / 60:.0f} min")
    date = entry.get("date")
    if date and not entry.get("date_approx") and date < SPLATOON3_RELEASE:
        return _verdict("excluded", "splatoon2", f"published {date}")
    verdict = _words(entry.get("title") or "", "title")
    if verdict is None:
        text = "\n".join([entry.get("description") or "", *(entry.get("tags") or [])])
        verdict = _words(text, "description")
    return verdict or _verdict("candidate", "ambiguous", "no terms")
