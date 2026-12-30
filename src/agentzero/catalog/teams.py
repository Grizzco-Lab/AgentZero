"""Who a job is played with: teammates the game matched (random, 野良, 野工) or a team that came together (fixed, 乱獲, 车队).

Two things tell it. The job's intro shows the four players' name plates, and :mod:`agentzero.corpus.teams` calls the same four
in three jobs or more of a video a fixed team: that speaks for the job. The video's title and description speak for all of
its jobs, and for those whose plates were not read. A video with both kinds is mixed, and so is a job of it that nothing
else tells apart.

The plates are kept in the work folder's teams/, a file a video: those beside the corpus's videos and those of other hands
(gather.py), and read from the video here when it is new.
"""

import json
import re
from collections import Counter, defaultdict
from pathlib import Path

from agentzero.catalog import WORK
from agentzero.corpus import hud, teams
from agentzero.state import waves

KEPT = WORK / "teams"
RANDOM = re.compile(r"野良|開幕で遊ぶ|フリーランス|freelance", re.IGNORECASE)
FIXED = re.compile(
    r"乱獲|亂獲|ランカク|乱！|乱(?=[】＋\s]|$)|overfishing|バイトチームコンテスト|バチコン|batikon|bati\b|鮭祭り|"
    r"(?<![a-z])w\s*/|ｗ\s*/|2オペ|シナーリオ|納品記録|好記録|damukin|aramaking|オニバッカーズ|300納品|昼270",
    re.IGNORECASE,
)
CREW = re.compile(r"参加型ではありません|メンバー\(敬称略\)|メンバー[:：].*[、,]|乱獲に切り替え")
"""Words of a description that name the crew."""
CUT = re.compile(r"好記録|納品[！!]|実戦|視点")
"""Videos cut together from many days: each job another team's, so the plates cannot tell."""


def keep(video: str, labels: dict) -> None:
    KEPT.mkdir(parents=True, exist_ok=True)
    (KEPT / f"{video}.json").write_text(json.dumps(labels) + "\n")


def plates(video: str) -> dict:
    """{job number: {team, id, jobs}} as agentzero.corpus.teams labels them; nothing for a video not read."""
    path = KEPT / f"{video}.json"
    return {int(n): x for n, x in json.loads(path.read_text()).items()} if path.is_file() else {}


def gather(jobs: list[dict], new: set[str]) -> None:
    """Keeps the plates of every video of these jobs that has them beside it; of the ``new`` ones without, they are read from
    the video's frames."""
    by = defaultdict(list)
    for job in jobs:
        by[job["id"]].append(job)
    for video, mine in by.items():
        if (KEPT / f"{video}.json").is_file():
            continue
        path = Path(mine[0]["video"])
        beside = path.with_suffix(".teams.json")
        if beside.is_file():
            keep(video, json.loads(beside.read_text())["jobs"])
        elif video in new:
            region = hud.picture(waves.CORPUS, mine[0])
            frames = {job["job"]: teams.plates_frame(path, region, job) for job in mine}
            keep(video, teams.label_jobs(mine, {n: f for n, f in frames.items() if f is not None}))
            print("name plates read:", video, len(mine), "jobs")


def told(title: str, description: str) -> tuple[str | None, str]:
    """What the title or the description says, and the words that say it."""
    random, fixed = RANDOM.findall(title), FIXED.findall(title)
    if "野良バチコン" in title:
        random, fixed = ["野良バチコン"], []  # the contest, entered alone
    if random or fixed:
        words = ", ".join(sorted({x.strip() for x in random + fixed}))
        return "mixed" if random and fixed else "random" if random else "fixed", f"the title: {words}"
    line = next((x.strip()[:80] for x in description.splitlines() if CREW.search(x)), None)
    return ("fixed", f"the description: {line}") if line else (None, "neither the title nor the name plates tell")


def video(title: str, description: str, jobs: dict) -> tuple[str | None, str]:
    """A whole video's (team, source): the title's word, unless the plates of three jobs or more say another. An overfishing
    title stands against a few odd jobs, which a substitute makes too."""
    team, source = told(title, description)
    n = Counter(x["team"] for x in jobs.values())
    known = n["random"] + n["fixed"]
    if known < 3:
        return team, source
    share = n["random"] / known
    shown = "random" if share >= 0.9 else "fixed" if share <= 0.1 else "mixed"
    if shown == team or team == "fixed" and (CUT.search(title) or known < 5 or share < 0.25):
        return team, source
    return shown, f"the video's name plates: {n['random']} jobs random, {n['fixed']} of a fixed team"


def job(whole: tuple[str | None, str], shown: dict | None) -> tuple:
    """A job's (team, confidence, source, told by "job" or "video"), from its video's and its own plates."""
    team, source = whole
    kind = (shown or {}).get("team")
    if kind == "fixed":
        return "fixed", 0.97, f"the job's name plates: the same four in {shown['jobs']} jobs of the video", "job"
    if kind == "random" and team != "fixed":
        # friends in twos, and four who meet twice, pass for random too
        return "random", 0.9, "the job's name plates: no four that stay together", "job"
    return team, 0.5 if team == "mixed" else 0.95, source, "video"
