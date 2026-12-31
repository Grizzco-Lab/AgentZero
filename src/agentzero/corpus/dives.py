"""Dives: jobs a player threw on purpose, told from genuine failures.

A team that wants a job over (a bad wave ahead, grinding for the first
waves' eggs) "dives" (跳水): everyone jumps into the water, often in the
pause before the next wave, or stops delivering eggs, and the wave is lost
with no golden egg delivered. That is not play a policy should learn,
while a job fought hard and lost is. :func:`mark` gives every job
of a video (:func:`agentzero.corpus.hud.jobs`) how it ended and whether it
was a dive, from the HUD reader's wave table and its track (every second's
reading):

- **How the job ended** (:func:`ending`). Its last wave's countdown ran to
  0 (followed there, or the timer stood at 0 when its time was up):
  ``quota`` if the egg counter (cleaned as the eggs files are, read up
  to :data:`agentzero.corpus.eggs.AFTER_S` past the end, which the last
  eggs reach) fell short of the quota; ``wipe`` of the
  next wave if that wave's number, egg counter and waiting timer showed
  but its countdown never began or stopped within seconds, too soon for
  the wave table (:data:`NEXT_WAVE_S`); else ``clear``
  (wave 3 or later, or the King Salmonid's extra wave came) or ``cut``
  (the video or its HUD stops after an earlier wave). It broke off:
  ``wipe`` when the HUD shows no running timer for :data:`WIPE_QUIET_S`
  after it (the failure banner, then the results), ``lost`` when a
  countdown shows again at once (a cut in the stream), ``cut`` at the end
  of the video.
- **A dive** (:func:`judge`), for ``wipe`` and ``quota`` only. A wave
  lost within :data:`FAST_S` of its countdown's start scores 1: no team of
  these players is wiped that soon unless it wants to be. Later, ``fast``
  falls from 1 to 0 at :data:`SLOW_S`, and ``played`` is the golden eggs
  delivered by then against the pace that meets the quota (none asked in
  the first :data:`NO_EGGS_S`, at most 1); the score is ``fast * (1 -
  played)`` (lost early with little delivered) or ``1 - 2 * played``
  (next to nothing delivered, however late: standing still until the time
  runs out), whichever is larger. When a player left during the wave (the
  quota falls with the team), eggs that did not come are theirs, and only
  the first counts. A job is a dive from :data:`DIVE_SCORE`.

On the first videos (Azu's streams), dives came 0 to 24 s into a
countdown with 0 eggs, most often right after a strong wave (76/30 in a
fog wave 1, then wave 2 thrown in its waiting count), and genuine wipes
34 to 94 s in, above the pace (25/30 at 50 s, 49/30 at 82 s) or after a
player left (3/22 at 34 s, the quota down from 30);
one wave lost at 62 s with 0/30 while Boss Salmonids fell and their eggs
lay about is a dive by its eggs alone. Screen motion (the mean change of
the picture between frames) did not tell them apart: a thrown wave shows
swimming and fighting too. Before a thrown wave the job was played for
real: ``dive_at_s`` marks where the throw begins (the end of the last
wave played, or the job's start when wave 1 is thrown).
"""

from agentzero.corpus.eggs import AFTER_S, UNSEEN_S, fit_wave

WIPE_QUIET_S = 10.0
"""Seconds without a timer on the HUD after a countdown breaks off that make
it a wipe (the failure banner, then the results; a cut in the stream shows
the next countdown at once)."""

FAST_S = 20.0
"""A wave lost this soon after its countdown began scores 1 for ``fast``..."""

SLOW_S = 45.0
"""... and from this long after, 0."""

NEXT_WAVE_S = 45.0
"""After a wave's countdown ran out, the next wave shows its number, its
egg counter and a timer at 100 within this (the pause, then its own 10 s
count; the King Salmonid's wave has no egg counter); if its countdown
(99, 98, ...) never starts, the team was wiped in between: no Salmonid is
left then, so only on purpose. (The results screen shows its own count,
from 20, in the same corner.)"""

MIN_COUNTDOWN = 6
"""Readings of the next wave's countdown within its first 15 s that show it
went on (the wave table needs four; a job the table split, such as Eggstra
Work's fifth wave read as a third, has them all)."""

RAN_OUT_S = 5.0
"""A countdown followed to within this of 0 ran out (its last seconds are
often not read: the timer then shows 0 for a while). One that broke off
earlier ran out if the timer shows that 0 (:func:`_stood_at_zero`)."""

NO_EGGS_S = 10.0
"""The first seconds of a wave, which bring no golden eggs."""

DIVE_SCORE = 0.5
"""Jobs whose score reaches this are dives."""

WAVE_SECONDS = 100.0
"""A wave's countdown."""


def _eggs(readings: list[dict], start: float, end: float) -> dict | None:
    """The egg counter by the end of ``[start, end]``: ``eggs`` delivered,
    the ``quota`` then, and ``quota_was``, the quota before it fell (a
    player left the job) or None. Cleaned as the eggs files are
    (:func:`agentzero.corpus.eggs.fit_wave`, each reading counting: at one
    a second, the last eggs are often read once): the count only rises (a
    count of 100 or more read with an 8 for a 0, 181 for 101, is taken as
    it may be) and the quota only falls, so a misread digit does not stay:
    the clear's sparkles turn 90 into a lone 9, a stray stroke 103 into
    183."""
    inside = [r for r in readings if start <= r["t"] <= end]
    counters = [(r["t"], *r["eggs"]) for r in inside if r["eggs"]]
    if not counters:
        return None
    fitted = fit_wave([r["t"] for r in inside], counters, confirm=False)
    known = [(d, q) for d, q in fitted if d is not None and q is not None]
    if not known:
        return None
    delivered, quota = known[-1]
    first = known[0][1]
    return {
        "eggs": delivered,
        "quota": quota,
        "quota_was": first if first > quota else None,
    }


def _quiet(readings: list[dict], t: float) -> bool:
    """Whether no running timer shows for :data:`WIPE_QUIET_S` after ``t``."""
    return not any(
        t + 1.5 < r["t"] <= t + WIPE_QUIET_S and r["timer"] not in (None, 0, 100)
        for r in readings
    )


def _stood_at_zero(readings: list[dict], end: float, time_up: float) -> bool:
    """Whether a countdown last followed to ``end`` went on to 0: the timer
    shows 0 twice or more when its ``time_up`` has come (it stays until the
    clear's banner is gone; a lost wave has none), and was never gone for more
    than :data:`~agentzero.corpus.eggs.UNSEEN_S` before (a light over the HUD's
    corner in the last seconds hides it for 5 to 9 s; the 0 of another wave
    comes after the results)."""
    zeros = 0
    for r in readings:
        if r["timer"] is None or not end < r["t"] <= time_up + AFTER_S + 1.5:
            continue
        if r["t"] - end > UNSEEN_S:
            return False
        end = r["t"]
        zeros += r["timer"] == 0 and r["t"] >= time_up - 1.5
    return zeros >= 2


def _next_wave_lost(
    readings: list[dict], end: float, duration_s: float | None
) -> dict | None:
    """The wave after one that ran out at ``end``, if it showed its number,
    egg counter and waiting timer (100) and was lost before its countdown
    or within seconds of it (fewer than :data:`MIN_COUNTDOWN` readings, too
    few for the wave table): ``after_s``, ``at_s`` (its last reading),
    ``eggs`` and ``quota``."""
    if duration_s is not None and end + NEXT_WAVE_S + WIPE_QUIET_S > duration_s:
        return None
    waiting = [
        r["t"]
        for r in readings
        if end < r["t"] <= end + NEXT_WAVE_S and r["timer"] == 100
    ]
    counter = _eggs(readings, waiting[0], waiting[-1]) if waiting else None
    if counter is None:
        return None
    first = next(
        (
            r
            for r in readings
            if waiting[-1] < r["t"] <= waiting[-1] + 5 and 90 <= (r["timer"] or 0) < 100
        ),
        None,
    )
    last_t, after_s = waiting[-1], 0.0
    if first is not None:
        began = first["t"] + first["timer"]
        countdown = [
            r
            for r in readings
            if first["t"] <= r["t"] <= first["t"] + 15
            and r["timer"]
            and abs(r["t"] + r["timer"] - began) <= 1.5
        ]
        if len(countdown) >= MIN_COUNTDOWN:
            return None
        last_t, after_s = countdown[-1]["t"], WAVE_SECONDS - countdown[-1]["timer"]
    if not _quiet(readings, last_t):
        return None
    return {"after_s": float(after_s), "at_s": last_t, **counter}


def ending(
    job: dict, waves: list[dict], readings: list[dict], duration_s: float | None
) -> dict:
    """How a job ended (see the module): ``kind``, the last ``wave``,
    ``after_s`` (seconds since its countdown began), ``at_s`` (the video
    time it ended: that wave's last reading), ``eggs`` and ``quota``
    at its end (None when the counter was not read). ``waves`` is the wave
    table's (for each wave's ``timer_at_start``)."""
    last = job["waves"][-1]
    table = next(
        (w for w in waves if abs(w["start_video_s"] - last["start_s"]) < 0.01), {}
    )
    begun = WAVE_SECONDS - table.get("timer_at_start", WAVE_SECONDS)
    after_s = round(begun + last["end_s"] - last["start_s"], 1)
    time_up = last["start_s"] - begun + WAVE_SECONDS
    ran_out = (
        last["to_zero"]
        or after_s >= WAVE_SECONDS - RAN_OUT_S
        or _stood_at_zero(readings, last["end_s"], time_up)
    )
    # The last eggs of a wave that ran out are counted in its last second
    # and after it (up to 5 s): the counter stays up until the clear
    counted = max(last["end_s"], time_up) + AFTER_S if ran_out else last["end_s"]
    counter = _eggs(readings, last["start_s"], counted)
    out = {
        "wave": last["wave"],
        "after_s": after_s,
        "at_s": last["end_s"],
        **(counter or {"eggs": None, "quota": None, "quota_was": None}),
    }
    end = last["end_s"]
    if last["extra"]:
        return {"kind": "clear", **out}
    if ran_out:
        if counter is not None and counter["eggs"] < counter["quota"]:
            return {"kind": "quota", **out}
        lost = _next_wave_lost(readings, end, duration_s)
        if lost is not None:
            return {"kind": "wipe", "wave": last["wave"] + 1, **lost}
        return {"kind": "clear" if last["wave"] >= 3 else "cut", **out}
    if duration_s is not None and end + WIPE_QUIET_S > duration_s:
        return {"kind": "cut", **out}
    return {"kind": "wipe" if _quiet(readings, end) else "lost", **out}


def judge(end: dict) -> tuple[float, str]:
    """A job's dive score (see the module) and why, from its
    :func:`ending`."""
    kind, wave, after = end["kind"], end["wave"], end["after_s"]
    eggs, quota = end["eggs"], end["quota"]
    counter = "no egg counter read" if eggs is None else f"{eggs}/{quota} eggs"
    if kind == "clear":
        return 0.0, "cleared"
    if kind == "cut":
        return 0.0, f"the video or its HUD stops after wave {wave}"
    if kind == "lost":
        return 0.0, f"wave {wave}'s countdown breaks off and goes on (a cut)"
    if kind == "quota":
        what = f"wave {wave} ran out of time with {counter}"
    elif after == 0:
        what = f"wave {wave} lost before its countdown began ({counter})"
    else:
        what = f"wave {wave} lost {after:.0f} s into its countdown with {counter}"
    if end.get("quota_was"):
        what += f", after a player left (quota {end['quota_was']} to {quota})"
    if kind == "wipe" and after <= FAST_S:
        return 1.0, what
    fast = 0.0
    if kind == "wipe":
        fast = min(1.0, max(0.0, (SLOW_S - after) / (SLOW_S - FAST_S)))
    if eggs is None or not quota:
        return round(fast, 2), what
    pace = quota * max(0.0, after - NO_EGGS_S) / (WAVE_SECONDS - NO_EGGS_S)
    played = min(1.0, eggs / max(pace, 1.0))
    idle = 0.0 if end.get("quota_was") else 1.0 - 2.0 * played
    return round(max(fast * (1.0 - played), idle, 0.0), 2), what


def mark(
    jobs: list[dict],
    waves: list[dict],
    readings: list[dict],
    duration_s: float | None,
) -> list[dict]:
    """The jobs with ``ending`` (:func:`ending`), ``dive``, ``dive_score``,
    ``dive_reason`` and, for dives, ``dive_at_s``: where the throw begins
    (the end of the wave before the lost one, else the job's start)."""
    out = []
    for job in jobs:
        end = ending(job, waves, readings, duration_s)
        score, reason = judge(end)
        marked = {
            **job,
            "ending": end,
            "dive": score >= DIVE_SCORE,
            "dive_score": score,
            "dive_reason": reason,
        }
        if marked["dive"]:
            played = [w for w in job["waves"] if w["wave"] < end["wave"]]
            marked["dive_at_s"] = played[-1]["end_s"] if played else job["start_s"]
        out.append(marked)
    return out
