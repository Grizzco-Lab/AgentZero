# Top-player video corpus

This page covers `agentzero-corpus`, which collects Salmon Run jobs from
strong players' YouTube streams (listing, filtering, checking by the HUD,
downloading, transcoding, cutting into jobs and marking dives), and the corpus
made the same way from the player's own old recordings;
`agentzero-label-corpus` labels both with the IDM.

`agentzero-corpus` (`src/agentzero/corpus/`) collects Salmon Run gameplay
from strong players' YouTube streams for the policy: it lists channels,
filters their videos by metadata, checks the candidates by the HUD, downloads
the kept ones and indexes their jobs. It needs `yt-dlp` (keep it recent),
`ffmpeg` and procon-rs's HUD reader (`gameplay-vision`, as for
`agentzero-refresh`); no cookies or account. Every request (yt-dlp's
`--user-agent`, ffmpeg's, the HLS segments') sends your own browser's
User-Agent, `BROWSER_USER_AGENT` (else `DISCORD_USER_AGENT`) from the
environment or procon-rs's env file (`$PROCON_ENV`, else
`~/.config/procon/env`); without one nothing goes out.

```bash
uv run agentzero-corpus list https://www.youtube.com/@AzuJETMAN   # /streams and /videos
uv run agentzero-corpus filter [-v]      # metadata rules: candidate or excluded, why
uv run agentzero-corpus check            # visual check of the candidates
uv run agentzero-corpus download --target-hours 100
uv run agentzero-corpus run --target-hours 100   # check and download at once
uv run agentzero-corpus status           # counts and hours at each stage
uv run agentzero-corpus dives [--all]    # jobs thrown on purpose (--all: every lost job)
uv run agentzero-corpus dives --clips DIR  # clips of the borderline cases, to judge by eye
uv run agentzero-corpus list             # the active channels of channels.toml (new streams)
uv run agentzero-corpus list Landy       # a queued channel, by its name there
```

The corpus lives in `~/DropboxRemote/SalmonRun/TopPlayers`
(`--corpus` or `AGENTZERO_CORPUS`): `channels.toml` (the channels, each
`active` or `queued`: `list` without arguments lists the active ones, `list
<name>` any one), `manifest.jsonl` (a line per video with what each step
found), `segments.jsonl` (the index below) and a folder per channel with
`<id>.mp4`, the HUD reader's `<id>.wave_starts.json`, `<id>.sightings.json`
and `<id>.track.jsonl.gz` (every second's reading). Work
happens in a local staging folder (`~/.cache/agentzero/corpus`, `--staging`
or `AGENTZERO_CORPUS_STAGING`) that also keeps `corpus.log`: a video is
downloaded and cut there, then copied into the corpus under a hidden name and
renamed, so no half-written file syncs; on the rclone mount the next video
is moved only once the one before has reached Dropbox, so the mount's cache
on the local disk holds one video at a time.

- **Filter** (`rules.py`): Salmon Run terms in the title (Japanese,
  English, Chinese and romaji: the mode, Big Run, Eggstra Work, stage and
  boss names, slang for grinding; `SALMON_TERMS`) make a candidate, even
  next to battle terms (some channels tag every stream with Salmon Run);
  battle terms alone (X Battle, Splatfest, the ranked modes), other games,
  Splatoon 2, watch or review streams and videos under 3 minutes are
  excluded; a Splatoon title without a mode, or no terms at all, stays a
  candidate for the check.
- **Check**: for each candidate a point every 20 minutes (6 to 16 points);
  at each, one HLS segment of the 360p stream (about 5 s, a few hundred kB)
  is read by the HUD reader at 1 fps. A point is Salmon Run when a wave's
  countdown runs and the wave number or egg counter is read (the battle
  modes' 100-to-0 counts have neither). Videos with a Salmon Run point are
  kept; the share of such points estimates the time in waves.
- **Download**: 720p H.264 with AAC in MP4 (`youtube.DOWNLOAD_FORMAT`). A
  60 fps stream has no 720p at 30 fps on YouTube, so those come at 720p60
  (about 1.4 GB per hour) and are transcoded (below). Kept videos
  go most Salmon Run first, newest first within, one at a time, at most
  5 MB/s (`--limit-rate`), a pause of 1 to 3 minutes between videos, until
  the Salmon Run hours reach `--target-hours`. The local disk keeps 100 GB
  free (`--min-free-gb`), and no step starts while the host has less than
  8 GB of memory available. YouTube cuts long downloads every few hundred
  MB; yt-dlp continues each time (300 retries per file), a failed download
  is resumed first next time and given up after three. Unavailable videos
  (private, removed, members only) are remembered and not asked for again.
- **Transcode** (`transcode.py`): a video faster than 30 fps becomes
  720p30 before it is cut: every other frame (`fps=30` keeps each frame at
  its time, so the HUD's seconds and the segment index hold), AAC at
  96 kb/s, NVENC H.264 at constant quality 31 (p5, B-frames, a keyframe
  every 5 s; no adaptive quantization or lookahead, which run as CUDA
  kernels beside a training job): about 13 times real time, about 70% of
  the download's size (1.55 to 1.08 GB per hour on the first videos; VMAF
  92 at 720p and 99 at 360p against the source's frames on a busy Eggstra
  Work excerpt, where constant quality 24 to 26 would have been larger
  than the 60 fps download, as re-encoding keeps YouTube's noise). While
  the studio records (a session without `stopped_at_unix_ms`) or the GPU
  is short of memory, libx264 (`medium`, CRF 28, four threads, nice 19)
  does it; a recording that starts during an NVENC transcode stops it and
  libx264 starts over. The transcode must start and last as its source
  does, and the HUD must read the same at a few moments of its waves in
  both files, before it replaces the download. Videos downloaded before
  are converted the same way when the downloader has nothing to finish:
  copied into staging, transcoded, cut, and renamed over the old file.
- **Cut**: the HUD reader scans each downloaded video (`hud scan --every
  1 --track`); a job is a run of waves at most 45 s apart (20 to 24 s
  between a job's waves, a minute or more between jobs) or with the HUD in
  sight between them, whose numbers go on: the next number (Eggstra Work's
  five too), the same wave again after a cut in the stream, or a number the
  reader could not read, counted within the job from those it read (a call's
  name tag over the label once turned a video's jobs into waves 4, 5 and 3;
  tables read before the reader knew the digits 4 and 5 split each Eggstra
  job in two). The job is grown over the HUD's sightings around them (the
  wave number or egg counter read: a wave about to start, the pause between
  waves, a wave lost to a wipe within seconds), so it runs from wave 1's
  pre-countdown to the failure or results screen, plus 5 s before and 8 s
  after. The sightings
  are kept as `<id>.sightings.json` and the readings as
  `<id>.track.jsonl.gz` next to the wave table, so `cut --redo` recomputes
  the jobs without scanning again. Files are not cut; each job
  is a line of `segments.jsonl`:

```json
{"video": "AzuJETMAN/RqqRtI53lJc.mp4", "id": "RqqRtI53lJc", "channel": "Azu", "date": "2025-04-10", "job": 0, "start_s": 14.0, "end_s": 382.0, "waves": [{"wave": 1, "start_s": 28.5, "end_s": 128.5, "extra": false, "to_zero": true}, ...], "width": 1280, "height": 720, "fps": 30.0, "ending": {"kind": "clear", "wave": 3, "after_s": 100.0, "at_s": 368.5, "eggs": 41, "quota": 35, "quota_was": null}, "dive": false, "dive_score": 0.0, "dive_reason": "cleared"}
```

`video` is relative to the corpus folder; decode `[start_s, end_s)` of it
(`to_zero`: the wave's countdown was followed to 0, not lost to a wipe or a
cut). Each line also says how the job ended and whether it was a dive:

- **Dives** (`dives.py`): a team that wants a job over (a bad wave ahead,
  or grinding the first waves' eggs) jumps into the water, often in the
  pause before the next wave, or stops delivering eggs; a job fought hard
  and lost is kept. From the HUD's track, `ending` is `clear`, `quota`
  (the countdown ran out short of the quota: the counter cleaned as the eggs
  files are, up to 6 s past the end, which the last eggs reach), `wipe` (the countdown broke
  off and no running timer shows for 10 s: the failure banner, then the
  results; or the next wave showed its number, egg counter and waiting
  100 and its countdown never began or stopped within seconds, too soon
  for the wave table), `lost` (a countdown shows again at once: a cut in
  the stream) or `cut` (the video ends). A wave lost within 20 s of its
  countdown scores 1 (`dive_score`); later, `fast` falls from 1 to 0 at
  45 s, `played` is the eggs delivered against the pace that meets the
  quota (none asked in the first 10 s), and the score is `fast × (1 −
  played)` or `1 − 2 × played`, whichever is larger (only the first when
  a player left mid-wave: the quota falls, `quota_was`). A job is a `dive`
  from 0.5, with a `dive_reason` (`wave 2 lost before its countdown began
  (0/32 eggs)`) and `dive_at_s`, the end of the last wave played for real.
  On the first twelve videos (351 jobs: 249 cleared, 60 dives, 34 genuine
  wipes, 3 out of time, 5 cut), dives fell 0 to 24 s into a countdown
  with 0 eggs (one more at 62 s with 0/30, Boss Salmonids felled and their
  eggs left lying), and genuine wipes 34 to 94 s in, above the pace
  (25/30 at 50 s) or after a player left; screen motion (a thrown wave
  shows swimming and fighting too) did not separate them. Most dives
  follow waves played well (a stream farming waves 1 and 2 throws wave 2
  or 3), so 2.6 of their 3.1 h come before `dive_at_s`. `agentzero-corpus dives
  --clips DIR` writes clips of the cases the timing does not settle.
  `store.read_segments` leaves dives out unless asked.

YouTube's refusals ("Sign in to confirm you're not a bot", HTTP 429:
`youtube.Refused`) stop `list`, `check`, `download` and `run` at once,
with exit code 75 (try again the next day); a refused download does not
count as one of the video's attempts. `AGENTZERO_CORPUS_ENCODER=x264`
keeps every transcode on libx264, off the GPU.

Every step is resumable and stops cleanly: `check`, `download` and
`run` write their process id into `check.lock` / `download.lock` in the
staging folder, `kill <pid>` stops them (a partial download continues next
time) and running the command again carries on.

## The player's own archive

The player's own old recordings (Splatoon 3, video only, no controller
input: `~/DropboxRemote/SalmonRun/PastGameplay`, read only) are a
corpus of their own, `~/DropboxRemote/SalmonRun/OwnArchive`
(`agentzero.policy.corpus.OWN_ARCHIVE`), never `TopPlayers`, which holds
only top players' public videos. `agentzero-corpus local` takes files on
disk instead of YouTube ids (`agentzero.corpus.local`): each file is a
manifest entry (`local`: its path, size and time; `date` from a name that
is its start time, else the file's time), copied into the staging folder
(`rclone copyto` from a file on the rclone mount, so the mount's cache does
not fill with it) and finished as a download is: 720p30 (a taller video is
scaled down too, `transcode.HEIGHT`), the HUD's cut into jobs, the dives,
the move into `own/<id>.mp4`. Every job line of its `segments.jsonl` (and
every row of `waves.json`) carries the entry's marks
(`store.MARK_FIELDS`): `player` (`you`), `dataset` (`own-archive`) and
`provenance` (own archive 2023-12 to 2025-07, top 0.1% by the player's
own estimate), so training can take it in, leave it out or weigh it.

```bash
uv run agentzero-corpus --corpus ~/DropboxRemote/SalmonRun/OwnArchive \
    --staging ~/.cache/nosnap/archive/staging local ~/DropboxRemote/SalmonRun/PastGameplay \
    --player you --dataset own-archive --provenance "..." [--max 1] [--ids ID ...]
uv run agentzero-label-corpus --checkpoint runs/v4/best.pt \
    --corpus ~/DropboxRemote/SalmonRun/OwnArchive --cache .cache/corpus-own
uv run python -m agentzero.policy.objects --checkpoint runs/state/v6/best.pt \
    --groups runs/events/groups-v6.json --out runs/events/features/v6-own --no-index \
    --jobs IDS --corpus ~/DropboxRemote/SalmonRun/OwnArchive
```

The IDM's labels go to `OwnArchive/labels/v4`, the policy's tokens to
`.cache/corpus-own/v4`, v6's event features to `runs/events/features/v6-own`
(decoded from the corpus's videos, no state store entries); `waves read`
and `intros read --only own-` then `waves table` add its waves to
`runs/scores/waves.json`. `event_train --corpus-dir` takes several
corpora: add `OwnArchive` beside `TopPlayers`, with `v6-own` and
`.cache/corpus-own/v4` beside the other features and caches, to train on
it.

## The catalog (`agentzero.catalog`)

Every wave of the top players' corpus in one SQLite file, by stage, weapon
(the player's and the crew's), tide, event, mode, team (freelance or a fixed
team), eggs and result, each read with its confidence and source, with the
movement tricks found on Spawning Grounds, the climbs and jumps seen on Gone
Fission Hydroplant and Bonerattle Arena, and the pages to look through it.
Grizzco Lab's app Catalog shows them from
`~/.local/share/grizzco-lab/catalog/`; the `README.md` there (kept in
`src/agentzero/catalog/`) tells the player what it is, how far to trust it
and how to ask it from the shell. One command makes all of it again:

```bash
bash src/agentzero/catalog/make.sh             # new videos of the corpus are read first
bash src/agentzero/catalog/make.sh FOLDER ...  # and what another agent left in its folder (gather.py says which files)
python -m agentzero.catalog.moves              # the movement tricks of Spawning Grounds again (then make.sh)
```

A new video's frames go into the cache of `agentzero.state.waves` and
`intros` (`~/.cache/nosnap/waves`), and the labels of its jobs into the
label files there; `runs/scores/waves.json` is left alone. What is the
catalog's own is in `runs/catalog/`: `labels/` (the labels of the 66 videos
read on 2026-12-29, whose frames are not in the cache), `extra.json` and
`extrawave.json` (the crew's tiles, the hazard, the King Salmonid's wave),
`more.json` (names read by our own examples), `eggs.json`, `api/` (the public
schedule's answers), `teams/` (who each job is played with, by its name plates:
`agentzero.corpus.teams`; the title decides where they do not show, `teams.py`)
and `moves/` with its inputs. It is made of hours of reading: keep it. A page
takes the lab's light or dark and its theme's colors by the lines of `THEME`
(`src/agentzero/catalog/__init__.py`), put in place of its template's
`/*THEME*/`.
