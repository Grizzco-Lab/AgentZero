#!/usr/bin/env bash
# Cuts doc/agentone/ev1-live.mp4: three moments of ev1 playing the Salmon Run
# tutorial live on 1 October 2026 (the studio's bot runs, which record what
# the Switch showed), read straight from the sessions' videos on the mount:
# only the seconds used are read. The captions are the page's (CUES in
# doc/agentone.html, from the runs' agentzero.jsonl); the picture carries
# only each moment's session and time.
#
#   1. bot-2026-10-01_20-44-15, 12.0-18.5 s: a Scrapper drives at it
#   2. bot-2026-10-01_20-41-33, 14.0-23.0 s: a Steelhead's bomb grows overhead
#   3. bot-2026-10-01_20-44-15, 101.0-108.8 s: an egg in hand at the basket
#      (the player took over at 108.9 s; the cut ends before)
#
# Usage: doc/agentone/clip.sh [dataset folder]
set -euo pipefail
D=${1:-/home/cjr/DropboxRemote/SalmonRun/Dataset}
here=$(dirname "$0")
font=/usr/share/fonts/TTF/JetBrainsMono-Medium.ttf
# [session, start s, seconds]
cuts=(
  "bot-2026-10-01_20-44-15 12.0 6.5"
  "bot-2026-10-01_20-41-33 14.0 9.0"
  "bot-2026-10-01_20-44-15 101.0 7.8"
)
inputs=()
filters=""
i=0
for cut in "${cuts[@]}"; do
  read -r session start seconds <<<"$cut"
  inputs+=(-ss "$start" -t "$seconds" -i "$D/$session/video-01.mkv")
  end=$(echo "$start + $seconds" | bc)
  out=$(echo "$seconds - 0.3" | bc)
  label="$session  ${start}-${end} s"
  filters+="[$i:v]scale=960:540:flags=lanczos,fps=30,setpts=PTS-STARTPTS,"
  filters+="drawtext=fontfile=$font:text='$label':fontsize=17:fontcolor=white:"
  filters+="box=1:boxcolor=black@0.55:boxborderw=7:x=w-tw-16:y=14,"
  filters+="fade=t=in:st=0:d=0.3,fade=t=out:st=$out:d=0.3[v$i];"
  i=$((i + 1))
done
filters+="[v0][v1][v2]concat=n=3:v=1:a=0[v]"
nice -n 15 ffmpeg -hide_banner -loglevel error -y "${inputs[@]}" \
  -filter_complex "$filters" -map "[v]" -threads 4 \
  -c:v libx264 -preset slow -crf 30 -pix_fmt yuv420p -movflags +faststart -an \
  "$here/ev1-live.mp4"
# The poster: the Steelhead's moment, its bomb overhead (6.5 + 4.0 s in)
nice -n 15 ffmpeg -hide_banner -loglevel error -y -ss 10.5 -i "$here/ev1-live.mp4" \
  -frames:v 1 -q:v 5 "$here/ev1-live.jpg"
ls -l "$here/ev1-live.mp4" "$here/ev1-live.jpg"
