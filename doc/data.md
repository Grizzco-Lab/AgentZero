# Data

This page covers the sessions AgentZero learns from: how procon-rs records
them and lines them up frame by frame, each session's video delay, which
frames count for training, loading sessions as clips, and the labels format,
which Grizzco Lab's Inkspector shows frame by frame.

## Sessions

Sessions are recorded with
[procon-rs](https://github.com/Grizzco-Lab/procon-rs): a Raspberry Pi proxies
the Pro Controller to the Switch and streams every HID report to a Linux host
that captures the video. The `gameplay-data` crate in procon-rs reads the
format and aligns controller input to video frames for both the studio and
this project, so the two cannot drift apart; `tests/test_parity.py` checks it
against this project's former pure-Python loader (`tests/legacy.py`). Each
session folder `YYYY-MM-DD_HH-MM-SS/` holds:

- `session.json`: start/stop times, the proxy's clock offset and the video
  segments (`video-01.mkv`, a new one after each pause) with the host Unix ms
  of their first frame, the frame rate and height.
  With "Record sound", `video.audio` gives the codec, sample rate and
  channels, and segments with sound have `audio_start_unix_ms`.
  Newer sessions add `game_settings`: Splatoon 3's motion controls, motion
  and stick sensitivity (-5 to 5) and axis inversion, which scale gyro and
  stick input into camera rotation (`Session.game_settings`, None if absent;
  clips carry `sensitivity` = `[motion, stick]`, NaN if unknown).
- `controller.bin`: 80-byte records of the Pi's timestamp, report size
  (0 = heartbeat), sequence number, `forward_us` (µs until the Switch took
  the report; 0 = unknown, as in older files) and the 64-byte HID input
  report.
- `video-NN.mkv`: H.264, 16:9, constant frame rate; with sound, also an Opus
  track (48 kHz stereo) that starts with the first frame.

Opening a session reads only headers: frame `n` of a current recording is at
`start_unix_ms + n * 1000 / fps` and the frame count comes from the video
header. Older sessions (no `fps` in `session.json`) have gaps, so their
packet timestamps are probed once and cached in `.cache/probe.json`.

`agentzero.data` turns a session into one table per segment with, for every
video frame: buttons pressed (at any / every report in the frame), mean raw
stick positions, gyro rotation in degrees, mean acceleration in g and a mask
for frames without reports. Two offsets shift the streams:
`controller_shift_ms` (added to Pi timestamps, default 0 since both machines
use NTP) and `video_delay_ms` (input-to-video latency).

## The video delay

The delay differs per session: in older recordings the studio stamped frames
on arrival, after a queue of varying length (about 410 ms in
2026-09-25_11-26-22, 200 ms in 2026-09-25_13-06-16). Newer ones stamp the
capture time but still include the game, display and capture card latency.
`agentzero-calibrate` measures it: gyro aiming and the right stick turn the
camera at once, so it finds the lag at which the controller's rotation best
explains the camera motion in the video (sub-pixel phase correlation between
frames). It uses only frames with clear aiming input, wherever they are in the
session, and leaves out running (the left stick also moves the picture). One
least-squares fit per lag relates horizontal motion to gyro yaw and the right
stick together and vertical motion to gyro pitch; the lag explaining the most
variance wins. Resampling the aiming bursts gives a 90% interval, and the
confidence is high when it spans at most ±1 frame with 10 s of aiming:

```bash
uv run agentzero-calibrate --all ~/DropboxRemote/SalmonRun/Dataset
```

Presses of B (jump, squid roll) give a second estimate where aiming says
little: the picture's vertical motion right after fresh presses, compared with
calm moments without a press, rises a fixed animation latency after the delay.
Both estimates, their combination and each session's source go to
`calibration.json` at the repository root. Every session gets a delay, in this
order: set by hand (`manual`, from the studio's Inkspector; the calibrator
never replaces it unless run with `--replace-manual`), its own estimate when
confident (`session`), else the pooled delay of sessions recorded with the same
setup (`setup`, with a wider interval). A narrow interval is not enough: an
aiming fit explaining less than 1.5% of the motion's variance (those the
presses confirm explain 2.2 to 7.6%), or whose best lag has a rival with 40%
of its R² elsewhere on the lag curve, counts as low. Each session's estimate
is then compared with the delay of the other sessions of its setup; when
their intervals do not overlap, it stands only if its other method backs it
(2026-09-25_11-26-22's 410 ms, found by aiming and presses alike, against
232 ms for the other arrival-stamp sessions), else the session takes the
setup's delay, and when aiming and presses disagree, the one the setup
agrees with wins. The entry's `reason` says what happened. This came from
2026-09-27_13-27-42: aiming put it at 159 ms ±23, rated high, while the other
capture-stamp sessions lie at 111 to 129 ms and its presses could not tell
(±404 ms); it is 120 ms by eye, set by hand. `load_session` applies it unless
`video_delay_ms` is given; the rule lives in the `gameplay-data` crate, shared
with the Inkspector. 2026-09-25_14-05-24 has no confident estimate of its own
(both of its estimates, 210 and 187 ms, are low confidence) and its setup's
284 ms is too long for it, so it is set by hand to 200 ms.

## Controllable frames and practice sessions

**Controllable frames.** In cutscenes, on the results screen, in lobby
menus, in dialogs that take over the screen and in the pause between waves,
the controller still sends reports but nothing on screen answers them, so
those frames are left out of the loss and the metrics. `agentzero-controllable`
finds them by the HUD: a logistic regression on the two top corners of each
frame (weights in `src/agentzero/data/hud.json`, fitted to 172 frames marked
by hand; it misses 5 of them when each session is left out in turn), with a
1 s moving median. The lobby's practice area has its own HUD and counts as
controllable. The result, `controllable.json` at the repository root, lists
per session and video the ignored frames as `[start, stop)` ranges
(`agentzero.data.controllable` describes the format); sessions without an
entry count as controllable throughout.

**Practice sessions.** Four sessions (2026-09-25_11-52-07, 11-55-36,
13-47-35 and 14-05-24) were played in the lobby's practice area, not in a
job. They tie actions to the view, so the IDM trains on them (only the lobby
menus are masked), but they are not the game a world model or a policy
should learn. `sessions.json` at the repository root tags them
`"practice": true` (by hand for these four; `agentzero-refresh` tags new
sessions from the HUD's wave countdown); code for those models leaves them
out with `agentzero.data.session.practice_sessions()`. The same file holds
each session's game settings, the waves the HUD reader found and its camera
turn fit ([idm.md](idm.md)).

## Clips

`ClipDataset` yields frames `[T, 3, H, W]` (uint8) with the same frames'
actions. Frames default to 360p (640×360), small enough to train on yet
large enough for Splatoon's small, distant targets; `height` and `width`
choose another size (the overlay has `--height` and `--width`). 360p
recordings are decoded as is and larger ones scaled down while decoding;
asking for more pixels than a recording has is an error, never an upscale.
`ClipDataset(..., with_audio=True)` adds each clip's sound, and
`agentzero.data.dataset.load_audio` decodes a segment's sound track.

## Try it

Load every session as 64-frame clips at 360p (640×360) and print one item:

```python
from agentzero.data.dataset import ClipDataset
from agentzero.data.session import find_sessions, load_session

root = "/home/<user>/DropboxRemote/SalmonRun/Dataset"
sessions = [load_session(p) for p in find_sessions(root)]
item = ClipDataset(sessions, clip_len=64)[0]
print({name: tuple(value.shape) for name, value in item.items()})
```

Save it as `try.py` and run `uv run python try.py`. To check the alignment
by eye, draw the actions onto a session's video, keeping its sound if
recorded (written to `out/<session>.mp4`):

```bash
uv run agentzero-overlay ~/DropboxRemote/SalmonRun/Dataset/2026-09-25_13-47-35
```

## Inspecting labels frame by frame

Frame-by-frame checking lives in the procon-rs studio's **Inkspector** app
(`http://<studio host>:8090/#inspect`): it lists the sessions, shows each frame
with its labels drawn over it, plays and scrubs, and compares a predictions
file against the truth. It reads the sessions with the same `gameplay-data`
crate as this project and applies the delays in `calibration.json` (point the
studio's `[inspect] calibration` at it; by default
`../AgentZero/calibration.json` next to the studio's config). See the procon-rs
[manual](https://github.com/Grizzco-Lab/procon-rs/blob/main/doc/manual.md).

Labels are JSON lines, one per video frame of a segment, and are also the
format the IDM writes:

```json
{"frame": 12, "valid": true, "buttons": ["zr", "y"], "left_stick": [2048.0, 2101.5], "right_stick": [1990.0, 2048.0], "gyro_deg": [0.01, -0.35, 0.2]}
```

Buttons use procon-rs names (`y x b a sr_right sl_right r zr minus plus
r_stick l_stick home capture down up right left sr_left sl_left l zl`), sticks
are raw 12-bit, `gyro_deg` is the rotation over the frame. Export a segment's
ground truth with `uv run agentzero-labels <session_dir> [--segment
video-01.mkv] [-o out.jsonl]`; the Inkspector shows a predictions file next
to the truth, differences in red.
