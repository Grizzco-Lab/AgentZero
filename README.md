# AgentZero

AgentZero learns to play Splatoon 3 Salmon Run from gameplay video. The first
step is an inverse dynamics model (IDM) in the style of OpenAI's
[VPT](https://arxiv.org/abs/2206.11795): a non-causal model that sees a window
of past and future frames and predicts the Pro Controller action at each
frame. Trained on a small set of recordings with controller input, it can then
label unlabeled gameplay videos.

This repository currently holds the project setup and the data loader.

## Setup

Requires [uv](https://docs.astral.sh/uv/), FFmpeg (`ffmpeg`, `ffprobe` and
its libraries, used by torchcodec) and an NVIDIA GPU with a driver for CUDA 13.

```bash
uv sync
uv run python -c "import torch; print(torch.__version__, torch.cuda.is_available(), torch.cuda.get_device_name(0), torch.cuda.get_device_capability(0))"
```

PyTorch and torchcodec come from the PyTorch `cu130` wheel index (see
`pyproject.toml`).

## Try it

Load every session as 64-frame clips at 360p (640×360) and print one item:

```python
from agentzero.data.dataset import ClipDataset
from agentzero.data.session import find_sessions, load_session

root = "/home/cjr/DropboxRemote/SalmonRun/Dataset"
sessions = [load_session(p) for p in find_sessions(root)]
item = ClipDataset(sessions, clip_len=64)[0]
print({name: tuple(value.shape) for name, value in item.items()})
```

Save it as `try.py` and run `uv run python try.py`. To check the alignment
by eye, draw the actions onto a session's video, keeping its sound if
recorded (written to `out/<session>.mp4`):

```bash
uv run agentzero-overlay /home/cjr/DropboxRemote/SalmonRun/Dataset/2026-09-25_13-47-35
```

## Inspecting labels frame by frame

The inspector serves a page (on all interfaces, port 8765) showing one frame
at 360p with its true actions drawn on it, a scrubber to seek, the three
frames on each side, a table of their labels and the session's details. Give
it a folder of sessions to start with a session picker (start time,
duration, segments, video, sound, game settings, calibrated delay), or one
session to open it directly:

```bash
uv run agentzero-inspect /home/cjr/DropboxRemote/SalmonRun/Dataset
uv run agentzero-inspect /home/cjr/DropboxRemote/SalmonRun/Dataset/2026-09-25_11-26-22
```

It uses the procon-rs studio's stylesheet and View menu (Studio, Joy and
Telemetry themes, Phone layout), remembered in the same browser storage, so
a theme chosen in either tool applies to both. `web/studio.css` is a
verbatim copy of `procon-rs/web/style.css`: re-copy it when the studio
changes instead of editing it; inspector-only rules live in
`web/inspector.css`.

Keys: Space play/pause at the segment's frame rate (0.25×, 0.5× or 1×), ←/→
one frame, Shift+←/→ ten frames, R a random frame where something
happens (a button changes or the gyro turns), Shift+R any random frame, G go
to a frame number or a time (`12.5s`, `1:02.5`). The URL hash
(`#s=<session>&seg=video-01.mkv&n=123&delay=0`) keeps the view, so it can
be reloaded, shared or left with Back. The delay box starts at the
session's calibrated delay; change it to check by eye that, say, a shot
appears on the frame where ZR is first pressed. `--segment`,
`--controller-shift-ms` and `--video-delay-ms` work as for the loader.

Labels are JSON lines, one per video frame of a segment, and are also the
format an IDM will write:

```json
{"frame": 12, "valid": true, "buttons": ["zr", "y"], "left_stick": [2048.0, 2101.5], "right_stick": [1990.0, 2048.0], "gyro_deg": [0.01, -0.35, 0.2]}
```

Buttons use procon-rs names (`y x b a sr_right sl_right r zr minus plus
r_stick l_stick home capture down up right left sr_left sl_left l zl`), sticks
are raw 12-bit, `gyro_deg` is the rotation over the frame. Export a segment's
ground truth with `uv run agentzero-labels <session_dir> [--segment
video-01.mkv] [-o out.jsonl]`, and compare predictions against it with
`agentzero-inspect <session_dir> --predictions labels.jsonl`: truth and
prediction appear side by side, differences in red.

## Data

Sessions are recorded with
[procon-rs](https://github.com/Grizzco-Lab/procon-rs): a Raspberry Pi proxies
the Pro Controller to the Switch and streams every HID report to a Linux host
that captures the video. Each session folder `YYYY-MM-DD_HH-MM-SS/` holds:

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

The delay differs per session: in older recordings the studio stamped frames
on arrival, after a queue of varying length (about 410 ms in
2026-09-25_11-26-22, 200 ms in 2026-09-25_13-06-16). Newer ones stamp the
capture time but still include the game, display and capture card latency.
`agentzero-calibrate` measures it: gyro aiming and the right stick turn the
camera at once, so it cross-correlates the controller's rotation with the
camera motion in the video (phase correlation between frames) and finds the
lag, per 2000-frame window and signal, skipping menus. Each signal must
correlate with the sign seen in sessions checked by eye (yaw with horizontal
motion positively, pitch with vertical and right stick x with horizontal
negatively), so noise of the other sign never counts:

```bash
uv run agentzero-calibrate --all /home/cjr/DropboxRemote/SalmonRun/Dataset
```

Results, with a confidence and the per-window numbers, go to
`calibration.json` at the repository root. `load_session` uses a session's
calibrated delay (if its confidence is high or medium) unless
`video_delay_ms` is given.

`ClipDataset` yields frames `[T, 3, H, W]` (uint8) with the same frames'
actions. Frames default to 360p (640×360), small enough to train on yet
large enough for Splatoon's small, distant targets; `height` and `width`
choose another size (the overlay has `--height` and `--width`). 360p
recordings are decoded as is and larger ones scaled down while decoding;
asking for more pixels than a recording has is an error, never an upscale.
`ClipDataset(..., with_audio=True)` adds each clip's sound, and
`agentzero.data.dataset.load_audio` decodes a segment's sound track.

## Development

```bash
uv run pytest            # tests on the real sessions use AGENTZERO_DATASET
uv run ruff format
uv run ruff check
```
