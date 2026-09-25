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

`agentzero.data` turns a session into one table per segment with, for every
video frame: buttons pressed (at any / every report in the frame), mean raw
stick positions, gyro rotation in degrees, mean acceleration in g and a mask
for frames without reports. Two offsets for later calibration shift the
streams: `controller_shift_ms` (added to Pi timestamps) and `video_delay_ms`
(capture latency).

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
