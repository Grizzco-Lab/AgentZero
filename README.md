# AgentZero

AgentZero learns to play Splatoon 3 Salmon Run from gameplay video. The first
step is an inverse dynamics model (IDM) in the style of OpenAI's
[VPT](https://arxiv.org/abs/2206.11795): a non-causal model that sees a window
of past and future frames and predicts the Pro Controller action at each
frame. Trained on a small set of recordings with controller input, it can then
label unlabeled gameplay videos.

This repository holds the data loader (sessions recorded with procon-rs,
aligned per frame), the video delay calibration and IDM v0: dataset splits,
training, prediction and evaluation.

## Setup

Requires [uv](https://docs.astral.sh/uv/), a Rust toolchain, FFmpeg
(`ffmpeg`, `ffprobe` and its libraries, used by torchcodec), an NVIDIA GPU
with a driver for CUDA 13, and a checkout of
[procon-rs](https://github.com/Grizzco-Lab/procon-rs) next to this one
(`../procon-rs`): its `crates/gameplay-data` crate defines the recording
format and the per-frame alignment, and `uv sync` builds its Python module
(`gameplay_data`) with maturin as an editable dependency, rebuilding it when
its Rust sources change.

```bash
uv sync
uv run python -c "import torch; print(torch.__version__, torch.cuda.is_available(), torch.cuda.get_device_name(0), torch.cuda.get_device_capability(0))"
```

PyTorch, torchvision and torchcodec come from the PyTorch `cu130` wheel index
(see `pyproject.toml`). The first training run downloads ResNet-18's ImageNet
weights into `~/.cache/torch`.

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

Frame-by-frame checking lives in the procon-rs studio's **Inkspector** app
(`http://<studio host>:8090/#inspect`): it lists the sessions, shows each frame
with its labels drawn over it, plays and scrubs, and compares a predictions
file against the truth. It reads the sessions with the same `gameplay-data`
crate as this project and applies the delays in `calibration.json` (point the
studio's `[inspect] calibration` at it; by default
`../AgentZero/calibration.json` next to the studio's config). See the procon-rs
README.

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

## Training the IDM

The IDM (`src/agentzero/idm/`, v1) sees 64 frames (about 2.1 s) at 640×360
and predicts the controller at every one of them: a ResNet-18 with ImageNet
weights per frame, whose first convolution is inflated to look at 5 frames at
once and also takes each frame's difference from the previous one; the
feature map averaged into a 3×5 grid and projected to one vector per frame;
added to it, the picture's shift since the previous frame in each cell of a
4×4 grid (phase correlation, no weights) through a small MLP, and optionally
the sound (log-mel); a 4-layer bidirectional transformer over the 64 frames;
and one head per group: 22 buttons (on/off), 4 stick axes (11 bins) and 3
gyro axes (21 bins), with mu-law bins that are finer near rest. About 25M
parameters, half in the frame encoder. A camera turn moves the picture by
less than a pixel per frame, which v0 (a time-symmetric stem and one
attention-pooled vector per frame, `--no-motion --no-flow --pool attention`)
could not see: its gyro predictions did not correlate with the truth.
[`doc/idm-whiteboard.html`](doc/idm-whiteboard.html) explains it layer by
layer; the constants at the top of `model.py` and `actions.py` hold the sizes.

```bash
D=/home/cjr/DropboxRemote/SalmonRun/Dataset

# 1. Which frames train and which validate (writes splits.json)
uv run agentzero-split $D

# 2. Which frames the game ignores the controller in (controllable.json)
uv run agentzero-controllable --all $D

# 3. Train (checkpoints, args.json and metrics.jsonl in runs/v1/)
uv run agentzero-train --out runs/v1 [--steps 3000] [--batch 4] [--audio]

# 4. Label a session's video (or a plain video file); writes
#    out/v1/2026-09-25_11-26-22.pred.jsonl (out/<run>/<session>.pred.jsonl)
uv run agentzero-predict $D/2026-09-25_11-26-22 --checkpoint runs/v1/best.pt

# 5. Score it against the truth on the validation frames
uv run agentzero-eval $D/2026-09-25_11-26-22 \
    out/v1/2026-09-25_11-26-22.pred.jsonl --splits splits.json --part val

# 6. View it: in the Inkspector, open the same session and segment and enter
#    the file's path (on the studio host) under Predictions. It labels every
#    frame, but only the validation block (the end of each segment) was
#    unseen in training; the rest shows how well the model fits.
```

**Splits.** `--mode session` holds out whole sessions, so validation measures
labelling a recording the model has never seen; it needs more sessions than
today's six, two of which hold 85% of the frames. The default, `--mode time`,
validates on the last 15% of every segment (`--test-fraction` adds a test
block after it), with 64 unused frames between parts so that no window sees
frames of two parts. It shares stage, weapon and lighting with training, so it
is optimistic, and a session's end is often the results screen.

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

**Gyro bias.** The Pro Controller reads about +0.05, −0.06 and +0.01 °/frame
when held still, outside the central gyro bin (±0.025). Each session's bias
(the median over frames turning less than 0.3 °/frame on every axis) is
removed before binning; predictions add back the training sessions' mean,
stored in the checkpoint, so they come out in raw units.

**Loss.** Over controllable frames with controller reports: binary cross-entropy per
button and cross-entropy over the bins per stick and gyro axis, each group
averaged over its buttons or axes and weighted 4, 1 and 0.5 (buttons,
sticks, gyro; `LOSS_WEIGHTS`), so that each group adds about 1 when the
model only knows how often each class occurs. Buttons are rare (ZL is held
in 32% of the training frames, A in 1.7%), so a button's pressed frames
weigh `not pressed / pressed` on the training split, capped at 10
(`--pos-weight-cap`, 0 turns it off). After the last step, each button
pressed in at least 20 validation frames gets the threshold with the best
F1 there (0.5 otherwise), saved in `best.pt` and `last.pt` and used by
`agentzero-predict`; scores with tuned thresholds on those same frames are
optimistic.

**Training.** AdamW (the pretrained ResNet stages at 1e-4, the rest, stem
included, at 3e-4), warmup then cosine decay, bf16, gradient checkpointing,
8 decoding workers, seeded. On an RTX 4070 SUPER, 4 clips per step reserve
9.0 GiB (v1; 7.4 to 8.3 GiB for v0) and take 1.2 s, with the workers keeping up;
with the desktop's 2.2 GiB that leaves about 0.5 GiB free. Every `--val-every` steps it logs the
validation loss and headline metrics and saves `last.pt` (and `best.pt` on a
new best); `--resume runs/v1/last.pt` continues. With 14 minutes of data
v1 overfits after about 750 steps (training loss 0.76 at step 3000 while
the validation loss rose from 1.60 to 2.51), and `best.pt` (step 750)
scored better than step 3000 on most metrics. The validation frames are few
(1615 controllable ones) and both the checkpoint and the button thresholds
are chosen on them, so their scores are optimistic; compare checkpoints with
`agentzero-eval` rather than the loss alone. `--audio` only helps with
sessions recorded with sound; the others get a learned "no sound" input.

**Prediction and evaluation.** Windows slide by half a window; each frame's
probabilities are averaged over the windows covering it, weighted by how
central it sits in each. The output is in the labels format plus
`button_probs`. `agentzero-eval` prints per button precision/recall/F1 over
frames and over press onsets within `--tolerance` frames, per stick axis bin
accuracy, mean error and correlation (the right stick rests most of the
time, so its bin accuracy is high even for a model that always predicts
rest; the correlation is not), per gyro axis (gx roll, gy pitch, gz yaw)
mean error and correlation, all over controllable frames with controller
reports (`--all-frames` counts the others too; `--json` saves them). Keep each run's
predictions in `out/<run>/` next to a short `README.txt` (checkpoint, steps,
held-out frames, scores).

## Data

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
uv run agentzero-calibrate --all /home/cjr/DropboxRemote/SalmonRun/Dataset
```

Presses of B (jump, squid roll) give a second estimate where aiming says
little: the picture's vertical motion right after fresh presses, compared with
calm moments without a press, rises a fixed animation latency after the delay.
Both estimates, their combination and each session's source go to
`calibration.json` at the repository root. Every session gets a delay, in this
order: set by hand (`manual`, from the studio's Inkspector; the calibrator
never replaces it unless run with `--replace-manual`), its own estimate when
confident (`session`), else the pooled delay of sessions recorded with the same
setup (`setup`, with a wider interval). `load_session` applies it unless
`video_delay_ms` is given; the rule lives in the `gameplay-data` crate, shared
with the Inkspector. 2026-09-25_14-05-24 has no confident estimate of its own
(both of its estimates, 210 and 187 ms, are low confidence) and its setup's
284 ms is too long for it, so it is set by hand to 200 ms.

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
