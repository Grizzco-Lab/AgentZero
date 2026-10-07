# AgentZero

AgentZero learns to play Splatoon 3 Salmon Run from gameplay video. The first
step is an inverse dynamics model (IDM) in the style of OpenAI's
[VPT](https://arxiv.org/abs/2206.11795): a non-causal model that sees a window
of past and future frames and predicts the Pro Controller action at each
frame. Trained on a small set of recordings with controller input, it can then
label unlabeled gameplay videos.

This repository holds the data loader (sessions recorded with procon-rs,
aligned per frame), the video delay calibration and the IDM (v2): dataset
splits, training, prediction on sessions and on any video, and evaluation.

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

The IDM (`src/agentzero/idm/`, v2) sees 64 frames (about 2.1 s) at 640×360
and predicts the controller at every one of them: a ResNet-18 with ImageNet
weights per frame, whose first convolution is inflated to look at 5 frames at
once and also takes each frame's difference from the previous one; the
feature map averaged into a 3×5 grid and projected to one vector per frame;
added to it, the picture's shift since the previous frame in each cell of a
4×4 grid (phase correlation, no weights) through a small MLP, and optionally
the sound (log-mel); a 4-layer bidirectional transformer over the 64 frames;
and one head per group: 22 buttons (on/off), 4 stick axes (11 bins), 3
gyro axes (21 bins) and the camera turn, sideways and vertical (21 bins;
new in v2), with mu-law bins that are finer near rest. About 24M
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

# 3. Each session's camera turn fit (sessions.json, key "turn")
uv run python -m agentzero.idm.turn --all $D

# 4. Train (checkpoints, args.json and metrics.jsonl in runs/v2/)
uv run agentzero-train --out runs/v2 --steps 4000 --freeze 2 --dropout 0.2 \
    --token-dropout 0.1 --accumulate 2 [--audio]

# 5. Label a session's video; writes out/v2/2026-09-25_11-26-22.pred.jsonl
#    (out/<run>/<session>.pred.jsonl)
uv run agentzero-predict $D/2026-09-25_11-26-22 --checkpoint runs/v2/best.pt

#    ... or any video file, no session needed (frame 0 = the frame at 60 s)
uv run agentzero-predict --video game.mp4 --start-s 60 --end-s 120 \
    --checkpoint runs/v2/best.pt -o game.pred.jsonl

# 6. Score it against the truth on the validation frames
uv run agentzero-eval $D/2026-09-25_11-26-22 \
    out/v2/2026-09-25_11-26-22.pred.jsonl --splits splits.json --part val

# 7. View it: in the Inkspector, open the same session and segment and enter
#    the file's path (on the studio host) under Predictions. It labels every
#    frame, but only the validation block (the end of each segment) was
#    unseen in training; the rest shows how well the model fits.
```

**One command after new recordings.** `agentzero-refresh` runs steps 1 to
3 (and the calibration and the job/practice tags below) for the sessions
that are new since its last run, and with `--train` also steps 4 to 6:

```bash
uv run agentzero-refresh --dry-run        # what would be done, nothing written
uv run agentzero-refresh                  # calibrate, mask, tag and split the new sessions
uv run agentzero-refresh --train          # ... then train runs/v3, label every
                                          # session into out/v3/, write out/v3/eval.md
uv run agentzero-refresh --train --run v4 # another run (a run with a best.pt is not retrained)
```

It finds the sessions under the dataset (`--root`, default
`AGENTZERO_DATASET` or the Dataset folder), logs each segment's source size,
frame rate and length, and makes a local 360p proxy of every segment larger
than 360p (`.cache/proxy/<session>/<file>`, or `AGENTZERO_PROXY`; `--no-proxy`
skips it): the model always sees 640×360, larger recordings are scaled down
while decoding, but a 720p decode costs three to four times a 360p one, so
`load_session` decodes the proxy whenever it exists (`Segment.source` keeps
the recorded file) and nothing is ever written into the Dataset folder.
Then, for each session that lacks a current entry: it measures its video delay (`calibration.json`; delays set by
hand are kept), finds the frames the game ignores (`controllable.json`),
records its game settings and asks procon-rs's HUD reader
(`gameplay-vision hud scan`, built in `../procon-rs/target/release/`, or
`GAMEPLAY_VISION`) for the waves' countdown: a session with a wave is a job,
one without is tagged `"practice": true` (with `"practice_source": "hud"`;
a tag set by hand is kept and compared), then refits the camera turn map of
every game-settings group that gained a session (each session's aiming
samples are cached in `.cache/turn/`). Sessions that went through every step
get `"refreshed"` in `sessions.json`, which is what "new" means next time.
Then `splits.json`: while there are fewer than 8 job sessions, the `time`
split (old segments keep their ranges); from 8 on, whole sessions are held
out, about 20% of the job sessions (every fifth in start order; practice
sessions always train), and a session's part never changes once assigned.
The file gets a `version` that grows whenever the ranges change. `--train`
trains with v2's recipe for as many steps as the data asks (12 passes over
the training frames, at least 2000 steps, at most 12000, early stopping;
`--steps` overrides), labels every session with the new run and, where not
yet done, with the baseline (`--baseline v2`), and writes `out/<run>/eval.md`
and `eval.json`: validation scores per signal over controllable frames for
the constant prediction, the baseline and the run, and the run's per session.
GPU work is one job at a time: it refuses to start while the studio records
(a session without `stopped_at_unix_ms`) or another process holds 1 GiB or
more of the GPU, and runs with `nice` and 2 decoding workers. Every step is
idempotent and logged to the console and `refresh.log`; `--runs-dir` and
`--out-dir` move the checkpoints and predictions (for a test run).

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

**Practice sessions.** Four sessions (2026-09-25_11-52-07, 11-55-36,
13-47-35 and 14-05-24) were played in the lobby's practice area, not in a
job. They tie actions to the view, so the IDM trains on them (only the lobby
menus are masked), but they are not the game a world model or a policy
should learn. `sessions.json` at the repository root tags them
`"practice": true` (by hand for these four; `agentzero-refresh` tags new
sessions from the HUD's wave countdown); code for those models leaves them
out with `agentzero.data.session.practice_sessions()`. The same file holds
each session's game settings, the waves the HUD reader found and its camera
turn fit (below).

**Gyro roll.** Splatoon 3 ignores the controller's roll: the gyro only moves
the crosshair in 2D (pitch and yaw). Nothing on screen shows roll, so v2
leaves it out of the loss and the metrics; the head stays (old checkpoints
load unchanged) and predictions write the controller's rest reading for it
(0 plus the stored bias), which is what replaying needs. Checkpoints trained
with roll (v1) still decode it from their head.

**Camera turn: many mixes, one effect.** The camera turns sideways with gyro
yaw *and* the right stick's x (its y does nothing with motion controls on),
and up and down with pitch. The same sideways turn can come from any mix:
players twist the controller where they can and push the stick where the
wrist cannot twist further. The video shows the turn, not the mix, so a
prediction can split it differently from the truth and still be right about
what happened. On the training split, knowing each frame's exact sideways
turn still leaves 27% of yaw's entropy (0.75 of 2.80 nats) and 47% of the
stick x's (0.26 of 0.56) undecided; the stick is used in 13% of the frames
that turn, and supplies 28% of the sideways turn. v2 handles it in three
ways:

- **An effect target.** `python -m agentzero.idm.turn` fits
  `turn_x = a·yaw + b·(stick_x − 2100)` and `turn_y = c·pitch` (pixels per
  frame at 640×360, gyro without its rest bias) to the camera's measured
  motion: phase correlation in the four cells above the screen's centre,
  whose scenery moves with the camera (the character in the middle and the
  HUD in the corners do not), and a robust (Huber) fit over the aiming
  frames. One map per game settings: the sessions that share them (all six
  today: motion sensitivity 4.5, stick 5) share one fit, a = 7.68 px/°,
  b = −0.0105 px per raw unit, c = −4.93 px/° (90% bootstrap intervals
  [7.10, 8.20], [−0.0118, −0.0093], [−5.57, −4.33]), so a stick pushed all
  the way (about 1500 units) turns like 2 °/frame of yaw. A turn head per
  direction predicts it (21 mu-law bins over ±30 px, the gyro's bins
  stretched by 10).
- **A consistency loss.** The expected yaw, pitch and stick x of the
  predicted distributions, through the same fit, give the turn the
  predicted components imply; a smooth L1 against the true turn (per axis,
  in units of its spread: 7 and 2.5 px) rewards every mix with the right
  effect equally.
- **Lighter component weights.** Yaw and stick x weigh 0.5 within their
  groups (`COMPONENT_WEIGHT`), halving what an equivalent mix costs, while
  the turn head and the consistency loss carry sideways aiming at full
  weight. Pitch has no alternative and keeps weight 1.

The component heads stay: replay needs concrete gyro and stick values. They
are binned cross-entropy heads, so they already describe a distribution
rather than one value: where the video cannot tell yaw from stick, a head
can put probability on "some yaw" and on "some stick", instead of averaging
the two into a wrong middle. The consistency loss works on their expected
values, so it does not force either choice. `agentzero-eval` scores the
turn next to the components: `turn_corr_x`/`_y` for the turn head and
`turn_corr_x_components` for the turn the gyro and stick predictions imply.

How reliable the map is. Each session's own fit is kept in `sessions.json`
(`turn.own`, with 90% intervals from resampling aiming bursts). The fit
explains 28 to 59% of the sideways motion's variance and 11 to 64% of the
vertical: phase correlation also catches jumps, hits, cuts and the
character. The own fits agree on the stick's worth in yaw, `b/a` = −0.0011
to −0.0014 °/unit with overlapping intervals, which is what decides which
mixes count as the same turn; they disagree on the scale `a` (7.4 to 11
px/°, intervals apart), which the game settings fix, so that part is the
measurement's, and the shared map is the better estimate. The stick is not
quite linear: binned against the turn it causes (frames with little yaw),
deflections of 300 to 600 units turn about 30% less than the line and
1200 or more about 25% more (2.2 against 1.7 to 1.8 °/frame of yaw), with
no deadzone beyond 100 units and no acceleration while held (full
deflection gives 1.8 to 2.1 °/frame whether held for 1 or 20 frames). The
stick is pushed past 150 units in 10% of the frames, so a small monotonic
curve (a few knots) would sharpen the turn target there; v2 keeps the line.

**Gyro bias.** The Pro Controller reads about +0.05, −0.06 and +0.01 °/frame
when held still, outside the central gyro bin (±0.025). Each session's bias
(the median over frames turning less than 0.3 °/frame on every axis) is
removed before binning; predictions add back the training sessions' mean,
stored in the checkpoint, so they come out in raw units.

**Loss.** Over controllable frames with controller reports: binary cross-entropy per
button and cross-entropy over the bins per stick, gyro (pitch, yaw) and turn
axis, each group averaged over its buttons or axes (yaw and stick x at 0.5)
and weighted 4, 1, 0.5 and 0.5 (buttons, sticks, gyro, turn), plus the
consistency loss at 3 (`LOSS_WEIGHTS`), so that each group adds about 1 when
the model only knows how often each class occurs. Buttons are rare (ZL is held
in 32% of the training frames, A in 1.7%), so a button's pressed frames
weigh `not pressed / pressed` on the training split, capped at 10
(`--pos-weight-cap`, 0 turns it off). After the last step, each button
pressed in at least 20 validation frames gets the threshold with the best
F1 there (0.5 otherwise), saved in `best.pt` and `last.pt` and used by
`agentzero-predict`; scores with tuned thresholds on those same frames are
optimistic.

**Augmentation.** Each training clip gets one draw of each transform,
applied alike to all its frames so that the motion between them stays
intact (`agentzero.idm.augment`, on the GPU; `--no-augment` turns it off):
brightness, contrast and saturation ±20%; a crop of 85 to 100% of the
frame scaled back to 640×360 (the clip's turn fit grows with the zoom); and
with probability 0.5 a mirror image, with gyro yaw and roll negated and both
sticks' x mirrored around 2100 (walking and turning go the other way), so
the sideways turn flips too. Pitch, the sticks' y and the buttons stay.

**Regularisation.** `--freeze 2` keeps ResNet's layer1 and layer2 as
ImageNet trained them (the stem keeps learning, since it takes the frame
differences); `--dropout` in the transformer (0.1 by default, v2 0.2) and
`--token-dropout` on each frame's token before it (v2 0.1). Training stops
when the validation loss has not improved for `--patience` validations (4).

**Ablations** (1500 steps each, seed 0, batch 4; loss per counted
validation frame; scores from `agentzero-predict` over all 1615 controllable
validation frames):

| run | best step | train / val loss at 1500 | pitch r | yaw r | stick x r | turn x r (head / from gyro+stick) | turn y r (head / implied) |
|---|---|---|---|---|---|---|---|
| turn target, nothing else | 750 | 2.56 / 4.15 | 0.59 | 0.57 | 0.50 | 0.78 / 0.70 | 0.59 / 0.64 |
| + augmentation | 1500 | 4.04 / 3.98 | 0.53 | 0.54 | 0.53 | 0.77 / 0.70 | 0.54 / 0.59 |
| + freeze 2, dropout 0.2, token dropout 0.1 | 1500 | 3.71 / 3.78 | 0.68 | 0.57 | 0.66 | 0.81 / 0.77 | 0.66 / 0.70 |
| same, component weight 1 | 1500 | 4.06 / 4.15 | 0.62 | 0.56 | 0.67 | 0.81 / 0.75 | 0.64 / 0.67 |
| same, no turn head or consistency | 1500 | 2.45 / 2.59 | 0.51 | 0.53 | 0.65 | — / 0.72 | — / 0.57 |
| same, turn losses at 0.25 | 1500 | 2.82 / 2.97 | 0.59 | 0.54 | 0.57 | 0.78 / 0.71 | 0.61 / 0.65 |
| regularised, one map per settings (v2's recipe) | 1500 | 3.62 / 3.64 | 0.70 | 0.56 | 0.65 | 0.81 / 0.76 | 0.69 / 0.73 |

Without augmentation the validation loss is lowest at step 750, as in v1,
and the training loss runs away (2.56 against 4.15 at step 1500);
with it the two stay within 0.1 and the validation loss still falls at step
1500. Freezing and dropout add most of the gain in pitch and stick x.
The turn losses help the components they tie together: without them
pitch falls from 0.62 to 0.51, and yaw, stick x and the implied turn by
0.01 to 0.03 (buttons unchanged); at a quarter of the weight half of that
gain remains. Halving yaw and stick x within their groups changes nothing
measurable at this scale (differences within 0.06 either way). Loss values
are not comparable between rows with different loss terms.

**Training.** AdamW (the pretrained ResNet stages at 1e-4, the rest, stem
included, at 3e-4), warmup then cosine decay, bf16, 4 decoding workers
(`--workers`), seeded. Training and prediction yield to the desktop: they
start with `nice` +10 and idle IO priority (`ionice -c3`), which their
decoding workers inherit, and the workers end with the trainer however it
is stopped (Python 3.14's forkserver would otherwise keep them, with their
memory, after a kill). Each step's 4 clips run as two passes of 2 with
their gradients summed (`--accumulate 2`, the default). On the GPU the model
is compiled (`torch.compile`, `--no-compile` runs it eagerly; the first step
and the first validation take 30 to 40 s more), without gradient
checkpointing (`--checkpointing auto`: the compiled graph keeps few
activations anyway, so checkpointing would only cost time; the eager model
checkpoints unless the GPU has room), and cuDNN keeps the fastest
convolution algorithms it finds on the first step. Measured with v3's recipe
on the same windows (steps 60 to 400; RTX 4070 SUPER, 12 GB, the desktop
holding about 3 GiB):

| | s/step | GiB reserved (allocated) |
|---|---|---|
| v3: eager, checkpointing | 1.14 | 5.3 (3.9) |
| eager, no checkpointing | out of memory (8.2 allocated) | |
| compiled, no checkpointing | 0.77 | 6.1 (4.0) |
| compiled, 4 clips in one pass | 0.88 | 8.6 (7.4), out of memory at step 300 |
| compiled, cuDNN's fastest algorithms (v4's defaults) | 0.71 | 7.6 (4.3) |

The losses follow v3's (each 10-step average within 0.08 of v3's, 0.01 on
the mean; bit for bit when run eagerly with checkpointing), and the workers
keep up. v4's defaults take 38% less time per step than v3 and leave about
1.8 GiB of the GPU free beside the desktop; `--accumulate 4` (one clip per
pass) is nearly as fast in about 3.5 GiB. RAM (proportional set size):
the trainer keeps its decoding workers and as many again for validation;
with `--workers 4` that was 10.3 GB (5.6 in the main process, 4.2 in the
eight workers, 0.5 in inductor's pool of a compile process per core, which
it now does without), with 2 (`agentzero-refresh`'s recipe since v4) 6.2
GB (4.0 in the main process): no step waited for data, but each
validation takes about a minute. v4 (2026-09-28: these defaults, v3's
split and recipe, 13-27-42's delay set by hand to 120 ms) trained 7555
steps in 2 h 6 min and scores as v3 within noise over the 35,455 counted
validation frames (`out/v4/eval.md`): pitch r 0.71 (v3 0.69), yaw 0.74
(0.74), turn r x/y 0.84/0.71 (0.84/0.69), gyro MAE 0.234 (0.236), button
F1 0.41 (0.42), onset F1 0.25 (0.27; Y's onsets 0.13 against 0.26, the
rest within 0.04). Every `--val-every` steps it
logs the validation loss (per counted frame; v1 averaged it over windows, empty ones
included, which made it look about half as large) and headline metrics
and saves `last.pt` (and `best.pt` on a new best); `--resume
runs/v2/last.pt` continues. With 14 minutes of data v1 overfit after
about 750 steps (training loss 0.76 at step 3000 while the validation loss
rose from 1.60 to 2.51), and `best.pt` (step 750) scored better than step
3000 on most metrics. v2, with augmentation, the frozen stages and
dropout, was best at step 2000 (validation loss 3.72, training loss 3.26;
by step 3000 3.91 against 2.75) and stopped at step 3000. Over the 1615
controllable validation frames, against v1 and a constant (no buttons,
sticks at rest, gyro at its bias): pitch r 0.70 (v1 0.48), yaw r 0.56
(0.54), right stick x r 0.70 (0.50), sideways turn r 0.81 from the turn head
and 0.75 from the gyro and stick (v1 0.61), vertical 0.69, gyro MAE 0.207
°/frame (v1 0.220, constant 0.260), frame F1 ZR 0.83, ZL 0.92, B 0.57, A
0.61, R 0.22 (v1 0.85, 0.90, 0.55, 0.66, 0.18), onset F1 0.44 (0.37);
`out/v2/README.txt` has the table per session. The validation frames are few
(1615 controllable ones) and both the checkpoint and the button thresholds
are chosen on them, so their scores are optimistic; compare checkpoints with
`agentzero-eval` rather than the loss alone. `--audio` only helps with
sessions recorded with sound; the others get a learned "no sound" input.

**Prediction and evaluation.** Windows slide by half a window; each frame's
probabilities are averaged over the windows covering it, weighted by how
central it sits in each. Each frame is decoded once, in order, on a thread
ahead of the model, and its token (the frame encoder's vector plus the cell
motion) is computed once and shared by the windows that hold it: only the 3
positions at a window's start and the 2 at its end see past its edge, and
those are encoded from the window's own frames, so every window's outputs
are what it gives alone (`--no-reuse` runs each window alone, as before;
bit for bit on the CPU, within bf16 rounding on the GPU: on the session
below 4 of 12,023 frames differ in a button, 29 in a stick bin, the gyro
by at most 0.017°/frame). On a 6.7-minute job session (2026-09-27_14-54-32,
v4, RTX 4070 SUPER) prediction takes 42 s end to end instead of 111 s:
9.5× real time instead of 3.6× (82 s with every window alone but FFmpeg's
threads). The output is in the labels format plus
`button_probs` and, from v2 on, `camera_turn` (`[x, y]`, pixels per frame
at 640×360). `--video FILE` labels any video file without a session,
controller log, calibration or mask: frames are sampled at 30 fps from
`--start-s` to `--end-s` (the whole file by default; a 60 fps video gives
every other frame), frame 0 of the output is the frame at `--start-s`, and
larger videos are scaled down to 640×360 (smaller ones are refused).
`progress <done>/<total>` lines (frames) go to stderr for a UI to follow. `agentzero-eval` prints per button precision/recall/F1 over
frames and over press onsets within `--tolerance` frames, per stick axis bin
accuracy, mean error and correlation (the right stick rests most of the
time, so its bin accuracy is high even for a model that always predicts
rest; the correlation is not), per gyro axis (gy pitch, gz yaw) mean error
and correlation, and the camera turn's mean error and correlation (from the
turn head, and implied by the gyro and stick predictions), all over controllable frames with controller
reports (`--all-frames` counts the others too; `--json` saves them). Keep each run's
predictions in `out/<run>/` next to a short `README.txt` (checkpoint, steps,
held-out frames, scores).

**Effect-aware scores.** `agentzero-eval --effect` (and the eval table of
`agentzero-refresh`) also scores what the game shows rather than every
frame of the controller: frames within ±2 frames of the other side's
presses count as right; onsets within ±4; presses of a button closer than
its `MERGE_GAPS` (tuned on the training split: 3 or 4 frames for B, Y, A,
R, ZR and down) count as one on both sides, a burst lasting at most 0.5 s,
and a merged press is found when a predicted one starts within ±2 frames
of one of its presses (B mashed in the air jumps once); ZR and ZL by
interval IoU of their holds; and the camera turn gyro and stick make
together, summed over 0.25, 0.5 and 1 s, leaving out the frames where Y
resets the camera (it ignores gyro and stick then). The tolerance hides
lag: the player's own actions 4 frames late score far above any policy on
onsets ±4, holds and turns over 1 s, so policies are read next to
`repeat_last`. `agentzero-train --button-sigma 1 --burst-gaps
--turn-window 15 --camera-reset-frames 5` trains towards these scores
(each off by default).
[`doc/idm-whiteboard.html`](doc/idm-whiteboard.html) section 8 checks the
turn against the picture's measured shift and re-scores v2 to v4 and the
policies.

## Playing

`agentzero-play` runs a policy one frame at a time and prints, records
(`--record`) or sends what it would do for the frame 4 frames ahead: on a
video file (`--video`, `--realtime` paces it as if live), the studio's
capture (`--shared-frames`, as the studio's Predictor runs it in its online
mode), any ffmpeg input (`--capture`) or the studio's preview (`--preview`).
Sending needs `--send HOST:7332 --yes-control-the-switch`;
`src/agentzero/policy/play.py` has the rest.

```bash
D=/home/cjr/DropboxRemote/SalmonRun/Dataset
uv run agentzero-play --checkpoint runs/policy/f12-yes/best.pt --dry-run \
    --video $D/2026-09-27_14-04-14/video-01.mkv --truth $D/2026-09-27_14-04-14
```

**Buttons are held states, drawn.** The policy gives each button's
probability `p` at every frame. A released button is pressed at a frame
with a probability whose odds follow `p`'s odds against the checkpoint's
press threshold `t`, and a held one (2 frames or more) is let go with odds
that follow the inverse (`ButtonSampler` in `src/agentzero/policy/actions.py`):

```
odds(press now)  = press   × (odds(p) / odds(t)) ^ (1 / T)
odds(let go now) = release × (odds(t) / odds(p)) ^ (1 / T)
```

A probability just under its threshold presses within a second or so, a
low one seldom, neither never, and a press lasts as long as the draws keep
it: no hard threshold, and no flicker of one-frame presses. f12-yes's ZR
(threshold 0.55) held at 0.2 to 0.3, where the policy sits between
bursts, starts a shot every 3.5 to 2 s on average, at 0.1 every 8 s; the
latch never. `press` and
`release` (`SAMPLE_ODDS`, per button) make the policy press as often and
hold as long as you do: calibrated at `T = 1` on your three held-out jobs,
open loop with the true context, for each of 16 checkpoints with its own
thresholds, then the median (the checkpoints lie within ×1.1 to ×1.3 of
it). The press odds came out where your own presses put them: fitted
directly to when you start a press given f12-yes's probabilities, they
are 0.079 for A, 0.045 for ZR, 0.041 for ZL, 0.031 for B, 0.016 for R
and 0.056 for Y at the threshold, rising with `p`'s odds to the power
0.45 (R) to 1.2 (Y).
Buttons you press fewer than 10 times in those jobs (X, L, plus, the d-pad
but down, the special, ...) are seldom pressed even at their threshold.
`--button-temperature` below 1 is steadier, towards the latch at 0; above 1
presses more where the probabilities are low. `--seed` repeats the draws;
`--buttons latch` decodes through the checkpoint's latch instead (pressed
above the threshold, released below it).

Latch against draws on your held-out jobs, open loop with the true
context (the mean of f12-yes, advbs and their second seeds; 16 draws):

| Button | Presses a minute: you, latch, drawn | Mean hold (frames) | Presses of 1–2 frames | Onset F1 ±4: latch, drawn |
|---|---|---|---|---|
| ZR | 31.3, 40.5, 31.6 | 18.4, 16.6, 17.8 | 9%, 36%, 11% | 0.21, 0.19 |
| ZL | 23.8, 34.6, 24.0 | 28.6, 21.2, 29.2 | 1%, 33%, 9% | 0.30, 0.15 |
| B | 19.4, 43.3, 19.3 | 10.0, 5.5, 9.9 | 2%, 44%, 12% | 0.30, 0.16 |
| A | 9.4, 9.2, 9.4 | 4.2, 5.2, 4.3 | 8%, 34%, 39% | 0.58, 0.48 |
| R | 9.5, 22.8, 9.4 | 12.1, 6.5, 12.1 | 3%, 43%, 14% | 0.18, 0.10 |
| Y | 6.7, 2.5, 6.6 | 3.3, 23.0, 3.3 | 12%, 41%, 53% | 0.19, 0.50 |

The latch flickers (a third of its presses last 1 or 2 frames, ZL, B and R
come 1.5 to 2.4 times as often as yours) and holds Y, which resets the
camera, for 23 frames instead of 3; its onsets score better where it
presses more often. A draw starts a press some frames after the
probability rises, where the latch starts it at once; at your press rate
(thresholds raised) the latch's onset F1 falls to 0.06 for ZL, 0.23 for B,
0.13 for R and 0.20 for ZR (f12-yes), ZR then held 11% of the frames
instead of your 33%. Neither starts a shot before it shows on screen
much beyond chance: in the 8 frames before an isolated shot (none in the
second before) shows, drawn presses start at 15% of them against 7% at
frames with the same past and no shot coming (the latch 28% against 8%),
while egg throws, which the policy foresees, start there at 45% (the latch
52%). On Azu's held-out stream (IDM labels) the draws press ZR as often as
he does (31.1 against 30.9 a minute) but ZL, B and R at your rhythm, not
his (his labelled B and R presses last 5 frames, yours 10 to 12).
Replayed on the probabilities of the bot's live runs of 29 and 30
September (what each would have sent), the draws press A 1.6 and ZR 11.7
times a minute where the latch pressed 0.3 and 9.9, and ZR 3.5 to 17 times
a minute in the three runs where the latch pressed nothing at all.
`--button-temperature 0.5` times the presses the policy foresees as well
as the latch (A 0.57, Y 0.58) but starts fewer where the probabilities are
low (ZR 7.5 a minute on the live runs).

**The left stick's pushes are drawn too.** Each stick axis is its own
categorical over bins, and taking each axis's most likely bin rests the
stick wherever the policy spreads a push over directions: each axis's rest
bin is then its most likely one although rest as a whole is not. Your
controller rests the left stick in lx's centre bin and ly's next one
(about 2070, 1885), so the push mass is one less the product of those two
bins' probabilities. Pushed or not is a held state driven by the push mass,
as a press is by its button's probability (`StickSampler` in
`src/agentzero/policy/actions.py`, the same odds rule as the buttons, with
`press` 0.022 and `release` 0.34 at a push mass of one half, at least 4
frames a push); a push's direction is drawn among 16 sectors when it starts
and kept while the policy backs it (the mass's mean within 60 degrees of
it, drawn again sooner the more another direction holds), its length
likewise; then the moving average. The odds are calibrated as the buttons'
were, on your three held-out jobs, open loop with the true context, the
median of four checkpoints (advbs, f12-yes and their second seeds):

| | You | Most likely bins | Drawn |
|---|---|---|---|
| Frames pushed | 85% | 77–78% | 84–86% |
| Pushes a minute | 21 | 47–51 | 23 |
| Mean push (frames) | 72 | 27–29 | 64–67 |
| Pushes of 1–2 frames | 1% | 31–33% | 1% |
| Reversals a second | 0.07 | 0.13–0.20 | 0.06–0.08 |
| Pushed frames agreeing with yours | | 82–83% | 85–86% |
| Direction, cosine to yours while both push | | 0.67–0.68 | 0.60–0.61 |
| Push starts / stops, F1 within 4 frames | | 0.22–0.24 / 0.25–0.28 | 0.17–0.19 / 0.16–0.17 |

Holding a direction costs some agreement with yours, and the draws time
starts and stops less well than the argmax, which starts twice as many.
On the bot's live run of 30 September 20:51, which never walked (advbs,
replayed offline on the frames it saw), the argmax pushed 0.6% of the
frames; the push mass passed one half at 15% of them, and both axes rested
at 96% of those, but mostly the policy expected rest itself (a mean push
mass of 0.29, against 0.89 on your held-out jobs): the draws would have
pushed 7% of the frames (4 to 10%), in pushes of about 7 frames. Your own
starts and stops follow the push mass's odds only to the power 0.3; at
`--stick-temperature 3` (odds calibrated there as well) the draws follow it
as loosely, push as often and as long on your jobs but time it worse
(starts F1 0.13), and push 31% of that run. `--stick mode` takes each
frame's most likely bins as before. A policy trained with
`agentzero-policy-tokens --stick-joint` has one head for the left stick
instead of one per axis: rest, or a partial or full push in one of 16
directions (33 classes, `stick_class` in `src/agentzero/idm/actions.py`);
the draws read its rest class's probability as the push mass, `--stick
mode` its most likely class.

## Salmon Run detector

`src/agentzero/detect/` trains an object detector on the frames labeled in
the studio's Inkspector (`Annotations/<session>/<segment
stem>.objects.jsonl`, boxes as fractions of the frame, classes from
`classes.json`; only frames a person labeled count, and only their boxes:
prelabels still marked `by: model` are neither truth nor background until
accepted, so training paints them over in gray and the evaluation ignores
a detection that matches one). The model is D-FINE-S
(`ustc-community/dfine-small-obj2coco`, Apache-2.0, 10M parameters) from
transformers, pretrained on Objects365 and COCO, with a new head for our
classes, trained with D-FINE's own loss (`loss.py`): transformers' wiring
of it matches the last decoder layer's ground truth to the denoising
queries and shifts the auxiliary layers by one, so the queries inference
reads were trained as background (scores under 0.1, mAP50 0.02 on a
session never seen). Training augments with mosaic, colour, zoom-out, IoU
crops and flips at 640 px in float32, keeps an EMA of the weights and
saves the epoch with the best mAP50 on held-out frames: whole sessions
once two are labeled (the smallest, never the largest), else the last
fifth of each segment's labeled frames; `--all` holds nothing out, for the
model to serve once held-out runs have chosen the recipe. The labeled
frames are cached as PNG under `~/.cache/agentzero/detect`, decoded once by
seeking the recording (frame `n` at `n / fps`, as the Inkspector shows it).

```bash
uv run agentzero-detect status                       # frames and boxes per class, the split
nice -n 10 uv run agentzero-detect train --out runs/detect-cv [--epochs 60]   # held-out sessions
nice -n 10 uv run agentzero-detect train --all --epochs N --out runs/detect   # the served model
uv run agentzero-detect eval --checkpoint runs/detect/best   # AP50 / AP per class
uv run agentzero-detect predict $D/2026-09-25_13-06-16/video-01.mkv --start 0 --count 300 --step 10
uv run agentzero-detect-serve --port 7341 --checkpoint runs/detect/best
```

`predict` writes prelabels (`by: model` with a score) to
`out/detect/<session>/<stem>.objects.jsonl`, merged by the studio's rule
(frames a person labeled are never touched), so `--out` may point at the
annotations file itself. `agentzero-detect-serve` is the detector as a local
HTTP service for the studio's Vision app, like `agentzero-track-serve` for
Follow: `GET /health`, `POST /detect` (`{"video", "start", "count", "step",
"min_score"}`, JSON lines per frame) and `POST /detect/image` (one JPEG or
PNG). Training and evaluation run at `nice` 10 and refuse to start while a
session is being recorded.

**Where it stands (2026-10-01).** The labels are 482 frames with 2,346
people's boxes, but 437 of the frames are 15 seconds of one Smokeyard job
recorded at 720p (2026-09-27_15-20-03), 44 come from one Spawning Grounds
job at 360p (2026-09-25_13-06-16, 38 of them still carrying 125 of
Follow's boxes nobody reviewed, and other objects there have no box at
all) and one from a third. Held out by session (the corrected loss, 60
epochs, AP50 at the last epoch; boxes of the class trained on / held out):

| class | trained on 15-20-03, scored on the 360p sessions (45 frames) | trained on the 360p sessions, scored on 15-20-03 (437 frames) |
| --- | --- | --- |
| golden_egg | 0.25 (561 / 7) | 0.03 (7 / 561) |
| player | 0.12 (556 / 13) | 0.12 (13 / 556) |
| chum | 0.03 (337 / 30) | 0.01 (30 / 337) |
| cohock | 0.01 (403 / 7) | 0.04 (7 / 403) |
| snatcher | 0.56 (106 / 2) | 0.00 (2 / 106) |
| goldie | | 0.00 (0 / 266) |
| smallfry, stinger, slammin_lid | 0 (none trained) | |
| mAP50 | 0.097 (transformers' loss: 0.023) | 0.034 |

Most errors are Salmonids called `player` and objects with no box. 120
epochs, frames read at a lower resolution (`--degrade 0.3`) and a frozen
backbone (`--backbone-lr 0`) move these within the noise of 2 to 30
held-out boxes a class: the labels, one clip of one stage, are the limit.
Boxes on more sessions and stages would lift it, with every object of a
labeled frame boxed (what has no box is learned as background) and
Follow's boxes accepted or deleted. `runs/detect/best` is trained on all
482 frames for 60 epochs. On the 4070 SUPER (while a SAM 2 pass kept it
busy) the network takes 33 ms a frame at batch 1 and 12 ms at batch 8,
and the service decodes and detects 57 frames a second of a 720p
recording.

**Pseudo-boxes and ignore regions (AgentOne's gate 1).**
`agentzero.detect.pseudo` turns the masks named on the naming sheets into
weak labels: round 5b's groups, at similarity 0.74 or more to their
sub-group's centre (rounds 1 to 3 label parts: a Cohock's hat, a basket's
base), on the pass frames that hold one, decoded once at 720p into
`runs/agentone/perception/data` (`pseudo.jsonl` and `frames/`) and held out
by session and by video as the policies are. Every other thing on those
frames is an ignore region: training does not push a prediction covering
one towards background (`loss.PartialLoss`) and the evaluation does not
count it. `train --pseudo DIR` adds them; the held-out numbers come per set
(`user`: your boxes, `sessions` and `videos`: pseudo-boxes) with the recall
at precision 0.8 beside AP. `agentzero.detect.check` builds the check page:
30 held-out frames (your sessions, Azu's held-out videos and his test video)
with the detector's boxes, a "wrong" tick per box and a "missed" tick per
frame, kept in the browser, and Save writes `perception-check.json`.
`agentzero.detect.weakpoints` gathers candidates for each boss's weak point
(a class of its own, boxed only while it shows) from two cheap sources: the
masks on and just above the bosses' pseudo-boxes, clustered into a naming
sheet of at most 30 cards (`object-names-6w.json`), and where your
crosshair sat on a boss while you fired just before it went (the detector's
tracks on your sessions' store frames, your true ZR and R), its median per
boss proposing a box checked on a yes/no sheet (`weak-aim-check.json`).
`agentzero.detect.dense` samples the weak points where they show, the
second before a kill (your sessions' kills with your true ZR and R, Azu's
with the IDM's, at the store's 10 Hz): SAM 2 prompted on each boss and at
the reticle (found on each frame: it moves with the aim), the masks that lie
in that second more than seconds before, clustered into a naming sheet of
at most 30 cards (`object-names-7d.json`). `agentzero.detect.selfcheck`
groups the detector's own boxes of the lesser Salmonids, eggs, Goldies and
players on training sessions and jobs for a yes/no sheet (`selfcheck.json`).
Gate 1 is scored on boxes people made or checked only
(`agentzero.detect.gate`): your boxes and the check pages' verdicts
(`agentzero.detect.verified`; `check --need` picks the frames for the
classes that cannot be measured yet, and a click on a thing with no box
becomes a box through SAM 2). Ignore regions spare only the classes their
thing may be. The gate, the labels' check by eye and the numbers:
`src/agentone/perception.md`.

```bash
uv run python -m agentzero.detect.pseudo manifest && uv run python -m agentzero.detect.pseudo decode
uv run agentzero-detect train --pseudo runs/agentone/perception/data \
    --val-sessions 2026-09-25_13-06-16 2026-09-25_11-26-22 --out runs/agentone/perception/det-a
uv run python -m agentzero.detect.check --checkpoint runs/agentone/perception/det-a/last --out check.html
uv run python -m agentzero.detect.weakpoints near                 # runs/agentone/perception/weak/sheet-6w.html
uv run python -m agentzero.detect.weakpoints detect --checkpoint runs/agentone/perception/det-a/last
uv run python -m agentzero.detect.weakpoints aim                  # weak-aim.html, aim-kills.json
uv run python -m agentzero.detect.weakpoints detect --checkpoint runs/agentone/perception/det-a/last --azu --every 6 --step 2
uv run python -m agentzero.detect.dense                           # dense/sheet-7d.html
uv run python -m agentzero.detect.selfcheck                       # selfcheck/selfcheck.html
uv run python -m agentzero.detect.verified --check ~/Downloads/perception-check.json
uv run python -m agentzero.detect.gate --checkpoint runs/agentone/perception/det-b/last --json gate.json
uv run python -m agentzero.detect.check --checkpoint runs/agentone/perception/det-b/last --need gate.json \
    --detections runs/agentone/perception/weak/aim-detections*.jsonl --out check-2.html
```

## Top-player video corpus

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

The corpus lives in `/home/cjr/DropboxRemote/SalmonRun/TopPlayers`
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

Every step is resumable and stops cleanly: `check`, `download` and
`run` write their process id into `check.lock` / `download.lock` in the
staging folder, `kill <pid>` stops them (a partial download continues next
time) and running the command again carries on.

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

`ClipDataset` yields frames `[T, 3, H, W]` (uint8) with the same frames'
actions. Frames default to 360p (640×360), small enough to train on yet
large enough for Splatoon's small, distant targets; `height` and `width`
choose another size (the overlay has `--height` and `--width`). 360p
recordings are decoded as is and larger ones scaled down while decoding;
asking for more pixels than a recording has is an error, never an upscale.
`ClipDataset(..., with_audio=True)` adds each clip's sound, and
`agentzero.data.dataset.load_audio` decodes a segment's sound track.

## State encoder

`src/agentzero/state/` learns Salmon Run's game state from signals the game
itself shows, with no human labels: the policy (a causal transformer on
the IDM's frozen tokens with a pooled SigLIP 2 scene vector) copies what is
on screen and never starts a shot with purpose, and no frozen encoder read
a shot's start above AUC 0.71 on the player's held-out jobs
(`doc/agentzero-whiteboard.html`, section 11). The encoder is DINOv2
ViT-S/14 (`facebook/dinov2-small`, 22M, fully fine-tuned) on 448 x 252
frames (18 x 32 patches), pooled to one state vector and 4 x 4 cells per
frame, and a 4-layer causal transformer (7M) over 16 frames at 10 Hz
(1.6 s); its heads predict, from each frame's state, what the HUD shows
(the timer, the eggs over the quota, the players standing, the wave), the
recorder's own state (carrying a golden egg, at the basket with the
deliver prompt, down) and what happens next (an egg picked up within 2 s,
the team's count rising within 5 s, the recorder down within 3 s), and
from each patch token the ink ownership map (the team's ink and Salmonid
ink). `agentzero.state.signals` reads the signals from 720p frames:

- the HUD's numbers by procon-rs's reader and the crew's icons as
  `agentzero.corpus.eggs` reads them (the egg counter cleaned per wave);
- the golden egg badge under an icon (a yellow mark while that player
  carries an egg; it pops in about 0.25 s after the pickup and goes out at
  the throw); the icons are not in a fixed order, so the recorder's own is
  the one whose badge goes out at the player's throws (the controller's A
  presses, or the IDM's labels for a corpus job);
- the deliver prompt (the A button of the "deliver" pill at the bottom of
  the screen, a template in `prompt.json`, the same in every language; it
  shows only at the basket: half of the player's eggs are thrown from a
  distance without it);
- the team's ink hue from the standing icons' background (red, pink,
  purple and yellow teams so far) and, per 14 x 14 patch, the share of the
  team's ink and of Salmonid ink (teal, hue 140 to 200 degrees; the
  player's recordings at 155, Azu's streams at 185); water and fog of a
  teal hue pass where they are saturated enough, which is rare.

The ink tank's level comes from the experiment agent's reader
(`runs/scores/ink/<session>.jsonl`, the player's sessions only): a
regression head weighted 1 at a frame the squid-form gauge was read on
and 0.3 where its input-only counter estimated it, scored on the gauge
frames. Objectness maps (`agentzero.state.objectness`, SAM 2.1 tiny
prompted with a grid of points every fifth store frame; of each prompt's
masks the best-scored one when it scores 0.85, covers 0.1 to 6% of the
frame and touches no edge: the eggs, the basket, the players and the
Salmonids, not the ground) are a dense head on the frames that have one.
Being hit has no clean cue (the screen's edges darken only at the death
view itself), so there is no "hit within 2 s" target yet.

```bash
# The store: your 29 job segments and a 20 h subset of Azu's jobs, 448x252 at 10 Hz
# (H.264 CRF 20, a keyframe every 16 frames, 14 KB a frame; runs/state-store)
uv run agentzero-state-store --sessions --jobs runs/night-scripts/cells-encode-subset.txt --ink --index
uv run agentzero-state-train --out runs/state/v1 --steps 10000 --batch 8   # the encoder
uv run python -m agentzero.state.probe --targets --out runs/state/probe --splits runs/night-scripts/splits-v2.json
uv run python -m agentzero.state.probe --features runs/state/v1/best.pt --name v1 --control --out runs/state/probe
uv run python -m agentzero.state.probe --score --out runs/state/probe       # the gate
uv run python -m agentzero.state.live --checkpoint runs/state/v1/best.pt    # ms a frame live
uv run python -m agentzero.state.objectness                                 # SAM 2 objectness maps (runs/state-objects), for --objects
```

Every video is read once, sequentially (the corpus lives on a Dropbox
mount that caches what it reads); each entry of the store is one
`frames.mp4`, the signals (`signals.npz`), the ink maps (`ink.npz`, a
second pass over the stored frames once the team's hue is known) and
`meta.json`, and `index.json` lists them with each one's own icon. Store
frame `k` is frame `3 k` of the IDM's caches. Training holds out the
`val` sessions of `splits.json` whole and every 13th corpus video
(`val_azu`); `metrics.jsonl`, `args.json`, `last.pt` and `best.pt` are
what the Pipeline reads for any run. The gate (`probe.py`) repeats the
night agent's onset probe: every third counted frame of the player's job
sessions, ridge probes fitted on the six longest training jobs and scored
on the held-out ones, for a shot's start within 0.5 s (the policy's own
state: 0.71), a throw's start, the next turn, a shot's stop and a swim's
start (the refill), on the encoder's state, its cells and its frame token,
against the pretrained backbone before training.

### v2: what is on screen, by kind, and the game's sound

What decides shooting and moving is the scene: which Salmonids and
threats are where, where the teammates are, and what the player hears
coming. Two label-free pieces add that, and the player only names
groups instead of drawing boxes:

- **Things on screen** (`agentzero.state.discover`): SAM 2.1 tiny
  prompted with a grid of points on 40 frames of every store entry; each
  mask that SAM 2 is sure of, holds when its threshold moves, covers
  0.03 to 12% of the frame, touches no edge and is not the HUD gets a
  DINOv2 embedding (the square crop around it at 224 x 224: the class
  token and the patch tokens under the mask); spherical k-means groups
  them into 64 clusters, and the naming sheet (`sheet.html`: example
  crops with the mask outlined, frames with the box, where on screen,
  a name field, alike clusters side by side) saves the names as
  `object-names.json` (the same name merges clusters, "junk" drops one). The
  store-wide pass (`--pass`: 1 Hz in the player's sessions, 0.25 to
  0.5 Hz in the corpus) keeps every mask with its cluster and its
  embedding in the clusters' PCA space, so that names or a new
  clustering need no GPU; `agentzero.state.classes` turns them into the
  class targets: per patch the group covering it (`class_map`), per
  frame which groups are on screen (`present`) and the one nearest the
  crosshair, its offset and size (`nearest`).
- **The game's sound** (`agentzero.state.audio`): each session's sound
  (Opus, the game's alone) as a log-mel spectrogram, 64 bands at 100
  columns a second, both channels (`audio.npz` beside the frames); a
  store frame hears the 0.1 s up to it. `agentzero.state.sounds` finds
  the onsets (spectral flux peaks, about four a second), groups them by
  what each adds over the sound before it, and lines every group up with
  what happens around it: the player's presses, deaths, a crew member
  going down, pickups, deliveries, the waves, and with the class
  targets each group of things appearing on screen (`see:<group>`); the
  sound sheet (`sounds.html`: clips, the mean shape, when each event
  comes with it, what each sound warns of) takes names the same way
  (`sound-names.json`).

The v2 model hears and sees by kind: each frame gets one more token, its
0.1 s of sound through a small MLP (a learned "no sound" token where
there is none: Azu's streams, early sessions, and a quarter of the
training windows so that it works without), and three more heads: the
class map from the patch tokens, `present` and `nearest` from the state;
one more predictive head, `crew_down_3s` (the HUD's players standing fall
within 3 s). The probe's `--mute` scores a hearing model without its
sound. `--distill W` keeps the frame encoder's tokens near a frozen copy
of the pretrained backbone (v1 forgot what the frozen features knew of
the next turn), and the weapon in hand (`agentzero.state.weapons`: per
wave from Grizzco's banner, every store entry, `weapons-store.json`)
is a head and, with `--weapon-input`, an input (hidden in half the
training windows).

**The gate reads each target within each weapon class.** When a shot
starts depends on the weapon (3% of the roller's examples start a shot
within 0.5 s, 25% of the shooter's), and one ridge over every weapon
ranks frames badly across them, which the pooled AUC mixes in; the
probe's `per_weapon` scores each class (Charger, Roller, Brella, Shooter
in the held-out jobs; the weapon per wave from `weapons-store.json`) and
the gate reads their mean (pooled is a footnote). The policy's state is
scored on the same examples. `--targets --azu` makes the same targets on
Azu's held-out videos from the IDM's labels of his actions (fitted on 12
jobs of the training videos, scored on 30 of the held-out ones,
`runs/state/probe-azu`). On the player's held-out jobs, a shot's start:
v1's cells 0.679, v2d's frame token 0.672 and state 0.667, v5's cells
0.658, the policy's state 0.672 (pooled 0.710), the frozen DINOv2 0.588;
a throw's start v2d 0.949 against the policy's 0.929; the next turn
stays the policy's (0.76 against at most 0.63), which sees its own
presses. Training with the frozen backbone's tokens kept near (v2d:
`--distill 1.0`) held the most; the sound (v2), the weapon as an input
and Azu's mixed sound (v3: a shot's start 0.638, the Shooter's waves
below chance) and the names (v5) added nothing to the gate. The sound
was dropped (the player: its groups are a jumble).

**Labels checked by eye.** The banner reader (`agentzero.state.weapons`)
read 2 of the player's 76 waves wrong and about a tenth of Azu's: frames
without the banner (the extra wave shows none), Grizzco's rare weapons
and the "?" of a random one at 0.60 to 0.70, a flat patch divided by
almost nothing; it now reads only frames that show the banner's dark box,
needs 0.745 and a lead of 0.03 over the second, and floors a flat patch
(588 of 702 waves read).

**Naming the things on screen, in rounds.** The strict pass keeps few
Salmonids: on the 678 frames the player labelled in the Inkspector, SAM 2
scored under 0.8 half to two thirds of the Chums, Cohocks and Goldies,
the 12 x 21 grid missed a third of the Snatchers, the edge rule a third
of the Stingers and Steelheads, and the few kept went to whatever
cluster they resembled (`runs/state/discover/audit.json`). Round 2
(`round_two`, `object-names-2.json`) split again the clusters round 1
named as things, prefilled with their names; the relaxed pass
(`--pass --relaxed`: score from 0.5, stability 0.7, edges kept, a 15 x 27
grid) and round 3 (`round_three`, `object-names-3.json`) cluster its
masks afresh, carry a name where a centre lies within 0.85 of a named one
(a round 2 group lies a median 0.92 from its parent; different names
rarely pass 0.7) and show only the new or unsure groups with the nearest
names as suggestions. `classes --names2` takes round 2's names over round
1's; `classes --relaxed DIR --names3` names the relaxed pass's masks by
round 3. The seeded search (`agentzero.state.seeds`) ranks the relaxed
masks by their likeness to the player's Inkspector boxes of each kind,
for a yes/no sheet.

```bash
uv run python -m agentzero.state.discover --masks                     # 40 frames an entry (GPU)
uv run python -m agentzero.state.discover --cluster 64 --sheet        # clusters and the naming sheet
uv run python -m agentzero.state.discover --pass [--sessions-only] [--max-minutes N]   # every entry (GPU)
uv run python -m agentzero.state.classes [--names object-names.json]            # class targets
uv run python -m agentzero.state.audio --sessions-only                # the sessions' sound
uv run python -m agentzero.state.sounds [--classes runs/state-masks]  # sound groups, what they warn of, the sheet
uv run agentzero-state-train --out runs/state/v2 --audio --classes runs/state-masks --objects runs/state-objects
uv run python -m agentzero.state.probe --features runs/state/v2/best.pt --name v2 --mute --out runs/state/probe
uv run python -m agentzero.state.weapons                              # the weapon per wave (banner)
uv run python -m agentzero.state.probe --targets --azu --out runs/state/probe-azu   # the gate on Azu's held-out videos
uv run python -m agentzero.state.discover --pass --relaxed --masks-out runs/state-masks-relaxed   # the relaxed pass (GPU)
uv run python -m agentzero.state.classes --relaxed runs/state-masks-relaxed --names3 object-names-3.json
uv run agentzero-state-train --out runs/state/v3 --audio --classes runs/state-masks --weapons runs/scores/weapons-store.json --weapon-input --distill 1.0
```

## Event policy

The frame policies above predict each frame's action, which a persistent
action makes easy: carrying on what the frames show scores well. Live they
continue a shot but never start one, and in a scene they do not know they
keep still (a mean push mass of 0.29 on the bot's run of 30 September
20:51, against 0.89 on your held-out jobs). The event policy
(`src/agentzero/policy/events.py`) learns the changes instead: ZR and the
left stick's movement are **held states**, and for each the policy
predicts the **hazard** that it starts while it rests and that it stops
while it is held, given the state the agent itself is in (live, what it
sent), so carrying on earns nothing.

- **States.** ZR is your own button, or for Azu's corpus the IDM's
  probability through a latch at 0.7 / 0.3: the IDM's plain threshold
  flickers (43% of its labelled presses last 1 or 2 frames, 16% of
  yours). Moving means the left stick is 300 raw or more from its rest,
  with rests of 3 frames or fewer (the stick swung through its middle)
  merged into the push around them and pushes of 2 frames or fewer
  dropped. That takes Azu's labels from 65 starts a minute (56% of the
  rests 1 or 2 frames long) to 19; your own play gives 20 raw and 14
  cleaned.
- **Heads.** Four hazards (`zr_on`, `zr_off`, `move_on`, `move_off`), each
  a binary cross-entropy over the frames of its own state, scaled by the
  cross-entropy of its training rate. A push's direction is one of the
  joint stick's 32 push classes (16 directions, partial or full), trained
  on the pushed frames with a push's first 6 frames weighted 3. The other
  buttons, the gyro, the right stick and the camera turn keep the frame
  policy's heads and losses. The per-frame ZR and left-stick losses are
  dropped.
- **Inputs.** The backbone is f12-yes's: the IDM v4's frozen tokens at
  30 fps through a rotary causal transformer of 240 frames, trained from
  scratch. Three inputs join each token, each through a linear map that
  starts at zero:
  - the state encoder's state (`agentzero.policy.objects`: v2d's temporal
    output at a frame's state slot, 10 Hz, each frame reading the newest
    at or before it);
  - the **object slots**: the encoder's class map read as your named
    groups, cut into connected blobs of the things (Salmonids and their
    threats, eggs, the basket, teammates, geysers, pipes). Each blob has
    a centre, size, distance to the crosshair and confidence, and the 12
    nearest the crosshair are kept. Each slot's group is embedded beside
    its numbers through a shared MLP pooled by mean and max. Beside the
    slots, each group's share of the screen (the inks and the terrain
    too);
  - the agent's **own actions**: the ZR and movement state of the frame
    before the target, the stick's direction and length, and how long
    each state has lasted.
- **Decoding** goes through the play loop's held-state draws unchanged
  (`EventDecoder`). ButtonSampler (ZR) and StickSampler (movement) are
  given each hazard as a probability that depends on the state: the
  start's while released, one less the stop's while held, at threshold
  0.5 and odds 1, so the draws' odds are the hazards' own. Min holds,
  skipped frames, the direction kept while the policy backs it, and the
  moving average all work as before. The direction is drawn from the
  direction head.

`agentzero-play` runs an event checkpoint as any other (`EventLive`):
- the per-frame parts make each frame's token;
- the state encoder reads every third frame, scaled to 448 x 252, and its
  state and slots hold until the next;
- the decoder's last actions are fed back.

The camera, the other buttons and the studio's limits are as before.

The encoder's state read live this way (640 x 360 frames scaled to
448 x 252) matches the cached state of the same frames (the store's,
from the 720p file). On 300 frames of a held-out session the median
cosine is 1.000 and the 10th percentile 0.999. The slots' groups agree
on 87% of the frames.

**The draws are fitted before play** and kept in the checkpoint
(`--calibrate azu_val --save`, below), which `agentzero-play` reads:

- the hazard scales;
- the other buttons' press and release odds.

The other buttons' odds are fitted the same way as the hazard scales: on
the encoder's held-out videos, so that the draws press each button as
often, and hold it as long, as Azu does there. His presses are the IDM's
labels read as ZR's are, through ZR's latch scaled to each button's own
threshold. Before, the frame policies' odds (`SAMPLE_ODDS`, fitted to
f12-yes's probabilities on your play) drew ev1's B and R 0.8 times as
often as Azu there, A 1.8 times, ZL 1.3 times, and the special almost
never.

Presses a minute, drawn by ev1 with the fitted odds, and the truth's:

| | B | R | A | ZL | Y | special |
|---|---|---|---|---|---|---|
| Azu's test video: ev1 | 23.9 | 21.6 | 8.5 | 22.5 | 0.2 | 1.7 |
| Azu's test video: Azu | 22.8 | 24.8 | 9.3 | 21.6 | 0.2 | 0.9 |
| your held-out sessions: ev1 | 26.1 | 16.3 | 8.4 | 24.4 | 0.6 | 2.9 |
| your held-out sessions: you | 29.9 | 7.9 | 9.1 | 23.9 | 5.2 | 0.3 |

On your sessions, B, A and ZL come out at your own rates. R is twice
yours: Azu presses it three times as often as you do. The special stays
blocked by the studio's limits unless you allow it. An earlier 30 s
check had found ev1 pressing B 23 times a minute against your 5, but
over the whole 0.95 h you press it 30 times a minute. ev1-all's fitted
draws are alike (on the test video: B 27.0, R 22.7, A 7.0, ZL 25.2).

**Latency on an idle GPU.** `agentzero-play` was run as the studio's
online mode runs it on a video (`--video --realtime --dry-run --json`),
on 120 s of your held-out session 2026-09-27_14-04-14. The GPU was
otherwise idle: one other job, paused, held only its memory. Times in
ms; the frame's age is from when it was handed out to when its action
was ready:

| | Model, median / p95 / p99 | Frame's age, median / p95 / p99 | Frames skipped |
|---|---|---|---|
| ev1 | 7.5 / 13.9 / 23.9 | 7.6 / 14.1 / 25.0 | 9 of 3,600 |
| ev1-all | 6.8 / 7.8 / 8.4 | 6.9 / 7.9 / 8.5 | 5 |
| advbs (a frame policy, for reference) | 7.3 / 11.2 / 13.4 | 7.4 / 11.3 / 13.6 | 2 |

ev1's state encoder runs on every third frame. Those frames take 12.3
ms at the median and 17.9 at p95, the others 7.0 and 9.5. Every policy
answers well within a frame (33 ms) at p95. The live capture's own
hand-off (`--shared-frames`) comes on top, as for any policy.

```bash
# The encoder's state and object slots of the store's entries and the test jobs (GPU)
uv run python -m agentzero.policy.objects --checkpoint runs/state/v2d/best.pt \
    --out runs/events/features/v2d --jobs runs/events/test-jobs.txt
# Train (--no-objects, --no-state, --no-actions leave an input out)
uv run python -m agentzero.policy.event_train --features runs/events/features/v2d --out runs/policy/ev1
# Score against the frame policies on Azu's test video and your held-out sessions
uv run python -m agentzero.policy.event_eval --features runs/events/features/v2d \
    --out runs/scores/events/ev1 --events runs/policy/ev1/best.pt --ablations \
    --baselines runs/policy/f12-yes/best.pt --videos $D/bot-2026-09-30_20-51-18
# Fit the draws on the encoder's held-out videos and keep them in the checkpoint
# (before playing it; then scored with them on --sets)
uv run python -m agentzero.policy.event_eval --features runs/events/features/v2d \
    --out runs/scores/events/live --events runs/policy/ev1/best.pt --calibrate azu_val --save
```

The feature cache pins the named groups it was made with
(`groups.json`, with the source file's SHA-1), so its slots never change
under a run as the names grow. The first one (`runs/events/features/v2d`)
holds the 41 groups of rounds 1 and 2 (SHA-1 `cf97260`). v2d predicts the
64 clusters of round 1, so only the 24 groups made of them can occur; the
17 of round 2 never do.

**In short** (details below, on Azu's test video unless said):

- At the same data, the hazards rank Azu's starts and stops better than
  the frame policies' probabilities, all four (+0.04 to +0.12 AUC). With
  four times the data, by +0.04 to +0.14.
- In open loop the frame policies still score a higher start/stop F1,
  since they trail the pictures. With their scales fitted on validation,
  the event policies shoot and walk at Azu's rhythm, where the frame
  policies press ZR twice as often.
- Replaying the bot's standstill, the event policies walk; the frame
  policies, the control on the same data too, keep still.
- Objects as inputs, v2d's slots, change nothing measurable on their
  own: hazard AUC within 0.02 either way, of mixed sign, and the shots
  at a Salmonid by the crosshair within the interval of the policy
  without them. With the encoder's state beside them, the policy shoots
  at a Salmonid more readily than the one with neither. The slots find
  few Salmonids. Of the threats they have only mixed groups (Cohock +
  Steelhead, Fish Stick, Flyfish + Steel Eel): no Stinger towers, Maws,
  missiles or bombs. So this tests v2d's slots, not objects in general.
- On your sessions they rank the movement's starts better and ZR's
  starts worse (your quick re-presses).
- For live play, ev1's and ev1-all's checkpoints keep their draws fitted
  on Azu's validation videos: the hazard scales and the other buttons'
  odds. On an idle GPU, ev1's action is ready 7.6 ms after its frame at
  the median and 14.1 ms at p95; ev1-all's 6.9 and 7.9 ms.

**What the objects cover.** The slots are only as good as the class map,
which the encoder agent measured right on 42% of the object patches.
Against the 2,346 boxes you drew on 482 frames in the Inkspector, a slot
of the matching group lies within 0.15 half screens of a box's centre
for:

| Your boxes | Found by a slot | Slots of that group near a box |
|---|---|---|
| Golden eggs | 54% | 75% |
| Your own character with an egg | (with the players) | 65% |
| Players | 20% | |
| Cohocks | 6% | 26% (Cohock + Steelhead) |
| Chums | 1% | |
| Goldies, Snatchers, Smallfry, Stingers | 0% | |

Most of these frames come from 2026-09-27_15-20-03, which both encoders
trained on, so the figures are generous. v5's class map, which names
the groups directly, does no better on the same frames: Cohocks 16%,
golden eggs 47%, players 10%, Chums 0%, Snatchers 3%.

Of the threats, only three mixed groups occur: Cohock + Steelhead, Fish
Stick (109 of its slots on your frames, none near a box), and Flyfish +
Steel Eel. Stinger towers, Maws, the Flyfish's missiles and their target
circles, and the Steelhead's bombs are in no group v2d predicts. The
detector was no better: there is no `runs/detect/best`, and the debug
runs reached mAP50 0.02 and 0.004 on a held-out session.

Getting hit is round 3's damage-taken indicator: the group of cluster 50
in `runs/state-masks-relaxed/groups.json`, matched by that id. It will
enter as its own screen share, by its group's index, once the features
come from an encoder that predicts round 3's groups (v6). It is stuff
(no slots), and the shares leave out only the top corners' HUD (the
crew's panel, the special gauge), where none of its patches lie. v2d
cannot predict it: it predicts round 1's clusters.

**Replaying the bot's standstill.** The bot's run of 30 September 20:51
(advbs, live) never walked. Its frames were replayed through every
policy, each drawn 8 times from rest over its 63 s of frames:

| Policy | Moving | Starts a minute | First start | Shooting | Shot starts a minute | First shot |
|---|---|---|---|---|---|---|
| advbs (what played) | 7% | 17.8 | 3.0 s | 3% | 10.2 | 5.1 s |
| f12-yes | 5% | 14.5 | 2.2 s | 2% | 8.8 | 7.8 s |
| f12-yes-azu, 12,000 steps | 2% | 5.0 | 1.5 s | 3% | 11.0 | 3.4 s |
| f12-sub-azu (ev1's 155 jobs), 6,000 steps | 3% | 7.4 | 1.5 s | 8% | 21.7 | 2.1 s |
| ev1 | 56% | 10.5 | 4.1 s | 20% | 6.7 | 10.3 s |
| ev1-tok (no encoder input) | 57% | 11.6 | 3.1 s | 21% | 5.5 | 7.5 s |
| ev1-all (raw scales) | 78% | 5.4 | 4.4 s | 10% | 2.7 | 4.8 s |

The frame policies start a push now and then but let it go within a few
frames, since the frames show no motion. The event policies start
after 3 to 4 s (a mean start hazard of 0.013 a frame while resting) and
hold the push. ev1-tok does the same and f12-sub-azu, the frame recipe on
ev1's jobs, keeps still: the formulation does it, not the encoder's
inputs or the data. The pictures stay the bot's, so after a start they
no longer follow: the first start and the rates while the pictures stand
still are what this says. The run of 20:55, where the bot did walk,
gives frame policies 34 to 53% moving and event policies 58 to 68%.

**First readings on Azu's test video** (KD6OO2oZyxA, 11 jobs, 1.24 h in
waves). Neither the frame policies nor the encoder ever saw this video.
Every frame policy's first stage held it out (`azu-held-out.txt`, on the
VM too). Their second stage, f12-yes's and advbs's, read your sessions
alone. The truth is the IDM's labels, read as the event states. Every
policy here reads that same IDM's tokens, which may favour all of them
alike against its labels; your sessions, with true input, are the
check that does not share it.

The event policies are ev1, ev1-noobj (no slots) and ev1-tok (no encoder
input). Each trained on the 155 jobs of the state store (13.9 h in
waves), with the checkpoint chosen on the encoder's held-out videos at
step 1,500 of 3,500. ev1-all reads tokens and its own actions over 627
jobs (55.1 h).

The **teacher-forced hazard AUC** feeds the true actions back and is read
at the frames of each state. The frame policies' score is their ZR
probability or push mass at the same frames (one less it for stops).
Intervals are 90% from 30 s blocks:

| | ZR start | ZR stop | Move start | Move stop |
|---|---|---|---|---|
| f12-yes | 0.704 | 0.718 | 0.674 | 0.729 |
| advbs | 0.710 | 0.736 | 0.684 | 0.737 |
| f12-yes-azu, 12,000 steps | 0.726 | 0.719 | 0.671 | 0.734 |
| f12-sub-azu, 6,000 steps | 0.687 | 0.689 | 0.652 | 0.705 |
| ev1 | 0.723 [0.709, 0.736] | 0.775 [0.762, 0.787] | 0.767 [0.752, 0.780] | 0.813 [0.804, 0.822] |
| ev1-noobj | 0.723 | 0.757 | 0.773 | 0.823 |

f12-sub-azu is the control: the frame recipe of f12-yes-azu on ev1's 155
jobs. Its last step is shown; its best by your sessions' loss (step 500)
ranks lower here (0.646 / 0.661 / 0.648 / 0.693).

The movement's hazards rank its starts and stops clearly better than
any frame policy's push mass: +0.08 to +0.12, intervals well clear of 0.
ZR's stop gains 0.04 to 0.09. ZR's start gains only against the control
on the same jobs, +0.036 [+0.018, +0.053]. Against f12-yes-azu at
12,000 steps (66 h) it is +0.004 [-0.010, +0.018]. ev1's hazards
are calibrated on this video, the top decile aside (a mean of 0.069
against 0.045 started). The start hazard rises before the start: 0.017
thirty frames ahead, 0.038 at the start, 0.014 far from any.

In the **free-running draws** the pictures show Azu, not the policy (open
loop):

| | ZR held, starts/min, hold | Moving, starts/min, push | ZR start/stop F1 ±4 | Move start/stop F1 ±4 |
|---|---|---|---|---|
| Azu (IDM labels) | 0.38, 15.8, 42 | 0.77, 20.2, 67 | | |
| f12-yes | 0.33, 30.3, 19 | 0.82, 28.6, 51 | 0.13 / 0.22 | 0.22 / 0.18 |
| advbs | 0.33, 31.9, 18 | 0.83, 27.9, 52 | 0.14 / 0.23 | 0.22 / 0.20 |
| f12-yes-azu, 12,000 steps | 0.39, 30.9, 22 | 0.66, 37.2, 31 | 0.19 / 0.19 | 0.15 / 0.22 |
| f12-sub-azu, 6,000 steps | 0.38, 32.1, 21 | 0.66, 39.0, 30 | 0.17 / 0.19 | 0.15 / 0.21 |
| ev1 | 0.44, 14.4, 54 | 0.81, 13.1, 100 | 0.11 / 0.15 | 0.10 / 0.12 |
| ev1-noobj | 0.51, 13.3, 68 | 0.82, 12.9, 105 | 0.11 / 0.13 | 0.11 / 0.12 |

ev1 shoots about as often as Azu but holds a little long. It starts
moving too seldom (13 starts a minute against his 20) and holds each push
half again as long. The frame policies press ZR twice as often as he
does, for half as long. They also score higher on F1 within 4 frames:
f12-yes by 0.03 to 0.11 over ev1, and f12-yes-azu at 12,000 steps by
0.01 to 0.11. Every 90% interval from 30 s blocks is clear of 0. That
is because in open loop they follow the pictures. A copy of the truth 4
frames late scores 1.0 on this metric. Of the true events with a
decoded one within 30 frames:

- the frame policies' come a median **+2 to +7 frames late** (22 to 40%
  early);
- ev1's come at a median **0 to +2** (44 to 50% early).

But ev1 has one nearby for only 36 to 52% of the true events, against
81 to 91% for the frame policies. It keeps its own state rather than
the pictures' and misses events instead of trailing them.

**Hazard scales fitted on validation.** The scales were fitted on the
encoder's held-out videos, never the test, so that the draws start and
stop each state as often per frame as the truth there. For ev1 they
came out at ×1.21 (ZR start), ×1.23 (ZR stop), ×1.22 (move start) and
×1.57 (move stop). With them, on the test video:

- ZR is held 0.43 of the time (Azu 0.38) at 16.9 starts a minute (15.8),
  holds of 45 frames on average (42).
- The left stick moves 0.75 of the time (0.77) at 20.8 starts a minute
  (20.2), pushes of 61 frames (67).
- Start/stop F1 within 4 frames: ZR 0.12 / 0.16, movement 0.14 / 0.15,
  up from 0.11 / 0.15 and 0.10 / 0.12.
- 51 to 59% of the true events have one within 30 frames, a median 0
  to 2 frames from them.

ev1-noobj and ev1-tok, their scales fitted the same way, come within
0.02 of these F1s. The rhythm is now his. The frame policies' F1 is
still higher, the control on the same jobs too: f12-sub-azu beats
calibrated ev1 by +0.046 [+0.036, +0.057] on ZR's starts, +0.029 on its
stops, +0.011 [+0.003, +0.019] on the movement's starts and +0.065 on
its stops.

**What the encoder and the objects add: little to the ranking, some to
when it shoots.**

- Against ev1-tok (no encoder input) on the test video, ev1's hazard AUC
  differs by +0.023 on ZR's stop, interval [+0.014, +0.030]. It differs
  by -0.005 to -0.007 on the rest, two of those intervals clear of 0 the
  other way.
- The slots alone (ev1 against ev1-noobj, both with the state): ZR's
  stop +0.017 [+0.010, +0.024], its start 0.000 [-0.007, +0.006], the
  movement's start -0.006 [-0.011, -0.000] and stop -0.009 [-0.013,
  -0.005]. On your sessions ZR's stop goes the other way, -0.012
  [-0.020, -0.004], and the rest stay within 0.004 (intervals across 0).
- Emptying ev1's slots at test time, or taking them from another moment
  of the same video, moves its AUCs by 0.005 at most and its
  cross-entropies in the fourth decimal.
- Taking the state from another moment does cost ev1: AUC 0.69 / 0.71 /
  0.76 / 0.80, down from 0.72 / 0.78 / 0.77 / 0.81, most on ZR. So ev1
  reads the state, but ev1-tok finds the same in the IDM's tokens.

The objects the slots see are mostly eggs, the player's own character
and some Cohocks (see above). Their effect shows in when the free draws
shoot. Shot starts per released frame on the test video, by what the
slots show (90% intervals of the ratio from 30 s blocks):

| | Salmonid within 0.35 of the crosshair | none on screen | ratio |
|---|---|---|---|
| Azu | 0.024 | 0.013 | 1.84 [1.46, 2.24] |
| ev1 | 0.020 | 0.013 | 1.49 [1.36, 1.62] |
| ev1, slots emptied / from another moment | 0.019 | 0.014 | 1.33 / 1.35 |
| ev1, state from another moment | 0.019 | 0.015 | 1.24 |
| ev1-noobj (the state, no slots) | 0.020 | 0.014 | 1.39 |
| ev1-tok (neither) | 0.015 | 0.012 | 1.25 [1.13, 1.37] |
| ev1-all (neither, 4 times the jobs), scales fitted | 0.013 | 0.011 | 1.12 [1.01, 1.24] |
| frame policies | 0.047 to 0.056 | 0.023 to 0.027 | 1.98 to 2.15 |

- With the encoder's state and slots, ev1 shoots at a Salmonid by the
  crosshair more readily than without them. ev1-tok's ratio is lower by
  0.25 [0.11, 0.39]; ev1-noobj's, without the slots, by 0.11 [-0.03,
  0.26], an interval across 0.
- Taking either input away at test time takes ev1 most of the way down.
  Those draws were not kept, so they have no intervals.
- More data without them does not do it: ev1-all is the flattest.
- The frame policies' stronger dependence comes with twice the rate. In
  open loop they shoot when the pictures show shooting, which goes with
  a Salmonid at the crosshair.

The condition comes from the same slots ev1 reads, and Azu's own ratio
is uncertain. Moving starts and stops do not depend on a threat slot,
for Azu (0.049 against 0.049 a frame) or for any policy.

**Your held-out sessions** (9 segments, 0.95 h, true input) are a check
only: the event policies never trained on your play. Teacher-forced AUC
(ev1-noobj within 0.013 of ev1-tok):

| | ZR start | ZR stop | Move start | Move stop |
|---|---|---|---|---|
| ev1 | 0.681 | 0.491 | 0.763 | 0.646 |
| ev1-tok | 0.685 | 0.509 | 0.755 | 0.638 |
| ev1-all | 0.682 | 0.529 | 0.741 | 0.649 |
| f12-yes (stage 2 on your play) | 0.776 | 0.553 | 0.663 | 0.651 |
| f12-yes-azu, 12,000 steps | 0.765 | 0.551 | 0.648 | 0.647 |
| f12-sub-azu, 6,000 steps | 0.752 | 0.541 | 0.651 | 0.628 |

- **Movement starts:** the event policies rank them 0.08 to 0.12 better,
  intervals clear of 0.
- **ZR starts:** they rank them 0.06 to 0.10 worse, intervals clear of 0.
- **Shot frequency:** they shoot at Azu's rhythm, 13 to 14 starts a
  minute (17 with the scales fitted on his videos), where you press ZR
  36 times a minute (19 bursts).
- **More of Azu's play** does not move these: ev1-all, on four times the
  jobs, ranks your starts as ev1 does.

Your ZR presses often come back 1 or 2 frames after a release: 931 of
the 2,035 starts on these sessions (46%), against 38 of 1,172 (3%) in
Azu's latched labels on the test video. Split there, the event policies
are not behind:

- on the presses that come back within 2 frames, ev1 ranks 0.604 against
  f12-yes's 0.550;
- on the rest, 0.668 against 0.700.

The frame policies' lead lies between the two groups. Just after a
release the pictures still show the shot, so they score those frames
high, and that is where you press again. The latched labels taught the
event policies that a press rarely follows a release at once.
f12-yes-azu, which never saw your play, does the same (0.765 overall,
0.529 and 0.688 within), so it is the pictures, not stage 2. Neither
kind tells your ZR stops (0.49 to 0.55).

**Data volume does, for the ranking.** ev1-all reads only tokens and its
own actions, over four times the jobs (627, 55.1 h in waves); its best
step is 10,500 of 12,000. On the test video its teacher-forced AUCs are:

| | ZR start | ZR stop | Move start | Move stop |
|---|---|---|---|---|
| ev1-all | 0.766 | 0.790 | 0.797 | 0.872 |
| ev1 | 0.723 | 0.775 | 0.767 | 0.813 |
| f12-yes-azu, 12,000 steps (66 h) | 0.726 | 0.719 | 0.671 | 0.734 |

Against f12-yes-azu at about the same data, ev1-all is ahead by +0.040
[+0.029, +0.050], +0.071, +0.125 and +0.138, every interval clear of 0.
Even ZR's start, where ev1 only tied f12-yes-azu, now ranks better.

The gain does not reach the free draws. Raw, they are sluggish: 5 ZR
starts and 6 pushes a minute against Azu's 16 and 20 (F1 0.06 to 0.08).
The scales fitted on validation are large: ×3.50 and ×2.76 for ZR's
start and stop, ×2.09 and ×2.77 for the movement's. With them, on the
test video:

- ZR is held 0.31 of the time (Azu 0.38) at 14.3 starts a minute;
- the stick moves 0.84 of the time (0.77) at 17.5 starts a minute;
- F1 within 4 frames is 0.12 / 0.15 for ZR, as ev1's, and 0.12 / 0.11
  for the movement, 0.02 to 0.03 below ev1's (intervals clear of 0);
- the frame policies stay ahead by 0.02 to 0.11 (f12-yes-azu ties on the
  bursts' stops).

The teacher-forced ranking is read with Azu's own past; the draws run
on the policy's. A better ranking with the true past did not make better
draws.

### Lessons from VPT and the Counter-Strike agent

Five lessons of two papers (VPT, Baker et al. 2022; behavioural cloning
in Counter-Strike, Pearce and Zhu 2021) as options of the event policy,
each tested against ev3 (ev2 without own actions):

- **A spatial grid** (`--spatial`, `agentzero.policy.spatial`). The
  Counter-Strike agent keeps an 18 x 10 x 112 feature map because where
  things are matters; ev3 reads pooled vectors. The grid is v6's patch
  tokens averaged into 9 x 16 cells, cut to 32 numbers a cell by a PCA of
  the training jobs' cells (they keep 83.6% of the variance) and kept as
  int8 in one memory-mapped pack (4.6 KB a store frame, about 11 GB for
  Azu's 627 jobs, the sessions, the test video and two replays). A small
  convolution reads it with three coordinate channels (each cell's place
  from the crosshair, at the screen's centre, and its distance), flattens
  it so that the last layer's weights are the cells' own, and adds it to
  each token through a linear map that starts at zero. The PCA rides in
  the checkpoint, so `agentzero-play` makes the same grid from the
  encoder's patches live. `event_eval --spatial PACK` scores such a policy,
  with `--ablate spatial_empty spatial_moved` the grid emptied (every cell
  at the PCA's mean) or taken from another moment.
- **VPT's null-action filter** (`--null-filter`, `--null-weight`,
  `--null-run`): the training frames inside runs of 3 or more null
  actions (no button, the left stick not moving, the right stick and the
  camera's turn in their centre bins) weighted 0 or less. VPT's humans
  took the null action 35% of the time; Azu's labels hold it on 0.4% of
  the frames, 0.3% in runs of 3 or more.
- **A joint head over buttons' combinations** (`--joint zl,b,a,r`): one
  categorical over the 16 combinations of ZL, B, A and R beside their own
  heads (VPT's joint action head; its factored heads drew far more null
  actions), drawn as held combinations (`ComboSampler`, its hold fitted on
  validation as the other draws are). Azu's latched labels: ZL 29% of the
  frames, ZR 24%, ZL+B 9%, ZL+R 9%, ZR+B 9%, none of the five 8%. Every
  event policy's scores now read its draws by these combinations
  (`combos`: the share with none held, the total variation from the
  truth's), drawn one button at a time and, with a joint head, together.
- **Longer training** (`--save-every N`, `--patience 0`): VPT trained 30
  epochs while its held-out loss rose after 7, and play kept improving.
  The weights every `N` steps (`stepN.pt`, without the optimizer's state)
  are scored by free play, against the checkpoint the validation loss
  picks.
- **More players** (VPT's data scale): the other 11 top players' 425 jobs
  (44 h) stored as Azu's are, v6's features of them, and both read
  together (`features/v6-plus`, `.cache/corpus-multi/v4`); `--init`
  fine-tunes such a run on Azu alone.

`event_eval` also reads the camera's turn (`turn`): the turn head's
expected turn against the truth's (Pearson's r per axis) and toward the
Salmonid nearest the crosshair by the slots, 0.1 to 0.8 half screens off
it (the mean turn along the direction to it; Azu's own is -0.24 pixels a
frame on the test video in this sign). `--skip-done` leaves out the
policies a stopped scoring had finished.

```bash
# The grid: the PCA of the training jobs' cells, then the pack
uv run python -m agentzero.policy.spatial fit --checkpoint runs/state/v6/best.pt \
    --names runs/policy/ev3/args.json --out runs/events/spatial/v6
uv run python -m agentzero.policy.spatial build --checkpoint runs/state/v6/best.pt \
    --like runs/events/features/v6 --out runs/events/spatial/v6 --replays $D/bot-2026-09-30_20-51-18
uv run python -m agentzero.policy.event_train --features runs/events/features/v6 \
    --spatial runs/events/spatial/v6 --no-actions --no-encoder-held \
    --hold-out runs/events/val-azu-videos.txt --steps 12000 --out runs/policy/ev4-spatial
```

## Experiment queue

What runs on the GPU (and any long CPU job), what waits and why, and what came
out, live in the procon-rs studio's **Pipeline** app
(`http://<studio host>:8090/pipeline`). The schedule is never in code: it is
one JSON file, `runs/queue.json` in the main checkout (every worktree's `runs`
is that folder; `AGENTZERO_QUEUE` or `--file` names another), kept with
`agentzero-queue`. The user reorders the waiting entries in the Pipeline by
dragging them, which writes their `priority`, so the order is the user's:
**run the queued entry with the highest priority next** (`next`), never an
order of your own.

Every agent that runs experiments here:

1. queues what it plans before it runs, with the question it answers
   (`add`); the steps of one experiment share a `group`; a step that needs
   another's output waits for it (`--after ID`);
2. takes the next entry with `next` (`--owner`, `--device` to take only its
   own: `gpu:linux`, or plain `gpu`, is the 4070 SUPER here, `gpu:win11` the
   VM's 4080 SUPER, and either takes entries tagged `gpu`), and marks it
   `start` with the process group it runs in (a job started with `setsid`
   leads its own group) as it starts; `start` refuses an entry already
   running, and `next --take` picks and starts in one step under the lock,
   so two runners never share one;
3. marks it `done` or `fail` with a one-line result, numbers included, and the
   next step, as soon as it ends; `note` for remarks on the way.

```bash
agentzero-queue add d-f8-no --title "Rotary 8 s, scene off: stage 3 on your jobs" \
    --why "How much of all of Azu carries over to your own jobs?" \
    --group D --owner "day agent" --device gpu \
    --run-dir runs/policy/f8-no --log logs/f8-no.log \
    --match "runs/policy/f8-no --init"
agentzero-queue next --owner "day agent" --device gpu    # prints d-f8-no
setsid uv run agentzero-policy-tokens ... --out runs/policy/f8-no > logs/f8-no.log 2>&1 &
agentzero-queue start d-f8-no --pgid $!                 # setsid: its pid leads its group
agentzero-queue done d-f8-no --result "val loss 4.46 at step 200 (v1c 4.52)" \
    --next "the scene on (d-f8-yes)"
agentzero-queue list                                     # what runs, waits, came out
agentzero-queue move a-v5b --first                       # or --last, --before/--after ID
```

The file (`src/agentzero/queue.py` documents every field):

```json
{
  "version": 1,
  "updated": "2026-09-29T13:20:00-07:00",
  "entries": [
    {
      "id": "d-f8-no",
      "title": "Rotary 8 s, scene off, seed 0: stage 3 on your jobs",
      "why": "How much of all of Azu carries over to your own jobs?",
      "status": "running",
      "priority": 3,
      "group": "D",
      "owner": "day agent",
      "device": "gpu",
      "pgid": 884470,
      "match": "runs/policy/f8-no --init",
      "run_dir": "/home/cjr/Developing/AgentZero/runs/policy/f8-no",
      "log": "/home/cjr/.cache/claude-scratch/day-agent/logs/f8-no.log",
      "queued": "2026-09-29T10:48:00-07:00",
      "started": "2026-09-29T13:52:56-07:00",
      "eta": "2026-09-29T14:10:00-07:00",
      "result_summary": "one line: what came out, with its numbers",
      "next_step": "what to do about it",
      "notes": [{"at": "2026-09-29T13:55:00-07:00", "text": "..."}]
    }
  ]
}
```

- `status`: `queued`, `running`, `done`, `failed` or `paused` (waiting, but
  `next` skips it). Waiting entries run highest `priority` first, ties in file
  order (none counts as 0); `add` puts a new entry last (`--first` ahead of the
  rest), and reordering numbers them from their count down to 1.
- `device`: `cpu`, `gpu:linux` (the host's GPU: video decoding of Dropbox
  files, the studio, SAM2), `gpu:win11` (the VM's, below) or `gpu` (either
  GPU: token training on the cached tokens and scene packs). `after` lists
  the ids it waits for (`next` skips it until they are done; a failed one
  holds it back). `command` is the command line that runs it, in the
  checkout with its venv on PATH, steps joined by `&&`, paths relative to
  the checkout or Linux absolute ones; only entries with one can run on
  another host. `host` is where it runs (`win11`; none is the Linux host)
  and `host_pid` its process there.
- `pgid`, `pid` or `match` (a piece of the command line, for a job whose pid
  is not known when it is queued) let the studio find its processes: their
  CPU, RSS and GPU memory, and that it runs even while the file still says
  `queued`; a remote pid never goes in them.
- `run_dir` holds `metrics.jsonl` (rows with `step` and `split`; `train` rows
  with `loss_total`, `lr` and `s_per_step`, `val*` rows with their scores) and
  `args.json` (`steps`): the progress, ETA and loss curves come from there.
  Without one, the last `N/M` in the `log` is the progress.
- Times are RFC 3339 with the offset; `eta` is a guess for what the run folder
  cannot tell. Relative paths start at the file's folder; the helper writes
  absolute ones.

Every write, the helper's and the studio's, holds `runs/queue.json.lock`
(`flock`) and replaces the file atomically, fields in the order above; fields
the helper does not know are kept, and a file that does not parse is never
overwritten.

### Storage: the pool never fills again

Both VMs' disks are thin zvols on the Proxmox host's ZFS pool (`rpool` on
`pve`), and what a VM deletes stays on the pool while snapshots keep it (7 days
on ZFS, 31 days in this VM's btrfs snapshots); a full pool hangs every VM at
once. `src/agentzero/space.py` reads the pool over ssh (`zpool list -Hp -o
free,cap rpool`) and this host's free space for `runs/`, and the queue follows
it:

| level | when (either disk) | what happens |
| --- | --- | --- |
| `hold` | under 300 GB free, or 85 % used or more | `next` hands out nothing: why on stderr, **exit 75** (1 still means nothing to run); the win11 runner starts nothing |
| `critical` | under 150 GB free | also: the guard `SIGSTOP`s this host's running entries' process groups |
| `unknown` | the host did not answer | allowed, with a warning on stderr every time |

```bash
agentzero-queue space            # the readings and the level (exit 75 while held); --json
agentzero-queue guard            # the watchdog: one look a minute (--every S, --once)
id=$(agentzero-queue next --owner "night agent" --device gpu:linux --take)
case $? in 0) run "$id" ;; 75) sleep 300 ;; *) sleep 60 ;; esac   # 75: storage holds
```

A runner treats exit 75 like an empty queue, only longer. Run one `guard` per
host next to the runners (`nohup agentzero-queue guard >> runs/space-guard.log
2>&1 &`): when the pool is critical it stops the running entries of this host
that have a `pgid` and notes it on the entry (`space_stopped` with the time,
and a note), keeps them stopped while any reading holds, and resumes them
(`SIGCONT`, note) once every reading is back to `ok`. It never resumes a group
it did not stop: a group whose processes are all stopped already is the
recording watchdog's and left alone, and nothing resumes while the studio
records (a `session.json` without `stopped_at_unix_ms` under `recordings`),
since that watchdog counts on its group staying frozen. Remote entries
(`host`) are never touched. The win11 runner checks before taking each entry
and again before pushing its data (an entry taken meanwhile goes back to
`queued`), and holds too while the VM's `C:` has under 50 GB (`disk` in
`runs/win11/gpu.json`). Settings in `runs/space.json`, every key optional:

```json
{"host": "pve", "pool": "rpool", "hold_free_gb": 300, "hold_percent": 85,
 "critical_free_gb": 150, "vm_hold_free_gb": 50,
 "recordings": "/home/cjr/DropboxRemote/SalmonRun/Dataset"}
```

(`AGENTZERO_SPACE_HOST`, `AGENTZERO_SPACE_POOL` override the host and pool.)

### The second GPU: the win11 VM

The RTX 4080 SUPER lives in a Windows 11 VM on the LAN (`ssh win11`;
`src/agentzero/win11.py` documents the setup: native Windows and uv in the
user's profile, the checkout `C:\Users\cjr\AgentZero`, the sessions in
`C:\Users\cjr\agentzero-data\SalmonRun`, and `C:\home\cjr` junctions so a
command with Linux paths runs there unchanged). Token training is 1.3x faster
there than on the 4070 SUPER; whatever decodes video from Dropbox, drives the
studio or SAM2 stays `gpu:linux`. `agentzero-win11 run` is the runner that
feeds it from the queue, one job at a time:

```bash
nohup agentzero-win11 run > runs/win11/runner.out 2>&1 &   # takes gpu:win11 and gpu entries with a command
agentzero-win11 run --code .worktrees/night                 # the VM runs that checkout's HEAD (default: the runner's own)
touch runs/win11/HOLD                                       # pause taking new entries (the job goes on); rm to resume
                                                            # (storage holds it too: see above)
kill "$(cat runs/win11/runner.pid)"                         # stop it; the VM's job goes on, the next runner adopts it
agentzero-win11 gpu | status ID | log ID [N] | cancel ID   # the VM's GPU, a job's state, its log, kill it
agentzero-win11 push-code | push PATH... | pull DIR...     # by hand: the code, data, run folders
```

For each entry it takes (`next --device gpu:win11 --take --host win11`) it
pushes the committed HEAD of the checkout it runs from, or of `--code` (a
branch with what the queued commands need, on top of the Windows portability
commits; a git bundle of what the VM lacks), and the data the `command` reads (every argument that is a file
or folder here, an `args.json` beside a checkpoint, the stream pack beside
`--cache` with `--stream`, the corpus index with `--corpus`; only what is
missing there or differs in size or mtime), starts it detached
(`scripts/win11/detach.ps1`, `scripts/win11/job-env.cmd`; script and log in
`runs/win11/jobs/<id>.cmd|.log` on both machines), then every minute copies
the log and each `--out` folder's `metrics.jsonl` and `args.json` back into
the same places here (the Pipeline's card reads them as for a local run;
`run_dir` follows the stage that runs), and when it ends pulls the `--out`
folders whole and marks the entry done (the trainer's `done;` lines) or failed
(the exit code and the last error). Every 10 s it writes the VM's GPU to
**`runs/win11/gpu.json`** (`ok`, `gpu`: name, `utilization_percent`,
`memory_used_mib`, `memory_total_mib`, `temperature_c`, `power_w`,
`power_limit_w`, `fan_percent`, `sm_clock_mhz`, `pstate`; `processes`;
`cpu`: `percent` busy over the last second and `cores`, its logical
processors; `memory`: `used` and `total` bytes; `disk`: the VM's `C:` as
`free` and `total` bytes; `job`; `runner`, whose `space` says why storage
holds it; the CPU and memory cost the reading about a second, the load's
own sampling), which the Pipeline reads for win11 and
`agentzero-queue list` shows in its last line. The studio's recording watchdog
does not apply: the VM's GPU is not the studio's, and the runner's own work
here is ssh and tar at nice 10.

An experiment whose evaluation needs the Linux host is two entries: the
training with a `command` on `gpu:win11` (or `gpu`), and the evaluation on
`gpu:linux` with `--after` the training, whose job skips the stages it finds
trained (the night agent's `stage2`/`stage3` do).

```bash
uv run pytest            # tests on the real sessions use AGENTZERO_DATASET
uv run ruff format
uv run ruff check
```
