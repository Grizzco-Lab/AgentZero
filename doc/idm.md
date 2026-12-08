# Training and evaluating the IDM

This page covers the inverse dynamics model (IDM): what it sees and predicts,
the steps from recordings to a trained checkpoint and its labels, the choices
behind its targets, loss and training, and how its predictions are scored. The
text grew with the model from v1 to v4; IDM v4, which labelled every dataset
downstream, is v2's design and recipe trained on 30 sessions (1.49 h of
video), with three whole sessions held out. The
[download](https://apps.cjr.host/grizzco-lab/download/idm/) runs v4 without
this repository.

## The model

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
[`doc/idm-whiteboard.html`](idm-whiteboard.html) explains it layer by
layer; the constants at the top of `model.py` and `actions.py` hold the sizes.

## From recordings to a checkpoint

```bash
D=~/DropboxRemote/SalmonRun/Dataset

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
3 (and the calibration and the job/practice tags of [data.md](data.md)) for the sessions
that are new since its last run, and with `--train` also steps 4 to 6:

```bash
uv run agentzero-refresh --dry-run        # what would be done, nothing written
uv run agentzero-refresh                  # calibrate, mask, tag and split the new sessions
uv run agentzero-refresh --train          # ... then train runs/v3, label every
                                          # session into out/v3/, write out/v3/eval.md
uv run agentzero-refresh --train --run v4 # another run (a run with a best.pt is not retrained)
```

It finds the sessions under the dataset (`--root`, default
`AGENTZERO_DATASET` or the Dataset folder), taking each one's `session.json`
from the index Grizzco Lab keeps there (`all_sessions.jsonl`, version 2: one
file, where each `session.json` the Dropbox mount's cache lacks is a round
trip) while its line is fresh (the file still has the size and time the lab
read) and reading the others, logs each segment's source size,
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

## What it predicts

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

## Loss and training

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
| same, no turn head or consistency | 1500 | 2.45 / 2.59 | 0.51 | 0.53 | 0.65 | none / 0.72 | none / 0.57 |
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

## Prediction and scores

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
[`doc/idm-whiteboard.html`](idm-whiteboard.html) section 8 checks the
turn against the picture's measured shift and re-scores v2 to v4 and the
policies.
