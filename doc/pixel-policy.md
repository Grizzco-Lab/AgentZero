# Pixel policies: ev12 and ev13

This page covers the policies that read the frames through an image encoder of
their own, trained end to end with ev11's sixty-frame loss: ev12, then ev13
with its dense trunk, motion, weapon experts and committed plans, the live
test of 12 October 2026 and the changes after it, and what had really stilled
ev13 there, found on 25 December ([below](#why-ev13-stood-still-25-december)).
Most of the RL runs built on ev13 ([rl.md](rl.md)).

## The pixel policy (ev12)

Every policy through ev11 learned only a transformer and heads on features
that frozen networks computed once: the IDM's tokens (built to read actions
from motion), the state encoder's features and the object slots. The pixel
policy (`src/agentzero/policy/pixels.py`, `pixel_train.py`) keeps ev11's
window scheme, heads and loss (240 frames in, the next 60 frames' keys out,
graded by their running totals, 8 plans for the stick and the camera, the
weapon read from the frames) and reads the frames themselves through an
image encoder of its own, which that loss trains end to end:

- **Frames**: 10 a second, 80 a window (8 s, the newest last), at 640 x
  360, decoded as training goes from the corpus's own 720p30 files through
  the Dropbox mount, whose cache keeps them after the first epoch (nothing
  else is written): an ffmpeg a clip on a core of its own keeps every third
  frame, scales it with swscale's bilinear filter, and the GPU makes it RGB
  with BT.601's matrix, as live play makes the studio's frames. One core
  decodes about 190 usable frames a second.
- **Encoder**: ResNet-18 from ImageNet's weights (`--imagenet`, its batch
  norms' statistics kept) or from nothing (`--no-imagenet`, group norms),
  its last map of 12 x 20 cells read cell by cell into the token.
  `--idm-input` adds the IDM's tokens of the three frames each position
  stands for, through a map that starts at zero.
- **Clips**: a step reads `--clips` clips of `--clip-frames` frames (4 of
  20 s), encodes each frame once and trains on every window inside each
  clip (121 a clip). An epoch tiles every track with clips from a random
  offset and phase, so each frame is encoded once an epoch. `--grad-share`
  lets only a share of a step's frames take gradients (the transformer
  still reads them all), which cuts the encoder's work.
- **Validation**, as ev11's: no training window touches the 300 validation
  waves; at each epoch's end the 60-frame scorer reads every target of the
  waves (`--score-features` picks the tracks ev11's scorer reads), writes
  its rows as `epochK` to `runs/scores/chunks/<run>-epochs/out.json`, and
  the stop rule (no new best of 4 x buttons + 0.5 x stick + camera in 3
  epochs, at most 30) runs in the training process.

```bash
uv run python -m agentzero.policy.pixel_train --cache .cache/corpus/v4 \
    .cache/corpus-others/v4 runs/chunks/cache-grow/v4 .cache/corpus-own/v4 \
    --corpus-dir ~/DropboxRemote/SalmonRun/TopPlayers ~/DropboxRemote/SalmonRun/OwnArchive \
    --val-waves runs/chunks/val-waves.json --train-sessions \
    --score-features runs/events/features/v6 runs/events/features/v6-others \
    --decoders 6 --resume --out runs/policy/ev12
# Measure first: 60 steps' time, the frames they consume, the GPU's use and memory
uv run python -m agentzero.policy.pixel_train ... --bench 60 --out /tmp/ev12-bench
# A pixel checkpoint beside ev11's on the validation waves
uv run python -m agentzero.policy.chunk_eval --events runs/policy/ev12/epoch1.pt \
    runs/policy/ev11/epoch2.pt --features runs/events/features/v6 runs/events/features/v6-others \
    --cache .cache/corpus/v4 .cache/corpus-others/v4 --val-waves runs/chunks/val-waves.json \
    --out runs/scores/chunks/ev12-ev11
```

`--init RUN/resume.pt` warm-starts a run from another's state, its weights and, by
parameter, its optimizer's moments (the IDM's input map of `--idm-input`
starts at zero and fresh, so the policy first reads as the frames-only one).
`--train-features runs/events/features/v6 runs/events/features/v6-others`
trains on ev11's jobs alone, to set the two side by side on the same data. `agentzero-play`
plays a pixel checkpoint as it plays any window policy, the frames encoded
as they come.

## ev13: a dense trunk, motion, weapon experts and committed plans

ev13 (agreed with the user on 10-11) keeps ev12-motion's data, splits,
validation waves, loss, plans, weapon head and stop rule, and adds what the
earlier versions proved and ev12 lacked, plus commitment between plans:

- **Dense, positional vision**: ResNet-18 at stride 16 (`--trunk
  resnet18-s16`: its last stage dilated by hand, since torchvision refuses to
  dilate basic blocks; every second cell of its 23 x 40 map is the strided
  trunk's own), a learned 2D position embedding on the cells, each 10 Hz
  position's token from the whole grid at 16 channels a cell (no pooling: the
  even cells through ev12's own map, the others through a second one that
  starts at zero), and 32 reader tokens of each window's newest frame
  (`--reader 32`: learned queries over its 920 cells), which join the window
  at its newest position. `--trunk resnet18-l3` cuts the trunk after its
  third stage instead.
- **Motion from several frames** (`--motion-frames 3`): the first convolution
  reads the frame and its two differences at 30 a second, the differences'
  weights starting at zero; the decoder hands over every frame. No IDM
  tokens.
- **Weapon experts** (`--experts`): ev5-moe's feed-forward blocks, one per
  class of the 11, on each window's state; trained by the class the wave's
  banner gives, scored and played by the weapon head's surest class over the
  last 3 s (`--weapon` gives one).
- **Committed plans** (`agentzero.policy.commit`): training-time real-time
  chunking (`--prefix 8`: a third of the windows get no frame as done, the
  others 1 to 8 frames of the player's keys as one token, the loss on the
  frames after them); Bidirectional Decoding (each plan's coherence with the
  rest of the last committed one, weighed `rho ** tau`, plus `lam` times its
  score's `-log softmax`, and its forward contrast against a weaker
  checkpoint) and real-time chunking's soft mask, chosen in that order. The
  scorer's chains read the validation waves window after window (each frame)
  and give each way's 60-frame score and switching rate (the committed
  chunk's distance from the last one's rest: its mean and its share over 1.0
  in the stop score's units, and how often the plan's index changes).
- **Warm start** (`--init runs/policy/ev12-motion/best.pt`): every part of the
  same shape, the first convolution's frame channels and ev12's token map on
  the even cells; the new parts start at zero, the reader and prefix tokens
  read through attention gates that start at zero, so step 0 is ev12-motion
  without its IDM tokens.

`agentzero-play` plays an ev13 checkpoint through `PixelLive`: each frame
encoded with the two before it, the newest frame's reader tokens, the experts
by the weapon head's surest class over the last 3 s (or `--weapon`), and the
plan committed by `--select argmax|bid` (`--bid-rho`, `--bid-lambda`),
`--soft-mask FRAMES` (none by default; the plan alone: `--blend`) and
`--commit-delay FRAMES` (the frames of the last committed plan that run
before a new one takes over, given as the prefix). Any window policy with
plans commits so (`EventLive` too: ev11-top).

Measured on the Linux 4070 SUPER (10-11), a step of 4 clips of 200 positions
alone on the GPU: ev12-motion's design 2.02 s and 5.2 GiB, ev13 3.59 s and
8.3 GiB (1.78x; 3.68 s and 6.4 GiB in the run, with `--recompute-layers`
and `--encode-chunk 16`), cut after layer3 2.89 s; ev13-30hz (4 clips of 600,
windows every 4 frames, `--recompute-layers`) 9.7 s and 6.6 GiB. Decoding
every frame takes a decoder 27 positions a second, a third of 10 Hz's rate
(8 decoders keep up). A live decision (`agentzero-play --dry-run --realtime`
on a recorded session) takes 7.5 ms (p95 8.2) with the best scored plan,
9.5 ms (p95 10.8) with BID, the soft mask and 2 frames committed.

The commitment study (10-11; ev11-top's and ev12-motion's best epochs, decisions
every frame along the 150 chains of the validation waves, 403,767 targets,
d = 0 as live; `runs/scores/chunks/commit-study`): the stop score of the
committed chunk and how much it wavers (its mean distance from the last
chunk's rest, in the stop score's units):

| | ev11-top | wavering | ev12-motion | wavering |
|---|---|---|---|---|
| best scored plan (before) | 7.784 | 0.689 | 7.901 | 0.809 |
| BID, `rho` 0.97, `lam` 0.3 | 7.752 | 0.230 | 7.897 | 0.248 |
| BID, `rho` 0.97, `lam` 0.5 | 7.752 | 0.277 | 7.881 | 0.297 |
| best scored plan, soft mask on the plan over 60 frames | **7.740** | 0.324 | **7.820** | 0.363 |
| BID and the soft mask on the plan (15 to 60 frames) | 7.77-7.81 | 0.09-0.16 | 7.93-7.98 | 0.08-0.16 |
| soft mask on the buttons' chances too | 7.80 | 0.32 | 7.88 | 0.36 |

The soft mask on the plan alone after the best scored plan scores best on
both, with half the wavering; BID wavers least (two thirds less) and is
better than before on both at `lam` 0.5; together they commit too hard; the
forward contrast (against each run's epoch 1) adds nothing; `rho` matters
little, `lam` much (0.1 commits too hard).

`agentzero-play`'s default is BID (`--select bid --bid-rho 0.97 --bid-lambda
0.5`) without the mask: the user's problem is wavering between plans, which
BID cuts by two thirds at no cost to the score. With a decision every frame,
the 60-frame mask gives each new decision about 5% of the frame it sends (a
moving average lagging about 0.7 s, slow to dodge), and barely moves the
share of big switches (11.4% against 12.4%); `--soft-mask 30` or `60` and
`--select argmax` stay for an A/B.

**Epoch 1** (10-11, warm from ev12-motion's epoch 3 without its IDM tokens,
which alone scored about 8.6): stop score 8.292 (buttons 0.698, stick 5.18,
camera 2.91; first half second's stick 7.78), against ev12-motion's 7.901 and
ev11-top's 7.784. Two findings changed the run from step 6,884 on (the
coordinator's call): the motion stem's difference weights, starting at zero
under Adam at the trunk's 1e-4, had reached only 5% of the frame channels'
scale, so `--motion-scale 10` multiplies the differences by 10 (their weights
divided by 10 when it resumed: the same function, opening ten times sooner);
and the closed loop (each window given its own last plan's 4 frames) locked
in and scored 10.131 (its first half second's stick 11.1), the copycat risk,
while live decisions take under a frame, so the prefix is off
(`--prefix-zero 1.0`: every window d = 0; the first frames were graded in a
third of the windows only, where the first half second lagged) and
commitment is BID's at play time.

**Epoch 2** (10-12): stop score 8.173 (buttons 0.687, stick 5.11, camera
2.87; first half second's stick 7.56, its camera 41.7), the weapon head 81%
right, the open loop's switching 0.729 (12.4% of the steps over 1). The
difference weights had grown to 36% of the frame channels' scale (times the
factor), yet the first half second's stick stayed well above ev12-motion's
6.75: the stem sees the motion, but nothing asks the tokens to carry it,
which ev12-motion had from the IDM's tokens.

**The motion head** (`--motion-aux 0.5`, the coordinator's call of 10-12,
added to the running ev13 in its epoch 3): a small head reads each position's
token (before the weapon belief and the transformer) for the camera's turn
and the left stick's vector of the frames 3 and 2 before its newest, the keys
whose effect its three frames show, Huber's loss in units of 3 pixels a frame
and half a push (each part about 1 when predicting no motion), weighed 0.5
beside the totals and reported as `loss_motion` (`_turn`, `_stick`; the
validation waves' too, every frame, not in their `loss_total`). No buttons: a
policy would learn to copy them. The lag is measured: on four validation
tracks of the corpus, the camera's shift between two frames (phase
correlation) against the IDM's turn label k frames from the later one
correlates most at k = -2 (mean |r| 0.22, 0.26, 0.30, 0.28, 0.24 for k = -4
to 0), so a stem that sees frames t-2 to t sees the turns of t-3 and t-2. The
policy's outputs do not read the head; a run resumed without one gains it
with its optimizer's state as it was (the head's own groups come last).

**The live test of 10-12 and the freeze.** On the Switch, ev11-top,
ev12-motion and ev13 (two runs each) stood still: no shots at bombs, no
dodging, no eggs taken, never A. Not a bug of the live path: each session's
recording, decoded as training decodes it and read by the checkpoint's own
live stream, gives the live outputs again (r 0.95 to 1.00 on the chances of
ZR, ZL, B and R and on the camera turn; ev13's epoch scorer reads the same
windows as PixelLive, r 1.000). On the player's own validation wave the same
models are active (the stick pushed with a chance of 0.83 to 0.87, ZR 0.28 to
0.37, A up to 0.98), on the bot's footage they predict a player who does
nothing (pushed 0.09 to 0.36, A at most 0.07): the copycat freeze ev6-still8
had fixed. The still-screen probe (700 moments of the validation waves, 276
of them the player's movement starts and 313 his ZR starts; each window's
last 0.5 s, 1 s or all 8 s its newest frame shown still): where the player
starts moving within 1 s, ev12-motion starts too in 86% of the real windows,
43%, 31% and 3% of the still ones, and shoots on 24%, 6%, 3% and 0% of his ZR
starts; ev11-top 90%, 76%, 74% and 96% (and 25%, 14%, 11%, 26%); ev13 89%,
88%, 86% and 69% (28%, 25%, 24%, 17%), its turn falling from 0.99 to 0.56
pixels a frame (the player's 3.38). On the bot's own footage ev13's chance of
a push is 0.41 as it is and 0.34 to 0.38 made still: what freezes it there is
more than the stillness. The draws turn a plan's push chance into pushes
steeply (`StickSampler`, the frame policies' odds: a chance of 0.5 pushes 11%
of the frames, 0.7 32%, 0.8 51%, 0.9 80%), and a plan's first frame is a
partial push under 1000 raw (its vector's median 290 to 390 raw on the bot's
runs); a policy that predicts a player doing nothing is not fixed by drawing
more pushes, so they stay as they are.

The changes (10-12, for the restart the user decides):

- **Still windows** (`--freeze-whole 0.3`, ev6-still8's share): that share
  of a step's windows show their newest frame still at every position (the
  frame repeated into the motion stem: no differences, as on the bot's own
  screen when it stands; its reader tokens that view's; encoded without
  gradients, as ev6's still tokens were its frozen parts'), the targets the
  player's next 60 frames after it.
- **The start-from-stillness test**, each epoch beside the stop score (the
  `starts` row and the score row): at the validation waves' moments a third
  of a second apart where the player was at rest and moved within 1 s
  (`move`), stayed at rest (`stay`) or released ZR and held it within 1 s
  (`zr`), the share where the policy starts too (its chance of the stick
  pushed, or of ZR, past 0.5 at some frame of its chunk's first second),
  reading the window as it is (`start_<kind>_real`) and as the bot sees it
  once it has stood (`start_<kind>_still`: every position the moment's frame
  shown still).
- **The motion head off** (no `--motion-aux`): it trains the encoder to read
  the player's current stick and turn, the copy channel; a run resumed with
  one drops it and its optimizer groups.

Each epoch writes `epochK` (no frame given, as ev12's), `epochK:argmax` (the
open loop's chain, with its switching rate) and, with `--closed-delay`,
`epochK:closed` (each window given its last committed plan's frames) to
`runs/scores/chunks/ev13-epochs`, scoring the waves a group of tracks at a
time (the reader's tokens are 32 a frame).

```bash
uv run python -m agentzero.policy.pixel_train ... --decoders 8 --ahead 2 \
    --trunk resnet18-s16 --motion-frames 3 --reader 32 --position --experts \
    --prefix 8 --init runs/policy/ev12-motion/best.pt --resume --out runs/policy/ev13
# The commitment study on checkpoints that have plans (their weaker epochs for the contrast)
uv run python -m agentzero.policy.chunk_eval --events runs/policy/ev12-motion/best.pt \
    --weak runs/policy/ev12-motion/epoch1.pt --modes study --val-waves runs/chunks/val-waves.json \
    --features runs/events/features/v6 runs/events/features/v6-others --out runs/scores/chunks/commit-study
```

## Why ev13 stood still (25 December)

The freeze of 12 October was read as the copycat problem: the policy sees
itself stand and goes on standing. That is the smallest of three causes. Each
was found by changing one thing and nothing else.

**The place had no HUD.** Of the 21 live tests recorded since 30 September, 17
were in the game's practice mode, among them all six of 12 October, on which
every epoch was judged since. It shows no clock, no egg count and no weapons. In the training videos a picture
without them is one in which nobody can move yet: the flight in, the results.
Epochs 12 and 15 alike, the chance of a push at the plan's first frame:

| pictures | the window as it was | its newest frame, still |
| --- | --- | --- |
| the six practice plays | 0.25 | 0.30 |
| the same, a wave's HUD pasted on their corners | 0.63 | 0.79 |
| a player's wave | 0.91 | 0.87 |
| the same, its HUD wiped | 0.83 | 0.31 to 0.37 |
| a bot standing in a real wave | 0.50 | 0.65 |
| the same, its HUD wiped | 0.06 | 0.08 |

What copying there is lies between the two columns.

**The draws.** `agentzero-play` turned the chances into keys by odds set on the
frame policies, whose chances near a push are 0.9 and more. A plan policy's
0.5 pushed the stick 11% of the frames, 0.7 32% and 0.8 51%. `FairDraws` and
`FairStick` (`policy/actions.py`, a plan policy's default since) hold a key as
often as its chance says, and push the stick all the way along the plan.
Epoch 15 in the emulator's real waves, ten solo jobs each, the same seeds:

| draws | reads | moved | turn, degrees/s | alive, s | drowned |
| --- | --- | --- | --- | --- | --- |
| the frame policies' odds | the 8 s window | 32% | 24 | 16.4 | 6 of 10 |
| fair | the 8 s window | 59% | 25 | 9.6 | 9 of 10 |
| fair | the newest frame, still | 53% | 6 | 6.0 | 9 of 10 |
| fair | that without the player's figure | 55% | 7 | 3.9 | 9 of 10 |

It now goes somewhere, and that is into the sea: ten jobs, two kills and no
eggs. The window reads better than the newest frame alone, copying and all.

**The copying** that is left (0.50 against 0.65 on the bot standing in a real
wave) is what the still windows of training are for.

Two more parts were broken in training, and no loss had shown either:

- **The reader read nothing.** ev13's 32 reader tokens, its only close look at
  the newest frame's cells, were one vector for every picture from its first
  epoch (99.6% of their energy common to all; another game's in their place
  moved the plan's stick by 0.00003). Normed queries and keys, a layer norm
  and open gates did not keep a new one alive: put into epoch 12, it was
  constant again after 200 steps. Tokens that are noise to a policy which has
  learnt the rest are soonest silenced. What did: a norm over the pictures
  by running statistics (`RunningNorm`: what all share cannot be said) and
  still windows that have nothing but these tokens (`--still-blind`). After 500
  steps another picture's tokens cost such a window 1.0 of its loss.
- **A third of the data was left out.** ev12 and ev13 were given the token
  cache of the player's own archive (712 labelled jobs, 62 h) without its
  corpus folder, and jobs that no index lists were dropped without a word:
  144 h trained on, not 206. `pixel_train` now refuses such a cache.

The recipe since (`pixel_train`'s flags):

- `--hud-hide 0.3`: that share of the clips with the scene beside each corner
  of the HUD reflected over it, so that a policy acts by the scene;
- `--mirror 0.5 --tint`: clips mirrored left to right, the stick's and the
  camera's x with them and the HUD as it was, each clip in a light of its own;
  ev13's validation loss was least at epoch 12 and rose after it;
- `--freeze-whole 0.4 --still-grad 1 --still-hide 0.5 --still-blind 0.5`: the
  still windows teach the encoder (ev13's took no gradient), half of them
  without the player's figure, half with the reader's tokens alone;
- `--average 0.9995`: an epoch is the weights' running average, since single
  steps' weights differed more from epoch to epoch than most changes did;
- each epoch's `codes` rows (`policy/codes.py`): how much of each part's
  output all pictures share, its effective rank, and what the reader's tokens
  are worth. A part that says the same of everything shows there at once and
  in no loss.

**The first epoch** (ev13r3: on from ev13's epoch 12 with all of the above and
206 h). On the validation waves it is already past every epoch of ev13:

| | ev13, its best epoch | ev13r3, epoch 1 |
| --- | --- | --- |
| validation loss | 10.756 (epoch 12) | 10.656 |
| stop score | 7.533 (epoch 15) | 7.437 |
| practice plays, chance of a push | 0.25 | 0.39 |
| the same, the newest frame still | 0.30 | 0.56 |

The reader's tokens differ from picture to picture (5% of their energy common
to all, effective rank 16). In the emulator's real waves, fairly drawn, on the
same ten seeds as epoch 15 above: moved 60% of the time (59%), alive 14.1 s
(9.6), drowned in 6 of 10 (9), damage 80 HP a job (32), 1.6 times the ground
painted; two kills again and still no eggs. Ten jobs cannot tell these apart
(sign-flip tests: p 0.34 for the time alive, 0.12 for the damage, 0.07 for the
paint), and the second ten were played on a newer build of the emulator.

## What its eye knew (25 December, the evening)

Mended, it still walks into the sea and past the enemies. Its weights and its
wiring are sound. The question was which part does not know better, and the
player's own films from the emulator can answer it, since the game's state was
recorded beside them: the same moments can be put to the policy, to its eye
alone, and to a small network that is *told* where everything is.

**The goal of training is not at fault.** A network of one hidden layer, taught
what the player does next by 44 minutes of play, on four films it never saw:

| told | water within 4 units: goes in | an enemy 5 to 20 degrees off: turned to within 1 s |
| --- | --- | --- |
| nothing but how the player moves | 0.18 | |
| what is on the screen now | 0.15 | 0.8 |
| everything round the player | 0.07 to 0.09 | 0.9 |
| *ev13r3, epoch 1* | *0.13* | *0.36* |
| *the player* | *0.05* | *1.0* |

So the water one walks into is mostly not on the screen: it was, some seconds
ago. And a new head and a new goal on ev13's frozen eye chose no better than
its own plans.

**The eye is.** Water or ground, an enemy or nothing, at a place of the
picture (the area under the curve, a linear reader of the trunk's cell there):

| | water | enemy |
| --- | --- | --- |
| where it is in the picture, alone | 0.65 | 0.76 |
| ev13r3's trunk, after 200 h of players' inputs | 0.80 | 0.93 |
| ImageNet's ResNet-18, which never saw the game | 0.82 | 0.92 |

What a player does next says too little about what the picture holds: imitation
had taught the trunk nothing about the scene.

**Nor does it remember.** Read with the last 0.2 s alone in place of the last 8,
ev13r3 points as well at where the player goes next (within 45 degrees at 0.53
of the moments, with the whole window 0.52). All that the longer window tells it
is whether the player had been standing (its push when they do not: 0.55, against
0.70). So a live game's first seconds, whose windows are shorter than any it
trained on, cost it nothing, and the water it saw a moment ago is lost on it.

**Lessons in seeing** (`policy/lessons.py`, `pixel_train --lessons`). The
emulator's games are filmed with the game's state (`agentzero.rl`), 723 of
them on 25 December, 10 h: the bot's play, ev13's own and that of November's
reinforcement learning runs.
Each training step reads 16 s of one and 24 single pictures of the last eight,
and learns from the state what is there. Nobody's inputs in them are imitated,
but the coach's (below).

- `PlacesHead` says what is at a place of the trunk's map: water, a lesser, a
  boss, an egg, the basket.
- `RoundHead` says what is round the player, 24 ways: water at six distances,
  enemies and eggs in three rings, the basket. It first read the whole window's
  transformer, which had to remember the water behind; since 26 December each
  picture draws a map of its own and those are laid over one another (below).
- `Told` adds what the head said to the state the plans are read from, zero at
  first: a run resumed with the lessons starts as it was.
- `wet_ahead` is the chance that each of its plans leads into the water by what
  the policy says itself. Live play takes it off the plan's score
  (`PixelLive.shun`; in the emulator `agentzero.rl.train --prior-shun 32`).

An eye taught by single pictures alone for 25 minutes knew water at a place at
0.92 (0.80) and which ways round the player lead into it at 0.87 (0.73), on
the player's films, which it never saw. A small network that hears only what
this eye says, now and up to 4 s ago, goes into the water 0.11 of the time.

**It has to choose by that itself.** The first attempt made the water a loss: a
plan cost as far as it got past the shore within a second (`into_water`). In
490 steps the plans went a third as deep into it, and were no use: told another
moment's map they did as well, and on the player's films they curled up on the
spot, which keeps out of the water too. The stick turned 52 degrees a frame (13
before, the player's 4.5), and the likeliest plan pointed within 45 degrees of
the player's way at 0.34 of the moments (0.52 before). No training loss showed
it, since the players' films looked as ever. So the run went back to its save,
`into_water` only measures now, and the plans stay as imitation made them. It
chooses among them by its own map. ev13r3's eight plans at 3,073 moments of the
player's films with water within 6 units:

| the plan taken | leads into the water | within 45 degrees of the player's way |
| --- | --- | --- |
| the best scored | 0.103 | 0.53 |
| the same, by the taught eye's map | 0.050 | 0.52 |
| the same, by the game's truth | 0.021 | 0.54 |

**What the lessons themselves had wrong** (mended in the night to 26 December):

- *The tide.* A row of the game's state names its wave's water level from the
  start of the countdown on, but high tide comes in over eight seconds of it
  (from 650 to 150 frames before GO). At 16% of the moments some way's answer
  was wrong. `lessons.waters` gives the water's real height.
- *What the stage hides.* 26% of the places asked about, and 36% of the enemies
  and eggs, stood behind something. `Terrain.hides` leaves them out.
- *What is behind the player* counted a tenth of what is on the screen. That is
  what the policy dies of (below), and nine in ten of the near enemies off the
  screen had been on it within the last eight seconds. It counts fully now.

**Ten games in the emulator** (ev13r3's epoch 1, the same ten seeds; the coach
is the bot that plays from the game's memory):

| | drowned | alive | kills | eggs |
| --- | --- | --- | --- | --- |
| as it is | 6 of 10 | 14.1 s | 0.2 | 0 |
| choosing by a taught eye's map | 3 of 10 | 19.0 s | 0.7 | 0 |
| the coach, 184 games | | 116.5 s | 33 | 4.1 |

What it does not do shows beside the player's own games and the coach's:

| | the player | the policy | the coach |
| --- | --- | --- | --- |
| hits taken a minute | 1.7 | 13 | 1.2 |
| the nearest enemy within 10 is behind it | 0.26 | 0.60 | 0.30 |
| firing, that enemy is within 15 degrees of the camera | 0.37 | 0.09 | 0.47 |
| the ink tank, on average | 0.67 | 0.20 | 0.80 |

It fires 63% of the time on an empty tank and swims to refill it 17%. On the
recordings its triggers are as frequent as the players': such states hardly
occur in them, so nothing there says what to do.

**The test controller lay flat.** The game holds the gyro against the
accelerometer, and the harness's stand-in never tilted: a pitch turned the
camera 0.9 to 1.2 degrees where a person's turns it 1.9, and the camera fell
back to level. The policy looked 13 to 1 degrees down, the player from 37 down
to 37 up. `rl/console.py`'s `Tilt` sends the reading that belongs to the turn.

**Whose hands to copy.** 5.8 h of the filmed games were played by the coach,
every command logged; `hands_of` makes them the same labels as a player's,
three presents after each command, when the picture shows it (`--hands coach`).
A copy of ev13r4 taught by them for 1,000 steps learnt its trigger (0.60 to
0.75, the area under the curve) and nothing of its camera: it turned to the
same side as the coach at 0.49 of the moments. Nor could a network told the
truth of the moment foresee it (0.55). The coach follows a route in its mind,
and a picture does not show that.

**The drill** (`rl/drill.py`) plays by what can be seen: face the nearest
Salmonid, fire with the reticle on it, back off from what is near along dry
ground, dive on an empty tank and, in peace, on a half-empty one; with nothing
near, fetch an egg in sight or take the one in hand to the basket and press A.
A first version without the eggs played nine games: 38.8 s alive, 10 kills,
2 drowned.

For any moment of any filmed game, whoever played it, `ahead` says what the
next two seconds should have been, the Salmonids moving as they did. So the
policy's own games teach it too, in the states it gets itself into, and no
game has to be played for the labels. The lessons grade the policy's plans by
them (`--hands drill`): the camera, ZR, ZL and A, and the stick where something
is near enough to keep away from or an egg or the basket is in sight. The rules
are silent about what the picture does not show: a Salmonid that the stage
hides farther than 8 units off, one that turns up only later, a basket out of
the view. They know the weapon in hand from the game's table and teach with the
30 of 70 that fire while ZR is held and reach far enough; the stage is still
one, Spawning Grounds.

They are basics, not good play. Held against real games over the next half
second (chance in brackets):

| | the player, 4 games | the coach, 20 games |
| --- | --- | --- |
| goes within 45 degrees of the rules' way | 0.38 (0.26) | 0.56 (0.25) |
| turns to the side the rules turn to | 0.69 (0.5) | 0.67 (0.5) |
| fills the tank where the rules dive, and elsewhere | 0.40, 0.18 | 0.37, 0.14 |

The player often goes past or around an enemy that the rules back off from. So
the recordings stay the larger part of the training and the rules' weight small.

**A trial** (the night to 26 December). A copy of ev13r4 learnt 2,000 steps from
the lessons alone, the rules' hands at full weight. Offline it had learnt them:
the way at 0.79 of the moments (0.47 before), ZR at 0.93, ZL at 0.98 (the area
under the curve). In ten games it lived 11.4 s (its start 3.3 s), 6 drowned (10)
and nobody was hit: it hardly fired. Three things were wrong.

- Its start was the run's weights of one step, not their running average, which
  is what every epoch is played with.
- With no recordings in its steps it forgot them: on the player's films its
  likeliest plan led into the water at 0.30 of the moments, the run's at 0.10.
- *Its map was dead in play.* It gave water within 5 units 0.08 where there was
  some and 0.08 where there was none, the run's own as well.

**The map is drawn from the picture** (`policy/around.py`). The trunk of that same
copy told water from ground at a place of the picture at 0.98. Which place that is,
as seen by the player, is geometry: the camera stands 6.2 units behind and above,
and its pitch says where the ground at any way and distance lies in the picture.
The transformer had only a few summed-up tokens to learn that from. Now it is
given:

- `Rays` reads the camera's pose off the rows of the trunk's map, looks at the
  cells where the ground (and what stands on it) must be at 24 ways and 11
  distances, and says what is there: a map of each picture.
- It also reads how the player stepped and the camera turned since the picture
  before. The trunk is not taught by that: what its own hands just did is what a
  policy copies instead of looking.
- `RoundHead` lays the maps of the window's 80 pictures over one another by those
  steps, so that water stays where it was after it has left the screen, and a small
  network makes of them what the policy is told.

What such a memory could tell at best, each picture's map and step taken from the
truth: the ways that lead to water within 5 units at 0.98 to 0.99, with steps wrong
by 30% at 0.95 to 0.97, the newest picture alone at 0.89 to 0.94.

**The eye's school** (half an hour, 26 December). The run stood still at step
15,590 while its encoder, the map and the memory learnt from the lessons alone, the
tokens the policy reads held to what they were (they moved by 0.3% of their
variance on the player's films). Which ways lead to water within 5 units, the area
under the curve on films it never learnt from:

| | the player's films | the coach's | its own games |
|---|---|---|---|
| before | 0.58 | 0.61 | 0.39 |
| after, all round | 0.88 | 0.81 | 0.91 |
| ahead / beside / behind | 0.89 / 0.90 / 0.78 | 0.89 / 0.78 / 0.77 | 0.99 / 0.93 / 0.95 |

**Ten games each**, the same seeds and the same policy but for its eye (what the old
map had told the plans was noise by now: in the last row it is left out, and the map
only chooses among them):

| | alive | drowned | kills a game | its map in play |
|---|---|---|---|---|
| the run's first epoch | 14.1 s | 6 | 0.2 | none |
| the trial above | 11.4 s | 6 | 0 | 0.48 |
| the taught eye | 14.6 s | 2 | 0.9 | 0.87 |
| the taught eye, the plans told nothing | 21.4 s | 4 | 2.1 | 0.90 |

Ten games tell a drowning that has become rare, not 15 seconds from 21.

**A second round for the enemies** (1,200 steps more) gained nothing. Its map points
to within 20 degrees of a Salmonid in sight within 10 units at 0.70 of the moments on
the player's films, and at 0.53 to one more than 25 degrees to a side. Twenty random
places a picture had taught it to tell a Salmonid from nothing, and of a picture's 920
cells nearly all show nothing, so every cell was asked (`spots_loss`): 0.69 and 0.54
after it, 0.66 and then 0.63 on the coach's films, and the cell surest of an enemy lay
on one in 0.69 of the pictures before and 0.71 after. Its labels were wrong (the next
section).

**How far the choice looks.** It looked a second ahead at 6 units a second and went
at 8 to 9. In three of those six drownings the policy took, step after step, a plan
that kept dry for that second, until none of the eight did; in the other three its map
gave the plans into the water low chances. How often a policy was in the water within
3 seconds, by how soon the path of the plan it had just taken met it at 8 units a
second (24,772 moments of 30 games):

| within | 0.8 s | 1 s | 1.25 s | 1.5 s | 1.75 s | 2 s | later |
|---|---|---|---|---|---|---|---|
| drowned | 0.64 | 0.36 | 0.23 | 0.14 | 0.08 | 0.02 | 0.01 |

So `wet_ahead` follows a plan's whole two seconds at that pace, each place for as
much as that risk (`RISK`), and the map counts twice what it did (`SHUN` 32). In the
last 4 to 1 seconds before those drownings a plan that met the water within 1.4 s was
taken at 0.27 of the moments; the longer look alone would have made that 0.16, with
the weight 0.07, and the best of the eight met it at 0.01. Ten games with the eye of
the second round and this choice: none drowned, 19.5 s alive, 1.3 kills a game (the
twenty games before drowned once a minute; none in these 195 s would be chance one
time in 26). What it dies of now is a Chum (eight games of the
ten): two hits in three come from off the screen, one within 3 units is aimed at for
an eighth of the time (the player: 0.28), and of the ink it shoots 0.13 goes towards
an enemy.

**The run goes on** from step 15,590 with that eye (its weights and their average both
become the school's; the lessons' heads begin their optimizer's state anew). The
lessons' pull on the trunk, the length of their gradient, was 21 against the
recordings' 3 at a weight of 1: they count 0.2 now, as much as the recordings, and the
rules' hands 0.3, on the transformer and the plans as much as the recordings too.

```bash
# The truth of every filmed game under runs/rl (a minute), then a run with it
python -m agentzero.policy.lessons make --runs runs/rl --terrain STAGE.npz --out runs/lessons
python -m agentzero.policy.pixel_train ... --resume --lessons runs/lessons --lesson-weight 0.2 --hands-weight 0.3
```

`agentzero.rl.train --prior CHECKPOINT --coach drill --coach-grid STAGE.npz`
films games the two share, the policy 1 to 5 seconds at a time and the rules 4
to 8; `--policy-seconds 0 0 --coach-seconds 999 999` has the rules play alone.

## What it was told was wrong (26 December, the morning)

The cells surest of an enemy where the truth had none, cut out of the held-back
films to one scale, were often on one. Two things were wrong with the lessons.

**When.** A picture of a film had been given the row of the game's state with its
number. The rows run ahead of the pictures, by as many presents as the emulator's and
the encoder's queues held that day:

| presents ahead | 0 | 1 | 2 | 3 | 4 | 5 |
|---|---|---|---|---|---|---|
| films | 8 | 153 | 286 | 275 | 114 | 12 |

A flick turns the camera 400 degrees a second, so everything lay up to 30 degrees
from where the picture showed it, the step's truth with it. How far one picture has
shifted from the last does not tell which rows belong to them; `agreement` does: each
picture's upper part is foretold from the one before it by the camera's turn between
two rows, at every delay from -8 to 2, and the delay whose rows foretell best is the
film's (they correlate at 0.46 to 0.51 at the right one, 0.10 to 0.17 with none).

**What.** An enemy had been a circle round its middle: the face of a Cohock, the rim
of a Slammin' Lid and all of a Stinger but its foot counted as nothing, which the
trunk was then taught to say. `FIGURES` gives each kind the ellipses it fills, and
which of them are always there; what the stage, the water or the player's own figure
may hide need not be told. All were measured on pictures cut out to one scale
(a Steel Eel's body lies on the points the state has of it).

The eye alone then learnt 5,000 steps of 88 pictures from them, an hour, the tokens
that the policy reads held to what they were on films and recordings (they moved by
0.2% of their variance). On the 28 held-back films, the average precision of its cells
and the share found where 8 in 10 of what it says are real:

| | lessers | within 5, 10, 20, 60 units | bosses | within 5, 10, 20, 60 units |
|---|---|---|---|---|
| before | 0.50 | 0.48, 0.50, 0.31, 0.14 | 0.25 | 0.03, 0.02, 0.02, 0.07 |
| after | 0.61 | 0.65, 0.66, 0.53, 0.34 | 0.53 | 0.59, 0.33, 0.37, 0.13 |

**How far the camera turned** was the memory's weakest part. The maps of a window are
laid over one another by the steps the trunk's cells tell, 16 pixels wide each: turns
of 20 to 40 degrees in a tenth of a second were 12 degrees off in the middle case, and
every map from before such a turn lay askew. `turns` measures them on the pictures. The
camera swings round the player, so a picture's near things move less than its far ones
and a plain shift finds three quarters of the turn; on the ground round the player,
unrolled over way and distance, a turn is one shift for all of it. `Turned` reads the
correlations over that shift and sets the cells' step right: 5 degrees off for the
same turns, with the errors of both on the true steps the water behind the player at
0.73 and 0.80 (average precision; 0.87 with no error).

## What it did with what it knew (26 December, the forenoon)

Ten games each with the same seeds, the policy's hands taught on that eye:

| | alive | kills |
|---|---|---|
| its own map | 20.1 s | 1.5 |
| the game's own memory in place of its map | 31.5 s | 4.2 |
| the rules that taught it | 50.8 s | 14.9 |

So half of what is missing is not the eye's. Four things were found by comparing the
two at the same moments.

**The tide.** Four of the ten drowned in the countdown, on a beach that was dry and
about to be taken. The maps' water is now what will be wet three seconds on (`SOON`),
the rules leave such a place first of all, and a share of the recordings' windows is
cut as short as a game's first eight seconds are (`--short`).

**The aim.** With a target in reach the reticle lay on it 0.11 of the time, the rules'
0.56. The map says which way a Salmonid is to 15 degrees; told only that, the plans
went on turning as the camera already turned (0.27 of the way within five frames when
it turned that way, 0.14 from rest, 0.09 when it turned away). `Mark` has the eye say
which Salmonid in the picture the rules would face and where on the screen to aim at
it, geometry makes a turn of that, and the hands are told it: 0.29, 0.28 and 0.19, the
rules 0.29. Their turn is taught to all eight plans. The nearest alone had learnt it,
and the plans had shared the aims out among them.

**The trigger.** A press as likely as 0.7 was taken up after 0.4 seconds (`FairDraws`
draws a chance over ten frames), so it fired in 0.54 of the moments its reticle lay on
one, the rules in 0.92. `--prior-sure 0.6` does at once, and keeps up, what is likelier
than that.

**The way out.** In 1,312 held-back moments of danger, the true map told, the
plan it took went where the rules would (within 45 degrees) in 0.44, and one of the
eight nearly always did (0.99). The scores say which plan is nearest to the next two
seconds of a player, which is mostly a matter of what comes after the first of them,
and they come from the state by one matrix, which cannot look up what lies the way a
plan goes. Taught with the true map for 1,200 steps, on moments of games held back:

| what chooses | where the rules go | danger there |
|---|---|---|
| the scores | 0.46 | 2.4 |
| the nearest plan judged by its first half second | 0.46 | 2.4 |
| and a network that reads the map along each plan | 0.56 | 2.0 |
| `WayHead`: asked which of the 24 ways to go | 0.72 | 1.7 |
| the scores and what it gives each plan's way | 0.69 | 1.7 |
| the rules | 1 | 1.1 |

(Danger is `drill.danger`: how near the Salmonids would come, and how deep that leads
into what comes down; standing still 4.0, any way 3.2.) Told the policy's state as well it did worse (0.64): it learnt
the films' habits. The water a plan leads to counts within 1.1 seconds now, not 1.9.

## What its teacher knew and it could not (26 December, noon)

The next ones, ten games each with the same seeds (seconds with their standard error):

| | alive | kills | drowned |
|---|---|---|---|
| the run's first epoch (`ev13r3`) | 14.1 s | 0.2 | 6 |
| what the section before taught (`s8`) | 24.0 ± 4.9 s | 2.9 | 0 |
| the same with the game's own memory for its eye | 26.8 ± 7.4 s | 5.1 | 0 |
| taught on from its own games, twice (`s10`) | 27.3 ± 6.4 s | 3.1 | 1 |
| hands of the labels below, the game's own memory for their eye | 44.0 ± 9.2 s | 9.3 | 0 |
| and taught with the camera swung aside, on the eye of `s10` | 26.5 ± 5.0 s | 6.2 | 0 |
| the rules, which know of all | 50.8 ± 9.2 s | 14.9 | 0 |
| the rules, which know of those a player can | 48.9 ± 9.1 s | 10.6 | 1 |

With a perfect eye the hands had been no better than with their own, so the hands were at
fault, or what they were taught.

**The label turned to those it could not see.** The rules turned to the nearest Salmonid
there was. In 46% of the moments with one in the picture that was another, behind the
player or behind the stage, and nothing the policy sees tells of it: it learnt the middle
of the two. `Sight` says now whom a player can know of: who is in the picture and not
behind the stage, who was within the last three seconds (`IN_MIND`), and one that has just
struck from close by. With nobody known the rules look round. They play as well so.

**What the map did not say.** On 1,312 held-back moments of danger, a head taught which way
to go from the true map alone:

| the map says | goes where the rules go | danger there |
|---|---|---|
| the water, the Salmonids, the basket | 0.71 | 1.76 |
| and how far each way is open | 0.75 | 1.56 |
| and what comes down there | 0.82 | 1.14 |
| the rules | 1 | 1.1 |

So each way has 8 more answers: whether it is shut (`SHUT`) and whether something comes down
on it (`FALLS`: missiles, bombs, a Steel Eel's showers) within 1.5, 3, 5 and 8 units.

**The stick was let go.** Plans are means, and the middle of two pushes is a short one: the
stick was full 0.60 of the time, the rules' always. A push that is meant (`StickSmoother`'s
`turns`) is now a full one, and turns instead of shrinking: 0.99.

**Close to its target the aim came no closer.** Asked 30 times a second about a Salmonid that
stands still, with a picture two frames old (`aimloop.py`, offline), the hands were within 5
degrees of it in 0.18 of the moments a second and a half later, the rules in all: they went by
the rest of the state as much as by the mark, and an error of two degrees cost them little.
`swung` teaches four in five of these moments as they would be with the camera swung aside,
and the first ten frames of a plan's turn are graded to a pixel (`AIM_FINE`): 0.78. In play,
on the old eye, the reticle lay on a target in reach twice as often (0.24 of the time for
0.12), and it killed twice as many. It lived no longer.

**What keeps it from dodging is the map.** Of 386 held-back moments with a Salmonid within 5
units the way it says to go is right in 0.46 by its own map, 0.66 by the true one; with the
true bosses alone 0.60, the true water alone 0.50, the true lessers alone 0.45. Of all
moments (0.61, and 0.69) it is the basket it misses (0.68 with that alone): it does not
recognize the place it is at. And the plan it then takes goes that way less often than it
says, 0.35 by its own map. The scores are taught the next two seconds; `--prior-heed 3` counts
the way three times and makes that 0.43 (by the true map 0.62 and 0.71).
