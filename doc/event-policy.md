# Event policy

This page covers the event policy, ev1, which predicts when ZR and the
movement start and stop rather than each frame's action: its design, how it
plays, what it scored against the frame policies, and five lessons from VPT
and the Counter-Strike agent built as options of its successors.
[findings.md](findings.md) has the verdicts of the experiments that followed,
ev3 to ev8.

The frame policies ([playing.md](playing.md)) predict each frame's action, which a persistent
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

## How it plays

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

## Training and scoring it

```bash
D=~/DropboxRemote/SalmonRun/Dataset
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

## What it scored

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

## Lessons from VPT and the Counter-Strike agent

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
