# Gate 1: perception

A policy cannot learn to look up at a Steelhead's bomb, dodge a Scrapper or
carry eggs to the basket until perception provably sees those things. ev1's
object slots saw 0 to 6% of the Salmonids you boxed, and emptying them moved
its AUCs by 0.005 at most: nothing it decided rested on them. Gate 1 asks
two things before anything is built on perception again:

- **G1a, detection.** The detector (D-FINE-S, `src/agentzero/detect/`) finds
  each class a decision turns on, in sessions and videos it never saw, well
  enough for that decision (the table below).
- **G1b, read-back.** Whatever the policy reads (its input representation)
  still carries each class's presence and position, by a probe, and the
  policy uses it, by an ablation.

G1a is about the eyes, G1b about the wiring between the eyes and the
decisions. ev1 would have failed G1b's probe at once.

## The held-out sets

Held out the way the policies are held out, so that G1b can be read on the
same frames:

| Set | What |
|---|---|
| Your held-out sessions | `splits.json`'s 9 `val` sessions (27 and 30 September) and the two sessions whose boxes the detector holds out (2026-09-25_13-06-16 at 360p, 11-26-22) |
| Azu's held-out videos | a7UaqbyTfiI, wq-8vgDmcig (the encoder's and the event policy's validation videos) |
| Azu's test video | KD6OO2oZyxA, which nothing has trained on |

Nothing of these trains the detector: not their boxes, not their pseudo-boxes
(`agentzero.detect.pseudo.held_out_sources`).

**Truth: only boxes people made or checked** (`agentzero.detect.gate`):
your boxes of the two held-out sessions (45 frames), and the check pages'
frames (`agentzero.detect.verified`): every box you did not tick wrong, a
box your note gives another class, every click on a thing that had no box
(SAM 2 turns it into a box). A class your note says was missed and you did
not click is *unlabeled* on that frame: its detections there count neither
way. The pseudo-boxes of the held-out frames are no truth: on the first
check page the detector's Scrappers were 5 of 21 right and its Steelheads 2
of 8 where the pseudo-boxes, with every other thing an ignore region, had
put them at 0.78 and 0.89 AP50.

**A verdict needs truth.** A class is scored only with at least 20 held-out
boxes from at least 3 held-out sessions or videos; below that it is
*unmeasured*, which fails the gate (no evidence is not a pass).

## G1a: what each decision needs

Each target is the recall at precision 0.8 (R@P80: one detection in five
false) on the held-out sets, IoU 0.5, with held-out AP50 beside it as the
curve's summary. Why these numbers:

1. **The decision window.** The event policy reads what it sees at 10 Hz
   (the state encoder and its slots take every third frame) and starts an
   action 4 frames (0.13 s) ahead; a person reacts to what appears in about
   a quarter of a second. A thing a decision turns on must be seen in at
   least one of the last 3 perception steps (0.3 s). At a per-frame recall
   of 0.7 that happens 97% of the time if misses were independent, at 0.5
   88%, at 0.3 66%. Misses of one object in consecutive frames are not
   independent (the same angle, the same blur), so 0.7 is a floor for what
   must not be missed.
2. **False alarms.** A policy that reads several frames can discount a
   one-frame false bomb, not a steady one: precision 0.8 is the operating
   point every target is read at.
3. **What fails.** ev1's slots matched 0 to 6% of your boxed Salmonids and
   their ablation moved nothing
   ([doc/event-policy.md](../../doc/event-policy.md)): recall that low is
   nothing to a policy.
4. **Size.** Lesser Salmonids are small (your boxes: Snatcher 32 x 56
   pixels at 720p, Chum 63 x 91, Cohock 88 x 107, golden egg 71 x 72;
   the bosses' pseudo-boxes 100 to 260), and they come in groups: where
   the crowd is survives single misses, so their bar is lower.
5. **Your word.** The Drizzler's torpedo is "a very high priority target".

| Class | The decision | R@P80 | AP50 |
|---|---|---|---|
| **Aimed at: bosses and their weak points** | | | |
| steelhead, and its bomb (no class yet) | look up, shoot the bomb before it bursts | 0.7 | 0.6 |
| flyfish (the boxes are its launchers) | shoot into the open launchers | 0.7 | 0.6 |
| stinger (the stack of pots) | shoot the stack from the side | 0.7 | 0.6 |
| drizzler | wait for it to open, shoot inside | 0.7 | 0.6 |
| drizzler_torpedo | shoot it in flight, before it rains | 0.7 | 0.6 |
| scrapper, and its back (no class yet) | get behind it, or splat its front to stun it | 0.7 | 0.6 |
| maws, and its mouth (no class yet) | step off the mark, throw a bomb into the mouth | 0.6 | 0.5 |
| steel_eel (its head and driver) | shoot the driver from the side | 0.7 | 0.6 |
| big_shot, big_shot_cannon | shoot the Big Shot; man its cannon | 0.6 / 0.8 | 0.5 / 0.7 |
| fish_stick (its pillar) | climb the pillar, shoot up | 0.6 | 0.5 |
| flipper_flopper | paint the ring it dives into | 0.6 | 0.5 |
| slammin_lid | shoot it while it lifts | 0.6 | 0.5 |
| griller | shoot its back | 0.6 | 0.5 |
| mudmouth, gold_mudmouth | throw a bomb into its mouth | 0.6 | 0.5 |
| goldie | chase it while it carries eggs | 0.7 | 0.6 |
| **Weak points: a class each, boxed only while it shows** | | | |
| steelhead_bomb (the green region on its head) | shoot it in the 1.1 s it shows | 0.7 | 0.6 |
| scrapper_driver (the Salmonid at its back) | shoot it while its back is turned | 0.7 | 0.6 |
| steel_eel_driver (the Salmonid at its tail) | shoot it from the side | 0.7 | 0.6 |
| drizzler_inside (the Salmonid in the open umbrella) | shoot inside while it is open | 0.7 | 0.6 |
| stinger_pot | shoot the pots | 0.7 | 0.6 |
| flyfish_hatch (an open launcher hatch) | throw a bomb in while it is open | 0.7 | 0.6 |
| maws_mouth | throw a bomb in while it surfaces | 0.6 | 0.5 |
| **Eggs** | | | |
| golden_egg | pick it up, steal it back | 0.7 | 0.6 |
| basket | carry eggs to it, stay near it | 0.9 | 0.8 |
| **The crew** | | | |
| player (teammates) | follow, cover, pass eggs | 0.7 | 0.6 |
| dead_player | revive | 0.7 | 0.6 |
| **Lesser Salmonids** | | | |
| snatcher | splat it before it steals an egg | 0.6 | 0.5 |
| smallfry, chum, cohock | clear the way; do not stand next to a Cohock | 0.5 | 0.4 |

The King Salmonids, Chinook and the Mothership wait until the policy plays
past the tutorial.

A weak point is a class of its own, not a part of its boss's box: its box
is there only while it shows (the hatch open, the umbrella open, the bomb
up, the back turned), so its presence beside its boss is whether it shows,
and G1b reads it back as such. drizzler_torpedo is already a class; the
other seven join the studio's class list (procon-rs `STARTER_CLASSES`,
append only) when their labels come.

## G1b: the read-back test

Let R be what the policy reads at each 10 Hz step (for the event policy: the
encoder's state, the object slots or detector tokens, the HUD; never its own
actions, gate 0).

**Probe.** On the held-out sets above, at every step, the targets are what
the detector reports at its operating point (precision 0.8), per class:
whether one is on screen, the nearest one's offset from the crosshair (right
and down, in half screens) and its size. Linear probes on frozen R, fit on
the training split's steps, must read back each class that passed G1a with

- presence AUC at least 0.9, and
- the nearest one's offset within 0.1 half screens (median absolute error)
  on the steps where it is present,

and beat the same probe on R without the picture (the HUD and time alone),
with 90% intervals from 30 s blocks clear of it (`event_compare`'s blocks).
The detector's own outputs are the probe's targets because G1a has measured
them against the truth: the chain is truth to detector (G1a), detector to R
(G1b). The README's signals without names, where the crosshair goes in the
next 0.5 s and where the player moves in the next 1 s, are probed the same
way.

**Ablation.** Take class c out of R (zero its slots or tokens; where R has
no part of its own, project out the probe's direction for c). On the steps
where c is within 0.25 half screens of the crosshair the policy's start
AUC (ZR's, the movement's) must move, the interval clear of 0; on the steps
without c it must move less than the spread between seeds. Taking c out has
to change the decisions near c, and only there.

## The labels

**Your boxes** (`Annotations/<session>/<segment>.objects.jsonl`, `by: user`;
the model boxes still waiting are painted out and ignored). 2,346 boxes on
482 frames, 437 of them from 15 seconds of one Smokeyard job:

| Class | Training (2026-09-27_15-20-03) | Held out (2026-09-25_13-06-16, 11-26-22) |
|---|---|---|
| player | 556 | 13 |
| golden_egg | 561 | 7 |
| cohock | 403 | 7 |
| chum | 337 | 30 |
| goldie | 266 | 0 |
| snatcher | 106 | 2 |
| smallfry | 0 | 30 |
| stinger | 0 | 20 |
| slammin_lid | 0 | 6 |
| scrapper, steel_eel | 0 | 1 each |

**Pseudo-boxes** (`agentzero.detect.pseudo`): round 5b's names over the
relaxed pass's masks. The crops say what they are worth. Rounds 1 to 3 named
clusters of 448 x 252 crops and mostly label parts: of the 33 boxes you drew
on the 7 pass frames that overlap your labeled ones, 6 golden eggs and 2
players had a pseudo-box of their class (IoU 0.5 or more), no Chum, Cohock,
Goldie, Snatcher or Stinger did, and none of the 14 Chum, Cohock and
Snatcher pseudo-boxes there lay on one of yours (they were a Cohock's hat,
the egg on a back, a Brella's canopy). Round 1's "Fish Stick" is the
stages' wooden posts and its "golden egg" holds the stream overlays' player
icons. So only round 5b's groups label (its sub-groups were named on 720p
crops), at similarity 0.74 or more to their sub-group's centre: on crops
checked by eye (Steelhead, Scrapper, Drizzler, Maws) the 29 wrong masks lay
at 0.51 to 0.90 (median 0.70), the 49 right ones at 0.60 to 0.89 (median
0.78), and 0.74 keeps 84% of the right ones and 21% of the wrong.

Each frame needs a label other than the own character (each frame read
costs about 6 MB of Dropbox reads; the own character is on every frame at
the same place). 1,115 frames, decoded once at 720p into
`runs/agentone/perception/data` (206 MB), 32 ignore regions a frame on
average:

| Class | What the box holds | Training | Held out | Checked by eye: right class / box right |
|---|---|---|---|---|
| scrapper | the front plate | 251 | 84 | 22 / 17 of 24 |
| steel_eel | its head and driver, else a body segment | 154 | 80 | 17 / 7 of 24 |
| big_shot_cannon | the yellow cannon (without its dark base) | 140 | 42 | 24 / 22 of 24 |
| steelhead | the body (helmet and glass), not the bomb | 85 | 32 | 23 / 21 of 24 |
| flyfish | the launchers | 66 | 51 | 20 / 20 of 24 |
| griller | the lid, or the lid and the dripping body | 53 | 11 | 24 / 10 of 24 |
| player | the own character from behind, or only its weapon | 40 | 23 | 24 / 16 of 24 |
| stinger | the stack of pots | 39 | 14 | 24 / 24 of 24 |
| basket | the basket, any side | 33 | 9 | 23 / 20 of 24 |
| drizzler | the dome | 28 | 14 | 20 / 18 of 24 |
| flipper_flopper | the diving fish | 12 | 12 | 22 / 22 of 24 |
| slammin_lid | the lid | 10 | 9 | 19 / 19 of 19 |
| mudmouth | rising teal or yellow fish (yellow may be Gold Mudmouths) | 6 | 10 | 10 / 7 of 16 |
| maws | the rising pink mouth | 7 | 2 | 5 / 5 of 9 |
| fish_stick | its pillar | 6 | 1 | 7 / 7 of 7 |

The check: 24 random labels a class (all where fewer), round 5b's 720p
crops, judged by the perception agent: "box right" when the box holds the
object or the part the class's boxes consistently hold (second column);
verdicts per crop in `runs/agentone/perception/pseudo-check.json`. No
pseudo-boxes: golden_egg, goldie, smallfry, chum, cohock, snatcher,
dead_player, big_shot, drizzler_torpedo, gold_mudmouth, the Kings.

## Status (7 October): larger detectors, the tracker

**What changed in the scoring.** A frame of your boxes now counts only the
classes boxed on it (`gate.boxed_only`): the held-out sessions were boxed
an object at a time with Follow, so the frames after a prompt hold the
followed objects and nothing else (2026-09-25_13-06-16's frames 2251 to
2280 box its Stinger alone, with golden eggs, players and a Slammin' Lid in
the picture). Before, every correct box of an unboxed thing there counted
as wrong: det-b's precision at score 0.5 read 0.40, and 0.60 now. Beside
R@P80 and AP50 the gate reads each class's precision and recall at the
score a detector ships with (0.5) and times it frame by frame
(`gate.py --threshold --speed`).

**Larger detectors** (`ag1-perc-det-l`, `-x` on win11): det-b's labels and
recipe, the model D-FINE-L (31M parameters) or D-FINE-X (62M) from
Objects365/COCO, the backbone at a tenth of the learning rate, 60 epochs.
On the checked boxes, precision / recall at score 0.5 (right of found):

| Class | Checked boxes (sources) | Measured | det-b (S) | D-FINE-L | D-FINE-X | D-FINE-X R@P80 / AP50 |
|---|---|---|---|---|---|---|
| chum | 32 (4) | yes | 1.00 / 0.03 (1/1) | 0.80 / 0.12 (4/5) | – / 0.00 (0/0) | 0.00 / 0.07 |
| smallfry | 30 (2) | no | – / 0 | – / 0 | – / 0 | 0 / 0 |
| steel_eel | 28 (5) | yes | 0.82 / 0.32 (9/11) | 0.89 / 0.29 (8/9) | 0.92 / 0.39 (11/12) | 0.43 / 0.50 |
| player | 23 (7) | yes | 0.41 / 0.48 (11/27) | 0.43 / 0.43 (10/23) | 0.56 / 0.43 (10/18) | 0.22 / 0.38 |
| stinger | 22 (3) | yes | 0.75 / 0.14 (3/4) | 1.00 / 0.18 (4/4) | 1.00 / 0.18 (4/4) | 0.23 / 0.32 |
| basket | 17 (5) | no | 0.75 / 0.35 (6/8) | 0.60 / 0.35 (6/10) | 1.00 / 0.35 (6/6) | 0.59 / 0.69 |
| flyfish | 12 (4) | no | 0.71 / 0.42 (5/7) | 0.67 / 0.50 (6/9) | 0.83 / 0.42 (5/6) | 0.67 / 0.73 |
| golden_egg | 12 (5) | no | 0.46 / 0.50 (6/13) | 0.31 / 0.33 (4/13) | 0.50 / 0.50 (6/12) | 0.00 / 0.37 |
| cohock | 8 (3) | no | 0.25 / 0.12 (1/4) | 0.50 / 0.12 (1/2) | 0.20 / 0.12 (1/5) | 0.12 / 0.19 |
| slammin_lid, griller | 7 (3), 7 (2) | no | 0.50 / 0.14, 0.67 / 0.29 | 1.00 / 0.14, 0.67 / 0.29 | 1.00 / 0.14, 1.00 / 0.29 | |
| scrapper, big_shot_cannon | 6 (4), 6 (3) | no | 0.50 / 0.50, 1.00 / 0.67 | 1.00 / 0.33, 1.00 / 0.50 | 0.50 / 0.33, 1.00 / 0.50 | |
| **all classes** | 220 | | **0.60 / 0.25** (56/94) | **0.62 / 0.25** (54/87) | **0.71 / 0.25** (54/76) | |

All of them at other scores (precision / recall): det-b 0.42 / 0.36 at
0.3, 0.52 / 0.31 at 0.4, 0.63 / 0.21 at 0.6; D-FINE-X 0.58 / 0.28, 0.67 /
0.27 and 0.76 / 0.23. Still 0 of 32 classes pass, 4 fail, 28 unmeasured.

- **D-FINE-X is the detector**: a third fewer wrong boxes than det-b at
  every score for the same recall, and fast enough: 34.5 ms a frame (29 Hz)
  on the 4070 SUPER beside the other jobs, 20 ms of GPU kernels (14 ms in
  bfloat16), against det-b's 4.5 ms of kernels. The policy's 10 Hz leaves
  room.
- **Size buys precision, not recall.** A quarter of the checked boxes are
  found by every model. What none finds has no labels: Smallfry (30 of the
  220, none trained), Chums at 360p (32; trained on one Smokeyard clip at
  720p), golden eggs and players off that clip. That is the sheets' work.
- **Labels without a sheet** (`pseudo named`): det-b's golden eggs and
  baskets on the pseudo frames that cover a mask you named so are right on
  20 and 22 of 24 crops (by eye; two eggs in one box are left out by their
  shape); D-FINE-L's give 203 eggs and 97 baskets
  (`runs/agentone/perception/data-c`). Chums, Cohocks and players from the
  named masks are about half right (the names of rounds 1 to 3 hold their
  parts), so they stay out. **det-c** (`ag1-perc-det-c`: D-FINE-X with
  them, 40 epochs) reads 0.60 / 0.28 at 0.5 (62 of 103 right): golden eggs
  6 right and 18 wrong (D-FINE-X 6 and 6), Chums 9 of 32 found (D-FINE-X
  none), baskets 8 of 11 right. The "wrong" eggs are mostly eggs: on the
  three frames looked at (KD6OO2oZyxA at 6951 s, 2026-09-30_18-57-15's
  2800, 19-55-42's 3160) they lie on golden eggs the first check page
  never boxed (it took no clicks, and its notes name missed eggs on a few
  frames only). So precision on the first page's frames reads low for any
  detector that finds what det-a missed, and the Chums show how far one
  run's per-class numbers move on a few dozen boxes from one session. The
  second check page, whose clicks box what was missed, is the fair truth.

**Follow's tracker** (`agentzero.track.compare`, `ag1-track-sizes`,
`ag1-track-fit`). The labelled tracks are your boxes with Follow's ids: 88
objects on the two labelled sessions, each followed from the box you drew,
up to 3 s. 2,066 of the 2,229 boxes on the 15-second clip are Follow's own
(SAM 2.1 tiny's, accepted unchanged), so they say nothing about tiny; the
truth is the 70 boxes you drew or moved after a prompt. IoU with them
(mean, and the share at 0.75 or more, which needs no correction):

| SAM 2.1 | 15-20-03 (43 boxes) | 13-06-16 (27) | Peak GPU | Load |
|---|---|---|---|---|
| tiny | 0.44, 14% | 0.67, 30% | 0.54 GiB | 5 s |
| small | 0.51, 23% | 0.71, 48% | 0.56 GiB | 17 s |
| base+ | 0.43, 16% | 0.70, 44% | 0.62 GiB | 14 s |
| large | 0.42, 12% | 0.69, 41% | 0.89 GiB | 28 s |
| tiny, the drawn margins kept | 0.48, 30% | 0.69, 37% | | |

No size is clearly better, so tiny stays the default (`--model` picks
another through `[inspect] tracker_command`). By eye, what you corrected
is the box's extent, not which object it follows: a Goldie half under ink
(the mask holds the head, your box the whole fish), a player's weapon or a
hit effect taken in or left out, golden eggs swapping in a pile. `--fit
prompt` keeps the margins your box had around SAM 2's mask on the prompted
frame, and helps where the mask holds part of the thing (the Goldie: IoU
0.46 to 0.73 becomes 0.69 to 0.91) and hurts where the mask grows on its
own; over 70 boxes it is within the noise, so it is an option, not the
default. Speeds were measured on a GPU the other jobs kept busy (150 to
290 ms a frame for every size); the tracker falls back to the CPU the same
way at every size.

**A fourth sheet** (`runs/agentone/perception/selfcheck2/selfcheck-2.html`,
30 cards, saves `selfcheck-2.json`): D-FINE-L's boxes of the bosses and the
basket on your training sessions and 133 of Azu's training jobs (1 Hz),
grouped by how they look, no job and class the first self-check sheet
shows. Yes or no a card as before, and a click marks one picture wrong: a
yes keeps the rest of the group as labels, a no keeps the pictures you left
unmarked, and every marked picture teaches its class what it is not.

## Status (6 October): checked boxes only

| Class | Target R@P80 / AP50 | det-a | det-b | Checked boxes (sources) | Verdict (det-b) |
|---|---|---|---|---|---|
| steel_eel | 0.7 / 0.6 | 0.25 / 0.57 | 0.43 / 0.51 | 28 (5) | fail |
| player | 0.7 / 0.6 | 0.04 / 0.29 | 0.17 / 0.27 | 23 (7) | fail |
| stinger | 0.7 / 0.6 | 0.18 / 0.34 | 0.14 / 0.21 | 22 (3) | fail |
| chum | 0.5 / 0.4 | 0.06 / 0.08 | 0.03 / 0.09 | 32 (4) | fail |
| basket | 0.9 / 0.8 | 0.59 / 0.79 | 0.23 / 0.61 | 17 (5) | unmeasured |
| flyfish | 0.7 / 0.6 | 0.92 / 0.92 | 0.25 / 0.73 | 12 (4) | unmeasured |
| golden_egg | 0.7 / 0.6 | 0.42 / 0.43 | 0.17 / 0.33 | 12 (5) | unmeasured |
| cohock | 0.5 / 0.4 | 0.12 / 0.13 | 0.12 / 0.15 | 8 (3) | unmeasured |
| griller, slammin_lid | 0.6 / 0.5 | 0.14 / 0.50, 0.14 / 0.15 | 0.14 / 0.43, 0.14 / 0.17 | 7 (2), 7 (3) | unmeasured |
| scrapper, big_shot_cannon | | 0.33 / 0.53, 0.33 / 0.61 | 0.33 / 0.50, 0.17 / 0.53 | 6 (4), 6 (3) | unmeasured |
| smallfry | 0.5 / 0.4 | 0 / 0 | 0 / 0 | 30 (2) | unmeasured |
| the rest (steelhead 2, drizzler 3, fish_stick 2, snatcher 2, flipper_flopper 1; none of maws, mudmouth, goldie, dead_player, big_shot, drizzler_torpedo, the weak points) | | | | | unmeasured |

0 of 32 classes pass, 4 fail, 28 cannot be measured yet. The checked
frames are 30 of the first check page (picked from det-a's boxes, so a
detector that finds what det-a missed is counted wrong there: det-b's
drops are partly that) and 45 of your boxes; the second check page
(below) is for the classes without enough.

**What the check page said** (det-a, boxes at 0.4 or more, 152 boxes on
30 frames): 98 right. By class: golden eggs 5 of 5, players 10 of 11,
baskets 17 of 19, Flyfish 12 of 14, Grillers 7 of 7, Steel Eels 27 of 40,
Big Shot cannons 6 of 12, Steelheads 2 of 8, Scrappers 5 of 21 (on stage
crates and Chums). Missed: golden eggs on 6 frames ("a whole bunch" on
one), a Drizzler, a Mudmouth, a Scrapper, a teammate.

**det-b** (`ag1-perc-det-b`, 60 epochs on win11): det-a's recipe with
(1) ignore regions that spare only the classes their thing may be (a Chum
nobody boxed spares chum, not steelhead: sparing every class let the
bosses' classes spread over the lesser Salmonids and the crates); (2) the
Maws' pseudo-boxes out (you found the detector's Maws were none); (3) the
detector's own boxes at 0.6 or more of lesser Salmonids, eggs and players
on the pseudo frames as labels (56 eggs, 176 players, 28 Cohocks, 6
Chums). On the checked boxes it is no better: the eggs, players and lesser
Salmonids still come from one 15-second clip, and the checked frames are
too few to tell two models apart (one to five boxes a class for most). The
ignore-region ablation (`ag1-perc-det-noign`, every pseudo frame's thing
learned as background): on the pseudo-boxes 0.64 / 0.70 / 0.04 mAP50 (your
sessions, Azu's videos, your boxes) against det-a's 0.69 / 0.77 / 0.11.

**Three sheets for you** (each at most 30 cards):

1. `runs/agentone/perception/check-2.html`: 30 held-out frames picked for
   the classes that cannot be measured (Goldies, Drizzlers, Steelheads,
   Snatchers, Mudmouths, Maws, Big Shots, Slammin' Lids, Grillers,
   Flipper-Floppers, Fish Sticks), det-b's boxes at 0.35 or more (215).
   Tick what is wrong, and now click on a thing with no box (its class
   picked beside the picture): a click becomes a checked box. Save writes
   `perception-check-2.json`.
2. `runs/agentone/perception/selfcheck/selfcheck.html`: 28 groups of det-a's
   boxes of Chums, Cohocks, Snatchers, golden eggs, Goldies and players on
   your training sessions and Azu's training jobs (on many stages), yes or
   no a group; a yes makes its boxes labels. Save writes `selfcheck.json`.
3. `runs/agentone/perception/dense/sheet-7d.html`: the weak points (below).

## Earlier: the pseudo-boxes as truth (2 October, superseded)

`ag1-perc-det` (win11, 45 min): D-FINE-S from Objects365/COCO on your 437
training frames and the 805 pseudo-boxes' training frames, ignore regions
on, 60 epochs, 640 x 640. Read at its last epoch (no epoch picked on the
held-out sets), `runs/agentone/perception/det-a/last`. Each cell is R@P80 /
AP50 (held-out boxes):

| Class | Target | Your sessions | Azu held out | Your boxes | All held out | Verdict |
|---|---|---|---|---|---|---|
| steelhead (body) | 0.7 / 0.6 | 0.90 / 0.93 (21) | 0.73 / 0.92 (11) | – | 0.84 / 0.89 (32, 10 sources) | **pass** |
| scrapper (front plate) | 0.7 / 0.6 | 0.79 / 0.85 (66) | 0.67 / 0.77 (18) | 0 / 0 (1) | 0.68 / 0.78 (85, 13) | fail, just |
| flyfish (launchers) | 0.7 / 0.6 | 0.62 / 0.66 (39) | 0.75 / 0.77 (12) | – | 0.65 / 0.67 (51, 11) | fail |
| steel_eel | 0.7 / 0.6 | 0.41 / 0.58 (51) | 0.90 / 0.93 (29) | 0 / 0 (1) | 0.59 / 0.68 (81, 12) | fail |
| big_shot_cannon | 0.8 / 0.7 | 0.88 / 0.90 (33) | 0.89 / 0.89 (9) | – | 0.50 / 0.77 (42, 7) | fail |
| stinger | 0.7 / 0.6 | 1.00 / 0.97 (12) | 1.00 / 1.00 (2) | 0.10 / 0.31 (20) | 0.47 / 0.61 (34, 7) | fail |
| player | 0.7 / 0.6 | 0.22 / 0.30 (18) | 0.40 / 0.70 (5) | 0.08 / 0.11 (13) | 0.03 / 0.25 (36, 10) | fail |
| drizzler | 0.7 / 0.6 | 0.73 / 0.77 (11) | 0.33 / 0.55 (3) | – | 0.36 / 0.55 (14, 10) | unmeasured |
| mudmouth | 0.6 / 0.5 | 0.60 / 0.74 (10) | – | – | 0.60 / 0.68 (10, 5) | unmeasured |
| slammin_lid | 0.6 / 0.5 | 0.40 / 0.55 (5) | 1.00 / 1.00 (4) | 0 / 0.01 (6) | 0.33 / 0.40 (15, 8) | unmeasured |
| flipper_flopper | 0.6 / 0.5 | 0.50 / 0.74 (10) | 0 / 0.03 (2) | – | 0.42 / 0.56 (12, 8) | unmeasured |
| griller | 0.6 / 0.5 | 1.00 / 0.86 (9) | 0.50 / 0.83 (2) | – | 0.27 / 0.75 (11, 2) | unmeasured |
| basket | 0.9 / 0.8 | 1.00 / 0.80 (4) | 0.80 / 0.91 (5) | – | 0.67 / 0.78 (9, 4) | unmeasured |
| golden_egg | 0.7 / 0.6 | – | – | 0.14 / 0.15 (7) | (7, 1) | unmeasured |
| chum, smallfry, cohock, snatcher | 0.5 / 0.4 | – | – | 0 to 0.02 AP50 (30, 30, 7, 2) | (2 sources) | unmeasured |
| maws, fish_stick, goldie, dead_player, big_shot, drizzler_torpedo, gold_mudmouth | | | | | under 3 boxes | unmeasured |

mAP50 over each set's classes: your held-out sessions 0.69, Azu's held-out
videos 0.77, your boxes 0.11 (the detector agent's model on your boxes
alone: 0.10). How to read it:

- **The bosses are learned, as the masks hold them.** On sessions and
  videos never seen, the Steelhead's body passes, and the Scrapper's plate,
  the Flyfish's launchers, the Big Shot's cannon and the Stinger's stack
  are near or past their bars in each set alone. The truth there is the
  same kind of mask the detector trained on, mid-sized and large ones only:
  these numbers say it finds what the masks hold, not that it finds a far
  Steelhead.
- **Your boxed classes did not move.** Trained on 15 seconds of one
  Smokeyard job, the lesser Salmonids, golden eggs and players stay near
  zero on the Spawning Grounds session at 360p, as the detector agent found.
  The pseudo-boxes do not reach them (no labels there).
- **Pooling lowers the scores**: a confident false box in one set costs the
  others' precision (the Big Shot's cannon: 0.88 and 0.89 in each set, 0.50
  pooled).
- **The test video, by eye.** On the check page's 10 frames of KD6OO2oZyxA
  the agent saw golden eggs called Steel Eels or a Griller, a basket on the
  stream's player list and most golden eggs missed. The check page puts
  numbers on it: `runs/agentone/perception/check.html` (30 frames: 10 of
  your held-out sessions, 10 of Azu's held-out videos, 10 of the test
  video; half where a boss is reported; 152 boxes at score 0.4 or more;
  Save writes `perception-check.json`).

G1a is not passed: one class of 25 passes, 6 fail, 18 cannot be measured.

## Weak points

What aiming needs is often a part of a boss. What the classes hold now:

| Weak point | Covered? | By what |
|---|---|---|
| Flyfish's hatches | the launchers, not their hatches | the flyfish class *is* the launchers (20 of 24 checked boxes) |
| Stinger's pots | the stack, not each pot | the stinger class is the stack of pots (24 of 24) |
| Steel Eel's driver (tail) | no | 7 of 24 steel_eel boxes hold its head, 10 a body segment |
| Steelhead's bomb | no | the steelhead class is the body; no named group holds the bomb |
| Scrapper's driver (back) | no | the scrapper boxes are its front plate (17 of 24); no group shows its back |
| Drizzler's inside, its torpedo | no | the drizzler boxes are its dome; the torpedo class has no label |
| Maws' mouth | barely | 9 maws labels, 5 of them the rising mouth |

**The exposure windows.** The Cuttlefish store's game-data cards
(`Knowledge/docs`, Lean's datamine) carry no frame parameters for the
Salmonids: only `CoopEnemyInfo` (ActorMax, HitIkuraNum, KillIkuraNum,
CalcAppearPriority, Category, GraphIdx) and Inkipedia's hit points
(Steelhead: 300, its bomb). Inkipedia's Steelhead page says a new bomb
comes 3 to 4 s after the last. So the 1.1 s the bomb's green region shows
(your number) cannot be checked against the data yet; once the class has
labels, the runs of its boxes in the 30 fps recordings measure it.

**Your verdicts so far.** On the aim sheet (`weak-aim-check.json`, the
median aim proposed as the weak point): yes for the Stinger (4 of 4, its
bottom pot), the Slammin' Lid (3 of 4, just over the lid) and the Griller
(3 of 4; "the red meat is the weak point"); no for the Steel Eel, the
Steelhead ("the green half-circle, usually at the corner of the bounding
box") and the Scrapper (0 of 4 each: a median over kills cannot hold a
weak point that moves on its boss); the Maws' cards were no Maws at all,
and a Mudmouth "only sub-weapon can cause damage". You confirmed what the
first sheet (sheet-6w) showed: a weak point is hit almost as soon as it
shows, and in all your labelling you never saw a frame with the Steel
Eel's or the Scrapper's weak point.

**Dense sampling around kills: the core** (`agentzero.detect.dense`,
`ag1-weak-dense`, sheet `runs/agentone/perception/dense/sheet-7d.html`, 30
cards, saves `object-names-7d.json`). The exposure lasts about a second and
the kill follows within it, so the frames are the store's (10 Hz) in each
kill's last 1.2 s and, for contrast, 3 to 1.9 s before it:

- **Kills:** 569, a boss's track that ends while the player fires at it
  (169 in your 27 sessions with your true ZR and R; 400 in 135 of Azu's
  jobs, every 6th and every job of his two held-out videos, with the IDM's
  ZR and R, det-a run on his store frames at 5 Hz, `ag1-weak-azu`). Most are
  Steel Eels (180), Scrappers (100), Slammin' Lids (91), Steelheads (64);
  few Drizzlers (9) and Flyfish (27).
- **The reticle moves:** the masks you named "crosshair" lie from 0.31 to
  0.63 of the height (5th to 95th percentile), so it is found on each frame
  (a ring with a dot matched along the screen's middle strip) before
  anything is prompted at it; where it matches at 0.5 or more it lands
  within 6 pixels of a named crosshair 78% of the time.
- **Candidates:** SAM 2 prompted on a 4 x 4 grid over the boss's window and
  at the reticle: masks at most half the boss, at most 4 a frame, the ones
  holding the reticle first; the reticle's own masks left out (24 pixels
  across or less, centred within 7 of it). 39,573 candidates; 1,612 bomb
  throws add the masks under the reticle as the bomb leaves.
- **The sheet:** per boss, the groups that lie most in the last second
  (against 2 to 3 s before), most under the reticle and are tightest, from
  3 kills and 3 jobs or more; the hit effect where the shots land (a spiky
  burst: median solidity under 0.8, small) is left out. By eye: the
  Steelhead's green dome on its head (#113, 10 masks in 5 jobs) is there;
  the Stinger's pots, the Flyfish's open launcher glowing green, the
  Griller's inside are likely; the Scrapper's and the Steel Eel's cards
  show their plates and heads more than a driver. Name what each shows.

**The Maws, rebuilt: not yet.** Its pseudo-boxes are out of training (none
were Maws). The 569 kills hold one Maws track, and the frames 0.6 to 1.4 s
after 1,612 bomb throws (`ag1-weak-after`: big things low in the picture,
where a Maws bursts up on the bomb thrown at its mark) gave the bomb's own
burst and the player's back, no Maws; nor did the candidates nearest the
five Maws crops you could tell from round 5b. A close Maws is larger than
the pass's masks ever were (12% of the frame), so the next source is the
frames where one surfaces under the player: a death or a jump right after a
ground mark, or the sound of it surfacing (the store keeps each job's
audio).

**Two earlier sources** (`agentzero.detect.weakpoints`):

1. **Masks near bosses** (`ag1-weak-near2`, sheet
   `runs/agentone/perception/weak/sheet-6w.html`, 29 cards, saves
   `object-names-6w.json`). On the 1,115 pseudo-boxes' frames, the relaxed
   pass's masks on a boss's pseudo-box or just above it, a window per boss
   (above or on the top of a Steelhead, inside a Scrapper or a Stinger, on
   or above a Drizzler, on the top of a Flyfish's launchers, around a Steel
   Eel or a Maws), at most half the box, never the stage, the HUD, eggs, the
   basket or the players (the inks and the lesser Salmonids stay: a green
   bomb may have been named ink, a driver looks like a Chum): 1,848
   candidates. Embedded as round 5b did (DINOv2-B on the 720p crop) with
   their place on the boss, clustered per boss (92 clusters); the tightest
   spread over 4 jobs or more fill each boss's quota. Each picture shows the
   boss's box in cyan and the thing outlined in magenta; each card names the
   boss and where on it the group sits, with the boss's weak points as
   suggestions. What the agent saw on it: consistent parts that are not
   weak points (a Steel Eel's two orange head lamps, the handle on a
   Scrapper's plate, ink along a Drizzler's dome) and few weak points. A
   weak point that shows for about a second is rarely on a pass frame (one
   every 2 s of your sessions, 4 s of Azu's jobs), and SAM 2's grid masks of
   a boss mostly lie on its front. Name what is there; "junk" is fine.
2. **Expert aim** (`ag1-weak-aim`, sheet
   `runs/agentone/perception/weak/weak-aim.html`, 30 yes/no cards, saves
   `weak-aim-check.json`). The detector on the store frames of your 27
   sessions in their waves (80,561 frames at 10 Hz). A kill: a boss's track
   of 1 s or more that ends away from the screen's edge and a wave's end,
   with your crosshair on or near it while you fired (ZR, or R for a bomb)
   in its last second, and no box of its class back near its place for
   1.5 s (3 s kept 32 kills, 1.5 s keeps 130; golden eggs were detected
   near 92 of them in the 3 s after). The crosshair's place in the boss's
   box while you fired, its median per boss over the kills golden eggs
   confirm (where there are 5), proposes the weak-point box:

   | Boss | Kills (eggs seen) | Median aim in its box (across, down) | Spread (quartiles) |
   |---|---|---|---|
   | Steel Eel | 43 (29) | 0.76, 0.57 | wide: 0.20 to 1.01 across |
   | Steelhead | 20 (14) | 0.53, 0.33 | wide: 0.22 to 0.71 down |
   | Slammin' Lid | 17 (14) | 0.49, -0.08 | tight: just over the lid's top |
   | Scrapper | 17 (10) | 0.56, 0.61 | wide |
   | Griller | 11 (10) | 0.36, 0.74 | wide |
   | Stinger | 8 | 0.51, 0.92 | tight: its bottom pot |
   | Maws | 6 | 0.68, 0.66 | |
   | Mudmouth, Flyfish, Drizzler | 4, 3, 1 | | too few |

   The crosshair's place is the median of the masks you named "crosshair"
   in your sessions (x 0.508, y 0.484 of the game picture; it moves up and
   down within about 0.07). By eye on the sheet: the Slammin' Lid's aim
   lies just over the lid in every card, one Steel Eel card aims at the end
   of a body of green-topped segments (its tail), and some Steel Eel and
   Steelhead kills are tracks of false boxes (on ink pillars), which the
   sheet's "no" will tell.

**After the sheets.** Each named group, each "yes", becomes labels of its
class; the detector's own boxes then replace SAM 2's grid as the source:
around each Steelhead box the region over its head, every Scrapper box split
by appearance (front against back), the region before a Drizzler's dome,
a Maws' mark, the shore beside a Big Shot's cannon (the Big Shot itself);
SAM 2 prompted with the box there, clustered, on sheets of at most 30 cards
of likely pure groups, never one already named. The same works for the
lesser Salmonids, eggs and Goldies, whose only boxes now come from 15
seconds of one Smokeyard job: the detector's whole-object boxes on every
session and on Azu's jobs, grouped and named. The check page's ticks go back
as hard negatives.
