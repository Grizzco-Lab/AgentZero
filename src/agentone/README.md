# AgentOne

AgentOne is AgentZero's next model line; the project keeps its name. It
applies what AgentZero's policies taught: a policy that imitates frame by
frame learns to carry on what it is doing, not why. AgentOne is built in
gates. Each stage has to show, by a probe or an ablation on held-out play,
that it learned what it is for before anything is stacked on it.

## Where AgentZero stands (1 October 2026)

- **IDM v4**, trained on your controller-recorded sessions, labels Azu's 627
  Salmon Run jobs (66 h of video, 55 h in waves). The policies train on
  those labels (VPT's recipe).
- **Frame policies** (f12-yes and its remedies) carry on the actions the
  pictures show and never start one; live they freeze.
- **The event policy ev1** ([doc/event-policy.md](../../doc/event-policy.md)) predicts the
  hazards of starting and stopping ZR and the movement. It reads the IDM's
  tokens, v2d's state, object slots and its own recent actions. Live it
  moves at Azu's rhythm but with no purpose:
  - it stands still while a Scrapper runs it over;
  - it never looks up to shoot a Steelhead's bomb;
  - it does not pick up eggs;
  - it walks away from the basket.
- **Its object slots** see 0 to 6% of the Salmonids, and taking them away
  changes nothing.
- **The state encoder** (v2d, v6) adds little over frozen DINOv2.
- **Other pieces in place:**
  - 54 named object classes from your naming sheets;
  - the D-FINE-S detector (its loss bug fixed), at about 0.1 AP50 on
    held-out frames;
  - procon-rs's HUD reader (wave, timer, golden eggs against the quota);
  - the banner reader (the weapon of each wave, `runs/scores/weapons-*.json`).

## The diagnosis and the direction

1. **Copycat.** The policy explains the data by continuing its previous
   action, through three channels:
   - its own-action inputs;
   - how long each state has lasted;
   - its own ink and motion in the frame.

   The remedy is to mask what it was just doing. It gets no own-action
   inputs, and an adversary keeps its representation from predicting the
   previous action (Wen et al. 2020, "Fighting Copycat Agents in
   Behavioral Cloning from Observation Histories"). It is judged on the
   starts. Weapon mechanics such as charging and rolling should come from
   the weapon, not from copying.
2. **Perception gate.** The representation must provably encode what
   decisions turn on, by probe and by ablation, before anything is built on
   it: the bosses and their weak points, the eggs, the basket, the
   teammates, the threats. Names are not needed.
   - **Weapon-conditioned decisions,** for example experts per weapon
     class (a mixture routed by the banner's weapon). A brush cannot reach
     a Steelhead's bomb, and a Cohock up close is bad.
   - **Signals that need no names:** where the crosshair goes next, and
     where the player moves next.
3. **No goals in behaviour cloning.** Intents come from hindsight
   outcomes, which the encoder's heads already give: an egg picked up, a
   delivery, being at the basket, a crew member down, a death. Kills need
   detection. Latent plans (Learning from Play) are the alternative.
4. **Pretraining.** First, weapon × Salmonid handling on many players'
   videos (the top players and wild ones), one weapon at a time, starting
   with the **Splattershot**, the tutorial's weapon. Then post-training on
   top players such as Azu for EVP-level tactics: where and when to kill,
   and pulling bosses with the teammates.
5. **RL in the live game, from the tutorial.** The options:
   - KL-regularised fine-tuning from the behaviour-cloned prior (as VPT
     and RLHF do);
   - rejection sampling or self-imitation (ReST- and STaR-like), practical
     on one real-time Switch;
   - GRPO-like group comparisons on the repeatable tutorial;
   - your preference comparisons;
   - HG-DAgger takeovers at failures;
   - a dual system: a slow decider and a fast controller, as in Helix and
     GR00T.

   Rewards come from the HUD and the heads: eggs, deliveries, deaths. Later
   an AMP- or GAIL-style "looks like Azu" reward refines the style.

## Gates

Each gate's scores are read on held-out play: Azu's test video KD6OO2oZyxA,
which no policy and no encoder trained on, and your held-out sessions, with
true input. Differences are taken against a reference with 90% intervals
from 30 s blocks (`agentzero.policy.event_compare`). A difference counts
only when it clears both its interval and the seed spread.

| Gate | Question | Passes when |
|---|---|---|
| 0 Copycat | How much of ev1's ranking and timing is its own state carried on? | A policy with no own-action inputs, whose state the adversary cannot read back, ranks starts (`zr_on`, `move_on` AUC) at least as well as the frame recipe on the same jobs (f12-sub-azu: 0.687 / 0.652 on KD6), and its start AUC shows no step at short leads beyond the drift from 4 to 8 frames. |
| 1 Perception | Does the representation hold what decisions turn on? | Linear probes on the frozen representation beat a probe without the picture (intervals clear of it) for each of: the bosses and their weak points, golden eggs, the basket, teammates, threats, where the crosshair goes in the next 0.5 s, and where the player moves in the next 1 s. Taking the relevant part out moves the policy's starts near those things. |
| 2 Weapons | Do decisions depend on the weapon? | Experts per weapon class, routed by the banner, start shots by the class's reach (no brush aiming at a bomb overhead) where a pooled policy does not. |
| 3 Intents | Can a hindsight intent steer it? | Conditioning on an intent taken from the heads (pick up, deliver, at the basket, a crew member down, death) changes replays toward that outcome, more than a shuffled intent does. |
| 4 Pretraining | Does many players' Splattershot help? | Pretrained on every player's Splattershot waves, then post-trained on Azu's, the policy ranks Azu's held-out Splattershot starts better than one trained on Azu alone. |
| 5 RL | Does the live game improve it? | On the tutorial, eggs delivered and deaths improve over the behaviour-cloned prior at a bounded KL from it. |

Gate 1 is spelled out in [perception.md](perception.md): the detector's
targets per class and why, the held-out sessions and videos, the read-back
test, the labels (your boxes and the named masks' pseudo-boxes, checked by
eye) and where it stands.

## Gate 0, first questions (queued 1 October)

On the win11 GPU (`device: gpu:win11`), with the code of this branch as a
snapshot (`runs/agentone/code`, run by `runs/agentone/run.py`, which points
the snapshot's paths back at the checkout it runs in):

| Entry | What |
|---|---|
| `ag1-noact`, `ag1-noact-s1` | ev-noact: ev1's recipe (v2d features, the same jobs and hold-outs, lead 4) without own actions and without time in state (`--no-actions`). Each hazard head is still chosen by the agent's own state, but the state is not an input. Seeds 0 and 1. |
| `ag1-ev1-s1` | ev1's recipe at seed 1: ev1's seed spread. |
| `ag1-eval-noact` | Scored as ev1 was (`event_eval`): teacher-forced AUC; the free draws with scales fitted on Azu's validation videos (rhythm, start and stop F1); the Salmonid-near-crosshair shot ratio; the bot's standstill replayed. Then `event_compare` against ev1. |
| `ag1-lead0`, `ag1-lead2`, `ag1-lead8`, `ag1-eval-lead` | The lead sweep: ev-noact's recipe at leads 0, 2 and 8 (4 is ev-noact), with start AUC against lead. A step at short leads that the drift from 4 to 8 does not explain means the pictures show the answer. |
| `ag1-noact-all`, `ag1-eval-all` | ev-noact on all 627 jobs (tokens only), against ev1-all: does 4 times the data lift it as it lifted ev1-all? |

Results land in `runs/scores/agentone/{noact,lead,adv,all}/compare.txt`,
and each eval entry's last line is the queue's result.

**First readings (1 October, 23:30).** ev-noact against ev1 on Azu's test
video, 90% intervals from 30 s blocks. Both seeds agree, and each seed
pair differs by 0.012 at most.

- **Teacher-forced AUC.** Start AUC drops: ZR's by −0.036 [−0.046, −0.026]
  and the movement's by −0.064 [−0.074, −0.054]. Stop AUC: ZR's barely
  moves (−0.006), the movement's drops by −0.110 [−0.120, −0.099].
  - So the own state carried most of ev1's movement ranking: how long a
    push has lasted tells its end.
  - ev-noact is still at or above the frame recipe on the same jobs
    (f12-sub-azu): ZR start 0.687 against 0.687, movement start 0.704
    against 0.652.
  - On your sessions the movement's start drops by −0.114.
- **Free draws, scales fitted on validation.** They keep Azu's rhythm (ZR
  15.9 starts a minute, his 15.8). Start F1 within 4 frames ties ev1 for
  ZR (−0.004) and is higher for the movement (+0.021 [+0.013, +0.029]).
- **Shots by the crosshair.** The Salmonid-near shot ratio is 1.48 for
  ev-noact and 1.55 for ev1. But ev1 at seed 1 gives 1.29, and ev-noact
  at seed 1 gives 1.27. The ratio moves by about 0.25 between seeds, as
  much as the difference the README (now
  [doc/event-policy.md](../../doc/event-policy.md)) credited to the objects.
- **The standstill.** Replayed, ev-noact moves 55% of the time (ev1 56%)
  and starts sooner (1.8 s against 4.1 s).

**The lead sweep at training's validation** (Azu's held-out videos;
`metrics.jsonl`; the test video's table comes with `ag1-eval-lead`):

| Lead | ZR start AUC | Move start AUC | Same on your sessions (true input) |
|---|---|---|---|
| 0 | 0.871 | 0.809 | 0.793 / 0.655 |
| 2 | 0.813 | 0.718 | 0.712 / 0.650 |
| 4 | 0.741 (seed 1: 0.741) | 0.691 (0.684) | 0.673 / 0.647 |
| 8 | 0.665 | 0.643 | 0.615 / 0.654 |

- **ZR:** the start AUC falls 0.03 to 0.04 a frame up to lead 4, then
  0.02 a frame up to 8.
- **The movement:** the start AUC falls 0.045 a frame from 0 to 2 on
  Azu's labels, then about 0.013. On your true input it is flat.
- **The pictures show the answer** when the target is among the frames
  seen (lead 0) or next to them. For Azu's movement, part of that is the
  IDM labelling his stick from the same frames' motion.
- **At the live lead (4)** the frames end 4 before the target: what
  remains is anticipation, not the answer.

`event_eval` now reads every event policy at its own lead, so a lead sweep's
scores compare. It also keeps the slots' conditions with each policy's
frames, for the shot ratio's intervals.

The adversarial half of gate 0 (`event_train --adversary-weight W`): a
state adversary reads the agent's own state at the frame before the target
(ZR held, moving) and how long each has lasted off the transformer's
states, through a gradient reversed at weight W. The hazard heads are
chosen by that state, so the states need not hold it (Wen et al.'s
remedy, unconditioned: the selection does the conditioning). Validation
reports how well the head still reads the state back
(`adversary_auc_zr`, `adversary_auc_move`).

| Entry | What |
|---|---|
| `ag1-noact-probe` | ev-noact with the head at W = 1e-6, a probe: how well its states still tell its own state. |
| `ag1-noact-adv3`, `ag1-noact-adv10`, `ag1-eval-adv` | ev-noact with the adversary at W = 0.3 and 1.0, scored against ev-noact and ev1. |

## Data for gate 4

`runs/agentone/splattershot.py` lists every Splattershot wave
(`Shooter_Normal_Coop`) into `runs/agentone/splattershot.json`: who played
it, the video or session, the job, the wave and its times, and totals in
waves and hours.

- **Azu and the other top players:** the banner reader (`agentzero.state.weapons
  --corpus`) reads a video's jobs a few at a time. It reads them all only
  where its rotation can hand out the Splattershot: the Splattershot seen,
  or more than four weapons (random rotations).
- **Your sessions:** from `runs/scores/weapons-sessions.json`.
- **The rule:** a wave counts at a banner score of 0.745 with a lead of
  0.03 over the second weapon, as the store's reader counts it.

## Checking the HUD by eye

`runs/agentone/hud_check.py` builds a page of about 60 frames from your
sessions, Azu's videos and the other top players' videos. Each frame shows
what the HUD reader decodes there, the crop it read, and a "wrong" box with
a note. Marks are kept in the browser, and Save writes `hud-check.json`.
