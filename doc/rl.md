# RL on the real game

This page covers reinforcement learning on Splatoon 3 in a software console
(an emulator): the loop, RL v2 on ev13's weights, the reward of a recorded
session, a person's jobs as data, and RL v3 with the large model and the small
actor that learned from the hand-written bot. It stopped on 7 November 2026
without a learned policy that banked a golden egg of its own or cleared a
wave; the [field notes](https://article.cjr.host/grizzco-lab/notes.html#a-rl)
tell how it went.

`src/agentzero/rl/`: the online loop on Splatoon 3 in the offline emulator
(`tools/emulator/` in procon-rs): a job at a time, a row of the game's state every 2
presents (`grizzco-lab game-state --serve`, the reader there being the one truth of
the game's memory), a decision every 4.

- `console`: the emulator's units, frames, state rows and the pad, which can only
  ever press ZR, ZL, B and A; the game image the emulator loads is the path in
  `AGENTZERO_GAME` (the environment, else procon-rs's env file), which the code
  never names. `reset`: into a solo job by Flexlion's Scene Jumper, the
  menu read off the picture before every L; every job goes by the Shoal.
- `reward`: the reward's table v2, a pure function of two rows, unit tested. `obs`: a
  row as arrays. `vision`: ev13-30hz's frame encoder, frozen, its tokens through a
  PCA. `model`, `sac`: the attention actor and critics, the hybrid SAC; with
  `--residual` the actor is a zero-started residual on ev13's own action (`prior`:
  all of ev13 runs, with its committed plans) and KL to it replaces entropy, its
  target growing. `noise`: pink noise. `replay`: on disk. `jobs`: each job as a session
  folder (`state.bin`, `actions.jsonl`, video on the backup pool) and its measures.
- `train`: the run. `STOP` in the run folder ends it at the job's end, saved, the
  emulator's units gone; `--resume` goes on, booting the emulator itself. It writes
  `runs/rl/live.json` for the Studio's overlay.

```bash
agentzero-queue launch rl-residual    # the entry holds the whole command
```

## RL v2: ev13's own weights with the game's state (`rl-v2`)

The same console, resets and seeds; a different learner (`train2`, `policy2`, `sac2`, `driver2`,
`replay2`, `state`), chosen on 11-04 after RL on a frozen prior got nowhere, and a control showed that
aim alone gives ev13 8 times its kills.

- **Model:** `runs/policy/ev13/epoch15.pt`. The frame encoder stays frozen; the transformer, experts,
  plan and direct heads and prefix parts train at 1e-4. The game's state joins at the newest position as
  tokens of 512: players 4, Salmonids 16, golden eggs 32 nearest, each with a track (0.1 to 6.4 s ago,
  relative to the player and camera now), attacks 32 nearest, current only. They are read through gate
  groups starting at zero, so at step 0 the outputs equal ev13's (2.5e-7 relative on real frames). Later
  inputs start at zero too. Experts by the known weapon.
- **Acting:** a position at 10 Hz of game time; frames 0, 1, 2 of the committed plan (BID) sent at 30 Hz.
  ZR, ZL, B, A and R (the sub weapon); no right stick. Pink noise on the sticks and camera (0.7, 0.07),
  flips on the buttons, about 15 deg/s of camera above plain.
- **Learning:** critics on the state and PCA'd vision tokens; the actor maximises the exact expectation of
  Q over the 8 plans, stick pushed or not and 32 button combinations, less `beta` times KL to a frozen copy,
  whose outputs the replay stores; KL held at 1 nat, `beta` in 0.05 to 5.
- **Reward:** table 6, aim, hits and kills 3 times table 5's, `boss_kill` 9.
- **Evaluation:** 3 of the 12 sweep seeds after every 40 jobs, no noise, so 160 jobs give a full row of
  the sweep's table. Half of training is on seeds known to open with a boss that takes damage.

## The reward of a recorded session

`agentzero-session-reward <session folder>` walks a session's `state.bin` through the
table as the loop walks a job (a step every 2 presents, each job from its hand-over to
its end, nothing outside a job), with `zr` and the stick from `controller.bin` by time,
into `reward.jsonl` (each event with its video segment and frame) and `reward.json`
(totals by event, by wave and whole, each wave's curve); the Inkspector's Reward panel
runs it and shows them. On an RL job's folder it reads the rows as the loop read them and
`actions.jsonl`: on rl-v2's 176 jobs each total is within 0.006 of its row in
`episodes.jsonl`, the differences being `wall_push` steps whose stick, truncated to raw
units in `actions.jsonl`, falls the other side of the threshold. `--live --mem <socket>
--lab <grizzco-lab> --out <live.json>` does the same on the running game for the Studio's
overlay, with every event; `tools/emulator/console.sh --also` starts it with the console.

## A person's jobs in RL v2

`agentzero.rl.person <session>... --replay <folder> --pca ... --prior ...` turns a Studio recording
(`state.bin`, `controller.bin`, each video with its `.frames.bin`) into positions as if the policy had
played it: a look at each 30 Hz frame, a position at every third, the row by the frame's `f`, the
actions from the controller over the same time (the right stick folded into yaw, the left over the
full push, the camera as the critic's number), reward by the same table, the frozen copy's outputs
computed here. They go in a replay of their own, never overwritten, and `train2 --person-replay`
draws `--person-share` (0.25) of each batch from it.

`agentzero.rl.teach` is the short supervised pass on them, new tokens and gates only, the last jobs
held out; `--start` takes a run's `resume.pt` for its model. The teacher it writes is the model whole:
`train2 --teacher` makes it the KL's frozen copy, and the run's weights the first time only, and
teach's `--frozen <folder>:<capacity>` writes its outputs into that replay's frozen columns.

## RL v3: stages over a decomposed critic (`rl-v3`)

Aim was 2% of the return's variance and on-target positions 1.6% of the replay, so the critic never
saw aiming pay, and every job ended about -3 whatever it did. `agentzero.rl.train3` keeps v2's actor and
asks for less at first: `sac3` has one set of outputs per reward group (aim, shoot, alive, paint, job,
evade, hurt, death, costs), each learned from its own column of the replay (`parts`), in its own units
and at its own horizon, and `stages` sums them with the stage's weights: table 8, table 6's numbers and
0.1 a second alive, with what is earned in full from the start and costs off or light, so a new stage has
nothing to relearn. Table 9 pays a refill under 40% ink at 1.0 a tank and counts empty ZR, at -0.3 a second,
with paint, from the first stage. Table 10 adds `danger` (leaving what is about to hit pays and entering
costs, equally, `ZONES` in `reward.py`), `hurt` in full from the first stage and +3 for a Flyfish's launcher,
a bomb eaten by Maws and a Flipper-Flopper down. `agentzero.rl.regroup` brings a stopped run's replays and
critics to a table with other groups. Table 11: the Steel Eel a danger and no target of `aim` or the rule, kills
the same near or far, `scrapper_rear`, and `view` (level, and things on screen); the small actor has Y, which
recenters the camera, its chance left to the critics. Table 12: `InkLedger`, -0.6 per tank of shots that within
a second neither painted nor hit. Table 13: one account for ink, `ink_used` costing what `ink_refill` pays back,
shot or bomb. Table 14: `danger_escaped`, +3 once an attack for being out of a lethal zone as it comes down, having
been in it within 3 s. `--one-seed` puts every job on one of the 12 seeds, with a row on the 12 now and
then (queue entry `rl-small-seed`). The current table is `Table` in `reward.py`. `reward` in the rows and the overlay is what trains; `raw_reward` is the table's own.
A stage is reached on the no-noise row of the 12 seeds, comes in over 5000 updates and is never left; its
thresholds are in that one table. Every job is at high tide (`reset.high_tide_seed`, the game's selector,
which agreed with 197 of 197 jobs' first waves). One job in four is `rule`'s, aim and ZR from the state,
in a replay of its own (`--rule-replay`, a quarter of each batch), never the policy's or an evaluation's,
until 10% of the run's latest positions are on target. `--terrain` adds the ground around the player
(`agentzero.rl.terrain`) as a token, with its own gate from zero, and to the critics. `--aim-formula`
gives the actor the aim's term by formula in place of the critic's: off.

`agentzero.rl.big` is the large model with its memory: ev13's weights and 8 s window, the state's tokens and the lethal
zones gated from zero, the critics of a small run's save, cloning from a person's jobs and the bot's replay. `--offline N`
makes its first model without a console, `--hold-out J` checks it on a job it never copies; `--start` runs from it.

The rule's jobs stay on land by the terrain's map (`rule.on_land`), data only. `agentzero.rl.small`
(`rl-small`) runs the same table, stages, critics and evaluation with a small actor from zero (about
0.8M parameters, `SmallActor`): no prior, no KL, its own entropy, the state's and the vision's tokens,
no history beyond the tracks, acting at the position's 10 a second, the critics' own action. `--bot` makes a hand-written bot (`grizzco-bot serve`) its teacher: its jobs, a line a present and no noise, in a
replay of their own (`--bot-replay`), which cloning then copies at every position, camera, stick and every button,
with each position's `task`, so the metrics say what copies least well, drawn more for the rare, for what keeps
it alive, and inside a Flipper-Flopper's ring (`LIFE_TASKS`). `--person-start` clones a person's jobs the same way, drawn more
for what only they have: the seconds before an egg or a boss, a bomb (`person.py` has how a person's camera maps). `--clone-start`
clones the rule's camera, ZR, ZL and Y on its kept positions with a target near and ink, by a weight that decays to `--clone-floor`. Its jobs are
in the same folders, and `person.controls_of_actions` reads them as a person's session for `teach`.

## Whole waves in the bot's offline world (`agentzero.rl.waves`)

`grizzco-bot gym` (procon-rs) plays jobs in the bot's own model of the game, thousands a minute on the CPUs
with no console: a wave drawn anew from a seed by the game's table of hazards, a small net making a move
every 12 frames or longer from the state's rows. `agentzero.rl.waves` learns from it:

- `gym`: the client, a line on the bot's standard input for a round, the moves back through shared memory.
- `sets`: the net, which reads the things of a kind each by the same small net whatever their order, and the
  file the bot runs it from (`SETS`).
- `learn`: PPO on whole waves. The rewards are eggs home, the worth of the state as a potential (HP, an egg
  in hand, the eggs that lie by how soon they can be home, damage done), bosses killed, what the ones alive
  cost, death. With `looks` the net also learns from looks ahead: moves tried side by side in the same few
  worlds. `ctl.json` in the run's folder changes a setting while it runs, `STOP` ends it.
- `exams`: nets on the same waves, told by pairs. `games`: the sums of a round of real games.

```bash
python -m agentzero.rl.waves.learn <run> --bot "<the command that starts grizzco-bot, its caps included>" \
    --starts <moments to learn from> --exam <moments to examine at> levels=h40-100 lr=2e-4 \
    world="GB_WORLD_DRAWS=1 GB_HOME_TIME=<map>"
```

The bot reads three files for this world from its data folder (`$GRIZZCO_DATA`; the formats are in its
`CLAUDE.md`): the stage's mesh, `navtable/<stage>.nav`; where Salmonids come out, `spawn-points.json`; how many
at which hazard, `spawn-table.json`. It says at its start which of them it plays without, and an exam then
means little: with no points nobody comes, with no mesh lessers walk into the ledges and stay there, and with
no table `h100` is only roughly the game's.

The defaults bring a net from nothing to where it stops getting better: 47 s and 1.2 eggs a wave at hazard 100
(256 waves, +-1.4 s, +-0.1 eggs). `lam=0.8 lr=3e-5 epochs=1 ent=0.001` went on from there, 55 s and 1.7 eggs
after 140 rounds. Two things kept it from that before. A penalty on scores far under the best used up the
whole of a round's step. And moves chosen for the net and weighed by its own tiny chance of them drove its
scores away without end, so `GB_LOB_TRY` has no place in what a net learns from.

The world is a model: what a net does in it is only a promise until real games say so. `reset.waves_of` says
which water and night event a job's seed draws at a hazard, so real games are played on waves that were chosen.

## The golden egg distance (`agentzero.rl.eggtime`)

It is the fewest seconds one free player needs to bring eggs
home from any place, by carrying, throwing or relaying, with the tank. Its constants are measured on recorded
games and each says on how many; it assumes our ink everywhere, no danger and nobody else, so it is a lower
bound. `python -m agentzero.rl.eggtime <rooms> <out>` writes it over the stage as the map the world reads
(`GB_HOME_TIME`), `<rooms>` being what `grizzco-bot rooms <file> [tide]` wrote.
