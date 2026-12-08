# Playing a policy

This page covers `agentzero-play`, which runs a trained policy frame by frame
on a video, the lab's capture or the Switch, and how it turns a frame policy's
probabilities into presses and stick pushes: the held-state draws, with the
measurements that calibrated them. The event and pixel policies play through
it too; [event-policy.md](event-policy.md) and
[pixel-policy.md](pixel-policy.md) say how.

`agentzero-play` runs a policy one frame at a time and prints, records
(`--record`) or sends what it would do for the frame 4 frames ahead: on a
video file (`--video`, `--realtime` paces it as if live), the studio's
capture (`--shared-frames`, as the studio's Predictor runs it in its online
mode), any ffmpeg input (`--capture`) or the studio's preview (`--preview`).
Sending needs `--send HOST:7332 --yes-control-the-switch`;
`src/agentzero/policy/play.py` has the rest.

```bash
D=~/DropboxRemote/SalmonRun/Dataset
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
