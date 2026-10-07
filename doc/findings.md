# AgentZero / AgentOne findings

One row per experiment: what changed, the key numbers against ev3's seed spread, and the verdict. Kept by the coordinator from the experiment agents' milestone reports.

## Columns

Scores are on Azu's test video KD6OO2oZyxA unless noted.

- **F1:** free-run start/stop F1 within 4 frames, ZR then move.
- **AUC:** teacher-forced, in the order ZR start / ZR stop / move start / move stop.
- **ratio:** how much more often it fires with a Salmonid near the crosshair (Azu 1.83).
- **standstill:** share of frames moving when the bot's 09-30 20:51 run is replayed. That run was a real job (wave 1), not the tutorial.
- **turn:** px/frame toward the nearest Salmonid (Azu −0.24), and r with Azu's turn.

## Results

| Experiment | Change | Key numbers | Verdict |
|---|---|---|---|
| ev3 ×4 (reference) | no own-action inputs, 627 jobs, 12k steps, early stop on val loss | F1 ZR .14–.16/.17–.19, move .17–.18/.16–.17; AUC .73/.79–.80/.72–.73/.74; ratio 1.38–1.56 (1.46); standstill 0.39–0.52 (0.44); turn −0.17 to −0.19, r 0.58 | reference |
| ev3-nullfilt ×2 | VPT E.2: frames in runs of 3+ null actions dropped (0.41% of Azu's) | F1 .15/.19, .18/.17; ratio 1.41/1.71; standstill 0.64/0.51 | noise |
| ev4-spatial ×3 | CSGO-style 9×16×32 grid of v6 patches, plus slots | ratio 1.65/1.76/1.61; ZR start AUC +0.011 on KD6, +0.03 to +0.05 on the user's sessions; F1, rhythm, standstill, turn unchanged; grid emptied → ratio 1.27; grid from another moment → 1.06 | real gain in shot choice; no gain in timing, standstill or turning |
| ev4-spatial-noobj ×4 | grid instead of slots | ratio 1.55–1.68 (1.58); ZR start AUC +0.011 (4/4), +0.033 to +0.046 on the user's sessions | real gain, smaller |
| ev3-ctx480 ×2 | 16 s of memory | movement rhythm = Azu's; ratio 1.58; ZR stop AUC −0.016; ZR start F1 −0.01; standstill 0.28 | mixed / worse |
| ev3-joint ×2 | VPT E.3 joint head over ZL/B/A/R | no main button held on 16–17% of frames (ev3 20–21%, Azu 6.9%); TV 0.26 (unchanged) | no gain |
| ev3-long (s0, s2), long48 | 24k/48k steps, scored every 3–6k by free play | from 12k on: ZR start F1 +0.02 to +0.03, move +0.03 to +0.04, stops +0.04; ratio 1.55–1.68; AUC −0.02 to −0.07; plateau 12k–30k; val-loss pick (~6k) plays like ev3 | real gain in play (as VPT found) |
| ev4-spatial-long ×1 | grid + 24k steps | at 18k: F1 ZR .20/.24, move .23/.21; ratio 1.65; standstill 0.27, worse past 12k; turn −0.20, r 0.58 | real gain in timing; worse standstill |

## Diagnostics

- **Too many empty frames.** Drawing the buttons one at a time leaves none of the main buttons held on 20% of frames, against Azu's 6.9%. Drawing them jointly doesn't fix it; the per-frame probabilities are diffuse.
- **The grid works live.** It matches the feature pack (r 0.997) at 10 ms a step.
- **Turning hasn't moved in any run.** The grid reaches the turn head only through the token sum.
