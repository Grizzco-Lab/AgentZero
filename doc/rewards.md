# Rewards

This page covers the events and rewards read off the screen for every job of
the corpus and the sessions (deliveries, pickups, deaths and boss kills), how
well they agree with the results screens, and the steps that make them.

`agentzero.rewards` labels every job with the recorder's own events and
their rewards, for reward-weighted imitation: the bot should move on its
own initiative, hit the bosses' weak points and recover golden eggs, and
an advantage built on the team's eggs alone mostly measured the teammates
and the wave (the value head of `g-value-head` lost to a simple rule). The
labels say what the recorder did:

| Event | Read from | Reward (golden eggs) |
|---|---|---|
| `delivery` | a rise of the team's egg counter given to the trace that went out at its typical lag: the recorder's deliver prompt (a grab-and-dunk at a pile beside the basket is over before the badge pops in) or a badge (carried, or thrown in from afar) | 1 |
| `pickup` | the recorder's golden egg badge coming on | 0.3 |
| `death` | the recorder's icon going down during a wave | -3.3 |
| `boss_kill` | the detector's boss track ending under the crosshair while the recorder fires, not coming back, golden eggs after (`agentzero.detect.weakpoints.kills`, tracks linked across two missed detections), where detections were run | 1 |
| `rescued`, `pass`, `team_delivery`, `crew_down`, `crew_revived`, `wave_end` | context | 0 |

A death's -3.3 is measured: over 3,281 waves of 1,082 stored jobs, the
wave's final eggs against its quota and the players who went down in it,
within each job, give -3.27 eggs a death (90% interval -3.65 to -2.93).
Reviving a teammate is not an event: the HUD shows a teammate come back,
not who revived them (the header carries the results screen's count per
job), and a wave's revivals add nothing measurable to its eggs (-0.04 a
revival, -1.6 to 1.6).

**How good they are** (`agentzero-rewards check`, per job against the
results screen, labels minus truth, before the deliveries are constrained
to it):

| | Jobs | Exact | Within 1 | Within 10% | Bias | r |
|---|---|---|---|---|---|---|
| Azu's own deliveries | 832 | 8% | 19% | 60% | -1.7 eggs (-3%) | 0.92 |
| Azu's times rescued | 832 | 87% | 99% | | -0.12 | 0.93 |
| Azu's job, every player's revivals | 832 | 56% | 84% | | -0.60 | 0.94 |
| the other 12 players' own deliveries | 564 | 7% | 20% | 65% | -2.2 eggs | 0.91 |
| the other players' times rescued | 564 | 88% | 98% | | -0.14 | 0.91 |
| your own archive's own deliveries | 259 | 14% | 46% | 73% | +0.7 eggs | 0.92 |
| your own archive's times rescued | 259 | 80% | 97% | | -0.23 | 0.91 |
| your sessions' own deliveries | 24 | 17% | 46% | 71% | 0.0 | 0.96 |
| your sessions' times rescued | 24 | 96% | 100% | | -0.04 | 0.98 |

The median error of Azu's deliveries is 4 eggs a job (7.6%). Where the
screen was read whole and its cards sum to the counter (within 10% in 99%
of the jobs), the recorder's deliveries are then constrained to its golden
eggs (`events.constrain`: the least sure go back to the team, or the
team's eggs most like the recorder's become theirs; 10% of Azu's own
deliveries moved). In your sessions, the deliveries read from the prompt
come 0.10 s (median) after a true A press (94.5% have one within 2 s), the
thrown ones 0.63 s after it (the egg's flight); 91% of the own deliveries
have a true A press in the 1.5 s before, the team's 33%.

The detector's kills (`rw-det-azu`, `rw-det-azu-rest`: D-FINE-X on Azu's 667
stored jobs at 5 Hz, about 25 s a job on win11) come to 7.9 a job (5,265),
69% with golden eggs seen after: a lower bound of his kills, only in the
jobs it was run on (header `kills`), each with a confidence by how it was
found (`kills.CONFIDENCE`). By eye about half are kills (11 of 24
checked: a boss bursting, its eggs popping); the rest are boxes on the
basket or a structure, or a boss that stays.

**Coverage** (`agentzero-rewards coverage`): Azu 862 of his 886 non-dive
jobs (93.8 h; 624 of the 627 the event policy trains on, 128 of the
held-out videos; kills in 664), the other 12 players 634 jobs (67.9 h),
your 27 stored sessions (3.0 h) and your own archive's 262 jobs (27.2 h).
A job is left out when no own icon is known (no results screen, banner or
throws).

The steps (`python -m agentzero.rewards.cli`, or `agentzero-rewards`):

```bash
agentzero-rewards results [--corpus top|own|sessions]   # the results screens' cards
agentzero-rewards hud [--corpus ...] [--store-only]      # badges, icons, the prompt at 30 fps
agentzero-rewards kills [--finished]                     # the detector's kills (rw-det-azu's boxes)
agentzero-rewards label [--corpus ...] [--redo]          # runs/rewards/<corpus>/<video id>/job-NN.jsonl
agentzero-rewards check [--corpus ...] [--channel Azu]   # against the results screens
agentzero-rewards ready [--force]                        # runs/rewards/READY-azu
agentzero-rewards coverage                               # jobs and hours labelled
agentzero-rewards page                                   # the review page
```

- **The results screen** (`results.py`): after a job the lobby shows a card
  per player for about a second, in the HUD's slot order, the recorder's
  marked by a green arrow: golden eggs (and assists), power eggs, rescues
  and times rescued (no kills: the game keeps those for SplatNet). Its
  digits are read by templates (Tesseract read 7 as 1 on 6 of 20 cards);
  1,432 of the 1,536 non-dive jobs were read whole (Azu's 853 of 865; some
  streams cut before the screen). The four cards' golden eggs sum to the
  team's counter within 10% in 99% of Azu's jobs, and the arrow's card was
  the banner's slot in all 28 first compared.
- **The crew's icons at 30 fps** (`hud.py`): the state store's 10 Hz
  badges followed the results' golden eggs at r 0.01 on Azu's slot (a
  lime team's icons read as badges, and grab-and-dunks are over between
  samples). The pass decodes every frame of a job (the GPU's decoder),
  matches the badge's template under each icon and the deliver prompt's A
  button, and reads the icons standing or down; for a job the store lacks
  (and the own archive) it also reads the egg counter as the store does.
- **The labels** (`events.py`, the schema in its docstring):
  `runs/rewards/top/<video id>/job-NN.jsonl` (`own/` for the own archive,
  `sessions/<session>/<segment stem>.jsonl` for your sessions), a header
  line (the recorder's icon and how it was found, the waves, the counts,
  the results screen's numbers, whether kills were read), then one event a
  line with its time in the video, the store frame `k`, the wave, the
  type, the value, who (`own`, `slot<i>` or `team`), a confidence and the
  evidence. `events.dense` turns them into a reward per frame.
