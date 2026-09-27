# Video-text contrastive experiment v0

Can a CLIP-style model tell which moment of a Salmon Run VOD a review
comment is about? First try, on the #vod-review corpus as it stands
(2026-09-27): **64 pairs on 14 videos**. Verdict: with this little data,
nothing beats chance; the pipeline (`agentzero-vtext`) is in place to rerun
as the corpus grows, and the way forward is a more structured
representation rather than more of the same.

## Data

`cuttlefish corpus build` gives one line per reviewed VOD with its
messages and the moments they point at; a moment is `aligned` when it has
a time in the video (written as `1:20`, a link's `t=`, or a wave timer
placed through the video's HUD-read wave table). `agentzero-vtext
build-pairs` turns every aligned moment of a VOD whose video is on disk
into a pair:

- **clip**: 3 s before the moment to 2 s after it, sampled at 2 fps (10
  frames);
- **text**: the comment's piece about that moment, cut the way the corpus's
  reviews cut a message (a port of cuttlefish's `corpus_reviews::segments`:
  from one moment to the next, a short lead-in joins its moment, a bare "W2"
  joins the next). The moment as written (`94s`) is removed from the front
  so the text does not spell out the timer the HUD shows; links, mentions
  and emoji ids go.

Hard negatives: per video, `max(4, 2 × pairs)` clips at random times at
least 6 s from every moment. The corpus today: 154 VODs, 611 moments, 136
aligned (after reading the HUD of the two YouTube VODs that were on disk
with timers waiting), of which 64 with the video on disk and text worth
keeping (54 placed by the HUD, 10 by a written time; 23 S2, 41 S3; 15
authors; 59 distinct clips, since a few comments point at the same
moment). The other 72 aligned moments are on YouTube VODs not downloaded
yet; 276 wave timers wait for their video's wave table.

## Features (frozen, cached)

| kind | what | shape per clip or text |
|---|---|---|
| `siglip` | SigLIP 2 base-patch16-256 (Apache-2.0) image features of each frame | [10, 768] |
| `hud` | the same of the top-left 35% × 30% of the frame (wave, timer, eggs) | [10, 768] |
| `idm` | the IDM v2 (`runs/v2/best.pt`) per-frame tokens (transformer output before the heads) over three 64-frame windows at 30 fps starting 3, 1.5 and 0 s before the moment, averaged every 16 frames | [12, 512] |
| text `e5` | `intfloat/multilingual-e5-small` (MIT), `passage:` prefix, mean pooled and normalised, as the Cuttlefish store | [384] |
| text `siglip` | SigLIP 2's text tower (64 tokens) | [768] |

Computing all of it for 125 clips and 64 texts takes 2 min 20 s on the
RTX 4070 SUPER with 4 decoding workers (`nice -n 10`), under 2 GB of GPU
memory.

## Models

- **(a) zero-shot**: SigLIP image features averaged over the frames against
  its text feature, cosine similarity; also the HUD crop and both summed.
- **(b)–(d) heads**: per feature kind a LayerNorm and one linear layer to a
  64-wide embedding, mean (or one-query attention) pooled over the clip's
  tokens and summed over kinds; the text side a LayerNorm and one linear
  layer; symmetric InfoNCE with a learned temperature, the hard negatives
  as extra candidates in the text-to-clip direction. Regularisation for
  tiny data: dropout 0.3 and Gaussian noise 0.1 on the normalised inputs,
  20% of a clip's tokens dropped, weight decay 0.05, full-batch AdamW at
  1e-3, early stopping on two training videos kept aside (patience 30
  steps, at most 400).

Evaluation is by **video** (several VODs share a video): 5 folds, each
pair scored while its video is held out, repeated over 3 seeds (mean ±
std over seeds). Comment→clip and clip→comment rank the true match among
all 64 pairs' clips or comments embedded by that fold's heads; **within
video** ranks a comment's clip among its own video's clips (pairs and hard
negatives, 8.4 candidates on average).

## Results

| model | comment→clip R@1 | R@5 | R@10 | median rank | clip→comment R@1 | R@5 | R@10 | median rank | within-video R@1 | MRR |
|---|---|---|---|---|---|---|---|---|---|---|
| chance (N = 64) | 0.02 | 0.08 | 0.16 | 32.5 | 0.02 | 0.08 | 0.16 | 32.5 | 0.12 | 0.30 |
| (a) zero-shot SigLIP, frames | 0.02 | 0.06 | 0.20 | 34.0 | 0.03 | 0.06 | 0.14 | 32.5 | 0.08 | 0.27 |
| (a) zero-shot SigLIP, HUD crop | 0.03 | 0.12 | 0.17 | 25.5 | 0.03 | 0.11 | 0.19 | 26.5 | 0.16 | 0.35 |
| (b) SigLIP frames ↔ E5 | 0.00 | 0.04 ± 0.01 | 0.08 ± 0.04 | 29.5 ± 2.7 | 0.01 ± 0.01 | 0.06 ± 0.02 | 0.20 ± 0.03 | 24.0 ± 0.8 | 0.09 ± 0.03 | 0.29 ± 0.02 |
| (b) + HUD crop | 0.01 ± 0.01 | 0.04 ± 0.01 | 0.08 ± 0.04 | 33.2 ± 3.1 | 0.03 ± 0.01 | 0.08 ± 0.02 | 0.17 ± 0.04 | 24.5 ± 1.9 | 0.09 ± 0.02 | 0.29 ± 0.01 |
| (b) SigLIP frames ↔ SigLIP text | 0.00 | 0.02 ± 0.01 | 0.07 ± 0.04 | 32.2 ± 4.9 | 0.01 ± 0.01 | 0.11 ± 0.05 | 0.21 ± 0.05 | 24.3 ± 2.9 | 0.10 ± 0.03 | 0.30 ± 0.02 |
| (b) attention pooling | 0.00 | 0.04 ± 0.01 | 0.08 ± 0.03 | 29.5 ± 2.7 | 0.01 ± 0.01 | 0.06 ± 0.02 | 0.20 ± 0.03 | 23.8 ± 1.0 | 0.09 ± 0.03 | 0.29 ± 0.02 |
| (c) IDM tokens ↔ E5 | 0.02 ± 0.01 | 0.06 ± 0.01 | 0.11 ± 0.02 | 34.8 ± 4.9 | 0.01 ± 0.01 | 0.07 ± 0.01 | 0.14 ± 0.03 | 32.8 ± 5.2 | 0.11 ± 0.01 | 0.31 ± 0.01 |
| (d) SigLIP + IDM ↔ E5 | 0.02 ± 0.01 | 0.05 ± 0.04 | 0.11 ± 0.03 | 37.0 ± 2.9 | 0.03 ± 0.02 | 0.07 ± 0.01 | 0.16 | 27.5 ± 2.0 | 0.14 ± 0.02 | 0.32 ± 0.01 |

Everything is within noise of chance. The differences between rows (a
median rank of 24 against 32, the HUD crop's within-video 0.16) are what 64
queries and 3 seeds produce by luck: one query moving 10 ranks changes a
recall by 0.02, and the seed-to-seed spread of the within-video R@1 is
0.05 to 0.16 for the same model. Nothing here should be read as "the HUD
crop helps" or "the IDM helps".

What the diagnostics say:

- **The heads can fit the data.** Trained on all 64 pairs without holdout
  they reach R@1 0.88 in-sample (the rest are comments sharing one clip)
  with or without the regularisation, so the pipeline learns; it just
  learns nothing that carries to an unseen video. With a video held out the
  early stop fires after 9 to 19 steps: the first steps already fit
  video identity.
- **Video identity is the easy signal.** A clip's nearest other clip (mean
  SigLIP feature) is on the same video 80% of the time (chance 12%), and a
  comment's nearest other comment (E5) 44% of the time: stage, weapon,
  author and vocabulary tie a video's clips and comments together, and
  that is what 50 training pairs on 10 videos teach. Held out by video,
  none of it transfers.
- **Learning curve** (comment→clip, SigLIP ↔ E5; training pairs per fold
  before the two early-stopping videos are taken): 13 pairs R@1 0.00,
  median rank 38.5; 26 pairs 0.00, 32.5; 38 pairs 0.01, 31.7; 51 pairs
  0.00, 29.5. With SigLIP + IDM: 0.00 / 37.7, 0.02 / 37.5, 0.02 / 40.8,
  0.02 / 37.0. Flat at chance: there is no trend to extrapolate from.

Timing: 3 seeds × 5 folds of one configuration take about 35 s on the CPU
(full-batch, N ≤ 51); the whole table, with two learning curves, under 10
minutes after the features.

## How many pairs

The learning curve gives no slope, so the estimate is reasoning, not
measurement. The comments name perhaps 20 to 30 recurring themes (which
boss to kill first, egg throwing and pickups, positioning against the
basket, ink management, stalling, specials) over stages, weapons and two
games. Linear probes on frozen CLIP-class features typically need tens of
examples per concept to be reliable, and each concept has to be seen on
several videos so that video identity cannot stand in for it. That puts
"beats chance reliably" (within-video R@1 around 0.25 against 0.12) at
roughly **300 to 500 pairs on 50 or more videos**, and "useful" (within-
video R@1 above 0.5, the point where it would rank moments better than a
reader who only has the comment's text and the HUD timer, which is what
places the pairs today) at **a few thousand pairs**. The corpus can supply
about 400 to 500 aligned pairs once the 85 YouTube VODs are downloaded and
HUD-aligned (611 moments today, 276 timers waiting for a wave table), so
it reaches the first mark, not the second, on its own. More pairs of this
kind are worth having, but the representation needs to change for the
second mark.

## What to add next

1. **Finish the corpus**: download and `corpus align` the YouTube VODs,
   rerun `build-pairs`, `features` and `train` (an hour of machine time).
   This is the cheap test of the estimate above.
2. **Detector features once ~200 frames are labelled**: boxes per class
   (bosses, lessers, golden eggs, basket, teammates) turned into a small
   per-frame state vector (counts and coarse positions per class, plus
   the HUD state the `gameplay-vision` reader gives: wave, timer, eggs,
   quota). This is what the comments talk about ("the steelhead on the
   right", "eggs on the grates"), a few dozen numbers instead of 768, and
   far more sample-efficient; it also makes the negatives meaningful
   (same video, different bosses on screen).
3. **Cheaper supervision from the same comments**: tag each comment with
   the glossary's entities (bosses, specials, "egg", "basket") and train
   per-entity classifiers on the clip features (multi-label, dozens of
   positives each) before a contrastive head; the contrastive objective
   over free text is the least sample-efficient use of these 64 texts.
4. **HUD crop features** stay in the cache (`hud` kind) and cost nothing;
   with a few hundred pairs, test them again alone and with the frames.
5. **Model-side fixes** for the next run: multi-positive InfoNCE for
   comments that share a clip, batches drawn within a video (in-batch
   negatives then match the within-video task), and comment paraphrases
   (an LLM, or the corpus's translations) to multiply the text side.

## Commands

```bash
# The corpus file (the studio's Knowledge/corpus/vod-review.jsonl by default)
uv run agentzero-vtext --work runs/vtext build-pairs [--corpus .../vod-review.jsonl]
# Frozen features on the GPU (nice, 4 workers; refuses while the studio records)
nice -n 10 uv run agentzero-vtext --work runs/vtext features --idm runs/v2/best.pt
# Heads, cross-validated by video; --fractions adds a learning curve
uv run agentzero-vtext --work runs/vtext train --video siglip,idm --text e5 [--pool attention] [--fractions 0.25 0.5 0.75]
# SigLIP zero-shot and the table of runs
uv run agentzero-vtext --work runs/vtext eval --zero-shot siglip-e5-mean idm-e5-mean siglip+idm-e5-mean
```

Code: `src/agentzero/vtext/` (`pairs`, `features`, `model`, `train`,
`evaluate`, `cli`); tests in `tests/test_vtext.py`. This run's work folder
(pairs, features, results) is `~/.cache/claude-scratch/vtext/`.
