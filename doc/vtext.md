# Video-text contrastive experiment

Can a CLIP-style model tell which moment of a Salmon Run VOD a review
comment is about? First try, on the #vod-review corpus as it stands
(2026-09-27): **64 pairs on 14 videos**. Verdict: with this little data,
nothing beats chance; the pipeline (`agentzero-vtext`) is in place to rerun
as the corpus grows, and the way forward is a more structured
representation rather than more of the same.

**v1** ([below](#v1-275-pairs-on-54-videos)) reran it on 275 pairs on 54
videos: the text still adds nothing measurable, and neither do
multi-positive InfoNCE, within-video batches or per-entity probes from the
glossary. The sections up to "What to add next" are v0 as written.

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

## v1: 275 pairs on 54 videos

Rerun on the corpus after the 76 YouTube VODs were downloaded and
HUD-aligned (`corpus/vod-review.jsonl` of 2026-09-27 00:37, snapshot in the
work folder). **Verdict: still no sign that the comment's text picks out
its moment.** Four times the pairs moved no metric that depends on the
text. What rose above chance is a prior over clips: a commented moment
looks unlike a random clip of the same video. That prior is enough to
explain every "win" below.

### Data

611 moments, 305 aligned (225 by the HUD, 75 by a written time, 5 by a
link), 304 of them on a video on disk. After cleaning, **275 pairs on 54
videos** (209 placed by the HUD, 61 by text, 5 by a link; 69 S2, 206 S3;
43 authors), with 482 hard-negative clips. 81 pairs share their clip with
another comment (225 distinct clips): several reviewers answer the same
moment. 231 moments still wait for the HUD. Most (114) are on a video
whose wave table exists: a timer without a wave ("30s") in a video of
several waves, which the build rightly leaves unplaced. Another 63 are on
the 5 downloaded videos without a table, and the rest on videos not on
disk. A later corpus would add perhaps 50 to 100 pairs.

Features for 601 new clips took 38 minutes (`nice -n 10`, 4 workers). The
host was loaded (another agent's CPU-heavy ingest, load 35 to 60), so
decoding dominated; GPU memory peaked at 6.9 GB with the IDM. Each
training configuration takes 1 to 2 minutes on 4 CPU threads.

### Changes

- **Evaluation**: a clip shared by several comments is now one candidate.
  In v0 the copies tied with the true clip, and a tie counted as a miss.
  Two controls are new:
  - **within, text-free**: the same within-video ranking for a query
    that ignores the comment (the mean of all comment embeddings);
  - **among commented**: ranking only among the video's commented clips,
    without the hard negatives. It is reported with the comment and
    text-free.

  Text is doing work only where a column beats its text-free twin.
- **Multi-positive InfoNCE** (`--multi`): every comment on a clip counts
  that clip as its match, in both directions.
- **Within-video batches** (`--batch video`): each comment is contrasted
  only with its own video's clips (pairs and hard negatives), the task the
  within-video metric measures. `--batch both` adds this loss to the
  all-pairs loss.
- **Glossary entities** (`agentzero-vtext entities`, see below).

### Results

Same protocol as v0: 5 folds by video, 3 seeds, mean ± std over seeds.
Within-video candidates: 23.5 per query on average. Among-commented
chance: 0.17 (videos with more than one commented clip).

| model | comment→clip R@1 | R@5 | R@10 | median rank | clip→comment R@1 | R@5 | R@10 | median rank | within-video R@1 | MRR | within, text-free R@1 | among commented R@1 | among commented, text-free R@1 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| chance (N = 275) | 0.00 | 0.02 | 0.04 | 138.0 | 0.00 | 0.02 | 0.04 | 138.0 | 0.08 | 0.22 | 0.08 | 0.17 | 0.17 |
| (a) zero-shot SigLIP, frames | 0.01 | 0.02 | 0.05 | 134.0 | 0.00 | 0.03 | 0.04 | 137.0 | 0.12 | 0.27 | 0.18 | 0.22 | 0.22 |
| (a) zero-shot SigLIP, HUD crop | 0.00 | 0.02 | 0.05 | 138.0 | 0.00 | 0.03 | 0.04 | 133.0 | 0.09 | 0.25 | 0.14 | 0.19 | 0.22 |
| (a) zero-shot SigLIP, both | 0.00 | 0.03 | 0.06 | 132.0 | 0.01 | 0.03 | 0.03 | 136.0 | 0.13 | 0.28 | 0.19 | 0.22 | 0.20 |
| (b) SigLIP frames ↔ E5 | 0.01 ± 0.01 | 0.03 ± 0.01 | 0.05 ± 0.01 | 160.3 ± 5.9 | 0.01 | 0.02 ± 0.01 | 0.05 ± 0.01 | 121.0 ± 2.4 | 0.20 ± 0.02 | 0.36 ± 0.01 | 0.20 ± 0.01 | 0.25 ± 0.02 | 0.23 ± 0.01 |
| (b) + HUD crop | 0.01 | 0.02 ± 0.01 | 0.03 ± 0.01 | 166.0 ± 10.6 | 0.01 | 0.03 ± 0.01 | 0.06 ± 0.01 | 118.7 ± 4.2 | 0.19 ± 0.01 | 0.34 ± 0.02 | 0.20 | 0.24 | 0.23 ± 0.01 |
| (b) HUD crop alone | 0.01 | 0.02 ± 0.01 | 0.04 ± 0.01 | 173.7 ± 12.7 | 0.01 | 0.02 ± 0.01 | 0.05 ± 0.01 | 129.0 ± 5.9 | 0.18 ± 0.02 | 0.35 ± 0.01 | 0.18 ± 0.01 | 0.21 ± 0.01 | 0.21 ± 0.01 |
| (b) SigLIP frames ↔ SigLIP text | 0.01 | 0.02 ± 0.01 | 0.04 ± 0.02 | 157.7 ± 11.1 | 0.00 | 0.02 ± 0.01 | 0.05 ± 0.01 | 131.0 ± 3.3 | 0.17 ± 0.01 | 0.33 ± 0.01 | 0.20 ± 0.02 | 0.23 | 0.23 ± 0.01 |
| (b) attention pooling | 0.01 ± 0.01 | 0.03 ± 0.01 | 0.05 ± 0.01 | 160.3 ± 5.9 | 0.01 | 0.02 ± 0.01 | 0.05 ± 0.01 | 121.0 ± 2.4 | 0.20 ± 0.02 | 0.36 ± 0.01 | 0.20 ± 0.01 | 0.25 ± 0.02 | 0.23 ± 0.01 |
| (c) IDM tokens ↔ E5 | 0.00 | 0.01 ± 0.01 | 0.02 | 157.3 ± 4.6 | 0.00 | 0.01 | 0.03 ± 0.01 | 129.3 ± 4.2 | 0.15 ± 0.01 | 0.31 ± 0.01 | 0.17 ± 0.01 | 0.22 | 0.21 ± 0.01 |
| (d) SigLIP + IDM ↔ E5 | 0.01 | 0.02 ± 0.01 | 0.02 ± 0.01 | 154.3 ± 8.2 | 0.00 | 0.02 ± 0.01 | 0.03 ± 0.01 | 115.7 ± 5.7 | 0.19 ± 0.04 | 0.35 ± 0.03 | 0.19 ± 0.02 | 0.24 ± 0.04 | 0.22 ± 0.01 |
| (b) multi-positive | 0.01 | 0.02 | 0.03 | 158.3 ± 16.9 | 0.00 | 0.02 ± 0.01 | 0.04 ± 0.01 | 120.3 ± 9.0 | 0.19 ± 0.01 | 0.34 | 0.18 ± 0.01 | 0.23 ± 0.01 | 0.21 ± 0.01 |
| (b) multi-positive, within-video batches | 0.00 | 0.00 | 0.02 ± 0.01 | 162.0 ± 2.2 | 0.00 | 0.02 | 0.05 ± 0.01 | 120.7 ± 6.9 | 0.19 ± 0.01 | 0.34 ± 0.01 | 0.18 | 0.22 ± 0.01 | 0.22 ± 0.01 |
| (b) multi-positive, both losses | 0.01 | 0.02 ± 0.01 | 0.04 ± 0.01 | 156.0 ± 2.4 | 0.00 | 0.02 ± 0.01 | 0.04 ± 0.02 | 124.3 ± 2.9 | 0.19 ± 0.01 | 0.35 ± 0.01 | 0.19 | 0.23 ± 0.02 | 0.23 |
| (d) multi-positive, both losses | 0.01 | 0.02 | 0.03 ± 0.01 | 161.0 ± 7.3 | 0.00 | 0.02 ± 0.01 | 0.04 | 128.7 ± 2.1 | 0.18 ± 0.01 | 0.33 ± 0.01 | 0.17 ± 0.01 | 0.23 ± 0.01 | 0.22 ± 0.01 |
| (b) + HUD, multi-positive, both losses | 0.01 ± 0.01 | 0.02 ± 0.01 | 0.04 ± 0.02 | 159.0 ± 19.8 | 0.01 | 0.03 | 0.05 ± 0.01 | 117.7 ± 7.8 | 0.19 ± 0.01 | 0.35 ± 0.01 | 0.19 ± 0.02 | 0.23 ± 0.01 | 0.23 ± 0.01 |

How to read it:

- **Across videos, nothing.** Comment→clip and clip→comment recalls sit at
  chance for every model. The median ranks are skewed the same way for all
  of them, which says nothing about the text: 155 to 175 for comment→clip
  (worse than chance) and 115 to 130 for clip→comment (better). The gallery
  mixes the held-out pairs with training pairs that the fold's heads
  already pull together, so a held-out comment prefers training clips.
- **Within a video, a clip prior, not the text.** Every trained head
  reaches within-video R@1 0.15 to 0.20 against 0.08 chance, about double
  v0's 0.09. The text-free query does as well (0.17 to 0.20), and so does
  zero-shot SigLIP without the comment (0.18, better than with it, 0.12).
  The cause is measurable: 24% of the random hard negatives fall outside a
  wave (lobby, intermission, results, by the wave tables), against 3% of
  the commented moments. A head that knows "this is the middle of a wave"
  wins within the video. Among the commented clips alone, the comment adds
  0.00 to 0.03 over its text-free twin (0.25 against 0.23 at best, within
  one seed-std).
- **The cheap model-side ideas did not help.** Multi-positive InfoNCE and
  within-video batches (alone or added to the all-pairs loss) change
  nothing beyond noise. With every head stopping early after 14 to 28
  steps, the loss has little to shape. Attention pooling is identical to
  mean pooling: its query starts at zero, so the attention is uniform, and
  it does not move in that many steps. The IDM tokens are, if anything,
  worse than SigLIP.
- **Learning curve** (within-video R@1 / text-free / among commented, by
  training pairs per fold): SigLIP ↔ E5 55 pairs 0.21 / 0.20 / 0.23, 110
  pairs 0.18 / 0.19 / 0.21, 165 pairs 0.19 / 0.19 / 0.22, 220 pairs 0.20 /
  0.20 / 0.25. With multi-positive and both losses: 0.19 / 0.20 / 0.22,
  0.19 / 0.19 / 0.20, 0.20 / 0.19 / 0.24, 0.19 / 0.19 / 0.23. Comment→clip
  R@1 stays at 0.00 to 0.01 throughout. The curve is flat from 55 to 220
  pairs: v0's estimate that 300 to 500 pairs would beat chance through the
  text is not borne out at 275.

### Glossary entities

`agentzero-vtext entities` tags each comment with the Cuttlefish
glossary's entities. The glossary is read from the knowledge folder, read
only:
- stat.ink's `terms/*.json`: the boss, event and special lists of S2 and
  S3, English and Japanese names;
- `glossary-user.toml`: the approved techniques, mechanics, attacks and
  parts, plus approved aliases, so "lids", "adds", "snatcher" and "rayed"
  count.

Matching is case-free, allows a plural and ignores the separators between
words. 139 entities; 205 of the 275 comments name at least one. A clip
takes the entities of every comment about it (175 of 225 clips have one).
For each entity with at least 8 clips on 4 videos (24 entities), an
L2-regularised logistic regression on the clip's mean frame features
(standardised) is scored by video held out (5 folds, 3 seeds). The
question it answers: "is a Stinger being discussed at this moment?"

Three references:
- **null σ**: the spread of a random score's AUROC;
- **zero-shot**: SigLIP's similarity to "a screenshot of Splatoon Salmon
  Run showing {name}";
- **the generic control**: one probe for "some entity is named here",
  whose held-out score is used for every entity. It shows as the second
  number in each probe cell.

| entity | clips | videos | base rate | null σ | zero-shot | siglip AUROC | hud AUROC | idm AUROC | siglip+idm AUROC |
|---|---|---|---|---|---|---|---|---|---|
| Lesser Salmonids (category) | 51 | 28 | 0.23 | 0.05 | 0.50 | 0.56 / 0.50 | 0.56 / 0.44 | 0.50 / 0.53 | 0.55 / 0.53 |
| Egg snatcher (enemy) | 36 | 24 | 0.16 | 0.05 | 0.45 | 0.58 / 0.47 | 0.56 / 0.40 | 0.48 / 0.49 | 0.67 / 0.49 |
| Steelhead (boss) | 35 | 20 | 0.16 | 0.05 | 0.49 | 0.62 / 0.48 | 0.56 / 0.45 | 0.49 / 0.51 | 0.58 / 0.52 |
| Steel Eel (boss) | 29 | 17 | 0.13 | 0.06 | 0.48 | 0.56 / 0.48 | 0.45 / 0.37 | 0.60 / 0.53 | 0.61 / 0.45 |
| Stinger (boss) | 27 | 18 | 0.12 | 0.06 | 0.47 | 0.57 / 0.47 | 0.54 / 0.55 | 0.52 / 0.57 | 0.59 / 0.52 |
| Flyfish (boss) | 25 | 22 | 0.11 | 0.06 | 0.45 | 0.65 / 0.53 | 0.59 / 0.45 | 0.54 / 0.54 | 0.62 / 0.57 |
| Drizzler (boss) | 20 | 17 | 0.09 | 0.07 | 0.41 | 0.49 / 0.43 | 0.61 / 0.55 | 0.57 / 0.54 | 0.61 / 0.45 |
| Fish Stick (boss) | 20 | 17 | 0.09 | 0.07 | 0.47 | 0.47 / 0.46 | 0.51 / 0.41 | 0.47 / 0.45 | 0.41 / 0.48 |
| boss luring (technique) | 19 | 16 | 0.08 | 0.07 | 0.66 | 0.42 / 0.51 | 0.49 / 0.55 | 0.63 / 0.48 | 0.46 / 0.52 |
| Inkjet (special) | 19 | 13 | 0.08 | 0.07 | 0.45 | 0.51 / 0.43 | 0.70 / 0.37 | 0.52 / 0.52 | 0.53 / 0.49 |
| Maws (boss) | 19 | 15 | 0.08 | 0.07 | 0.43 | 0.51 / 0.59 | 0.62 / 0.48 | 0.44 / 0.55 | 0.54 / 0.63 |
| Scrapper (boss) | 18 | 15 | 0.08 | 0.07 | 0.48 | 0.42 / 0.54 | 0.37 / 0.53 | 0.38 / 0.49 | 0.44 / 0.50 |
| Slammin' Lid (boss) | 17 | 12 | 0.08 | 0.07 | 0.50 | 0.36 / 0.48 | 0.50 / 0.39 | 0.34 / 0.41 | 0.29 / 0.47 |
| Chinook (boss) | 14 | 12 | 0.06 | 0.08 | 0.54 | 0.46 / 0.61 | 0.32 / 0.41 | 0.48 / 0.58 | 0.53 / 0.64 |
| Big Shot cannon (part) | 12 | 9 | 0.05 | 0.09 | 0.53 | 0.55 / 0.43 | 0.37 / 0.42 | 0.48 / 0.62 | 0.53 / 0.50 |
| Boss cycle (mechanic) | 12 | 10 | 0.05 | 0.09 | 0.56 | 0.51 / 0.53 | 0.52 / 0.36 | 0.54 / 0.53 | 0.49 / 0.52 |
| Aggro (mechanic) | 10 | 8 | 0.04 | 0.09 | 0.60 | 0.56 / 0.57 | 0.57 / 0.47 | 0.53 / 0.53 | 0.51 / 0.50 |
| Flipper-Flopper (boss) | 10 | 9 | 0.04 | 0.09 | 0.45 | 0.52 / 0.60 | 0.47 / 0.50 | 0.80 / 0.51 | 0.67 / 0.56 |
| Goldie (boss) | 10 | 9 | 0.04 | 0.09 | 0.69 | 0.68 / 0.50 | 0.66 / 0.48 | 0.69 / 0.55 | 0.64 / 0.48 |
| Rush (event) | 9 | 6 | 0.04 | 0.10 | 0.50 | 0.42 / 0.64 | 0.37 / 0.56 | 0.39 / 0.57 | 0.43 / 0.67 |
| Wave Breaker (special) | 9 | 5 | 0.04 | 0.10 | 0.50 | 0.56 / 0.59 | 0.66 / 0.41 | 0.55 / 0.49 | 0.69 / 0.55 |
| Big Shot (boss) | 8 | 7 | 0.04 | 0.10 | 0.49 | 0.48 / 0.61 | 0.59 / 0.45 | 0.64 / 0.56 | 0.54 / 0.56 |
| Flyfish missiles (attack) | 8 | 8 | 0.04 | 0.10 | 0.36 | 0.67 / 0.61 | 0.70 / 0.54 | 0.62 / 0.57 | 0.68 / 0.64 |
| Static bosses (category) | 8 | 6 | 0.04 | 0.10 | 0.56 | 0.74 / 0.64 | 0.56 / 0.57 | 0.59 / 0.60 | 0.69 / 0.69 |
| macro average |  |  |  |  | 0.50 | 0.54 / 0.53 | 0.54 / 0.46 | 0.53 / 0.53 | 0.56 / 0.54 |

The macro-average AUROC was also tested against 50 runs with the clips'
label sets shuffled together:

| features | macro AUROC | shuffled labels | p |
|---|---|---|---|
| siglip | 0.537 | 0.487 ± 0.023 | 0.02 |
| hud | 0.536 | 0.488 ± 0.023 | 0.02 |
| idm | 0.533 | 0.476 ± 0.029 | 0.06 |
| siglip+idm | 0.555 | 0.484 ± 0.025 | 0.02 |

(0.02 is the smallest p that 50 shuffles can give.) So the probes find
something real, but the generic control finds almost all of it (0.53 to
0.54 with the frame features). The probes mostly learn "a moment
reviewers name things at", not which entity. Held out by video, the
cross-validated null sits below 0.5, as it does with this few positives.

Per entity, nothing survives the multiple comparisons. Among 96 probe
cells the best are Flipper-Flopper on the IDM (0.80, 10 clips, 3.3σ),
Egg snatcher on SigLIP + IDM (0.67, 3.4σ) and Static bosses on SigLIP
(0.74, 2.4σ). That is what the tail of 96 draws looks like, and none of
them is consistent across feature sets. Zero-shot SigLIP is at 0.50 on
average: it cannot name Salmon Run bosses from a frame.

Two reasons this was likely to fail:
- **Mention is not presence.** A comment names a boss that is off
  screen, about to spawn, or was dealt with earlier ("kill the stinger
  first"). The bosses the comments name most (Steelhead, Stinger,
  Flyfish, Steel Eel, lessers) are on screen in most wave clips anyway.
- **One 768-wide global feature per frame at 256 × 256**, from a 480p
  YouTube frame, cannot resolve a Stinger in the distance.

### Recommendation

1. **Stop scaling the free-text contrastive setup.** Four times the data,
   two loss changes and three feature kinds leave the text's
   contribution at 0.00 to 0.03 R@1 inside a video, with a flat learning
   curve. The rest of the corpus (perhaps 50 to 100 more pairs) will not
   change that; keep the pipeline and rerun it for free, but do not spend
   effort on it.
2. **If it is rerun, draw hard negatives inside waves** (the wave tables
   give the spans). Otherwise within-video R@1 measures a gameplay
   detector. Keep the text-free and among-commented columns: they are the
   ones that show whether text matters.
3. **Supervise with what is on screen, not with what is said.** The
   detector being trained (`agentzero-detect`, boxes per boss, lesser,
   egg, basket) gives per-frame counts and positions. Those are the entity
   labels this probe lacked, and they can be checked against the comments
   afterwards: does "kill the stinger" co-occur with a Stinger on screen?
   Comments then serve as retrieval keys (the Cuttlefish expert-comment
   index already does this) rather than as a training signal for vision.
4. **The glossary tagger is worth keeping** for the retrieval side: it
   tags 75% of the comments. It could filter expert comments by the
   bosses a detector sees, which needs no training.

## Commands

```bash
# The corpus file (the studio's Knowledge/corpus/vod-review.jsonl by default)
uv run agentzero-vtext --work runs/vtext build-pairs [--corpus .../vod-review.jsonl]
# Frozen features on the GPU (nice, 4 workers; refuses while the studio records)
nice -n 10 uv run agentzero-vtext --work runs/vtext features --idm runs/v2/best.pt
# Heads, cross-validated by video; --fractions adds a learning curve
uv run agentzero-vtext --work runs/vtext train --video siglip,idm --text e5 [--pool attention] [--fractions 0.25 0.5 0.75]
#   --multi: multi-positive InfoNCE; --batch video|both: contrast within the video
# Glossary entities of the comments, one probe per entity (+ shuffled-label null)
uv run agentzero-vtext --work runs/vtext entities [--permutations 50]
# SigLIP zero-shot and the table of runs
uv run agentzero-vtext --work runs/vtext eval --zero-shot siglip-e5-mean idm-e5-mean siglip+idm-e5-mean
```

Code: `src/agentzero/vtext/` (`pairs`, `features`, `model`, `train`,
`evaluate`, `entities`, `cli`); tests in `tests/test_vtext.py`. Work
folders (pairs, features, results): v0 `~/.cache/claude-scratch/vtext/`,
v1 `~/.cache/claude-scratch/vtext2/` (with the corpus snapshot, the
`run_all.sh` that trains every row, and `table.md`). Training runs on the
CPU; set `OMP_NUM_THREADS=4` on a shared host.
