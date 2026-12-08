# Salmon Run detector

This page covers the object detector trained on the frames labelled in Grizzco
Lab's Inkspector and served to its Vision app: training, evaluation and
serving, where it stood on 1 October 2026, and the pseudo-boxes, check pages
and weak points made for AgentOne's perception gate. [Gate 1:
perception](../src/agentone/perception.md) has the gate, its numbers and the
larger D-FINE models that followed.

`src/agentzero/detect/` trains an object detector on the frames labeled in
the studio's Inkspector (`Annotations/<session>/<segment
stem>.objects.jsonl`, boxes as fractions of the frame, classes from
`classes.json`; only frames a person labeled count, and only their boxes:
prelabels still marked `by: model` are neither truth nor background until
accepted, so training paints them over in gray and the evaluation ignores
a detection that matches one). The model is D-FINE-S
(`ustc-community/dfine-small-obj2coco`, Apache-2.0, 10M parameters) from
transformers, pretrained on Objects365 and COCO, with a new head for our
classes, trained with D-FINE's own loss (`loss.py`): transformers' wiring
of it matches the last decoder layer's ground truth to the denoising
queries and shifts the auxiliary layers by one, so the queries inference
reads were trained as background (scores under 0.1, mAP50 0.02 on a
session never seen). Training augments with mosaic, colour, zoom-out, IoU
crops and flips at 640 px in float32, keeps an EMA of the weights and
saves the epoch with the best mAP50 on held-out frames: whole sessions
once two are labeled (the smallest, never the largest), else the last
fifth of each segment's labeled frames; `--all` holds nothing out, for the
model to serve once held-out runs have chosen the recipe. The labeled
frames are cached as PNG under `~/.cache/agentzero/detect`, decoded once by
seeking the recording (frame `n` at `n / fps`, as the Inkspector shows it).

```bash
D=~/DropboxRemote/SalmonRun/Dataset
uv run agentzero-detect status                       # frames and boxes per class, the split
nice -n 10 uv run agentzero-detect train --out runs/detect-cv [--epochs 60]   # held-out sessions
nice -n 10 uv run agentzero-detect train --all --epochs N --out runs/detect   # the served model
uv run agentzero-detect eval --checkpoint runs/detect/best   # AP50 / AP per class
uv run agentzero-detect predict $D/2026-09-25_13-06-16/video-01.mkv --start 0 --count 300 --step 10
uv run agentzero-detect-serve --port 7341 --checkpoint runs/detect/best
uv run python -m agentzero.detect.gate --checkpoint runs/agentone/perception/det-x/last --speed   # gate 1a on checked boxes (src/agentone/perception.md)
uv run python -m agentzero.track.compare --session 2026-09-27_15-20-03 --out runs/agentone/perception/track [--models tiny small:prompt]
```

`gate` scores a checkpoint on the boxes people made or checked: R@P80 and
AP50 per class against its target, precision and recall at the score it
ships with (`--threshold`, 0.5) and, with `--speed`, milliseconds a frame
on the GPU. `agentzero.track.compare` follows every labelled object from
the box a person drew with each SAM 2.1 size (`:prompt` keeps the drawn
margins around the mask, `agentzero-track-serve --fit prompt`) and scores
it on the boxes people drew after Follow.

`predict` writes prelabels (`by: model` with a score) to
`out/detect/<session>/<stem>.objects.jsonl`, merged by the studio's rule
(frames a person labeled are never touched), so `--out` may point at the
annotations file itself. `agentzero-detect-serve` is the detector as a local
HTTP service for the studio's Vision app, like `agentzero-track-serve` for
Follow: `GET /health`, `POST /detect` (`{"video", "start", "count", "step",
"min_score"}`, JSON lines per frame) and `POST /detect/image` (one JPEG or
PNG). Training and evaluation run at `nice` 10 and refuse to start while a
session is being recorded.

**Where it stands (2026-10-01).** The labels are 482 frames with 2,346
people's boxes, but 437 of the frames are 15 seconds of one Smokeyard job
recorded at 720p (2026-09-27_15-20-03), 44 come from one Spawning Grounds
job at 360p (2026-09-25_13-06-16, 38 of them still carrying 125 of
Follow's boxes nobody reviewed, and other objects there have no box at
all) and one from a third. Held out by session (the corrected loss, 60
epochs, AP50 at the last epoch; boxes of the class trained on / held out):

| class | trained on 15-20-03, scored on the 360p sessions (45 frames) | trained on the 360p sessions, scored on 15-20-03 (437 frames) |
| --- | --- | --- |
| golden_egg | 0.25 (561 / 7) | 0.03 (7 / 561) |
| player | 0.12 (556 / 13) | 0.12 (13 / 556) |
| chum | 0.03 (337 / 30) | 0.01 (30 / 337) |
| cohock | 0.01 (403 / 7) | 0.04 (7 / 403) |
| snatcher | 0.56 (106 / 2) | 0.00 (2 / 106) |
| goldie | | 0.00 (0 / 266) |
| smallfry, stinger, slammin_lid | 0 (none trained) | |
| mAP50 | 0.097 (transformers' loss: 0.023) | 0.034 |

Most errors are Salmonids called `player` and objects with no box. 120
epochs, frames read at a lower resolution (`--degrade 0.3`) and a frozen
backbone (`--backbone-lr 0`) move these within the noise of 2 to 30
held-out boxes a class: the labels, one clip of one stage, are the limit.
Boxes on more sessions and stages would lift it, with every object of a
labeled frame boxed (what has no box is learned as background) and
Follow's boxes accepted or deleted. `runs/detect/best` is trained on all
482 frames for 60 epochs. On the 4070 SUPER (while a SAM 2 pass kept it
busy) the network takes 33 ms a frame at batch 1 and 12 ms at batch 8,
and the service decodes and detects 57 frames a second of a 720p
recording.

**Pseudo-boxes and ignore regions (AgentOne's gate 1).**
`agentzero.detect.pseudo` turns the masks named on the naming sheets into
weak labels: round 5b's groups, at similarity 0.74 or more to their
sub-group's centre (rounds 1 to 3 label parts: a Cohock's hat, a basket's
base), on the pass frames that hold one, decoded once at 720p into
`runs/agentone/perception/data` (`pseudo.jsonl` and `frames/`) and held out
by session and by video as the policies are. Every other thing on those
frames is an ignore region: training does not push a prediction covering
one towards background (`loss.PartialLoss`) and the evaluation does not
count it. `train --pseudo DIR` adds them; the held-out numbers come per set
(`user`: your boxes, `sessions` and `videos`: pseudo-boxes) with the recall
at precision 0.8 beside AP. `agentzero.detect.check` builds the check page:
30 held-out frames (your sessions, Azu's held-out videos and his test video)
with the detector's boxes, a "wrong" tick per box and a "missed" tick per
frame, kept in the browser, and Save writes `perception-check.json`.
`agentzero.detect.weakpoints` gathers candidates for each boss's weak point
(a class of its own, boxed only while it shows) from two cheap sources: the
masks on and just above the bosses' pseudo-boxes, clustered into a naming
sheet of at most 30 cards (`object-names-6w.json`), and where your
crosshair sat on a boss while you fired just before it went (the detector's
tracks on your sessions' store frames, your true ZR and R), its median per
boss proposing a box checked on a yes/no sheet (`weak-aim-check.json`).
`agentzero.detect.dense` samples the weak points where they show, the
second before a kill (your sessions' kills with your true ZR and R, Azu's
with the IDM's, at the store's 10 Hz): SAM 2 prompted on each boss and at
the reticle (found on each frame: it moves with the aim), the masks that lie
in that second more than seconds before, clustered into a naming sheet of
at most 30 cards (`object-names-7d.json`). `agentzero.detect.selfcheck`
groups the detector's own boxes of the lesser Salmonids, eggs, Goldies and
players on training sessions and jobs for a yes/no sheet (`selfcheck.json`).
Gate 1 is scored on boxes people made or checked only
(`agentzero.detect.gate`): your boxes and the check pages' verdicts
(`agentzero.detect.verified`; `check --need` picks the frames for the
classes that cannot be measured yet, and a click on a thing with no box
becomes a box through SAM 2). Ignore regions spare only the classes their
thing may be. The gate, the labels' check by eye and the numbers:
`src/agentone/perception.md`.

```bash
uv run python -m agentzero.detect.pseudo manifest && uv run python -m agentzero.detect.pseudo decode
uv run agentzero-detect train --pseudo runs/agentone/perception/data \
    --val-sessions 2026-09-25_13-06-16 2026-09-25_11-26-22 --out runs/agentone/perception/det-a
uv run python -m agentzero.detect.check --checkpoint runs/agentone/perception/det-a/last --out check.html
uv run python -m agentzero.detect.weakpoints near                 # runs/agentone/perception/weak/sheet-6w.html
uv run python -m agentzero.detect.weakpoints detect --checkpoint runs/agentone/perception/det-a/last
uv run python -m agentzero.detect.weakpoints aim                  # weak-aim.html, aim-kills.json
uv run python -m agentzero.detect.weakpoints detect --checkpoint runs/agentone/perception/det-a/last --azu --every 6 --step 2
uv run python -m agentzero.detect.dense                           # dense/sheet-7d.html
uv run python -m agentzero.detect.selfcheck                       # selfcheck/selfcheck.html
uv run python -m agentzero.detect.verified --check ~/Downloads/perception-check.json
uv run python -m agentzero.detect.gate --checkpoint runs/agentone/perception/det-b/last --json gate.json
uv run python -m agentzero.detect.check --checkpoint runs/agentone/perception/det-b/last --need gate.json \
    --detections runs/agentone/perception/weak/aim-detections*.jsonl --out check-2.html
```
