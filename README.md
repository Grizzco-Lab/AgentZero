# AgentZero

AgentZero is the machine-learning side of
[Grizzco Lab](https://github.com/Grizzco-Lab/procon-rs). It set out to learn
Splatoon 3's Salmon Run from video the way OpenAI's
[VPT](https://arxiv.org/abs/2206.11795) learned Minecraft. An inverse
dynamics model (IDM) watches a window of past and future frames and reads the
Pro Controller at each one, which it learns from our own recordings, where
the lab kept the true input beside the picture. The IDM then labels hours of
top players' streams with the presses it reads, and policies learn to play by
imitating those labels. When imitation did not produce a player, the work went
on to reinforcement learning on the real game, in a software console.

[Field notes](https://article.cjr.host/grizzco-lab/notes.html) ·
[Story](https://article.cjr.host/grizzco-lab/story.html) ·
[IDM download](https://apps.cjr.host/grizzco-lab/download/idm/) ·
[Grizzco Lab](https://github.com/Grizzco-Lab/procon-rs)

## Where it stands

**The IDM reads the controller off the picture, on footage like ours.** On
three whole jobs it never saw (35,455 frames), IDM v4 follows the camera's
turn at r 0.84 sideways and 0.71 up and down, and reads swimming and shooting
at frame F1 0.92 and 0.82. Most other buttons are rough, the exact frame a
press starts is often missed, and the special and the d-pad are close to
useless. It learned from 1.49 hours of our recordings, with one player, one
controller and its settings, and mostly one stage. The
[download](https://apps.cjr.host/grizzco-lab/download/idm/) is a standalone
script with the v4 weights, and it needs none of this repository's code.

**No policy we trained has learned to play.** From late September to late
October, 264 policy runs learned by imitation, from the IDM's labels of top
players' video and from our own play. Live on the Switch they moved without
purpose or froze: imitation learned to carry on the motion the picture showed
instead of deciding what to do, and none of the offline scores we tried
foretold how a policy would play. In early November, learned policies played
2,165 jobs of the real game in a software console, and away from the
hand-written teacher they banked no golden egg and cleared no wave.

**Reinforcement learning stopped on 7 November 2026,** and the effort moved
to a hand-written bot in Grizzco Lab (`crates/grizzco-bot`), which clears
wave 1 in about nine jobs of ten at the lowest hazard and in none of 6,661 at
hazard 100%. The lab still calls on AgentZero: its Predictor runs
`agentzero-predict` and `agentzero-play`, its Vision app asks the detector
served from here, its Inkspector follows boxes with the SAM 2 tracker served
from here and scores sessions with `agentzero-session-reward`, and its
Pipeline shows the experiment queue that `agentzero-queue` keeps.

## Setup

AgentZero needs [uv](https://docs.astral.sh/uv/) and Python 3.14 (pinned in
`.python-version`), a Rust toolchain, FFmpeg (`ffmpeg`, `ffprobe` and its
libraries, used by torchcodec), an NVIDIA GPU with a driver for CUDA 13, and a
checkout of [procon-rs](https://github.com/Grizzco-Lab/procon-rs) next to this
one (`../procon-rs`): its `crates/gameplay-data` crate defines the recording
format and the per-frame alignment, and `uv sync` builds its Python module
(`gameplay_data`) with maturin as an editable dependency, rebuilding it when
its Rust sources change.

```bash
uv sync
uv run python -c "import torch; print(torch.__version__, torch.cuda.is_available(), torch.cuda.get_device_name(0), torch.cuda.get_device_capability(0))"
```

PyTorch, torchvision and torchcodec come from the PyTorch `cu130` wheel index
(see `pyproject.toml`). The first training run downloads ResNet-18's ImageNet
weights into `~/.cache/torch`.

The data stays outside the repository: the recorded sessions
(`AGENTZERO_DATASET`), the top players' corpus (`AGENTZERO_CORPUS`), and
`runs/`, where the checkpoints, scores and experiment queue live. Four files
at the root are data the tools keep up to date: `calibration.json` (each
session's video delay), `controllable.json` (the frames in which the game
ignores the controller), `sessions.json` (each session's tags, game settings,
waves and camera turn fit) and `splits.json` (the IDM's training and
validation frames). The tests and the linter:

```bash
uv run pytest            # tests on the real sessions use AGENTZERO_DATASET
uv run ruff format
uv run ruff check
```

## Commands

Each command runs with `uv run`, and `--help` lists its options.

| Command | What it does | Page |
|---|---|---|
| `agentzero-refresh` | After new recordings, calibrate, mask, tag and split the new sessions; with `--train`, also train an IDM, label every session and score the run | [IDM](doc/idm.md) |
| `agentzero-calibrate`, `agentzero-controllable` | Measure each session's video delay, and find the frames in which the game ignores the controller | [Data](doc/data.md) |
| `agentzero-labels`, `agentzero-overlay` | Write a segment's true labels as JSON lines, and draw a session's actions onto its video | [Data](doc/data.md) |
| `agentzero-split`, `agentzero-train`, `agentzero-eval` | Split the sessions, train an IDM and score its predictions against the truth | [IDM](doc/idm.md) |
| `agentzero-predict` | Label a session, or any video, with an IDM checkpoint | [IDM](doc/idm.md) |
| `agentzero-corpus`, `agentzero-label-corpus` | Collect top players' jobs from YouTube, and label a corpus with the IDM | [Corpus](doc/corpus.md) |
| `agentzero-detect`, `agentzero-detect-serve`, `agentzero-track-serve` | Train and run the Salmon Run detector, and serve it and SAM 2's tracker to the lab | [Detector](doc/detector.md) |
| `agentzero-state-store`, `agentzero-state-train` | Build the state encoder's store of frames and signals, and train the encoder | [State encoder](doc/state-encoder.md) |
| `agentzero-play` | Run a policy on a video, the lab's capture or the Switch | [Playing](doc/playing.md) |
| `agentzero-rewards`, `agentzero-session-reward` | Read each job's events and rewards off the HUD, and score a recorded session by the RL reward | [Rewards](doc/rewards.md), [RL](doc/rl.md) |
| `agentzero-queue`, `agentzero-win11` | Keep the experiment queue and its storage guard, and feed the Windows VM's GPU from it | [Queue](doc/queue.md) |
| `agentzero-vtext` | Test whether a contrastive model matches review comments to their moments in a video | [Video and text](doc/vtext.md) |

The frame policies of September have commands of their own
(`agentzero-policy-tokens`, `agentzero-policy-train`, `agentzero-policy-eval`,
`agentzero-policy-score`, `agentzero-inventory`, `agentzero-scene`,
`agentzero-future-train`, `agentzero-future-eval` and `agentzero-value`),
which the [policy whiteboard](doc/agentzero-whiteboard.html#h-scripts)
describes. Later work runs as modules, such as
`uv run python -m agentzero.policy.event_train`, and each page lists its own.

## Documentation

Each part has a page under `doc/` with its commands and the numbers measured
along the way:

| Page | What it covers |
|---|---|
| [Data](doc/data.md) | Sessions and their alignment frame by frame, the video delay, controllable frames and practice sessions, clips, and the labels format |
| [IDM](doc/idm.md) | The inverse dynamics model: its design, the steps from recordings to labels, its loss and training, its scores |
| [Corpus](doc/corpus.md) | Top players' jobs collected from YouTube, checked by the HUD, cut and marked for dives, the player's own archive, and the catalog of every wave |
| [Detector](doc/detector.md) | The Salmon Run detector and its services, and the pseudo-boxes and checks of the perception gate |
| [State encoder](doc/state-encoder.md) | The game's state learnt from what the screen shows, and every wave's stage, weapon, mode, tide and event |
| [Playing](doc/playing.md) | `agentzero-play`, and how a policy's probabilities become presses and stick pushes |
| [Event policy](doc/event-policy.md) | ev1, which predicts when shooting and moving start and stop, and the lessons of VPT and the Counter-Strike agent |
| [Pixel policies](doc/pixel-policy.md) | ev12 and ev13, which read the frames through an encoder of their own, and why ev13 stood still live |
| [Rewards](doc/rewards.md) | Each job's events and rewards read off the HUD, checked against the results screens |
| [RL](doc/rl.md) | Reinforcement learning on the real game in a software console |
| [Queue](doc/queue.md) | The experiment queue, Pause and Start, the storage guard and the Windows GPU's runner |

Write-ups from along the way keep their dates and what was believed then. The
HTML pages open in a browser from a checkout.

- [IDM whiteboard](doc/idm-whiteboard.html): the IDM's network layer by layer,
  what each version changed, and whether it is better than its numbers.
- [Policy whiteboard](doc/agentzero-whiteboard.html): the policy of late
  September, what it learns from and in which order, its real-time loop, and
  what v0 to v2 learned.
- [State encoder plan](doc/state-encoder.html): the state encoder as planned on
  30 September 2026.
- [AgentOne](doc/agentone.html): the model line that followed the copycat
  diagnosis, built in gates, with its
  [kickoff notes](src/agentone/README.md) and
  [Gate 1: perception](src/agentone/perception.md).
- [Findings](doc/findings.md): one row per experiment from ev3 to ev8, with its
  verdict.
- [Improvements](doc/improvements.md): what helped since 9 October and what
  did not, one line each with its number.
- [Video and text](doc/vtext.md): whether a model can tell which moment of a
  video a review comment is about; on the data there was, the text added
  nothing measurable.

The [field notes](https://article.cjr.host/grizzco-lab/notes.html) tell the
same work as one story, each approach with its verdict:
[the IDM](https://article.cjr.host/grizzco-lab/notes.html#a-idm),
[labelling the top players](https://article.cjr.host/grizzco-lab/notes.html#a-labels),
[the first policies](https://article.cjr.host/grizzco-lab/notes.html#a-policies),
[the state encoder](https://article.cjr.host/grizzco-lab/notes.html#a-encoder),
[the detector](https://article.cjr.host/grizzco-lab/notes.html#a-detector),
[rewards](https://article.cjr.host/grizzco-lab/notes.html#a-rewards),
[the lessons of VPT](https://article.cjr.host/grizzco-lab/notes.html#a-vpt),
[sixty frames at a time](https://article.cjr.host/grizzco-lab/notes.html#a-chunks)
and [reinforcement learning](https://article.cjr.host/grizzco-lab/notes.html#a-rl).

## Licence

The code is under the [MIT licence](LICENSE). AgentZero is a personal
project, not affiliated with Nintendo; Splatoon and Salmon Run are Nintendo's.
