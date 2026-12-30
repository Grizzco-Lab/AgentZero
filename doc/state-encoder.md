# State encoder

This page covers the state encoder (`src/agentzero/state/`): what it learns
from signals the game itself shows, the store it trains on, the gate that
judges it, and v2's things on screen and sound, with the table of every wave's
stage, weapon, mode, tide and event read along the way.
[`state-encoder.html`](state-encoder.html) draws the design.

`src/agentzero/state/` learns Salmon Run's game state from signals the game
itself shows, with no human labels: the policy (a causal transformer on
the IDM's frozen tokens with a pooled SigLIP 2 scene vector) copies what is
on screen and never starts a shot with purpose, and no frozen encoder read
a shot's start above AUC 0.71 on the player's held-out jobs
(`doc/agentzero-whiteboard.html`, section 11). The encoder is DINOv2
ViT-S/14 (`facebook/dinov2-small`, 22M, fully fine-tuned) on 448 x 252
frames (18 x 32 patches), pooled to one state vector and 4 x 4 cells per
frame, and a 4-layer causal transformer (7M) over 16 frames at 10 Hz
(1.6 s); its heads predict, from each frame's state, what the HUD shows
(the timer, the eggs over the quota, the players standing, the wave), the
recorder's own state (carrying a golden egg, at the basket with the
deliver prompt, down) and what happens next (an egg picked up within 2 s,
the team's count rising within 5 s, the recorder down within 3 s), and
from each patch token the ink ownership map (the team's ink and Salmonid
ink). `agentzero.state.signals` reads the signals from 720p frames:

- the HUD's numbers by procon-rs's reader and the crew's icons as
  `agentzero.corpus.eggs` reads them (the egg counter cleaned per wave);
- the golden egg badge under an icon (a yellow mark while that player
  carries an egg; it pops in about 0.25 s after the pickup and goes out at
  the throw); the icons are not in a fixed order, so the recorder's own is
  the one whose badge goes out at the player's throws (the controller's A
  presses, or the IDM's labels for a corpus job);
- the deliver prompt (the A button of the "deliver" pill at the bottom of
  the screen, a template in `prompt.json`, the same in every language; it
  shows only at the basket: half of the player's eggs are thrown from a
  distance without it);
- the team's ink hue from the standing icons' background (red, pink,
  purple and yellow teams so far) and, per 14 x 14 patch, the share of the
  team's ink and of Salmonid ink (teal, hue 140 to 200 degrees; the
  player's recordings at 155, Azu's streams at 185); water and fog of a
  teal hue pass where they are saturated enough, which is rare.

The ink tank's level comes from the experiment agent's reader
(`runs/scores/ink/<session>.jsonl`, the player's sessions only): a
regression head weighted 1 at a frame the squid-form gauge was read on
and 0.3 where its input-only counter estimated it, scored on the gauge
frames. Objectness maps (`agentzero.state.objectness`, SAM 2.1 tiny
prompted with a grid of points every fifth store frame; of each prompt's
masks the best-scored one when it scores 0.85, covers 0.1 to 6% of the
frame and touches no edge: the eggs, the basket, the players and the
Salmonids, not the ground) are a dense head on the frames that have one.
Being hit has no clean cue (the screen's edges darken only at the death
view itself), so there is no "hit within 2 s" target yet.

```bash
# The store: your 29 job segments and a 20 h subset of Azu's jobs, 448x252 at 10 Hz
# (H.264 CRF 20, a keyframe every 16 frames, 14 KB a frame; runs/state-store)
uv run agentzero-state-store --sessions --jobs runs/night-scripts/cells-encode-subset.txt --ink --index
uv run agentzero-state-train --out runs/state/v1 --steps 10000 --batch 8   # the encoder
uv run python -m agentzero.state.probe --targets --out runs/state/probe --splits runs/night-scripts/splits-v2.json
uv run python -m agentzero.state.probe --features runs/state/v1/best.pt --name v1 --control --out runs/state/probe
uv run python -m agentzero.state.probe --score --out runs/state/probe       # the gate
uv run python -m agentzero.state.live --checkpoint runs/state/v1/best.pt    # ms a frame live
uv run python -m agentzero.state.objectness                                 # SAM 2 objectness maps (runs/state-objects), for --objects
```

Every video is read once, sequentially (the corpus lives on a Dropbox
mount that caches what it reads); each entry of the store is one
`frames.mp4`, the signals (`signals.npz`), the ink maps (`ink.npz`, a
second pass over the stored frames once the team's hue is known) and
`meta.json`, and `index.json` lists them with each one's own icon. Store
frame `k` is frame `3 k` of the IDM's caches. Training holds out the
`val` sessions of `splits.json` whole and every 13th corpus video
(`val_azu`); `metrics.jsonl`, `args.json`, `last.pt` and `best.pt` are
what the Pipeline reads for any run. The gate (`probe.py`) repeats the
night agent's onset probe: every third counted frame of the player's job
sessions, ridge probes fitted on the six longest training jobs and scored
on the held-out ones, for a shot's start within 0.5 s (the policy's own
state: 0.71), a throw's start, the next turn, a shot's stop and a swim's
start (the refill), on the encoder's state, its cells and its frame token,
against the pretrained backbone before training.

## v2: what is on screen, by kind, and the game's sound

What decides shooting and moving is the scene: which Salmonids and
threats are where, where the teammates are, and what the player hears
coming. Two label-free pieces add that, and the player only names
groups instead of drawing boxes:

- **Things on screen** (`agentzero.state.discover`): SAM 2.1 tiny
  prompted with a grid of points on 40 frames of every store entry; each
  mask that SAM 2 is sure of, holds when its threshold moves, covers
  0.03 to 12% of the frame, touches no edge and is not the HUD gets a
  DINOv2 embedding (the square crop around it at 224 x 224: the class
  token and the patch tokens under the mask); spherical k-means groups
  them into 64 clusters, and the naming sheet (`sheet.html`: example
  crops with the mask outlined, frames with the box, where on screen,
  a name field, alike clusters side by side) saves the names as
  `object-names.json` (the same name merges clusters, "junk" drops one). The
  store-wide pass (`--pass`: 1 Hz in the player's sessions, 0.25 to
  0.5 Hz in the corpus) keeps every mask with its cluster and its
  embedding in the clusters' PCA space, so that names or a new
  clustering need no GPU; `agentzero.state.classes` turns them into the
  class targets: per patch the group covering it (`class_map`), per
  frame which groups are on screen (`present`) and the one nearest the
  crosshair, its offset and size (`nearest`).
- **The game's sound** (`agentzero.state.audio`): each session's sound
  (Opus, the game's alone) as a log-mel spectrogram, 64 bands at 100
  columns a second, both channels (`audio.npz` beside the frames); a
  store frame hears the 0.1 s up to it. `agentzero.state.sounds` finds
  the onsets (spectral flux peaks, about four a second), groups them by
  what each adds over the sound before it, and lines every group up with
  what happens around it: the player's presses, deaths, a crew member
  going down, pickups, deliveries, the waves, and with the class
  targets each group of things appearing on screen (`see:<group>`); the
  sound sheet (`sounds.html`: clips, the mean shape, when each event
  comes with it, what each sound warns of) takes names the same way
  (`sound-names.json`).

The v2 model hears and sees by kind: each frame gets one more token, its
0.1 s of sound through a small MLP (a learned "no sound" token where
there is none: Azu's streams, early sessions, and a quarter of the
training windows so that it works without), and three more heads: the
class map from the patch tokens, `present` and `nearest` from the state;
one more predictive head, `crew_down_3s` (the HUD's players standing fall
within 3 s). The probe's `--mute` scores a hearing model without its
sound. `--distill W` keeps the frame encoder's tokens near a frozen copy
of the pretrained backbone (v1 forgot what the frozen features knew of
the next turn), and the weapon in hand (`agentzero.state.weapons`: per
wave from Grizzco's banner, every store entry, `weapons-store.json`)
is a head and, with `--weapon-input`, an input (hidden in half the
training windows).

**The gate reads each target within each weapon class.** When a shot
starts depends on the weapon (3% of the roller's examples start a shot
within 0.5 s, 25% of the shooter's), and one ridge over every weapon
ranks frames badly across them, which the pooled AUC mixes in; the
probe's `per_weapon` scores each class (Charger, Roller, Brella, Shooter
in the held-out jobs; the weapon per wave from `weapons-store.json`) and
the gate reads their mean (pooled is a footnote). The policy's state is
scored on the same examples. `--targets --azu` makes the same targets on
Azu's held-out videos from the IDM's labels of his actions (fitted on 12
jobs of the training videos, scored on 30 of the held-out ones,
`runs/state/probe-azu`). On the player's held-out jobs, a shot's start:
v1's cells 0.679, v2d's frame token 0.672 and state 0.667, v5's cells
0.658, the policy's state 0.672 (pooled 0.710), the frozen DINOv2 0.588;
a throw's start v2d 0.949 against the policy's 0.929; the next turn
stays the policy's (0.76 against at most 0.63), which sees its own
presses. Training with the frozen backbone's tokens kept near (v2d:
`--distill 1.0`) held the most; the sound (v2), the weapon as an input
and Azu's mixed sound (v3: a shot's start 0.638, the Shooter's waves
below chance) and the names (v5) added nothing to the gate. The sound
was dropped (the player: its groups are a jumble).

**Labels checked by eye.** The banner reader (`agentzero.state.weapons`)
read 2 of the player's 76 waves wrong and about a tenth of Azu's: frames
without the banner (the extra wave shows none), Grizzco's rare weapons
and the "?" of a random one at 0.60 to 0.70, a flat patch divided by
almost nothing; it now reads only frames that show the banner's dark box,
needs 0.745 and a lead of 0.03 over the second, and floors a flat patch
(588 of 702 waves read).

**Every wave's stage, weapon and mode** (`agentzero.state.waves`,
`runs/scores/waves.json`): one row per wave of the corpus's jobs (Azu's
903 and the 11 other players' 524, the dives too) and the player's 27 job
sessions, 4,345 waves, each field with a confidence and its source. Only
the frames needed are decoded, on the CPU (the lead-in, 60 to 8 s before
wave 1 at 1 fps, and each wave's countdown, 12 to 1 s before it), and kept
in `~/.cache/nosnap/waves`.

- **Stage** (4,296 waves): the name under Salmon Run's logo on the intro's
  title card (its white letters with their dark outline), matched against
  names read by eye on a contact sheet of every group of alike names (`NAMED`:
  13 of Lean's 14 stages, in Japanese, English and both Chinese scripts);
  one name's frames score 0.99 against each other, two names at most 0.57,
  so a job takes the best from 0.85 with a lead of 0.15, else none (4,043
  waves). A job without a title frame takes its rotation window's stage
  (229): the run of jobs around it of one mode whose title frames read one
  stage and whose weapons stay four (a rotation hands out four), 0.85 with
  read frames on both sides, 0.75 on one side when two of its weapons are
  the window's; never a private job's or one of a Big Run at several sites.
  An Eggstra Work job without one takes its event's stage, a Big Run job
  its Big Run's (24). The 49 left: names under one channel's live chat,
  highlight reels, jobs cut before their intro.
- **Weapon** (4,303): the banner reader on every countdown frame that shows
  the box after the last "?" of a random weapon (the icon 116 px wide at a
  fixed place; the three frames most like it read again at 110 to 122 px),
  at the reader's 0.745 with a lead of 0.03, or 0.70 with a lead of 0.15
  (the Bloblobber scores 0.74; 3,741 waves); a Grizzco weapon from its
  orange notice (its icon tilted: 0.5 with a lead of 0.15; 313); the
  King Salmonid's (extra) wave a weapon of its own: the game hands one out
  again, its banner up 2 to 6 s after the start (`waves extras`; until 29
  December the rows kept wave 3's, wrong on nearly every regular shift: of
  272 read jobs it was never wave 3's, and in 229 of the 230 whose four
  weapons are known it was the one the player had not held). An unread one
  stays unread. The five videos without a readable banner hand out
  Grizzco's weapons ("?" then the notice): 226 of their 234 waves.
- **Mode** (every job): Eggstra Work from five waves, or its event's stage
  and weapons on its date (110 jobs); Big Run from a Big Run stage (on a
  Big Run's date in Inkipedia's list, or not listed: Wahoo World on
  2026-09-13) or a Big Run's date (249); private from the private room
  ("waiting for the host's choice") or the "Retry?" prompt in the lead-in,
  private jobs on both sides, or a title with scenario codes (76); normal
  (1,019) from matchmaking or the catalog's panel after the pay (public),
  from public jobs on both sides, for a session from a top player's public
  jobs on its stage that day, else at 0.6. No session is the tutorial.
- **Checks**: the reader's earlier reads (3 frames a wave) agree on all
  1,347 waves both read; no rotation window holds more than four weapons;
  no Eggstra Work job a weapon outside its event's four. The 30 September
  sessions' cards name Marooner's Bay (its Simplified Chinese name in
  Lean's table).
  `~/.cache/claude-scratch/agentone/waves-check.html` shows 40 sampled
  waves (title card, banner and the lead-in's evidence beside the labels)
  with a Wrong tick per field; Save writes `waves-check.json`.

**Each wave's tide, night-wave event and the HUD's weapon**
(`agentzero.state.intros`, added to every row of `waves.json` by `waves
table`, each with a confidence and its source): read from each wave's
intro, about 15 s a wave decoded again on the CPU (10 to 5.5 s before its
start the tide graphic, the countdown's last seconds the crew icons, GO
Grizzco's first message; `~/.cache/nosnap/waves/intros`, 1.1 GB). Of the
4,127 waves before an extra wave, as of 7 October (4,381 waves of 1,466
jobs):

- **Tide** (4,081: normal 2,134, low 1,018, high 929): the tide graphic,
  a translucent grey skyline with green water whose wavy line stands at
  y = 462, 568 or 680 (720p) for high, normal or low tide. Under the true
  line red and blue drop and green gains on red whatever the ink, so its
  step, the median over the columns left of the weapon banner, stands out
  (from 0.6 with a lead of 0.4). Checked against Grizzco's first message:
  outside Big Run the ordinary and the event lines never come at low tide
  and the low tide has lines of its own (the horde on the dried-up land,
  Cohock Charge, the Giant Tornado's, fog's and the Mothership's low tide
  lines), so the two agree on 3,304 waves and disagree on 1; a Big Run
  says its own line at every tide and the events' plain lines at low tide
  too. The extra wave shows its King Salmonid's title instead (unread).
- **Event** (4,054: none 3,021, The Griller 216, The Mothership 165, Fog
  138, Cohock Charge 122, Goldie Seeking 104, Giant Tornado 104, Rush 98,
  Mudmouth Eruptions 86; Lean's `CoopEvent_*` keys): Grizzco's first
  message at GO, its white letters and orange keywords on the radio box's
  dark panel, against 241 messages named by eye in Japanese, English and
  both Chinese scripts (`NAMED_MESSAGES`: each event's line, the low
  tide's, an ordinary wave's and a Big Run's), from 0.75 with a lead of
  0.1 over another event's lines; every frame is read, since the Giant
  Tornado's second line ("the basket is far, a Golden Egg counts as two")
  follows within two seconds. The extra wave: none.
- **The HUD's slot** (1,443 of 1,466 jobs, 4,096 waves): the top left's
  four crew tiles, in the order of the banners on the helicopter, each
  against every weapon's icon at 48 px (their colours correlated over the
  icon's opaque pixels, the team's ink behind left out). The player's slot
  holds the weapon wave 1's banner names (a later wave's banner settles a
  tie); each wave's slot agrees with its banner on 4,020 waves and
  disagrees on 1 (a job whose waves 2 and 3 show different ink: two jobs
  joined in the index). 75 are unclear: 30 with the player down in the
  countdown (a grey cross on a dark tile), 23 with the banner's weapon in
  no slot, 22 without a banner read, of which 17 take the slot's weapon
  (0.7 or 0.8). Grizzco's scenario jobs, everyone holding his weapon, keep
  no slot.
- `~/.cache/claude-scratch/agentone/waves-check-2.html` shows the 30 most
  doubtful waves (the slot against the banner, the tide graphic against the
  message, tide and event reads near their thresholds, weapons from the
  HUD alone), each with the frames its reads came from and a link to the
  video at the wave's start, a Wrong tick per field; Save writes
  `waves-check-2.json`.

**Naming the things on screen, in rounds.** The strict pass keeps few
Salmonids: on the 678 frames the player labelled in the Inkspector, SAM 2
scored under 0.8 half to two thirds of the Chums, Cohocks and Goldies,
the 12 x 21 grid missed a third of the Snatchers, the edge rule a third
of the Stingers and Steelheads, and the few kept went to whatever
cluster they resembled (`runs/state/discover/audit.json`). Round 2
(`round_two`, `object-names-2.json`) split again the clusters round 1
named as things, prefilled with their names; the relaxed pass
(`--pass --relaxed`: score from 0.5, stability 0.7, edges kept, a 15 x 27
grid) and round 3 (`round_three`, `object-names-3.json`) cluster its
masks afresh, carry a name where a centre lies within 0.85 of a named one
(a round 2 group lies a median 0.92 from its parent; different names
rarely pass 0.7) and show only the new or unsure groups with the nearest
names as suggestions. `classes --names2` takes round 2's names over round
1's; `classes --relaxed DIR --names3` names the relaxed pass's masks by
round 3. The seeded search (`agentzero.state.seeds`) ranks the relaxed
masks by their likeness to the player's Inkspector boxes of each kind,
for a yes/no sheet.

```bash
uv run python -m agentzero.state.discover --masks                     # 40 frames an entry (GPU)
uv run python -m agentzero.state.discover --cluster 64 --sheet        # clusters and the naming sheet
uv run python -m agentzero.state.discover --pass [--sessions-only] [--max-minutes N]   # every entry (GPU)
uv run python -m agentzero.state.classes [--names object-names.json]            # class targets
uv run python -m agentzero.state.audio --sessions-only                # the sessions' sound
uv run python -m agentzero.state.sounds [--classes runs/state-masks]  # sound groups, what they warn of, the sheet
uv run agentzero-state-train --out runs/state/v2 --audio --classes runs/state-masks --objects runs/state-objects
uv run python -m agentzero.state.probe --features runs/state/v2/best.pt --name v2 --mute --out runs/state/probe
uv run python -m agentzero.state.weapons                              # the weapon per wave (banner)
uv run python -m agentzero.state.waves read --workers 4               # every job's frames (CPU, the mount)
uv run python -m agentzero.state.waves weapons                        # the weapon per wave
uv run python -m agentzero.state.waves extras                         # the extra waves' weapons (the videos again)
uv run python -m agentzero.state.waves strips                         # the names to read by eye (NAMED)
uv run python -m agentzero.state.waves stages                         # the stage per title frame
uv run python -m agentzero.state.waves screens                        # private room, Retry?, matchmaking, pay
uv run python -m agentzero.state.waves table                          # runs/scores/waves.json
uv run python -m agentzero.state.waves check                          # the check page
uv run python -m agentzero.state.intros read --workers 4              # each wave's intro frames (CPU, the mount)
uv run python -m agentzero.state.intros tides                         # the tide graphic's water line
uv run python -m agentzero.state.intros slots                         # the crew icons against the banner
uv run python -m agentzero.state.intros messages                      # Grizzco's messages to name by eye (NAMED_MESSAGES)
uv run python -m agentzero.state.intros events                        # the event per wave
uv run python -m agentzero.state.waves table                          # adds tide, event and the HUD's slot to waves.json
uv run python -m agentzero.state.intros check                         # the check page of the doubtful waves
uv run python -m agentzero.state.probe --targets --azu --out runs/state/probe-azu   # the gate on Azu's held-out videos
uv run python -m agentzero.state.discover --pass --relaxed --masks-out runs/state-masks-relaxed   # the relaxed pass (GPU)
uv run python -m agentzero.state.classes --relaxed runs/state-masks-relaxed --names3 object-names-3.json
uv run agentzero-state-train --out runs/state/v3 --audio --classes runs/state-masks --weapons runs/scores/weapons-store.json --weapon-input --distill 1.0
```
