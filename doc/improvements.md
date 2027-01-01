# What helped, and what did not

Every change from 2026-10-09 on that has a number, one line each. The first part is [findings.md](findings.md): the policies that learned from videos, up to 2026-10-08. Linear GLAB-114 asks for this table; add a line whenever something lands.

## The ten lines

Golden eggs brought home in a first wave at hazard 100 is the measure, the most by real games first. Gains measured in different worlds do not add up.

1. **Learning in an offline copy of the game** instead of on the console: real first waves went from 0 eggs and 22 s (the net before it) to 2.6 eggs and 66 s (12-28), then 6.94 ± 1.27 eggs and 74 s (12-31 evening). The first two are whole games on ten seeds, the last first waves on sixteen.
2. **A special weapon pressed by a rule:** 6.6 to 11.5 eggs offline with the Wave Breaker (64 waves, ± .7). Reported apart, because the goal is set without specials.
3. **Looking ahead before each move:** 3.0–3.3 to 5.7 eggs offline for the same net; in eight real waves 2.0 to 4.1 eggs, about two errors.
4. **The evening of 12-31 in real games** (new judge, new acts, truer world together): +2.06 ± 1.48 eggs and +13 ± 8 s on the same 16 seeds. The parts cannot be told apart there.
5. **The evening's list of new acts, chosen by the look:** +1.55 ± .79 eggs offline. The same list gives the net alone .00 ± .08.
6. **The learner's own critic as judge of the look,** with its plain pay: +.96 ± .41 eggs offline, and twice as many waves lived through.
7. **Plain pay learned from whole waves:** the net alone from 3.79 to 4.43 ± .05 eggs offline.
8. **Two wrong laws of the offline world mended:** lessers that die of the shots they really die of (+.59 ± .14 eggs), a tank that fills as soon as it really does (+.47 ± .10).
9. **The largest open gap is the Flyfish.** Within 8 s of a moment beside one the player is dead in 31% of real moments with the look, 16% offline; away from one the look's lives do arrive (5.2 ± 1.8% real, 3.9 ± 1.9% offline).
10. **After it the floor and the walking:** 36% of the living time is spent on foot without shooting (the owner 15%), and 15% of it on the grates (the owner 4%). A floor that were ours for nothing would be worth +2.42 ± .14 eggs to the net alone.

## How to read it

- **The task:** Salmon Run alone, Splattershot, Spawning Grounds at high tide, first wave (100 s), hazard 100, no special, unless a line says otherwise. November's and most of early December's work was at the lowest hazard. Dates are of 2026.
- **Real:** the game itself, on the software console. Nothing here was won on a Switch.
- **Offline:** a fast copy of the game's rules in which the net practises and is examined (`grizzco-bot`'s `gym`). **Net alone:** the policy plays by itself. **With looks:** before each move some ten tries are played about two seconds ahead in several offline worlds, and a critic judges where they end.
- **Course:** a prepared scene in the real game, not a normal wave.
- **Offline with looks, before 2027-01-01:** those looks ran in copies of the very world that goes on and knew what no player can (the first row of the next table). Such numbers are about an egg too high, and differences measured with them are open until they are measured again.
- **Errors** are one standard error, as the source gives it; no error written means the source has none. Sixteen real games carry ± 1.1 to 1.4 eggs and ± 6 to 7 s, so a gain of half an egg cannot show in one round. Offline, 1,024 waves of the net alone carry about ± .1 egg, 4,096 about ± .05, 64 waves with looks ± .4 to .8.
- **"Old egg world":** until the morning of 12-31 the offline world gave a killed boss's eggs at once instead of after 1.7 s. Egg numbers from before it cannot be laid beside later ones.
- **Partly void round:** 7 of the 16 games of the evening round as first played were void (17 to 20% of the frames never reached the bot). They were played again, and every number of that round here is counted over the sixteen whole games.
- **The owner:** the person whose own recorded games are the yardstick.
- **Where:** `GB_…` is a switch of the offline world and the bot, in procon-rs' local branch `coach-ask` unless another branch is named. `gap/…`, `coachask/…` and `specials/…` are folders of the project's scratch space on the lab's machine, not in git. GLAB numbers are Linear issues.

## What helped

### The offline world's truth

A mend here often costs eggs offline, because the world had been too kind. It is listed when it makes the world agree with the game.

| Date | What was changed | What it brought, and on which measure | Seen in a real game? | Where |
|---|---|---|---|---|
| 01-01 | **The world no longer throws the player about.** Since November every move in an exam began with a random step of .3 a unit on each axis (.38 on the average, up to .9), .15 in the practice and .3 in the worlds of every look, live ones too (`feet=`, `GB_LOOK_KICK`). It stood for the mind's errors about its own feet; the game does no such thing | Found with one table read from both: the feet's pace by how long they have been on the enemy's ink. The game .064, .046, .034, .027, .026 a frame; our world .065, .061, .050, .058, .048; without the shove .054, .042, .036, .033, .031. Our own ink and bare ground then agree within 3% too. The net alone +.26 ± .05 and +.17 ± .05 eggs (two nets, 4,096 waves each) | The next real round plays with looks without it | `practice95` (d21622c1 keeps the ink under the feet), `gap/117-judge` (`underfoot.py`, `underoff.py`, `leapt.py`) |
| 01-01 | **Offline looks no longer run in copies of the very world that goes on.** A copy holds what that world has already drawn: whom a Flyfish aims at, when its lids open, where a Scrapper turns. A live look begins from what can be read in the game and draws the rest. Now the offline one does too, and has all a live one has of its own player (`GB_LOOK_ROW=1`) | 7.07 ± .40 eggs to 6.13 ± .35 and, with the player's whole history handed on, 5.71 ± .32, for the same net on the same 128 waves. Found by holding what the offline world foretells against what the game brings, for the net alone and with looks apart: only the gain of the looks was missing | Nearer to it: five real rounds of 16 games brought 3.8 to 6.9 eggs, 5.2 in the mean; of the bosses that came 49% die offline, 44% really | branch `practice95` (bc81bc99, d65f5797), `gap/117-judge`, GLAB-117 |
| 12-31 | **Lessers that stood still for good after a Drizzler's death.** A dead Drizzler's rain bomb was kept as a boss without a place (`GB_SHELL_STRAYS=1`, since 13:12), and the lessers' crowding took it for a body in everybody's way (`GB_JAMS=1`) | 16 of 64 lives of the net alone (16% of all the time), 8 of 16 with looks (32%), none of 48 real games; mended, none of 64. Every number with looks of that afternoon and evening is void | The looks of the real games had it for the length of one look | `src104sting` (354af8e4, eef3b82b) |
| 12-31 | **A second Steel Eel is sent, and seen.** Offline only the first ever came, and the live looks made one body of both (`GB_EELS_ALL=1`) | Offline −.29 ± .02 eggs over 4,096 waves, −1.34 ± .12 in the 595 that have two at a time | Yes: the two waves that seven real rounds lost seven times each (14 games: .43 ± .20 eggs, 38 s) brought 3.50 ± 1.28 eggs, 63 s in 8 games, 4 of them with more than 2 eggs. Other changes of the evening were in too | `two-eels` (735cd548), `coachask/live/nt8e100` |
| 12-31 | **A Stinger fires again.** Ours fired one salvo and never another, so one that had fired looked harmless (`GB_STINGER_AGAIN=1`) | 12 of 12 that lived on fire again after 532 frames (real: 18 of 18, 533) | Not yet | `src104sting` (3e0e6126, 4bbc5bdc) |
| 12-31 | Deaths beside a Flyfish, held against the game once more | No gap: dead within 8 s 22.5 ± 3.7% with looks offline, 24.8 ± 3.7% really, 32.4 ± 4.1% by the net alone (129 moments) | Yes | `gap/104-source` |
| 12-31 | Who comes, how fast bosses die and what a salvo costs, held against the game's own rows | No fault but one. Sixteen waves: the same bosses in the same order, to within a second; kills a minute of a boss's presence 1.51 ± .08 offline, 1.49 ± .10 real (the owner 3.06 ± .32); HP a salvo of missiles 369 ± 26 offline, 412 ± 22 and 387 ± 25 real. The one gap: a second Steel Eel never comes offline (7 of 64 real waves have one); being mended | Measured on real rounds | `gap/104-source`, GLAB-108 |
| 12-31 | Flyfish missiles fall up to 4 units beside the player and are aimed 31 frames plus 1.9 a unit of distance after launch (before: exactly on the feet, always 95); kid and squid have their true hit boxes | Agrees with 841 real missiles. Net alone, 2,048 waves: both together +.11 ± .04 eggs, +.7 ± .4 s | In the evening round, not separable | branch `src104`, `gap/104-source`, GLAB-108 |
| 12-31 | The eggs of a killed boss fall for 1.7 s before they can be taken, and the net is told so | Player within 4 units as they land: 38% to 49% of kills. Cause of eggs left lying by the basket | Measured on real rounds; no egg gain shown by itself | `GB_EGG_FALLS`, branch `egg-falls` (95228574), GLAB-97 |
| 12-31 | A Fish Stick out of the gun's reach can be walked to and shot in the look (before: no such try existed) | Dead in 82% instead of 42% of the same 78 offline runs; 79% instead of 69% in 19 hard scenes | Not by itself | `GB_FISH_STANDS`, GLAB-104 |
| 12-31 | Starting moments cut from real games no longer carry the paint of one to two seconds later | Enemy ink under the feet read right in 71% instead of 36% | Not applicable | `GB_CUT_NOW`, GLAB-102 |
| 12-31 | A classifier that tells real from offline seconds, run after each round; it named the random shove of the feet as 1.6 times too large | Shove .3 to .15. The classifier still tells the two apart in .83 to .87, so the work is not done | Not applicable | `gap/89-foes`, GLAB-102 |
| 12-31 | The tank also fills while a squid is in the air | Agrees with 2,070 frames of the owner's jumps; opens the hops from patch to patch | On a course | `GB_AIR_FILLS`, GLAB-105 |
| 12-31 | A hovering Slammin' Lid's ring stops shots | Truth, no gain: the world had been .28 eggs a wave too kind | Not applicable | branch `curtain51` |
| 12-31 | Shots lobbed at a Scrapper from behind end in its roof and count for nothing | Truth, no gain: 184 real spells of such fire took no HP, offline they had counted. Older offline Scrapper numbers are void | Measured on 104 real games | `GB_SCRAP_COURSE`, GLAB-98 |
| 12-30 | A lesser dies of as many shots as in the game (a Chum had needed four) | +.59 ± .14 eggs and +.32 ± .11 bosses a wave offline (old egg world) | Not by itself | `GB_WORLD_SHARE`, GLAB-87 |
| 12-30 | The tank begins to fill 20 frames after a shot, not 30 | +.47 ± .10 eggs a wave offline (old egg world) | Not by itself | `GB_STEP_FIX=tank` |
| 12-30 | The ramps by the basket are walked up, not jumped like steps | +.2 eggs a wave offline (old egg world) | Yes for the act: 8.2 to 1.0 jumps a minute (8 games each); eggs not shown | `GB_RAMPS`, GLAB-87 |
| 12-30 | Shots already in the air are not counted twice in the look | Kills the look foretold that came true: 63% to 94% | Yes: a Steelhead hit during its raise died in it 4 of 4 times, before 11 of 27 | `GB_SPENT_SHOTS`, GLAB-87 |
| 12-29 | Bosses walk the ways they really walk, read from 1,608 bosses in 269 games | One-round kills from 86 real moments: 49% to 55% offline, real 57% | Measured against real games | `rollout/realways.rs` |
| 12-27 | Five kinds of bosses attack at their real rates, and danger is told in HP | Real and offline agree better; no single gain given | Not applicable | `GB_FIVE`, `GB_TOLL` |
| 12-23 | Lessers find their way by the game's own search (Coach Grizz, the hand-written bot) | Bites foretold within 3 frames: 69% to 81%; missed 25% to 9% | Measured on real rows | branches `bot2-stack…` |
| 12-17 | The bot's foresight corrected on the owner's games | Deaths foreseen that did not come: 89 to 48; deaths in the sea not foreseen: 24 to 1 | Measured on real rows | branches `bot2-stack7-mind…` |
| 11-25 | The Steel Eel's head moves by the game's own law | Middle error .13 units instead of .35 | Measured on real rows | branch `bot2-eel…` |

### Practice and pay

| Date | What was changed | What it brought, and on which measure | Seen in a real game? | Where |
|---|---|---|---|---|
| 01-01 | **Lessons only where the choice matters**: a moment's tries are run in one world first, and only where the best and the worst lie half an egg apart (one in five) in six more; the judge's memory goes on through a run and its words along it are averaged | An egg the judge promises between two moves was worth .24 in truth, now .72 ± .05 (seven rounds of 25,000 lessons whose move was drawn by lot, held against what the waves then brought). The net alone stays at +.29 ± .05 eggs over the start of the night (4,096 waves) | No | `gap/95-grates`, GLAB-73 |
| 01-01 | **The flight over the water is learnt, not ordered**: where it can be flown it is among a lesson's tries, whatever the net thinks of it | By itself, without looks: 5 flights in 100 waves before, 12 after 24 rounds, 11% less time on the grates (1,024 waves each); chosen four times as often where it pays as where it does not | Next round | branch `practice95`, GLAB-105 |
| 01-01 | **The practice learns from lessons** (`c116`): at one move in six all the net's own tries are run for a second in two worlds and judged, and the net learns from the last six rounds of them, where the plain practice learnt from what its waves brought | Net alone, 4,096 waves: 3.41 to 3.68 eggs (+.27 ± .05), at most two eggs 40% to 35%, in 13 rounds of 2.5 minutes; the plain practice brought +.06 in its last 30 rounds. Flat from the eighth round on; the mean of four rounds' nets +.29. A lesson holds the net's five likeliest moves of some three hundred: what it never does it cannot learn the worth of | Not yet | `gap/98-around/learner` |
| 12-31 | New plain pay, true to the whole wave: an egg home 1, a boss killed .5 to .7, alive at the end about a fresh wave's eggs (6.5), lessers nothing; all layers of the net learn | Net alone, 4,096 waves: **3.79 to 4.43 ± .05 eggs**. 3.79 is the net of 11:25, before the new pay; a later reading of the same night puts the start at 3.97. Life 56.4 to 60.0 s, bosses 3.84 to 3.73 | Its net alone was not seen better at 14:00 (4.88 ± 1.09 eggs against 6.0 ± 1.1); with its critic as judge in the evening round, yes | `coachask/ppo/s98a`, `gap/98-around`, GLAB-106 |
| 12-31 | The same pay, only the last layer learning | +.25 ± .06 eggs after 70 rounds, then flat (4,096 waves). The earlier +.34 is withdrawn | No | `coachask/ppo`, GLAB-106 |
| 12-31 | Spawning Grounds back to 70% of the practice, and an egg worth twice as much | Net alone, 1,024 waves, ± .1: 2.80 eggs (round 4600), 3.10 (4800), 3.89 (5000). The price alone: +8% eggs a minute in 37 rounds, no kill lost | Not by itself | GLAB-97 |
| 12-31 | A death costs 3 points in the practice | Deaths a minute .383 to .361 ± .004, kills 3.240 to 3.273, eggs level, over 60 rounds; part of the fall had begun before | Not by itself | GLAB-100 |
| 12-30 | A whole night of learning with walls among the things the net is told | Net alone 3.0–3.3 eggs (round 1751) to 3.8 (1800) on 12-29, and 3.7 to 5.1 (1860 to 3400) on 12-30 (old egg world) | Not by itself | `m1`, GLAB-73 |
| 12-29 | Less weight on far-off rewards (lambda .95 to .7), after counting how noisy the signal was | Moves needed to see an effect: 41 million to 6 million | Not applicable | `m1`, [rl.md](rl.md) |
| 12-29 | A rule walks the player to the Flyfish's launcher in a share of the practice, then lets go | First launcher bombed in 80 to 90% of waves that begin with a Flyfish, before 2%. Offline only; see GLAB-103 for how little of it arrives | No: 3 of 71 Flyfish died in five real rounds | `gym/guide.rs` |
| 12-29 | Two nets of one descent mixed (a quarter and three quarters of their weights) | The mix beats both (no number kept) | Not by itself | `m1` |
| 12-29 | Practice made like the exam: whole first waves from the go at hazard 60 to 100 | +.22 ± .04 eggs, +1.7 ± .7 points of waves cleared in 47 rounds, three times as fast as before | Not by itself | `rl.waves` |
| 12-28 | A charge for standing far in the west, where the net hid on the grates | It had spent 38% of its time there; charged until it stays at home (no number after it) | Not counted | [rl.md](rl.md) |
| 12-27 | A small net that teaches itself in the offline world | Better defaults: 47 s and 1.2 eggs to 55 s and 1.7 | Yes, at the lowest hazard: 75 s, .7 bosses, 1.6 eggs | c7bbf12, b56c414 |

### The looks ahead

| Date | What was changed | What it brought, and on which measure | Seen in a real game? | Where |
|---|---|---|---|---|
| 12-31 | The evening round: new judge, all new acts, truer world | **6.94 ± 1.27 eggs, 74 s, 4 of 16 alive at the end**, against the afternoon's 4.88 ± 1.09, 61 s, 1 of 16. By equal seeds +2.06 ± 1.48 eggs, +13 ± 8 s | Yes, 16 games each; 1.4 errors, so likely and not proven | `coachask/live/nt7whole` against `nt6h100` |
| 12-31 | The evening's whole list of acts, picked by the look | 8.89 ± .78 against 7.34 eggs, 45% against 33% alive, paired +1.55 ± .79 (64 waves with looks) | In the evening round | `gap/104-source`, [acts below](#acts-of-the-hands) |
| 12-31 | The look is judged by the learner's own critic and its plain pay, all on one scale (times four), not by the hand-made table and the old critic | 96 unseen waves with looks: 7.26 ± .42 against 6.30 eggs, 75.6 against 67.5 s, 33% against 16% alive; paired +.96 ± .41 eggs, −.29 ± .24 bosses, +8.1 ± 2.8 s. A second set of 64 waves: +.31 ± .56 eggs, +4.5 ± 4.1 s | In the evening round | `coachask/bot-price4`, GLAB-106 |
| 12-31 | A death costs 3 points in the look | Dead within 8 s from 87 moments before real deaths: 32.2% to 24.7% (−7.5 ± 3.1); 128 whole waves: +3.9 ± 1.7 s, +.30 ± .16 bosses, +.25 ± .23 eggs (old egg world) | Mixed: the first round with it was worse (1.81 against 3.94 eggs). At equal price the lives are saved, except beside a Flyfish | GLAB-100, GLAB-104 |
| 12-31 | The critic counts a kill as near the basket by where the boss fell | 67 of 354 kills had been given half their worth or twice it | Not by itself | `gap/71-critic` |
| 12-30 | Another plan must lead by .25 before the running one is dropped | Calmer play at the same kills | Yes: sharp turns 37 to 21 a minute, changes of the gun's target 104 to 66 | `gap/76-camera`, GLAB-92 |
| 12-30 | The looks pay for a kill what the critic expects for it (1.5 before, 2.5 to 5.3 expected) | The look no longer talks the net out of finishing a boss | Kills near the basket 2.28 ± .39 to 2.50 ± .48 a minute (8 games each): not proven | `GB_LOOK_PAY`, GLAB-87 |
| 12-30 | Looks on against looks off, in the real game, same eight waves | Real: 4.75 against 2.50 bosses, 4.1 against 2.0 eggs, 66 against 43 s, about two errors | Yes, 8 games each | `coachask/live` |
| 12-30 | A look every 6 frames instead of 8, its worlds begun early | A sixth less delay, 48 to 60 ms a look | Yes, measured live | `gap/82-latency` |
| 12-29 | The press of a special is decided by playing on with and without it | With looks, 64 waves, ± .7: none 6.6, Wave Breaker **11.5**, Killer Wail 11.3, Splashdown 10.7, Inkjet 7.3 eggs. Net alone, 256 waves, ± .2: 3.6 to 6.6 and 5.9 (old egg world) | Yes: six uses in 8 games, each worth it; mean 6.5 eggs, but the console ran at .58 to .97 of its speed | `specials/`, branches `coach-specials…`, GLAB-77 |
| 12-29 | The looks with the eggs' net of that evening | 3.0–3.3 eggs alone, 5.7 with looks (round 1751), 6.6 (round 1773) (old egg world) | See 12-30 | GLAB-72 |
| 12-28 | The looks at hazard 100 | Waves cleared .20 to .61 (64 waves, an easier world than today's) | See 12-30 | [rl.md](rl.md) |
| 12-27 | The first look ahead of the small net | See real | Yes, 10 games at the lowest hazard: 75 to 124 s, .7 to 1.6 bosses, 1.6 to 2.9 eggs | branch `coach-look` |
| 12-24 | Coach Grizz: bringing an egg home and a silent swim are beginnings of every look | Eggs home from the same moments .62 to 1.15 in 7 s, HP and kills the same (offline) | Not counted apart | `GB_TREE_HOME`, `GB_PURE_SWIM` |

### Acts of the hands

| Date | What was changed | What it brought, and on which measure | Seen in a real game? | Where |
|---|---|---|---|---|
| 12-31 | Quick stop: the inertia is cancelled with the opposite stick | The slide 1.0 instead of 1.9 units | In part: 5 of 14 fast stops, before 0 of 9; the aim is every one | GLAB-111 |
| 12-31 | The Drizzler's rain shell is shot back | Costs the net alone .148 ± .034 eggs offline; rain's HP loss 89 to 48 a wave | Yes: 5% of shells in reach (28 of 585) to 57% (25 of 44), then 78% (42 of 54); six Drizzlers died of their own, one the round before | branch `shell94`, GLAB-105 |
| 12-31 | A live squid keeps swimming instead of standing up when the gun is silent | See real | Yes: squid soon after the gun falls silent 43% to 68%; time as a squid on own ink 18.1 to 21.7 ± 1.3% | branch `swim93` |
| 12-31 | Less wading in the enemy's ink | See real | Yes: 643 to 486 HP a minute lost to it; the owner loses 205 | GLAB-107 |
| 12-31 | Jump between the terrace and the box by the basket, in place of the way round by the grates | 60 and about 50 frames instead of 484, no HP lost | On a course, 13 of 13; never yet in a normal game | branch `twohigh`, GLAB-105 |
| 12-31 | Squid hops from patch to patch of broken ink | Offline search: tank .91 and 802 HP after 3 s, standing to refill .56 and 464 | On a course: 8 hops, 7 landed on own ink; not in a fight | branch `patch-hop`, GLAB-105 |
| 12-31 | The share of a Flipper-Flopper's ring that catches it told right (.64) | 26 of 26 real strikes above it caught, none of 56 below | Measured on real rows | `GB_RING_TOLD`, GLAB-104 |
| 12-31 | Bombs at a Flyfish arrive when its lids are truly open (frame 116, not 100) | Nothing lost offline: +.01 ± .03 eggs, −.02 ± .03 bosses (1,024 waves) | Four real bombs had bounced off; the mend is not counted yet | `GB_LIDS_LATE`, GLAB-103 |
| 12-31 | The thunder step: tap the next stretch, swim it, tap again | .125 to .139 units a frame, walking .096 | On a course 92 of 95; in a fight 11 of 18 | branch `thunder` |
| 01-01 | The thunder step as the net's own choice, not by order | With looks, 64 equal waves in the mended world: 7.22 ± .61 eggs chosen, 6.17 ± .52 by order, 7.02 ± .48 without. Chosen against without it +.20 ± .57: not told apart; by order −.84 ± .54 | By order in `nt8h100`: kills a minute 3.84 to 3.25, no gain | word `GB_THUNDER_STEP=2n` |
| 12-31 | The middle step of Spawning Grounds taken by a squid jump | 31.1 ± .8 frames instead of 42 (the owner 26) | On a course, 8 of 8 | `gap/75-opening` |
| 12-30 | A calm camera | Kills the same | Yes: 10,700 to 6,600 degrees a minute, swings 93 to 53 (the owner 3,300 and 6) | `GB_CALM`, branch `calm76`, GLAB-92 |
| 12-30 | The gun aims higher at a Drizzler (3.05 units over its foot, not 2.35) | See real | Yes: shots that take HP 64% to 91% and 97% in two rounds; eggs not shown | `GB_RAIN_AIM`, GLAB-87 |
| 12-30 | The gun aims higher at a caught Flipper-Flopper | See real | Yes: 4 of 4 caught ones dead, before 3 of 8 | `GB_RING_OVER`, GLAB-87 |
| 12-30 | Low shots at a fallen Scrapper, under its roof | No loss offline (512 waves). Shots under 2 units count, those above do so in 3 to 9% | Kills not shown (1 of 7 in the next round) | `GB_SCRAP_LOW`, GLAB-87 |
| 12-30 | Walls are climbed by painting and swimming in one go (Bonerattle Arena) | 39 frames to the lip (the owner 40), before 170 to 258 for the whole climb | On a course | branches `climb74…`, GLAB-89 |
| 12-29 | The ground round the basket is painted in the countdown | +.3 eggs a wave offline (old egg world) | Not counted | branches `opening…` |
| 12-28 | Hands tuned on an offline practice ground, one act at a time: gun on a lesser 40 frames early; no stopping to heal; no dodging of single bites; a table of camera pitch | +10, +14.5, +5.6 and +4.5 s of life offline | No: 66 ± 14 s in ten games, no better than before | `hands-practice-ground` notes |
| 12-28 | The same ground, by boss: a plan for the Steel Eel; own bombs at a Maws; the Steelhead's window held | Life in waves that begin with an Eel 21.7 to 63.0 ± 4.1 s (all waves +2.9 ± 1.7); Maws 1 of 24 to 13 of 23; +18.5 ± 3.3 in the Steelhead's lessons, all offline | No, as above | the same |
| 12-27 | The net's hands get an aim of their own for each boss, then errands to bosses and eggs | See real | Yes, ten games each at the lowest hazard: 52.5 to 80.7 s and .1 to .7 bosses; with errands 87.3 s, 1.0 bosses, 2.0 eggs | `pageplay.py`, [pixel-policy.md](pixel-policy.md) |
| 12-23 | Coach Grizz: each look begins with the gun already warm | Boss HP dealt a minute 34.6k to 61.6k on 80 openings (offline) | Coach's first cleared wave at hazard 100 the same day | branch `bot2-stack7` |
| 12-16 | Coach Grizz: the odds of living to the end weigh in every plan, with each kind of boss counted as far as its planned kills come true | See real | Yes, 88 jobs at hazard 100: 29.0 against 26.5 s, p = .027 | `b611solo` |
| 11-24 | Coach Grizz at hazard 100: the build of that day against the one before, about 100 jobs each | See real | Yes: 27.4 against 23.6 s | `b420` |
| 11-05 | The hand-written bot redesigned: bombs for the Maws and the Flyfish, climbing the Fish Stick | See real | Yes, lowest hazard: 7 of 12 seeds cleared (26 of 42 over its versions) | `b41`, GLAB-64 |

### The eye and the videos

"Eye" is the network that reads the picture. None of it plays in the real rounds above, which read the game's state.

| Date | What was changed | What it brought, and on which measure | Seen in a real game? | Where |
|---|---|---|---|---|
| 12-31 | Player and bot laid side by side from the same event (a boss dies, a Lid lies), frame by frame | Found in hours what averages a minute had hidden: the falling eggs, the late swim | A method | `gap/93-events` |
| 12-31 | The experts' catalog: 20 more videos read | 173 videos, 17,782 waves, each with stage, tide, weapon and event; 60 waves checked by hand on 12-29 had none wrong | Not applicable | `src/agentzero/catalog` (6a6162a), GLAB-90 |
| 12-31 | The eye learns six more things | Held-back pictures: Maws about to bite 94%, on its way 44%, missiles' targets 57%, a Flipper's ring 76%, a Snatcher 77%; falling eggs 80% found, 89% of finds right | Not live | branch `six-in-eye`, `runs/eye4-six2` |
| 12-30 | The bot wins the game's own Steelhead lesson by the picture alone; what was wrong was a tilt reckoned from lines never sent | Gun on the bomb in 21.2% and 11.3% of the open frames, before 1.9% and 3.8% | Yes: first win at 14:52, later 6 of 9 takes. The one try on a real Switch 2 was lost | `gap/47-switch`, GLAB-84 |
| 12-30 | A rule counts since when a boss does what it does, for a player that only sees | Wins back the whole 1.1 eggs lost without that clock (offline, hazard 40); a recurrent memory won back 4% | Not live | `GB_EYE_CLOCK`, GLAB-88 |
| 12-30 | A larger eye | Misses 16% to 13%; what a boss is doing read right in 92% | Not counted | `gap/44-eye` |
| 12-29 | The eye before it, trained longer | Mean average precision .66 to .80 on unseen games | Not counted | GLAB-79 |
| 12-27 | Training pictures held back by seed, from 160 seeds, not by film | On unseen seeds: bosses within 5 units .57 to .72, missiles .20 to .63, bombs 0 to .50 | Not by itself | [pixel-policy.md](pixel-policy.md) |
| 12-26 | Labels matched to the right frame and shape; the map drawn from the camera's geometry | Average precision of bosses .25 to .53, lessers .50 to .61; water .58 to .88 (AUC) | Lowest hazard: drowned in 2 of 10 games, later 0, before 6; life 14.1 to 24.0–27.3 s, with the game's true map 44.0 s | [pixel-policy.md](pixel-policy.md) |
| 12-25 | The policies' freeze explained: the practice mode shows no clock, so to them no wave runs | The same pictures with a wave's display pasted on: chance of pushing the stick .25 to .63 | Yes: with fair draws of the keys it moved 59% of the time, before 32% | ev13, `--hud-hide` |
| 12-25 | ev13's past reader revived, and 62 h of recordings more (144 to 206 h) | Validation loss 10.756 to 10.656, its score for stops 7.533 to 7.437 | Drowned in 6 of 10 games, before 9 | branch `ev13-reader` |
| 10-11 | The policy commits to a plan instead of choosing anew each frame | Wavering .809 to .297 at an equal score (7.901 and 7.881) | No | branch `chunks2` |

### The console and the tools

| Date | What was changed | What it brought, and on which measure | Seen in a real game? | Where |
|---|---|---|---|---|
| 12-31 | The exam machine names a player by policy and critic together | Ended a fault that had voided three exams of the new judge | Led to the +.96 above | `gap/45-mac`, GLAB-106 |
| 12-31 | Nets are examined on the same 4,096 waves, every 20 rounds | Error ± .05 eggs in half a minute; 1,024 waves had overstated a gain (.34 for .25) | Not applicable | `gap/83-ruler` |
| 12-30 | A sleeping Switch 2 is woken by the Raspberry Pi over Bluetooth, also from the Studio | A live try needs nobody at the console | Yes, seen on the console; the Studio's button not proven | procon-rs 921dbfe3, 17a39841, GLAB-85 |
| 12-30 | Orders to the bot in words, and its reward table by hand, in the Studio | A person can set what comes first while it plays | Not counted | procon-rs 28233497, GLAB-67 |
| 12-29 | Other work on the machine is held while a real game runs | The console's speed .58–.77 to .98–.99 | Yes; the rounds before ran slow, which helps the bot | `hush.sh` |
| 12-29 | agentzero.ink, a public read-only view of the games | Live since 00:05 | Not applicable | GLAB-66 |
| 12-26 | The test controller's tilt follows its gyro | The camera turns as it does with a real pad | Used since | 847d48c |
| 12-25 | The experiment queue caps memory and guards the disk | No more runs that take the whole machine down | Not applicable | 70c08bf |
| 12-23 | The graphics card is kept out of its low-power state | Seconds under 55 frames a second: 24.6% to .5% over 8 jobs, and none of 418 in the next 12 | Yes, used since | procon-rs 055abb5c |
| 11-06 | Two consoles in one job, a bot at each | 29 and 38 to 46 and 53 frames a second | Yes: three waves cleared together with 13 eggs, once | GLAB-65 |
| 11-04 | The game on a software console, its state read each frame, its seed, hazard and weapon set for each job | The same wave can be played again, which every paired comparison here rests on; 60 frames a second | Yes | `tools/emulator`, procon-rs f99486b |

### Speed

| Date | What was changed | What it brought, and on which measure | Seen in a real game? | Where |
|---|---|---|---|---|
| 12-31 | The practice's program no longer works the same things out twice (second round) | A move at home .325 to .287 ms (−12%), Arena −8%, Hydroplant −17%; the same games to the byte | Not applicable | branch `one1231` (e70d689c) |
| 12-31 | Processors 1 to 7 are kept clear for the look while a game runs | A look takes 47 ms in the middle, before 97 to 119 | Yes, game 4 against games 1 to 3 of the evening as first played | `gap/82-latency` |
| 12-31 | A practice round plays 3,919 jobs and 910,000 moves | 55 to 59 s a round | Not applicable | `gap/98-around` |
| 12-30 | The bot's Linux programs are built on the Mac mini | 50 to 75 s a build, and the lab's machine stays free | Not applicable | `gap/45-mac` |
| 12-29 | The Mac mini plays a third of every practice round | A round 52 to 30 s, about 20,000 moves a second; the same games to the last digit | Not applicable | GLAB-83 |
| 10-11 | ev13, the policy that plays from the picture, decides in one pass on the graphics card | 7.5 ms a decision with the best plan, 9.5 ms with the slower way of choosing (on a recording) | No | [pixel-policy.md](pixel-policy.md) |

## What brought nothing or did harm

Offline unless a line says real. Most were tried as fixed rules, or under the old judge of the look. A move that good players make is not closed by its number here (GLAB-98): it may win once the look picks its moment, as the evening's list did. Before trying one again, say what is different this time.

| Date | What was tried | What came of it |
|---|---|---|
| 01-01 | A night of practice with lessons from looks in copies of the world (90 rounds from the evening's net) | Better in our world: +.32 ± .05 eggs alone, 5.71 ± .32 against 5.10 ± .34 with honest looks. Worse in the real game: 3.81 ± .61 and 3.94 ± .81 eggs in two rounds of 16 against 5.19, 5.31, 6.94 and 4.88 of the evening's net on the same seeds. It begins fights sooner and finishes fewer. The evening's net goes on; a net is kept only when the real game agrees |
| 01-01 | A Flyfish prepared for: the way to it and the tank filled before its lids open | Launchers gone +.28 ± .09 a wave and a near Flyfish dead in .38 against .23, but eggs −.45 ± .40 (64 waves with an early Flyfish, honest looks). Both launchers gone for nothing would be worth +1.62 ± .10 eggs: no way tried yet earns more than it costs |
| 01-01 | The look's errand for eggs cut to one egg, not begun beside a Maws or a lesser | 5.55 against 5.71 ± .32 eggs over 128 waves with honest looks. It is the best try in 2% of the looks |
| 01-01 | Lessons turned by random steps of 15 degrees and mirrored, as more teaching | The share of a look's word the net can tell stays .23 (115,724 lessons). A net that reads the page turned to the way it asks about has .27 to .29, +.7 thousandths of an egg a move, at some ten times the cost |
| 01-01 | The looks' worlds no longer throw the feet about either (`GB_LOOK_KICK=0`), in the real game | 4.44 ± .83 eggs over 16 first waves, against 5.19, 5.31 and 4.88 before: no gain. Offline it is as good either way (+.52 ± .61 and +.09 ± .42 with the throw) |
| 01-01 | **On the enemy's ink the first shot goes at the ground under the feet** (`GB_FEET_TAP=5`; the owner, 01-01). The paint of a way was meant at the feet and let go with the aim up to 32.5 degrees off its pitch, so the strip began three units ahead and the swim stuck: in 32 real first waves, 468 stays on it, the median 28 frames long where the first shot went flat and 10 where it went down | +.13 ± .03 eggs, +1.7 s alive over 4,096 waves of the net alone. Always before the gun's own target (`=4`) it costs .28 ± .04. In the real game: one stay in the first wave played with it, 7 frames long |
| 01-01 | The jump at a low step's foot, on the way home with eggs (`GB_STEP_SWIM=1`) | Written on 12-30, 8 of 8 on the console's course, and switched on in no fight till today: the mind jumped the basket's step at Sockeye in every plan and the hands never pressed B. With it the step was taken at the first try in the second game there |
| 01-01 | A boss out of reach is swum to and lessers on the way are left (`GB_BOSS_ONLY`). Under a boss's word 46 and 47% of the shots of 32 real first waves met a lesser first, 36 and 34% the boss | A loss at every distance over 4,096 waves of the net alone: −2.33 ± .05 eggs with none ever shot at on the way (30 s alive for 55), −.84 with none beyond 7, −.42 beyond 10. Left off |
| 01-01 | Shooting while going away from lessers, in 48 real first waves | It is not what kills: dead within 3 s in 3.5% ± .7 firing and 8.7% ± 1.1 not, 91 ± 6 HP lost in 2 s against 116 ± 8. What goes away without firing goes at .10 a frame, half a swim |
| 01-01 | Other maps and tides with the net of Spawning Grounds at high tide, first waves at hazard 100 in the real game | Gone Fission Hydroplant 2.0, Sockeye Station 2.75 and .5, Bonerattle Arena 2.0, Spawning Grounds at normal tide 2.75 and at low tide 3.0 eggs, two to four games each, none cleared |
| 01-01 | The S-BLAST '92 in the real game, the hands of the Splattershot with jump shots added | 1.5 eggs (0, 3, 3, 0), 31 s alive. The game deals a weapon only up to the job's own season limit, 1 by default: until that was raised it gave others at random |
| 01-01 | The net learnt in one go from all lessons there are (138,000 of one and the same net), with a small and with a large step | On waves held out it is worth +1.5 to +3.0 thousandths of an egg a move by the judge's word, three times what a round's lessons bring (it grows with the lessons: 1, 2, 4 rounds 0.5, 1.0, 1.4). In whole waves +.07, +.09, +.20 ± .11 of the practice's pay by draws and nothing by its likeliest moves (4,096 waves each): a quarter of the promise. A look led over 25 s brings 1.98 ± .46 of the same pay: what a look finds is worth far more than what it can teach the net |
| 01-01 | A look with seven more moves, which the net hardly thinks of | −1.42 ± .58 eggs a wave (64 waves with looks), although the judge called every pick better. One cause: no world of a look charges a turn back, which costs .15 ± .05 eggs in truth; with more moves it turned by 42 degrees a move instead of 17 |
| 01-01 | Another plan must lead by four times as much before the move under way is left | −2.47 ± .58 eggs (64 waves with looks) |
| 01-01 | The net's own liking of a move counts in a look | −.19 ± .38 eggs (128 waves with looks) |
| 01-01 | A truer judge in the look (its memory goes on through the run, its words along it averaged, a turn back charged) | 6.56 ± .56 eggs against 7.22 ± .61 (64 waves), and 2.4 times slower, too slow for live play. Truer move by move in the net's own waves is not better over waves of looks |
| 01-01 | The night's net in the look | Alone +.29 ± .05 eggs (4,096 waves), with looks −.19 ± .61 (64 waves) |
| 12-31 | Three times the worlds in every look | +.30 ± .77 eggs, 52% against 45% alive at the end (64 waves): not told apart from nothing. The looks lack options, not time |
| 12-31 | Back off from a crowd, paint, come back, as a try of the look | +.31 ± .43 eggs, but chosen only .7 times a wave, and in the seconds after it no better than the other tries |
| 12-31 | Both launchers of a Flyfish in one go, as a try of the look | −.17 ± .26 eggs, −3.5 ± 1.6 s (64 waves); in the two waves the real games always lose 4.1 ± .4 eggs against 4.5 ± .4. Its walk has a fault that is being mended |
| 12-31 | Fetch an egg as a whole plan when 16 worlds say it pays | Net alone +.93 ± .21 eggs for −.33 ± .15 bosses (192 waves), but with looks −.30 ± .47 eggs, −1.68 ± .31 bosses, −14.2 ± 3.3 s. With a guard on dangers still −.23 ± .41 eggs, −5.3 ± 3.0 s. (GLAB-97 has 5.11 against 5.61 eggs on 60 waves for the form without the guard) |
| 12-31 | Fixed rules "free eggs first" | No gain. In the last 40 s +.18 ± .06 eggs in the old egg world; on new waves +.07 ± .02, and at hazard 40 two to three more waves in a hundred lost |
| 12-31 | Hold the feet at the heap until the eggs are down, five forms | No egg, −.3 to −.7 bosses; going back to a heap −.05 ± .10 eggs |
| 12-31 | Keep off the grates by rule | First form −1.08 to −1.5 eggs, −15 to −18 s (two faults); mended −.04 ± .03 eggs, and it hardly ever acts |
| 01-01 | No run from solid ground onto a grate (`GB_GRATES_SHUT=1`), with the jump as a try | −.72 ± .49 eggs with looks (64 waves), and the owner wants no ban: the net is to learn what a grate costs. Never in a real game |
| 01-01 | The jump from the terrace to the box by order, in place of every walk over the grates, its lane painted first | −.40 ± .03 eggs and −6 s for the net alone (4,096 waves). Read move by move, two in three never left the ground, for faults of ours: the run strayed past where the code let it jump, the lane was painted from the feet on, so that the camera took 18 of 60 frames, it was begun with a lesser too near, it ran along the blot's rim. Mended 57% come up (30% before) and it costs −.13 ± .08 eggs, −2.3 ± .8 s (256 waves); the rest are hit on the way, a matter of when. Since 02:00 it is a choice of the net's own in the practice, no order and no ban |
| 12-31 | Stand and paint the floor | 1 s −.24 ± .11 eggs, 2 s −.51 ± .12, the first 5 s −.70 ± .12 |
| 12-31 | Paint beside the swum ways | −.58 ± .10 eggs. Lay a lane before wading: −.06 and −.12, ± .12 |
| 12-31 | A brake at every edge over the sea | −1.30 ± .48 s |
| 12-31 | Step into reach of a rain shell to send it back | −.137 ± .031 eggs |
| 12-31 | A memory in the net | Wiped at every move −.14 ± .06 eggs; another wave's memory in its place −.03 ± .06. On a page with the true state the past adds nothing, and with hidden faults it wins back almost none of what they cost |
| 12-31 | A learned model of the lessers in place of the rules | A Chum's place after 1 s .72 units off, the rules .23; strikes foretold 43%, the rules 83% |
| 12-31 | Written acts for both launchers of a Flyfish | Three forms: 11 to 60 points more deaths. One led by the salvo's clock: 1.70 launchers, the net itself 1.89 |
| 12-31 | Hold a place in the west against the Flyfish | −.58 ± .14 eggs and −.20 ± .06 near bosses a minute |
| 12-31 | A written course round a fallen Scrapper | Kills 37% instead of 20% in the lone case, but 5.6 ± 1.4 points more deaths; over whole waves no more bosses (−.02 ± .03) |
| 12-31 | A Slammin' Lid pressed down by rule | More deaths: +.03 ± .01, and +.16 ± .07 in the runs it changes |
| 12-31 | The eggs on top of a living Fish Stick | +1.2 eggs but −.8 near bosses, and dead 62% instead of 28% |
| 12-31 | No fire while an egg is in hand | −1.6 eggs |
| 12-31 | Ways past a crowd over bare floor | Through 20%, dead 71%; the net's own way 25% and 66% |
| 12-31 | Errands to bosses offered more often | Chosen in 47% instead of 22% of the looks, kills −.06 ± .02, eggs 0 |
| 12-31 | The player told of one boss only for 5 to 15 s | Nothing. A wrong choice of target is not what the crowd costs |
| 12-31 | More worlds in a look, or a longer one | More worlds nothing; 240 frames ahead −1.12 ± .58 eggs |
| 12-31 | Eggs worth four times as much in the look | +1.19 ± .33 eggs over 128 waves in the old egg world; the real round with it, 2.44 eggs, showed no gain |
| 12-31 | More than 3 points for a death | 5 points save no more than 3 |
| 12-31 | The opening spent on walls | 3.26 ± .19 eggs against 3.75 ± .21 (256 waves); the walls were never used in 16 real games |
| 12-31 | Practice mostly on Bonerattle Arena | Spawning Grounds fell from 3.59 to 2.80 eggs; part of it from 47 rounds in which a restart had left the main stage out |
| 12-31 | The missiles' live clock mended | No gain seen in the real round |
| 12-30 | Two changes at one restart: a head that shifts the aim, and a doubled learning rate for the body | The learner ran away (its policy moved .09 KL a round) and was rolled back. One change a restart since |
| 12-30 | Copy the owner's acts beside the learning | Near kills −.28 ± .11, eggs −.57 ± .20 a wave (256 waves) |
| 12-30 | Constant weights for the reward table fitted to the owner's choices | Their act comes first in 15.5%, with the hand-set table in 15.7% |
| 12-30 | A bot's plan held to its end, for a Scrapper | 4 ± 4 points fewer kills, 8 ± 6 points more deaths |
| 12-30 | Circling a crowd near the kill; leaving to refill by force | Both lose |
| 12-29 | Copy the looks' choices into the net; average nets; double the learning rate; compare twins of one moment | No gain |
| 12-29 | A second learner on the Mac | Its steps point elsewhere (cosine .02): no gain from adding them |
| 12-29 | Lessons with one kind of boss | That kind's marks rise, the exam's do not |
| 12-26 | The picture policy taught for 2,000 steps on the lessons alone, without recordings | 11.4 s of life against 14.1 (real, lowest hazard): it forgets the recordings and hardly fires |
| 12-23 | A tree of looks twice as wide, or longer, for Coach Grizz | Nothing |
| 11-26 | Coach Grizz leaves a fight by a way out | 13.3 s of life instead of 21.5, p < .0001 |
| 11-24 | Coach Grizz told far more exact laws of the Eel, the lessers, the gun and the Stinger | Foretells better, lives no longer than the build before |
| 11-17 | Coach Grizz held to a plan once chosen | 8 full clears, without it 13 |
| 11-07 | Reinforcement learning straight on the console | 2,165 jobs, no egg, no wave cleared (GLAB-62, GLAB-63) |
| 11-04 | The video policies as players, 15 checkpoints | None can play: median life 0 to 14.4 s, lowest hazard |

### Where the bad games come from

A bad game (at most 2 eggs) is mostly a bad wave, not bad luck. Of 4,096 offline waves played three times by nearly the same net, 19% are bad every time, where luck alone would give 5%; with looks 4 of 64 are bad in three or four of four arms (luck .2); in the real game the same 2 of 16 seeds were lost seven times out of seven. A Flyfish within the first 15 s makes a wave always bad in 40%, without one it is 12%; a Flyfish and a Steel Eel together in 50% (GLAB-115).

Two thirds of what the looks bring (3 of 4.6 eggs) come from choosing well among the net's own moves, so they can be taught to the net; one third comes from the written acts.

These counts with looks are from the void afternoon of 12-31 and are being made again.

**The first blunder with a place (12-31, agent 76).** One opening played four times in the real game: twice dead at 22 s with no egg, twice through to the end of the wave with 6 eggs. All four stood at the same corner of sea west of the basket (-33.5, 5.4), where the look walks across and the hands, whose brake knows the sea, stand still, while a Maws came up under the feet. 2.2 units from its middle lived, 1.7 and 1.4 did not. Of 21 such stands in the last rounds 20 are at this corner.

**The same waves fail every time (01-01).** On the sixteen equal seeds of three real rounds four waves brought 0 to 6 eggs, 2 on average, the others about 7. The offline world foretells it at the GO: .5 to 1.8 eggs for those four, 2.5 to 7.3 for the rest (every second of sixteen real games played on 64 times by the net alone). What makes an opening hard is a Flyfish, then a Steel Eel, among the bosses of the first 15 seconds. Over 2,048 offline waves of the net alone (the openings are the world's draw): with an early Flyfish 2.20 eggs, without one 4.35, and at most 2 eggs in 55% against 28%; with an early Steel Eel 3.05 against 4.04. No other boss costs half an egg; an early Steelhead or Maws brings more than an egg (4.66 against 3.46, 4.62 against 3.47). Six single seconds of the sixteen games cost 2 to 5 eggs each.

**The Flyfish stands as tries of the look change nothing** (64 waves with an early one): launchers gone .61 to .59 a wave, 1.56 Flyfish come and .20 die, 72% of lives end within 8 seconds of a salvo.

### Measured ceilings, not gains

What a perfect mend would bring the net alone, so that work goes where the eggs are: any shot kills a lesser, 3.9 to 8.5 eggs; the floor within 8 units always ours, +2.42 ± .14; one boss at a time, 5.9; the last Flyfish gone, +1.0 to +1.7 eggs and 10 to 20 s of life.

### Withdrawn or void

Do not quote these.

| What was said | Why it fell |
|---|---|
| The errand for one egg costs .58 ± .33 eggs (01-01, 08:50) | It was told against another program's waves; against its own it is −.16 |
| Looks that know only what a live one does cost 2.1 eggs (01-01, 07:20) | They were blinder than live ones: without the player's own bombs and shots in the air, its last way and the tank's clock. With them it is .94 ± .42 |
| A Flyfish taken out of the world is worth +2.6 eggs with looks (01-01) | Looks in copies; to be measured again |
| Every number with looks of 12-31 between 13:12 and 21:46: 9.0 eggs a wave, +.3 for three times the worlds, −1.6 without the written acts, −2.0 for looks of 30 frames, no change from the mind's painting at the hands' pace | In 8 of 16 such lives the lessers stood still from a Drizzler's death to the wave's end. They are played again in the mended world |
| The two always lost waves are worth 4 to 5 eggs with looks offline | Our world never sent their second Steel Eel; with it the net alone makes .8 and 1.0 there |
| The evening round of 12-31 brought 6.2 ± 1.4 eggs | 7 of its 16 games were void; played again 6.94 ± 1.27 |
| Quick stops came to 2.9 a minute in that round | The frames lost in the void games had looked like stops; .3 a minute over whole games |
| The new critic costs the look three eggs (12-31, 15:23), and two earlier exams of a learned judge (−2.1 and −1.1) | The exam machine had played the old critic |
| The learned scores bring +.34 eggs | 1,024 waves; 4,096 say +.25 ± .06 |
| The look saves lives offline and none in real games | Two prices of a death had been compared; and beside a Flyfish there is no gap either once the offline world is true (129 moments) |
| A memory brings +.4 eggs | Not seen again on 4,096 waves |
| Two to three eggs from a Fish Stick's top, nearly always | The old egg world |
| +.53 eggs from fetching unguarded eggs on the Arena | Eight starts counted many times; 152 different waves say +.35 ± .16, undecided |
| How plans that get past a crowd differ from those that fail | Winners and losers had come from different moments |
| The Steelhead's, Scrapper's and other courses "begun and never finished" as the common cause of lost kills | Holding them was worse |
| Lessers in offline numbers from 12-24 to 12-30 16:23 | They took a shot too many |

## Built, no result yet

Feet, gun and length of a move as one coupled choice (GLAB-110); Gone Fission Hydroplant as the third practice stage (GLAB-109); two branches that should take the delay from pad to picture on a Switch 2 from 132 to about 112 ms (`pad-latency`, `picture-as-it-arrives`, GLAB-96).
