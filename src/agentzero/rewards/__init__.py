"""Rewards: the player's own events through every job, labelled from the
video, for reward-weighted imitation.

The bot should move on its own initiative, hit the bosses' weak points and
recover golden eggs. The labels say what the recorder did, frame by frame:
their deliveries, pickups and passes of golden eggs, their deaths and
revivals, and their boss kills where the detector was run; each with a
reward in golden eggs. The modules:

- :mod:`agentzero.rewards.results`: each job's results screen (every
  player's golden eggs, rescues, times rescued), the truth;
- :mod:`agentzero.rewards.hud`: the crew's egg badges, icons and the
  deliver prompt at the video's frame rate;
- :mod:`agentzero.rewards.events`: the labels and their schema;
- :mod:`agentzero.rewards.kills`: the recorder's boss kills from the
  detector's boxes;
- :mod:`agentzero.rewards.check`: the labels against the results screens
  and the player's controller;
- :mod:`agentzero.rewards.page`: the review page;
- :mod:`agentzero.rewards.cli`: the steps.
"""

from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
"""The repository root."""

REWARDS = ROOT / "runs" / "rewards"
"""Where the labels, the results screens' readings and the checks go."""

RESULTS = REWARDS / "results"
"""``<corpus>/<video id>/job-NN.json`` (and ``.png``): the results screens
(:mod:`agentzero.rewards.results`)."""

HUD = REWARDS / "hud"
"""``<corpus>/<video id>/job-NN.npz``: the crew's icons at the full frame
rate (:mod:`agentzero.rewards.hud`)."""
