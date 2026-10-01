"""The state encoder: Salmon Run's game state learned from signals the game
itself shows, with no human labels (``doc/agentzero-whiteboard.html``).

- :mod:`agentzero.state.signals`: the signals read from frames (the crew's
  icons, the golden egg badges, the deliver prompt, the team's ink colour
  and the ink ownership map);
- :mod:`agentzero.state.store`: the frame store the encoder trains on
  (448 x 252 at 10 Hz, one H.264 file and the signals per job or session
  segment);
- :mod:`agentzero.state.targets`: the per-frame targets derived from the
  signals (what is on screen now, what happens next);
- :mod:`agentzero.state.model`: the frame encoder, the temporal module and
  the heads;
- :mod:`agentzero.state.train`: training on the store.
"""
