"""Whole waves learned in the bot's offline world, a job at a time from the go to the wave's end.

``grizzco-bot gym`` (procon-rs) plays thousands of jobs a minute on the CPUs in the bot's own model of the
game: waves drawn anew from a seed by the game's table of hazards, a small net making one move every 12
frames or longer. Here is the other side: :mod:`gym` talks to it, :mod:`sets` is the net and its file, which
the bot reads, :mod:`learn` is PPO on whole waves, :mod:`exams` holds nets against each other on the same
waves, and :mod:`games` sums up what a net did in real games.
"""
