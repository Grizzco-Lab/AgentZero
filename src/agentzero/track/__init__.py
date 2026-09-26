"""Follow boxed objects through a video with SAM 2, for the labeling tool.

The procon-rs studio's Inkspector labels Salmon Run objects frame by frame.
Its "Follow" action sends the boxes of one frame here and gets them back on
the next (or previous) frames, which the user then accepts or corrects.
:mod:`agentzero.track.sam2` holds the tracker, :mod:`agentzero.track.serve`
the small local HTTP service the studio talks to
(``uv run agentzero-track-serve``).
"""
