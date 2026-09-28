"""The top-player video corpus: Salmon Run gameplay from strong players'
YouTube streams, for the policy's training.

``agentzero-corpus`` (:mod:`agentzero.corpus.cli`) lists channels, filters
their videos by metadata (:mod:`~agentzero.corpus.rules`), checks the
candidates by sampling a few 360p frames and reading the Salmon Run HUD
(procon-rs's ``gameplay-vision hud``, :mod:`~agentzero.corpus.hud`),
downloads the kept ones at 720p (:mod:`~agentzero.corpus.youtube`),
transcodes those at 60 fps to 30 fps (:mod:`~agentzero.corpus.transcode`),
finds their jobs with the HUD reader, tells the jobs thrown on purpose
(:mod:`~agentzero.corpus.dives`) and writes the segment index
(:mod:`~agentzero.corpus.pipeline`). The folders are
:mod:`~agentzero.corpus.store`'s.

**Manifest** (``manifest.jsonl``, one video per line): ``id``, ``url``,
``title``, ``duration_s``, ``live_status``, ``date`` (``YYYY-MM-DD``;
``date_approx`` until the video's own metadata is read), ``channel``,
``channel_id``, ``folder`` (the channel's folder), ``source`` (the URL
listed), ``listed``; after the check also ``description``, ``tags``,
``availability``, ``source_height``, ``source_fps``. Per stage:

- ``filter``: ``status`` (``candidate``, ``excluded``), ``kind``,
  ``reason``, ``method``;
- ``check``: ``status`` (``kept``, ``dropped``, ``failed``), ``points``
  (one code per sample point: ``S`` a countdown, ``h`` a reading without
  one, ``.`` nothing, ``x`` not fetched), ``times_s``, ``salmon_points``,
  ``share`` and ``salmon_h`` (its estimate of the Salmon Run in the video),
  ``waves``, ``format``, ``method``, ``at``;
- ``download``: ``status`` (``downloading``, ``downloaded`` into the
  staging folder, ``done`` in the corpus, ``failed``, ``disk``,
  ``unavailable``), ``file`` (relative to the corpus folder), ``format``,
  ``bytes``, ``duration_s``, ``width``, ``height``, ``fps``, ``vcodec``,
  ``acodec``, ``at`` (the file in the corpus: the transcode, if any);
- ``transcode``: ``status`` (``done``, ``failed``), ``encoder``,
  ``settings``, ``seconds``, ``source`` (the download's ``fps``,
  ``vcodec``, ``acodec``, ``bytes``), ``hud`` (the check that both files
  read alike), ``at``; ``error`` and ``attempts`` after a failure;
- ``cut``: ``jobs`` (as in the segment index), ``salmon_s`` (their total),
  ``dive_s`` (the dives' part of it), ``hud_samples``, ``samples``,
  ``every_s``, ``method``, ``at``;
- ``unavailable``: why the video cannot be had (private, removed, members
  only), which keeps it from being asked for again.

**Segment index** (``segments.jsonl``, one Salmon Run job per line, rebuilt
from the manifest):

.. code-block:: json

    {"video": "AzuJETMAN/Qfwhf5Swyzs.mp4", "id": "Qfwhf5Swyzs",
     "channel": "Azu", "date": "2025-10-10", "job": 1,
     "start_s": 288.0, "end_s": 656.0,
     "waves": [{"wave": 1, "start_s": 302.5, "end_s": 402.5,
                "extra": false, "to_zero": true}, ...],
     "width": 1280, "height": 720, "fps": 30.0,
     "ending": {"kind": "wipe", "wave": 2, "after_s": 20.5,
                "at_s": 443.0, "eggs": 0, "quota": 32, "quota_was": null},
     "dive": true, "dive_score": 1.0,
     "dive_reason": "wave 2 lost 20 s into its countdown with 0/32 eggs",
     "dive_at_s": 402.5}

``video`` is relative to the corpus folder; ``start_s`` and ``end_s`` are
video times (the job from wave 1's pre-countdown to the failure or results
screen, with a margin, :func:`agentzero.corpus.hud.jobs`); the files are
not cut: decode ``[start_s, end_s)`` (torchcodec, or ``ffmpeg -ss start_s
-to end_s -i video``). ``ending`` says how the job ended (``clear``,
``wipe``, ``quota``: out of time short of the quota, ``lost``: a cut in the
stream, ``cut``: the video ends) and ``dive`` whether it was thrown on
purpose (:mod:`~agentzero.corpus.dives`); training leaves dives out
(:func:`agentzero.corpus.store.read_segments` does by default), though the
play before ``dive_at_s`` was real.
"""
