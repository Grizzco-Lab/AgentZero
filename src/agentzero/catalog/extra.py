"""Per read job, two things AgentZero's readers leave: whether the title card says the hazard
level is at its maximum, and the weapon on each of the four crew tiles in every wave.

{job: {"hazard": {"score", "lang", "cards"}, "tiles": {wave key: [[key, score, second, its score, down], x4]}}}. A wave's
tiles are each weapon's median score over its three frames, as intros.wave_slots reads them. Resumable: jobs in OUT are
kept. Runs from the npz files of AgentZero's cache alone.
"""

import io
import json
import multiprocessing as mp
import os
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from agentzero.catalog import HERE, WORK
from agentzero.state import intros, waves, weapons

BOX = (45, 135, 40, 280)
"""Where the hazard text settles on the lead-in's 320 x 180 thumbnails: y0, y1, x0, x1."""
REFS = {"ja": "gstNFs_r9ps/job-00", "en": "yW2YE2bBeN4/job-00", "zh": "mzyQzjS43SQ/job-19"}
"""Title cards whose text was read by eye; their masks are kept in hazard-refs.npz."""


def orange(thumb: np.ndarray) -> np.ndarray:
    """The text's orange as a mask, faded cards too (its colour's ratios, not its brightness)."""
    a = thumb[BOX[0] : BOX[1], BOX[2] : BOX[3]].astype(np.float32)
    r, g, b = a[..., 0], a[..., 1], a[..., 2]
    return ((r > 70) & (r > 1.75 * g) & (g > 1.5 * b) & (b < 0.3 * r)).astype(np.float32)


def cards(data) -> list[np.ndarray]:
    """The masks of a job's title card frames, in their order."""
    out = []
    for k in np.flatnonzero(data["lead_logo"] >= waves.LOGO_MATCH):
        blob = data["lead_jpeg"][data["lead_off"][k] : data["lead_off"][k + 1]].tobytes()
        out.append(orange(np.asarray(Image.open(io.BytesIO(blob)).convert("RGB"))))
    return out


def templates() -> dict[str, np.ndarray]:
    return dict(np.load(HERE / "hazard-refs.npz"))


def likeness(mask: np.ndarray, ref: np.ndarray) -> float:
    """Normalised correlation of two masks, the best within 4 pixels."""
    if mask.sum() < 300:
        return 0.0
    return waves.ncc_search(np.pad(mask, 4) * 255.0, ref * 255.0)


def work(paths: list[Path]) -> dict:
    os.nice(19)
    torch.set_num_threads(1)
    icon_set = weapons.icons()
    keys = [item["key"] for item, _ in icon_set]
    bank = intros.hud_bank([intros.hud_icon(item) for item, _ in icon_set])
    refs = templates()
    out = {}
    for path in paths:
        data = np.load(path)
        name, _ = intros.job_of(data)
        got = {"hazard": None, "tiles": {}}
        lead = waves.cache_file(name)
        if lead.is_file():
            seen = cards(np.load(lead))
            best = max(((likeness(m, r), lang) for m in seen for lang, r in refs.items()), default=(0.0, None))
            got["hazard"] = {"score": round(best[0], 3), "lang": best[1], "cards": len(seen)}
        for w, key in enumerate(intros.data_keys(data)):
            slots = intros.wave_slots(data["hud"][w], data["hud_t"][w], bank)
            if slots is None:
                continue
            scores, down = slots
            row = []
            for s in range(4):
                a, b = np.argsort(scores[s])[::-1][:2]
                row.append([keys[a], round(float(scores[s][a]), 3), keys[b], round(float(scores[s][b]), 3), bool(down[s])])
            got["tiles"][key] = row
        out[name] = got
    return out


def read(workers: int = 2) -> None:
    target = WORK / "extra.json"
    out = json.loads(target.read_text()) if target.is_file() else {}
    todo = [p for p in intros.read_files() if p.stem.replace("__job-", "/job-") not in out and "__job-" in p.name]
    parts = [todo[i : i + 20] for i in range(0, len(todo), 20)]
    with mp.get_context("spawn").Pool(workers) as pool:
        for part in pool.imap_unordered(work, parts):
            out.update(part)
    target.write_text(json.dumps(out) + "\n")
    print(len(todo), "read,", len(out), "in all", flush=True)

