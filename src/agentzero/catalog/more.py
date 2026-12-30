"""Title cards and first messages that AgentZero's named examples do not cover (a game in another language, a chat over the
name): held against examples of our own, more-refs.npz.

read() (gather.py runs it): the unread ones of AgentZero's cache against more-refs.npz, with the same thresholds as the
readers' own, added to the work folder's more.json, {"stages": {job: read}, "messages": {job: {wave key: read}}}.
When many stay unread, name some more by eye:

  python -m agentzero.catalog.more sheet DIR                      the unread ones grouped by likeness: stages.png, messages.png
  python -m agentzero.catalog.more name DIR stages 3 Cop_Shakeup  group 3 of the sheet is this stage (messages: an event's kind)
"""

import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from agentzero.catalog import HERE, WORK
from agentzero.state import intros, waves

ENOUGH = 700
"""Letter pixels (at half size) of a message worth grouping: a line or more, typed out."""


def unread() -> tuple[dict, dict]:
    """The unread title cards {job: (mask, crop)} and messages {(job, wave key): (mask, crop, time)}, of the corpus's jobs."""
    done = json.loads((waves.CACHE / "stages.json").read_text())
    events = json.loads((intros.CACHE / "events.json").read_text())
    ok = lambda name: not name.startswith(("own", "sessions"))
    titles, messages = {}, {}
    for path in waves.read_files():
        name = path.stem.replace("__", "/")
        if not ok(name) or (done.get(name) or {}).get("key"):
            continue
        d = np.load(path)
        if not len(d["lead_logo"]) or not len(d["title"]) or d["lead_logo"].max() < waves.LOGO_MATCH:
            continue
        crop = max(d["title"], key=lambda c: np.percentile(waves.name_region(c), 99))
        titles[name] = (waves.name_mask(crop), waves.name_region(crop))
    for path in intros.read_files():
        name = path.stem.replace("__", "/")
        if not ok(name):
            continue
        want = {k for k, r in events.get(name, {}).items() if r.get("key") is None}
        if not want:
            continue
        d = np.load(path)
        crops = None
        for w, key in enumerate(intros.data_keys(d)):
            if key not in want or d["extra"][w]:
                continue
            crops = crops or intros.images(d, "msg")
            got = intros.best_message(crops[w])
            if got and (got[1] > 127).sum() >= ENOUGH / 4:
                messages[name, key] = (got[1], crops[w][got[0]], round(float(d["msg_t"][w][got[0]]), 2))
    return titles, messages


def group(items: dict, alike, at: float) -> list[list]:
    groups: list[list] = []
    for key, item in items.items():
        for g in groups:
            if max(alike(items[k][0], item[0]) for k in g[:3]) >= at:
                g.append(key)
                break
        else:
            groups.append([key])
    return sorted(groups, key=len, reverse=True)


def sheet(out: Path) -> None:
    out.mkdir(parents=True, exist_ok=True)
    titles, messages = unread()
    told, masks = {}, {}
    for kind, items, alike, at, size in (("stages", titles, waves.name_similarity, 0.8, (448, 64)), ("messages", messages, intros.message_similarity, 0.8, (800, 180))):
        groups = group(items, alike, at)
        told[kind] = [[k if isinstance(k, str) else f"{k[0]}#{k[1]}" for k in g] for g in groups]
        few = groups[:40]
        im = Image.new("RGB", (2 * (size[0] + 90), -(-len(few) // 2) * size[1]))
        g = ImageDraw.Draw(im)
        for i, members in enumerate(few):
            x, y = i % 2 * (size[0] + 90), i // 2 * size[1]
            im.paste(Image.fromarray(items[members[0]][1]).convert("RGB"), (x + 90, y))
            g.text((x + 4, y + 8), f"{i}\n{len(members)} of them", fill=(255, 220, 90))
            for n, m in enumerate(members[:3]):
                masks[f"{kind}-{i}-{n}"] = items[m][0]
        im.save(out / f"{kind}.png")
        print(kind, len(items), "unread in", len(groups), "groups", [len(x) for x in groups[:20]])
    (out / "groups.json").write_text(json.dumps(told))
    np.savez_compressed(out / "groups.npz", **masks)


def name(folder: Path, kind: str, group: str, key: str) -> None:
    """A group of the sheet, up to three masks of it, as examples of `key`."""
    refs, masks = dict(np.load(HERE / "more-refs.npz")), np.load(folder / "groups.npz")
    mine = {f"{kind[:-1]}|{key}|{folder.name}-{group}-{n}": masks[f"{kind}-{group}-{n}"] for n in range(3) if f"{kind}-{group}-{n}" in masks.files}
    np.savez_compressed(HERE / "more-refs.npz", **refs | mine)
    print(len(mine), "examples more,", len(refs | mine), "in all")


def read() -> None:
    refs, out = np.load(HERE / "more-refs.npz"), WORK / "more.json"
    stage_refs, message_refs = {}, {}
    for key in refs.files:
        kind, name, _ = key.split("|")
        (stage_refs if kind == "stage" else message_refs).setdefault(name, []).append(refs[key])
    titles, messages = unread()
    got = json.loads(out.read_text()) if out.is_file() else {"stages": {}, "messages": {}}
    for name, (mask, _) in titles.items():
        best = {k: max(waves.name_similarity(mask, r) for r in rs) for k, rs in stage_refs.items()} | {"?": 0.0}
        r = waves.ranked(best, waves.STAGE_MATCH, waves.STAGE_MARGIN)
        if r["key"]:
            got["stages"][name] = {k: r[k] for k in ("key", "score", "second", "second_score")}
    for (name, key), (mask, _, t) in messages.items():
        best = {k: max(intros.message_similarity(mask, r) for r in rs) for k, rs in message_refs.items()}
        order = sorted(best.items(), key=lambda x: -x[1]) + [(None, 0.0)]
        (k, score), (second, low) = order[0], order[1]
        if score >= intros.MESSAGE_MATCH and score - low >= intros.MESSAGE_MARGIN:
            got["messages"].setdefault(name, {})[key] = {"key": k, "score": round(score, 3), "best": k, "second": second or "boss", "second_score": round(low, 3), "tide_sure": True, "t": t}
    out.write_text(json.dumps(got) + "\n")
    print("read by the further examples:", len(got["stages"]), "title cards,", sum(len(v) for v in got["messages"].values()), "messages")


if __name__ == "__main__":
    if sys.argv[1] == "sheet":
        sheet(Path(sys.argv[2]))
    elif sys.argv[1] == "name":
        name(Path(sys.argv[2]), *sys.argv[3:])
