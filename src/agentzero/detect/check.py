"""The perception check page: held-out frames with the detector's boxes drawn,
for the player to mark what is wrong (AgentOne's gate 1,
``src/agentone/perception.md``).

At most 30 frames, 10 from each held-out set: the player's held-out
sessions and Azu's held-out videos (the pseudo-boxes' held-out frames,
decoded already: :mod:`agentzero.detect.pseudo`) and Azu's test video
KD6OO2oZyxA, which nothing trained on (inside its waves, from the corpus's
wave table). In each set half the frames are drawn among those where the
detector reports one of :data:`BOSSES`, half among all, at random (seeded),
so the page checks the bosses without showing only them.

Each frame shows the boxes the detector reports at ``--min-score`` or more
(one box a place: a box overlapping a better one by IoU 0.7 is left out),
numbered, with a "wrong" tick per box (the class is wrong, or there is
nothing there) and a "missed" tick per frame (a thing the decisions need
has no box), and a note. Ticks stay in the browser as they change; Save
writes ``perception-check.json`` (``frames``: each with its source, time and
boxes, each box with ``wrong``, and the frame's ``missed`` and ``note``).

Usage::

    uv run python -m agentzero.detect.check --checkpoint runs/agentone/perception/det-a/best \\
        --out runs/agentone/perception/check.html
"""

import argparse
import base64
import html
import io
import json
import random
import subprocess
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torchvision.ops import box_iou

from agentzero.detect import pseudo
from agentzero.detect.model import Detector

CORPUS = Path("/home/cjr/DropboxRemote/SalmonRun/TopPlayers")
TEST_VIDEO = "KD6OO2oZyxA"
PER_SET = 10
WIDTH = 960
"""Width of the pictures on the page."""

BOSSES = {
    "steelhead",
    "flyfish",
    "scrapper",
    "steel_eel",
    "stinger",
    "maws",
    "drizzler",
    "drizzler_torpedo",
    "fish_stick",
    "flipper_flopper",
    "big_shot",
    "big_shot_cannon",
    "slammin_lid",
    "griller",
    "mudmouth",
    "gold_mudmouth",
}

COLORS = {
    "player": "#ff6fd8",
    "golden_egg": "#ffd23f",
    "basket": "#ffffff",
    "goldie": "#e6a500",
}
"""Box colours; the bosses red, the lesser Salmonids blue, else gray."""


CLICK_CLASSES = (
    "golden_egg",
    "chum",
    "cohock",
    "snatcher",
    "smallfry",
    "goldie",
    "player",
    "dead_player",
    "basket",
    "steelhead",
    "scrapper",
    "steel_eel",
    "stinger",
    "flyfish",
    "drizzler",
    "drizzler_torpedo",
    "maws",
    "big_shot",
    "big_shot_cannon",
    "fish_stick",
    "flipper_flopper",
    "slammin_lid",
    "griller",
    "mudmouth",
    "gold_mudmouth",
)
"""The classes a click on a picture may mark as missed (SAM 2 turns each
click into a box, :mod:`agentzero.detect.verified`)."""


def color(cls: str) -> str:
    if cls in COLORS:
        return COLORS[cls]
    if cls in BOSSES:
        return "#ff3b3b"
    if cls in ("smallfry", "chum", "cohock", "snatcher"):
        return "#4fb3ff"
    return "#b0b0b0"


def one_a_place(boxes: list[dict], iou: float = 0.7) -> list[dict]:
    """The boxes by score, leaving out any that overlaps a better one by
    ``iou`` or more (the detector may give one place two classes)."""
    boxes = sorted(boxes, key=lambda b: -b["score"])
    kept: list[dict] = []
    for box in boxes:
        xyxy = torch.tensor(
            [[box["x"], box["y"], box["x"] + box["w"], box["y"] + box["h"]]]
        )
        if kept:
            others = torch.tensor(
                [[k["x"], k["y"], k["x"] + k["w"], k["y"] + k["h"]] for k in kept]
            )
            if box_iou(xyxy, others).max() >= iou:
                continue
        kept.append(box)
    return kept


def held_out_frames(folder: Path) -> dict[str, list[dict]]:
    """The pseudo-boxes' held-out frames by set (``sessions``, ``videos``),
    each with its picture's path, source and store frame."""
    found: dict[str, list[dict]] = {"sessions": [], "videos": []}
    for line in pseudo.read_manifest(folder / "pseudo.jsonl"):
        if line["split"] != "val":
            continue
        kind = "sessions" if line["source"].startswith("session:") else "videos"
        found[kind].append(
            {
                "set": kind,
                "source": line["source"],
                "entry": line["entry"],
                "frame": line["frame"],
                "path": str(folder / line["picture"]),
            }
        )
    return found


def test_video_times(
    rng: random.Random, count: int
) -> tuple[Path, dict | None, list[float]]:
    """``count`` times inside the test video's waves (2 s after a wave's
    start to 1 s before its end), its path and game region."""
    jobs = [json.loads(line) for line in (CORPUS / "segments.jsonl").open()]
    jobs = [
        j
        for j in jobs
        if Path(j["video"]).stem == TEST_VIDEO and not j.get("dive") and j.get("waves")
    ]
    waves = [w for j in jobs for w in j["waves"]]
    video = CORPUS / jobs[0]["video"]
    table = video.with_suffix(".wave_starts.json")
    region = json.loads(table.read_text()).get("region") if table.is_file() else None
    times = []
    for _ in range(count):
        wave = rng.choice(waves)
        times.append(round(rng.uniform(wave["start_s"] + 2, wave["end_s"] - 1), 2))
    return video, region, sorted(times)


def grab(video: Path, t: float, region: dict | None) -> Image.Image | None:
    """The game picture at ``t`` s of a video, at its own size."""
    vf = []
    if region:
        vf.append(f"crop={region['w']}:{region['h']}:{region['x']}:{region['y']}")
    cmd = ["ffmpeg", "-v", "error", "-nostdin", "-ss", f"{t:.2f}", "-i", str(video)]
    cmd += ["-frames:v", "1"] + (["-vf", ",".join(vf)] if vf else [])
    cmd += ["-f", "image2pipe", "-vcodec", "png", "-"]
    out = subprocess.run(cmd, capture_output=True, check=False).stdout
    return Image.open(io.BytesIO(out)).convert("RGB") if out else None


@torch.no_grad()
def detect(
    detector: Detector | list[Detector], image: Image.Image, min_score: float
) -> list[dict]:
    """A detector's boxes on a picture, one a place; of several detectors,
    their boxes together, one a place (the best score keeps a place), each
    with the detectors that found it (``found_by``, their run folders), so
    one page checks all of them at once."""
    frame = torch.from_numpy(np.asarray(image).copy()).permute(2, 0, 1)
    detectors = detector if isinstance(detector, list) else [detector]
    boxes = []
    for d in detectors:
        name = Path(d.source).parent.name
        boxes += [b | {"found_by": [name]} for b in d.detect(frame[None], min_score)[0]]
    kept = one_a_place(boxes)
    if len(detectors) > 1:
        for box in kept:
            here = torch.tensor(
                [[box["x"], box["y"], box["x"] + box["w"], box["y"] + box["h"]]]
            )
            for other in boxes:
                if other is box or other["class"] != box["class"]:
                    continue
                there = torch.tensor(
                    [
                        [
                            other["x"],
                            other["y"],
                            other["x"] + other["w"],
                            other["y"] + other["h"],
                        ]
                    ]
                )
                if box_iou(here, there)[0, 0] >= 0.5:
                    box["found_by"] = sorted(
                        set(box["found_by"]) | set(other["found_by"])
                    )
    return kept


def load_detectors(checkpoints: list[Path]) -> list[Detector]:
    """Each checkpoint loaded on the GPU when there is one."""
    found = []
    for checkpoint in checkpoints:
        detector = Detector(checkpoint)
        detector.load("cuda" if torch.cuda.is_available() else "cpu")
        found.append(detector)
    return found


def shown_before(paths: list[Path]) -> set[tuple]:
    """The frames earlier check pages showed (saved checks or the pages
    themselves): ``(entry, frame)`` or ``("t", source, t)`` each."""
    import re

    seen = set()
    for path in paths:
        text = path.read_text()
        if path.suffix == ".html":
            frames = json.loads(
                re.search(r"const FRAMES = (\[.*?\]);\n", text, re.DOTALL).group(1)
            )
        else:
            frames = json.loads(text)["frames"]
        for f in frames:
            if "t" in f:
                seen.add(("t", f["source"], round(float(f["t"]), 2)))
            if f.get("entry") is not None:
                seen.add((f["entry"], int(f["frame"])))
    return seen


def pick(rng: random.Random, frames: list[dict], count: int) -> list[dict]:
    """Half among the frames with a boss box, half among all (no frame
    twice), in the frames' order."""
    with_boss = [f for f in frames if any(b["class"] in BOSSES for b in f["boxes"])]
    chosen = rng.sample(with_boss, min(count // 2, len(with_boss)))
    rest = [f for f in frames if f not in chosen]
    chosen += rng.sample(rest, min(count - len(chosen), len(rest)))
    return sorted(chosen, key=lambda f: (f["source"], f.get("frame", 0), f.get("t", 0)))


def jpeg(image: Image.Image) -> str:
    small = image.resize(
        (WIDTH, round(image.height * WIDTH / image.width)), Image.BICUBIC
    )
    buf = io.BytesIO()
    small.save(buf, "JPEG", quality=85)
    return base64.b64encode(buf.getvalue()).decode()


def card(k: int, item: dict) -> str:
    w, h = item["size"]
    shapes, rows = [], []
    for n, box in enumerate(item["boxes"], 1):
        x, y, bw, bh = box["x"] * w, box["y"] * h, box["w"] * w, box["h"] * h
        c = color(box["class"])
        shapes.append(
            f'<rect x="{x:.1f}" y="{y:.1f}" width="{bw:.1f}" height="{bh:.1f}" stroke="{c}"/>'
            f'<text x="{x + 3:.1f}" y="{max(y - 4, 14):.1f}" fill="{c}">{n}</text>'
        )
        rows.append(
            f'<label class="box"><input type="checkbox" name="wrong-{n - 1}">'
            f'<span class="n" style="color:{c}">{n}</span> {html.escape(box["class"])}'
            f' <span class="score">{box["score"]:.2f}</span></label>'
        )
    where = (
        f"{item['source']} · {int(item['t'] // 60)}:{item['t'] % 60:05.2f}"
        if "t" in item
        else f"{item['source']} · {item['entry']} · store frame {item['frame']}"
    )
    tag = {"sessions": "you", "videos": "azu", "test": "test"}[item["set"]]
    label = {
        "sessions": "your held-out session",
        "videos": "Azu held out",
        "test": "Azu's test video",
    }[item["set"]]
    listing = "".join(rows) or '<p class="none">No box at this score.</p>'
    options = "".join(
        f'<option value="{c}">{html.escape(c.replace("_", " "))}</option>'
        for c in CLICK_CLASSES
    )
    return f"""
<section class="card" data-id="{k}">
  <div class="head"><span class="id">#{k + 1}</span><span class="tag {tag}">{label}</span>
    <span class="meta">{html.escape(where)} · {len(item["boxes"])} box(es)</span></div>
  <div class="body">
    <div class="pic"><img alt="frame" src="data:image/jpeg;base64,{item["jpeg"]}">
      <svg viewBox="0 0 {w} {h}" preserveAspectRatio="none">{"".join(shapes)}</svg></div>
    <div class="side">
      <div class="boxes">{listing}</div>
      <label class="wrong"><input type="checkbox" name="missed"> Missed something</label>
      <label class="click">Click what was missed, as <select name="as">{options}</select></label>
      <div class="added"></div>
      <input type="text" name="note" placeholder="What is wrong or missed (optional)">
    </div>
  </div>
</section>"""


STYLE = """
:root { --bg: #f6f5f2; --card: #fff; --fg: #1d1d1f; --muted: #6b6b70; --line: #dcdad4;
  --accent: #7a3cff; --bad: #c62828; --you: #2e7d32; --azu: #1565c0; --test: #8d5a00;
  color-scheme: light dark; }
@media (prefers-color-scheme: dark) { :root { --bg: #151517; --card: #1f1f22; --fg: #ececee;
  --muted: #9a9aa2; --line: #333338; --accent: #a98bff; --bad: #ff6b6b; --you: #7bd88f;
  --azu: #82b1ff; --test: #ffcc80; } }
* { box-sizing: border-box; }
body { margin: 0; background: var(--bg); color: var(--fg);
  font: 14px/1.45 system-ui, -apple-system, "Segoe UI", sans-serif; }
header { position: sticky; top: 0; z-index: 2; background: var(--bg); border-bottom: 1px solid var(--line);
  padding: 10px 16px; display: flex; gap: 12px; align-items: center; flex-wrap: wrap; }
header h1 { font-size: 17px; margin: 0 8px 0 0; }
header .note { color: var(--muted); flex: 1 1 320px; }
header .count { font-variant-numeric: tabular-nums; color: var(--muted); }
button { font: inherit; padding: 6px 12px; border-radius: 6px; border: 1px solid var(--line);
  background: var(--card); color: var(--fg); cursor: pointer; }
button.primary { background: var(--accent); border-color: var(--accent); color: #fff; }
main { padding: 12px 16px 40px; display: grid; gap: 12px; }
.card { background: var(--card); border: 1px solid var(--line); border-radius: 8px; padding: 10px 12px; }
.card.is-wrong { border-color: var(--bad); box-shadow: inset 3px 0 0 var(--bad); }
.head { display: flex; gap: 10px; align-items: center; flex-wrap: wrap; margin-bottom: 8px; }
.head .id { font-weight: 600; font-variant-numeric: tabular-nums; }
.head .meta { color: var(--muted); font-size: 12.5px; }
.tag { padding: 1px 8px; border-radius: 10px; font-size: 12px; border: 1px solid currentColor; }
.tag.you { color: var(--you); } .tag.azu { color: var(--azu); } .tag.test { color: var(--test); }
.body { display: grid; grid-template-columns: minmax(0, 960px) minmax(240px, 360px); gap: 12px; align-items: start; }
@media (max-width: 900px) { .body { grid-template-columns: 1fr; } }
.pic { position: relative; }
.pic img { width: 100%; height: auto; display: block; border-radius: 4px; }
.pic svg { position: absolute; inset: 0; width: 100%; height: 100%; }
.pic rect { fill: none; stroke-width: 3; vector-effect: non-scaling-stroke; }
.pic text { font: 600 22px system-ui, sans-serif; paint-order: stroke; stroke: #000; stroke-width: 4px; }
.side { display: grid; gap: 8px; }
.boxes { display: grid; gap: 3px; }
.box { display: flex; gap: 6px; align-items: center; }
.box .n { font-weight: 700; min-width: 1.6em; text-align: right; font-variant-numeric: tabular-nums; }
.box .score { color: var(--muted); font-variant-numeric: tabular-nums; }
.box input:checked ~ * { text-decoration: line-through; color: var(--bad); }
.none { margin: 0; color: var(--muted); }
.wrong { display: flex; gap: 6px; align-items: center; font-weight: 600; }
.click { display: flex; gap: 6px; align-items: center; color: var(--muted); font-size: 13px; }
.click select { font: inherit; }
.added { display: flex; flex-wrap: wrap; gap: 4px; font-size: 12.5px; }
.added span { padding: 1px 6px; border-radius: 10px; border: 1px solid var(--bad); color: var(--bad); }
.pic { cursor: crosshair; }
.pic circle { fill: none; stroke: #00ff7f; stroke-width: 3; vector-effect: non-scaling-stroke; }
input[type=checkbox] { width: 17px; height: 17px; }
input[type=text] { font: inherit; padding: 5px 8px; border-radius: 6px; border: 1px solid var(--line);
  background: var(--bg); color: var(--fg); width: 100%; }
"""

SCRIPT = """
const KEY = "agentone-perception-check-" + document.body.dataset.run;
const FRAMES = %FRAMES%;
const cards = [...document.querySelectorAll(".card")];
function collect() {
  let wrong = 0, boxes = 0, missed = 0;
  const frames = cards.map((card) => {
    const k = Number(card.dataset.id);
    const f = FRAMES[k];
    const marks = f.boxes.map((b, i) => {
      const w = card.querySelector(`[name=wrong-${i}]`).checked;
      wrong += w; boxes += 1;
      return { ...b, wrong: w };
    });
    const isMissed = card.querySelector("[name=missed]").checked;
    const note = card.querySelector("[name=note]").value.trim();
    const added = clicks[k] || [];
    missed += isMissed || added.length > 0;
    card.classList.toggle("is-wrong", isMissed || added.length > 0 || marks.some((b) => b.wrong));
    return { ...f, boxes: marks, missed: isMissed || added.length > 0, note, added };
  });
  document.querySelector("#count").textContent =
    `${wrong} of ${boxes} boxes wrong, ${missed} of ${frames.length} frames missing something`;
  return { run: document.body.dataset.run, checkpoint: document.body.dataset.checkpoint,
           min_score: Number(document.body.dataset.minScore), frames };
}
const clicks = {};
function drawClicks(card) {
  const k = Number(card.dataset.id);
  const svg = card.querySelector(".pic svg");
  svg.querySelectorAll("circle, .clicked").forEach((n) => n.remove());
  const [w, h] = FRAMES[k].size;
  const list = card.querySelector(".added");
  list.innerHTML = "";
  (clicks[k] || []).forEach((c, i) => {
    const dot = document.createElementNS("http://www.w3.org/2000/svg", "circle");
    dot.setAttribute("cx", c.x * w); dot.setAttribute("cy", c.y * h); dot.setAttribute("r", 14);
    svg.appendChild(dot);
    const chip = document.createElement("span");
    chip.textContent = `${c.class.replace(/_/g, " ")} ✕`;
    chip.title = "remove";
    chip.addEventListener("click", () => { clicks[k].splice(i, 1); drawClicks(card); save(); });
    list.appendChild(chip);
  });
}
for (const card of cards) {
  card.querySelector(".pic").addEventListener("click", (event) => {
    const k = Number(card.dataset.id);
    const rect = card.querySelector(".pic img").getBoundingClientRect();
    const x = (event.clientX - rect.left) / rect.width, y = (event.clientY - rect.top) / rect.height;
    if (x < 0 || x > 1 || y < 0 || y > 1) return;
    (clicks[k] = clicks[k] || []).push({ class: card.querySelector("[name=as]").value,
      x: Math.round(x * 1e4) / 1e4, y: Math.round(y * 1e4) / 1e4 });
    drawClicks(card); save();
  });
}
function save() { try { localStorage.setItem(KEY, JSON.stringify(collect())); } catch (e) {} }
try {
  const saved = JSON.parse(localStorage.getItem(KEY) || "null");
  if (saved) for (const card of cards) {
    const got = saved.frames.find((f) => f.id === Number(card.dataset.id));
    if (!got) continue;
    got.boxes.forEach((b, i) => {
      const box = card.querySelector(`[name=wrong-${i}]`);
      if (box) box.checked = !!b.wrong;
    });
    card.querySelector("[name=missed]").checked = !!got.missed;
    card.querySelector("[name=note]").value = got.note || "";
    if (got.added && got.added.length) { clicks[got.id] = got.added; drawClicks(card); }
  }
} catch (e) {}
collect();
document.addEventListener("input", save);
document.addEventListener("change", save);
document.querySelector("#save").addEventListener("click", () => {
  const blob = new Blob([JSON.stringify(collect(), null, 1) + "\\n"], { type: "application/json" });
  const a = document.createElement("a");
  a.href = URL.createObjectURL(blob); a.download = document.body.dataset.file; a.click();
  URL.revokeObjectURL(a.href);
});
"""


def page(
    items: list[dict],
    checkpoint: str,
    min_score: float,
    run: str,
    file: str = "perception-check.json",
) -> str:
    frames = [
        {k: v for k, v in item.items() if k not in ("jpeg", "path")} | {"id": i}
        for i, item in enumerate(items)
    ]
    note = (
        f"{len(items)} frames the detector never trained on: your held-out sessions, Azu's held-out "
        f"videos and Azu's test video. Its boxes at score {min_score:.2f} or more are drawn "
        "(red: bosses, blue: lesser Salmonids, yellow: eggs, pink: players, white: the basket). "
        "Tick a box that is wrong (wrong class, or nothing there); click on a thing that has no box "
        "(pick its class first: each click marks one, a click on its chip removes it), or tick Missed "
        "where a thing a "
        "decision needs has no box (a boss, its weak point, an egg, the basket, a teammate), and "
        f"say what in the note. Your ticks stay in this browser; Save writes {file}."
    )
    cards = "".join(card(i, item) for i, item in enumerate(items))
    script = SCRIPT.replace("%FRAMES%", json.dumps(frames, ensure_ascii=False))
    return f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Perception check</title><style>{STYLE}</style></head>
<body data-file="{file}" data-run="{html.escape(run)}" data-checkpoint="{html.escape(checkpoint)}" data-min-score="{min_score}">
<header><h1>Perception check</h1><span class="note">{html.escape(note)}</span>
<span class="count" id="count"></span>
<button class="primary" id="save">Save {file}</button></header>
<main>{cards}
</main>
<script>{script}</script></body></html>
"""


def build(
    checkpoint: Path,
    folder: Path,
    out: Path,
    min_score: float,
    seed: int,
    per_set: int = PER_SET,
    also: list[Path] | None = None,
    exclude: set[tuple] | None = None,
) -> list[dict]:
    """Pick the frames, run the detector (and ``also``'s, their boxes
    together) on them and write the page; frames in ``exclude``
    (:func:`shown_before`) are never picked."""
    rng = random.Random(seed)
    exclude = exclude or set()
    detector = load_detectors([checkpoint, *(also or [])])
    sets = held_out_frames(folder)
    items = []
    for name in ("sessions", "videos"):
        frames = [f for f in sets[name] if (f["entry"], f["frame"]) not in exclude]
        for f in frames:
            with Image.open(f["path"]) as image:
                f["boxes"] = detect(detector, image.convert("RGB"), min_score)
        items += pick(rng, frames, per_set)
    video, region, times = test_video_times(rng, per_set * 4)
    times = [t for t in times if ("t", f"video:{TEST_VIDEO}", t) not in exclude]
    test = []
    for t in times:
        image = grab(video, t, region)
        if image is None:
            continue
        test.append(
            {
                "set": "test",
                "source": f"video:{TEST_VIDEO}",
                "t": t,
                "boxes": detect(detector, image, min_score),
                "image": image,
            }
        )
    items += pick(rng, test, per_set)
    for item in items:
        image = item.pop("image", None) or Image.open(item["path"]).convert("RGB")
        item["size"] = list(image.size)
        item["jpeg"] = jpeg(image)
        item.pop("path", None)
    names = [checkpoint.parent.name] + [c.parent.name for c in also or []]
    run = f"{'+'.join(names)}-seed{seed}"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(
        page(
            items,
            " ".join(str(c) for c in [checkpoint, *(also or [])]),
            min_score,
            run,
            out.with_suffix(".json").name if also else "perception-check.json",
        )
    )
    return items


def wanted(
    gate_rows: list[dict], boxes: int = 20, sources: int = 3
) -> dict[str, tuple[int, int]]:
    """Per detector class gate 1 cannot measure yet (a gate's rows,
    :mod:`agentzero.detect.gate`): the boxes it lacks and its sources."""
    need = {}
    for row in gate_rows:
        if row["class"] not in CLICK_CLASSES:
            continue
        if row["boxes"] < boxes or row["sources"] < sources:
            need[row["class"]] = (max(0, boxes - row["boxes"]), row["sources"])
    return need


def pool(
    detections: list[Path],
    need: dict[str, tuple[int, int]],
    per_source: int = 10,
    gap: int = 30,
) -> list[dict]:
    """Held-out store frames worth checking: where a detector's boxes
    (score 0.4 or more, :func:`agentzero.detect.weakpoints.detect_store`)
    hold the classes ``need`` names, the most such boxes first, at most
    ``per_source`` a session or video, :data:`gap` store frames apart."""
    held = pseudo.held_out_sources()
    by_source: dict[str, list[tuple[float, dict]]] = {}
    for path in detections:
        if not path.is_file():
            continue
        for line in path.open():
            row = json.loads(line)
            entry = row["entry"]
            source = (
                f"session:{entry.split('/')[1]}"
                if entry.startswith("sessions/")
                else f"video:{entry.split('/')[0]}"
            )
            if source not in held:
                continue
            value = sum(
                1 for b in row["boxes"] if b["class"] in need and b["score"] >= 0.4
            )
            if value:
                by_source.setdefault(source, []).append(
                    (value, row | {"source": source})
                )
    chosen = []
    for source, rows in by_source.items():
        rows.sort(key=lambda r: -r[0])
        taken: list[dict] = []
        for _, row in rows:
            if len(taken) >= per_source:
                break
            if any(
                t["entry"] == row["entry"] and abs(t["frame"] - row["frame"]) < gap
                for t in taken
            ):
                continue
            taken.append(row)
        chosen += taken
    return chosen


def choose(
    items: list[dict], need: dict[str, tuple[int, int]], count: int, per_source: int = 4
) -> list[dict]:
    """Greedily the ``count`` frames whose boxes cover most of what ``need``
    lacks: a box of a class counts while the class still lacks boxes, a
    source new to a class with fewer than 3 counts 3 more."""
    left = {c: n for c, (n, _) in need.items()}
    sources = {c: set() for c in need}
    have = {c: s for c, (_, s) in need.items()}
    picked: list[dict] = []
    used: dict[str, int] = {}
    while len(picked) < count:
        best, best_gain = None, 0.0
        for item in items:
            if item in picked or used.get(item["source"], 0) >= per_source:
                continue
            gain = 0.0
            for c in need:
                n = sum(1 for b in item["boxes"] if b["class"] == c)
                if not n:
                    continue
                gain += min(n, left[c])
                if have[c] + len(sources[c]) < 3 and item["source"] not in sources[c]:
                    gain += 3
            if gain > best_gain:
                best, best_gain = item, gain
        if best is None:
            break
        picked.append(best)
        used[best["source"]] = used.get(best["source"], 0) + 1
        for c in need:
            n = sum(1 for b in best["boxes"] if b["class"] == c)
            if n:
                left[c] = max(0, left[c] - n)
                sources[c].add(best["source"])
    return picked


def build_targeted(
    checkpoint: Path,
    out: Path,
    min_score: float,
    seed: int,
    gate_json: Path,
    detections: list[Path],
    count: int = 30,
) -> list[dict]:
    """A check page of ``count`` held-out frames chosen for the classes gate
    1 cannot measure yet (:func:`wanted`, :func:`pool`, :func:`choose`):
    candidates from the detections of the held-out sessions and Azu's
    held-out videos, the pseudo-boxes' held-out frames and 40 frames of the
    test video; their pictures kept under ``<perception>/verified/pool``,
    each frame's ``picture`` relative to ``<perception>``."""
    from agentzero.state.discover import source_frames
    from agentzero.state.store import STORE

    rng = random.Random(seed)
    need = wanted(json.loads(gate_json.read_text())["rows"])
    root = pseudo.OUT.parent
    pool_dir = root / "verified" / "pool"
    candidates = []
    rows = pool(detections, need)
    by_entry: dict[str, list[dict]] = {}
    for row in rows:
        by_entry.setdefault(row["entry"], []).append(row)
    for entry, mine in sorted(by_entry.items()):
        frames = sorted({r["frame"] for r in mine})
        missing = [
            k for k in frames if not (pool_dir / entry / f"{k:05d}.jpg").is_file()
        ]
        if missing:
            for k, picture in zip(
                missing, source_frames(STORE, entry, missing), strict=True
            ):
                path = pool_dir / entry / f"{k:05d}.jpg"
                path.parent.mkdir(parents=True, exist_ok=True)
                Image.fromarray(picture).save(path, "JPEG", quality=93)
        for r in mine:
            candidates.append(
                {
                    "set": "sessions" if entry.startswith("sessions/") else "videos",
                    "source": r["source"],
                    "entry": entry,
                    "frame": r["frame"],
                    "path": str(pool_dir / entry / f"{r['frame']:05d}.jpg"),
                }
            )
    for frames in held_out_frames(pseudo.OUT).values():
        candidates += frames
    video, region, times = test_video_times(rng, 40)
    for t in times:
        path = pool_dir / TEST_VIDEO / f"{t:09.2f}.jpg"
        if not path.is_file():
            image = grab(video, t, region)
            if image is None:
                continue
            path.parent.mkdir(parents=True, exist_ok=True)
            image.save(path, "JPEG", quality=93)
        candidates.append(
            {"set": "test", "source": f"video:{TEST_VIDEO}", "t": t, "path": str(path)}
        )
    detector = Detector(checkpoint)
    detector.load("cuda" if torch.cuda.is_available() else "cpu")
    for item in candidates:
        with Image.open(item["path"]) as image:
            item["boxes"] = detect(detector, image.convert("RGB"), min_score)
    items = choose(candidates, need, count)
    items.sort(
        key=lambda f: (
            f["set"] != "sessions",
            f["set"] != "videos",
            f["source"],
            f.get("frame", 0),
            f.get("t", 0),
        )
    )
    for item in items:
        image = Image.open(item["path"]).convert("RGB")
        item["size"] = list(image.size)
        item["jpeg"] = jpeg(image)
        item["picture"] = str(Path(item.pop("path")).relative_to(root))
    run = f"{checkpoint.parent.name}-need-seed{seed}"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(
        page(items, str(checkpoint), min_score, run, "perception-check-2.json")
    )
    print("classes wanted:", {c: n for c, (n, _) in need.items()}, file=sys.stderr)
    return items


def main() -> None:
    """Command line entry point."""
    parser = argparse.ArgumentParser(description="The perception check page.")
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--pseudo", type=Path, default=pseudo.OUT)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--min-score", type=float, default=0.4)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--per-set", type=int, default=PER_SET)
    parser.add_argument(
        "--need",
        type=Path,
        help="a gate's rows (gate.py --json): pick frames for the classes it cannot measure",
    )
    parser.add_argument("--detections", type=Path, nargs="*", default=[])
    parser.add_argument(
        "--also",
        type=Path,
        nargs="*",
        default=[],
        help="more checkpoints: their boxes join the page's, one a place",
    )
    parser.add_argument(
        "--exclude",
        type=Path,
        nargs="*",
        default=[],
        help="earlier check pages or saved checks: their frames are not shown again",
    )
    args = parser.parse_args()
    if args.need:
        items = build_targeted(
            args.checkpoint,
            args.out,
            args.min_score,
            args.seed,
            args.need,
            args.detections,
        )
    else:
        items = build(
            args.checkpoint,
            args.pseudo,
            args.out,
            args.min_score,
            args.seed,
            args.per_set,
            args.also,
            shown_before(args.exclude),
        )
    boxes = sum(len(i["boxes"]) for i in items)
    print(f"done; {len(items)} frames, {boxes} boxes: {args.out}")


if __name__ == "__main__":
    main()
