"""The review page: sampled moments of every event type, each with frames
around it, the HUD's corner and the job's results screen, for the user to
confirm or correct (``reward-check.html``; Save writes
``reward-check.json``).

Per type (:data:`TYPES`) up to :data:`PER_TYPE` events of the recorder's
(``crew_revived`` and ``team_delivery`` as they are: the question there is
whether the recorder did it), drawn at random from different jobs, by
:data:`QUOTA` from Azu's jobs, the other players', the own archive's and
the player's sessions. Each card shows the frames at :data:`OFFSETS` around
the event, the HUD's top-left corner at the event with the recorder's
icon framed, what the labels read there and the job's results-screen
numbers beside the labels' counts. The user ticks Right or Wrong, may say
what it is instead and adds a note; the marks stay in the browser
(localStorage) and Save writes the JSON.
"""

import base64
import html
import io
import json
import random
import subprocess
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from agentzero.rewards import RESULTS
from agentzero.rewards import events as E

TYPES = (
    "delivery",
    "pickup",
    "pass",
    "death",
    "rescued",
    "crew_revived",
    "boss_kill",
    "team_delivery",
)

QUESTIONS = {
    "delivery": "Did the player put this golden egg into the basket (carried or thrown)?",
    "pickup": "Did the player pick up a golden egg here?",
    "pass": "Did the player throw or drop an egg here that did not go into the basket?",
    "death": "Was the player splatted here?",
    "rescued": "Did a teammate revive the player here?",
    "crew_revived": "A teammate came back here. Did the player revive them (shoot their life ring)?",
    "boss_kill": "Did the player splat this Boss Salmonid?",
    "team_delivery": "This egg was credited to a teammate. Was it really not the player's?",
}

PER_TYPE = 20
OFFSETS = (-1.0, -0.4, 0.0, 0.5)
"""Seconds around the event of the frames shown."""

FRAME_W = 360
HUD_BOX = (0, 0, 260, 200)
"""The HUD corner shown (at 720p): the wave, timer, counter, the crew's
icons and their egg badges."""

ICON_X = (56, 108, 160, 211)


def jpeg(image: Image.Image, quality: int = 62) -> str:
    out = io.BytesIO()
    image.save(out, "JPEG", quality=quality)
    return "data:image/jpeg;base64," + base64.b64encode(out.getvalue()).decode()


def grab(video: Path, t: float, region: dict | None = None) -> Image.Image | None:
    """One frame of ``video`` at ``t`` as a 1280 x 720 picture."""
    vf = "scale=1280:720"
    if region:
        vf = f"crop={region['w']}:{region['h']}:{region['x']}:{region['y']},{vf}"
    raw = subprocess.run(
        [
            "ffmpeg", "-v", "error", "-nostdin", "-threads", "2",
            "-ss", f"{max(0.0, t):.3f}", "-i", str(video), "-frames:v", "1",
            "-vf", vf, "-f", "rawvideo", "-pix_fmt", "rgb24", "pipe:1",
        ],
        capture_output=True,
        check=False,
    ).stdout  # fmt: skip
    if len(raw) < 1280 * 720 * 3:
        return None
    return Image.fromarray(
        np.frombuffer(raw[: 1280 * 720 * 3], np.uint8).reshape(720, 1280, 3)
    )


def mmss(t: float) -> str:
    t = max(0, int(t))
    return (
        f"{t // 3600}:{t // 60 % 60:02d}:{t % 60:02d}"
        if t >= 3600
        else f"{t // 60}:{t % 60:02d}"
    )


def group_of(header: dict) -> str:
    """The sampling group of a job: ``azu``, ``others`` (the other top
    players), ``sessions`` or ``own`` (the own archive)."""
    if header["corpus"] == "top":
        return "azu" if header.get("channel") == "Azu" else "others"
    return header["corpus"]


QUOTA = {"azu": 8, "others": 4, "own": 4, "sessions": 4}
"""Cards of each type per group (a group short of them leaves its share to
the others)."""


def sample(corpora: list[tuple[str, Path]], seed: int = 0) -> list[dict]:
    """Up to :data:`PER_TYPE` events per type, one a job where possible, by
    :data:`QUOTA` from each group, each with its job's header."""
    rng = random.Random(seed)
    pools: dict[str, dict[str, list]] = {t: {g: [] for g in QUOTA} for t in TYPES}
    for _name, folder in corpora:
        for path in sorted(folder.glob("**/*.jsonl")):
            header, events = E.read(path)
            for e in events:
                if e["type"] not in pools:
                    continue
                if (
                    e["type"] not in ("crew_revived", "team_delivery")
                    and e["who"] != "own"
                ):
                    continue
                pools[e["type"]][group_of(header)].append((header, e))
    chosen = []
    for groups in pools.values():
        picked: list = []
        spare: list = []
        for group, pool in groups.items():
            rng.shuffle(pool)
            seen_jobs: set[str] = set()
            mine = []
            for header, e in pool:
                if header["job"] in seen_jobs:
                    spare.append((header, e))
                    continue
                seen_jobs.add(header["job"])
                (mine if len(mine) < QUOTA[group] else spare).append((header, e))
            picked += mine
        rng.shuffle(spare)
        picked += spare[: max(0, PER_TYPE - len(picked))]
        chosen += [{"header": h, "event": e} for h, e in picked[:PER_TYPE]]
    return chosen


def card(i: int, item: dict, root_of: dict[str, Path]) -> str:
    header, e = item["header"], item["event"]
    corpus = header["corpus"]
    video = Path(header["video"])
    if not video.is_absolute():
        video = root_of[corpus] / video
    pics = []
    hud_img = None
    for off in OFFSETS:
        pic = grab(video, e["t"] + off)
        if pic is None:
            continue
        if off == 0.0:
            corner = pic.crop(HUD_BOX)
            draw = ImageDraw.Draw(corner)
            x = ICON_X[header["own"]]
            draw.rectangle([x - 26, 128, x + 26, 182], outline=(0, 230, 120), width=2)
            hud_img = corner.resize(
                (HUD_BOX[2] * 3 // 2, HUD_BOX[3] * 3 // 2), Image.NEAREST
            )
        small = pic.resize((FRAME_W, FRAME_W * 9 // 16), Image.BILINEAR)
        pics.append(
            f'<figure><img class="frame" loading="lazy" src="{jpeg(small)}" alt="">'
            f"<figcaption>{off:+.1f} s</figcaption></figure>"
        )
    if hud_img is not None:
        pics.append(
            f'<figure><img class="frame" loading="lazy" src="{jpeg(hud_img, 80)}" alt="">'
            "<figcaption>the HUD at the event, the player's icon framed</figcaption></figure>"
        )
    truth = ""
    res = RESULTS / corpus / f"{header['job']}.json"
    if res.is_file():
        record = json.loads(res.read_text())
        if record.get("cards") and record.get("own") is not None:
            own = record["cards"][record["own"]]
            truth = (
                f"results screen: golden eggs {own.get('golden')}, rescues "
                f"{own.get('rescues')}, times rescued {own.get('rescued')}"
            )
    counts = header.get("counts", {})
    ours = (
        f"labels: deliveries {counts.get('delivery', 0)}, deaths {counts.get('death', 0)}, "
        f"rescued {counts.get('rescued', 0)}"
    )
    evidence = ", ".join(f"{k} {v}" for k, v in e["evidence"].items())
    link = f"file://{video}#t={max(0.0, e['t'] - 3):.1f}"
    who = "the player" if e["who"] == "own" else e["who"]
    tag = header.get("channel") or corpus
    data = {
        "id": i,
        "job": header["job"],
        "corpus": corpus,
        "channel": header.get("channel"),
        "video": str(video),
        "t": e["t"],
        "type": e["type"],
        "who": e["who"],
        "confidence": e["confidence"],
        "evidence": e["evidence"],
    }
    options = "".join(
        f'<option value="{t}">{t}</option>' for t in ("", *TYPES, "nothing")
    )
    return f"""
<section class="card" data-id="{i}" data-item='{html.escape(json.dumps(data))}'>
  <div class="head"><span class="id">#{i + 1}</span><span class="tag">{html.escape(e["type"])}</span>
    <span class="meta">{html.escape(str(tag))} · {html.escape(header["job"])} · wave {e.get("wave")} · {mmss(e["t"])} · {html.escape(who)} · confidence {e["confidence"]}</span>
    <a class="video" href="{html.escape(link)}">{html.escape(video.name)} at {mmss(e["t"] - 3)}</a></div>
  <div class="q">{html.escape(QUESTIONS[e["type"]])}</div>
  <div class="body"><div class="pics">{"".join(pics)}</div>
    <div class="side">
      <div class="detail">read from: {html.escape(evidence) or "-"}</div>
      <div class="detail">{html.escape(truth)}</div>
      <div class="detail">{html.escape(ours)}</div>
      <div class="answer"><label><input type="radio" name="v{i}" value="right"> Right</label>
        <label><input type="radio" name="v{i}" value="wrong"> Wrong</label>
        <label><input type="radio" name="v{i}" value="unsure"> Can't tell</label></div>
      <label class="instead">It is really <select name="instead">{options}</select></label>
      <textarea name="note" rows="2" placeholder="note"></textarea>
    </div></div>
</section>"""


STYLE = """
:root { --bg: #f6f5f2; --card: #fff; --fg: #1d1d1f; --muted: #6b6b70; --line: #dcdad4;
  --accent: #7a3cff; --bad: #c62828; --good: #2e7d32; color-scheme: light dark; }
@media (prefers-color-scheme: dark) { :root { --bg: #151517; --card: #1f1f22; --fg: #ececee;
  --muted: #9a9aa2; --line: #333338; --accent: #a98bff; --bad: #ff6b6b; --good: #7bd88f; } }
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
.card.is-right { box-shadow: inset 3px 0 0 var(--good); }
.head { display: flex; gap: 10px; align-items: center; flex-wrap: wrap; margin-bottom: 6px; }
.head .id { font-weight: 600; font-variant-numeric: tabular-nums; }
.head .meta { color: var(--muted); font-size: 12.5px; }
.head .video { font-size: 12.5px; color: var(--accent); }
.q { font-weight: 600; margin-bottom: 8px; }
.tag { padding: 1px 8px; border-radius: 10px; font-size: 12px; border: 1px solid currentColor; color: var(--accent); }
.body { display: grid; grid-template-columns: minmax(0, 1fr) minmax(240px, 320px); gap: 12px; align-items: start; }
@media (max-width: 900px) { .body { grid-template-columns: 1fr; } }
.pics { display: grid; grid-template-columns: repeat(auto-fit, minmax(220px, 1fr)); gap: 8px; }
figure { margin: 0; display: grid; gap: 4px; align-content: start; }
figcaption { color: var(--muted); font-size: 12px; }
.frame { width: 100%; height: auto; border-radius: 4px; display: block; }
.side { display: grid; gap: 8px; }
.detail { color: var(--muted); font-size: 12.5px; }
.answer { display: flex; gap: 12px; flex-wrap: wrap; }
textarea, select { font: inherit; width: 100%; background: var(--card); color: var(--fg);
  border: 1px solid var(--line); border-radius: 6px; padding: 4px 6px; }
"""

SCRIPT = """
const KEY = "agentone-reward-check-" + document.body.dataset.run;
const cards = [...document.querySelectorAll(".card")];
function collect() {
  let right = 0, wrong = 0;
  const moments = cards.map((card) => {
    const item = JSON.parse(card.dataset.item);
    const pick = card.querySelector("input[type=radio]:checked");
    const verdict = pick ? pick.value : null;
    right += verdict === "right"; wrong += verdict === "wrong";
    card.classList.toggle("is-wrong", verdict === "wrong");
    card.classList.toggle("is-right", verdict === "right");
    return { ...item, verdict, instead: card.querySelector("[name=instead]").value,
      note: card.querySelector("[name=note]").value.trim() };
  });
  document.querySelector("#count").textContent = `right ${right}, wrong ${wrong} of ${moments.length}`;
  return { run: document.body.dataset.run, moments };
}
function save() { try { localStorage.setItem(KEY, JSON.stringify(collect())); } catch (e) {} }
try {
  const saved = JSON.parse(localStorage.getItem(KEY) || "null");
  if (saved) for (const card of cards) {
    const got = saved.moments.find((m) => m.id === Number(card.dataset.id));
    if (!got) continue;
    if (got.verdict) { const r = card.querySelector(`input[value=${got.verdict}]`); if (r) r.checked = true; }
    card.querySelector("[name=instead]").value = got.instead || "";
    card.querySelector("[name=note]").value = got.note || "";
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


def build(
    out: Path,
    corpora: list[tuple[str, Path]],
    root_of: dict[str, Path],
    note: str,
    seed: int = 0,
) -> int:
    """Write the page; returns the number of cards."""
    items = sample(corpora, seed)
    cards = [card(i, item, root_of) for i, item in enumerate(items)]
    page = f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Reward check</title><style>{STYLE}</style></head>
<body data-file="reward-check.json" data-run="rewards-v1">
<header><h1>Reward check</h1>
<span class="note">{html.escape(note)}</span>
<span class="count" id="count"></span>
<button class="primary" id="save">Save reward-check.json</button></header>
<main>{"".join(cards)}</main>
<script>{SCRIPT}</script></body></html>
"""
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(page)
    return len(cards)
