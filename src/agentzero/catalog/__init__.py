"""The catalog of the top players' videos: every wave of the corpus by stage, weapon, tide, event and player, the movement
tricks found in them, and the pages to look at them, which Grizzco Lab shows in its app Catalog.

``make.sh`` runs all of it and puts the result where the lab shows it (its head says how). In order: gather (labels of videos
that are new), rows, build (catalog.sqlite), shifts (where more of a weapon would be), moves.climbs (the climbs and jumps of two
stages) and page (index.html); moves/ holds the finders of the movement tricks too. catalog.py asks the database; it is put beside it, with README.md, which tells the
owner what all of this is.
"""

import os
from pathlib import Path

HERE = Path(__file__).resolve().parent
WORK = Path(os.environ.get("CATALOG_WORK") or HERE.parents[2] / "runs/catalog")
"""What the catalog is made from beside AgentZero's cache, and what is made: labels, reads, rows, the database, the pages."""
LOCAL = Path.home() / ".cache/nosnap/train-corpus/TopPlayers"
"""The corpus's videos that are on this machine too, under the corpus's own names."""
PLACES = WORK / "moves/experts"
"""The waves whose places on the map were read, a folder each with its table.json."""
THEME = """// Grizzco Lab shows this page in a frame and hands it its own look: light or dark, and the colors of its theme
function look(told) {
  if (!["light", "dark"].includes(told?.theme)) return;
  setTheme(told.theme);
  const style = document.documentElement.style, own = { bg: "--bg", card: "--panel", text: "--ink", muted: "--soft", line: "--rule", accent: "--accent" };
  for (const [name, mine] of Object.entries(own)) if (CSS.supports("color", told[name] ?? "")) style.setProperty(mine, told[name]);
  if (!told.accent) return;
  // what the lab does not name is mixed of what it does, so that it reads on any theme
  for (const [mine, some] of [["--hover", "var(--ink) 7%"], ["--on", "var(--accent) 36%"]]) style.setProperty(mine, `color-mix(in oklab, ${some}, var(--panel))`);
  style.setProperty("--on-ink", "var(--ink)");
}
setTheme(recall("catalog-theme") || (matchMedia("(prefers-color-scheme: dark)").matches ? "dark" : "light"));
if (self !== top) {
  $("theme").hidden = true;
  look(Object.fromEntries(new URLSearchParams(location.search)));
  addEventListener("message", (e) => { if (e.source === parent) look(e.data); });
}"""
"""How a page of ours takes the lab's look, or alone its reader's own light or dark, in place of its /*THEME*/; it needs a
setTheme(), a recall(), a button #theme and the colors named here on the right."""
