"""The catalog of the top players' videos: every wave of the corpus by stage, weapon, tide, event and player, the movement
tricks found in them, and the pages to look at them, which Grizzco Lab shows in its app Catalog.

``make.sh`` runs all of it and puts the result where the lab shows it (its head says how). In order: gather (labels of videos
that are new), rows, build (catalog.sqlite), shifts (where more of a weapon would be) and page (index.html); moves/ holds
the finders of the movement tricks. catalog.py asks the database; it is put beside it, with README.md, which tells the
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
THEME = """// Grizzco Lab shows this page in a frame and hands it its own theme: one switch, the lab's
setTheme(new URLSearchParams(location.search).get("theme") || recall("catalog-theme") || (matchMedia("(prefers-color-scheme: dark)").matches ? "dark" : "light"));
if (self !== top) {
  $("theme").hidden = true;
  addEventListener("message", (e) => { if (e.source === parent && ["light", "dark"].includes(e.data?.theme)) setTheme(e.data.theme); });
}"""
"""How a page of ours picks its theme, in place of its /*THEME*/; it needs a setTheme(), a recall() and a button #theme."""
