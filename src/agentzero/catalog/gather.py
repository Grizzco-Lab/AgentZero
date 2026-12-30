"""gather [FOLDER ...]: what is new, brought together before the catalog is made again.

First what other hands left in their folders (nothing there is changed):
  FOLDER/cache/{jobs,intros,extrawave}/*.npz   frames of new videos, read as agentzero.state.waves and intros read them:
                                               into AgentZero's cache (extrawave: the work folder), what is there kept
  FOLDER/cache/teams, plates-old/*.json         who each job is played with, by its name plates (teams.py)
  FOLDER/moves*.html, spots*.json              pages and places of movement tricks
  FOLDER/catalog.sqlite                        its tables `moves` and `spots`
Then every job of the corpus without labels: its frames are read from the video where they are not there yet (slow: some 20 s
a job, over Dropbox), and AgentZero's label steps run over those jobs alone, then ours. When every job has its labels
nothing of that runs.
"""

import json
import re
import shutil
import sqlite3
import sys
from pathlib import Path

from agentzero.catalog import THEME, WORK, extra, extrawave, more, rows, teams
from agentzero.catalog.build import copy_tables
from agentzero.state import intros, waves


def take(folder: Path) -> None:
    for kind, target in (("jobs", waves.CACHE / "jobs"), ("intros", intros.CACHE), ("extrawave", extrawave.KEPT)):
        new = [p for p in (folder / "cache" / kind).glob("*.npz") if not p.name.endswith(".part.npz") and not (target / p.name).exists()]
        target.mkdir(parents=True, exist_ok=True)
        for path in new:
            shutil.copy2(path, target / path.name)
        if new:
            print(folder.name, kind, len(new), "taken")
    marks = [*folder.glob("plates-old/*.json"), *folder.glob("cache/teams/*.json")]
    for path in marks:
        found = json.loads(path.read_text())
        teams.keep(path.stem, found.get("jobs", found))
    if marks:
        print(folder.name, "name plates of", len(marks), "videos taken")
    moves = WORK / "moves"
    moves.mkdir(parents=True, exist_ok=True)
    for path in folder.glob("spots*.json"):
        shutil.copy2(path, moves / path.name)
        print(folder.name, path.name, "taken")
    for path in folder.glob("moves*.html"):
        # a page made before the lab showed it does not know the lab's theme yet
        text = re.sub(r"^setTheme\(recall\(.*$", lambda _: THEME, path.read_text(), flags=re.MULTILINE)
        (moves / path.name).write_text(text)
        print(folder.name, path.name, "taken" if THEME in text else "taken; it will not follow the lab's theme")
    if (folder / "catalog.sqlite").is_file():
        db = sqlite3.connect(f"file:{moves / 'moves.sqlite'}", uri=True)
        db.execute("ATTACH ? AS theirs", (f"file:{folder / 'catalog.sqlite'}?mode=ro",))
        if db.execute("SELECT COUNT(*) FROM theirs.sqlite_master WHERE name IN ('moves', 'spots')").fetchone()[0] == 2:
            copy_tables(db, "theirs", "main")
            db.commit()
            print(folder.name, db.execute("SELECT stage, COUNT(*) FROM spots GROUP BY stage").fetchall(), "spots taken")
        db.close()


def label(names: set[str]) -> None:
    """AgentZero's label steps over these jobs' frames (its own commands go over the whole cache again); their labels are
    added to its files, the others stay as they are."""

    def files(folder: Path, jobs: set[str]) -> list[Path]:
        return [p for n in sorted(jobs) if (p := folder / (n.replace("/", "__") + ".npz")).is_file()]

    # the named title frames are what a stage's name is held against
    waves.read_files = lambda: files(waves.CACHE / "jobs", names | set(waves.NAMED))
    intros.read_files = lambda: files(intros.CACHE, names)
    for path, step in (
        (waves.CACHE / "weapons.json", lambda: waves.read_weapons(2)),
        (waves.CACHE / "stages.json", waves.read_stages),
        (waves.CACHE / "screens.json", waves.read_screens),
        (intros.CACHE / "tides.json", lambda: intros.read_tides(2)),
        (intros.CACHE / "slots.json", lambda: intros.read_slots(2)),
        (intros.CACHE / "events.json", lambda: intros.read_events(2)),
    ):
        kept = json.loads(path.read_text())
        try:
            found = step()
        finally:
            path.write_text(json.dumps(kept, indent=0) + "\n")
        path.write_text(json.dumps(kept | {n: found[n] for n in names if n in found}, indent=0) + "\n")


def main() -> None:
    for folder in sys.argv[1:]:
        take(Path(folder).resolve())
    every = waves.corpus_jobs()
    done = rows.labels("weapons.json").keys() & rows.labels("intros/events.json").keys()
    jobs = [j for j in every if waves.job_name(j) not in done]
    print(len(jobs), "jobs without labels")
    teams.gather(every, {j["id"] for j in jobs})
    if not jobs:
        return
    names = [waves.job_name(j) for j in jobs]
    waves.all_jobs = lambda: jobs
    waves.read_all(2, names)
    intros.read_all(2, names)
    extrawave.frames(jobs)
    label(set(names))
    extra.read(2)
    extrawave.label()
    more.read()


if __name__ == "__main__":
    main()
