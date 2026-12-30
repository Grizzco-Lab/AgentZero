"""AgentZero's wave rows (:func:`agentzero.state.waves.table`, its own rules) for every job of the corpus into the work
folder's rows.json, from the labels of AgentZero's cache, those kept in the work folder (labels/: the 66 videos read on the
Mac on 2026-12-29, whose frames are not in the cache) and the further examples' (more.json). AgentZero's own files, its
runs/scores/waves.json too, are only read."""

import json

from agentzero.catalog import WORK
from agentzero.state import intros, waves

CACHE = waves.CACHE
FILES = ("weapons.json", "stages.json", "screens.json", "intros/tides.json", "intros/slots.json", "intros/events.json")


def labels(file: str) -> dict:
    """A label file of both places, {job: its reads}: the cache's where both have a job."""
    kept = WORK / "labels" / file
    return (json.loads(kept.read_text()) if kept.is_file() else {}) | json.loads((CACHE / file).read_text())


def main() -> None:
    jobs = waves.corpus_jobs()
    names = {waves.job_name(j) for j in jobs}
    got = {f: {k: v for k, v in labels(f).items() if k in names} for f in FILES}
    stages, events, added = got["stages.json"], got["intros/events.json"], [0, 0]
    more = json.loads((WORK / "more.json").read_text())
    for name, read in more["stages"].items():
        if name in names and not (stages.get(name) or {}).get("key"):
            stages[name] = read
            added[0] += 1
    for name, by in more["messages"].items():
        for wave, read in by.items():
            if name in names and not (events.get(name, {}).get(wave) or {}).get("key"):
                events.setdefault(name, {})[wave] = read
                added[1] += 1
    print("by the further examples: stages", added[0], "messages", added[1])
    merged = WORK / "merged"
    (merged / "intros").mkdir(parents=True, exist_ok=True)
    for f, found in got.items():
        (merged / f).write_text(json.dumps(found))
        print(f, len(found))
    waves.CACHE, intros.CACHE, waves.OUT = merged, merged / "intros", WORK / "rows.json"
    read = set(got["weapons.json"]) & set(events)
    waves.all_jobs = lambda: [j for j in jobs if waves.job_name(j) in read]
    waves.table()
    print(len(read), "of", len(jobs), "jobs read")


if __name__ == "__main__":
    main()
