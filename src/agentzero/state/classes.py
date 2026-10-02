"""Class-aware object targets for the state encoder.

The store-wide pass (:func:`agentzero.state.discover.write_pass`) leaves
every mask SAM 2 found on its frames (1 Hz in the player's sessions,
0.5 Hz in the corpus) with its cluster. The clusters become groups by
the names the player gave them on the naming sheet (``object-names.json``: the
same name merges clusters, "junk" drops one, an unnamed cluster is
dropped once any cluster has a name; a cluster marked mixed keeps its
name, which says what it mixes, "Cohock + Steelhead"; without names every
cluster is a group of its own). Masks less like their cluster's centre than
:data:`MIN_SIMILARITY` are left out. Per pass frame (:func:`frame_targets`):

- ``class_map`` uint8 ``[rows, cols]``: per 14 x 14 patch, 1 + the group
  whose masks cover most of it when they cover at least
  :data:`MIN_COVER`, 0 for none, :data:`IGNORE` under the HUD's corners;
- ``present`` ``[G]``: whether a mask of each group is on screen;
- ``nearest`` ``[G, 3]``: the one nearest the crosshair (the screen's
  centre): its offset to the right and down in half screens (-1 to 1)
  and the square root of its area share; NaN without one.

``classes.npz`` beside each entry's ``masks.npz`` (``frames``, the pass
frames, and the three arrays over them) and ``groups.json`` in the
masks' folder (the groups' names and clusters). :func:`load_classes`
spreads them over an entry's store frames for training.

Usage::

    uv run python -m agentzero.state.classes [--names object-names.json]
"""

import argparse
import difflib
import json
from pathlib import Path

import numpy as np

from agentzero.state.discover import (
    FINE,
    MASKS,
    OUT,
    SALMONIDS,
    THUMB,
    creature_name,
    hud_cells,
    round_four_pool,
)
from agentzero.state.signals import FRAME, PATCH

MIN_COVER = 0.3
"""Share of a patch a group's masks must cover to name it."""

MIN_SIMILARITY = 0.35
"""Least similarity of a mask to its cluster's centre (in the PCA space,
cosine) for it to count."""

IGNORE = 255

ROWS, COLS = FRAME[0] // PATCH, FRAME[1] // PATCH


def groups_of(k: int, names: dict | None) -> tuple[np.ndarray, list[dict]]:
    """Each cluster's group (-1: dropped) and the groups, ``{name,
    clusters}`` each, from ``object-names.json``'s content (None: every cluster
    its own group)."""
    table = np.full(k, -1, np.int16)
    if not names or not names.get("clusters"):
        groups = [{"name": f"cluster {c}", "clusters": [c]} for c in range(k)]
        table[:] = np.arange(k)
        return table, groups
    by_name: dict[str, list[int]] = {}
    for c, entry in sorted(names["clusters"].items(), key=lambda kv: int(kv[0])):
        name = (entry.get("name") or "").strip()
        if not name or name.lower() == "junk":
            continue
        by_name.setdefault(name, []).append(int(c))
    groups = [{"name": n, "clusters": cs} for n, cs in sorted(by_name.items())]
    for g, group in enumerate(groups):
        table[group["clusters"]] = g
    return table, groups


def mask_cover(box: np.ndarray, thumb: np.ndarray) -> tuple[slice, slice, np.ndarray]:
    """The patches a mask's box spans and the share of each the mask
    covers: ``rows``, ``cols`` and float ``[len(rows), len(cols)]``.

    Args:
        box: ``x0, y0, x1, y1`` in store pixels.
        thumb: packed bits of the mask in its box (:data:`THUMB` square).
    """
    bits = np.unpackbits(thumb)[: THUMB * THUMB].reshape(THUMB, THUMB)
    x0, y0, x1, y1 = (int(v) for v in np.round(box))
    x1, y1 = max(x1, x0 + 1), max(y1, y0 + 1)
    r0, r1 = y0 // PATCH, min(ROWS, (y1 - 1) // PATCH + 1)
    c0, c1 = x0 // PATCH, min(COLS, (x1 - 1) // PATCH + 1)
    canvas = np.zeros(((r1 - r0) * PATCH, (c1 - c0) * PATCH), np.float32)
    ys = ((np.arange(y1 - y0) + 0.5) / (y1 - y0) * THUMB).astype(int)
    xs = ((np.arange(x1 - x0) + 0.5) / (x1 - x0) * THUMB).astype(int)
    region = bits[ys][:, xs]
    oy, ox = y0 - r0 * PATCH, x0 - c0 * PATCH
    h = min(region.shape[0], canvas.shape[0] - oy)
    w = min(region.shape[1], canvas.shape[1] - ox)
    canvas[oy : oy + h, ox : ox + w] = region[:h, :w]
    cover = canvas.reshape(r1 - r0, PATCH, c1 - c0, PATCH).mean((1, 3))
    return slice(r0, r1), slice(c0, c1), cover


def frame_targets(
    box: np.ndarray,
    thumb: np.ndarray,
    area: np.ndarray,
    group: np.ndarray,
    groups: int,
    hud: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """``class_map``, ``present`` and ``nearest`` of one frame's masks (see
    the module); masks of group -1 are left out."""
    cover = np.zeros((groups, ROWS, COLS), np.float32)
    present = np.zeros(groups, np.float32)
    nearest = np.full((groups, 3), np.nan, np.float32)
    best = np.full(groups, np.inf)
    height, width = FRAME
    for i in np.flatnonzero(group >= 0):
        g = int(group[i])
        rows, cols, share = mask_cover(box[i], thumb[i])
        cover[g, rows, cols] = np.minimum(1.0, cover[g, rows, cols] + share)
        present[g] = 1
        dx = ((box[i, 0] + box[i, 2]) / 2 - width / 2) / (width / 2)
        dy = ((box[i, 1] + box[i, 3]) / 2 - height / 2) / (height / 2)
        distance = dx * dx + dy * dy
        if distance < best[g]:
            best[g] = distance
            nearest[g] = (dx, dy, np.sqrt(float(area[i])))
    class_map = np.zeros((ROWS, COLS), np.uint8)
    if groups:
        top = cover.argmax(0)
        class_map = np.where(cover.max(0) >= MIN_COVER, top + 1, 0).astype(np.uint8)
    class_map[hud] = IGNORE
    return class_map, present, nearest


def frames_classes(data, group: np.ndarray, groups: int) -> dict[str, np.ndarray]:
    """The targets of a pass entry's frames (``masks.npz``'s content) from
    each mask's group (-1: left out)."""
    frames = data["frames"]
    hud = hud_cells()
    class_map = np.zeros((len(frames), ROWS, COLS), np.uint8)
    present = np.zeros((len(frames), groups), np.float32)
    nearest = np.full((len(frames), groups, 3), np.nan, np.float32)
    if len(data["frame"]):
        order = np.searchsorted(frames, data["frame"])
        bounds = np.searchsorted(order, np.arange(len(frames) + 1))
        for f in range(len(frames)):
            sl = slice(bounds[f], bounds[f + 1])
            class_map[f], present[f], nearest[f] = frame_targets(
                data["box"][sl],
                data["thumb"][sl],
                data["area"][sl],
                group[sl],
                groups,
                hud,
            )
    else:
        class_map[:, hud] = IGNORE
    return {
        "frames": frames,
        "class_map": class_map,
        "present": present,
        "nearest": nearest.astype(np.float16),
    }


SAME_NAME = 0.95
"""How alike two names' letters must be (difflib's ratio) for one group:
"object in the background" joins "objects in the background", "paintable
wall" stays apart from "unpaintable wall" (0.93)."""


def kept_name(given: dict | str | None) -> str:
    """A name the player gave (an ``object-names`` entry or a carried name)
    as a group's, or "" when its masks are left out: no name, "junk",
    marked mixed, or naming several kinds ("Cohock + chum")."""
    if isinstance(given, dict):
        if given.get("mixed"):
            return ""
        given = given.get("name")
    name = (given or "").strip()
    return "" if not name or name.lower() == "junk" or "+" in name else name


def group_index(groups: list[dict], name: str) -> int:
    """The group a kept name belongs to, added when new: a Salmonid's name
    spelled as :data:`~agentzero.state.discover.SALMONIDS` spells it
    ("scrapper", "flyflish"), else a group's whose letters are alike within
    :data:`SAME_NAME`."""

    def letters(n: str) -> str:
        return "".join(ch for ch in n.lower() if ch.isalpha())

    spelled = creature_name(name)
    if spelled not in SALMONIDS:
        alike = [
            g["name"]
            for g in groups
            if difflib.SequenceMatcher(None, letters(name), letters(g["name"])).ratio()
            >= SAME_NAME
        ]
        spelled = alike[0] if alike else name
    for i, g in enumerate(groups):
        if g["name"] == spelled:
            return i
    groups.append({"name": spelled, "clusters": []})
    return len(groups) - 1


def round_three_groups(out: Path, names3: dict | None) -> tuple[np.ndarray, list[dict]]:
    """Each round 3 cluster's group (-1: left out) and the groups: the
    player's round 3 name where given (marked mixed: left out), else the
    name it carried from rounds 1 and 2
    (:func:`agentzero.state.discover.round_three`), as :func:`kept_name`
    and :func:`group_index` keep and spell it."""
    data = np.load(out / "clusters-3.npz")
    carried = [str(c) for c in data["carried"]]
    given = {int(c): e for c, e in (names3 or {}).get("clusters", {}).items()}
    groups: list[dict] = []
    table = np.full(len(carried), -1, np.int64)
    for c in range(len(carried)):
        mine = given.get(c, {})
        name = kept_name(mine if mine.get("name") or mine.get("mixed") else carried[c])
        if name:
            table[c] = group_index(groups, name)
            groups[table[c]]["clusters"].append(c)
    return table, groups


def round_four_groups(
    out: Path, names4: dict | None, groups: list[dict]
) -> tuple[np.ndarray | None, np.ndarray | None, np.ndarray, list[dict]]:
    """Round 4's split of mixed round 3 clusters (:func:`agentzero.state.discover.round_four`):
    its centres, the round 3 clusters it split, each of its groups' group
    (-1: round 3 decides, -2: left out) and the groups with its names added."""
    path = out / "clusters-4.npz"
    if names4 is None or not path.is_file():
        return None, None, np.zeros(0, np.int64), groups
    data = np.load(path)
    groups = [dict(g) for g in groups]
    table = np.full(len(data["centres"]), -1, np.int64)
    for c, entry in names4.get("clusters", {}).items():
        if not (entry.get("name") or "").strip() and not entry.get("mixed"):
            continue
        name = kept_name(entry)
        if not name:
            table[int(c)] = -2
            continue
        table[int(c)] = group_index(groups, name)
        groups[table[int(c)]].setdefault("round4", []).append(int(c))
    return data["centres"].astype(np.float32), data["split"], table, groups


def round_five_b_groups(
    relaxed: Path, out: Path, names5b: dict | None, groups: list[dict]
) -> tuple[dict[str, tuple[np.ndarray, np.ndarray]], list[dict]]:
    """Round 5b's names (:func:`agentzero.state.discover.round_five_b`) over
    every mask of its pool, the player's sessions' and the corpus's jobs'
    (:func:`agentzero.state.discover.round_four_pool`): per entry, the rows
    of its masks in the pool and their group (-2: left out), and the groups
    with its names added. A sub-group takes the player's name, a hidden one
    the name it carried; both as :func:`kept_name` keeps them."""
    path = out / "clusters-5b.npz"
    if names5b is None or not path.is_file():
        return {}, groups
    five = np.load(path)
    fine = np.load(out / FINE)
    pool, names = round_four_pool(relaxed, relaxed, out)
    n = len(pool["frame"])
    if not (
        np.array_equal(fine["frame"][:n], pool["frame"])
        and np.array_equal(fine["box"][:n], pool["box"])
    ):
        raise ValueError(f"round 5b's pool ({FINE}) is not the relaxed pass's now")
    given = names5b.get("clusters", {})
    groups = [dict(g) for g in groups]
    table = np.full(len(five["centres"]), -2, np.int64)
    for c in range(len(five["centres"])):
        name = kept_name(given.get(str(c), str(five["carried"][c])))
        if name:
            table[c] = group_index(groups, name)
            groups[table[c]].setdefault("round5b", []).append(c)
    sub = np.full(n, -1, np.int64)
    sub[five["rows"]] = five["label"]
    by_entry = {}
    for e in np.unique(pool["entry"]):
        rows = np.flatnonzero(pool["entry"] == e)
        by_entry[names[e]] = (pool["row"][rows], table[sub[rows]])
    return by_entry, groups


def relaxed_mask_groups(
    relaxed: Path,
    out: Path,
    names3_path: Path | None,
    min_similarity: float = MIN_SIMILARITY,
    names4_path: Path | None = None,
    names5b_path: Path | None = None,
) -> tuple[list[tuple[Path, dict, np.ndarray]], list[dict]]:
    """Every entry of the relaxed pass with each of its masks' group (-1:
    left out), named by round 3 (each mask's nearest round 3 centre, in
    the clusters' PCA space; masks less alike than ``min_similarity`` left
    out), round 4 where given and round 5b over round 4 where given: per
    entry its ``masks.npz`` path, the file's content and the groups of its
    masks, and the groups."""
    table, groups = round_three_groups(
        out,
        json.loads(names3_path.read_text())
        if names3_path and names3_path.is_file()
        else None,
    )
    centres = np.load(out / "clusters-3.npz")["centres"].astype(np.float32)
    names4 = (
        json.loads(names4_path.read_text())
        if names4_path and names4_path.is_file()
        else None
    )
    centres4, split, table4, groups = round_four_groups(out, names4, groups)
    names5b = (
        json.loads(names5b_path.read_text())
        if names5b_path and names5b_path.is_file()
        else None
    )
    five, groups = round_five_b_groups(relaxed, out, names5b, groups)
    found = []
    for path in sorted(relaxed.rglob("masks.npz")):
        data = dict(np.load(path))
        group = np.full(len(data["frame"]), -1, np.int64)
        if len(data["frame"]):
            y = data["pca"].astype(np.float32)
            y /= np.linalg.norm(y, axis=1, keepdims=True) + 1e-6
            sim = y @ centres.T
            best = sim.argmax(1)
            group = table[best]
            if centres4 is not None:
                inside = np.isin(best, split)
                if inside.any():
                    named = table4[(y[inside] @ centres4.T).argmax(1)]
                    group[inside] = np.where(
                        named == -2, -1, np.where(named >= 0, named, group[inside])
                    )
            rows, named = five.get(
                path.parent.relative_to(relaxed).as_posix(), ((), ())
            )
            group[np.asarray(rows, np.int64)] = np.maximum(np.asarray(named), -1)
            group = np.where(
                sim[np.arange(len(best)), best] >= min_similarity, group, -1
            )
        found.append((path, data, group))
    return found, groups


def write_classes_relaxed(
    relaxed: Path,
    out: Path,
    names3_path: Path | None,
    min_similarity: float = MIN_SIMILARITY,
    names4_path: Path | None = None,
    names5b_path: Path | None = None,
) -> list[dict]:
    """``classes.npz`` beside every entry of the relaxed pass and
    ``groups.json``, its masks named as :func:`relaxed_mask_groups` names
    them."""
    found, groups = relaxed_mask_groups(
        relaxed, out, names3_path, min_similarity, names4_path, names5b_path
    )
    for path, data, group in found:
        result = frames_classes(data, group, len(groups))
        partial = path.with_name(".classes.part.npz")
        np.savez(partial, **result)
        partial.replace(path.with_name("classes.npz"))
    (relaxed / "groups.json").write_text(
        json.dumps(
            {
                "groups": groups,
                "names3": None if names3_path is None else str(names3_path),
                "names4": None if names4_path is None else str(names4_path),
                "names5b": None if names5b_path is None else str(names5b_path),
                "min_similarity": min_similarity,
                "entries": len(found),
            },
            indent=1,
        )
        + "\n"
    )
    print(f"done; {len(found)} entries, {len(groups)} groups", flush=True)
    return groups


def entry_classes(
    masks_path: Path,
    table: np.ndarray,
    groups: int,
    min_similarity: float,
    refined: np.ndarray | None = None,
) -> dict[str, np.ndarray]:
    """An entry's targets on its pass frames (see the module); ``refined``,
    when given, is each mask's group from round 2 (-1 where round 1's
    cluster decides)."""
    data = np.load(masks_path)
    frames = data["frames"]
    hud = hud_cells()
    class_map = np.zeros((len(frames), ROWS, COLS), np.uint8)
    present = np.zeros((len(frames), groups), np.float32)
    nearest = np.full((len(frames), groups, 3), np.nan, np.float32)
    if len(data["frame"]):
        group = table[data["cluster"].astype(int)]
        if refined is not None:
            group = np.where(
                refined >= -1, np.where(refined >= 0, refined, group), group
            )
            group = np.where(refined == -2, -1, group)  # round 2 called it junk
        group = np.where(
            data["similarity"].astype(np.float32) >= min_similarity, group, -1
        )
        order = np.searchsorted(frames, data["frame"])
        bounds = np.searchsorted(order, np.arange(len(frames) + 1))
        for f in range(len(frames)):
            sl = slice(bounds[f], bounds[f + 1])
            class_map[f], present[f], nearest[f] = frame_targets(
                data["box"][sl],
                data["thumb"][sl],
                data["area"][sl],
                group[sl],
                groups,
                hud,
            )
    else:
        class_map[:, hud] = IGNORE
    return {
        "frames": frames,
        "class_map": class_map,
        "present": present,
        "nearest": nearest.astype(np.float16),
    }


def refine(
    masks_dir: Path,
    clusters2_path: Path,
    names2: dict,
    groups: list[dict],
    table: np.ndarray,
) -> tuple[dict[Path, np.ndarray], list[dict]]:
    """Round 2's names over round 1's (:func:`agentzero.state.discover.round_two`):
    per entry, each mask's group (round 2's name where its sub-cluster has
    one, -2 where that is junk, -1 where round 1 decides), and the groups
    with round 2's names added (the same name joins a group)."""
    by_name = {g["name"]: i for i, g in enumerate(groups)}
    groups = [dict(g) for g in groups]
    data = np.load(clusters2_path)
    paths = [
        p for p in sorted(masks_dir.rglob("masks.npz")) if len(np.load(p)["frame"])
    ]
    sizes = [len(np.load(p)["frame"]) for p in paths]
    whole = np.full(sum(sizes), -1, np.int64)
    sub_group = np.full(len(data["centres"]), -1, np.int64)
    for c, entry in names2.get("clusters", {}).items():
        name = (entry.get("name") or "").strip()
        if not name:
            continue
        if name.lower() == "junk":
            sub_group[int(c)] = -2
            continue
        if name not in by_name:
            by_name[name] = len(groups)
            groups.append({"name": name, "clusters": []})
        sub_group[int(c)] = by_name[name]
        groups[by_name[name]].setdefault("round2", []).append(int(c))
    whole[data["rows"]] = sub_group[data["label"]]
    out, start = {}, 0
    for path, size in zip(paths, sizes):
        out[path] = whole[start : start + size]
        start += size
    del table  # round 1's table stays the caller's
    return out, groups


def write_classes(
    masks_dir: Path,
    clusters_path: Path,
    names_path: Path | None,
    min_similarity: float,
    names2_path: Path | None = None,
    clusters2_path: Path | None = None,
) -> list[dict]:
    """``classes.npz`` of every entry of the pass and ``groups.json``; with
    round 2's names and clusters, its names over round 1's."""
    k = len(np.load(clusters_path)["centres"])
    names = (
        json.loads(names_path.read_text())
        if names_path is not None and names_path.is_file()
        else None
    )
    table, groups = groups_of(k, names)
    refined: dict[Path, np.ndarray] = {}
    if names2_path is not None and clusters2_path is not None:
        refined, groups = refine(
            masks_dir,
            clusters2_path,
            json.loads(names2_path.read_text()),
            groups,
            table,
        )
    count = 0
    for path in sorted(masks_dir.rglob("masks.npz")):
        out = entry_classes(path, table, len(groups), min_similarity, refined.get(path))
        partial = path.with_name(".classes.part.npz")
        np.savez(partial, **out)
        partial.replace(path.with_name("classes.npz"))
        count += 1
    (masks_dir / "groups.json").write_text(
        json.dumps(
            {
                "groups": groups,
                "names": None if names_path is None else str(names_path),
                "names2": None if names2_path is None else str(names2_path),
                "min_similarity": min_similarity,
                "entries": count,
            },
            indent=1,
        )
        + "\n"
    )
    print(f"done; {count} entries, {len(groups)} groups", flush=True)
    return groups


def read_groups(masks_dir: Path = MASKS) -> list[dict]:
    """The groups of the last :func:`write_classes` ([] without)."""
    path = masks_dir / "groups.json"
    return json.loads(path.read_text())["groups"] if path.is_file() else []


def load_classes(
    folder: Path, frames: int, groups: int
) -> dict[str, np.ndarray] | None:
    """An entry's targets over its ``frames`` store frames: ``class_map``
    uint8 ``[frames, rows, cols]`` (:data:`IGNORE` on frames without a
    pass), ``present`` ``[frames, G]`` and ``nearest`` ``[frames, G, 3]``
    (NaN there); None without ``classes.npz`` or with another number of
    groups."""
    path = folder / "classes.npz"
    if not path.is_file():
        return None
    data = np.load(path)
    if data["present"].shape[1] != groups:
        return None
    index = data["frames"]
    keep = index < frames
    class_map = np.full((frames, ROWS, COLS), IGNORE, np.uint8)
    present = np.full((frames, groups), np.nan, np.float32)
    nearest = np.full((frames, groups, 3), np.nan, np.float32)
    class_map[index[keep]] = data["class_map"][keep]
    present[index[keep]] = data["present"][keep]
    nearest[index[keep]] = data["nearest"][keep].astype(np.float32)
    return {"class_map": class_map, "present": present, "nearest": nearest}


def main() -> None:
    """Command line entry point."""
    parser = argparse.ArgumentParser(description="Class-aware object targets.")
    parser.add_argument("--masks", type=Path, default=MASKS)
    parser.add_argument("--clusters", type=Path, default=OUT / "clusters.npz")
    parser.add_argument(
        "--names", type=Path, help="the naming sheet's object-names.json"
    )
    parser.add_argument("--min-similarity", type=float, default=MIN_SIMILARITY)
    parser.add_argument("--names2", type=Path, help="round 2's object-names-2.json")
    parser.add_argument(
        "--relaxed", type=Path, help="name the relaxed pass's masks by round 3 instead"
    )
    parser.add_argument("--names3", type=Path, help="round 3's object-names-3.json")
    parser.add_argument("--names4", type=Path, help="round 4's object-names-4.json")
    parser.add_argument(
        "--names5b", type=Path, help="round 5b's object-names-5b.json (over round 4)"
    )
    parser.add_argument(
        "--out", type=Path, default=OUT, help="the discovery's folder (clusters-*.npz)"
    )
    parser.add_argument("--clusters2", type=Path, default=OUT / "clusters-2.npz")
    args = parser.parse_args()
    if args.relaxed:
        write_classes_relaxed(
            args.relaxed,
            args.out,
            args.names3,
            args.min_similarity,
            args.names4,
            args.names5b,
        )
        return
    write_classes(
        args.masks,
        args.clusters,
        args.names,
        args.min_similarity,
        args.names2,
        args.clusters2 if args.names2 else None,
    )


if __name__ == "__main__":
    main()
