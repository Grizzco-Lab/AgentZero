"""The experts' moves with a sure place, grouped by kind and by where they go from and to -> clusters.json, and
the stage from above with an arrow for each group -> map.png (to look at) and ground.png (the page's background; the one kept beside this file is it)."""

import json
from collections import Counter, defaultdict

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy.cluster.hierarchy import fcluster, linkage

from agentzero.catalog.moves.find import LAND
from agentzero.catalog.moves.view import BASKET, HERE

BOX = (-54.0, -24.0, 6.0, 22.0)  # x0, z0, x1, z1
WATER = 14.9
APART = 5.0
"""Two moves are of one place when their starts and ends lie within this of each other on average (the eye's places are
good to 1 or 2 units)."""
GROUPS = ("wall", "leap", "roll", "bank", "throw")


def ground_map(k: float) -> Image.Image:
    """The stage at high tide from above, k pixels a unit: the higher the lighter, its steps dark, its grates striped."""
    w, h = int((BOX[2] - BOX[0]) * k), int((BOX[3] - BOX[1]) * k)
    X, Z = np.meshgrid(BOX[0] + (np.arange(w) + 0.5) / k, BOX[1] + (np.arange(h) + 0.5) / k)
    y = LAND.ground(X.ravel(), Z.ravel(), 22.0).reshape(h, w)
    on = np.isfinite(y) & (y > WATER)
    a = np.full((h, w, 3), (160, 190, 205), np.float32)
    s = np.clip((y - 15) / 7, 0, 1)
    a[on] = (np.array([188, 172, 150]) + (np.array([250, 243, 230]) - np.array([188, 172, 150])) * s[..., None])[on]
    gr = on & ((X >= -47) & (X <= -41) & (Z >= -11) & (Z <= 5) | (X >= -50) & (X <= -33) & (Z >= -17) & (Z <= -11.5) | (X >= -41) & (X <= -33) & (Z >= 5.5) & (Z <= 8))
    a[gr & (((X + Z) * 1.5).astype(int) % 2 == 0)] = (150, 150, 156)
    f = np.where(on, y, 13.0)
    edge = np.zeros((h, w), bool)
    edge[1:] |= np.abs(np.diff(f, axis=0)) > 0.8
    edge[:, 1:] |= np.abs(np.diff(f, axis=1)) > 0.8
    a[edge] = (110, 95, 80)
    return Image.fromarray(a.astype(np.uint8))


def group(x: dict) -> str | None:
    if x["onto"] and x["kind"] in ("roll", "leap") or x["kind"] == "wall":
        return "wall"
    return x["kind"] if x["kind"] in GROUPS else None


if __name__ == "__main__":
    data = json.loads((HERE / "moves.json").read_text())
    M = data["moves"]
    by = defaultdict(list)
    for i, x in enumerate(M):
        g = group(x)
        x["group"], x["cluster"] = g, None
        if g and x["placed"]:
            by[g].append(i)
    out = []
    for g, ids in by.items():
        if len(ids) < 3:
            continue
        end = lambda x: x["after"] if g == "wall" else x["to"]
        P = np.array([[M[i]["from"][0], M[i]["from"][2], end(M[i])[0], end(M[i])[2]] for i in ids])
        c = fcluster(linkage(P, "average"), APART, "distance")
        for k in np.unique(c):
            mine = [ids[j] for j in np.flatnonzero(c == k)]
            if len(mine) < 4:
                continue
            q = np.median(P[c == k], 0)
            y0 = float(np.median([M[i]["from"][1] for i in mine]))
            y1 = float(np.median([end(M[i])[1] for i in mine]))
            who = Counter(M[i]["who"] for i in mine)
            aims = Counter(M[i]["for"] for i in mine)
            out.append({"group": g, "n": len(mine), "waves": len({M[i]["name"] for i in mine}), "who": who.most_common(), "for": aims.most_common(), "boss": Counter(M[i]["boss"] for i in mine if M[i]["boss"]).most_common(3),
                        "from": [round(float(q[0]), 1), round(y0, 1), round(float(q[1]), 1)], "to": [round(float(q[2]), 1), round(y1, 1), round(float(q[3]), 1)], "home": round(float(np.hypot(q[2] - BASKET[0], q[3] - BASKET[1])), 1), "ids": mine})
    out.sort(key=lambda x: (-x["waves"], -x["n"]))
    for n, x in enumerate(out):
        for i in x["ids"]:
            M[i]["cluster"] = n
    (HERE / "clusters.json").write_text(json.dumps(out))
    (HERE / "moves.json").write_text(json.dumps(data))
    k = 24
    im = ground_map(k)
    im.save(HERE / "ground.png")
    d = ImageDraw.Draw(im)
    font = ImageFont.truetype("/usr/share/fonts/TTF/DejaVuSans-Bold.ttf", 20)
    at = lambda x, z: ((x - BOX[0]) * k, (z - BOX[1]) * k)
    colour = {"wall": (200, 40, 40), "leap": (30, 90, 200), "roll": (130, 40, 170), "bank": (0, 0, 0), "throw": (220, 140, 0)}
    x, y = at(*BASKET)
    d.rectangle((x - 14, y - 14, x + 14, y + 14), fill=(244, 114, 48))
    for v in range(-50, 6, 10):
        d.text((at(v, BOX[1])[0], 2), str(v), fill=(60, 60, 60), font=font)
    for v in range(-20, 22, 10):
        d.text((2, at(BOX[0], v)[1]), str(v), fill=(60, 60, 60), font=font)
    for n, c in enumerate(out[:45]):
        a, b = at(c["from"][0], c["from"][2]), at(c["to"][0], c["to"][2])
        col = colour[c["group"]]
        d.line([a, b], fill=col, width=2 + min(c["n"] // 4, 8))
        d.ellipse((b[0] - 6, b[1] - 6, b[0] + 6, b[1] + 6), fill=col)
        d.text((a[0] + 4, a[1] - 10), str(n), fill=col, font=font)
    im.save(HERE / "map.png")
    print({g: len(v) for g, v in by.items()}, len(out), "groups")
    for n, c in enumerate(out[:45]):
        print(n, c["group"], c["n"], "in", c["waves"], "waves", c["from"], ">", c["to"], "home", c["home"], c["who"], c["for"], c["boss"])
