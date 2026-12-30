"""ground FOLDER X Z W H WATER OUT.png: a stage from above as the pages of climbs.py show it: floors by height, water, grates
hatched, faces over a jump dark. FOLDER holds the stage's <stage>.grid, made of the game's collision outside of this
repository; X Z W H is the view in the game's units (STAGES[...]["view"]), WATER the tide's line. For a page of a new stage."""

import struct
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

PX = 8
"""Pixels a cell of the grid."""


def draw(grid: Path, view: tuple, water: float) -> Image.Image:
    raw = grid.read_bytes()
    nx, nz, layers = struct.unpack_from("<3I", raw, 4)
    ox, oz, cell = struct.unpack_from("<3f", raw, 16)
    top = np.frombuffer(raw, "<f4", nx * nz * layers, 40).reshape(nz, nx, layers)[..., 0]
    grate = np.frombuffer(raw, "u1", nx * nz, len(raw) - nx * nz).reshape(nz, nx) > 0
    x, z, w, h = view
    row, col, rows, cols = round((z - oz) / cell), round((x - ox) / cell), round(h / cell), round(w / cell)
    pad = 80
    cut = np.s_[row + pad : row + pad + rows, col + pad : col + pad + cols]
    top, grate = np.pad(top, pad, constant_values=np.nan)[cut], np.pad(grate, pad)[cut]
    t = np.where(top > water + 0.2, top, np.nan)
    f = np.clip((t - 7.5) / (15.5 - 7.5), 0, 1)[..., None]
    low, high = np.array([245, 236, 215.0]), np.array([176, 139, 100.0])
    rgb = np.where(np.isfinite(t)[..., None], low + (high - low) * f, np.array([161, 189, 206.0]))
    image = Image.fromarray(np.nan_to_num(rgb).astype(np.uint8)).resize((cols * PX, rows * PX), Image.NEAREST)
    d = ImageDraw.Draw(image)
    for r, c in zip(*np.where(grate & np.isfinite(t))):
        X, Y = c * PX, r * PX
        d.line((X, Y, X + PX, Y + PX), fill=(120, 104, 88))
        d.line((X + PX, Y, X, Y + PX), fill=(120, 104, 88))
    solid = np.nan_to_num(t, nan=water)
    for axis in (0, 1):
        for r, c in zip(*np.where(np.abs(np.diff(solid, axis=axis)) >= 1.0)):
            a = ((c + 1) * PX, r * PX) if axis else (c * PX, (r + 1) * PX)
            d.line((*a, (c + 1) * PX, (r + 1) * PX), fill=(110, 84, 60), width=2)
    return image.quantize(64)


if __name__ == "__main__":
    folder, *numbers, out = sys.argv[1:]
    x, z, w, h, water = map(float, numbers)
    draw(next(Path(folder).glob("*.grid")), (x, z, w, h), water).save(out, optimize=True)
