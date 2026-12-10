"""Harvest pot-line glyphs from every raw frame and cluster them into shapes.

Crops the pot text line (config/slots.json "pot"), masks bright neutral text on
the green felt, splits it into components, normalises each to a fixed cell, and
greedy-clusters by pixel distance. Writes a contact sheet of the cluster
centroids so the shapes can be labelled by eye once, and a pickle of
(frame, x, cluster) for the classifier to be fitted against. Scratch tool.
"""
import glob
import json
import os
import pickle
import sys

import cv2
import numpy as np
from scipy import ndimage

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
SLOTS = json.load(open(os.path.join(ROOT, "config", "slots.json")))
P = SLOTS["pot"]
Y0, Y1 = int(P["y"][0]), int(P["y"][1])
X0, X1 = int(P["x"][0][0]), int(P["x"][0][1])
OUT = os.path.join(ROOT, "runs", "pot_glyphs")
os.makedirs(OUT, exist_ok=True)

CELL_W, CELL_H = 14, 20


def norm(mask):
    ys, xs = np.where(mask)
    sub = mask[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
    im = (sub * 255).astype(np.uint8)
    im = cv2.resize(im, (CELL_W, CELL_H), interpolation=cv2.INTER_AREA)
    return (im > 110).astype(np.uint8)


def comps(bgr):
    """Digit-shaped bright components in the pot line, left to right."""
    band = bgr[Y0:Y1, X0:X1]
    if not band.size:
        return []
    m = (band.min(axis=2) > 150) & (band.max(axis=2).astype(int) - band.min(axis=2) < 60)
    lab, n = ndimage.label(m)
    out = []
    for i in range(1, n + 1):
        c = (lab == i)
        ys, xs = np.where(c)
        if len(ys) == 0:
            continue
        h, w = ys.max() - ys.min() + 1, xs.max() - xs.min() + 1
        if h < 6 or w < 2 or c.sum() < 12:
            continue
        out.append((int(xs.min()), int(xs.max()), h, w, norm(c)))
    out.sort(key=lambda r: r[0])
    return out


frames = sorted(glob.glob(os.path.join(ROOT, "dataset", "raw", "vid_t*.jpg")))
print("frames", len(frames))
records = []          # (frame, x0, x1, h, w)
shapes = []           # aligned normalised masks
for f in frames:
    im = cv2.imread(f)
    for (x0, x1, h, w, g) in comps(im):
        records.append((os.path.basename(f), x0 + X0, x1 + X0, h, w))
        shapes.append(g)

shapes = np.array(shapes)
print("glyphs", shapes.shape)

# greedy clustering: threshold on the fraction of disagreeing pixels
TH = float(sys.argv[1]) if len(sys.argv) > 1 else 0.18
cents = []            # [centroid mask]
assign = np.full(len(shapes), -1, dtype=int)
for i, g in enumerate(shapes):
    best, bestd = -1, 1.0
    for j, c in enumerate(cents):
        d = np.mean(c != g)
        if d < bestd:
            best, bestd = j, d
    if best >= 0 and bestd <= TH:
        assign[i] = best
        members = shapes[assign == best]
        cents[best] = (members.mean(axis=0) > 127).astype(np.uint8)
    else:
        assign[i] = len(cents)
        cents.append(g.copy())
print("clusters", len(cents), "sizes", sorted(np.bincount(assign), reverse=True))

# contact sheet: centroid enlarged, with its index
tile = 40
cols = min(12, max(1, len(cents)))
rows = (len(cents) + cols - 1) // cols
sheet = np.full((rows * (tile + 16), cols * (tile + 8)), 40, np.uint8)
for j, c in enumerate(cents):
    r, k = divmod(j, cols)
    y, x = r * (tile + 16) + 4, k * (tile + 8) + 4
    big = cv2.resize(c * 255, (tile, tile), interpolation=cv2.INTER_NEAREST)
    sheet[y:y + tile, x:x + tile] = big
    cv2.putText(sheet, str(j), (x, y + tile + 12), cv2.FONT_HERSHEY_SIMPLEX, 0.5, 255, 1)
cv2.imwrite(os.path.join(OUT, "centroids.png"), sheet)

# also dump every glyph of the 200 most common clusters as raw crops for eyeball check
with open(os.path.join(OUT, "glyphs.pkl"), "wb") as fh:
    pickle.dump({"records": records, "assign": assign.tolist(),
                 "centroids": np.array(cents), "cell": (CELL_W, CELL_H)}, fh)
print("wrote", os.path.join(OUT, "centroids.png"))
