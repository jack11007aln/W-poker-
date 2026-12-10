"""One-off: where is the hero card row really at, in dataset/raw frames?

The committed hero grid is x=428/460/492/524/556 pitch 32, y=983..1107. Measure instead, per frame,
where bright card paper actually sits: the row band with the most paper, and the x runs of paper in it.
"""
import glob
import os
from collections import Counter

import numpy as np
from PIL import Image

RAW = r"C:\Users\jacka\Documents\Strata\Workspace\poker\dataset\raw"
names = sorted(glob.glob(os.path.join(RAW, "vid_t*.jpg")))
print(f"{len(names)} frames")

row_hist = Counter()
xhist = Counter()
samples = []
for n in names:
    a = np.asarray(Image.open(n).convert("RGB")).astype(np.int16)
    h, w = a.shape[:2]
    r, g, b = a[..., 0], a[..., 1], a[..., 2]
    paper = (r > 190) & (g > 190) & (b > 190)
    rp = paper.sum(1)
    # candidate card rows: >120 paper px in the row, and not the very top (board) or bottom (banners)
    rows = [y for y in range(200, h - 40) if rp[y] > 120]
    if not rows:
        row_hist["none"] += 1
        continue
    # group rows into bands
    bands, s = [], rows[0]
    for y in rows[1:] + [10**9]:
        if y - s > 25:
            bands.append((s, y - 1))
            s = y
    for (y0, y1) in bands:
        if y1 - y0 < 40:
            continue
        band = paper[y0:y1 + 1]
        col = band.sum(0)
        xs = [x for x in range(w) if col[x] > (y1 - y0) * 0.4]
        if not xs:
            continue
        runs, ss = [], xs[0]
        for x in xs[1:] + [10**9]:
            if x - ss > 6:
                runs.append((ss, x - 1))
                ss = x
        big = [rn for rn in runs if rn[1] - rn[0] > 25]
        if not big:
            continue
        row_hist[(y0, y1)] += 1
        lefts = tuple(rn[0] for rn in big)
        xhist[lefts] += 1
        if len(samples) < 6:
            samples.append((os.path.basename(n), (y0, y1), big))

print("\ntop card-row bands (y0,y1):count")
for k, v in row_hist.most_common(8):
    print("  ", k, v)

print("\ntop paper-run left edges in those bands: count")
for k, v in xhist.most_common(10):
    print("  ", k, v)

print("\nfirst frames:")
for s in samples:
    print("  ", s[0], "band", s[1], "runs", s[2])
