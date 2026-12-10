"""One-off: measure the real hero-fan geometry in dataset/raw frames.

The photo the user annotated shows 5 hero slots, each ~80 px wide and ~185 px tall, at pitch ~80
(i.e. pitch == card width, cards edge-to-edge). The committed hero grid is pitch 32 with card_w 75.
Measure what the frames actually contain: card left edges inside the hero band, per frame.
"""
import glob
import os
from collections import Counter

import numpy as np
from PIL import Image

RAW = r"C:\Users\jacka\Documents\Strata\Workspace\poker\dataset\raw"
names = sorted(glob.glob(os.path.join(RAW, "vid_t*.jpg")))
print(f"{len(names)} frames")

Y0, Y1 = 975, 1112
pitch_hist = Counter()
width_hist = Counter()
nleft_hist = Counter()
edges_hist = Counter()
rows = []
for n in names:
    a = np.asarray(Image.open(n).convert("RGB")).astype(np.int16)
    r, g, b = a[..., 0], a[..., 1], a[..., 2]
    paper = (r > 185) & (g > 185) & (b > 185)
    dark = (r < 120) & (g < 120) & (b < 120)
    band_p = paper[Y0:Y1, :]
    band_d = dark[Y0:Y1, :]
    colp = band_p.sum(0)
    cold = band_d.sum(0)
    H = Y1 - Y0
    # a card's own paper column: mostly white over the band; card borders: mostly dark
    is_paper = colp > H * 0.35
    is_edge = cold > H * 0.45
    lefts = [x for x in range(len(is_edge)) if is_edge[x] and x > 20 and x < 720
             and is_paper[x + 3] and not is_paper[x - 3]]
    # collapse adjacent columns
    ded = []
    for x in lefts:
        if ded and x - ded[-1][-1] <= 4:
            ded[-1].append(x)
        else:
            ded.append([x])
    lefts = [int(np.mean(d)) for d in ded]
    nleft_hist[len(lefts)] += 1
    for x in lefts:
        edges_hist[(x // 5) * 5] += 1
    for a_, b_ in zip(lefts, lefts[1:]):
        pitch_hist[(b_ - a_) // 5 * 5] += 1
    # paper run widths inside the fan
    runs, s = [], None
    for x in range(len(is_paper)):
        if is_paper[x] and s is None:
            s = x
        elif not is_paper[x] and s is not None:
            if x - s > 20:
                runs.append((s, x - 1, x - s))
            s = None
    for rn in runs:
        width_hist[rn[2] // 5 * 5] += 1
    if len(rows) < 8:
        rows.append((os.path.basename(n), lefts, runs))

print("\n#card-left-edges found per frame:", dict(sorted(nleft_hist.items())))
print("\npitch histogram (px bucketed by 5):")
for k, v in pitch_hist.most_common(14):
    print(f"   {k:4d}  {v}")
print("\npaper run width histogram:")
for k, v in width_hist.most_common(14):
    print(f"   {k:4d}  {v}")
print("\nmost common left-edge x positions:")
for k, v in edges_hist.most_common(16):
    print(f"   x={k:4d}  {v}")
print("\nsample frames:")
for nm, lf, rn in rows:
    print(f"   {nm}: lefts={lf} runs={rn}")
