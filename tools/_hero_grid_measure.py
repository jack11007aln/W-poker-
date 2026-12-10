"""Measure the hero fan exactly, over every frame: each card's own paper strip, the fan's left edge,
and the card top/bottom rows. Feeds config/slots.json hero windows (one window per card, no overlap).

Board is deliberately untouched by this script.
"""
import glob
import os
from collections import Counter

import numpy as np
from PIL import Image

RAW = r"C:\Users\jacka\Documents\Strata\Workspace\poker\dataset\raw"
names = sorted(glob.glob(os.path.join(RAW, "vid_t*.jpg")))

X0, X1 = 360, 720
Y0, Y1 = 940, 1128
left_hist = Counter()
run_hist = Counter()
tops, bottoms = Counter(), Counter()
pitches = Counter()
nofan = 0
per_frame = []
for n in names:
    a = np.asarray(Image.open(n).convert("RGB")).astype(np.int16)
    r, g, b = a[..., 0], a[..., 1], a[..., 2]
    wp = float(np.percentile(a[Y0:Y1, X0:X1].min(axis=2), 95))
    paper = ((a.max(axis=2) - a.min(axis=2)) <= 45) & (a.min(axis=2) > 0.55 * max(wp, 150))
    band = paper[Y0:Y1, X0:X1]
    col = band.sum(0)
    hband = Y1 - Y0
    isp = col > hband * 0.30
    runs, s = [], None
    for i in range(len(isp) + 1):
        hit = i < len(isp) and isp[i]
        if hit and s is None:
            s = i
        elif not hit and s is not None:
            if i - s >= 12:
                runs.append((X0 + s, X0 + i - 1))
            s = None
    if not runs:
        nofan += 1
        continue
    left = runs[0][0]
    left_hist[(left // 4) * 4] += 1
    for (u, v) in runs:
        run_hist[(v - u + 1) // 4 * 4] += 1
    for a_, b_ in zip(runs, runs[1:]):
        pitches[(b_[0] - a_[0]) // 2 * 2] += 1
    # card top/bottom from the topmost (fully visible) card: the widest run
    wmax = max(runs, key=lambda t: t[1] - t[0])
    cx0, cx1 = wmax
    segc = paper[Y0:Y1, cx0 + 4:cx1 - 3]
    rows = np.where(segc.mean(axis=1) > 0.45)[0]
    if len(rows):
        tops[Y0 + rows[0]] += 1
        bottoms[Y0 + rows[-1]] += 1
    per_frame.append((os.path.basename(n), left, runs))

print(f"frames {len(names)}, no fan found in {nofan}")
print("\nfan left edge (bucketed by 4):")
for k, v in left_hist.most_common(10):
    print(f"   x={k:4d}  n={v}")
print("\nstrip width histogram (bucketed by 4):")
for k, v in run_hist.most_common(10):
    print(f"   w={k:3d}  n={v}")
print("\npitch between strip starts (bucketed by 2):")
for k, v in pitches.most_common(10):
    print(f"   p={k:3d}  n={v}")
print("\ncard top row:", tops.most_common(6))
print("card bottom row:", bottoms.most_common(6))
print("\nfirst 5 frames with a fan:")
for nm, lf, runs in per_frame[:5]:
    print(f"   {nm} left={lf} strips={runs}")
n5 = sum(1 for _, _, runs in per_frame if len(runs) >= 5)
print(f"\nframes whose fan shows >=5 separate strips: {n5}")
