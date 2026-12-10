"""For the frames with hero misses, measure where the fan actually starts vs the grid's x=428.

Tells whether a miss is geometry (the fan slid out of the slot windows) or reading (the card is there but
the glyph was misread, typically because the leftmost card sits under the player avatar overlay).
"""
import json
import os
import re

import numpy as np
from PIL import Image

BASE = r"C:\Users\jacka\Documents\Strata\Workspace\poker"
RAW = os.path.join(BASE, "dataset", "raw")
log = open(os.path.join(BASE, "runs", "miss_report.log"), encoding="utf-16").read().splitlines()

frames = [m.group(1) for ln in log for m in [re.match(r"^(\S+\.jpg)\s+missed=(\S+)", ln.strip())] if m]
frames = sorted(set(frames))
print(f"{len(frames)} frames with a missed card\n")

for f in frames:
    p = os.path.join(RAW, f)
    if not os.path.exists(p):
        print(f"{f:24} frame not in dataset/raw")
        continue
    a = np.asarray(Image.open(p).convert("RGB")).astype(np.int16)
    y0, y1 = 983, 1107
    wp = float(np.percentile(a[y0:y1, 360:720].min(axis=2), 95))
    paper = ((a.max(axis=2) - a.min(axis=2)) <= 45) & (a.min(axis=2) > 0.55 * max(wp, 150))
    col = paper[y0:y1, 300:740].sum(0) > (y1 - y0) * 0.30
    run = [300 + i for i in range(len(col)) if col[i]]
    left = run[0] if run else None
    right = run[-1] if run else None
    print(f"{f:24} hero paper x={left}..{right}   fan left offset vs grid 428: "
          f"{(left - 428) if left else 'no paper'}")
