"""Where the index glyph actually sits inside the hero band, and where the corner crop lands for each band.

The point: the band's bottom edge is not where the reading happens. rcnn.corner_of() cuts the crop at
y0+0.05*bh .. y0+0.45*bh, so trimming the bottom of the band moves the crop's bottom UP and shrinks it.
"""
import numpy as np
from PIL import Image

import os
import sys

BASE = r"C:\Users\jacka\Documents\Strata\Workspace\poker"
sys.path.insert(0, os.path.join(BASE, "tools"))
from rcnn import corner_of  # noqa: E402

y0 = 983
for b1 in (1107, 1094, 1075, 1060, 1040):
    cx0, cy0, cx1, cy1 = corner_of(428, 75, y0, b1)
    print(f"band {y0}-{b1}  ->  crop y {cy0:.0f}..{cy1:.0f}  ({cy1 - cy0:.0f} px tall)")

# ink rows of the leftmost hero index across the audited frames: rank glyph top .. suit glyph bottom
import json  # noqa: E402

truth = {k: v for k, v in json.load(open(os.path.join(BASE, "config", "audit_truth.json"), encoding="utf-8")).items()
         if not k.startswith("_") and not v.get("skip")}
tops, bots = [], []
for f in sorted(truth)[:40]:
    a = np.asarray(Image.open(os.path.join(BASE, "dataset", "raw", f)).convert("RGB")).astype(np.int16)
    patch = a[986:1104, 432:462]                          # x 432..462 = index column of slot 1, inside the card
    r, g, bl = patch[:, :, 0], patch[:, :, 1], patch[:, :, 2]
    ink = (patch.max(axis=2) < 165) | ((r > 140) & (g < 110) & (bl < 110))   # non-white, or red ink
    rows = np.flatnonzero(ink.sum(axis=1) > 3)
    if len(rows):
        tops.append(986 + rows[0])
        bots.append(986 + rows[-1])
tops.sort()
bots.sort()
print(f"\nindex glyph over 40 frames: top row mode {tops[len(tops)//2]} "
      f"(range {tops[0]}..{tops[-1]}), bottom row mode {bots[len(bots)//2]} (range {bots[0]}..{bots[-1]})")
