"""Draw the hero grid the config now specifies on a clip frame, next to where it used to sit.

Blue = per-card windows (fan left edge 428, pitch 32, last window the whole topmost card) between the
measured card rows 983..1094. Dashed red = the old band bottom at 1107, which hung 13 px below the cards.
No torch here, so it can run while the re-read job is going.
"""
import json
import os

import cv2
import numpy as np

BASE = r"C:\Users\jacka\Documents\Strata\Workspace\poker"
RAW = os.path.join(BASE, "dataset", "raw")
OUT = os.path.join(BASE, "runs", "grid_check.png")

sl = json.load(open(os.path.join(BASE, "config", "slots.json"), encoding="utf-8"))["hero"]
y0, y1 = int(sl["y"][0]), int(sl["y"][1])
img = cv2.imread(os.path.join(RAW, "vid_t00010.jpg"))
print("frame", img.shape, "hero band", y0, y1, "windows", sl["x"])

# per-card windows: each card's own visible strip, edge to edge, the way the boxes were drawn
starts = [x[0] for x in sl["x"]] + [631]
for i in range(len(starts) - 1):
    a, b = starts[i], starts[i + 1]
    cv2.rectangle(img, (a, y0), (b - 1, y1), (255, 120, 0), 1)
    cv2.putText(img, str(i + 1), (a + 4, y0 - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.35, (255, 120, 0), 1)
# the old band bottom, so the trim is visible
for x in range(428, 631, 6):
    cv2.line(img, (x, 1107), (min(x + 3, 631), 1107), (60, 60, 235), 1)
cv2.putText(img, "old band bottom y=1107", (428, 1120), cv2.FONT_HERSHEY_SIMPLEX, 0.35, (60, 60, 235), 1)
cv2.putText(img, f"card rows {y0}..{y1}", (428, y0 - 18), cv2.FONT_HERSHEY_SIMPLEX, 0.35, (255, 120, 0), 1)

crop = img[930:1130, 380:700]
crop = cv2.resize(crop, None, fx=2.0, fy=2.0, interpolation=cv2.INTER_NEAREST)
cv2.imwrite(OUT, crop)
print("wrote", OUT, crop.shape)
