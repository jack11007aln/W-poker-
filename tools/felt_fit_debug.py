"""Grid-scan the IoU surface for the case where the answer is known in advance.

felt_fit.py reported IoU 0.53 at scale 1.085 for p2-vs-p3, but those are the same table
at the same size: the true answer is scale 1.000, dx 0, dy 0, IoU ~0.9. So the coarse
matchTemplate stage or the IoU function is wrong, and a random search cannot tell which.
A plain dense grid, printed as the surface around the known optimum, separates the two.

Run: py -3 tools/felt_fit_debug.py
"""
import os
import sys

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.stdout.reconfigure(encoding="utf-8", errors="replace")
import calibrate as cal
import felt_fit as ff

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
tm, fa = ff.canon_mask()
img = cv2.resize(cv2.imread(os.path.join(ROOT, "runs", "grid_audit", "p3_flop.jpg")),
                 (cal.CANON_W, cal.CANON_H))
sm = (cal.felt_mask(img, 0) > 0).astype(np.uint8)

print("known-answer points:")
for s, dx, dy in ((1.0, fa[0], fa[1]), (1.0, fa[0], fa[1] - 10), (0.98, fa[0], fa[1]),
                  (1.02, fa[0], fa[1]), (1.085, 8, 23)):
    print(f"  s={s:.3f} dx={dx:5d} dy={dy:5d}  IoU {ff.coarse_iou(sm, tm, s, dx, dy):.4f}")

print("\ndense scan s 0.96-1.04, dx 29-109 step 4, dy 153-233 step 4:")
best = (0.0,)
rows = []
for s in np.arange(0.96, 1.041, 0.02):
    line = []
    for dy in range(fa[1] - 40, fa[1] + 41, 8):
        row = []
        for dx in range(fa[0] - 40, fa[0] + 41, 8):
            v = ff.coarse_iou(sm, tm, float(s), dx, dy)
            row.append(v)
            if v > best[0]:
                best = (v, s, dx, dy)
        rows.append((s, dy, row))
    print(f"  s={s:.2f} " + " | ".join(
        f"dy{dy} " + " ".join(f"{v:.2f}" for v in r) for (s2, dy, r) in rows if s2 == s))
print(f"  best {best}")

print("\nmatchTemplate stage only (what felt_fit starts from), half-size image:")
small = cv2.resize(sm, (sm.shape[1] // 2, sm.shape[0] // 2), interpolation=cv2.INTER_AREA)
small = (small > 127).astype(np.uint8)
for s in (0.96, 0.98, 1.00, 1.02, 1.04):
    ss = s / 2.0
    tw, th = int(tm.shape[1] * ss), int(tm.shape[0] * ss)
    t = (cv2.resize(tm, (tw, th), interpolation=cv2.INTER_NEAREST) > 127).astype(np.uint8)
    if th >= small.shape[0] or tw >= small.shape[1]:
        print(f"  s={s}: template {tw}x{th} vs image {small.shape[1]}x{small.shape[0]} TOO BIG")
        continue
    for meth, nm in ((cv2.TM_CCORR, "CCORR"), (cv2.TM_CCOEFF_NORMED, "CCOEFF_NORMED"),
                     (cv2.TM_SQDIFF_NORMED, "SQDIFF_NORMED")):
        res = cv2.matchTemplate(small, t, meth)
        mn, mx, mnloc, mxloc = cv2.minMaxLoc(res)
        loc = mxloc if meth != cv2.TM_SQDIFF_NORMED else mnloc
        got = mn if meth == cv2.TM_SQDIFF_NORMED else mx
        full = ff.coarse_iou(sm, tm, s, loc[0] * 2, loc[1] * 2)
        print(f"  s={s:.2f} {nm:15s} score {got:.4f} loc {loc[0]*2},{loc[1]*2} "
              f"-> full IoU {full:.4f}  (want {fa[0]},{fa[1]})")
