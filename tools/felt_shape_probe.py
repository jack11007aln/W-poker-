"""Why does the felt box give a different aspect ratio on every capture?

The table is the same physical object, so its felt aspect must be constant. Measured:
anchor 0.692, desktop shots 0.731 / 0.680 / 0.650. A constant object cannot do that, so
the bounding box of the biggest green component is locking onto different edges per
frame - which is exactly the 2.5-4.7% scale error the residual reported.

This probe does not fix anything, it identifies the unstable edge:
  1. connected-component stats (area, box, fill = pixels/box) for the top blobs
  2. row and column profiles of the chosen blob: how many blob pixels each row/column
     holds, as a fraction of that blob's max. A thin bleed (a green button touching the
     table, a banner slicing the top) shows up as a column/row with a tiny fraction;
     a real felt edge holds a high fraction right up to the boundary.
If a bbox edge sits on a low-fraction row/column, a profile-threshold edge is the fix.

Run: py -3 tools/felt_shape_probe.py
"""
import glob
import os
import sys

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.stdout.reconfigure(encoding="utf-8", errors="replace")
import calibrate as cal

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def biggest(m):
    n, labels, stats, _ = cv2.connectedComponentsWithStats(m, 8)
    best, ba = None, 0
    for i in range(1, n):
        x, y, bw, bh, area = stats[i][:5]
        if area > ba:
            best, ba = i, area
    return best, labels, stats


def report(name, m, min_frac=0.02):
    i, labels, stats = biggest(m)
    if i is None:
        print(f"{name}: no green at all")
        return
    print(f"\n{name}  frame {m.shape[1]}x{m.shape[0]}  green px {int((m > 0).sum())}")
    order = np.argsort(-stats[1:, cv2.CC_STAT_AREA]) + 1
    print("  top blobs: area  box(w x h)  aspect  fill(area/box)")
    for j in order[:5]:
        x, y, bw, bh, area = stats[j][:5]
        if area < 0.001 * m.shape[0] * m.shape[1]:
            continue
        print(f"    {area:8d}  {bw:4d}x{bh:<4d} {(bw/float(bh)):6.3f}  {area/float(bw*bh):5.3f}"
              f"   at {x},{y}")
    x, y, bw, bh, area = stats[i][:5]
    sub = (labels[y:y + bh, x:x + bw] == i)
    rows = sub.sum(axis=1)
    cols = sub.sum(axis=0)
    for label, prof, span in (("row", rows, bh), ("col", cols, bw)):
        mx = prof.max()
        # where does the profile first/last exceed 25% / 50% / 75% of its own max?
        edges = {}
        for th in (0.25, 0.50, 0.75):
            idx = np.nonzero(prof >= th * mx)[0]
            if len(idx):
                edges[th] = (int(idx[0]), int(idx[-1]))
        print(f"  {label} profile: max {mx}  bbox span {span}")
        for th, (a, b) in edges.items():
            print(f"     >= {int(th*100):2d}% of max: {a:4d} .. {b:4d}"
                  f"  (span {b-a+1:4d}, bbox-outer gap {a} low / {span-1-b} high)")


def main():
    fa = [int(v) for v in cal.anchor()["felt"]]
    print(f"anchor felt {fa} aspect {(fa[2]-fa[0])/float(fa[3]-fa[1]):.3f}")
    for name in ("p1_showdown.jpg", "p2_preflop.jpg", "p3_flop.jpg"):
        p = os.path.join(ROOT, "runs", "grid_audit", name)
        if os.path.isfile(p):
            img = cv2.resize(cv2.imread(p), (cal.CANON_W, cal.CANON_H))
            report(f"CANON {name}", cal.felt_mask(img, 0))
    for f in sorted(glob.glob(os.path.join(ROOT, "dataset", "full", "*.png"))):
        img = cv2.imread(f, cv2.IMREAD_COLOR)
        report("SHOT " + os.path.basename(f), cal.felt_mask(img, 0))


if __name__ == "__main__":
    main()
