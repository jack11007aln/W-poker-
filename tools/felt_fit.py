"""Replace bbox-derived registration with a shape fit, and measure whether it works.

table_bbox() takes the bounding box of the largest green component. felt_shape_probe
showed that box is unstable: across three shots of one table the widths are 573/581/591
while the heights are 808/854/882, and the blob fill is only 0.58-0.72 because the felt
is a rounded shape with seats, banners and cards drawn on top of it. A single occluded
row at the bottom moves the bbox by tens of pixels, which is the 2.5-4.7% scale error.

A shape fit does not care about one bad edge: it maximises IoU between the canonical
felt mask (measured from the reference photo, where the grids were calibrated) and the
capture's felt mask, over scale, dx, dy. IoU is also the number to report - if the best
achievable overlap is 0.95 the model is right, if it is 0.70 then the app is not drawing
a uniformly scaled table and no affine can reach the accuracy target.

Run: py -3 tools/felt_fit.py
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


def canon_mask():
    """The felt mask the grids were calibrated against, cropped to the anchor box."""
    fa = [int(v) for v in cal.anchor()["felt"]]
    img = cv2.resize(cv2.imread(os.path.join(ROOT, "runs", "grid_audit", "p2_preflop.jpg")),
                     (cal.CANON_W, cal.CANON_H))
    m = cal.felt_mask(img, 0)[fa[1]:fa[3], fa[0]:fa[2]]
    return m, fa


def coarse_iou(sm, tm, s, dx, dy):
    """Overlap of the canonical template placed at (dx,dy) with scale s in the shot mask."""
    th, tw = int(tm.shape[0] * s), int(tm.shape[1] * s)
    if th < 20 or tw < 20 or tw > sm.shape[1] or th > sm.shape[0]:
        return 0.0
    t = cv2.resize(tm, (tw, th), interpolation=cv2.INTER_NEAREST)
    x0, y0 = int(round(dx)), int(round(dy))
    # clip the template to what is inside the frame; a template hanging off the edge
    # would otherwise lose area on both sides and hide a bad fit
    sx0, sy0 = max(0, x0), max(0, y0)
    sx1, sy1 = min(sm.shape[1], x0 + tw), min(sm.shape[0], y0 + th)
    if sx1 <= sx0 or sy1 <= sy0:
        return 0.0
    win = sm[sy0:sy1, sx0:sx1]
    tt = t[sy0 - y0:sy1 - y0, sx0 - x0:sx1 - x0]
    inter = int(np.logical_and(win, tt).sum())
    union = int(np.logical_or(win, tt).sum())
    return inter / float(union) if union else 0.0


def mask01_255(bgr, level):
    """0/255 mask. Interpolating a 0/1 mask and then thresholding at 127 yields an all-zero
    image, which is what made matchTemplate answer (0,0) for every capture."""
    return ((cal.felt_mask(bgr, level) > 0).astype(np.uint8)) * 255


def fit(sm, tm, s_lo, s_hi):
    """Coarse scale scan via matchTemplate, then local refine of all three parameters."""
    step = 2
    small = cv2.resize(sm, (sm.shape[1] // step, sm.shape[0] // step),
                       interpolation=cv2.INTER_AREA)
    small = (small > 127).astype(np.uint8) * 255
    best = (0.0, None)
    for s in np.arange(s_lo, s_hi + 1e-9, 0.02):
        # the coarse scan runs on a half-size image, so the template must be halved too;
        # resizing it at full scale made every candidate "too big" and the scan came back
        # empty
        ss = s / step
        tw, th = int(tm.shape[1] * ss), int(tm.shape[0] * ss)
        if th >= small.shape[0] or tw >= small.shape[1]:
            continue
        t = cv2.resize(tm, (tw, th), interpolation=cv2.INTER_NEAREST)
        t = (t > 127).astype(np.uint8) * 255
        res = cv2.matchTemplate(small, t, cv2.TM_CCORR)
        _, mx, _, loc = cv2.minMaxLoc(res)
        iou = coarse_iou(sm, tm, s, loc[0] * step, loc[1] * step)
        if iou > best[0]:
            best = (iou, (s, loc[0] * step, loc[1] * step))
    iou, p = best
    if p is None:
        return 0.0, None
    s, dx, dy = p
    # refine: shrink the window each round, like a ternary search on three axes
    for sstep, pos in ((0.02, 12), (0.005, 6), (0.001, 3), (0.0002, 2)):
        cand = [(iou, s, dx, dy)]
        for ds in (-sstep, 0.0, sstep):
            for ex in (-pos, 0, pos):
                for ey in (-pos, 0, pos):
                    v = coarse_iou(sm, tm, s + ds, dx + ex, dy + ey)
                    if v > cand[0][0]:
                        cand.append((v, s + ds, dx + ex, dy + ey))
        cand.sort(key=lambda t: -t[0])
        iou, s, dx, dy = cand[0]
    return iou, (s, dx, dy)


def main():
    tm, fa = canon_mask()
    bb0 = cal.anchor()
    print(f"template {tm.shape[1]}x{tm.shape[0]} from anchor {fa}")
    for f in sorted(glob.glob(os.path.join(ROOT, "dataset", "full", "*.png"))):
        name = os.path.splitext(os.path.basename(f))[0]
        img = cv2.imread(f, cv2.IMREAD_COLOR)
        bb = cal.table_bbox(img)
        x0, y0, x1, y1, lvl = bb
        s_guess = (y1 - y0) / float(fa[3] - fa[1])
        print(f"\n{name} {img.shape[1]}x{img.shape[0]}  bbox {x0},{y0},{x1},{y1} "
              f"scale_guess {s_guess:.4f}")
        for lvl in (0, 1):
            sm = mask01_255(img, lvl)
            iou, p = fit(sm, tm, s_guess - 0.06, s_guess + 0.06)
            if p is None:
                print(f"  level {lvl}: no fit")
                continue
            s, dx, dy = p
            print(f"  level {lvl}: best IoU {iou:.4f}  scale {s:.4f} "
                  f"(bbox {s_guess:.4f}, err {100*abs(s/s_guess-1):.2f}%)  "
                  f"dx {dx:.0f} dy {dy:.0f}  "
                  f"bbox dx/dy {x0 - fa[0]*s_guess:.0f},{y0 - fa[1]*s_guess:.0f}")
        # sanity: fit a reference photo against itself; IoU ~1 proves the method, not luck
    print("\nmethod check: canonical photo fit against itself")
    img = cv2.resize(cv2.imread(os.path.join(ROOT, "runs", "grid_audit", "p3_flop.jpg")),
                     (cal.CANON_W, cal.CANON_H))
    sm = mask01_255(img, 0)
    iou, p = fit(sm, tm, 0.94, 1.06)
    print(f"  p2 vs p3 (same table, different hand): IoU {iou:.4f} at {p}")


if __name__ == "__main__":
    main()
