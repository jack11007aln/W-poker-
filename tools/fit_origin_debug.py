"""Scale is right, the offset is not: why does the fit return dy 284 when 180 is asked?

The self-test places the canonical photo at canvas offset (ox,oy) and register() should
then return d = (ox,oy) exactly, because capture = canonical*s + d and the whole canonical
image was shifted by (ox,oy). It returns ~(160,284) for an asked (180,180): the scale is
right to 0.4% but dy is 104 px off, and every grid lands off the table (err 99 = no ink).

Candidate causes, separated here by measuring IoU at the known-correct placement:
  1. the template is cropped to the anchor box, whose own edges came from the median of
     three photos, so the template content may not start at the crop's (0,0)
  2. the template is clipped at its bottom (p2's felt reaches y=1094, the anchor box ends
     at 1088), making the IoU optimum shift
  3. closing changes the template content box relative to the capture's

Run: py -3 tools/fit_origin_debug.py
"""
import os
import sys

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.stdout.reconfigure(encoding="utf-8", errors="replace")
import calibrate as cal

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
fa = [int(v) for v in cal.anchor()["felt"]]
base = cv2.resize(cv2.imread(os.path.join(ROOT, "runs", "grid_audit", "p2_preflop.jpg")),
                  (cal.CANON_W, cal.CANON_H))

tm_raw = cal.felt_template()
print(f"anchor felt {fa}")
print(f"template   {tm_raw.shape[1]}x{tm_raw.shape[0]}  closed felt {(tm_raw>0).mean():.3f}")
ys, xs = np.nonzero(tm_raw)
print(f"  content box inside the crop: x {xs.min()}..{xs.max()}  y {ys.min()}..{ys.max()}"
      f"   (a crop of {fa[2]-fa[0]}x{fa[3]-fa[1]}: clipping at the bottom means ymax is"
      f" the last row)")

# raw (unclosed) version of the same crop, for comparison
raw = cal.felt_mask(base, 0)[fa[1]:fa[3], fa[0]:fa[2]]
ys, xs = np.nonzero(raw)
print(f"  raw content box: x {xs.min()}..{xs.max()}  y {ys.min()}..{ys.max()}")

s, ox, oy = 1.0, 180, 180
w, h = int(cal.CANON_W * s), int(cal.CANON_H * s)
canvas = np.zeros((oy + h + 90, ox + w + 90, 3), np.uint8)
canvas[:] = (40, 212, 95)
canvas[oy:oy + h, ox:ox + w] = cv2.resize(base, (w, h))
sm = cal._mask255(canvas, 0)
ys, xs = np.nonzero(sm)
print(f"\ncanvas {canvas.shape[1]}x{canvas.shape[0]}  closed mask content x {xs.min()}..{xs.max()}"
      f" y {ys.min()}..{ys.max()}")
print(f"  expected content origin {ox+fa[0]},{oy+fa[1]} (felt box moved by {ox},{oy})")
print(f"  measured kernel for this mask: {cal._close_kernel_for(cal.felt_mask(canvas,0)):.1f}")

print("\nIoU at placements around the truth:")
for (t_dx, t_dy) in ((ox, oy), (ox - 20, oy + 104), (ox - 20, oy), (ox, oy + 104)):
    print(f"  s=1.00 dx={t_dx:4d} dy={t_dy:4d}  IoU {cal._iou(sm, tm_raw, s, t_dx, t_dy):.4f}")
r = cal.register(canvas)
print(f"\nregister(): { {k: (round(float(v),4) if isinstance(v,(int,float,np.floating)) else v) for k,v in r.items() if k in ('ok','scale','dx','dy','iou','bbox_scale','bbox_err_pct','note')} }")
print(f"asked d = ({ox},{oy})  -> error dx {r['dx']-ox:+.1f} dy {r['dy']-oy:+.1f}")
