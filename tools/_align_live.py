"""Live alignment diagnostic: measure where each grid box actually lands on the ink.

For one fresh live frame (full desktop -> register -> normalise to the extended canvas),
for every grid in config/grids.json, compute the centroid of the light/yellow ink inside
the box and compare it to the box centre. A large offset means the box is sitting on
something other than the intended text (a nickname, a label, a neighbouring seat), which
is exactly what 'the grids are not aligned properly' means.

Run: py -3 tools/_align_live.py
"""
import json
import os
import sys

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.stdout.reconfigure(encoding="utf-8", errors="replace")
import calibrate as cal
import live_loop as ll

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def ink_centroid(canon, box):
    x0, y0, x1, y1 = box
    roi = canon[y0:y1, x0:x1]
    hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
    h, s, v = cv2.split(hsv)
    yellow = ((h >= 14) & (h <= 45) & (s >= 60) & (v >= 100))
    light = ((s < 90) & (v >= 175))
    m = (yellow | light).astype(np.uint8)
    n, lab, stats, _ = cv2.connectedComponentsWithStats(m, 8)
    if n <= 1:
        return None
    best = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    x, y, w, hh = stats[best][:4]
    return (x0 + x + w / 2.0, y0 + y + hh / 2.0, int(stats[best, cv2.CC_STAT_AREA]))


def main():
    SW, SH = 0, 0
    import ctypes
    u = ctypes.windll.user32
    u.GetSystemMetrics.restype = ctypes.c_int
    SW, SH = u.GetSystemMetrics(0), u.GetSystemMetrics(1)
    full = ll.grab_region(0, 0, SW, SH)
    reg = cal.register(full)
    if not reg.get("ok"):
        print(f"registration failed: {reg.get('why')}")
        return
    canon, _ = cal.normalise(full, reg, h=cal.CANON_EXT_H)
    print(f"frame registered at scale {reg['scale']:.4f} dx {reg['dx']:.0f} "
          f"dy {reg['dy']:.0f} iou {reg.get('iou')}")
    grids = {k: v for k, v in json.load(open(os.path.join(ROOT, "config", "grids.json"),
                                             encoding="utf-8")).items() if not k.startswith("_")}
    print(f"\n{'grid':22s} {'box':>22s} {'ink centroid':>22s} {'offset':>10s} {'ink px':>8s}")
    worst = 0.0
    for k, g in sorted(grids.items()):
        box = (g["x0"], g["y0"], g["x1"], g["y1"])
        # A placeholder box (0,0,0,0) is an empty ROI and cvtColor rejects it; skip it.
        if box[0] >= box[2] or box[1] >= box[3]:
            print(f"  {k:22s} {tuple(box)} -> placeholder box, skipped")
            continue
        cx, cy = (box[0] + box[2]) / 2.0, (box[1] + box[3]) / 2.0
        c = ink_centroid(canon, box)
        if c is None:
            print(f"  {k:22s} {box} -> no ink in box")
            continue
        ix, iy, area = c
        off = (abs(ix - cx), abs(iy - cy))
        worst = max(worst, max(off))
        print(f"  {k:22s} {tuple(box)} -> ({ix:.0f},{iy:.0f}) "
              f"offset ({off[0]:+.0f},{off[1]:+.0f}) {area} px")
    print(f"\nworst offset {worst:.0f} px")


if __name__ == "__main__":
    main()