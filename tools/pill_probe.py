"""Report the HSV colour inside each profit-badge grid, per photo, so the pill colour can
be set from measurement. Run: py -3 tools/pill_probe.py"""
import os
import sys

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import calibrate

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RUNS = os.path.join(BASE, "runs", "grid_audit")
PILLS = ["showdown_profit", "showdown_profit_mr", "showdown_profit_ml",
         "showdown_profit_hero"]
grids = calibrate.load_grids()
for nm in ["p1_showdown.jpg", "p2_preflop.jpg", "p3_flop.jpg"]:
    canon, reg = calibrate.normalise(cv2.imread(os.path.join(RUNS, nm)))
    print(nm)
    for k in PILLS:
        g = grids[k]
        roi = canon[int(g["y0"]):int(g["y1"]), int(g["x0"]):int(g["x1"])]
        hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
        px = hsv.reshape(-1, 3)
        # dominant colours, ignoring near-black
        lit = px[px[:, 2] > 90]
        if lit.shape[0] == 0:
            print(f"  {k:24s} nothing bright")
            continue
        h, cnt = np.unique(lit[:, 0] // 6 * 6, return_counts=True)
        top = sorted(zip(cnt, h), reverse=True)[:3]
        med = np.median(lit, axis=0).astype(int).tolist()
        print(f"  {k:24s} n={lit.shape[0]:5d} medHSV={med} "
              f"topH={[(int(v), int(c)) for c, v in top]}")
