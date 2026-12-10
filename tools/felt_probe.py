"""Measure the table-felt colour and the darkest frame border, so table registration can
be derived from data instead of guessed. Run: py -3 tools/felt_probe.py"""
import cv2
import numpy as np
import sys
sys.path.insert(0, "tools")
import stack_ocr as so

for name in ("p1_showdown.jpg", "p2_preflop.jpg", "p3_flop.jpg"):
    img = so.load(name)
    h, w = img.shape[:2]
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    # sample a horizontal band across the middle of the table, away from seats/cards/text
    band = hsv[int(h * 0.42):int(h * 0.50), int(w * 0.30):int(w * 0.70)]
    p = band.reshape(-1, 3)
    print(f"\n{name} {w}x{h}")
    for i, ch in enumerate("HSV"):
        q = np.percentile(p[:, i], [5, 25, 50, 75, 95])
        print(f"  felt {ch}: p5={q[0]:.0f} p25={q[1]:.0f} p50={q[2]:.0f} p75={q[3]:.0f} p95={q[4]:.0f}")
    # the area outside the table (background) at the very corners
    corner = hsv[0:25, 0:25]
    print("  corner HSV median:", [int(v) for v in np.median(corner.reshape(-1, 3), axis=0)])
    bgr = img
    print("  felt BGR median:", [int(v) for v in np.median(
        bgr[int(h*0.42):int(h*0.50), int(w*0.30):int(w*0.70)].reshape(-1, 3), axis=0)])
