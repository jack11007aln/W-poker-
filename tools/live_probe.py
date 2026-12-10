"""Grab the current screen rectangle and report what the felt detector sees, so the
registration threshold can be judged against the live window instead of the photos.
Run: py -3 tools/live_probe.py"""
import json
import os
import sys

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import calibrate
import live_loop

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
win = json.load(open(os.path.join(BASE, "config", "window.json"), encoding="utf-8"))
crop = live_loop.grab_region(win["x"], win["y"], win["w"], win["h"])
out = os.path.join(BASE, "runs", "live", "grab_now.png")
cv2.imwrite(out, crop)
print(f"grab {crop.shape[1]}x{crop.shape[0]} at x={win['x']} y={win['y']} -> {out}")

hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
m = calibrate.felt_mask(crop)
print(f"felt pixels kept by mask: {int((m > 0).sum())} of {m.size} "
      f"({100 * (m > 0).mean():.2f}%)")
print("table bbox:", calibrate.table_bbox(crop))

# what colour is the middle of the frame actually? if the game is not there, this shows it
h, w = crop.shape[:2]
for label, (yy, xx) in [("centre", (0.45, 0.5)), ("upper-mid", (0.30, 0.5)),
                        ("lower-mid", (0.62, 0.5)), ("top-left", (0.05, 0.05))]:
    patch = hsv[int(h * yy) - 10:int(h * yy) + 10, int(w * xx) - 10:int(w * xx) + 10]
    med = np.median(patch.reshape(-1, 3), axis=0)
    print(f"  {label:10s} HSV median {med.astype(int).tolist()}")

# widest hue histogram over the whole frame, to see if the felt hue moved
hh = hsv[:, :, 0].reshape(-1)
vals, cnt = np.unique(hh // 8 * 8, return_counts=True)
top = sorted(zip(cnt, vals), reverse=True)[:6]
print("  dominant hue buckets:", [(int(v), int(c)) for c, v in top])
