"""Measure the poker app window rectangle from a decoded preview frame.

Usage: py -3 tools/detect_window_from_preview.py poker/preview/seq_t00455s_d0.012.jpg
Scales the box to native video resolution and writes config/window.json.
"""
import json
import os
import sys

import cv2
import numpy as np

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
NATIVE_W, NATIVE_H = 2560, 1440

src = sys.argv[1] if len(sys.argv) > 1 else os.path.join(BASE, "preview", "seq_t00455s_d0.012.jpg")
img = cv2.imread(src)
if img is None:
    sys.exit(f"cannot read {src}")
H, W = img.shape[:2]
scale = NATIVE_W / W
gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
edges = cv2.Canny(cv2.GaussianBlur(gray, (5, 5), 0), 40, 120)
edges = cv2.dilate(edges, np.ones((3, 3), np.uint8), iterations=2)
cnts, _ = cv2.findContours(edges, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)

best = None
for cnt in cnts:
    x, y, w, h = cv2.boundingRect(cnt)
    ar = h / max(1, w)
    area = w * h
    if area < 0.12 * W * H:
        continue
    if not (1.2 < ar < 2.2):  # the app window is portrait
        continue
    if w > 0.9 * W or h > 0.95 * H:
        continue
    if best is None or area > best[2] * best[3]:
        best = (x, y, w, h)

if best is None:
    print("no portrait window found; using manual box")
    best = (280, 2, 472, 745)

x, y, w, h = best
x0 = max(0, x - 2)
y0 = max(0, y - 4)
x1 = min(W, x + w + 2)
y1 = min(H, y + h + 2)
box = {
    "x": int(round(x0 * scale)),
    "y": int(round(y0 * scale)),
    "w": int(round((x1 - x0) * scale)),
    "h": int(round((y1 - y0) * scale)),
    "video": r"C:\Users\jacka\Videos\Radeon ReLive\unknown\unknown_2026.12.06-13.46.mp4",
    "measured_from": os.path.basename(src),
}
cfg = os.path.join(BASE, "config", "window.json")
with open(cfg, "w", encoding="utf-8") as fh:
    json.dump(box, fh, indent=2)
print("preview box:", best, "-> native:", box)
annot = cv2.rectangle(img.copy(), (x0, y0), (x1, y1), (0, 0, 255), 3)
cv2.imwrite(os.path.join(BASE, "preview", "window_measured.jpg"), annot, [cv2.IMWRITE_JPEG_QUALITY, 88])
