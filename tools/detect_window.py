"""Detect the poker app window rectangle in the desktop recording and save it to config.

Usage: py -3 tools/detect_window.py [t_seconds]
Writes config/window.json  -> {"x","y","w","h"} in native video pixels,
plus preview/crop_tXXXXX.jpg for visual verification.
"""
import json
import os
import sys

import av
import cv2
import numpy as np

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
VIDEO = r"C:\Users\jacka\Videos\Radeon ReLive\unknown\unknown_2026.12.06-13.46.mp4"
T = float(sys.argv[1]) if len(sys.argv) > 1 else 250.0

c = av.open(VIDEO)
s = c.streams.video[0]
s.thread_type = "AUTO"
c.seek(int(T * s.time_base), stream=s)
frame = None
for packet in c.demux(s):
    for f in packet.decode():
        frame = f
        break
    if frame is not None:
        break
if frame is None:
    for f in c.decode(s):
        frame = f
        break
full = np.array(frame.to_image())
H, W = full.shape[:2]
gray = cv2.cvtColor(full, cv2.COLOR_RGB2GRAY)
blur = cv2.GaussianBlur(gray, (5, 5), 0)
edges = cv2.Canny(blur, 40, 120)
edges = cv2.dilate(edges, np.ones((3, 3), np.uint8), iterations=2)

best = None
cnts, _ = cv2.findContours(edges, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
for cnt in cnts:
    x, y, w, h = cv2.boundingRect(cnt)
    area = w * h
    if area < 0.10 * W * H:
        continue
    if w > 0.95 * W or h > 0.98 * H:
        continue  # ignore whole-frame artifacts
    # portrait-ish window, prefer largest
    if best is None or area > best[2] * best[3]:
        best = (x, y, w, h)

if best is None:
    print("no window-sized contour found; falling back to manual box")
    best = (448, 3, 755, 1192)

x, y, w, h = best
# tighten: expand slightly to catch the title bar, clamp to frame
x0 = max(0, x - 6)
y0 = max(0, y - 26)
x1 = min(W, x + w + 6)
y1 = min(H, y + h + 6)
box = {"x": int(x0), "y": int(y0), "w": int(x1 - x0), "h": int(y1 - y0), "video": VIDEO, "t_probe": T}
os.makedirs(os.path.join(BASE, "config"), exist_ok=True)
cfg = os.path.join(BASE, "config", "window.json")
with open(cfg, "w", encoding="utf-8") as fh:
    json.dump(box, fh, indent=2)
print("contour box:", best)
print("saved", cfg, box)

crop = full[box["y"]:box["y"] + box["h"], box["x"]:box["x"] + box["w"]]
cv2.imwrite(os.path.join(BASE, "preview", f"crop_t{int(T)}s.jpg"), cv2.cvtColor(crop, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 90])
annot = cv2.rectangle(full.copy(), (x0, y0), (x1, y1), (255, 0, 0), 4)
cv2.imwrite(os.path.join(BASE, "preview", f"window_t{int(T)}s.jpg"), cv2.cvtColor(annot, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 85])
c.close()
