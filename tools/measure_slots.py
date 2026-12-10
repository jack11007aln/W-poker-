"""Find where card faces actually are in a crop, so slots.json can be fitted by measurement.

Slots were fitted on the 744x1130 dataset frames, where the hero row was clipped by the
bottom of the crop. Once the crop grows, that layout no longer matches. This tool finds
white card faces by colour and prints their boxes, which is then compared against
config/slots.json.

Run:  py -3 tools/measure_slots.py runs/live/crop_now.png [more.png ...]
"""
import json
import os
import sys

import cv2
import numpy as np

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def card_boxes(img):
    """White-ish rectangular blobs of roughly card proportions."""
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    mask = cv2.inRange(hsv, (0, 0, 190), (180, 60, 255))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    n, labels, stats, _ = cv2.connectedComponentsWithStats(mask, 8)
    out = []
    for i in range(1, n):
        x, y, w, h, area = stats[i]
        if area < 2500 or w < 30 or h < 55:
            continue
        if not (0.45 < w / h < 1.0):
            continue
        out.append((x, y, w, h, area))
    return sorted(out, key=lambda b: (b[1] // 60, b[0]))


def main():
    slots = json.load(open(os.path.join(BASE, "config", "slots.json"), encoding="utf-8"))
    for src in sys.argv[1:]:
        p = src if os.path.isabs(src) else os.path.join(BASE, src)
        img = cv2.imread(p)
        if img is None:
            print(f"skip: {p}")
            continue
        print(f"\n{os.path.basename(p)}  {img.shape[1]}x{img.shape[0]}")
        for x, y, w, h, area in card_boxes(img):
            print(f"  card  x={x:4d}-{x + w:4d}  y={y:4d}-{y + h:4d}  {w}x{h}")
        for name in ("board", "hero"):
            s = slots[name]
            xs = [f"[{a},{b}]" for a, b in s["x"]]
            print(f"  {name:5s} slot y={s['y'][0]}-{s['y'][1]} x={', '.join(xs)}")


if __name__ == "__main__":
    main()
