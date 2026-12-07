"""Bootstrap labels: find card-shaped white regions in cropped frames.

Writes dataset/labels/<name>.txt with class card_any so training can start before
fine rank/suit labelling is done. Run:  py -3 tools/auto_label.py [--limit N] [--draw]
"""
import argparse
import json
import os

import cv2
import numpy as np

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RAW = os.path.join(BASE, "dataset", "raw")
LAB = os.path.join(BASE, "dataset", "labels")
os.makedirs(LAB, exist_ok=True)
CLASSES = json.load(open(os.path.join(BASE, "config", "classes.json"), encoding="utf-8"))["classes"]
CARD_ANY = CLASSES.index("card_any")

ap = argparse.ArgumentParser()
ap.add_argument("--limit", type=int, default=0)
ap.add_argument("--draw", action="store_true", help="write preview overlays to dataset/autolabel_preview")
ap.add_argument("--overwrite", action="store_true", help="rewrite files that already have manual labels")
args = ap.parse_args()

PREV = os.path.join(BASE, "dataset", "autolabel_preview")
if args.draw:
    os.makedirs(PREV, exist_ok=True)

names = sorted(f for f in os.listdir(RAW) if f.endswith(".jpg"))
if args.limit:
    names = names[:: max(1, len(names) // args.limit)][: args.limit]

MIN_H, MAX_H = 55, 190              # card height in px in the 744x1130 crop
kept = 0
boxes_total = 0
for nm in names:
    lp = os.path.join(LAB, os.path.splitext(nm)[0] + ".txt")
    if os.path.exists(lp) and not args.overwrite:
        continue
    p = os.path.join(RAW, nm)
    img = cv2.imread(p)
    H, W = img.shape[:2]
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    # card faces are bright and low-saturation; card backs are dark/saturated
    mask = cv2.inRange(hsv, (0, 0, 100), (180, 255, 255))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    out = []
    for c in cnts:
        x, y, w, h = cv2.boundingRect(c)
        if not (MIN_H <= h <= MAX_H):
            continue
        if w < 40 or w * h < 3000:
            continue
        fill = cv2.contourArea(c) / (w * h)
        if fill < 0.70:                     # rounded rectangle = solid
            continue
        if y + h > H - 4 or y < 8:          # keep away from crop edges
            continue
        card_w = h / 1.6
        k = 1 if w < 1.35 * card_w else min(6, max(1, int(round(w / card_w))))
        if k == 1 and not (1.15 < h / w < 2.1):
            continue
        step = card_w if k == 1 else (w - card_w) / (k - 1)
        for i in range(k):
            cx0 = x + i * step
            cx, cy = (cx0 + card_w / 2) / W, (y + h / 2) / H
            out.append(f"{CARD_ANY} {cx:.6f} {cy:.6f} {card_w/W:.6f} {h/H:.6f}")
    if not out:
        continue
    with open(lp, "w", encoding="utf-8") as fh:
        fh.write("\n".join(out) + "\n")
    kept += 1
    boxes_total += len(out)
    if args.draw:
        ann = img.copy()
        for line in out:
            _, cx, cy, bw, bh = map(float, line.split())
            x0 = int((cx - bw / 2) * W); y0 = int((cy - bh / 2) * H)
            cv2.rectangle(ann, (x0, y0), (x0 + int(bw * W), y0 + int(bh * H)), (0, 255, 0), 2)
        cv2.imwrite(os.path.join(PREV, nm), ann, [cv2.IMWRITE_JPEG_QUALITY, 88])

print(f"scanned={len(names)} written={kept} boxes={boxes_total} -> {LAB}")
