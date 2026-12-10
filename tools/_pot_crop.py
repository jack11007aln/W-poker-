"""Crop the pot text band from sample frames so it can be read by eye.

Reads the pot slot from config/slots.json and writes an upscaled crop per
frame into runs/pot_crops/. Scratch tool.
"""
import glob
import json
import os

import cv2

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
SLOTS = json.load(open(os.path.join(ROOT, "config", "slots.json")))
P = SLOTS["pot"]
Y0, Y1 = int(P["y"][0]), int(P["y"][1])
X0, X1 = int(P["x"][0][0]), int(P["x"][0][1])
OUT = os.path.join(ROOT, "runs", "pot_crops")
os.makedirs(OUT, exist_ok=True)

times = [int(a) for a in __import__("sys").argv[1:]] or [601, 1201, 1801, 2401, 3001, 3601]
for t in times:
    src = os.path.join(ROOT, "dataset", "raw", "vid_t%05d.jpg" % t)
    if not os.path.exists(src):
        print("missing", src)
        continue
    im = cv2.imread(src)
    band = im[Y0:Y1, X0:X1]
    big = cv2.resize(band, None, fx=3, fy=3, interpolation=cv2.INTER_NEAREST)
    cv2.imwrite(os.path.join(OUT, "pot_t%05d.jpg" % t), big)
    print("wrote pot_t%05d.jpg" % t, band.shape)
