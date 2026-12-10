"""Montage the pot VALUE region across frames so the amounts can be read by eye.

Crops only the value part of the pot line (right of the 'Pot:' label) for a
sampled set of raw frames, scales it up, labels each strip with its frame name,
and tiles the strips into one sheet per N frames. Scratch tool: the reading is
the ground truth for the pot digit templates.
"""
import glob
import json
import os
import sys

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
SLOTS = json.load(open(os.path.join(ROOT, "config", "slots.json")))
P = SLOTS["pot"]
Y0, Y1 = int(P["y"][0]), int(P["y"][1])
X0, X1 = 322, 560          # whole 'Pot: <value>' line, label included
OUT = os.path.join(ROOT, "runs", "pot_glyphs")
os.makedirs(OUT, exist_ok=True)

step = int(sys.argv[1]) if len(sys.argv) > 1 else 8
frames = sorted(glob.glob(os.path.join(ROOT, "dataset", "raw", "vid_t*.jpg")))[::step]
SCALE, PAD = 4, 18
GUTTER = 150               # right margin wide enough to hold the frame name
strips = []
for f in frames:
    im = cv2.imread(f)
    crop = im[Y0 - 2:Y1 + 2, X0:X1]
    big = cv2.resize(crop, None, fx=SCALE, fy=SCALE, interpolation=cv2.INTER_NEAREST)
    strip = np.full((big.shape[0] + PAD, big.shape[1] + GUTTER), 30, np.uint8)
    g = cv2.cvtColor(big, cv2.COLOR_BGR2GRAY)
    strip[PAD:PAD + big.shape[0], :big.shape[1]] = g
    name = os.path.basename(f).replace(".jpg", "")
    cv2.putText(strip, name, (big.shape[1] + 6, PAD + 26), cv2.FONT_HERSHEY_SIMPLEX, 0.55, 255, 1)
    strips.append(strip)

per = 20
for s in range(0, len(strips), per):
    block = strips[s:s + per]
    w = max(st.shape[1] for st in block)
    block = [np.pad(st, ((0, 0), (0, w - st.shape[1])), constant_values=30) for st in block]
    sheet = np.vstack(block)
    out = os.path.join(OUT, "values_%02d.png" % (s // per))
    cv2.imwrite(out, sheet)
    print("wrote", out, sheet.shape, "frames", len(block))
