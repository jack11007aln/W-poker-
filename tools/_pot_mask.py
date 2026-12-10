"""Dump the pot-line text mask and its column segments for eyeball debugging.

Writes, per frame, the mask the pot OCR actually sees (upscaled) with a tick
mark under each detected segment start, so a wrong glyph count can be traced to a
specific x range. Scratch tool.
"""
import importlib.util
import os
import sys

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
spec = importlib.util.spec_from_file_location("pb", os.path.join(HERE, "_pot_bank.py"))
# _pot_bank runs main() on import, so read its source and exec only the helpers
src = open(os.path.join(HERE, "_pot_bank.py")).read().replace("\nmain()", "\n")
ns = {"__name__": "pb", "__file__": os.path.join(HERE, "_pot_bank.py")}
exec(compile(src, "_pot_bank.py", "exec"), ns)
value_glyphs = ns["value_glyphs"]

OUT = os.path.join(ROOT, "runs", "pot_glyphs")
X0, X1 = 322, 560
Y0, Y1 = ns["Y0"], ns["Y1"]

for f in sys.argv[1:]:
    p = os.path.join(ROOT, "dataset", "raw", f)
    band = cv2.imread(p)[Y0:Y1, X0:X1]
    m = (band.min(axis=2) > 120) & (band.max(axis=2).astype(int) - band.min(axis=2) < 70)
    m = cv2.dilate(m.astype(np.uint8), np.ones((2, 2), np.uint8)).astype(bool)
    m[:, :ns["LABEL_X1"] - X0 + 1] = False
    big = cv2.resize((m * 255).astype(np.uint8), None, fx=4, fy=4, interpolation=cv2.INTER_NEAREST)
    big = np.pad(big, ((0, 20), (0, 0)), constant_values=0)
    for x in range(m.shape[1]):
        if m[:, x].any() and not m[:, x - 1].any():
            cv2.line(big, (4 * x, big.shape[0] - 18), (4 * x, big.shape[0] - 4), 255, 1)
    cv2.imwrite(os.path.join(OUT, "mask_" + f.replace(".jpg", ".png")), big)
    print("wrote mask_" + f.replace(".jpg", ".png"), "segments", len(value_glyphs(cv2.imread(p))))
