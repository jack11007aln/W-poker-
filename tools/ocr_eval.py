"""Measure a real OCR engine against the 15 labelled stack numerals.

The in-house matcher is at 0/15 with glyph margins under 0.12 (tools/stack_eval.py), so
the question is not how to tune it but whether a trained engine reads these glyphs at
all, and what preprocessing they need. Yellow numerals are ~17x27 px, which is below what
any detector expects, so each crop is upscaled before recognition.

Run: py -3 tools/ocr_eval.py
"""
import os
import sys

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import stack_ocr as so
from rapidocr_onnxruntime import RapidOCR

engine = RapidOCR()
G = so.grids()


def ocr(img, scales=(1, 3, 4), inv=(False, True)):
    """Best reading over scale/colour variants, judged on the digits being readable."""
    best = None
    for s in scales:
        im = img if s == 1 else cv2.resize(img, None, fx=s, fy=s,
                                           interpolation=cv2.INTER_CUBIC)
        for use_inv in inv:
            x = im
            if use_inv:                      # yellow on dark -> dark on light
                x = cv2.cvtColor(255 - x, cv2.COLOR_BGR2GRAY)
            res, _ = engine(x)
            if not res:
                continue
            txt = "".join(r[1] for r in res)
            conf = float(np.mean([float(r[2]) for r in res]))
            if best is None or conf > best[1]:
                best = (txt, conf, s, use_inv)
    return best


n = hit = 0
for name, per in so.LABELS.items():
    img = so.load(name)
    print(f"\n{name}")
    for grid, want in per.items():
        b = G[grid]
        box = (b["x0"], b["y0"], b["x1"], b["y1"])
        pl, pt, pr, pb = so.PAD
        crop = img[max(0, box[1] - pt):box[3] + pb, max(0, box[0] - pl):box[2] + pr]
        got = ocr(crop)
        n += 1
        txt = got[0] if got else ""
        clean = txt.replace(",", "").replace(" ", "")
        ok = clean == want
        hit += ok
        tag = f"{got[1]:.2f} s={got[2]} inv={got[3]}" if got else "no read"
        print(f"  {'OK ' if ok else 'BAD'} {grid:15s} want {want:9s} got {txt!r:16s} {tag}")

print(f"\nexact match {hit}/{n} = {100*hit/n:.1f}%")
