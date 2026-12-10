"""Read every numeric grid in config/grids.json and report what each decodes.

This is the test for 'does each grid read what it is supposed to read'. pot_ocr was
fitted on the white 'Pot: ...' line, so the same binarization is tried two ways on every
grid: the plain grey pass, and a high-value mask that should also catch the yellow stack
numerals. A grid that decodes correctly in at least one mode is usable; one that decodes
in neither is either mis-positioned or needs its own glyph bank.

Run:  py -3 tools/grids_read.py img1.jpg [img2.jpg ...]
"""
import json
import os
import sys

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import pot_ocr  # noqa: E402

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CW, CH = 744, 1130

# Grids whose text is an amount we want to decode.
NUMERIC = ("stack", "pot", "bet", "blinds")


def grey_mask(bgr):
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)


def value_mask(bgr):
    """Keep bright pixels only: works for white AND yellow numerals on dark felt."""
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    return hsv[:, :, 2]


def main():
    with open(os.path.join(BASE, "config", "grids.json"), encoding="utf-8") as fh:
        grids = {k: v for k, v in json.load(fh).items() if not k.startswith("_")}
    bank = pot_ocr.load_bank()

    for src in sys.argv[1:]:
        p = src if os.path.isabs(src) else os.path.join(BASE, src)
        im = cv2.imread(p)
        if im is None:
            print(f"skip (unreadable): {p}")
            continue
        h, w = im.shape[:2]
        im = cv2.resize(im, (CW, CH), interpolation=cv2.INTER_AREA)
        print(f"\n=== {os.path.basename(p)} ({w}x{h} -> {CW}x{CH}) ===")
        for name, g in grids.items():
            if not any(k in name for k in NUMERIC):
                continue
            x0, y0, x1, y1 = g["x0"], g["y0"], g["x1"], g["y1"]
            line = f"  {name:22s}"
            for mode, fn in (("grey", grey_mask), ("bright", value_mask)):
                crop = im[y0:y1, x0:x1]
                m = fn(crop)
                # value_glyphs expects BGR; feed the mask as a 3-channel stand-in so the
                # same segmentation runs unchanged on either binarization.
                mb = cv2.merge([m, m, m])
                r = pot_ocr.read_pot(mb, {"y": [0, m.shape[0]]}, bank)
                if r is None:
                    line += f" {mode}: -"
                else:
                    line += f" {mode}: {r['text']!r}({r['conf']:.2f})"
            print(line)


if __name__ == "__main__":
    main()
