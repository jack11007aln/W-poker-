"""Find the pot line by colour, fit its grid, and read it with the 'Pot:' prefix required.

Corrected diagnosis (the user's annotated capture at dataset/annot/, and
runs/full_audit/potbands.png): the pot line is WHITE text on felt - 'Pot: 176K' in 091244,
'Pot: 252K' in 091351 - while the bet-chip values ('8,000', '20,000', '126K') are YELLOW.
My earlier attempt assumed the opposite, which is why it found nothing. The pot grid box
(340,350,455,382) also sits two lines too high, on top of a seat's bet chip, so the old
reader transcribed the chip: '1176K' on one run and '.000' on the next for the same frame.

Two discriminators, both from measurement rather than a fixed row:
  1. colour: white glyphs (sat < 90, value > 175) on green felt;
  2. shape: the pot line is a short band (12-26 rows). The board cards are white too but
     produce 120+ row bands, which is what a previous version of this code mistook for the
     pot line (it reported bg_V 254, i.e. a card face).

Run: py -3 tools/pot_white_fit.py            (measure and print)
     py -3 tools/pot_white_fit.py --write    (also apply to config/grids.json)
"""
import glob
import json
import os
import sys

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.stdout.reconfigure(encoding="utf-8", errors="replace")
import calibrate as cal
import stack_read as sr

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
GRIDSF = os.path.join(ROOT, "config", "grids.json")
X0, X1, Y0, Y1 = 240, 560, 330, 460      # centre strip where the pot line can be
MIN_H, MAX_H = 10, 26                    # text rows; cards are far taller
MIN_INK, MIN_W = 250, 90                 # 'Pot: ' plus an amount


def white_bands(canon):
    """Short white-text bands in the centre strip, with the 'Pot:' crop beside each."""
    hsv = cv2.cvtColor(canon, cv2.COLOR_BGR2HSV)
    s, v = cv2.split(hsv)[1], cv2.split(hsv)[2]
    m = ((s < 90) & (v > 175)).astype(np.uint8)
    sub = m[Y0:Y1, X0:X1]
    rows = sub.sum(axis=1)
    out, y = [], 0
    while y < rows.size:
        if rows[y] < 8:
            y += 1
            continue
        y1 = y
        while y1 + 1 < rows.size and rows[y1 + 1] >= 8:
            y1 += 1
        h = y1 - y + 1
        seg = sub[y:y1 + 1]
        nz = np.nonzero(seg.sum(axis=0))[0]
        if MIN_H <= h <= MAX_H and len(nz):
            bx0, bx1 = X0 + int(nz[0]), X0 + int(nz[-1])
            ink = int((seg > 0).sum())
            if ink >= MIN_INK and bx1 - bx0 + 1 >= MIN_W:
                out.append({"y0": Y0 + y, "y1": Y0 + y1, "x0": bx0, "x1": bx1,
                            "ink": ink})
        y = y1 + 1
    return out


def main():
    write = "--write" in sys.argv
    eng = sr.engine()
    picks = []
    for f in sorted(glob.glob(os.path.join(ROOT, "dataset", "full", "*.png"))):
        name = os.path.splitext(os.path.basename(f))[0]
        img = cv2.imread(f, cv2.IMREAD_COLOR)
        reg = cal.register(img)
        if not reg.get("ok"):
            print(f"{name}: {reg.get('why')}")
            continue
        canon, _ = cal.normalise(img, reg, h=cal.CANON_EXT_H)
        print(f"\n{name}")
        for b in white_bands(canon):
            crop = canon[b["y0"] - 3:b["y1"] + 4, b["x0"] - 3:b["x1"] + 4]
            # Require the 'Pot:' prefix. Without it this band filter also matches the bet
            # chip row (091244 y 356-372 OCR'd as 'O','O'), and the union box then covers
            # both lines - which is the original bug in a new shape.
            boxes, txts = [], []
            for s in (2, 3, 4):
                im = cv2.resize(crop, None, fx=s, fy=s, interpolation=cv2.INTER_CUBIC)
                res, _ = eng(im)
                for r in (res or []):
                    txts.append((r[1], round(float(r[2]), 2)))
                    t = str(r[1]).strip().lower()
                    if "pot" in t:
                        # token box in crop pixels at scale s -> canonical pixels
                        pts = np.array(r[0], dtype=float) / s
                        boxes.append((pts[:, 0].min(), pts[:, 1].min(),
                                      pts[:, 0].max(), pts[:, 1].max()))
            print(f"  y {b['y0']}-{b['y1']}  x {b['x0']}-{b['x1']}  ink {b['ink']}  "
                  f"ocr {txts[:6]}  pot-token {'yes' if boxes else 'NO'}")
            if not boxes:
                continue
            bx = np.array(boxes)
            # the 'Pot:' label is the left anchor; the amount follows it on the same row,
            # so extend right by the observed label width rather than trusting ink extent
            lx0, ly0 = bx[:, 0].min(), bx[:, 1].min()
            lx1, ly1 = bx[:, 2].max(), bx[:, 3].max()
            amt_x1 = b["x1"] - (b["x0"] - 3)
            picks.append({"x0": b["x0"] - 3 + lx0 - 4, "y0": b["y0"] - 3 + ly0 - 3,
                          "x1": b["x0"] - 3 + amt_x1 + 4, "y1": b["y0"] - 3 + ly1 + 3,
                          "label": (lx1 - lx0)})
            print(f"     -> anchored box {picks[-1]['x0']:.0f},{picks[-1]['y0']:.0f},"
                  f"{picks[-1]['x1']:.0f},{picks[-1]['y1']:.0f}")
    if not picks:
        print("\nno band carried a 'Pot:' token - not applying anything")
        return
    x0 = min(b["x0"] for b in picks)
    y0 = min(b["y0"] for b in picks)
    x1 = max(b["x1"] for b in picks)
    y1 = max(b["y1"] for b in picks)
    print(f"\nmatched {len(picks)} 'Pot:' lines -> pot box {x0:.0f},{y0:.0f},{x1:.0f},{y1:.0f} "
          f"band_y [{y0 - 10:.0f}, {y1 + 14:.0f}]")
    if not write:
        print("dry run: re-run with --write to apply")
        return
    doc = json.load(open(GRIDSF, encoding="utf-8"))
    doc["pot"].update({"x0": int(x0), "y0": int(y0), "x1": int(x1), "y1": int(y1),
                       "_band_y": [int(y0 - 10), int(y1 + 14)]})
    doc["pot"]["_remeasured"] = (
        "2026-12-10 tools/pot_white_fit.py: the pot line is WHITE text on felt; bet-chip "
        "values are yellow. Bands filtered to 10-26 rows so the board cards (120+ rows) are "
        "excluded - an earlier version matched a card face. The old box (340,350,455,382) "
        "sat on a seat's bet chip, so the reader transcribed the chip ('.000', '1176K').")
    json.dump(doc, open(GRIDSF, "w", encoding="utf-8"), indent=1, ensure_ascii=False)
    print(f"wrote pot grid to {GRIDSF}")


if __name__ == "__main__":
    main()
