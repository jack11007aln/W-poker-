"""Find the pot line by its own feature, not by a fixed row.

Measured problem (runs/full_audit/potbands.png): the "pot" grid (340,350,455,382) with band
_y 345-415 sits on top of a seat's BET CHIP pill - 091244's box covers '8,000', 091351's
covers '126K' - while the actual pot line sits lower and further down still: 'Pot: 176K' and
'Pot: 252K'. In 091326 the pot line is not inside the band at all. The reader therefore
alternates between the pot and whichever chip pill is in the band, which is why the same
frame gave '1176K' on one run and '.000' on the next.

The pot line has a feature no chip has: the literal prefix 'Pot:' in white text, on felt,
with no dark pill behind it. This locates white-text row bands in the centre column, prints
them, and crops each one, so the grid can be set from measurement and the chip pills can be
excluded by what they are rather than by luck of the row.

Run: py -3 tools/pot_line_probe.py
"""
import glob
import os
import sys

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.stdout.reconfigure(encoding="utf-8", errors="replace")
import calibrate as cal

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "runs", "full_audit")
X0, X1, Y0, Y1 = 250, 545, 300, 560      # centre column of the table


def white_text(canon):
    """White/near-white text pixels: high value, low saturation (pot line is white on felt)."""
    hsv = cv2.cvtColor(canon, cv2.COLOR_BGR2HSV)
    h, s, v = cv2.split(hsv)
    return ((s < 90) & (v > 175)).astype(np.uint8) * 255


def row_bands(m, min_px=18, min_rows=6):
    """Contiguous y bands holding white text, with their x extent."""
    sub = m[Y0:Y1, X0:X1]
    rows = sub.sum(axis=1) // 255
    bands, y = [], 0
    while y < rows.size:
        if rows[y] >= min_px:
            y1 = y
            while y1 + 1 < rows.size and rows[y1 + 1] >= min_px:
                y1 += 1
            if y1 - y + 1 >= min_rows:
                seg = sub[y:y1 + 1]
                cols = seg.sum(axis=0) // 255
                nz = np.nonzero(cols)[0]
                bands.append((Y0 + y, Y0 + y1, X0 + int(nz[0]), X0 + int(nz[-1]),
                              int((seg > 0).sum())))
            y = y1 + 1
        else:
            y += 1
    return bands


def main():
    tiles = []
    for f in sorted(glob.glob(os.path.join(ROOT, "dataset", "full", "*.png"))):
        name = os.path.splitext(os.path.basename(f))[0]
        img = cv2.imread(f, cv2.IMREAD_COLOR)
        reg = cal.register(img)
        if not reg.get("ok"):
            print(f"{name}: {reg.get('why')}")
            continue
        canon, _ = cal.normalise(img, reg, h=cal.CANON_EXT_H)
        m = white_text(canon)
        bands = row_bands(m)
        print(f"\n{name}")
        for (by0, by1, bx0, bx1, px) in bands:
            print(f"  band y {by0}-{by1} (h {by1-by0+1})  x {bx0}-{bx1} (w {bx1-bx0+1})  "
                  f"white px {px}")
        crop = canon[Y0:Y1, X0:X1].copy()
        crop[m[Y0:Y1, X0:X1] > 0] = (0, 255, 255)
        for (by0, by1, *_r) in bands:
            cv2.rectangle(crop, (0, by0 - Y0), (crop.shape[1], by1 - Y0), (0, 0, 255), 1)
        crop = cv2.resize(crop, None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC)
        tile = np.zeros((crop.shape[0] + 20, crop.shape[1], 3), np.uint8)
        tile[:] = (25, 25, 25)
        tile[2:2 + crop.shape[0], :] = crop
        cv2.putText(tile, f"{name[-6:]} white-text bands in x{X0}-{X1}", (2, crop.shape[0] + 14),
                    0, 0.5, (0, 255, 255), 1)
        tiles.append(tile)
    if tiles:
        W = sum(t.shape[1] for t in tiles) + 8 * (len(tiles) - 1)
        sheet = np.zeros((max(t.shape[0] for t in tiles) + 6, W, 3), np.uint8)
        sheet[:] = (70, 70, 70)
        x = 0
        for t in tiles:
            sheet[3:3 + t.shape[0], x:x + t.shape[1]] = t
            x += t.shape[1] + 8
        out = os.path.join(OUT, "potlines.png")
        cv2.imwrite(out, sheet)
        print(f"\nsaved {out} {sheet.shape[1]}x{sheet.shape[0]}")


if __name__ == "__main__":
    main()
