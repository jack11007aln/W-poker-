"""Wide crop around each stack grid, on the registered canonical frame.

Why this exists: stack_label_sheet.py crops exactly the grid box, which is the right thing
for checking a reading, but it cannot answer "where is the stack line actually at?" when
the box is in the wrong place - the digits simply are not in the crop. This crops a fixed
margin around each grid, so the true position, the true extent of the number, and whether
a stack line exists at all are all visible in one image.

Run: py -3 tools/seat_wide_crop.py [name-filter]     e.g. 091351
"""
import glob
import os
import sys

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.stdout.reconfigure(encoding="utf-8", errors="replace")
import calibrate as cal
import stack_ocr as so

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "runs", "full_audit")
KEYS = ("seat_tl_stack", "seat_tr_stack", "seat_ml_stack", "seat_mr_stack", "hero_stack")
MARGIN = 70
ZOOM = 3


def main():
    filt = sys.argv[1] if len(sys.argv) > 1 else ""
    G = cal.load_grids()
    for f in sorted(glob.glob(os.path.join(ROOT, "dataset", "full", "*.png"))):
        name = os.path.splitext(os.path.basename(f))[0]
        if filt and filt not in name:
            continue
        img = cv2.imread(f, cv2.IMREAD_COLOR)
        reg = cal.register(img)
        if not reg.get("ok"):
            print(f"{name}: {reg.get('why')}")
            continue
        canon, _ = cal.normalise(img, reg, h=cal.CANON_EXT_H)
        hsv = cv2.cvtColor(canon, cv2.COLOR_BGR2HSV)
        yel = cv2.inRange(hsv, so.YEL[0], so.YEL[1])
        tiles = []
        for k in KEYS:
            g = G[k]
            x0 = max(0, g["x0"] - MARGIN)
            y0 = max(0, g["y0"] - MARGIN)
            x1 = min(canon.shape[1], g["x1"] + MARGIN)
            y1 = min(canon.shape[0], g["y1"] + MARGIN)
            crop = canon[y0:y1, x0:x1].copy()
            m = yel[y0:y1, x0:x1]
            crop[m > 0] = (0, 255, 255)             # show what the yellow mask grabs
            crop = cv2.resize(crop, None, fx=ZOOM, fy=ZOOM, interpolation=cv2.INTER_CUBIC)
            # the grid box itself, drawn on top: the gap between box and digits is the bug
            cv2.rectangle(crop, ((g["x0"] - x0) * ZOOM, (g["y0"] - y0) * ZOOM),
                          ((g["x1"] - x0) * ZOOM, (g["y1"] - y0) * ZOOM), (0, 0, 255), 1)
            tile = np.zeros((crop.shape[0] + 20, crop.shape[1], 3), np.uint8)
            tile[:] = (25, 25, 25)
            tile[2:2 + crop.shape[0], :] = crop
            cv2.putText(tile, f"{k} ink={int((m > 0).sum())} box={g['x0']},{g['y0']}"
                              f",{g['x1']},{g['y1']}", (2, crop.shape[0] + 14), 0, 0.45,
                        (0, 255, 255), 1)
            tiles.append(tile)
        cols = 2
        rows = (len(tiles) + cols - 1) // cols
        W = max(t.shape[1] for t in tiles) * cols + 8
        H = sum(max(t.shape[0] for t in tiles[r * cols:(r + 1) * cols])
                for r in range(rows)) + 8 * rows
        sheet = np.zeros((H, W, 3), np.uint8)
        sheet[:] = (70, 70, 70)
        y = 0
        for r in range(rows):
            row = tiles[r * cols:(r + 1) * cols]
            rh = max(t.shape[0] for t in row)
            x = 0
            for t in row:
                sheet[y:y + t.shape[0], x:x + t.shape[1]] = t
                x += max(t.shape[1] for t in tiles) + 8
            y += rh + 8
        out = os.path.join(OUT, f"wide_{name}.png")
        cv2.imwrite(out, sheet)
        print(f"{name}: saved {out} {sheet.shape[1]}x{sheet.shape[0]}")


if __name__ == "__main__":
    main()
