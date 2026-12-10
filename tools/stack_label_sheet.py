"""Crop every stack grid from the registered full-size frames so the readings can be
checked against the actual digits, and the frames get labels.

Why: the seat readings from full_probe ('555', '2,440', '525', '51M') look like fragments
but "looks wrong" is not a measurement, and the 99.99% target is only meaningful against
labels. The hero row is already label-verified this way (091351 reads 929,878 in the crop,
and the reader returned 929,878). This prints one sheet per frame: each stack box with its
OCR text under it, next to the digits, so a wrong number is visible rather than argued.

Run: py -3 tools/stack_label_sheet.py
"""
import glob
import os
import sys

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.stdout.reconfigure(encoding="utf-8", errors="replace")
import calibrate as cal
import stack_read as sr

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "runs", "full_audit")
KEYS = ("seat_tl_stack", "seat_tr_stack", "seat_ml_stack", "seat_mr_stack", "hero_stack")
PAD = 10
ZOOM = 3


def main():
    G = cal.load_grids()
    for f in sorted(glob.glob(os.path.join(ROOT, "dataset", "full", "*.png"))):
        name = os.path.splitext(os.path.basename(f))[0]
        img = cv2.imread(f, cv2.IMREAD_COLOR)
        reg = cal.register(img)
        if not reg.get("ok"):
            print(f"{name}: {reg.get('why')}")
            continue
        canon, reg = cal.normalise(img, reg, h=cal.CANON_EXT_H)
        tiles, notes = [], []
        for k in KEYS:
            g = G[k]
            box = (g["x0"], g["y0"], g["x1"], g["y1"])
            r = sr.read(canon, box)
            x0, y0, x1, y1 = box
            crop = canon[max(0, y0 - PAD):y1 + PAD, max(0, x0 - PAD):x1 + PAD]
            crop = cv2.resize(crop, None, fx=ZOOM, fy=ZOOM,
                              interpolation=cv2.INTER_CUBIC)
            h = max(crop.shape[0], 40)
            tile = np.zeros((h + 22, max(crop.shape[1], 120), 3), np.uint8)
            tile[:] = (25, 25, 25)
            tile[2:2 + crop.shape[0], :crop.shape[1]] = crop
            txt = (f"{k} got={r.get('text')} conf={(r.get('conf') or 0):.2f}"
                   if r.get("ok") else f"{k} {r.get('why')}")
            cv2.putText(tile, txt[:60], (2, h + 15), 0, 0.42, (0, 255, 255), 1)
            tiles.append(tile)
            notes.append(f"  {k:14s} {txt}")
        w = sum(t.shape[1] for t in tiles) + 8 * (len(tiles) - 1)
        sheet = np.zeros((max(t.shape[0] for t in tiles) + 6, w, 3), np.uint8)
        sheet[:] = (60, 60, 60)
        x = 0
        for t in tiles:
            sheet[3:3 + t.shape[0], x:x + t.shape[1]] = t
            x += t.shape[1] + 8
        out = os.path.join(OUT, f"stacklabels_{name}.png")
        cv2.imwrite(out, sheet)
        print(f"\n{name}  {out}")
        print("\n".join(notes))


if __name__ == "__main__":
    main()
