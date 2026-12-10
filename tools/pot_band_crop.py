"""Crop the pot band from every registered desktop frame, and show what the reader says.

The pot is the one field in this build whose desktop-frame reading has never been checked
against the pixels: full_probe reported '1176K' (conf 0.41) for 091244, nothing for 091326,
and '252K' for 091351. The pot grid (config/grids.json "pot", _band_y 345-415) was measured
on the 744x1130 reference photos, and nothing has confirmed it on a registered full-desktop
frame - which is exactly the pattern that made the stack grids wrong (+5..+10 px, and a box
that cut the trailing 'K' off its own number).

This prints the reader's answer next to a zoomed crop of the band, so the true amount is
visible and the fix targets the real offset instead of a guessed one.

Run: py -3 tools/pot_band_crop.py
"""
import glob
import os
import sys

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.stdout.reconfigure(encoding="utf-8", errors="replace")
import calibrate as cal
import pot_ocr as po

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "runs", "full_audit")
BAND = (250, 300, 540, 470)      # generous crop around the pot grid's band
ZOOM = 3


def main():
    G = cal.load_grids()
    pg = G["pot"]
    bank = po.load_bank()
    print(f"pot grid {pg['x0']},{pg['y0']},{pg['x1']},{pg['y1']}  band_y {pg['_band_y']}")
    tiles = []
    for f in sorted(glob.glob(os.path.join(ROOT, "dataset", "full", "*.png"))):
        name = os.path.splitext(os.path.basename(f))[0]
        img = cv2.imread(f, cv2.IMREAD_COLOR)
        reg = cal.register(img)
        if not reg.get("ok"):
            print(f"{name}: {reg.get('why')}")
            continue
        canon, _ = cal.normalise(img, reg, h=cal.CANON_EXT_H)
        got = po.read_pot(canon, {"y": pg["_band_y"]}, bank)
        x0, y0, x1, y1 = BAND
        crop = canon[y0:y1, x0:x1].copy()
        # draw the pot grid and its search band so the relationship is visible
        for k, col in ((("x0", "y0", "x1", "y1"), (0, 0, 255)),):
            gx0, gy0 = pg[k[0]] - x0, pg[k[1]] - y0
            gx1, gy1 = pg[k[2]] - x0, pg[k[3]] - y0
            cv2.rectangle(crop, (gx0, gy0), (gx1, gy1), col, 1)
        by0, by1 = pg["_band_y"]
        cv2.line(crop, (0, by0 - y0), (crop.shape[1], by0 - y0), (255, 0, 0), 1)
        cv2.line(crop, (0, by1 - y0), (crop.shape[1], by1 - y0), (255, 0, 0), 1)
        crop = cv2.resize(crop, None, fx=ZOOM, fy=ZOOM, interpolation=cv2.INTER_CUBIC)
        tile = np.zeros((crop.shape[0] + 24, crop.shape[1], 3), np.uint8)
        tile[:] = (25, 25, 25)
        tile[2:2 + crop.shape[0], :] = crop
        cv2.putText(tile, f"{name[-6:]} reader={got}", (2, crop.shape[0] + 17), 0, 0.5,
                    (0, 255, 255), 1)
        tiles.append(tile)
        print(f"  {name[-6:]}: reader -> {got}")
    if not tiles:
        return
    W = sum(t.shape[1] for t in tiles) + 8 * (len(tiles) - 1)
    sheet = np.zeros((max(t.shape[0] for t in tiles) + 6, W, 3), np.uint8)
    sheet[:] = (70, 70, 70)
    x = 0
    for t in tiles:
        sheet[3:3 + t.shape[0], x:x + t.shape[1]] = t
        x += t.shape[1] + 8
    out = os.path.join(OUT, "potbands.png")
    cv2.imwrite(out, sheet)
    print(f"saved {out} {sheet.shape[1]}x{sheet.shape[0]}")


if __name__ == "__main__":
    main()
