"""Look at the felt each capture produced, side by side at the same size.

felt_shape_probe showed widths 573-591 px against heights 808-882 px across three shots
of one table. A UI that scales uniformly cannot change shape, so either the table really
is a different shape per window size, or the mask's extent is being cut by UI drawn on
top of it. Resizing every detected blob to the anchor's 619x895 and drawing the anchor
outline over it answers that by eye: if the green edge falls inside/outside the outline
in a consistent place, the missing part is identified.

Run: py -3 tools/felt_crop.py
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


def main():
    os.makedirs(OUT, exist_ok=True)
    fa = [int(v) for v in cal.anchor()["felt"]]
    aw, ah = fa[2] - fa[0], fa[3] - fa[1]
    tiles = []
    for src, name in (
        (os.path.join(ROOT, "runs", "grid_audit", "p2_preflop.jpg"), "CANON_p2"),
        *( (f, os.path.splitext(os.path.basename(f))[0][-6:])
           for f in sorted(glob.glob(os.path.join(ROOT, "dataset", "full", "*.png"))) )
    ):
        img = cv2.imread(src, cv2.IMREAD_COLOR)
        bb = cal.table_bbox(img)
        if bb is None:
            print(f"{name}: no felt")
            continue
        x0, y0, x1, y1 = bb[:4]
        crop = cv2.resize(img[y0:y1, x0:x1], (aw, ah))
        t = crop.copy()
        cv2.rectangle(t, (0, 0), (aw - 1, ah - 1), (0, 0, 255), 2)
        m = cal.felt_mask(crop, 0)
        t[m > 0] = (0.55 * t[m > 0] + 0.45 * np.array([0, 255, 0])).astype(np.uint8)
        cv2.putText(t, name, (6, 24), 0, 0.7, (255, 255, 255), 2)
        tiles.append(t)
        print(f"{name}: blob {x1-x0}x{y1-y0} resized to {aw}x{ah}")
    if not tiles:
        return
    gap = 12
    W = sum(t.shape[1] for t in tiles) + gap * (len(tiles) - 1)
    sheet = np.zeros((tiles[0].shape[0] + 4, W, 3), np.uint8)
    sheet[:] = (20, 20, 20)
    x = 0
    for t in tiles:
        sheet[2:2 + t.shape[0], x:x + t.shape[1]] = t
        x += t.shape[1] + gap
    out = os.path.join(OUT, "felt_compare.png")
    cv2.imwrite(out, sheet)
    print(f"saved {out} {sheet.shape[1]}x{sheet.shape[0]}")


if __name__ == "__main__":
    main()
