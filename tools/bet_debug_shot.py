"""Zoomed crop of every bet grid on each registered frame, with the box drawn and the
OCR tokens the bet reader sees - so a truncated read ('8' for '8,000') can be seen as a
box that clips its own number rather than an OCR failure.

Run: py -3 tools/bet_debug_shot.py
"""
import glob
import os
import sys

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.stdout.reconfigure(encoding="utf-8", errors="replace")
import bet_line as bl
import calibrate as cal
import stack_ocr as so
import stack_read as sr

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "runs", "full_audit")
BETS = ["seat_tl_bet", "seat_ml_bet", "seat_mr_bet", "hero_bet"]
ZOOM = 4


def main():
    grids = cal.load_grids()
    eng = sr.engine()
    panels = []
    for f in sorted(glob.glob(os.path.join(ROOT, "dataset", "full", "*.png"))):
        name = os.path.splitext(os.path.basename(f))[0][-6:]
        reg = cal.register(cv2.imread(f, cv2.IMREAD_COLOR))
        if not reg.get("ok"):
            continue
        canon, _ = cal.normalise(cv2.imread(f, cv2.IMREAD_COLOR), reg, h=cal.CANON_EXT_H)
        cells, lines = [], [f"{name}"]
        for gname in BETS:
            g = grids[gname]
            box = (g["x0"], g["y0"], g["x1"], g["y1"])
            pad = 14
            x0, y0, x1, y1 = box[0] - pad, box[1] - pad, box[2] + pad, box[3] + pad
            crop = canon[y0:y1, x0:x1].copy()
            cv2.rectangle(crop, (pad, pad), (pad + box[2] - box[0], pad + box[3] - box[1]),
                          (0, 255, 0), 1)
            crop = cv2.resize(crop, None, fx=ZOOM, fy=ZOOM, interpolation=cv2.INTER_CUBIC)
            r = bl.read(canon, box, eng, so.parse_amount)
            got = r["amount"] if r["amount"] is not None else f"abstain ({r['why']})"
            lines.append(f"  {gname:12s} box {box} -> {got}  ink {bl.ink_in_box(canon, box)}")
            cv2.putText(crop, f"{gname} -> {got}", (2, crop.shape[0] - 4), 0, 0.45,
                        (0, 255, 255), 1)
            cells.append(crop)
        h = max(c.shape[0] for c in cells)
        strip = np.zeros((h, sum(c.shape[1] for c in cells) + 8 * (len(cells) - 1), 3),
                         np.uint8)
        strip[:] = (60, 60, 60)
        x = 0
        for c in cells:
            strip[:c.shape[0], x:x + c.shape[1]] = c
            x += c.shape[1] + 8
        head = np.zeros((18 * len(lines), strip.shape[1], 3), np.uint8)
        head[:] = (20, 20, 20)
        for i, l in enumerate(lines):
            cv2.putText(head, l[:120], (2, 15 + 18 * i), 0, 0.45, (230, 230, 230), 1)
        panels.append(np.vstack([head, strip]))
        print("\n".join(lines))
    if panels:
        W = max(p.shape[1] for p in panels)
        padv = np.zeros((6, W, 3), np.uint8)
        padv[:] = (90, 90, 90)
        out = os.path.join(OUT, "bet_error.png")
        cv2.imwrite(out, np.vstack([p for pair in zip(panels, [padv] * len(panels))
                                    for p in pair][:-1]))
        print(f"\nsaved {out}")


if __name__ == "__main__":
    main()
