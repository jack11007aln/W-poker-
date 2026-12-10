"""Why does '555.6K' read as '555' and '942,440' as '2,440'?

Both numbers are fully inside their grid boxes (verified on
runs/full_audit/wide_Screenshot 2026-12-10 091244.png) and both come back at conf ~1.0, so
this is not a placement failure and not a grammar failure: the candidate list itself never
contains the whole number. stack_read.candidates() runs RapidOCR over the padded crop at
scales 1-4, normal and inverted, and best_amount picks the longest valid token from that
list. If every entry is truncated, the crop or the engine's line segmentation is at fault.

This prints the full candidate list per stack box, per scale and polarity, so the fix
targets the stage that actually drops the digits.

Run: py -3 tools/trunc_diag.py [name-filter]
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
import stack_read as sr

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
KEYS = ("seat_tl_stack", "seat_ml_stack", "seat_mr_stack", "hero_stack")


def main():
    filt = sys.argv[1] if len(sys.argv) > 1 else ""
    G = cal.load_grids()
    eng = sr.engine()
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
        print(f"\n{name}")
        for k in KEYS:
            g = G[k]
            box = (g["x0"], g["y0"], g["x1"], g["y1"])
            crop = sr.tight_crop(canon, box)
            if crop is None:
                print(f"  {k}: no crop")
                continue
            print(f"  {k} box {box} crop {crop.shape[1]}x{crop.shape[0]} "
                  f"ink={sr.ink_in_box(canon, box)}")
            for s in (1, 2, 3, 4):
                im = crop if s == 1 else cv2.resize(
                    crop, None, fx=s, fy=s, interpolation=cv2.INTER_CUBIC)
                for pol, x in (("raw", im),
                               ("inv", cv2.cvtColor(255 - im, cv2.COLOR_BGR2GRAY)),
                               ("yel", cv2.cvtColor(
                                   cv2.inRange(cv2.cvtColor(crop, cv2.COLOR_BGR2HSV),
                                               so.YEL[0], so.YEL[1]), cv2.COLOR_GRAY2BGR))):
                    x = x if s == 1 else cv2.resize(x, None, fx=s, fy=s,
                                                    interpolation=cv2.INTER_CUBIC)
                    res, _ = eng(x)
                    got = [(r[1], round(float(r[2]), 2)) for r in (res or [])]
                    if got:
                        print(f"    s{s} {pol:4s} {got}")


if __name__ == "__main__":
    main()
