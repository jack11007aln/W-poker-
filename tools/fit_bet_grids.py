"""Re-measure the bet grids from the chip ink itself, instead of a box fit on one photo.

Measured defect (runs/full_audit/bet_error.png): the bet boxes end mid-number, so '8,000'
reads as '8' and '126K' reads as '12'. And in 091326 the boxes were empty while 646-4196 px
of chip ink sat within 60 px of them - the box model itself was wrong, not just its size.
The frames are independent states with different seat occupancy, which is the right sample
for placement.

Method: in a widened window around each bet box, find light-or-yellow ink components that
look like a chip-and-value (the chip disc plus its number), take the one nearest the current
box, and write the box from that span unioned across frames.

Run: py -3 tools/fit_bet_grids.py           (measure only)
     py -3 tools/fit_bet_grids.py --write   (apply to config/grids.json)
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

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
GRIDSF = os.path.join(ROOT, "config", "grids.json")
BETS = ["seat_tl_bet", "seat_tr_bet", "seat_ml_bet", "seat_mr_bet", "hero_bet"]
PAD = 80                 # search window around the current box
MIN_W, MIN_H = 40, 18    # a chip plus its number


def ink_mask(canon):
    hsv = cv2.cvtColor(canon, cv2.COLOR_BGR2HSV)
    h, s, v = cv2.split(hsv)
    yellow = ((h >= 14) & (h <= 45) & (s >= 60) & (v >= 100))
    light = ((s < 90) & (v >= 175))
    return ((yellow | light)).astype(np.uint8)


def main():
    write = "--write" in sys.argv
    grids = json.load(open(GRIDSF, encoding="utf-8"))
    spans = {k: [] for k in BETS}
    for f in sorted(glob.glob(os.path.join(ROOT, "dataset", "full", "*.png"))):
        name = os.path.splitext(os.path.basename(f))[0][-6:]
        reg = cal.register(cv2.imread(f))
        if not reg.get("ok"):
            continue
        canon, _ = cal.normalise(cv2.imread(f), reg, h=cal.CANON_EXT_H)
        # Merge neighbouring glyphs first. Raw components are one glyph each, so a
        # nearest-component search picked unrelated text (a stack 77 px away) instead of
        # the chip and its number.
        m = cv2.dilate(ink_mask(canon), np.ones((9, 9), np.uint8))
        H, W = canon.shape[:2]
        print(f"\n{name}")
        for k in BETS:
            g = grids[k]
            cx, cy = (g["x0"] + g["x1"]) // 2, (g["y0"] + g["y1"]) // 2
            x0, y0 = max(0, g["x0"] - PAD), max(0, g["y0"] - PAD)
            x1, y1 = min(W, g["x1"] + PAD), min(H, g["y1"] + PAD)
            if x1 - x0 < 8 or y1 - y0 < 8:
                print(f"  {k:12s} search window degenerate at the canvas edge")
                continue
            sub = m[y0:y1, x0:x1]
            n, lab, stats, cent = cv2.connectedComponentsWithStats(sub, 8)
            best = None
            for i in range(1, n):
                sw, sh = stats[i, cv2.CC_STAT_WIDTH], stats[i, cv2.CC_STAT_HEIGHT]
                if sw < MIN_W or sh < MIN_H:
                    continue
                sx, sy = stats[i, cv2.CC_STAT_LEFT] + x0, stats[i, cv2.CC_STAT_TOP] + y0
                sx2_, sy2_ = sx + sw, sy + sh
                # must touch, or nearly touch, the current box - otherwise it is some other
                # label (stack text, blinds line) sharing the widened window
                near = (sx < g["x1"] + 40 and sx2_ > g["x0"] - 40 and
                        sy < g["y1"] + 40 and sy2_ > g["y0"] - 40)
                if not near:
                    continue
                d = abs(sx + sw / 2 - cx) + abs(sy + sh / 2 - cy)
                if best is None or d < best[0]:
                    best = (d, sx, sy, sx2_, sy2_, int(stats[i, cv2.CC_STAT_AREA]))
            if not best:
                print(f"  {k:12s} no chip-shaped ink near the box")
                continue
            _, sx, sy, sx2, sy2, area = best
            print(f"  {k:12s} box ({g['x0']},{g['y0']},{g['x1']},{g['y1']}) -> "
                  f"chip span ({sx},{sy},{sx2},{sy2}) w{sx2-sx} h{sy2-sy} px{area} "
                  f"offset ({sx-g['x0']:+d},{sy-g['y0']:+d})")
            spans[k].append((sx, sy, sx2, sy2))
    print("\nproposed boxes:")
    changed = 0
    for k in BETS:
        if not spans[k]:
            print(f"  {k:12s} no measurement on any frame - left unchanged")
            continue
        x0 = min(s[0] for s in spans[k]) - 4
        y0 = min(s[1] for s in spans[k]) - 4
        x1 = max(s[2] for s in spans[k]) + 4
        y1 = max(s[3] for s in spans[k]) + 4
        g = grids[k]
        print(f"  {k:12s} {g['x0']},{g['y0']},{g['x1']},{g['y1']}  ->  {x0},{y0},{x1},{y1}")
        changed += 1
    if not write:
        print("\ndry run: re-run with --write to apply")
        return
    if not changed:
        print("nothing measured, refusing to write")
        return
    for k in BETS:
        if not spans[k]:
            continue
        grids[k].update({"x0": int(min(s[0] for s in spans[k]) - 4),
                         "y0": int(min(s[1] for s in spans[k]) - 4),
                         "x1": int(max(s[2] for s in spans[k]) + 4),
                         "y1": int(max(s[3] for s in spans[k]) + 4)})
        grids[k]["_remeasured"] = (
            "2026-12-10 tools/fit_bet_grids.py: box written from the chip+value ink span "
            "nearest the old box, unioned over the three full-desktop frames. The old boxes "
            "ended mid-number ('8,000' -> '8', '126K' -> '12') and in 091326 sat off the chip "
            "entirely (646-4196 px of ink within 60px but none inside).")
    json.dump(grids, open(GRIDSF, "w", encoding="utf-8"), indent=1, ensure_ascii=False)
    print(f"wrote {GRIDSF}")


if __name__ == "__main__":
    main()
