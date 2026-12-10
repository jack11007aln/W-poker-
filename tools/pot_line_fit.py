"""Locate the pot line by colour and background, and propose the pot grid from measurement.

Measured root cause of the bad pot readings (runs/full_audit/potlines.png): the pot line
'Pot: 176K' / 'Pot: 252K' is drawn in YELLOW on the felt, while pot_ocr.py's bank was fitted
for WHITE text on green. The white-text probe caught it only where the glyphs happen to be
bright. Worse, the current pot grid (340,350,455,382) sits on a seat's BET CHIP pill -
091244's box covers '8,000', 091351's covers '126K' - so the reader kept returning the chip
('.000' one run, '1176K' the next).

Both lookalikes are yellow, so the discriminator is not colour but background: a chip value
sits on a dark rounded pill, the pot line sits on felt. This samples the non-ink pixels
around each yellow text band and keeps the ones whose background is felt.

Run: py -3 tools/pot_line_fit.py [--write]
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
import stack_ocr as so

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
GRIDSF = os.path.join(ROOT, "config", "grids.json")
X0, X1, Y0, Y1 = 240, 560, 320, 440      # centre strip where the pot line can be
MIN_BG_V = 95       # felt V measured ~120-150; the chip pill behind a value is far darker
MIN_W = 110         # 'Pot: ' + an amount is wide; a chip value alone is narrower


def bands(canon):
    """Yellow-ink row bands in the centre strip, with background stats per band."""
    hsv = cv2.cvtColor(canon, cv2.COLOR_BGR2HSV)
    yel = cv2.inRange(hsv, so.YEL[0], so.YEL[1])
    _h, _s, vch = cv2.split(hsv)
    sub = yel[Y0:Y1, X0:X1]
    rows = sub.sum(axis=1) // 255
    out, y = [], 0
    while y < rows.size:
        if rows[y] < 12:
            y += 1
            continue
        y1 = y
        while y1 + 1 < rows.size and rows[y1 + 1] >= 12:
            y1 += 1
        seg = sub[y:y1 + 1]
        cols = seg.sum(axis=0) // 255
        nz = np.nonzero(cols)[0]
        if len(nz) and y1 - y + 1 >= 8:
            bx0, bx1 = X0 + int(nz[0]), X0 + int(nz[-1])
            ink = seg[:, int(nz[0]):int(nz[-1]) + 1] > 0
            bg_v = vch[Y0 + y:Y0 + y1 + 1, bx0:bx1 + 1][~ink]
            out.append({"y": (Y0 + y, Y0 + y1), "x": (bx0, bx1),
                        "w": bx1 - bx0 + 1,
                        "bg_v": float(np.median(bg_v)) if bg_v.size else 0.0,
                        "ink": int(ink.sum())})
        y = y1 + 1
    return out


def main():
    write = "--write" in sys.argv
    picks, allb = [], []
    for f in sorted(glob.glob(os.path.join(ROOT, "dataset", "full", "*.png"))):
        name = os.path.splitext(os.path.basename(f))[0]
        img = cv2.imread(f, cv2.IMREAD_COLOR)
        reg = cal.register(img)
        if not reg.get("ok"):
            print(f"{name}: {reg.get('why')}")
            continue
        canon, _ = cal.normalise(img, reg, h=cal.CANON_EXT_H)
        print(f"\n{name}")
        for b in bands(canon):
            keep = b["w"] >= MIN_W and b["bg_v"] >= MIN_BG_V
            tag = "POT-LINE" if keep else "rejected"
            print(f"  {tag:10s} y {b['y'][0]}-{b['y'][1]}  x {b['x'][0]}-{b['x'][1]} "
                  f"(w {b['w']:3d})  bg_V {b['bg_v']:6.1f}  ink {b['ink']}")
            allb.append(b)
            if keep:
                picks.append((name[-6:], b))
    # the reference photos too: the grid was measured there, so compare
    for nm in ("p1_showdown.jpg", "p2_preflop.jpg", "p3_flop.jpg"):
        canon = so.load(nm)
        print(f"\n{nm}")
        for b in bands(canon):
            keep = b["w"] >= MIN_W and b["bg_v"] >= MIN_BG_V
            print(f"  {'POT-LINE' if keep else 'rejected':10s} y {b['y'][0]}-{b['y'][1]}  "
                  f"x {b['x'][0]}-{b['x'][1]} (w {b['w']:3d})  bg_V {b['bg_v']:6.1f}")
            if keep:
                picks.append((nm, b))
    if not picks:
        print("\nno band passed both tests - the pot line cannot be located this way")
        return
    x0 = min(b["x"][0] for _, b in picks) - 4
    y0 = min(b["y"][0] for _, b in picks) - 4
    x1 = max(b["x"][1] for _, b in picks) + 4
    y1 = max(b["y"][1] for _, b in picks) + 4
    print(f"\nmatched in {len(picks)} images: {', '.join(n for n, _ in picks)}")
    print(f"proposed pot box   {x0},{y0},{x1},{y1}")
    print(f"proposed _band_y   [{y0 - 12}, {y1 + 18}]")
    if not write:
        print("dry run: re-run with --write to apply to config/grids.json")
        return
    doc = json.load(open(GRIDSF, encoding="utf-8"))
    doc["pot"].update({"x0": int(x0), "y0": int(y0), "x1": int(x1), "y1": int(y1),
                       "_band_y": [int(y0 - 12), int(y1 + 18)]})
    doc["pot"]["_remeasured"] = (
        "2026-12-10 tools/pot_line_fit.py: yellow-ink bands in the centre strip whose "
        "background is felt (bg_V >= %d), i.e. NOT a chip pill. The old box sat on a seat's "
        "bet chip ('8,000' in 091244, '126K' in 091351) and the reader was transcribing the "
        "chip, not the pot." % MIN_BG_V)
    json.dump(doc, open(GRIDSF, "w", encoding="utf-8"), indent=1, ensure_ascii=False)
    print(f"wrote pot grid to {GRIDSF}")


if __name__ == "__main__":
    main()
