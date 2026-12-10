"""Fit the *_stack grid boxes from measured yellow-ink spans, and print the proposal.

Two measured failures this addresses:
  * seat_tl_stack in 091244 cuts its own number off: the digit span runs to x=122 while the
    box ends at x=112, so the 'K' is outside the crop and '555.6K' can never be read whole.
  * every stack box sits +5..+10 px right and +2..+10 px below its numerals, on the photos
    that were supposed to define them as well as on the desktop frames (grid_remeasure.py).

Method: for each stack grid, take the yellow spans (grid_remeasure.merge_runs) that lie near
it in each image, union them, and widen by a margin. Only grids whose spans agree in all
three frames are proposed; anything else is reported as needing a per-layout rule rather
than silently moved, because a seat with no stack line (091351 seat_tl shows "Empty") must
not be "fixed" into a box that lands on something else.

Run: py -3 tools/fit_stack_grids.py [--write]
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
import grid_remeasure as gr
import stack_ocr as so

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
GRIDSF = os.path.join(ROOT, "config", "grids.json")
KEYS = ("seat_tl_stack", "seat_tr_stack", "seat_ml_stack", "seat_mr_stack", "hero_stack")
MATCH_R = 60          # how close a span must be to be "this grid's number"
MARGIN = 4


def spans_for(img):
    return gr.merge_runs(gr.yellow_blobs(img)[0])


def main():
    write = "--write" in sys.argv
    doc = json.load(open(GRIDSF, encoding="utf-8"))
    G = cal.load_grids()
    images = []
    for f in sorted(glob.glob(os.path.join(ROOT, "dataset", "full", "*.png"))):
        img = cv2.imread(f, cv2.IMREAD_COLOR)
        reg = cal.register(img)
        if reg.get("ok"):
            c, _ = cal.normalise(img, reg, h=cal.CANON_EXT_H)
            images.append((os.path.basename(f), c))
    for name in ("p1_showdown.jpg", "p2_preflop.jpg", "p3_flop.jpg"):
        images.append((name, so.load(name)))
    print(f"{len(images)} images: " + ", ".join(n for n, _ in images))

    changed = {}
    for k in KEYS:
        g = G[k]
        box = (g["x0"], g["y0"], g["x1"], g["y1"])
        cx, cy = (box[0] + box[2]) / 2, (box[1] + box[3]) / 2
        picks = []
        for nm, img in images:
            best = None
            for s in spans_for(img):
                scx, scy = (s[0] + s[2]) / 2, (s[1] + s[3]) / 2
                d = ((scx - cx) ** 2 + (scy - cy) ** 2) ** 0.5
                if best is None or d < best[0]:
                    best = (d, s)
            if best and best[0] <= MATCH_R:
                picks.append((nm, best[1]))
                print(f"  {k:14s} {nm:34s} span {best[1][0]},{best[1][1]},{best[1][2]},{best[1][3]}")
            else:
                print(f"  {k:14s} {nm:34s} no span within {MATCH_R} px")
        if len(picks) < 3:
            print(f"  -> {k}: only {len(picks)} matches, NOT moved (layout-dependent)")
            continue
        x0 = min(s[0] for _, s in picks) - MARGIN
        y0 = min(s[1] for _, s in picks) - MARGIN
        x1 = max(s[2] for _, s in picks) + MARGIN
        y1 = max(s[3] for _, s in picks) + MARGIN
        cur = tuple(box)
        new = (int(x0), int(y0), int(x1), int(y1))
        print(f"  -> {k}: current {cur}  proposed {new}  "
              f"(w {cur[2]-cur[0]}->{new[2]-new[0]}, h {cur[3]-cur[1]}->{new[3]-new[1]})")
        if new != cur:
            changed[k] = new
    if not write:
        print(f"\ndry run: {len(changed)} grids would change. Re-run with --write to apply.")
        return
    for k, (x0, y0, x1, y1) in changed.items():
        doc[k].update({"x0": x0, "y0": y0, "x1": x1, "y1": y1})
        doc[k]["_remeasured"] = (
            "2026-12-10 tools/fit_stack_grids.py: union of yellow-ink spans within "
            f"{MATCH_R} px across {len(images)} registered images, +{MARGIN} px margin. "
            "Replaces a box that was measured +5..+10 px off its numerals and, for "
            "seat_tl_stack, cut the trailing 'K' off the number.")
    json.dump(doc, open(GRIDSF, "w", encoding="utf-8"), indent=1, ensure_ascii=False)
    print(f"\nwrote {len(changed)} grid changes to {GRIDSF}")


if __name__ == "__main__":
    main()
