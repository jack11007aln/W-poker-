"""Re-measure the stack grids against full-size captures instead of the reference photos.

config/grids.json was measured on three reference photos, and hero_stack is flagged
"_clipped_in_reference": the photos end at row 1130 and slice the hero digits in half. The
full-desktop screenshots show that row complete, so they can fix it. It also explains the
readings from the last probe run ('555', '140', raw='bet', raw='40'): a grid that sits on
the wrong text reads confidently, conf=0.9988 on a wrong number.

Method, so this is a measurement and not an adjustment: segment yellow ink (the same mask
stack_ocr uses to read numerals) over the whole registered frame, take each blob's box, and
report for every *_stack grid the nearest blob's displacement. A grid with no blob nearby
is not "empty table", it is a grid in the wrong place or a seat with no stack line.

Run: py -3 tools/grid_remeasure.py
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


def yellow_blobs(canon):
    """Connected yellow-ink components on the canonical frame -> boxes + area."""
    hsv = cv2.cvtColor(canon, cv2.COLOR_BGR2HSV)
    m = cv2.inRange(hsv, so.YEL[0], so.YEL[1])
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE,
                         cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3)))
    n, labels, stats, _ = cv2.connectedComponentsWithStats(m, 8)
    out = []
    for i in range(1, n):
        x, y, w, h, a = stats[i][:5]
        if a < 12 or w < 3 or h < 6 or h > 60:
            continue
        out.append((x, y, x + w, y + h, a))
    return out, m


def merge_runs(blobs, gap_x=14, gap_y=8):
    """Group glyphs that form one text line into a span box."""
    spans = []
    for x0, y0, x1, y1, a in sorted(blobs, key=lambda b: (b[1], b[0])):
        placed = False
        for s in spans:
            if (abs((s[1] + s[3]) / 2 - (y0 + y1) / 2) < gap_y and
                    x0 <= s[2] + gap_x and x1 >= s[0] - gap_x):
                s[0], s[1] = min(s[0], x0), min(s[1], y0)
                s[2], s[3] = max(s[2], x1), max(s[3], y1)
                s[4] += a
                placed = True
                break
        if not placed:
            spans.append([x0, y0, x1, y1, a])
    return [s for s in spans if s[4] >= 60]


def main():
    G = cal.load_grids()
    stacks = {k: (g["x0"], g["y0"], g["x1"], g["y1"])
              for k, g in G.items() if k.endswith("_stack")}
    for f in sorted(glob.glob(os.path.join(ROOT, "dataset", "full", "*.png"))):
        name = os.path.splitext(os.path.basename(f))[0]
        img = cv2.imread(f, cv2.IMREAD_COLOR)
        reg = cal.register(img)
        if not reg.get("ok"):
            print(f"\n{name}: register failed: {reg.get('why')}")
            continue
        canon, reg = cal.normalise(img, reg, h=cal.CANON_EXT_H)
        blobs, m = yellow_blobs(canon)
        spans = merge_runs(blobs)
        print(f"\n{name}  scale {reg['scale']:.4f} dx {reg['dx']:.0f} dy {reg['dy']:.0f} "
              f"iou {reg['iou']:.3f}   yellow blobs {len(blobs)} text spans {len(spans)} "
              f"(canvas {canon.shape[1]}x{canon.shape[0]})")
        # every span in the hero band: the photos never showed this row, so its grid has
        # to come from these frames. Listed, not assumed.
        hero = [s for s in spans if s[3] > 1080 and s[1] < 1240]
        for s in sorted(hero, key=lambda s: s[0]):
            print(f"    hero-band span {s[0]},{s[1]},{s[2]},{s[3]} "
                  f"(w {s[2]-s[0]} h {s[3]-s[1]} ink {s[4]})")
        cv2.imwrite(os.path.join(ROOT, "runs", "full_audit", f"hero_{name}.png"),
                    canon[1060:1240, 200:560])
        for k, (gx0, gy0, gx1, gy1) in sorted(stacks.items()):
            cx, cy = (gx0 + gx1) / 2, (gy0 + gy1) / 2
            best = None
            for s in spans:
                scx, scy = (s[0] + s[2]) / 2, (s[1] + s[3]) / 2
                d = ((scx - cx) ** 2 + (scy - cy) ** 2) ** 0.5
                if best is None or d < best[0]:
                    best = (d, s)
            if best is None or best[0] > 90:
                print(f"  {k:16s} grid {gx0},{gy0},{gx1},{gy1}  -> "
                      f"no yellow text within 90 px (nearest "
                      f"{best[0]:.0f} px)" if best else
                      f"  {k:16s} no spans at all")
                continue
            d, s = best
            print(f"  {k:16s} grid {gx0},{gy0},{gx1},{gy1}   nearest span "
                  f"{s[0]},{s[1]},{s[2]},{s[3]}  dx {(s[0]+s[2])/2-cx:+.0f} "
                  f"dy {(s[1]+s[3])/2-cy:+.0f}  dist {d:.0f}")
        cv2.imwrite(os.path.join(ROOT, "runs", "full_audit", f"yellow_{name}.png"), m)
    # the reference photos, for the same table under the same grids. This is the control:
    # the grids were measured on these photos, so their offsets should be ~0. If they are
    # not, the grids themselves are wrong and no registration can fix that; if they are,
    # the +10,+10 shift seen on the screenshots belongs to the warp.
    print("\nreference photos (what the grids were measured on):")
    for name in ("p1_showdown.jpg", "p2_preflop.jpg", "p3_flop.jpg"):
        img = so.load(name)
        blobs, m = yellow_blobs(img)
        spans = merge_runs(blobs)
        print(f"  {name}: blobs {len(blobs)} spans {len(spans)}")
        dxs, dys = [], []
        for k, (gx0, gy0, gx1, gy1) in sorted(stacks.items()):
            cx, cy = (gx0 + gx1) / 2, (gy0 + gy1) / 2
            best = None
            for s in spans:
                scx, scy = (s[0] + s[2]) / 2, (s[1] + s[3]) / 2
                d = ((scx - cx) ** 2 + (scy - cy) ** 2) ** 0.5
                if best is None or d < best[0]:
                    best = (d, s)
            if best is None or best[0] > 90:
                print(f"    {k:16s} nearest "
                      f"{(best[0] if best else -1):.0f} px (no span within 90)")
                continue
            d, s = best
            dxs.append((s[0] + s[2]) / 2 - cx)
            dys.append((s[1] + s[3]) / 2 - cy)
            print(f"    {k:16s} dx {(s[0]+s[2])/2-cx:+.0f} dy {(s[1]+s[3])/2-cy:+.0f}")
        if dxs:
            print(f"    median dx {np.median(dxs):+.1f}  dy {np.median(dys):+.1f}"
                  f"   (n={len(dxs)})")


if __name__ == "__main__":
    main()
