"""Diagnostic image of the pot read, per frame: what the reader sees and why it decided.

Drawn on the registered canonical frame, zoomed so the text is readable:
  green   = the pot grid box from config/grids.json
  blue    = the search band (_band_y)
  yellow  = white-text band(s) the detector accepted as candidate pot lines
  red     = OCR token the reader REJECTED (bet chip, or no 'Pot:' anchor)
  cyan    = OCR token it ACCEPTED
Each token is labelled with its text, confidence and white-ink fraction - the number that
separates the white pot amount from a yellow bet-chip value.

Run: py -3 tools/pot_debug_shot.py
"""
import glob
import os
import sys

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.stdout.reconfigure(encoding="utf-8", errors="replace")
import calibrate as cal
import pot_line as pl
import stack_ocr as so
import stack_read as sr

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "runs", "full_audit")
ZOOM = 3
SCALE = 3


def main():
    grids = cal.load_grids()
    g = grids["pot"]
    band = g.get("_band_y", [g["y0"], g["y1"]])
    region = (g["x0"], band[0], g["x1"], band[1])
    eng = sr.engine()
    x0, y0, x1, y1 = g["x0"] - 20, band[0] - 20, g["x1"] + 10, band[1] + 20
    panels = []
    for f in sorted(glob.glob(os.path.join(ROOT, "dataset", "full", "*.png"))):
        name = os.path.splitext(os.path.basename(f))[0][-6:]
        img = cv2.imread(f, cv2.IMREAD_COLOR)
        reg = cal.register(img)
        if not reg.get("ok"):
            print(f"{name}: {reg.get('why')}")
            continue
        canon, _ = cal.normalise(img, reg, h=cal.CANON_EXT_H)
        hsv = cv2.cvtColor(canon, cv2.COLOR_BGR2HSV)
        wmask = cv2.inRange(hsv, pl.WHITE[0], pl.WHITE[1])
        canvas = canon[y0:y1, x0:x1].copy()

        def to_local(px, py):
            return int(px - x0), int(py - y0)

        cv2.rectangle(canvas, to_local(g["x0"], g["y0"]), to_local(g["x1"], g["y1"]),
                      (0, 255, 0), 1)
        cv2.line(canvas, (0, band[0] - y0), (canvas.shape[1], band[0] - y0), (255, 0, 0), 1)
        cv2.line(canvas, (0, band[1] - y0), (canvas.shape[1], band[1] - y0), (255, 0, 0), 1)
        found = pl.bands(canon, region)
        for (bx0, by0, bx1, by1) in found:
            cv2.rectangle(canvas, to_local(bx0, by0), to_local(bx1, by1), (0, 255, 255), 1)

        crop = canon[band[0] - 3:band[1] + 4, g["x0"] - 3:g["x1"] + 4]
        cy0, cx0 = band[0] - 3, g["x0"] - 3
        wcrop = wmask[cy0:band[1] + 4, cx0:g["x1"] + 4]
        res, _ = eng(cv2.resize(crop, None, fx=SCALE, fy=SCALE,
                                interpolation=cv2.INTER_CUBIC))
        lines = [f"{name}: box {g['x0']},{g['y0']},{g['x1']},{g['y1']} band {band}"]
        for r in (res or []):
            txt = str(r[1]).strip()
            pts = np.array(r[0], dtype=float) / SCALE
            tx0, ty0 = pts[:, 0].min(), pts[:, 1].min()
            tx1, ty1 = pts[:, 0].max(), pts[:, 1].max()
            is_pot = "pot" in txt.lower()
            amt = so.parse_amount(txt.replace(",", ""))
            ix0, iy0 = int(max(0, tx0)), int(max(0, ty0))
            ix1, iy1 = int(min(wcrop.shape[1], tx1 + 1)), int(min(wcrop.shape[0], ty1 + 1))
            frac = 0.0
            if ix1 > ix0 and iy1 > iy0:
                frac = float((wcrop[iy0:iy1, ix0:ix1] > 0).sum()) / ((ix1 - ix0) * (iy1 - iy0))
            if is_pot:
                verdict, col = "LABEL", (255, 255, 0)
            elif amt is not None and frac >= 0.12:
                verdict, col = "ACCEPT", (0, 255, 255)
            else:
                verdict, col = "REJECT", (0, 0, 255)
            p0 = to_local(cx0 + tx0, cy0 + ty0)
            p1 = to_local(cx0 + tx1, cy0 + ty1)
            cv2.rectangle(canvas, p0, p1, col, 1)
            lines.append(f"  '{txt}' conf {float(r[2]):.2f} white_frac {frac:.2f} -> {verdict}")
            cv2.putText(canvas, f"{txt} {float(r[2]):.2f} wf{frac:.2f} {verdict}",
                        (p0[0], max(10, p0[1] - 4)), 0, 0.4, col, 1)
        print(f"\n{name}  bands={len(found)} tokens={len(res) if res else 0}")
        for l in lines:
            print(l)
        canvas = cv2.resize(canvas, None, fx=ZOOM, fy=ZOOM, interpolation=cv2.INTER_CUBIC)
        head = np.zeros((26 + 16 * len(lines), canvas.shape[1], 3), np.uint8)
        head[:] = (20, 20, 20)
        cv2.putText(head, " ".join(lines[:1]), (2, 16), 0, 0.42, (0, 255, 255), 1)
        for i, l in enumerate(lines[1:]):
            cv2.putText(head, l[:110], (2, 40 + 16 * i), 0, 0.42, (230, 230, 230), 1)
        panels.append(np.vstack([head, canvas]))
    if not panels:
        print("no frames registered")
        return
    W = max(p.shape[1] for p in panels)
    pad = np.zeros((6, W, 3), np.uint8)
    pad[:] = (60, 60, 60)
    out = os.path.join(OUT, "pot_error.png")
    cv2.imwrite(out, np.vstack([p for pair in zip(panels, [pad] * len(panels))
                                for p in pair][:-1]))
    print(f"\nsaved {out}")


if __name__ == "__main__":
    main()
