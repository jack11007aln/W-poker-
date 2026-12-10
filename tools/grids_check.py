"""Draw config/grids.json over any frame to check that each grid covers its text.

The reference photos arrive at different sizes (746x1139, 744x1130, 751x1136), so the
grid is stored once in canonical 744x1130 pixels and every photo is rescaled to that
size first. If a grid is right, it lands on the same piece of text in all three.

Run:  py -3 tools/grids_check.py img1.jpg [img2.jpg ...]
Output: runs/grid_audit/<name>_gridcheck.png
"""
import json
import os
import sys

import cv2

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CW, CH = 744, 1130


def main():
    with open(os.path.join(BASE, "config", "grids.json"), encoding="utf-8") as fh:
        grids = {k: v for k, v in json.load(fh).items() if not k.startswith("_")}
    out_dir = os.path.join(BASE, "runs", "grid_audit")
    os.makedirs(out_dir, exist_ok=True)

    for src in sys.argv[1:]:
        p = src if os.path.isabs(src) else os.path.join(BASE, src)
        im = cv2.imread(p)
        if im is None:
            print(f"skip (unreadable): {p}")
            continue
        h, w = im.shape[:2]
        sx, sy = CW / w, CH / h
        canvas = cv2.resize(im, (CW, CH), interpolation=cv2.INTER_AREA)
        print(f"{os.path.basename(p)}: {w}x{h} -> {CW}x{CH} (scale {sx:.4f}, {sy:.4f})")
        for name, g in grids.items():
            x0, y0 = int(g["x0"] * sx), int(g["y0"] * sy)
            x1, y1 = int(g["x1"] * sx), int(g["y1"] * sy)
            cv2.rectangle(canvas, (x0, y0), (x1, y1), (0, 0, 255), 1)
            cv2.putText(canvas, name, (x0, max(11, y0 - 2)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.3, (0, 255, 255), 1)
        out = os.path.join(out_dir, os.path.splitext(os.path.basename(p))[0] + "_gridcheck.png")
        cv2.imwrite(out, canvas)
        print("  ->", out)


if __name__ == "__main__":
    main()
