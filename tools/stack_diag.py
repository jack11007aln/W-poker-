"""Look inside a stack box: what colour are the numerals actually, and what does the
current mask keep? Run: py -3 tools/stack_diag.py"""
import cv2
import numpy as np
import stack_ocr as so

BOXES = {"p2_preflop.jpg seat_tl_stack": ("p2_preflop.jpg", (24, 385, 112, 414)),
         "p2_preflop.jpg seat_mr_stack": ("p2_preflop.jpg", (618, 782, 718, 814)),
         "p1_showdown.jpg seat_tr_stack": ("p1_showdown.jpg", (612, 398, 716, 430))}

for title, (name, (x0, y0, x1, y1)) in BOXES.items():
    img = so.load(name)
    sub = img[y0:y1, x0:x1]
    hsv = cv2.cvtColor(sub, cv2.COLOR_BGR2HSV)
    px = hsv.reshape(-1, 3).astype(int)
    bright = px[px[:, 2] > 110]
    print(f"\n{title}  box {x1-x0}x{y1-y0}  bright px {len(bright)}")
    if len(bright):
        for lab, col in (("H", 0), ("S", 1), ("V", 2)):
            v = np.sort(bright[:, col])
            print(f"   {lab}: p10={v[int(0.10*len(v))]} p50={v[len(v)//2]} p90={v[int(0.90*len(v))]}")
    m = so.mask(img)
    kept = m[y0:y1, x0:x1]
    print(f"   current YEL mask keeps {int((kept > 0).sum())} px")
    out = f"runs/grid_audit/diag_{name.split('.')[0]}_{x0}.png"
    cv2.imwrite(out, sub)
    print(f"   crop -> {out}")
