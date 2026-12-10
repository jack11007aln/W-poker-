"""Print the score of every candidate layout for one labelled stack box, so the layout
search can be judged instead of guessed at. Run: py -3 tools/stack_diag2.py"""
import numpy as np
import stack_ocr as so

proto, h = so.load_bank()
print("bank:", {c: len(e) for c, e in proto.items()})

for name, grid, want in [("p2_preflop.jpg", "seat_tl_stack", "998K"),
                         ("p1_showdown.jpg", "seat_mr_stack", "4.81M")]:
    img = so.load(name)
    b = so.grids()[grid]
    box = (b["x0"], b["y0"], b["x1"], b["y1"])
    prof = so.ink_cols(img, box)
    x0, y0, (xa, xb), (ya, yb), m = prof
    print(f"\n{name} {grid} want '{want}'  ink x {xa}-{xb} (w={xb-xa}) y {ya}-{yb} (h={yb-ya})")
    rows = (m[:, xa:xb] > 0).sum(axis=1)
    print("  column ink profile:", "".join(str(min(9, int(v))) for v in (m > 0).sum(axis=0)))
    for w in so.layouts():
        gl = so.seg(img, box, w)
        if len(gl) != len(w):
            continue
        chars, sc = [], []
        for ax, bx, g in gl:
            ch, s = so.classify(g, proto, h)
            chars.append(ch or "?")
            sc.append(round(s, 2))
        print(f"   n={len(w)} mean={np.mean(sc):.3f} '{''.join(chars)}' {sc}")
