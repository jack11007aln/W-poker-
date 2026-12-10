"""Measure stack_ocr accuracy instead of eyeballing it.

For every labelled stack box it reports the exact-match rate and, per glyph, the margin
between the best and the second-best template. The margin is what makes near-perfect
*reported* accuracy possible: a glyph with a small margin is ambiguous, so the reader
should refuse it rather than print a wrong digit. Sweeping the margin threshold gives the
accuracy / coverage trade-off as numbers.

Run: py -3 tools/stack_eval.py
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import stack_ocr as so

proto, adv, h = so.load_bank()
rows = []
for name, per in so.LABELS.items():
    img = so.load(name)
    for grid, want in per.items():
        b = so.grids()[grid]
        box = (b["x0"], b["y0"], b["x1"], b["y1"])
        res = so.dp_seg(img, box, proto, adv, h)
        if res is None:
            rows.append((name, grid, want, "", None, []))
            continue
        spans, mean = res
        got = "".join(ch for _, _, ch, _ in spans)
        # per-glyph margin: best template score for this span minus the best score any
        # other character achieves on the same span
        margins = []
        prof = so.ink_cols(img, box)
        x0, y0, (xa, xb), (ya, yb), m = prof
        for (sx, ex, ch, sc) in spans:
            g = (m[ya:yb, sx - x0:ex - x0] > 0).astype(np.uint8) * 255
            scs = sorted(((so.score_span(g, p, h), c) for c, pl in proto.items()
                          for p in pl), reverse=True)
            tops = {}
            for s, c in scs:
                tops.setdefault(c, s)
            ordered = sorted(tops.items(), key=lambda kv: -kv[1])
            marg = ordered[0][1] - ordered[1][1] if len(ordered) > 1 else 1.0
            margins.append(marg)
        rows.append((name, grid, want, got, mean, margins))

n = len(rows)
exact = sum(1 for r in rows if r[3] == r[2])
print(f"exact field match: {exact}/{n} = {100*exact/n:.1f}%\n")
print(f"{'photo':17s} {'grid':15s} {'want':9s} {'got':9s} {'mean':>5s}  min margin")
for name, grid, want, got, mean, marg in rows:
    ms = f"{mean:5.2f}" if mean is not None else "  -- "
    print(f"{name:17s} {grid:15s} {want:9s} {got:9s} "
          f"{ms}  {min(marg) if marg else float('nan'):5.2f}")

print("\nmargin sweep (commit only fields whose smallest glyph margin passes):")
allm = [m for r in rows for m in r[5]]
for thr in [0.0, 0.02, 0.04, 0.06, 0.08, 0.12, 0.16, 0.20]:
    ok = [r for r in rows if r[5] and min(r[5]) >= thr]
    right = sum(1 for r in ok if r[3] == r[2])
    cov = 100 * len(ok) / n
    prec = 100 * right / len(ok) if ok else 0.0
    print(f"  margin>={thr:4.2f}  committed {len(ok):2d}/{n}  coverage {cov:5.1f}%  "
          f"accuracy {prec:5.1f}%")
