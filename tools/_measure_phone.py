"""One-off: measure the hero fan in a phone-resolution capture and compare with the annotated photo
(5 cards, ~80 px wide each, pitch ~80, index band at y 63..248 of the crop)."""
import sys
from collections import Counter

import numpy as np
from PIL import Image

path = sys.argv[1]
a = np.asarray(Image.open(path).convert("RGB")).astype(np.int16)
H, W = a.shape[:2]
print(f"{path}  {W}x{H}")
r, g, b = a[..., 0], a[..., 1], a[..., 2]
paper = (r > 185) & (g > 185) & (b > 185)
dark = (r < 120) & (g < 120) & (b < 120)

# rows with a long bright run = card rows
rp = paper.sum(1)
cand = [y for y in range(H) if rp[y] > W * 0.25]
bands, s = [], None
for y in range(H + 1):
    hit = y < H and rp[y] > W * 0.25
    if hit and s is None:
        s = y
    elif not hit and s is not None:
        if y - s > 60:
            bands.append((s, y - 1))
        s = None
print(f"bright row bands (>25% of width bright, taller than 60): {bands}")

for (y0, y1) in bands:
    bh = y1 - y0 + 1
    band_p = paper[y0:y1 + 1]
    band_d = dark[y0:y1 + 1]
    colp = band_p.sum(0)
    cold = band_d.sum(0)
    is_paper = colp > bh * 0.35
    runs, ss = [], None
    for x in range(W + 1):
        hit = x < W and is_paper[x]
        if hit and ss is None:
            ss = x
        elif not hit and ss is not None:
            if x - ss > 25:
                runs.append((ss, x - 1, x - ss))
            ss = None
    lefts = [x for x in range(1, W - 1) if cold[x] > bh * 0.45 and is_paper[x + 3] and not is_paper[x - 3]]
    ded = []
    for x in lefts:
        if ded and x - ded[-1][-1] <= 5:
            ded[-1].append(x)
        else:
            ded.append([x])
    lefts = [int(np.mean(d)) for d in ded]
    print(f"  band y={y0}..{y1} (h={bh})")
    print(f"    paper runs (>25w): {runs}")
    print(f"    card left edges  : {lefts}")
    if len(lefts) > 1:
        d = np.diff(lefts)
        print(f"    pitches          : {list(d)}  mean={d.mean():.1f}")
