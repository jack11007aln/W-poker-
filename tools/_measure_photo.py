"""One-off: measure card geometry in the attached hero photo, in the photo's own pixels.

Prints, per red box column band: the vertical extent of white paper, the extent of dark ink
(rank glyph), and the x of card left edges found from the dark vertical borders.
"""
import sys
import numpy as np
from PIL import Image

path = sys.argv[1]
a = np.asarray(Image.open(path).convert("RGB"))
H, W = a.shape[:2]
r, g, b = a[..., 0].astype(int), a[..., 1].astype(int), a[..., 2].astype(int)
red = (r > 150) & (g < 110) & (b < 110) & (r - np.maximum(g, b) > 60)
paper = (r > 190) & (g > 190) & (b > 190)
dark = (r < 110) & (g < 110) & (b < 110)
blue = (b > 130) & (b - r > 50) & (g < 200)

print(f"image {W}x{H}")

# dark vertical borders between overlapping cards: columns with a long dark run
col_dark = dark[70:250, :].sum(0)
edges = [x for x in range(W) if col_dark[x] > 60]
runs, s = [], None
for x in range(W):
    if edges[x] and s is None:
        s = x
    elif not edges[x] and s is not None:
        runs.append((s + x - 1) // 2)
        s = None
print("dark vertical card edges (y 70..250):", runs)

boxes = [(25, 104), (105, 182), (185, 259), (261, 344), (345, 424)]
for i, (x0, x1) in enumerate(boxes):
    band_p = paper[:, x0 + 4:x1 - 3]
    band_d = dark[:, x0 + 4:x1 - 3]
    prow = np.where(band_p.sum(1) > (x1 - x0) * 0.25)[0]
    drow = np.where(band_d.sum(1) > 3)[0]
    pcol = np.where(band_p.sum(0) > 20)[0]
    print(f"box{i} x={x0}..{x1} w={x1-x0+1}")
    print(f"   paper rows: {prow.min()}..{prow.max()} (h={prow.max()-prow.min()+1})")
    print(f"   dark rows : {drow.min()}..{drow.max()} (h={drow.max()-drow.min()+1})  <- index glyph band")
    print(f"   paper cols within band: {pcol.min()}..{pcol.max()}")
    # pip colour inside the glyph band
    y0, y1 = drow.min(), drow.max()
    seg = a[y0:y1 + 1, x0:x1 + 1]
    sr, sg, sb = seg[..., 0].astype(int), seg[..., 1].astype(int), seg[..., 2].astype(int)
    nred = int(((sr > 150) & (sg < 110) & (sb < 110)).sum())
    nblue = int(((sb > 130) & (sb - sr > 50)).sum())
    ndark = int(((sr < 110) & (sg < 110) & (sb < 110)).sum())
    print(f"   ink in glyph band: red={nred} blue={nblue} black={ndark}")

# whole-card row: paper extent over the full width, and where felt starts
row_p = paper.sum(1)
ys = np.where(row_p > 200)[0]
print(f"card band rows (paper>200): {ys.min()}..{ys.max()}")
