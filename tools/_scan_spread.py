"""One-off: does the clip contain a hero row laid out like the photo -- five separate cards,
each ~80 px wide and ~250 px tall, edge to edge (pitch ~= card width)?

Scans every frame for tall card-shaped paper blobs anywhere in the frame, then looks for a row of
>=4 of them with pitch 60..100. Prints the frames and the coordinates.
"""
import glob
import os

import numpy as np
from PIL import Image

RAW = r"C:\Users\jacka\Documents\Strata\Workspace\poker\dataset\raw"
names = sorted(glob.glob(os.path.join(RAW, "vid_t*.jpg")))

try:
    from scipy import ndimage
    HAVE = True
except ImportError:
    HAVE = False
print("scipy:", HAVE)

hits = []
for n in names:
    a = np.asarray(Image.open(n).convert("RGB")).astype(np.int16)
    r, g, b = a[..., 0], a[..., 1], a[..., 2]
    paper = (r > 185) & (g > 185) & (b > 185)
    if HAVE:
        lab, k = ndimage.label(paper)
        objs = ndimage.find_objects(lab)
    else:
        # crude: column-run flood via numpy is slow; use cv2 instead
        import cv2
        lab, k = cv2.connectedComponents(paper.astype(np.uint8))
        objs = []
        for i in range(1, k + 1):
            ys, xs = np.where(lab == i)
            objs.append((slice(ys.min(), ys.max() + 1), slice(xs.min(), xs.max() + 1)))
    cards = []
    for sl in objs:
        h = sl[0].stop - sl[0].start
        w = sl[1].stop - sl[1].start
        if 150 <= h <= 330 and 55 <= w <= 110:
            cards.append((sl[1].start, sl[1].stop, sl[0].start, sl[0].stop))
    cards.sort()
    # find a row: cards sharing similar y-top and consecutive x with pitch 60..100
    best = []
    for i, c in enumerate(cards):
        row = [c]
        for d in cards[i + 1:]:
            if abs(d[2] - c[2]) > 30:
                continue
            gap = d[0] - row[-1][0]
            if 55 <= gap <= 105:
                row.append(d)
        if len(row) > len(best):
            best = row
    if len(best) >= 4:
        hits.append((os.path.basename(n), best))

print(f"frames with a row of >=4 separate tall cards: {len(hits)} / {len(names)}")
for nm, row in hits[:25]:
    print(f"  {nm}: {[(c[0], c[1], c[2], c[3]) for c in row]}")
