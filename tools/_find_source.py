"""One-off: where did the attached hero photo come from? Edge-based template match against
candidate sources (phone_now.png, dataset/raw frames), plus a grid-annotated copy of the photo.
"""
import glob
import os
import sys

import cv2
import numpy as np

WS = r"C:\Users\jacka\Documents\Strata\Workspace"
PHOTO = r"C:\Users\jacka\.strata\data\agent\home\attachments\v1\objects\03\03b06e475f4f2d48604f804ecccdf5af1fe529cebfeb2c8cc3320af5875de43c"

ph = cv2.imread(PHOTO)
pe = cv2.Canny(cv2.cvtColor(ph, cv2.COLOR_BGR2GRAY), 60, 160)
print(f"photo {ph.shape[1]}x{ph.shape[0]}")


def match(src_path, scales=(1.0,)):
    src = cv2.imread(src_path)
    if src is None:
        return None
    se = cv2.Canny(cv2.cvtColor(src, cv2.COLOR_BGR2GRAY), 60, 160)
    best = (0.0, None, None)
    for s in scales:
        tmpl = pe if s == 1.0 else cv2.resize(pe, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
        if tmpl.shape[0] > se.shape[0] or tmpl.shape[1] > se.shape[1]:
            continue
        res = cv2.matchTemplate(se, tmpl, cv2.TM_CCOEFF_NORMED)
        _, mx, _, loc = cv2.minMaxLoc(res)
        if mx > best[0]:
            best = (mx, loc, s)
    h, w = (ph.shape[:2] if best[2] in (None, 1.0)
            else (int(ph.shape[0] * best[2]), int(ph.shape[1] * best[2])))
    print(f"  {os.path.basename(src_path):24s} {src.shape[1]}x{src.shape[0]}  best={best[0]:.3f} "
          f"at {best[1]} scale={best[2]} -> crop w={w} h={h}")
    return best


print("phone capture:")
match(os.path.join(WS, "phone_now.png"), (1.0, 0.5, 0.6, 0.7, 0.8, 0.9))

print("raw stream frames (hero band region only is irrelevant; matching whole frame):")
names = sorted(glob.glob(os.path.join(WS, "poker", "dataset", "raw", "vid_t*.jpg")))
print(f"  {len(names)} frames; sampling 12")
for n in names[::max(1, len(names) // 12)]:
    match(n, (1.0, 0.5))
