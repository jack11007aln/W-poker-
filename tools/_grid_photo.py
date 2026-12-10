"""One-off: draw a 25 px labelled grid over the attached hero photo so its geometry can be read off."""
import sys

import cv2
import numpy as np

src = sys.argv[1]
out = sys.argv[2]
im = cv2.imread(src)
big = cv2.resize(im, None, fx=2, fy=2, interpolation=cv2.INTER_NEAREST)
for x in range(0, im.shape[1] + 1, 25):
    col = (0, 255, 0) if x % 100 == 0 else (0, 120, 0)
    cv2.line(big, (x * 2, 0), (x * 2, big.shape[0]), col, 1)
    if x % 50 == 0:
        cv2.putText(big, str(x), (x * 2 + 2, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 0, 0), 3)
        cv2.putText(big, str(x), (x * 2 + 2, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 0), 1)
for y in range(0, im.shape[0] + 1, 25):
    col = (0, 255, 0) if y % 100 == 0 else (0, 120, 0)
    cv2.line(big, (0, y * 2), (big.shape[1], y * 2), col, 1)
    if y % 50 == 0:
        cv2.putText(big, str(y), (3, y * 2 + 14), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 0, 0), 3)
        cv2.putText(big, str(y), (3, y * 2 + 14), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 0), 1)
cv2.imwrite(out, big)
print(out, big.shape)
