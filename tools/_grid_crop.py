"""One-off: crop the hero band of an annotated frame from the reviewer's folder, 2x, with a labelled grid."""
import sys

import cv2

src, out = sys.argv[1], sys.argv[2]
x0, y0, x1, y1 = map(int, sys.argv[3:7])
im = cv2.imread(src)[y0:y1, x0:x1]
big = cv2.resize(im, None, fx=2, fy=2, interpolation=cv2.INTER_NEAREST)
for x in range(0, (x1 - x0) + 1, 25):
    col = (0, 255, 0) if x % 100 == 0 else (0, 110, 0)
    cv2.line(big, (x * 2, 0), (x * 2, big.shape[0]), col, 1)
    if x % 50 == 0:
        for colour, off in (((0, 0, 0), 3), ((0, 255, 255), 1)):
            cv2.putText(big, str(x0 + x), (x * 2 + 2, 20 + off), cv2.FONT_HERSHEY_SIMPLEX, 0.45, colour, off)
for y in range(0, (y1 - y0) + 1, 25):
    col = (0, 255, 0) if y % 100 == 0 else (0, 110, 0)
    cv2.line(big, (0, y * 2), (big.shape[1], y * 2), col, 1)
    if y % 50 == 0:
        for colour, off in (((0, 0, 0), 3), ((0, 255, 255), 1)):
            cv2.putText(big, str(y0 + y), (4, y * 2 + 16), cv2.FONT_HERSHEY_SIMPLEX, 0.45, colour, off)
cv2.imwrite(out, big)
print(out, im.shape, big.shape)
