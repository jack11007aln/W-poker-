"""Show, frame by frame, the hero cards the trimmed band (983-1075) loses against the committed band (983-1107).

Reads the two diag files already produced by _ab_audit.py (no re-run), prints the lost / invented cards per
frame, and writes runs/trim_1075_hero.png: each frame cropped over the hero band with both bands drawn
(orange = committed, cyan = trimmed) and truth / committed-read / trimmed-read printed above the crop.
"""
import collections
import json
import os

import cv2
import numpy as np

BASE = r"C:\Users\jacka\Documents\Strata\Workspace\poker"
RAW = os.path.join(BASE, "dataset", "raw")
RUNS = os.path.join(BASE, "runs")
AB = {"committed": os.path.join(RUNS, "ab_committed.json"),
      "trim-1075": os.path.join(RUNS, "ab_bottom_1075.json")}
SLOTFILE = {"committed": "slots_committed.json", "trim-1075": "slots_bottom_1075.json"}
SLOTS = {k: json.load(open(os.path.join(RUNS, v), encoding="utf-8")) for k, v in SLOTFILE.items()}

truth = {k: v for k, v in json.load(open(os.path.join(BASE, "config", "audit_truth.json"), encoding="utf-8")).items()
         if not k.startswith("_") and not v.get("skip")}
reads = {k: {x["frame"]: x for x in json.load(open(p, encoding="utf-8"))} for k, p in AB.items()}
frames = [f for f in sorted(truth) if all(f in reads[k] for k in AB)]
print(f"frames in both runs: {len(frames)}\n")

rows, tot = [], collections.Counter()
for f in frames:
    want = collections.Counter(truth[f]["hero"])
    a, b = collections.Counter(reads["committed"][f]["hero"]), collections.Counter(reads["trim-1075"][f]["hero"])
    lost = list(((want & a) - (want & b)).elements())          # read right before, gone now
    gained = list(((want & b) - (want & a)).elements())
    inv_b = list((b - want).elements())
    inv_a = list((a - want).elements())
    tot.update({"lost": len(lost), "gained": len(gained), "inv_committed": len(inv_a), "inv_trim": len(inv_b)})
    if lost or len(inv_b) > len(inv_a):
        rows.append((f, sorted(want), sorted(a), sorted(b), lost, gained, inv_a, inv_b))

print(f"committed-correct hero cards lost by the trim: {tot['lost']}   "
      f"(cards the trim recovered: {tot['gained']})")
print(f"invented cards: committed {tot['inv_committed']} -> trim 1075 {tot['inv_trim']}")
print(f"frames where the trim is worse: {len(rows)}\n")
for f, want, a, b, lost, gained, inv_a, inv_b in rows[:40]:
    print(f"{f:22} LOST={','.join(lost) or '-':<16} invented committed={','.join(inv_a) or '-':<10} "
          f"trim={','.join(inv_b) or '-'}\n{'':22} truth={','.join(want)}\n"
          f"{'':22} committed={','.join(a)}\n{'':22} trim1075 ={','.join(b)}")

y0, y1, x0, x1 = 930, 1130, 380, 700
COL = {"committed": (0, 120, 255), "trim-1075": (255, 220, 0)}
panels = []
for f, want, a, b, lost, gained, inv_a, inv_b in rows[:20]:
    img = cv2.imread(os.path.join(RAW, f))
    if img is None:
        continue
    for k in ("committed", "trim-1075"):
        sl = SLOTS[k]["hero"]
        for sx in sl["x"]:
            cv2.rectangle(img, (sx[0], sl["y"][0]), (sx[1] - 1, sl["y"][1]), COL[k], 1)
        cv2.line(img, (x0, sl["y"][1]), (x1, sl["y"][1]), COL[k], 1)
    crop = img[y0:y1, x0:x1].copy()
    head = np.zeros((60, crop.shape[1], 3), np.uint8)
    put = lambda t, yy, c: cv2.putText(head, t, (4, yy), cv2.FONT_HERSHEY_SIMPLEX, 0.42, c, 1)
    put(f"{f}  truth={' '.join(want)}", 15, (200, 200, 200))
    put(f"committed 983-1107 = {' '.join(a)}   LOST={' '.join(lost) or '-'}", 32, (120, 220, 120))
    put(f"trim 983-1075     = {' '.join(b)}   INVENTED={' '.join(inv_b) or '-'}", 48, (60, 60, 245))
    crop = cv2.resize(crop, None, fx=1.3, fy=1.3, interpolation=cv2.INTER_NEAREST)
    head = cv2.resize(head, (crop.shape[1], head.shape[0]), interpolation=cv2.INTER_NEAREST)
    panels.append(np.vstack([head, crop]))

cols = 4
ph, pw = panels[0].shape[0], max(p.shape[1] for p in panels)
panels = [cv2.resize(p, (pw, ph)) for p in panels]
blank = np.zeros((ph, pw, 3), np.uint8)
while len(panels) % cols:
    panels.append(blank)
grid = [np.hstack(panels[i:i + cols]) for i in range(0, len(panels), cols)]
out = os.path.join(RUNS, "trim_1075_hero.png")
cv2.imwrite(out, np.vstack(grid))
print(f"\nwrote {out}  ({len(panels)} frames in {len(grid)} rows; orange band = committed, cyan = trimmed)")
