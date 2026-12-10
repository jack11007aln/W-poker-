"""Show the cards the reader did NOT detect: list them, then crop each frame so the miss is visible.

Re-reads the audited frames with the current config (so the list matches what is committed), then for every
frame with a missed card draws the slot windows over the band and prints truth vs read above the crop.
Montages go to runs/missed_hero.png and runs/missed_board.png.
"""
import collections
import json
import os
import subprocess
import sys

import cv2
import numpy as np

BASE = r"C:\Users\jacka\Documents\Strata\Workspace\poker"
TOOLS = os.path.join(BASE, "tools")
RAW = os.path.join(BASE, "dataset", "raw")
RUNS = os.path.join(BASE, "runs")
DIAG = os.path.join(RUNS, "table_state", "diag_final.json")

truth_all = json.load(open(os.path.join(BASE, "config", "audit_truth.json"), encoding="utf-8"))
audit = [k for k, v in truth_all.items() if not k.startswith("_") and not v.get("skip")]
print(f"audited frames: {len(audit)}", flush=True)

if "--reuse" in sys.argv:
    print(f"reusing {DIAG}", flush=True)
else:
    r = subprocess.run([sys.executable, os.path.join(TOOLS, "table_state.py"), *audit, "--json", DIAG],
                       cwd=TOOLS, capture_output=True, text=True)
    if not os.path.exists(DIAG):
        sys.exit(f"table_state failed: {r.stderr[-800:]}")
reads = {x["frame"]: x for x in json.load(open(DIAG, encoding="utf-8"))}

slots = json.load(open(os.path.join(BASE, "config", "slots.json"), encoding="utf-8"))
BAND = {"hero": (930, 1130, 380, 700), "board": (390, 600, 120, 620)}
rows = {"hero": [], "board": []}
tot = collections.Counter()
for f, t in truth_all.items():
    if f.startswith("_") or t.get("skip") or f not in reads:
        continue
    rec = reads[f]
    for role in ("hero", "board"):
        want, got = collections.Counter(t[role]), collections.Counter(rec[role])
        miss = list((want - got).elements())
        fp = list((got - want).elements())
        wrong = [x for x in fp if x[:-1] in {c[:-1] for c in want}]
        inv = [x for x in fp if x not in wrong]
        tot.update({"true": sum(want.values()), "ok": sum((got & want).values()),
                    "miss": len(miss), "inv": len(inv), "wrong": len(wrong)})
        if miss or inv or wrong:
            rows[role].append((f, sorted(want), sorted(got), miss, inv, wrong))

print(f"\ncards expected {tot['true']}: correct={tot['ok']} missed={tot['miss']} "
      f"invented={tot['inv']} wrong-suit/rank={tot['wrong']}\n")
for role in ("hero", "board"):
    print(f"--- {role}: {len(rows[role])} frames with a problem")
    for f, want, got, miss, inv, wrong in rows[role]:
        print(f"{f:22} missed={','.join(miss) or '-':<14} invented={','.join(inv) or '-':<12} "
              f"wrong={','.join(wrong) or '-':<10}\n{'':22} truth={','.join(want)}\n"
              f"{'':22} read  ={','.join(got)}")

for role in ("hero", "board"):
    items = rows[role]
    if not items:
        continue
    y0, y1, x0, x1 = BAND[role]
    panels, strip = [], y1 - y0 + 46
    for f, want, got, miss, inv, wrong in items:
        img = cv2.imread(os.path.join(RAW, f))
        if img is None:
            continue
        for sx in slots[role]["x"]:
            cv2.rectangle(img, (sx[0], slots[role]["y"][0]), (sx[1] - 1, slots[role]["y"][1]), (255, 120, 0), 1)
        crop = img[y0:y1, x0:x1].copy()
        head = np.zeros((46, crop.shape[1], 3), np.uint8)
        cv2.putText(head, f"{f}  truth={' '.join(want)}", (4, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (200, 200, 200), 1)
        cv2.putText(head, f"read={' '.join(got)}", (4, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (120, 220, 120), 1)
        cv2.putText(head, f"MISSED={' '.join(miss) or '-'}  INVENTED={' '.join(inv) or '-'}",
                    (4, 43), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (60, 60, 245), 1)
        crop = cv2.resize(crop, None, fx=1.3, fy=1.3, interpolation=cv2.INTER_NEAREST)
        head = cv2.resize(head, (crop.shape[1], head.shape[0]), interpolation=cv2.INTER_NEAREST)
        panels.append(np.vstack([head, crop]))
    cols = 4
    ph, pw = panels[0].shape[0], max(p.shape[1] for p in panels)
    panels = [cv2.resize(p, (pw, ph)) for p in panels]      # uniform tiles, so rows stack cleanly
    blank = np.zeros((ph, pw, 3), np.uint8)
    while len(panels) % cols:
        panels.append(blank)
    grid = [np.hstack(panels[i:i + cols]) for i in range(0, len(panels), cols)]
    out = os.path.join(RUNS, f"missed_{role}.png")
    cv2.imwrite(out, np.vstack(grid))
    print(f"\nwrote {out}  ({len(rows[role])} frames in {len(grid)} rows)")
