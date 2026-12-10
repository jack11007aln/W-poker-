"""Would pixel colour beat the glyph template for suits?

The client paints h/d red and c/s black, so the red/black half of the suit decision should be recoverable
straight from pixels. This compares two suit-colour sources against the labelled truth over the audited
frames: the template matcher's own output, and the raw ink colour of the index corner.
Reported as card counts (multiset intersection per frame), because slot order and truth order differ.
"""
import collections
import json
import os

import numpy as np
from PIL import Image

BASE = r"C:\Users\jacka\Documents\Strata\Workspace\poker"
RAW = os.path.join(BASE, "dataset", "raw")
RUNS = os.path.join(BASE, "runs")
RED = set("hd")
BLACK = set("cs")

slots = json.load(open(os.path.join(BASE, "config", "slots.json"), encoding="utf-8"))["hero"]
truth = {k: v for k, v in json.load(open(os.path.join(BASE, "config", "audit_truth.json"), encoding="utf-8")).items()
         if not k.startswith("_") and not v.get("skip")}
reads = {x["frame"]: x for x in json.load(open(os.path.join(RUNS, "ab_committed.json"), encoding="utf-8"))}

frames = [f for f in sorted(truth) if f in reads and truth[f]["hero"]]
print(f"frames with labelled hero cards: {len(frames)}")

tot = collections.Counter()
disagree = []
for f in frames:
    a = np.asarray(Image.open(os.path.join(RAW, f)).convert("RGB")).astype(np.int16)
    y0, y1 = slots["y"]
    cw = slots["card_w"]
    pix = []
    for sx in slots["x"]:
        cx0, cy0, cx1, cy1 = (int(sx[0] + 0.05 * cw), int(y0 + 0.05 * (y1 - y0)),
                              int(sx[0] + 0.45 * cw), int(y0 + 0.45 * (y1 - y0)))
        p = a[cy0:cy1, cx0:cx1]
        r, g, b = p[:, :, 0], p[:, :, 1], p[:, :, 2]
        red_ink = ((r - g > 45) & (r - b > 25) & (r > 120)).sum()
        dark_ink = (p.max(axis=2) < 110).sum()
        pix.append("R" if red_ink > dark_ink * 1.3 else ("B" if dark_ink > 6 else "?"))
    want = collections.Counter("R" if c[-1] in RED else "B" for c in truth[f]["hero"])
    got = collections.Counter("R" if c[-1] in RED else ("B" if c[-1] in BLACK else "?")
                              for c in reads[f]["hero"])
    gotp = collections.Counter(pix)
    n = sum(want.values())
    tot.update({"cards": n, "template_ok": sum((got & want).values()), "pixel_ok": sum((gotp & want).values()),
                "pixel_known": sum((gotp - collections.Counter(["?"])).values()),
                "both_ok": sum((got & gotp & want).values()),
                "pixel_fixes": sum((gotp & want).values()) - sum((got & gotp & want).values())})
    if sum((gotp & want).values()) > sum((got & want).values()):
        disagree.append((f, "".join(sorted(want.elements())), "".join(sorted(got.elements())),
                         "".join(sorted(gotp.elements()))))

print(f"\nlabelled hero cards: {tot['cards']}")
print(f"suit COLOUR right — template matcher: {tot['template_ok']}/{tot['cards']} "
      f"({tot['template_ok']/tot['cards']:.3f})")
print(f"suit COLOUR right — raw pixel ink:    {tot['pixel_ok']}/{tot['cards']} "
      f"({tot['pixel_ok']/tot['cards']:.3f})   (pixels had no opinion on "
      f"{tot['cards'] - tot['pixel_known']} cards)")
print(f"frames where pixels would have fixed the template: {len(disagree)}")
for row in disagree[:15]:
    print(f"  {row[0]:22} truth R/B={row[1]}  template={row[2]}  pixels={row[3]}")
