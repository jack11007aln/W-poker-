"""Draw every slot/candidate grid on a frame so alignment is checked, not assumed.

slots.json was fitted for board, hero and pot only. The other numbers the live build
needs (per-seat stacks, street total, hero stack, action timer) have no slot yet, and
overlapping or off-by-a-few-rows boxes are silent failures: the reader returns *something*
either way. This writes an annotated frame so each box can be looked at, and prints what
pot_ocr actually decodes inside each numeric candidate.

Run:  py -3 tools/slot_audit.py [frame]
Output: runs/slot_audit/<frame>_audit.png
"""
import json
import os
import sys

import cv2

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import pot_ocr  # noqa: E402

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# Candidate regions in the 744x1130 crop, read off the annotated image
# (runs/slot_audit/vid_t03601_audit.png) rather than guessed: the first pass had
# stack_seat_right_top at y=230-268, which is the 'Check' button, while the actual
# '7.98M' stack text sits at y=422-448.
CANDIDATES = {
    "street_total": (300, 348, 395, 382),        # '440K' beside the chip icon: chips on the current street
    "pot": (326, 391, 470, 410),                # the confirmed 'Pot: 720K' line
    "hero_street_total": (325, 910, 420, 940),  # '280K' beside the chip icon above hero: hero's committed chips
    "stack_villain_right_top": (518, 420, 596, 450),   # '7.98M'
    "stack_villain_left": (28, 790, 116, 822),         # '11.48M'
    "stack_villain_right": (618, 790, 706, 822),       # '8.76M'
    "hero_stack": (252, 1060, 286, 1090),              # '0' under the ALL-IN badge
    "hero_timer": (100, 1086, 170, 1110),              # '23:08' bottom-left
}


def main():
    frame = sys.argv[1] if len(sys.argv) > 1 else "vid_t03601.jpg"
    p = frame if os.path.isabs(frame) else os.path.join(BASE, "dataset", "raw", frame)
    im = cv2.imread(p)
    if im is None:
        sys.exit(f"no such frame: {p}")
    with open(os.path.join(BASE, "config", "slots.json"), encoding="utf-8") as fh:
        slots = {k: v for k, v in json.load(fh).items() if not k.startswith("_")}
    bank = pot_ocr.load_bank()

    for name, s in slots.items():
        y0, y1 = s["y"]
        for x in s["x"]:
            cv2.rectangle(im, (x[0], y0), (x[1], y1), (0, 200, 0), 1)
            cv2.putText(im, name, (x[0], max(12, y0 - 3)), cv2.FONT_HERSHEY_SIMPLEX, 0.35, (0, 200, 0), 1)

    out_dir = os.path.join(BASE, "runs", "slot_audit")
    os.makedirs(out_dir, exist_ok=True)
    print("numeric candidates:")
    for name, (x0, y0, x1, y1) in CANDIDATES.items():
        cv2.rectangle(im, (x0, y0), (x1, y1), (0, 0, 255), 1)
        cv2.putText(im, name, (x0, max(12, y0 - 3)), cv2.FONT_HERSHEY_SIMPLEX, 0.35, (0, 0, 255), 1)
        r = pot_ocr.read_pot(im[y0:y1, :], {"y": [0, y1 - y0], "x": [[0, im.shape[1]]]}, bank)
        if r is None:
            print(f"  {name:22s} box={x0},{y0},{x1},{y1}  no glyphs found")
            continue
        print(f"  {name:22s} box={x0},{y0},{x1},{y1}  glyphs={r['glyphs']} text={r['text']!r} conf={r['conf']}")

    stem = os.path.splitext(os.path.basename(frame))[0]
    png = os.path.join(out_dir, stem + "_audit.png")
    cv2.imwrite(png, im)
    print("->", png)


if __name__ == "__main__":
    main()
