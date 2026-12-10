"""Measure a trained OCR engine on the 'Pot: <value>' line against 19 labelled frames.

Same question as stack_read.py asked for seat stacks: can a trained engine beat the
in-house glyph bank, measured rather than assumed. The bank (config/pot_glyphs.json)
decodes 18 of the 19 frames in _pot_bank.TRUTH.

Run: py -3 tools/pot_read.py
"""
import argparse
import json
import os
import sys

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import stack_read as sr
import stack_ocr as so

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RAW = os.path.join(ROOT, "dataset", "raw")

# Same crop the in-house reader uses: right of the 'Pot:' label, inside the text row.
SLOTS = json.load(open(os.path.join(ROOT, "config", "slots.json")))
P = SLOTS["pot"]
Y0, Y1 = int(P["y"][0]), int(P["y"][1])
X0, X1 = 322, 560

# copied from _pot_bank.TRUTH so the two readers are scored on identical labels
TRUTH = {
    "vid_t00190.jpg": "90,000", "vid_t00410.jpg": "40,000", "vid_t00590.jpg": "330K",
    "vid_t00760.jpg": "256K", "vid_t00940.jpg": "38,000", "vid_t01110.jpg": "960K",
    "vid_t01320.jpg": "58,000", "vid_t01530.jpg": "4.78M", "vid_t01710.jpg": "58,000",
    "vid_t01890.jpg": "66,000", "vid_t02071.jpg": "1.32M", "vid_t02251.jpg": "6,000",
    "vid_t02461.jpg": "528K", "vid_t02661.jpg": "1.22M", "vid_t02831.jpg": "1.05M",
    "vid_t03001.jpg": "320K", "vid_t03201.jpg": "260K", "vid_t03411.jpg": "450K",
    "vid_t03601.jpg": "720K",
}


def read_pot(img):
    crop = img[Y0:Y1, X0:X1]
    if crop.size == 0:
        return {"ok": False, "why": "empty band"}
    cands = sr.candidates(crop, scales=(1, 3, 4, 5))
    if not cands:
        return {"ok": False, "why": "ocr found nothing"}
    txt, amt, conf, raw = sr.best_amount(cands)
    if txt is None:
        return {"ok": False, "why": "no parsable amount", "raw": raw}
    return {"ok": True, "text": txt, "amount": amt, "conf": conf, "raw": raw}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--verbose", action="store_true")
    a = ap.parse_args()
    n = hit = amt_hit = 0
    for name, want in TRUTH.items():
        p = os.path.join(RAW, name)
        if not os.path.exists(p):
            print(f"  missing {name}")
            continue
        img = cv2.imread(p, cv2.IMREAD_COLOR)
        r = read_pot(img)
        n += 1
        ok = r.get("text") == want
        aok = r.get("amount") == so.parse_amount(want)
        hit += ok
        amt_hit += aok
        if aok and not ok:
            print(f"  ~$ {name} want {want:8s} got {r.get('text')!r:10s} "
                  f"-> {r.get('amount')} (amount right, text differs)")
        elif not aok:
            print(f"  BAD {name} want {want:8s} got {r.get('text')!r:10s} "
                  f"-> {r.get('amount')}   {r.get('why') or ''} raw={r.get('raw')!r}")
        elif a.verbose:
            print(f"  OK  {name} {want} conf={r['conf']:.2f}")
    print(f"\ntext exact   {hit}/{n} = {100*hit/n:.1f}%")
    print(f"amount right {amt_hit}/{n} = {100*amt_hit/n:.1f}%")


if __name__ == "__main__":
    main()
