"""Read the yellow stack numerals with a trained OCR engine, on a tight ink crop, and
accept the result only if it parses as a stack amount.

Why this shape, measured rather than assumed:
  * the in-house template matcher gets 0/15 with glyph margins <=0.12 (stack_eval.py);
    RapidOCR gets 8/15 on raw grid crops (ocr_eval.py);
  * the misses are structured, not random: 'PP998K' and 'PP2.19M2' are the number read
    together with the chip icon and flag beside it, '.45M6' is a crop that cut the number
    short, and '902M' dropped a decimal point. So the wins come from cropping to the
    yellow ink span (stack_ocr.ink_cols) instead of the grid box, and from only accepting
    a reading that matches the stack grammar.

A reading that does not parse is returned as ok=False with the raw text kept: a blank is
honest, a plausible-looking wrong stack is not.

Run: py -3 tools/stack_read.py            (measure against the 15 labelled stacks)
     py -3 tools/stack_read.py --demo     (print one photo's seats)
"""
import argparse
import os
import re
import sys

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import stack_ocr as so

try:
    from rapidocr_onnxruntime import RapidOCR
except ImportError:                                        # pragma: no cover
    RapidOCR = None

_ENGINE = None

# A stack amount: 998K | 6.45M | 11.03M | 1,320,000. The suffix is required for the
# abbreviated form and the separator, if present, must sit between digits.
AMOUNT = re.compile(r"^\d{1,3}(?:[.,]\d{1,3})*(?:[KMkm])?$")
# A run of digits with an optional single suffix, as OCR writes it.
TOKEN = re.compile(r"\d[\d.,]{0,8}[KMkm]?")


def engine():
    global _ENGINE
    if _ENGINE is None:
        if RapidOCR is None:
            raise SystemExit("rapidocr-onnxruntime is not installed: "
                             "py -m pip install rapidocr-onnxruntime")
        _ENGINE = RapidOCR()
    return _ENGINE


def tight_crop(img, box, pad=2):
    """Crop to the padded grid box.

    Tried and rejected: cropping to the yellow-ink span instead. The yellow mask misses
    thin antialiased strokes, so ink_cols' run grouping returns a fragment of the number
    and accuracy fell from 8/15 to 1/15 (readings like '3' for '11.03M'). The unwanted
    neighbours ('PP' from the chip icon, the flag) are removed by the grammar filter in
    best_amount instead of by the crop.
    """
    x0, y0, x1, y1 = box
    pl, pt, pr, pb = so.PAD
    h, w = img.shape[:2]
    a, b = max(0, x0 - pl), max(0, y0 - pt)
    c, d = min(w, x1 + pr), min(h, y1 + pb)
    if c - a < 6 or d - b < 6:
        return None
    return img[b:d, a:c]


def candidates(crop, scales=(1, 2, 3, 4)):
    """OCR the crop at several scales, in three polarities; yields (text, conf).

    The yellow-mask polarity is the one that fixes truncation, and it was measured, not
    assumed (tools/trunc_diag.py, 091244): on the raw crop RapidOCR splits '942,440' into
    '942,' + ',440' and on the inverted crop into '942,' + '440', so no candidate contains
    the whole number; on the yellow-ink mask it returns '942,440' as one line at conf 1.0
    at every scale 1-4. Removing the dark seat panel and the chip art from the image is
    what stops the line segmenter from cutting the number.
    """
    eng = engine()
    yel = cv2.cvtColor(
        cv2.inRange(cv2.cvtColor(crop, cv2.COLOR_BGR2HSV), so.YEL[0], so.YEL[1]),
        cv2.COLOR_GRAY2BGR)
    out = []
    for s in scales:
        for base in (crop, yel):
            im = base if s == 1 else cv2.resize(base, None, fx=s, fy=s,
                                                interpolation=cv2.INTER_CUBIC)
            for x in (im, cv2.cvtColor(255 - im, cv2.COLOR_BGR2GRAY)):
                res, _ = eng(x)
                for r in res or []:
                    out.append((r[1], float(r[2])))
    return out


def best_amount(cands):
    """Pick the longest valid stack amount, confidence as tie-break.

    Confidence alone is the wrong key: a lone '6' from '6.45M' scores 1.00, so picking the
    most confident token throws away the rest of the number. Length is evidence - a
    5-character amount is a much less likely accident than a 1-character one - so it leads
    and confidence only breaks ties between same-length readings.

    Returns (text, amount, conf, raw_best).
    """
    best = None            # (length, has_suffix, conf, text, amount)
    best_raw, best_raw_conf = "", 0.0
    for txt, conf in cands:
        if conf > best_raw_conf:
            best_raw, best_raw_conf = txt, conf
        for m in TOKEN.finditer(txt):
            t = m.group(0)
            if not AMOUNT.match(t):
                continue
            # Minimum length. Rejected as too short used to be any token under 3 chars,
            # which discarded legitimate amounts: verified on
            # runs/full_audit/wide_Screenshot 2026-12-10 091351.png that seat_ml's stack
            # line really reads "1M" - PPPoker abbreviates to a single digit when the stack
            # is a round million. A digit plus a K/M suffix is a complete amount; a bare
            # 1-2 digit run without a suffix is not (that is a fragment of a longer number).
            if len(t) < 2 or (len(t) == 2 and t[-1] not in "KMkm"):
                continue
            amt = so.parse_amount(t)
            if amt is None:
                continue
            key = (len(t), 1 if t[-1] in "KMkm" else 0, conf)
            if best is None or key > best[0]:
                best = (key, t, amt, conf)
    if best is None:
        return None, None, None, best_raw
    _, t, amt, conf = best
    return t, amt, conf, best_raw


MIN_INK = 40      # yellow pixels a stack line must have in the box to be read at all


def ink_in_box(img, box):
    """Yellow-ink pixel count inside the (padded) box.

    The abstain gate. Measured failure it prevents: the old hero_stack box landed on the
    hero *nickname* 'pp140...' and returned '140' with conf 1.00, and seat grids in
    091326/091351 returned raw 'bet' / '1M' from a neighbouring action label. Those boxes
    contain no stack numerals at all, so the honest answer is 'no stack line here' rather
    than whatever text happens to be nearby. RapidOCR will happily read any text it is
    shown, so the gate has to be on the presence of stack-coloured ink, not on the reading.
    """
    x0, y0, x1, y1 = box
    pl, pt, pr, pb = so.PAD
    h, w = img.shape[:2]
    a, b = max(0, x0 - pl), max(0, y0 - pt)
    c, d = min(w, x1 + pr), min(h, y1 + pb)
    if c - a < 6 or d - b < 6:
        return 0
    hsv = cv2.cvtColor(img[b:d, a:c], cv2.COLOR_BGR2HSV)
    return int((cv2.inRange(hsv, so.YEL[0], so.YEL[1]) > 0).sum())


def read(img, box):
    """One stack box -> dict(text, amount, conf, raw, ok). Never a guessed number."""
    ink = ink_in_box(img, box)
    if ink < MIN_INK:
        return {"ok": False, "why": f"no stack line in this grid (yellow ink {ink} < "
                                    f"{MIN_INK})", "text": None, "amount": None,
                "raw": None, "conf": None, "ink": ink}
    crop = tight_crop(img, box)
    if crop is None:
        return {"ok": False, "why": "no yellow ink in box", "text": None,
                "amount": None, "raw": None, "conf": None, "ink": ink}
    cands = candidates(crop)
    if not cands:
        return {"ok": False, "why": "ocr found nothing", "text": None,
                "amount": None, "raw": None, "conf": None, "ink": ink}
    txt, amt, conf, raw = best_amount(cands)
    if txt is None:
        return {"ok": False, "why": "reading does not parse as an amount",
                "text": None, "amount": None, "raw": raw, "conf": None, "ink": ink}
    return {"ok": True, "text": txt, "amount": amt, "conf": conf, "raw": raw, "ink": ink}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--demo", action="store_true")
    a = ap.parse_args()
    G = so.grids()
    n = hit = hit_amt = 0
    results = []
    for name, per in so.LABELS.items():
        img = so.load(name)
        print(f"\n{name}")
        for grid, want in per.items():
            b = G[grid]
            r = read(img, (b["x0"], b["y0"], b["x1"], b["y1"]))
            n += 1
            ok = r.get("text") == want
            hit += ok
            results.append((grid, ok))
            want_amt = so.parse_amount(want)
            amt_ok = r.get("amount") == want_amt
            hit_amt += amt_ok
            flag = "OK " if ok else ("~$ " if amt_ok else "BAD")
            extra = (f"conf={r['conf']:.2f} raw={r['raw']!r}" if r.get("ok")
                     else r.get("why") + (f" raw={r['raw']!r}" if r.get("raw") else ""))
            print(f"  {flag} {grid:15s} want {want:9s} got {str(r.get('text'))!r:10s} "
                  f"-> {r.get('amount')}   {extra}")
    print(f"\nexact text  {hit}/{n} = {100*hit/n:.1f}%")
    print(f"amount right {hit_amt}/{n} = {100*hit_amt/n:.1f}%")
    # The hero row is sliced off the bottom of all three photos (see
    # runs/grid_audit/heroclip_*.jpg), so its 'labels' are transcriptions of half-glyphs -
    # one of them, p1 's "4.49M", is wrong: the crop shows 4.18M. Those three fields are
    # not a fair part of the score, so they are counted separately.
    hn = sum(1 for r in results if "hero" in r[0])
    hh = sum(1 for r in results if "hero" in r[0] and r[1])
    print(f"excluding hero (digits not fully present in the photos): "
          f"{hit-hh}/{n-hn} = {100*(hit-hh)/max(1, n-hn):.1f}%")


if __name__ == "__main__":
    main()
