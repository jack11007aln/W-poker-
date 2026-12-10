"""Read the pot amount the client prints at centre screen: 'Pot: <value>'.

The value is small white text on green felt, so the mask is bright-and-neutral
pixels; glyphs come from the COLUMN projection of that mask (the strokes of this
anti-aliased font break apart under any threshold that suppresses the felt, so
2-D connected components split one digit into pieces), the run of glyphs is
truncated at the first wide gap (the street total and its chip icon sit on the
same row further right), and each glyph is cropped to the LINE rows so a comma
staying below the baseline is not normalised away against a period.

Characters are matched against config/pot_glyphs.json, the mean glyph mask per
character fitted by _pot_bank.py from frames whose amount was read by eye. On the
19 labelled frames that bank decodes 18 exactly (one 6 read as 5).

Run:  py -3 tools/pot_ocr.py [image.jpg ...]
"""
import json
import os

import cv2
import numpy as np

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CELL = (14, 20)


def load_bank(path=None):
    p = path or os.path.join(BASE, "config", "pot_glyphs.json")
    if not os.path.exists(p):
        return None
    d = json.load(open(p))
    return {c: np.array(v, dtype=np.float64) for c, v in d["glyphs"].items()}


def value_glyphs(bgr, slot, label_x1=372, gap_max=7, x0=322, x1=560):
    """Normalised glyph masks of the pot value, left to right, or [] if no line."""
    y0, y1 = int(slot["y"][0]), int(slot["y"][1])
    band = bgr[y0:y1, x0:x1]
    if not band.size:
        return []
    m = (band.min(axis=2) > 120) & (band.max(axis=2).astype(int) - band.min(axis=2) < 70)
    m = cv2.dilate(m.astype(np.uint8), np.ones((2, 2), np.uint8)).astype(bool)
    m[:, :label_x1 - x0 + 1] = False
    rp = m.sum(axis=1)
    if rp.max() == 0:
        return []
    keep = rp > 0.3 * rp.max()
    runs, s = [], None
    for i, v in enumerate(list(keep) + [False]):
        if v and s is None:
            s = i
        elif not v and s is not None:
            runs.append((s, i - 1))
            s = None
    if not runs:
        return []
    top = max(runs, key=lambda r: (r[1] - r[0] + 1) * rp[r[0]:r[1] + 1].sum())
    rows = np.zeros_like(m)
    rows[top[0]:top[1] + 1, :] = True
    m &= rows
    prof = m.sum(axis=0)
    segs, s = [], None
    for i, v in enumerate(list(prof) + [0]):
        if v and s is None:
            s = i
        elif not v and s is not None:
            if segs and s - segs[-1][1] > gap_max:
                break
            segs.append((s, i - 1))
            s = None
    out = []
    for (a, b) in segs:
        if b - a + 1 < 2:
            continue
        sub = m[top[0]:top[1] + 1, a:b + 1]
        out.append(cv2.resize((sub * 255).astype(np.uint8), CELL,
                              interpolation=cv2.INTER_AREA) / 255.0)
    return out


def read_pot(bgr, slot, bank):
    """Decode the pot line. Returns None with no line, or a dict.

    'text' is the raw glyph string (digits, comma, period, K, M). 'amount' is that
    string as an integer chip count, or None if it does not parse: the client writes
    '1.32M' for 1,320,000 and '90,000' for 90000, and a partial read parses to
    nothing, which is the honest answer rather than a guessed number.
    """
    if bank is None:
        return None
    gs = value_glyphs(bgr, slot)
    if not gs:
        return None
    order = sorted(bank)
    text = ""
    conf = []
    for g in gs:
        d = [np.mean(np.abs(bank[c] - g)) for c in order]
        j = int(np.argmin(d))
        text += order[j]
        conf.append(1.0 - min(1.0, d[j] / 0.25))
    return {"text": text, "amount": parse_amount(text),
            "glyphs": len(gs), "conf": round(float(np.mean(conf)), 3)}


def parse_amount(text):
    t = text.strip()
    mult = 1
    if t[-1:] in ("K", "M"):
        mult = 1000 if t[-1] == "K" else 1000000
        t = t[:-1]
    neg = t.startswith("-")
    t = t.replace(",", "").lstrip("-")
    if not t or not t.replace(".", "", 1).isdigit():
        return None
    try:
        v = float(t) * mult
    except ValueError:
        return None
    return int(-v if neg else v)


if __name__ == "__main__":
    import argparse
    import sys
    ap = argparse.ArgumentParser()
    ap.add_argument("images", nargs="*")
    a = ap.parse_args()
    slots = json.load(open(os.path.join(BASE, "config", "slots.json")))
    bank = load_bank()
    for p in a.images:
        print(os.path.basename(p), read_pot(cv2.imread(p), slots["pot"], bank))
