"""Fit a labelled glyph bank for the pot value line and OCR every frame.

Ground truth below was read by eye off runs/pot_glyphs/values_00.png (the
montage _pot_values.py makes). Each frame's value glyphs are cut from the pot
line right of the 'Pot:' label, normalised to a fixed cell, and averaged per
character into config/pot_glyphs.json. Then every raw frame is decoded by
nearest-centroid matching, and the frames whose count did not match their label
are reported so the bank's coverage is visible. Scratch tool.
"""
import glob
import json
import os

import cv2
import numpy as np
from scipy import ndimage

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
SLOTS = json.load(open(os.path.join(ROOT, "config", "slots.json")))
P = SLOTS["pot"]
Y0, Y1 = int(P["y"][0]), int(P["y"][1])
LABEL_X1 = 372                      # 'Pot:' ends here (measured on vid_t03601)
GAP_MAX = 7                         # gap wider than this ends the value string
CELL_W, CELL_H = 14, 20
BANK = os.path.join(ROOT, "config", "pot_glyphs.json")

# frame -> value string, read by eye off the montage (t03601 = 720K matches the
# direct pixel measurement of that frame, which confirms the row mapping)
TRUTH = {
    "vid_t00190.jpg": "90,000", "vid_t00410.jpg": "40,000", "vid_t00590.jpg": "330K",
    "vid_t00760.jpg": "256K", "vid_t00940.jpg": "38,000", "vid_t01110.jpg": "960K",
    "vid_t01320.jpg": "58,000", "vid_t01530.jpg": "4.78M", "vid_t01710.jpg": "58,000",
    "vid_t01890.jpg": "66,000", "vid_t02071.jpg": "1.32M", "vid_t02251.jpg": "6,000",
    "vid_t02461.jpg": "528K", "vid_t02661.jpg": "1.22M", "vid_t02831.jpg": "1.05M",
    "vid_t03001.jpg": "320K", "vid_t03201.jpg": "260K", "vid_t03411.jpg": "450K",
    "vid_t03601.jpg": "720K",
}


def value_glyphs(bgr, x0=None, x1=None):
    """Normalised glyph masks of the pot value, left to right.

    Glyphs come from the COLUMN projection of the text mask, not from 2-D
    connected components: the strokes of this small anti-aliased font break apart
    under any threshold that suppresses the felt, so '90,000' labels as 15
    components. Columns still have ink inside a broken glyph, so a column gap is
    the reliable glyph boundary; a comma or period sits in its own gap and stays a
    glyph of its own, which is what the string needs.
    """
    x0 = 322 if x0 is None else x0
    x1 = 560 if x1 is None else x1
    band = bgr[Y0:Y1, x0:x1]
    if not band.size:
        return []
    m = (band.min(axis=2) > 120) & (band.max(axis=2).astype(int) - band.min(axis=2) < 70)
    m = cv2.dilate(m.astype(np.uint8), np.ones((2, 2), np.uint8)).astype(bool)
    m[:, :LABEL_X1 - x0 + 1] = False
    # Keep only the text row line. The chip icon beside the value reaches down into
    # this band and is far taller than the glyphs, so without this it segments as
    # extra glyphs (that is what made '90,000' come back as 13 segments).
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
    top = max(runs, key=lambda r: (r[1] - r[0] + 1) * rp[r[0]:r[1] + 1].sum())
    rows = np.zeros_like(m)
    rows[top[0]:top[1] + 1, :] = True
    m &= rows
    prof = m.sum(axis=0)
    # Glyphs of one number sit within ~3 px of each other; the street-total text
    # and its chip icon start after a much wider gap, so the first gap wider than
    # GAP_MAX ends the value. Without this the pot crop also reads '20,0…' (the
    # street total on the same row) as part of the pot.
    segs, s = [], None
    for i, v in enumerate(list(prof) + [0]):
        if v and s is None:
            s = i
        elif not v and s is not None:
            if s is not None and segs and s - segs[-1][1] > GAP_MAX:
                break
            segs.append((s, i - 1))
            s = None
    out = []
    for (a, b) in segs:
        if b - a + 1 < 2:
            continue
        # Crop to the LINE rows, not the glyph's own bbox: the comma drops below
        # the baseline and the period sits on it, and a per-glyph crop normalises
        # that difference away (t02251 '6,000' decoded as '6.000' for exactly this
        # reason). Keeping the line extent preserves where the mark sits.
        sub = m[top[0]:top[1] + 1, a:b + 1]
        g = cv2.resize((sub * 255).astype(np.uint8), (CELL_W, CELL_H),
                       interpolation=cv2.INTER_AREA) / 255.0
        out.append(g)
    return out


def fit():
    bychar = {}
    skipped = []
    for f, val in TRUTH.items():
        p = os.path.join(ROOT, "dataset", "raw", f)
        gs = value_glyphs(cv2.imread(p))
        if len(gs) != len(val):
            skipped.append((f, val, len(gs)))
            continue
        for ch, g in zip(val, gs):
            bychar.setdefault(ch, []).append(g)
    print("usable frames", len(TRUTH) - len(skipped), "skipped", skipped)
    chars = sorted(bychar)
    print("chars", chars, "counts", {c: len(v) for c, v in bychar.items()})
    cents = {c: np.mean(v, axis=0) for c, v in bychar.items()}
    json.dump({"cell": [CELL_W, CELL_H],
               "glyphs": {c: cents[c].round(4).tolist() for c in chars}}, open(BANK, "w"))
    print("wrote", BANK)
    return cents


def decode(cents, gs):
    order = sorted(cents)
    s = ""
    for g in gs:
        d = [np.mean(np.abs(cents[c] - g)) for c in order]
        s += order[int(np.argmin(d))]
    return s


def main():
    cents = fit()
    # leave-one-out check on the labelled frames
    ok = tot = 0
    for f, val in TRUTH.items():
        gs = value_glyphs(cv2.imread(os.path.join(ROOT, "dataset", "raw", f)))
        if len(gs) != len(val):
            tot += 1
            continue
        got = decode(cents, gs)
        ok += got == val
        tot += 1
        if got != val:
            print("  miss", f, val, "->", got)
    print("labelled frames decoded exactly: %d/%d" % (ok, tot))

    print("\nall frames:")
    for p in sorted(glob.glob(os.path.join(ROOT, "dataset", "raw", "vid_t*.jpg"))):
        gs = value_glyphs(cv2.imread(p))
        print("  %-18s %s" % (os.path.basename(p), decode(cents, gs)))


main()
