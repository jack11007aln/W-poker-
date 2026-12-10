"""Read the yellow chip-stack numerals (seat stacks, hero stack) from the grids in
config/grids.json.

The pot line is white text on green and has its own reader (pot_ocr.py). Seat stacks are
a different thing: yellow numerals with a dark outline, over a dark seat panel, and they
use K/M suffixes and thousands separators. pot_ocr's glyph bank does not transfer to
them, so this module has its own colour mask and its own bank.

Fitting: config/stack_glyphs.json is built from crops whose text is already known from
the grid audit (tools/grids_check.py overlays, read by eye against the photos). Reading
then classifies each segmented glyph by nearest neighbour against that bank.

Run:  py -3 tools/stack_ocr.py --fit      (build the bank from labelled crops)
      py -3 tools/stack_ocr.py            (read every *stack grid from the photos)
"""
import argparse
import json
import os

import cv2
import numpy as np

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
GRIDS = os.path.join(BASE, "config", "grids.json")
BANKF = os.path.join(BASE, "config", "stack_glyphs.json")

# The photos live in runs/grid_audit under these names; canonical canvas is 744x1130.
CANON_W, CANON_H = 744, 1130

# yellow numerals. Measured inside the stack boxes (tools/stack_diag.py): hue 19-30,
# saturation only 40-115 (JPEG-compressed and antialiased, so far less saturated than the
# bright yellow they look like), value 116-240. A tighter mask keeps almost nothing.
YEL = (14, 34, 100), (45, 200, 255)

# Every reference box clips the digits by a few rows, so segmentation runs on a padded box.
PAD = (4, 6, 4, 6)     # left, top, right, bottom

# Labelled transcriptions, read from the grid-audit overlays:
#   seat_tl/seat_tr/seat_ml/seat_mr/hero_stack for each reference photo.
LABELS = {
    "p2_preflop.jpg": {
        "seat_tl_stack": "998K", "seat_tr_stack": "6.45M", "seat_ml_stack": "9.3M",
        "seat_mr_stack": "11.03M", "hero_stack": "1.37M",
    },
    "p1_showdown.jpg": {
        "seat_tl_stack": "2.19M", "seat_tr_stack": "6.45M", "seat_ml_stack": "9.02M",
        "seat_mr_stack": "4.81M", "hero_stack": "4.49M",
    },
    "p3_flop.jpg": {
        "seat_tl_stack": "996K", "seat_tr_stack": "6.23M", "seat_ml_stack": "9.08M",
        "seat_mr_stack": "10.91M", "hero_stack": "1.72M",
    },
}


def load(name):
    """Load a reference photo on the canonical 744x1130 canvas the grids are drawn in."""
    p = os.path.join(BASE, "runs", "grid_audit", name)
    img = cv2.imread(p)
    if img is None:
        return None
    if (img.shape[1], img.shape[0]) != (CANON_W, CANON_H):
        img = cv2.resize(img, (CANON_W, CANON_H), interpolation=cv2.INTER_AREA)
    return img


def grids():
    d = json.load(open(GRIDS, encoding="utf-8"))
    return {k: v for k, v in d.items() if not k.startswith("_")}


def mask(bgr):
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    m = cv2.inRange(hsv, YEL[0], YEL[1])
    return cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((2, 2), np.uint8))


def split_wide(blobs):
    """A digit sitting right next to a period has no gap between them, so one component
    can hold two glyphs. Split any blob much wider than the median digit at its
    lowest-density columns (the thin neck between glyphs)."""
    if not blobs:
        return blobs
    ws = sorted(b[1] - b[0] for b in blobs)
    dw = int(np.median(ws))
    out = []
    for gx0, gx1, glyph in blobs:
        w = gx1 - gx0
        k = int(round(w / dw)) if w > 1.55 * dw else 1
        if k < 2:
            out.append((gx0, gx1, glyph))
            continue
        colsum = glyph.sum(axis=0)
        cuts, used = [], []
        for _ in range(k - 1):
            # the quietest column that is not right next to an existing cut or an edge
            cand = [(colsum[c], c) for c in range(2, w - 2)
                    if all(abs(c - u) > max(2, dw // 4) for u in used)]
            if not cand:
                break
            _, c = min(cand)
            cuts.append(c)
            used.append(c)
        cuts.sort()
        edges = [0] + cuts + [w]
        for a, b in zip(edges, edges[1:]):
            if b - a < 2:
                continue
            out.append((gx0 + a, gx0 + b, glyph[:, a:b]))
    return out


def ink_cols(bgr, box):
    """Column-wise ink profile of the yellow mask inside a padded box.

    Connected components are too fragile here: JPEG and antialiasing break a single
    digit into 2-3 blobs, so 4 characters segment into 6-7 pieces. The column profile
    does not care about breaks inside a digit, only about the gaps between them.
    """
    x0, y0, x1, y1 = box
    pl, pt, pr, pb = PAD
    x0, y0 = max(0, x0 - pl), max(0, y0 - pt)
    x1 = min(bgr.shape[1], x1 + pr)
    y1 = min(bgr.shape[0], y1 + pb)
    m = mask(bgr[y0:y1, x0:x1])
    col = (m > 0).sum(axis=0)
    ink = np.flatnonzero(col > 0)
    if ink.size == 0:
        return None
    # The box catches more than the number: a chip icon, an avatar edge, JPEG specks.
    # Group columns into runs (gaps of <=4 columns belong to the same word, gaps wider
    # than that end it) and keep the run with the most ink, so the span is the number.
    groups, start, prev = [], int(ink[0]), int(ink[0])
    for c in ink[1:]:
        if c - prev > 4:
            groups.append((start, prev + 1))
            start = c
        prev = c
    groups.append((start, prev + 1))
    xa, xb = max(groups, key=lambda g: int(col[g[0]:g[1]].sum()))
    rows = (m[:, xa:xb] > 0).sum(axis=1)
    rink = np.flatnonzero(rows > 0)
    ya, yb = int(rink[0]), int(rink[-1]) + 1
    return x0, y0, (xa, xb), (ya, yb), m


def seg(bgr, box, weights):
    """Cut the ink band into len(weights) glyphs with the given relative widths.

    A period is about 0.4 the advance of a digit, so the layout is not uniform; weights
    carry that. Returns the same (x0, x1, glyph) tuples the rest of the module uses.
    """
    prof = ink_cols(bgr, box)
    if prof is None:
        return []
    x0, y0, (xa, xb), (ya, yb), m = prof
    total = float(sum(weights))
    span = xb - xa
    out, cur = [], xa
    # cumulative edges so rounding does not drift across the word
    acc, edges = 0.0, [xa]
    for w in weights:
        acc += w
        edges.append(xa + int(round(span * acc / total)))
    for a, b in zip(edges, edges[1:]):
        if b - a < 2:
            continue
        g = (m[ya:yb, a:b] > 0).astype(np.uint8) * 255
        out.append((x0 + a, x0 + b, g))
    return out


def weights_for(text):
    """Relative advance for each character of a transcription."""
    return [0.42 if ch in ".,:" else 1.0 for ch in text]


def glyphs(bgr, box, min_h=3):
    """Segment one stack box into glyphs, left to right.

    The box is padded first (PAD) because the reference crops clip the digits by a few
    rows, which splits glyphs and drops the ones touching the edge.

    Returns [(x0, x1, binarised crop)] sized to the box. The dark outline around the
    yellow numerals keeps neighbouring digits from touching, so connected components are
    enough; a comma or period is just a short component and is kept (min_h low).
    """
    x0, y0, x1, y1 = box
    pl, pt, pr, pb = PAD
    x0, y0 = max(0, x0 - pl), max(0, y0 - pt)
    x1 = min(bgr.shape[1], x1 + pr)
    y1 = min(bgr.shape[0], y1 + pb)
    sub = mask(bgr[y0:y1, x0:x1])
    n, lab, stats, _ = cv2.connectedComponentsWithStats(sub, 8)
    out = []
    for i in range(1, n):
        gx, gy, gw, gh, area = stats[i]
        if gh < min_h or gw < 2 or area < 6:
            continue
        if gh > 0.98 * (y1 - y0) and gw > 0.8 * (x1 - x0):
            continue                      # the whole box lit up: no glyph separation
        glyph = (lab[gy:gy + gh, gx:gx + gw] == i).astype(np.uint8) * 255
        out.append((x0 + gx, x0 + gx + gw, glyph))
    return split_wide(sorted(out, key=lambda g: g[0]))


def norm_glyph(g, h=22):
    """Scale a glyph to a fixed height for comparison, keeping aspect."""
    gh, gw = g.shape
    w = max(1, int(round(gw * h / gh)))
    return cv2.resize(g, (w, h), interpolation=cv2.INTER_AREA)


def encode(g):
    b = (norm_glyph(g) > 110)
    return "".join("1" if v else "0" for v in b.flatten())


def fit():
    """Build the glyph bank from the labelled crops."""
    bank = {}
    counts = {}
    adv = {}
    for name, per in LABELS.items():
        img = load(name)
        if img is None:
            print(f"skip {name}: not found")
            continue
        g = grids()
        for grid, text in per.items():
            b = g.get(grid)
            if not b:
                print(f"  ! no grid {grid}")
                continue
            box = (b["x0"], b["y0"], b["x1"], b["y1"])
            prof = ink_cols(img, box)
            if prof is None:
                print(f"  ~ {name} {grid}: no ink -- skipped")
                continue
            ink_h = prof[3][1] - prof[3][0]
            gl = seg(img, box, weights_for(text))
            if len(gl) != len(text):
                print(f"  ~ {name} {grid}: {len(gl)} segments vs label '{text}' -- skipped")
                continue
            for (ax, bx, gg), ch in zip(gl, text):
                bank.setdefault(ch, []).append(encode(gg))
                counts[ch] = counts.get(ch, 0) + 1
                # advance (em width) of this character relative to the text height, so a
                # reader can constrain where a glyph may start and end
                adv.setdefault(ch, []).append((bx - ax) / float(ink_h))
    # A single exemplar per character is fragile: the crop with the most ink is often the
    # most JPEG-smeared one. Keep the three most common-looking shapes and score max-of-k.
    proto = {}
    for ch, ex in bank.items():
        ex = sorted(set(ex), key=lambda s: -s.count("1"))
        proto[ch] = ex[:3]
    # These per-character numbers are only trustworthy in aggregate: the font is tabular,
    # so every digit shares one advance and a separator is roughly half of it. The spread
    # across digits (0.48 to 1.0) is measurement noise from clipping and stray ink, and
    # using it per-character lets a '7' claim twice the room of a '9'.
    dg = [v for ch, vs in adv.items() if ch.isdigit() for v in vs]
    sep = [v for ch, vs in adv.items() if ch in ".,:" for v in vs]
    unit = float(np.median(dg)) if dg else 0.55
    advm = {ch: unit for ch in adv}
    for ch in adv:
        if ch in ".,:":
            advm[ch] = float(np.median(sep)) if sep else unit * 0.45
    json.dump({"h": 22, "glyphs": proto, "adv": advm, "_counts": counts,
               "_fitted_from": {k: v for k, v in LABELS.items()}},
              open(BANKF, "w", encoding="utf-8"))
    print(f"bank -> {BANKF}: {len(proto)} glyphs, samples {counts}")
    print("advance (width/text-height):", {k: round(v, 3) for k, v in sorted(advm.items())})


def load_bank():
    d = json.load(open(BANKF, encoding="utf-8"))
    h = d["h"]
    proto = {}
    for ch, ex in d["glyphs"].items():
        if isinstance(ex, str):
            ex = [ex]
        # the bank stores 0/1 bits; the classifier compares against 0/255 glyph crops
        proto[ch] = [np.frombuffer(bytes(int(e) for e in s), dtype=np.uint8)
                     .reshape(h, -1) * 255 for s in ex]
    adv = d.get("adv") or {ch: 0.6 for ch in proto}
    return proto, adv, h


def classify(g, proto, h=22):
    q = norm_glyph(g, h)
    best, bs = None, -1.0
    for ch, p in proto.items():
        if p.shape[1] == q.shape[1]:
            a, b = (q > 110), (p > 110)
            inter = np.logical_and(a, b).sum()
            union = np.logical_or(a, b).sum()
            s = inter / union if union else 0.0
        else:
            w = min(p.shape[1], q.shape[1])
            a = cv2.resize(q, (w, h), interpolation=cv2.INTER_AREA) > 110
            b = cv2.resize(p, (w, h), interpolation=cv2.INTER_AREA) > 110
            inter = np.logical_and(a, b).sum()
            union = np.logical_or(a, b).sum()
            s = (inter / union if union else 0.0) * 0.92   # width mismatch penalty
        if s > bs:
            best, bs = ch, s
    return best, bs


def layouts(max_chars=7):
    """Candidate segment layouts for a stack number: n characters, with zero or one
    separator (every observed stack is of the form 998K / 6.45M / 11.03M, so at most one
    dot), and the separator is never the first or last character."""
    out = []
    for n in range(3, max_chars + 1):
        out.append([1.0] * n)
        for d in range(1, n - 1):
            w = [1.0] * n
            w[d] = 0.42
            out.append(w)
    return out


def score_span(g, p, h=22):
    """IoU between a candidate span and one glyph template, both at height h."""
    q = norm_glyph(g, h)
    q = cv2.resize(q, (p.shape[1], h), interpolation=cv2.INTER_AREA)
    a, b = (q > 110), (p > 110)
    union = np.logical_or(a, b).sum()
    return np.logical_and(a, b).sum() / union if union else 0.0


def dp_seg(bgr, box, proto, adv, h=22, tol=0.16, max_chars=7):
    """Find where the glyphs actually are by searching cut positions.

    Even splitting was wrong because the font is not uniform across characters, so
    columns drifted across digits. Instead: try every span, keep only spans whose width
    matches the measured advance of some character, score that span against that
    character's template, and take the chain of spans that tiles the ink band with the
    highest AVERAGE score. Average, not sum: with a sum, adding more spans always wins
    and a 4 character number reads as 14 tiny ones.
    """
    prof = ink_cols(bgr, box)
    if prof is None:
        return None
    x0, y0, (xa, xb), (ya, yb), m = prof
    th = yb - ya
    # dp[n][e] = (best total score covering xa..e with exactly n spans, backpointers)
    dp = [{xa: (0.0, None, None)} for _ in range(max_chars + 1)]
    for n in range(1, max_chars + 1):
        cur = dp[n]
        for e in range(xa + 2, xb + 2):
            best = (None, None, None)
            for s, (prev, _, _) in dp[n - 1].items():
                if e - s < 2:
                    continue
                g = (m[ya:yb, s:e] > 0).astype(np.uint8) * 255
                for ch, plist in proto.items():
                    want = adv.get(ch, 0.55) * th
                    if abs((e - s) - want) > tol * th:
                        continue
                    sc = prev + max(score_span(g, p, h) for p in plist)
                    if best[0] is None or sc > best[0]:
                        best = (sc, s, ch)
            if best[0] is not None:
                cur[e] = best
    best = None
    for n in range(3, max_chars + 1):
        ends = [e for e in dp[n] if abs(e - xb) <= 3]
        if not ends:
            continue
        e = max(ends, key=lambda e: dp[n][e][0] / n)
        mean = dp[n][e][0] / n
        if best is None or mean > best[0]:
            best = (mean, n, e)
    if best is None:
        return None
    mean, n, e = best
    spans = []
    while n >= 1:
        sc, s, ch = dp[n][e]
        spans.append((x0 + s, x0 + e, ch, sc - dp[n - 1][s][0]))
        e = s
        n -= 1
    return list(reversed(spans)), mean


def read_stack(bgr, box, proto, adv, h=22, min_score=0.45):
    """Read one stack box -> (text, ok). ok is False if any glyph was too unsure, so a
    blank never becomes a fabricated number."""
    res = dp_seg(bgr, box, proto, adv, h)
    if res is None:
        return "", False
    spans, mean = res
    text = "".join(ch for _, _, ch, _ in spans)
    ok = all(sc >= min_score for _, _, _, sc in spans) and mean >= min_score
    return text, ok


def parse_amount(text):
    """'11.03M' -> 11030000 ; '998K' -> 998000. None if it does not parse."""
    t = text.replace(",", "").strip()
    if not t or "?" in t:
        return None
    mult = 1
    if t[-1] in "KMkm":
        mult = 1000 if t[-1] in "Kk" else 1000000
        t = t[:-1]
    try:
        return int(round(float(t) * mult))
    except ValueError:
        return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fit", action="store_true", help="build the glyph bank from labelled crops")
    ap.add_argument("--photo", nargs="*", default=list(LABELS))
    args = ap.parse_args()
    if args.fit:
        fit()
        return
    if not os.path.isfile(BANKF):
        print("no bank yet -- run: py -3 tools/stack_ocr.py --fit")
        return
    proto, adv, h = load_bank()
    g = grids()
    for name in args.photo:
        img = load(name)
        if img is None:
            continue
        print(f"\n{name}")
        for grid in [k for k in g if "stack" in k]:
            b = g[grid]
            text, ok = read_stack(img, (b["x0"], b["y0"], b["x1"], b["y1"]), proto, adv, h)
            want = LABELS.get(name, {}).get(grid, "")
            amt = parse_amount(text)
            flag = "OK " if text == want else "BAD"
            print(f"  {flag} {grid:15s} '{text}' -> {amt}   (photo shows '{want}')")


if __name__ == "__main__":
    main()
