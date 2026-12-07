"""Turn a raw corner patch into a scale/position-normalised canvas for stage 2.

The corner crop from a card box arrives at whatever size the card happened to be
(board cards ~95 px, opponent mini-cards ~30 px), so the same K of spades can look
completely different to a small CNN. This finds the two ink blobs in the crop — the
rank glyph (top) and the suit pip (below it) — and pastes each, centred in a square
cell of fixed size, into one tall canvas. Both stages (training and table_state.py)
build the same canvas, so what the classifier sees is scale-free.
"""
import cv2
import numpy as np

WHITE = (255, 255, 255)


def ink_mask(patch, gray_thresh=190, sat_thresh=90):
    """Pixels that are ink (dark or strongly coloured) rather than the white card face."""
    gray = cv2.cvtColor(patch, cv2.COLOR_BGR2GRAY)
    sat = cv2.cvtColor(patch, cv2.COLOR_BGR2HSV)[..., 1]
    m = ((gray < gray_thresh) | (sat > sat_thresh)).astype(np.uint8)
    return cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((2, 2), np.uint8))


def components(patch, min_area=6):
    m = ink_mask(patch)
    n, _, st, cent = cv2.connectedComponentsWithStats(m, 8)
    out = []
    for i in range(1, n):
        x, y, w, h, area = (int(v) for v in st[i])
        if area < min_area or w < 3 or h < 3:
            continue
        out.append({"x": x, "y": y, "w": w, "h": h, "area": area, "cy": float(cent[i][1])})
    return m, out


def _union(cs):
    x0 = min(c["x"] for c in cs)
    y0 = min(c["y"] for c in cs)
    x1 = max(c["x"] + c["w"] for c in cs)
    y1 = max(c["y"] + c["h"] for c in cs)
    return x0, y0, x1, y1


def rank_bbox(comps):
    """Topmost ink blob, plus any blob that shares its row (the second digit of a 10)."""
    if not comps:
        return None
    top = min(comps, key=lambda c: c["cy"])
    sel = [top]
    for c in comps:
        if c is top:
            continue
        ov = min(top["y"] + top["h"], c["y"] + c["h"]) - max(top["y"], c["y"])
        if ov > 0.45 * min(top["h"], c["h"]) and abs(c["cy"] - top["cy"]) < 0.7 * max(top["h"], c["h"]):
            sel.append(c)
    return _union(sel)


def suit_bbox(comps, rb):
    """Largest blob clearly below the rank glyph."""
    if not comps or rb is None:
        return None
    _, y0, _, y1 = rb
    cand = [c for c in comps if c["cy"] > y1 + 0.15 * (y1 - y0)]
    if not cand:
        cand = [c for c in comps if c["cy"] > (y0 + y1) / 2 + 0.2 * (y1 - y0)]
    if not cand:
        return None
    big = max(cand, key=lambda c: c["area"])
    return big["x"], big["y"], big["x"] + big["w"], big["y"] + big["h"]


def _pad_square(patch, box, cell, margin=4):
    """Crop box (+margin) and scale it so its longer side fills the cell, centred on white.

    Scaling to a fixed size (not just shrinking large blobs) matters: the same 7 of
    clubs arrives at 20 px or 45 px depending on which seat it sits in, and leaving
    that variance in place costs ~35 points of rank accuracy.
    """
    H, W = patch.shape[:2]
    x0, y0, x1, y1 = box
    x0, y0 = max(0, x0 - margin), max(0, y0 - margin)
    x1, y1 = min(W, x1 + margin), min(H, y1 + margin)
    crop = patch[y0:y1, x0:x1]
    if crop.size == 0:
        return np.full((cell, cell, 3), WHITE, np.uint8)
    ch, cw = crop.shape[:2]
    target = cell - 2 * margin
    sc = target / max(ch, cw)
    crop = cv2.resize(crop, (max(1, int(round(cw * sc))), max(1, int(round(ch * sc)))),
                      interpolation=cv2.INTER_LINEAR)
    ch, cw = crop.shape[:2]
    out = np.full((cell, cell, 3), WHITE, np.uint8)
    oy, ox = (cell - ch) // 2, (cell - cw) // 2
    out[oy:oy + ch, ox:ox + cw] = crop
    return out


def canvas(patch, cell=48, gap=8):
    """Normalised rank-over-suit canvas, plus what was found (used for debugging)."""
    comps = components(patch)[1]
    rb = rank_bbox(comps)
    sb = suit_bbox(comps, rb) if rb else None
    top = _pad_square(patch, rb, cell) if rb else np.full((cell, cell, 3), WHITE, np.uint8)
    bot = _pad_square(patch, sb, cell) if sb else np.full((cell, cell, 3), WHITE, np.uint8)
    out = np.concatenate([top, np.full((gap, cell, 3), WHITE, np.uint8), bot], 0)
    return cv2.cvtColor(out, cv2.COLOR_BGR2RGB), {"rank": rb, "suit": sb, "n_comps": len(comps)}
