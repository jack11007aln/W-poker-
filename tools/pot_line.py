"""Read the pot line as a reusable step (the logic that tools/pot_white_fit.py measured).

Pot is unlike every other field here. Its text is WHITE on felt while the bet-chip values
around it are YELLOW, and its vertical position moves with the text above it, so a fixed row
fails: the old grid (340,350,455,382) landed on a seat's bet chip and the reader happily
transcribed '8,000' as the pot. Two guards, both from measured failures:
  * the white band must be 10-26 rows tall, or the board cards (120+ white rows) match - an
    earlier version reported a card face as the pot line (bg_V 254);
  * the OCR must itself return a token containing 'pot', or a chip row with white outlines
    (OCR'd as 'O','O') passes the colour test.

Returns dict(amount, text, conf, box, why) - never a guessed number.
"""
import cv2
import numpy as np

# white/near-white glyphs on felt; measured sat < 90, value > 175
WHITE = (0, 0, 175), (180, 90, 255)
MIN_H, MAX_H = 10, 26
MIN_INK, MIN_W = 250, 90


def bands(canon, region):
    """Candidate white-text row bands inside region=(x0,y0,x1,y1)."""
    x0, y0, x1, y1 = region
    hsv = cv2.cvtColor(canon, cv2.COLOR_BGR2HSV)
    m = cv2.inRange(hsv, WHITE[0], WHITE[1])
    sub = m[y0:y1, x0:x1]
    rows = sub.sum(axis=1) // 255
    out, y = [], 0
    while y < rows.size:
        if rows[y] < 8:
            y += 1
            continue
        y1i = y
        while y1i + 1 < rows.size and rows[y1i + 1] >= 8:
            y1i += 1
        h = y1i - y + 1
        seg = sub[y:y1i + 1]
        nz = np.nonzero(seg.sum(axis=0))[0]
        if MIN_H <= h <= MAX_H and len(nz):
            bx0, bx1 = x0 + int(nz[0]), x0 + int(nz[-1])
            if int((seg > 0).sum()) >= MIN_INK and bx1 - bx0 + 1 >= MIN_W:
                out.append((bx0, y0 + y, bx1, y0 + y1i))
        y = y1i + 1
    return out


def read(canon, engine, region, parse_amount, scales=(2, 3, 4)):
    """Locate 'Pot: <amount>' and return it, or an abstain with the reason.

    The amount must be the token immediately to the RIGHT of the 'Pot:' label, not merely
    some number in the same band. Measured reason: with the looser rule, 091351's band
    (x 332-559) also contained a seat's bet chip, and the reader returned '126' as the pot.
    """
    found = bands(canon, region)
    if not found:
        return {"amount": None, "text": None, "conf": None, "box": None,
                "why": "no white text band in the pot region"}
    hsv_all = cv2.cvtColor(canon, cv2.COLOR_BGR2HSV)
    wmask = cv2.inRange(hsv_all, WHITE[0], WHITE[1])
    for (bx0, by0, bx1, by1) in found:
        # Crop the requested region, not the re-derived ink bounds. Measured: an ink-derived
        # crop starts at the first white column and clipped the 'P' of 'Pot:' in 091244, so
        # no label token survived and the field abstained. The band above is only a gate.
        rx0, ry0, rx1, ry1 = region
        cy0, cy1 = max(0, ry0 - 3), ry1 + 4
        cx0, cx1 = max(0, rx0 - 3), rx1 + 4
        crop = canon[cy0:cy1, cx0:cx1]
        best = None
        for s in scales:
            im = cv2.resize(crop, None, fx=s, fy=s, interpolation=cv2.INTER_CUBIC)
            res, _ = engine(im)
            toks = []
            label_left = None
            for r in (res or []):
                txt = str(r[1]).strip()
                pts = np.array(r[0], dtype=float) / s
                toks.append((txt, pts[:, 0].min(), pts[:, 1].min(),
                             pts[:, 0].max(), pts[:, 1].max(), float(r[2])))
                if "pot" in txt.lower():
                    left = pts[:, 0].min()
                    label_left = left if label_left is None else min(label_left, left)
            if label_left is None:
                continue
            wcrop = wmask[cy0:cy1, cx0:cx1]
            for txt, tx0, ty0, tx1, ty1, conf in toks:
                if "pot" in txt.lower():
                    # The label and the amount are often ONE token: 091244 OCR'd the whole
                    # line as 'Pot: 176K' (conf 0.94), so a rule that only reads a separate
                    # amount token can never see that value. Parse the part after 'Pot:'.
                    tail = txt.lower().split("pot", 1)[1].lstrip(": ").strip()
                    amt = parse_amount(tail.replace(",", "")) if tail else None
                    # Only trust an inline amount when it looks complete. Measured: 091244
                    # OCR'd 'Pot: 176K' (tail '176K', complete) while 091351 OCR'd 'Pot:2'
                    # (tail '2', a truncated amount whose full value '252K' appears as a
                    # separate token). A bare 1-2 digit tail is treated as a broken label.
                    complete = bool(amt is not None and (
                        tail[-1] in "km" or "," in tail or len(tail) >= 3))
                    if not complete:
                        continue
                    key = (-1.0, -conf)      # an inline amount beats any separate token
                    if best is None or key < best[0]:
                        best = (key, amt, tail, conf, 1.0)
                    continue
                amt = parse_amount(txt.replace(",", ""))
                if amt is None:
                    continue
                # Colour filter. NOTE, measured 2026-12-10 (runs/full_audit/pot_error.png):
                # this does NOT separate pot from chip the way it was first assumed to - in
                # 091351 the bet-chip token '126' scored white_frac 0.24 against the pot
                # amount '252K' at 0.27, so both pass a 0.12 threshold. It is kept only as a
                # cheap reject of tokens that are almost entirely non-white (card art, chip
                # icons). The real discriminator is proximity to the 'Pot:' label.
                ix0, ix1 = int(max(0, tx0)), int(min(wcrop.shape[1], tx1 + 1))
                iy0, iy1 = int(max(0, ty0)), int(min(wcrop.shape[0], ty1 + 1))
                if ix1 <= ix0 or iy1 <= iy0:
                    continue
                box_px = (ix1 - ix0) * (iy1 - iy0)
                frac = float((wcrop[iy0:iy1, ix0:ix1] > 0).sum()) / box_px
                if frac < 0.12:
                    continue
                key = (abs(tx0 - label_left), -conf)
                if best is None or key < best[0]:
                    best = (key, amt, txt, conf, frac)
        if best:
            return {"amount": best[1], "text": best[2], "conf": best[3],
                    "box": (bx0, by0, bx1, by1), "white_frac": round(best[4], 3),
                    "why": None}
    return {"amount": None, "text": None, "conf": None,
            "box": found[0], "why": f"{len(found)} white band(s), none carried "
                                    f"a 'Pot:' token followed by an amount"}
