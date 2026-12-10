"""Read a seat's bet chip - the amount a player has added to the pot this street.

In scope per the user: cards, pot, and what other players put in. The hero's bonus labels
('pair', 'straight') that PPPoker draws under the hero amount are explicitly out of scope.

A bet is a value printed beside a chip icon, and the value's colour varies with the client
theme - measured in runs/full_audit/pot_error.png, 091351's '126K' chip carried white_frac
0.24 while 091244's '8,000' read as light-on-dark - so colour is NOT used to decide whether
a token is a bet. Grammar is: the token must parse as a chip amount (digits, optional comma,
optional K/M). If nothing parses, abstain; an empty seat or a street with no bet has no chip
at all, and inventing 0 there would corrupt every downstream pot/rake calculation.

Returns dict(amount, text, conf, why).
"""
import cv2
import numpy as np

MIN_INK = 30          # yellow-or-light ink needed before OCR is even tried


def ink_in_box(canon, box):
    """Light OR yellow pixels inside box - covers both chip text styles."""
    x0, y0, x1, y1 = box
    roi = canon[y0:y1, x0:x1]
    hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
    h, s, v = cv2.split(hsv)
    yellow = ((h >= 14) & (h <= 45) & (s >= 60) & (v >= 100))
    light = ((s < 90) & (v >= 175))
    return int((yellow | light).sum())


def read(canon, box, engine, parse_amount, scales=(2, 3)):
    x0, y0, x1, y1 = box
    if ink_in_box(canon, box) < MIN_INK:
        return {"amount": None, "text": None, "conf": None,
                "why": "no chip ink in the bet grid"}
    crop = canon[y0 - 2:y1 + 3, x0 - 2:x1 + 3]
    best = None
    for s in scales:
        im = cv2.resize(crop, None, fx=s, fy=s, interpolation=cv2.INTER_CUBIC)
        res, _ = engine(im)
        for r in (res or []):
            txt = str(r[1]).strip().replace(",", "").replace(" ", "")
            amt = parse_amount(txt)
            if amt is None:
                continue
            conf = float(r[2])
            if best is None or conf > best[1]:
                best = (amt, conf, str(r[1]).strip())
    if not best:
        return {"amount": None, "text": None, "conf": None,
                "why": "chip ink present but no token parsed as an amount"}
    return {"amount": best[0], "text": best[2], "conf": best[1], "why": None}
