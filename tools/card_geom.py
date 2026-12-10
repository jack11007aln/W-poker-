"""Torch-free card-slot geometry, shared by rcnn.py and table_state.py.

These two helpers are pure arithmetic, but they live in rcnn.py next to the
faster-rcnn model, which imports torch at module scope (~3.2s of process startup).
table_state.py needs this geometry on the slots.json + nn path, which otherwise never
touches torch -- so the helpers live here and rcnn.py re-exports them, keeping
rcnn.split_slots / rcnn.corner_of working for existing callers.
"""


def split_slots(x0, y0, x1, y1, max_cards=6):
    """Split a card_any box into per-card slots.

    A fan of n overlapping cards is card_w wide plus (n-1) partial overlaps of about
    0.65 * card_w, where the client's card aspect is card_w = h / 1.6. Returns
    [(slot_x0, slot_w), ...] left to right.
    """
    bw, bh = x1 - x0, y1 - y0
    card_w = bh / 1.6
    if bw < 1.35 * card_w:
        k = 1
    else:
        k = max(1, min(max_cards, 1 + int(round((bw - card_w) / (0.65 * card_w)))))
    step = card_w if k == 1 else (bw - card_w) / (k - 1)
    return [(x0 + i * step, card_w) for i in range(k)]


def corner_of(sx0, card_w, y0, y1):
    """Index-pip window of a face-up card slot (top-left corner)."""
    bh = y1 - y0
    return (sx0 + 0.05 * card_w, y0 + 0.05 * bh, sx0 + 0.45 * card_w, y0 + 0.45 * bh)
