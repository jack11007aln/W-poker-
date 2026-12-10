"""Measure card slots from the frame itself instead of trusting config/slots.json.

config/slots.json is fitted to one client layout (744x1130 dataset crops: cards 75x113,
board pitch ~91, board x starting 156). The same client at a different window size draws
cards 72x109 with pitch ~84 starting near x=384, so every fixed slot lands between cards.
This module finds the white card faces, groups them into rows, and returns the same
structure slots.json uses (y / x / card_w / pitch / max_cards) for that frame.

Row naming: the lowest row of card faces is the hero fan, the row nearest the middle of
the table is the board. Seat cards revealed at showdown sit higher still and are returned
as their own rows so the caller can decide what to do with them.
"""
import cv2
import numpy as np

WHITE = (0, 0, 185), (180, 55, 255)


def card_boxes(bgr, min_area=2200):
    """White card faces as (x, y, w, h) boxes."""
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    mask = cv2.inRange(hsv, WHITE[0], WHITE[1])
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    n, _, stats, _ = cv2.connectedComponentsWithStats(mask, 8)
    H = bgr.shape[0]
    out = []
    for i in range(1, n):
        x, y, w, h, area = stats[i]
        if area < min_area or w < 28 or h < 50 or h > 0.34 * H:
            continue
        if not (0.42 < w / h < 1.05):
            continue
        out.append((int(x), int(y), int(w), int(h)))
    return out


def rows_of(boxes, tol=None):
    """Group boxes into horizontal rows by overlapping vertical centres."""
    boxes = sorted(boxes, key=lambda b: b[1] + b[3] / 2)
    rows = []
    for b in boxes:
        cy = b[1] + b[3] / 2
        limit = tol if tol is not None else max(30, 0.45 * b[3])
        for r in rows:
            if abs(r["cy"] / r["n"] - cy) <= limit:
                r["items"].append(b)
                r["cy"] += cy
                r["n"] += 1
                break
        else:
            rows.append({"items": [b], "cy": cy, "n": 1})
    return rows


def row_slot(items):
    """One row of card faces -> the slot structure config/slots.json uses."""
    items = sorted(items, key=lambda b: b[0])
    ys0 = min(b[1] for b in items)
    ys1 = max(b[1] + b[3] for b in items)
    cw = int(np.median([b[2] for b in items]))
    xs = [[b[0], b[0] + b[2]] for b in items]
    pitch = None
    if len(xs) > 1:
        lefts = [b[0] for b in items]
        pitch = int(np.median(np.diff(lefts)))
    return {"y": [int(ys0), int(ys1)], "x": xs, "card_w": cw, "max_cards": 5,
            **({"pitch": pitch} if pitch else {})}


def fan_slots(band, card_w, pitch=None, y0=0, y1=None):
    """Turn the hero fan into slots. The fan cards overlap so heavily that they merge
    into one wide white blob, but the blob width encodes the count:
    width = card_w + (n-1)*pitch, so n = (width-card_w)/pitch + 1.
    card_w comes from the detected board row; pitch defaults to the client's fan overlap
    ratio (32/75 measured on the labelled dataset frames)."""
    if pitch is None:
        pitch = int(round(0.427 * card_w))
    hsv = cv2.cvtColor(band, cv2.COLOR_BGR2HSV)
    mask = cv2.inRange(hsv, WHITE[0], WHITE[1])
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    n, _, stats, _ = cv2.connectedComponentsWithStats(mask, 8)
    h = band.shape[0] if y1 is None else (y1 - y0)
    best, area = None, 0
    for i in range(1, n):
        x, y, w, hh, a = stats[i]
        if w < card_w or hh < 0.55 * h or a <= area:
            continue
        best, area = (x, y, w, hh), a
    if best is None:
        return None
    x, y, w, hh = (int(v) for v in best)
    count = int(round((w - card_w) / pitch)) + 1
    count = max(1, min(5, count))
    top, bot = y0 + y, y0 + y + hh
    return {"y": [top, bot], "card_w": card_w, "pitch": pitch, "max_cards": 5,
            "x": [[x + k * pitch, x + k * pitch + card_w] for k in range(count)],
            "_fan": {"blob_w": w, "cards": count}}


def detect_slots(bgr, max_rows=3):
    """Return {'board': ..., 'hero': ...} measured from this frame."""
    boxes = card_boxes(bgr)
    if not boxes:
        return {}
    rows = sorted(rows_of(boxes), key=lambda r: r["cy"] / r["n"])
    rows = rows[:max_rows]
    H = bgr.shape[0]
    hero = rows[-1]
    rest = rows[:-1]
    board = None
    if rest:
        # the board is the row closest to the middle of the table
        board = min(rest, key=lambda r: abs(r["cy"] / r["n"] - 0.42 * H))
    out = {"hero": row_slot(hero["items"])}
    if board is not None:
        out["board"] = row_slot(board["items"])
        # If the hero row is a merged fan blob rather than separate cards, rebuild it from
        # blob width using the board's measured card width.
        hs = out["hero"]
        if len(hs["x"]) == 1 and hs["x"][0][1] - hs["x"][0][0] > 1.6 * out["board"]["card_w"]:
            bx0, bx1 = hs["x"][0]
            band = bgr[hs["y"][0]:hs["y"][1], max(0, bx0 - 6):min(bgr.shape[1], bx1 + 6)]
            fan = fan_slots(band, board["card_w"], y0=hs["y"][0], y1=hs["y"][1])
            if fan:
                fan["x"] = [[a + max(0, bx0 - 6), b + max(0, bx0 - 6)] for a, b in fan["x"]]
                out["hero"] = fan
    return out
