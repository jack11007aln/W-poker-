"""Per-hand report from one frame: pot, and who won / who lost.

PPPoker does not colour the cards. The winner is the seat that carries a green
'+<amount>' profit pill above its stack; a seat with a hand-name label but no pill is a
loser. In 1v1 the villain may keep his cards hidden, so a hidden hand is reported as
hidden, never invented.

Everything runs on the REGISTERED canonical frame (tools/calibrate.py), so the grids
apply unchanged whatever the monitor resolution or window size was.

Run:  py -3 tools/hand_report.py [p1_showdown.jpg p2_preflop.jpg p3_flop.jpg]
      py -3 tools/hand_report.py --probe        # dump badge crops for inspection
"""
import json
import os
import sys

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import calibrate  # noqa: E402
import pot_ocr  # noqa: E402

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RUNS = os.path.join(BASE, "runs", "grid_audit")

# seat -> (stack grid, profit-badge grid). Badges are the green pills; seats without a
# verified badge grid still get a label-only reading.
SEATS = {
    "seat_tl": ("seat_tl_stack", "showdown_profit"),
    "seat_tr": ("seat_tr_stack", "showdown_profit_mr"),
    "seat_ml": ("seat_ml_stack", "showdown_profit_ml"),
    "seat_mr": ("seat_mr_stack", "showdown_profit_hero"),
}


def box_of(g):
    return int(g["x0"]), int(g["y0"]), int(g["x1"]), int(g["y1"])


def pill_mask(bgr, box):
    """Gold '+<amount>' profit text.

    Measured, not assumed: the badge in p1_showdown.jpg reads H 17-35, S>150, V>150
    (tools/pill_probe.py). The two earlier guesses were both wrong - a green band
    (35-85) matched the teal seat strip, and H=78/S~190 is just the felt itself.
    Felt is H~78, so the gold band separates the badge from the table cleanly, and the
    badge only exists at showdown, which is exactly the signal wanted.
    """
    x0, y0, x1, y1 = box_of(box)
    roi = bgr[max(0, y0):y1, max(0, x0):x1]
    if roi.size == 0:
        return None, 0
    hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
    m = ((hsv[:, :, 0] > 12) & (hsv[:, :, 0] < 40)
         & (hsv[:, :, 1] > 140) & (hsv[:, :, 2] > 140))
    return m, int(m.sum())


def read_pill_text(bgr, box, bank):
    """White '+270K' text inside a green pill, matched with the pot glyph bank."""
    x0, y0, x1, y1 = box_of(box)
    roi = bgr[max(0, y0):y1, max(0, x0):x1]
    if roi.size == 0 or bank is None:
        return None
    m = (roi.min(axis=2) > 120) & (roi.max(axis=2).astype(int) - roi.min(axis=2) < 70)
    prof = m.sum(axis=0)
    if prof.max() == 0:
        return None
    rows = m.sum(axis=1)
    rr = np.flatnonzero(rows > 0.3 * rows.max())
    if rr.size == 0:
        return None
    m = m[rr[0]:rr[-1] + 1, :]
    segs, s = [], None
    for i, v in enumerate(list(prof) + [0]):
        if v and s is None:
            s = i
        elif not v and s is not None:
            segs.append((s, i - 1))
            s = None
    text = ""
    order = sorted(bank)
    for (a, b) in segs:
        if b - a + 1 < 2:
            continue
        sub = m[:, a:b + 1]
        g = cv2.resize((sub * 255).astype(np.uint8), pot_ocr.CELL,
                       interpolation=cv2.INTER_AREA) / 255.0
        text += order[int(np.argmin([np.mean(np.abs(bank[c] - g)) for c in order]))]
    return text or None


def report(name, bgr, grids, bank, probe=False):
    out = {"photo": name}
    pb = grids["pot"]
    band = pb.get("_band_y", [pb["y0"], pb["y1"]])
    slot = {"y": [band[0], band[1]]}
    pot = pot_ocr.read_pot(bgr, slot, bank)
    out["pot"] = pot
    seats = {}
    for seat, (stk, pill) in SEATS.items():
        rec = {"stack_grid": stk}
        if pill in grids and not grids[pill].get("_unverified"):
            m, npx = pill_mask(bgr, grids[pill])
            rec["pill_px"] = npx
            rec["won"] = npx >= 150          # a real pill fills most of its box
            if probe or rec["won"]:
                rec["pill_text"] = read_pill_text(bgr, grids[pill], bank)
            if probe and m is not None:
                x0, y0, x1, y1 = box_of(grids[pill])
                cv2.imwrite(os.path.join(RUNS, f"pill_{name}_{seat}.png"),
                            bgr[y0:y1, x0:x1])
        else:
            rec["won"] = None
        seats[seat] = rec
    out["seats"] = seats
    out["winners"] = [s for s, r in seats.items() if r.get("won")]
    out["showdown"] = bool(out["winners"])
    # Only name losers once a hand has actually been settled: p2/p3 are mid-hand frames
    # and every seat there reads "no badge", which is not the same as having lost.
    out["losers"] = ([s for s, r in seats.items() if r.get("won") is False]
                     if out["showdown"] else [])
    return out


def render(name, canon, r, grids, dim=0.35):
    """PPPoker-style end-of-hand view: winners bright, losers dimmed.

    Only ever run once a showdown has been detected. A seat whose cards were never
    revealed stays as-is: the client hides them by the villain's choice, and inventing a
    hand for it is not an option, so it is neither brightened nor called a loser.
    """
    out = canon.copy()
    for seat in r["losers"]:
        g = grids.get(seat)
        if not g:
            continue
        x0, y0, x1, y1 = box_of(g)
        roi = out[y0:y1, x0:x1]
        out[y0:y1, x0:x1] = (roi.astype(np.float32) * dim).astype(np.uint8)
    for seat in r["winners"]:
        g = grids.get(seat)
        if not g:
            continue
        x0, y0, x1, y1 = box_of(g)
        cv2.rectangle(out, (x0, y0), (x1, y1), (0, 255, 255), 2)
    h, w = out.shape[:2]
    cv2.putText(out, f"{name}  winners: {', '.join(r['winners']) or '-'}",
                (12, h - 14), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2)
    p = os.path.join(RUNS, f"report_{name}.png")
    cv2.imwrite(p, out)
    return p


def main():
    args = [a for a in sys.argv[1:] if a != "--probe"]
    probe = "--probe" in sys.argv[1:]
    grids = calibrate.load_grids()
    bank = pot_ocr.load_bank()
    names = args or ["p1_showdown.jpg", "p2_preflop.jpg", "p3_flop.jpg"]
    for nm in names:
        p = nm if os.path.isabs(nm) else os.path.join(RUNS, nm)
        img = cv2.imread(p)
        if img is None:
            print(f"{nm}: not found")
            continue
        canon, reg = calibrate.normalise(img)
        if canon is None:
            print(f"{nm}: registration failed: {reg.get('why')}")
            continue
        r = report(os.path.basename(nm), canon, grids, bank, probe)
        print(f"\n{nm}  scale={reg['scale']:.3f} mask={reg.get('mask_level')}"
              + (f"  note: {reg['note']}" if reg.get("note") else ""))
        print(f"  pot: {r['pot']}")
        for s, rec in r["seats"].items():
            print(f"  {s:9s} won={rec.get('won')!s:5s} pill_px={rec.get('pill_px')}"
                  f" text={rec.get('pill_text')!r}")
        print(f"  WINNERS {r['winners']}  LOSERS {r['losers']}"
              + ("" if r["showdown"] else "   (no showdown in this frame)"))
        if r["showdown"]:
            print(f"  rendered -> {render(os.path.basename(nm), canon, r, grids)}")


if __name__ == "__main__":
    main()
