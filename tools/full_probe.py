"""Find the PPPoker table inside a full-desktop screenshot, register it, and draw every
grid over it - the hard requirement made testable: no fixed pixels, any resolution.

The screenshots are full desktop captures (2310x1288, 2550x1294, 2555x1292) in which the
game window is a narrow strip, so this also tests whether the felt mask survives a desktop
wallpaper and how far the registration scale can travel from the 0.55-1.60 self-test band.

Run: py -3 tools/full_probe.py            (register each screenshot, save overlays)
"""
import glob
import os
import sys

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import calibrate as cal

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "runs", "full_audit")


def box_of(g):
    """grids.json stores boxes as dicts, the anchor stores a list; project wants a tuple."""
    if isinstance(g, dict):
        return (g["x0"], g["y0"], g["x1"], g["y1"])
    return tuple(int(v) for v in g[:4])


def overlay(bgr, reg, name):
    """Warp to canonical, then draw every grid so alignment is visible, not assumed.

    The canvas is CANON_EXT_H rows, not CANON_H: the reference photos stop at 1130 and cut
    the hero row in half, so on that canvas hero_stack can never be read at all. Extending
    the output rows keeps the same affine, so the other grids keep their meaning.
    """
    canon, r = cal.normalise(bgr, reg, h=cal.CANON_EXT_H)
    G = cal.load_grids()
    for k, g in G.items():
        x0, y0, x1, y1 = cal.project(box_of(g), r)
        cv2.rectangle(canon, (x0, y0), (x1, y1), (255, 0, 0), 1)
        cv2.putText(canon, k, (x0 + 2, max(11, y0 + 12)), 0, 0.32, (0, 255, 255), 1)
    x0, y0, x1, y1 = cal.project(box_of(cal.anchor()["felt"]), r)
    cv2.rectangle(canon, (x0, y0), (x1, y1), (0, 255, 0), 2)
    cv2.imwrite(os.path.join(OUT, f"reg_{name}.png"), canon)
    return canon


def residual(canon, bgr=None, reg=None):
    """Self-consistency: after normalising, the felt must land back on the anchor.

    Measured with the shape fit, not with table_bbox(). The bbox version of this check is
    the metric that caused the confusion in the first place: across three captures of one
    table its box widths were 573/581/591 against heights 808/854/882, and inside the
    744x1130 canvas its right edge sat on x=744, i.e. clipped, so it reported a 2.5-10.5%
    scale error that the fit shows to be an artefact of the measurement.

    Re-fitting a *warped* frame is still the point: a warp that has been applied twice, or
    an IoU-optimal placement that is nonetheless wrong, shows up here as IoU loss and as
    a shift against the anchor.
    """
    fa = [int(v) for v in cal.anchor()["felt"]]
    tm = cal.felt_template()
    if tm is None:
        return "no felt_template.png; cannot re-check"
    sm = cal._closed(((cal.felt_mask(canon, 0) > 0).astype(np.uint8)) * 255,
                     cal._close_kernel_for(cal.felt_mask(canon, 0)))
    iou = cal._iou(sm, tm, 1.0, fa[0], fa[1])
    # local search only: the answer must be the anchor, so anything beyond a few px is a
    # failure to report, not a correction to apply
    best = (iou, 0, 0)
    for ex in range(-12, 13, 3):
        for ey in range(-12, 13, 3):
            v = cal._iou(sm, tm, 1.0, fa[0] + ex, fa[1] + ey)
            if v > best[0]:
                best = (v, ex, ey)
    return (f"re-fit IoU {best[0]:.4f} at anchor offset dx={best[1]:+d} dy={best[2]:+d} "
            f"(anchor {fa})")


def read_canon(canon, name):
    """Read the stacks and the pot off the registered frame.

    This is the measurement that counts: alignment errors show up as wrong or missing
    readings, whereas a re-detect of the felt can silently merge with other green things.
    Values are then checked by eye against the full-size screenshot.
    """
    import stack_read as sr
    import pot_ocr as po
    G = cal.load_grids()
    for k in ("seat_tl_stack", "seat_tr_stack", "seat_ml_stack", "seat_mr_stack",
              "hero_stack"):
        g = G[k]
        r = sr.read(canon, (g["x0"], g["y0"], g["x1"], g["y1"]))
        print(f"    {k:14s} {str(r.get('text'))!r:10s} -> {r.get('amount')} "
              f"conf={r.get('conf')} raw={r.get('raw')!r} {r.get('why') or ''}")
    band = {"y": G["pot"]["_band_y"]}
    pot = po.read_pot(canon, band, po.load_bank())
    print(f"    pot            {pot}")


def main():
    os.makedirs(OUT, exist_ok=True)
    files = sorted(glob.glob(os.path.join(ROOT, "dataset", "full", "*.png")))
    A = cal.anchor()
    fa = A["felt"]                      # anchor stores felt as [x0,y0,x1,y1]
    fx0, fy0, fx1, fy1 = [int(v) for v in fa]
    can_ar = (fx1 - fx0) / (fy1 - fy0)
    print(f"canonical felt {fx0},{fy0},{fx1},{fy1} "
          f"{fx1-fx0}x{fy1-fy0} aspect(w/h)={can_ar:.3f}")
    for f in files:
        name = os.path.splitext(os.path.basename(f))[0]
        b = cv2.imread(f, cv2.IMREAD_COLOR)
        if b is None:
            print(f"{name}: unreadable")
            continue
        print(f"\n{name}  {b.shape[1]}x{b.shape[0]}")
        box = cal.table_bbox(b)
        if box is None:
            print("  no felt region found in the whole desktop")
            continue
        x0, y0, x1, y1, lvl = box
        ar = (x1 - x0) / (y1 - y0)
        print(f"  felt found {x0},{y0},{x1},{y1} = {x1-x0}x{y1-y0} "
              f"aspect={ar:.3f} mask_level={lvl}")
        # Draw the box the mask chose on the untouched desktop shot: if it grabbed wallpaper
        # or a button, that is visible here instead of inferred from a number.
        dbg = b.copy()
        cv2.rectangle(dbg, (x0, y0), (x1, y1), (0, 0, 255), 2)
        m = cal.felt_mask(b, lvl)
        dbg[m] = (0, 255, 0)
        cv2.imwrite(os.path.join(OUT, f"mask_{name}.png"), dbg)
        r = cal.register(b)
        print("  register:", r)
        if r.get("ok"):
            c = overlay(b, r, name)
            print("  residual:", residual(c))
            read_canon(c, name)
            print(f"  saved {os.path.join(OUT, 'reg_' + name + '.png')} "
                  f"{c.shape[1]}x{c.shape[0]}")


if __name__ == "__main__":
    main()
