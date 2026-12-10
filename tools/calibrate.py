"""Table registration: find the active PPPoker table in an arbitrary capture and derive
the transform that maps the canonical grids onto it.

Why this exists: the grids in config/grids.json are calibrated at one canonical size
(744x1130). The build has to run on any PC at any monitor resolution and any window
size, so fixed pixel boxes are only a prior. Every frame is registered first: the green
felt is found, its bounding box compared with the canonical felt box, and scale + offset
fall out of that.

Measured anchors (tools/felt_probe.py): felt H~78 S~175 V~136; surround H~95 S~212 V~40.
Run: py -3 tools/calibrate.py            (self-test on rescaled reference photos)
"""
import argparse
import json
import os
import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
GRIDS = os.path.join(ROOT, "config", "grids.json")
ANCHORF = os.path.join(ROOT, "config", "table_anchor.json")
TEMPLATEF = os.path.join(ROOT, "config", "felt_template.png")
CANON_W, CANON_H = 744, 1130
# The reference photos are exactly 744x1130, and every grid in config/grids.json was
# measured in that space, so the canvas cannot simply be stretched to the live window's
# 1240 rows: that scales the felt anchor relative to the grids and misaligns all 35 of
# them. The hero row is cut off at y=1130 in the photos themselves (see
# runs/grid_audit/heroclip_p1_showdown.jpg - the digits are sliced in half), so extending
# the canvas needs the hero grids re-measured from a live PPPoker frame first.
RUNS = os.path.join(ROOT, "runs", "grid_audit")

# Green felt. The tight mask is what measured best on the reference photos (felt box
# agreeing to 1-9 px between p2 and p3). The live window is dimmer (S~59, V~90 vs
# S~175, V~136), so a loose mask exists as a fallback only: used as the primary it pulled
# non-felt green into the box and grid error went from 3-7 px to 20-28 px.
FELT = [((60, 90, 70), (100, 255, 255)),    # tight: photos
        ((68, 40, 60), (88, 255, 255))]     # hue-only fallback: dim live window


def felt_mask(bgr, level=0):
    lo, hi = FELT[level]
    return cv2.inRange(cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV), lo, hi)


def table_bbox(bgr, min_area_frac=0.02):
    """Largest felt blob's bounding box -> (x0, y0, x1, y1, level) or None.

    The bounding box of the biggest green component is the table. Requiring a sizeable
    fraction of the frame stops green clothing or a green lobby banner from being read
    as a table; if nothing qualifies, the caller must report failure, not guess. The
    tight mask is tried first and the loose one only as a fallback.
    """
    for level in range(len(FELT)):
        bb = _biggest_felt(felt_mask(bgr, level), min_area_frac)
        if bb:
            return bb + (level,)
    return None


def _biggest_felt(m, min_area_frac):
    n, labels, stats, _ = cv2.connectedComponentsWithStats(m, 8)
    h, w = m.shape
    best, ba = None, 0
    for i in range(1, n):
        x, y, bw, bh, area = stats[i][:5]
        if area > ba and bw * bh >= min_area_frac * w * h and bw > 100 and bh > 100:
            # componentsWithStats area is pixel count; use the box so a ragged blob is
            # still judged by how much of the frame it spans
            best, ba = (x, y, x + bw, y + bh), bw * bh
    return best


def load_grids():
    g = json.load(open(GRIDS, encoding="utf-8"))
    return {k: v for k, v in g.items() if not k.startswith("_")}


def anchor():
    return json.load(open(ANCHORF, encoding="utf-8"))


# --------------------------------------------------------------------------- shape fit
# Why the felt bounding box is not enough (measured with tools/felt_shape_probe.py):
# across three desktop captures of one table the blob widths are 573/581/591 while the
# heights are 808/854/882. A uniformly scaled UI cannot change shape, so the box is
# tracking occlusion, not the table: seats, banners and cards sit on the felt and the
# blob fill is only 0.58-0.72. Deriving scale from that box gave 0.903/0.954/0.986 for
# three frames of the same window, a 9% spread, and the grids drifted 6-38 px.
#
# The shape fit maximises IoU between the canonical felt mask and the capture's felt
# mask over (scale, dx, dy). Occlusion costs the same on both sides of the overlap, so a
# card covering the felt no longer moves the answer. Measured: all three captures fit at
# scale 0.895-0.902 with IoU 0.75-0.92, and p2-vs-p3 (same table, different hand; known
# answer scale 1.000 / dx 69 / dy 193) fits at 0.994 / 68 / 193 with IoU 0.83. IoU cannot
# reach 1.0 because the felt is occluded in both frames, so the acceptance floor is set
# well below what a correct fit measures, not above it.
FIT_MIN_IOU = 0.55          # below this the transform is not trusted at all
FIT_S_RANGE = (0.45, 1.45)  # scale search band relative to the canonical canvas
FIT_CLOSE_K = 45            # morphological closing kernel, px


def _closed(m, kernel=None):
    """The felt as a filled outline: keep the largest component and close its holes.

    This is what makes IoU usable as a fit criterion. Measured on the self-test: with raw
    masks the best IoU was reached at scale 0.46 for a true scale of 1.00, because a small
    template dropped on an unoccluded patch of felt overlaps ~100% while a full-size,
    correctly placed template necessarily covers areas where cards, banners and seats hide
    the felt. Closing (kernel ~ the largest occluder, a card is 72x95 before it merges with
    its neighbours) removes the holes from both sides, so the overlap is decided by the
    felt's outer boundary, which is the thing that must align.
    """
    k = FIT_CLOSE_K if kernel is None else int(max(5, round(kernel)))
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
    c = cv2.morphologyEx(m, cv2.MORPH_CLOSE, k)
    n, labels, stats, _ = cv2.connectedComponentsWithStats(c, 8)
    if n <= 1:
        return c
    best = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    return ((labels == best).astype(np.uint8)) * 255


def _close_kernel_for(m):
    """Closing kernel for a mask, scaled to the size the table is drawn at.

    The canonical occluder (a 72x95 card) is FIT_CLOSE_K to bridge; in a capture where the
    felt is 1.6x the canonical height the same card is 1.6x wider, and a canonical-size
    kernel leaves its hole open - measured as the self-test still preferring a shrunken
    template at canvas scales 1.35 and 1.60.
    """
    n, labels, stats, _ = cv2.connectedComponentsWithStats(m, 8)
    if n <= 1:
        return FIT_CLOSE_K
    h = stats[1:, cv2.CC_STAT_HEIGHT].max()
    anchor_h = float(anchor()["felt"][3] - anchor()["felt"][1])
    return FIT_CLOSE_K * (h / anchor_h if anchor_h else 1.0)


def felt_template(build=False):
    """The felt mask of the reference photo the grids were calibrated on, 0/255, closed."""
    if os.path.isfile(TEMPLATEF) and not build:
        tm = cv2.imread(TEMPLATEF, cv2.IMREAD_GRAYSCALE)
        return None if tm is None else _closed((tm > 127).astype(np.uint8) * 255)
    fa = [int(v) for v in anchor()["felt"]]
    img = cv2.resize(cv2.imread(os.path.join(RUNS, "p2_preflop.jpg")), (CANON_W, CANON_H))
    tm = ((felt_mask(img, 0) > 0).astype(np.uint8)) * 255
    tm = tm[fa[1]:fa[3], fa[0]:fa[2]]
    if build:
        cv2.imwrite(TEMPLATEF, tm)
    return tm


def _iou(sm, tm, s, dx, dy):
    """IoU of the canonical template placed at (dx,dy) at scale s inside the capture mask.

    Only the part of the template inside the frame is compared: a template hanging off
    the edge loses area on both sides of the union, which hides a bad fit instead of
    penalising it.
    """
    tw, th = int(round(tm.shape[1] * s)), int(round(tm.shape[0] * s))
    if tw < 20 or th < 20 or tw > sm.shape[1] or th > sm.shape[0]:
        return 0.0
    t = cv2.resize(tm, (tw, th), interpolation=cv2.INTER_NEAREST)
    x0, y0 = int(round(dx)), int(round(dy))
    sx0, sy0 = max(0, x0), max(0, y0)
    sx1, sy1 = min(sm.shape[1], x0 + tw), min(sm.shape[0], y0 + th)
    if sx1 <= sx0 or sy1 <= sy0:
        return 0.0
    win = sm[sy0:sy1, sx0:sx1]
    tt = t[sy0 - y0:sy1 - y0, sx0 - x0:sx1 - x0]
    union = int(np.logical_or(win, tt).sum())
    return int(np.logical_and(win, tt).sum()) / float(union) if union else 0.0


def _mask255(bgr, level):
    """0/255 closed felt mask. A 0/1 mask interpolated and then thresholded at 127 becomes
    all zeros, which made matchTemplate answer (0,0) for every capture."""
    m = ((felt_mask(bgr, level) > 0).astype(np.uint8)) * 255
    return _closed(m, _close_kernel_for(m))


def shape_fit(sm, tm, s_lo=None, s_hi=None):
    """Maximise IoU over scale, dx, dy -> (iou, (scale, dx, dy)) or (0.0, None).

    Coarse: matchTemplate over candidate scales on a downsampled mask. Fine: shrink the
    search window on all three axes. The coarse stage resizes the template by
    scale/downsample-factor; getting that wrong makes every candidate "too big" and the
    scan returns nothing.
    """
    s_lo = FIT_S_RANGE[0] if s_lo is None else s_lo
    s_hi = FIT_S_RANGE[1] if s_hi is None else s_hi
    best = (0.0, None)
    for step in (4, 2):
        small = cv2.resize(sm, (max(1, sm.shape[1] // step), max(1, sm.shape[0] // step)),
                           interpolation=cv2.INTER_AREA)
        small = ((small > 127).astype(np.uint8)) * 255
        # second pass narrows around the first pass winner and samples scales more finely
        lo2, hi2 = (best[1][0] - 0.03, best[1][0] + 0.03) if best[1] else (s_lo, s_hi)
        for s in np.arange(lo2, hi2 + 1e-9, 0.02 if step == 4 else 0.01):
            ss = float(s) / step
            tw, th = int(round(tm.shape[1] * ss)), int(round(tm.shape[0] * ss))
            if th >= small.shape[0] or tw >= small.shape[1] or tw < 8 or th < 8:
                continue
            t = ((cv2.resize(tm, (tw, th), interpolation=cv2.INTER_NEAREST) > 127)
                 .astype(np.uint8)) * 255
            res = cv2.matchTemplate(small, t, cv2.TM_CCORR)
            _, _, _, loc = cv2.minMaxLoc(res)
            iou = _iou(sm, tm, float(s), loc[0] * step, loc[1] * step)
            if iou > best[0]:
                best = (iou, (float(s), float(loc[0] * step), float(loc[1] * step)))
        if best[1] is None:
            return 0.0, None
    iou, (s, dx, dy) = best
    for sstep, pos in ((0.02, 16), (0.005, 8), (0.001, 4), (0.0002, 2)):
        cand = [(iou, s, dx, dy)]
        for ds in (-sstep, 0.0, sstep):
            for ex in (-pos, 0, pos):
                for ey in (-pos, 0, pos):
                    v = _iou(sm, tm, s + ds, dx + ex, dy + ey)
                    if v > cand[0][0]:
                        cand.append((v, s + ds, dx + ex, dy + ey))
        cand.sort(key=lambda c: -c[0])
        iou, s, dx, dy = cand[0]
    return iou, (s, dx, dy)


def fit_anchor():
    """Measure the canonical felt box from the reference photos and store it."""
    boxes = []
    for name in ("p1_showdown.jpg", "p2_preflop.jpg", "p3_flop.jpg"):
        p = os.path.join(RUNS, name)
        if not os.path.isfile(p):
            print(f"skip {name}: not found")
            continue
        img = cv2.imread(p)
        sx, sy = CANON_W / img.shape[1], CANON_H / img.shape[0]
        img = cv2.resize(img, (CANON_W, CANON_H))
        bb = table_bbox(img)
        print(f"  {name}: felt box {bb[:4]} mask={bb[4]}"
              + (f"  scale {sx:.4f}/{sy:.4f}" if bb else "  NOT FOUND"))
        if bb:
            boxes.append(bb[:4])
    if not boxes:
        print("no felt found in any reference photo")
        return
    a = np.array(boxes, dtype=float)
    med = np.median(a, axis=0)
    spread = (a.max(axis=0) - a.min(axis=0)).tolist()
    doc = {"canon_w": CANON_W, "canon_h": CANON_H, "felt": [int(v) for v in med],
           "felt_spread_across_photos": [int(v) for v in spread],
           "measured_from": list(("p1_showdown.jpg", "p2_preflop.jpg", "p3_flop.jpg"))}
    json.dump(doc, open(ANCHORF, "w", encoding="utf-8"), indent=1)
    print(f"anchor -> {ANCHORF}\n  felt {[int(v) for v in med]}  spread {doc['felt_spread_across_photos']}")
    print(f"  felt size {int(med[2]-med[0])}x{int(med[3]-med[1])} "
          f"= {100*(med[2]-med[0])/CANON_W:.1f}% x {100*(med[3]-med[1])/CANON_H:.1f}% of the frame")


def _warp_padded(bgr, reg, pad=220):
    """Warp onto a larger canvas so re-detection cannot be clipped at the canvas edge.

    Re-detecting the felt inside the ordinary 744x1130 frame clipped against the right and
    bottom border whenever the first pass overshot, which made the measured error look
    smaller than it was.
    """
    s, dx, dy = float(reg["scale"]), float(reg["dx"]), float(reg["dy"])
    M = np.float32([[1.0 / s, 0, (pad - dx) / s], [0, 1.0 / s, (pad - dy) / s]])
    return cv2.warpAffine(bgr, M, (CANON_W + 2 * pad, CANON_H + 2 * pad),
                          flags=cv2.INTER_CUBIC, borderValue=(0, 0, 0))


def register(bgr, passes=3):
    """Register a capture -> dict(ok, scale, dx, dy, felt, iou) or dict(ok=False, why=...).

    A single isotropic scale is used on purpose: PPPoker scales its table uniformly, so
    if the fitted x and y scales disagree, that is evidence the detection is wrong, and
    reporting it beats silently shearing the grids.

    The transform comes from shape_fit(), not from the felt bounding box. The box is
    still computed, for two things the fit cannot decide on its own: whether a table is
    present at all (an area/aspect gate stops a green web page being registered), and
    which mask level to fit with.
    """
    a = anchor()
    cf = a["felt"]
    bb = table_bbox(bgr)
    if bb is None:
        return {"ok": False, "why": "no table felt found in this frame"}
    bb, felt_level = bb[:4], bb[4]
    fw, fh = bb[2] - bb[0], bb[3] - bb[1]
    cfw, cfh = cf[2] - cf[0], cf[3] - cf[1]
    sx, sy = fw / cfw, fh / cfh
    note = None
    if abs(sx - sy) > 0.25 * max(sx, sy):
        # A felt box whose width and height disagree this much is not a table: a web
        # page's green text passed the area gate and produced sx/sy = 0.72/0.20.
        return {"ok": False, "why": f"felt aspect mismatch sx={sx:.3f} sy={sy:.3f}",
                "felt": bb}
    if abs(sx - sy) > 0.10 * max(sx, sy):
        note = f"felt width/height disagree sx={sx:.3f} sy={sy:.3f}"
    bbox_scale = sy

    tm = felt_template()
    if tm is None:
        # No stored template: fall back to the old bbox-derived transform, but say so -
        # the caller cannot tell a fallback from a fit otherwise, and the bbox scale is
        # what was measured to be 9% wrong across three frames of one window.
        s = bbox_scale
        cx, cy = (bb[0] + bb[2]) / 2.0, (cf[0] + cf[2]) / 2.0
        return {"ok": True, "scale": s, "mask_level": felt_level,
                "dx": cx - cy * s, "dy": bb[1] - cf[1] * s, "felt": bb,
                "note": (note + "; " if note else "") + "no felt_template.png: bbox-only",
                "bbox_scale": bbox_scale, "iou": None}

    best = None
    for lvl in dict.fromkeys((felt_level, 1 - felt_level)):
        # Seeded by the bbox scale, +-15%: the bbox puts the table in the right ballpark,
        # the fit removes its 2-9% error. Searching the whole band lets IoU drift to a
        # shrunken template sitting on an unoccluded patch of felt, which measured worse
        # than the truth (0.46 found for a true 1.00) even with closed shapes.
        iou, p = shape_fit(_mask255(bgr, lvl), tm, 0.85 * bbox_scale, 1.15 * bbox_scale)
        if p and (best is None or iou > best[0]):
            best = (iou, p, lvl)
    if best is None:
        return {"ok": False, "why": "shape fit found no placement for the felt template",
                "felt": bb, "bbox_scale": bbox_scale}
    iou, (s, dx, dy), lvl = best
    if iou < FIT_MIN_IOU:
        return {"ok": False,
                "why": f"felt shape fit too weak: IoU {iou:.3f} < {FIT_MIN_IOU}",
                "felt": bb, "bbox_scale": bbox_scale, "iou": iou}
    # The fit says where the *template* sits, and the template's top-left is the anchor
    # felt box origin (69,193) in canonical coordinates - not canonical (0,0). project()
    # and normalise() both apply capture = canonical*s + d, so the anchor origin has to be
    # undone here; leaving it in shifts every grid by 69,193 px (measured: the self-test
    # returned d=(250,374) for an asked d=(180,180) with the fit itself at IoU 0.98).
    dx, dy = float(dx) - cf[0] * s, float(dy) - cf[1] * s
    reg = {"ok": True, "scale": float(s), "mask_level": lvl, "dx": float(dx),
           "dy": float(dy), "felt": bb, "note": note, "bbox_scale": float(bbox_scale),
           "iou": float(iou),
           "bbox_err_pct": float(100.0 * abs(s / bbox_scale - 1.0))}
    return reg


def project(box, reg):
    """Map a canonical grid box through a registration to pixel coordinates."""
    x0, y0, x1, y1 = box
    s, dx, dy = reg["scale"], reg["dx"], reg["dy"]
    return (int(round(x0 * s + dx)), int(round(y0 * s + dy)),
            int(round(x1 * s + dx)), int(round(y1 * s + dy)))


def refine(bgr, reg, span=30):
    """Nudge dx/dy so the yellow stack numerals land inside their grids.

    The felt box fixes scale well (0.1-0.7% error) but its left/right edges wobble 25-50
    px with the mask, and dx comes from that centre, so the grids drift sideways. The
    grids were calibrated to sit exactly on the numerals, so maximising yellow ink inside
    them aligns the two without needing a reference image.
    """
    import stack_ocr as so
    boxes = [(g["x0"], g["y0"], g["x1"], g["y1"])
             for k, g in load_grids().items() if "stack" in k]
    h, w = bgr.shape[:2]

    def score(dx, dy):
        tot = 0
        for x0, y0, x1, y1 in boxes:
            a, b = x0 + dx, y0 + dy
            if a < 0 or b < 0 or x1 + dx > w or y1 + dy > h:
                return -1
            tot += int((so.mask(bgr[b:y1 + dy, a:x1 + dx]) > 0).sum())
        return tot

    best = (score(0, 0), 0, 0)
    for dx in range(-span, span + 1):
        s = score(dx, 0)
        if s > best[0]:
            best = (s, dx, 0)
    _, dx, _ = best
    for dy in range(-span, span + 1):
        s = score(dx, dy)
        if s > best[0]:
            best = (s, dx, dy)
    reg = dict(reg)
    reg["dx"], reg["dy"] = reg["dx"] + best[1], reg["dy"] + best[2]
    reg["refine"] = {"dx": best[1], "dy": best[2], "ink": best[0]}
    return reg


CANON_EXT_H = 1240          # canvas tall enough to contain the hero row (see below)


def normalise(bgr, reg=None, h=None):
    """Warp any capture to the canonical size so the fixed grids apply unchanged.

    h= extends the canvas *without* rescaling anything: the same affine is applied and
    only the output row count grows, so every grid in config/grids.json keeps its meaning
    while rows below CANON_H become available. The reference photos are 1130 rows and
    slice the hero stack digits in half (runs/grid_audit/heroclip_*.jpg), which is why
    hero_stack is 0/3 on the labelled harness - not a reading failure, the pixels are not
    in the image. A full-desktop capture contains that row, so measuring the hero grids
    needs this canvas, and stretching 1130 to 1240 instead would scale the felt against
    the grids and misalign all of them.
    """
    reg = reg or register(bgr)
    if not reg.get("ok"):
        return None, reg
    s = reg["scale"]
    h = CANON_H if h is None else h

    def warp(r):
        # register() maps canonical -> capture (capture = canonical*s + d), so undoing it
        # needs the inverse: canonical = (capture - d)/s
        M = np.float32([[1.0 / s, 0, -r["dx"] / s], [0, 1.0 / s, -r["dy"] / s]])
        return cv2.warpAffine(bgr, M, (CANON_W, h),
                              flags=cv2.INTER_CUBIC, borderValue=(0, 0, 0))

    out = warp(reg)
    # refine() is deliberately not applied: maximising yellow ink inside the boxes slid
    # the grids onto neighbouring yellow text and made alignment worse (p3 8-13 px ->
    # 20-24 px). Kept here as a measurement, not a step in the pipeline.
    return out, reg


def draw_reg(name, s=0.55, off=(37, 91)):
    """Render the grids onto a registered synthetic capture so the alignment can be
    inspected, not just trusted from the numbers."""
    base = cv2.resize(cv2.imread(os.path.join(RUNS, name)), (CANON_W, CANON_H))
    w, h = int(CANON_W * s), int(CANON_H * s)
    ox, oy = off[0] + 90, off[1] + 90
    canvas = np.zeros((oy + h + 90, ox + w + 90, 3), np.uint8)
    canvas[:] = (40, 212, 95)
    canvas[oy:oy + h, ox:ox + w] = cv2.resize(base, (w, h))
    reg = register(canvas)
    if not reg.get("ok"):
        print(f"{name} @{s}: FAILED {reg.get('why')}")
        return
    norm, reg = normalise(canvas, reg)
    for k, g in load_grids().items():
        cv2.rectangle(norm, (g["x0"], g["y0"]), (g["x1"], g["y1"]), (0, 255, 255), 1)
    fb = project(anchor()["felt"], reg)
    cv2.rectangle(norm, fb[:2], fb[2:], (0, 0, 255), 2)
    out = os.path.join(RUNS, f"reg_{name.rsplit('.',1)[0]}_{s:.2f}.png")
    cv2.imwrite(out, norm)
    print(f"{name} @{s}: scale {reg['scale']:.3f} dx {reg['dx']:.0f} dy {reg['dy']:.0f}"
          f"  note={reg.get('note')}  -> {out}")


def selftest():
    """Rescale/offset the reference photos and check registration recovers the transform.

    This is how resolution independence is tested without owning a monitor per size: a
    photo pushed to 0.5x or 1.6x behaves like the same window on another machine.
    """
    print("anchor felt:", anchor()["felt"])
    print("\nphoto        scale  asked  found   err%   dx,dy asked      found      "
          "grid error (px, canonical)")
    worst = 0.0
    for name in ("p1_showdown.jpg", "p2_preflop.jpg", "p3_flop.jpg"):
        p = os.path.join(RUNS, name)
        if not os.path.isfile(p):
            continue
        base = cv2.resize(cv2.imread(p), (CANON_W, CANON_H))
        for s, off in [(1.0, (0, 0)), (0.55, (0, 0)), (1.60, (0, 0)),
                       (0.72, (37, 91)), (1.35, (-14, 60))]:
            w, h = int(CANON_W * s), int(CANON_H * s)
            small = cv2.resize(base, (w, h))
            ox, oy = off[0] + 90, off[1] + 90
            # the canvas must be large enough for this offset; too small silently clipped
            # the table, which then looked like a registration failure
            cw, chh = ox + w + 90, oy + h + 90
            canvas = np.zeros((chh, cw, 3), np.uint8)
            canvas[:] = (40, 212, 95)                      # the measured surround colour
            canvas[oy:oy + h, ox:ox + w] = small
            reg = register(canvas)
            if not reg.get("ok"):
                print(f"  {name:15s} {s:5.2f}  FAILED {reg.get('why')}")
                worst = max(worst, 99)
                continue
            norm, _ = normalise(canvas, reg)
            # error = mean IoU loss of the projected grids vs the canonical crop
            err = _grid_err(base, norm)
            worst = max(worst, err)
            print(f"  {name:15s} {s:5.2f}  {s:5.2f} {reg['scale']:5.2f} "
                  f"{100*abs(reg['scale']-s)/s:5.1f}  "
                  f"{ox:4d},{oy:4d}  {reg['dx']:5.0f},{reg['dy']:5.0f}   "
                  f"grid err {err:5.2f} px")
    print(f"\nworst grid error {worst:.2f} px")


def _grid_err(a, b):
    """Mean per-grid displacement between two canonical images, via cross-correlation of
    the yellow-ink profile inside each grid (a proxy for 'did the box land on the text')."""
    import stack_ocr as so
    tot, n = 0.0, 0
    for k, g in load_grids().items():
        if "stack" not in k:
            continue
        box = (g["x0"], g["y0"], g["x1"], g["y1"])
        pa, pb = so.ink_cols(a, box), so.ink_cols(b, box)
        if not pa or not pb:
            continue
        da = abs((pa[2][0] + pa[2][1]) / 2 - (pb[2][0] + pb[2][1]) / 2)
        db = abs((pa[3][0] + pa[3][1]) / 2 - (pb[3][0] + pb[3][1]) / 2)
        tot += max(da, db)
        n += 1
    return tot / n if n else 99.0


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--fit-anchor", action="store_true")
    ap.add_argument("--fit-template", action="store_true")
    ap.add_argument("--draw", nargs="*", default=[])
    a = ap.parse_args()
    if a.fit_anchor:
        fit_anchor()
    elif a.fit_template:
        tm = felt_template(build=True)
        print(f"template -> {TEMPLATEF}  {tm.shape[1]}x{tm.shape[0]} "
              f"{100*(tm > 0).mean():.1f}% felt")
    elif a.draw:
        for spec in a.draw:                      # name@scale e.g. p2_preflop.jpg@0.55
            nm, _, sc = spec.partition("@")
            draw_reg(nm, float(sc or 0.55))
    else:
        selftest()
