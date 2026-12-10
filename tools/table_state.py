"""Stage 3: turn a frame into table state (board, hero, opponents) and rank the hand.

Stage 1 (runs/frcnn_r50_v2) finds card slots, stage 2 (runs/cards) reads the index pip
of each slot, and this script binds the two to geometry: cards high in the crop are the
board, cards at the bottom are the hero's, everything in between belongs to a seat and
is usually face down.

Run:  py -3 tools/table_state.py [image.jpg ...] [--n 6] [--thresh 0.5] [--draw] [--json out.json]
"""
import argparse
import itertools
import json
import os
import sys

import cv2
import numpy as np
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import hand_eval as he  # noqa: E402
import card_nn as cn  # noqa: E402
import glyph  # noqa: E402
import pot_ocr  # noqa: E402
import card_geom as cg  # noqa: E402

# BASE is rcnn.BASE (the poker root, two levels up from tools/), repeated here on purpose:
# rcnn and train_cards import torch at module scope, and the slots.json + nn path uses
# neither. Importing them at the top costs ~3.2s of process startup per call, which is
# almost the whole 4.6s a single-frame table_state run takes (the frame itself is ~0.07s).
BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RAW = os.path.join(BASE, "dataset", "raw")

ap = argparse.ArgumentParser()
ap.add_argument("images", nargs="*", help="frames to read (default: sample from dataset/raw)")
ap.add_argument("--n", type=int, default=6, help="how many frames to sample when none are given")
ap.add_argument("--watch", metavar="MP4",
                help="follow a growing screen recording instead of reading image files: one warm "
                     "process decodes a frame every --watch-interval seconds and prints/streams it")
ap.add_argument("--watch-from", type=float, default=None, metavar="SEC",
                help="start watching at this offset in the recording (default: 0)")
ap.add_argument("--watch-interval", type=float, default=1.0, metavar="SEC",
                help="seconds of recording to advance per read (default: 1.0)")
ap.add_argument("--watch-frames", type=int, default=0,
                help="stop after this many reads (0 = run until the recording stops growing)")
ap.add_argument("--watch-out", metavar="JSONL",
                help="append each live read to this jsonl (default: runs/table_state/live.jsonl)")
ap.add_argument("--thresh", type=float, default=0.5, help="stage-1 score threshold")
ap.add_argument("--cards-thresh", type=float, default=0.3, help="cnn: stage-2 score threshold")
ap.add_argument("--cards-method", choices=["nn", "cnn"], default="nn",
                help="nn: template-match the labelled glyphs (default, ~0.85 rank on unseen faces). "
                     "cnn: run the small net from --cards-weights (~0.39).")
ap.add_argument("--nn-dist", type=float, default=0.09,
                help="nn: max glyph pixel distance to accept a match. This scale belongs to the weighted "
                     "metric (--nn-weight centvar); the plain metric wants about 0.03")
ap.add_argument("--nn-suit-dist", type=float, default=0.05,
                help="nn: separate distance for suits (4-way bank, different scale than the 13-way rank bank)")
ap.add_argument("--nn-margin", type=float, default=0.016,
                help="nn: refuse a rank read when the nearest template of a DIFFERENT rank is within this margin "
                     "of the winner (turns 10-vs-K style guesses into abstains). With centroid-variance weighting "
                     "the audit set gives 83/86 with wrong=0 and false_pos=0 at 0.016; 0.008 admits 2 invented "
                     "cards, 0.02 drops to 81/86")
ap.add_argument("--nn-suit-margin", type=float, default=0.0,
                help="nn: margin for suits; the 4-way suit bank has a different distance scale, so it is "
                     "NOT inherited from --nn-margin. Leave-one-out says 0.001 lifts suit accuracy 0.94->0.99, "
                     "but on real frames it turned 9 correct suited reads into rank-only, so it stays off")
ap.add_argument("--nn-consensus", type=int, default=1,
                help="nn: score a rank by its N-th closest template instead of its closest one "
                     "(1 = nearest). 2 was measured on the audit set and cost 3 correct reads")
ap.add_argument("--nn-radius", type=float, default=0.0,
                help="nn: penalty on each template's spread within its own rank/suit class. "
                     "One clipped 8h crop sat 0.051 from the other 8h crops while real 8h crops are "
                     "0.012-0.018 apart, and it went on to outvote four genuine qheart crops in two other frames")
ap.add_argument("--nn-weight", default="centvar", choices=("centvar", "none"),
                help="nn: weight each glyph pixel by the variance of the rank/suit centroids there, so the "
                     "few columns that separate Q from 8 are not averaged away with blank background. "
                     "none = plain squared error; the distance scale differs, so --nn-dist/--nn-margin change with it")
ap.add_argument("--nn-wexp", type=float, default=1.0,
                help="nn: exponent on the centroid-variance weights. 1 = as measured; 2-3 separate confusable "
                     "pairs (q-vs-9) further but multiply the distance scale, so --nn-dist/--nn-margin must move with it")
ap.add_argument("--nn-card-white", type=float, default=0.05,
                help="fraction of white-paper pixels a slot must contain for a card to be there at all "
                     "(measured: empty felt is exactly 0.000, a card back is 0.12-0.16 from its white border)")
ap.add_argument("--nn-back-white", type=float, default=0.10,
                help="a slot that has a card but whose corner is below this white fraction is face-down "
                     "(measured corner white: back 0.00-0.03, faceup 0.53-0.73)")
ap.add_argument("--y-shift", default="0,-8,8,-16,16",
                help="vertical tries (px) for a slot whose corner yields no glyph at the calibrated y; "
                     "pass --y-shift 0 to disable")
ap.add_argument("--slot-anchor", choices=("band", "pip", "pip-y", "paper"), default="band",
                help="what a slot fallback window is anchored on. band (default) = the calibrated row; "
                     "paper = anchor y on the card's own top edge, read from the paper mask in the uncovered "
                     "left strip of the slot; pip = if the pip pass already found "
                     "a rank corner near this slot, re-anchor the whole slot window on that corner, so the "
                     "--y-shift tries refine the right card. The hero fan is staggered vertically by up to "
                     "half a card height (f02333: card tops at y=988 to y=1040 against a calibrated row at "
                     "983), and on the nominal row a try cuts the corner out of the NEIGHBOURING card instead "
                     "-- that is where the invented 7c at slot@431,dy8 came from. band = old behaviour.")
ap.add_argument("--slot-veto", choices=("off", "on"), default="off",
                help="when the pip pass already located a rank corner near a slot, stop the slot fallback "
                     "after the calibrated-y try: further --y-shift tries on that slot can slide the window "
                     "onto the card beside it (f02333: slot@431,dy8 invented 7c, conf 0.187). Measured, and "
                     "it costs more than it fixes: audit drops 83->81/86 and the 40-frame sample loses 12 of "
                     "270 reads, because those tries also recover real cards in a staggered fan. off = default")
ap.add_argument("--x-shift", default="0",
                help="horizontal tries (px) for a slot window, mirroring --y-shift. The slot grid is a fixed "
                     "pixel column, but a fanned hero hand slides across columns, so the window can straddle "
                     "two cards and its corner crop holds half of one glyph and half of the next -- the crops "
                     "the labeller marks junk, and where the invented cards come from (the same K-heart corner "
                     "read 9h then kd at f00373/f00123/f02483, three unrelated frames). With more than one "
                     "offset the slot keeps the candidate whose rank glyph is most completely inside its crop "
                     "instead of the first one that returned a rank.")
ap.add_argument("--pot-bank", nargs="?", const=None, default=False,
                help="read the 'Pot: <value>' line with this glyph bank (config/pot_glyphs.json when the "
                     "flag is given with no path). Omit the flag entirely to skip pot reading: the bank is "
                     "fitted from frames whose amount was read by eye, so an unlabelled table has none.")
ap.add_argument("--card-wp", choices=("band", "patch"), default="patch",
                help="what a corner patch's paper brightness is measured against. band (default) = the whole "
                     "hero/board band's white point; patch = that crop's own white point. When hero WINS the "
                     "client dims the three cards it is not using and leaves the other two bright, so the band "
                     "white point (f01657: 232) is the bright pair's level and the dimmed three sit far below "
                     "it -- their paper then fails the paper-fraction test and they are reported as card backs "
                     "(4h, kh, ks lost at f01657). A per-crop reference follows the dim overlay. off = old "
                     "behaviour, kept as default until measured.")
ap.add_argument("--card-wp-floor", type=float, default=120.0,
                help="with --card-wp patch: the darkest a crop's own white point may be before it is trusted as that crop's reference. Below it the crop is too dark for its own paper level to mean much, so the band reference is used instead. It decides which win-dim hero cards are still lost (f01657: 4h, ks).")
ap.add_argument("--clip-gate", choices=("off", "on"), default="off",
                help="refuse a slot read whose rank glyph touches the left or right edge of the corner crop. "
                     "A hero-fan slot is a fixed pixel column, so when the fan shifts, the window straddles two "
                     "cards and the crop holds half of one glyph plus half of the next -- that is the population "
                     "marked junk in the labeller, and it is where the invented 3h/ah at f01488 and the 9h for a "
                     "real kh at f00373 came from. Those crops cannot be fixed by labelling: there is no complete "
                     "glyph in them. on = reject the crop instead of forcing a read. off = default")
ap.add_argument("--dedupe", choices=("x", "xy"), default="x",
                help="identity key for two reads of one card: x = rank-glyph x within 20 px (default); "
                     "xy = also require the glyph y within 20 px. xy recovers f02333's qh (a correct read at "
                     "y=1040 that x-only merged into the 5d corner at y=989) but on the audit set it lands at "
                     "82/86 with 5 invented cards instead of 83/86 with 1, because one card read twice with a "
                     "pip 30 px out of place is then kept as two cards")
ap.add_argument("--nn-anchor-tol", type=float, default=20.0,
                help="how close (px, horizontally) a detected corner has to sit to a slot's expected corner "
                     "before it is trusted as that slot's anchor (default 20; the fan staggers in x too)")
ap.add_argument("--cards-weights", default=os.path.join(BASE, "runs", "cards", "best.pt"))
ap.add_argument("--slots", default=os.path.join(BASE, "config", "slots.json"),
                help="fixed-layout slot file; pass --slots '' to fall back to detector boxes")
ap.add_argument("--suit-colour", choices=["on", "off"], default="on",
                help="take the suit from pip INK COLOUR — this client paints hearts red, diamonds blue, clubs "
                     "green, spades black — and fall back to the glyph template where colour is ambiguous. Colour "
                     "ignores crop scale, so it survives the geometry drift that collapses the template to hearts")
ap.add_argument("--board", nargs=2, type=float, default=[0.38, 0.50],
                help="cy band that counts as community cards (measured: board cards sit at cy=0.43)")
ap.add_argument("--hero", nargs=2, type=float, default=[0.76, 1.0], help="cy band that counts as the hero hand")
ap.add_argument("--draw", action="store_true", help="write annotated frames to runs/table_state")
ap.add_argument("--json", default="", help="write all results to this json file")
ap.add_argument("--diag", action="store_true",
                help="report why each sampled slot produced nothing (occlusion vs threshold refusal)")
ap.add_argument("--dump-patches", default="",
                help="write every corner patch fed to the matcher into this folder, with a _meta.jsonl "
                     "sidecar, so tools/add_patches.py can turn the ones the matcher got wrong into "
                     "label-ready crops")
args = ap.parse_args(sys.argv[1:] if __name__ == "__main__" else [])

if args.cards_method == "cnn" and not os.path.isfile(args.cards_weights):
    sys.exit(f"no stage-2 weights at {args.cards_weights} — run tools/train_cards.py first")

DIAG = []
BRIGHT = {}
PATCHES = []      # --dump-patches: the corner patches seen while reading the current frame, with verdicts
CORNERS = []      # (role, px0, y_abs) of every rank corner the pip pass located, read or refused
CURFRAME = [""]   # ... plus the frame they came from, which the helpers below do not otherwise know
YSHIFT = [int(v) for v in args.y_shift.split(",") if v.strip() != ""]
XSHIFT = [int(v) for v in args.x_shift.split(",") if v.strip() != ""]
SLOTS = None
if args.slots and os.path.isfile(args.slots):
    with open(args.slots, encoding="utf-8") as fh:
        SLOTS = {k: v for k, v in json.load(fh).items() if not k.startswith("_")}
POT_BANK = None if args.pot_bank is False else pot_ocr.load_bank(args.pot_bank or None)

stage1 = device = None
if not SLOTS or args.cards_method == "cnn":
    # rcnn/train_cards import torch at module scope. They are imported here rather than
    # at the top because the slots.json + nn path uses none of it, and that import costs
    # ~3.2s of process startup — almost the whole 4.6s a single-frame run takes (the
    # frame itself is ~0.07s).
    import torch                      # used by read_frame's stage-1 preprocessor below
    import torchvision                # used by the stage-2 transforms below
    import rcnn
    stage1, device = rcnn.load()
if args.cards_method == "nn":
    cardnn = cn.GlyphNN(k=3, consensus=args.nn_consensus, radius=args.nn_radius, weight=args.nn_weight,
                        wexp=args.nn_wexp)
    if not cardnn.rows:
        sys.exit("no labelled corners in dataset/cards/labels.jsonl — run tools/label_cards.py first")
else:
    import train_cards as tc
    ck = torch.load(args.cards_weights, map_location="cpu", weights_only=False)
    body, proj, h_rank, h_suit, h_kind = tc.build(ck.get("arch", "tiny"), ck.get("size", 64))
    stage2 = torch.nn.ModuleDict({"body": body, "proj": proj, "rank": h_rank, "suit": h_suit, "kind": h_kind}).to(device)
    stage2.load_state_dict(ck["model"])
    stage2.eval()
    tf = torchvision.transforms.Compose([
        torchvision.transforms.Resize((ck.get("size", 64), ck.get("size", 64))),
        torchvision.transforms.ToTensor(),
        torchvision.transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])
    RANKS, SUITS = ck["ranks"], ck["suits"]


def classify(patch_bgr, margin=None, suit_margin=None):
    if args.cards_method == "nn":
        r = cardnn.classify(patch_bgr, thresh=args.nn_dist, suit_thresh=args.nn_suit_dist,
                            margin=args.nn_margin if margin is None else margin,
                            suit_margin=args.nn_suit_margin if suit_margin is None else suit_margin,
                            white_thresh=args.nn_back_white)
        if r["kind"] == "back":
            return {"kind": "back", "white": r.get("white")}
        if r["rank"] is None:
            return {"kind": "unsure", "why": "no rank glyph found"}
        out = {"kind": r["kind"], "rank_conf": r.get("rank_conf"), "suit_conf": r.get("suit_conf"),
               "rank_margin": r.get("rank_margin")}
        if r["kind"] == "faceup":
            out["rank"], out["suit"] = r["rank"], r["suit"]
        return out
    if ck.get("norm"):
        rgb, _ = glyph.canvas(patch_bgr, cell=ck.get("cell", 48), gap=ck.get("gap", 8))
    else:
        rgb = cv2.cvtColor(patch_bgr, cv2.COLOR_BGR2RGB)
    img = Image.fromarray(rgb)
    x = tf(img).unsqueeze(0).to(device)
    with torch.no_grad():
        f = stage2["proj"](stage2["body"](x))[0]
        k = torch.softmax(stage2["kind"](f)[0], 0)
        rk = torch.softmax(stage2["rank"](f)[0], 0)
        st = torch.softmax(stage2["suit"](f)[0], 0)
    kind = int(k.argmax())
    out = {"kind": tc.KIND[kind], "kind_conf": round(float(k[kind]), 3)}
    if out["kind"] == "faceup":
        r, s = int(rk.argmax()), int(st.argmax())
        if float(rk[r]) >= args.cards_thresh and float(st[s]) >= args.cards_thresh:
            out["rank"], out["suit"] = RANKS[r], SUITS[s]
            out["rank_conf"], out["suit_conf"] = round(float(rk[r]), 3), round(float(st[s]), 3)
        else:
            out["kind"] = "unsure"
    return out


def band_slots(bgr, y0, y1, card_w, pitch, max_cards):
    """Find card left edges in a horizontal band by colour-segmenting the white card faces.

    Cards are the only low-saturation, high-value pixels in these bands. In a fanned hand each
    card is drawn over the previous one, so a run of white is the exposed left edge of a card;
    a run much wider than one card is two cards that merged and gets split at the client's pitch.
    """
    hsv = cv2.cvtColor(bgr[int(y0):int(y1)], cv2.COLOR_BGR2HSV)
    white = ((hsv[..., 1] < 90) & (hsv[..., 2] > 175)).astype(np.uint8)
    white = cv2.morphologyEx(white, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    on = white.sum(0) > 0.35 * white.shape[0]
    slots, i = [], 0
    while i < len(on):
        if not on[i]:
            i += 1
            continue
        j = i
        while j < len(on) and on[j]:
            j += 1
        if j - i > 25:
            k = 1 if j - i < 1.5 * card_w else max(1, int(round((j - i - card_w) / pitch)) + 1)
            for n in range(k):
                slots.append([i + n * pitch, i + n * pitch + card_w])
        i = j
    return slots[:max_cards] if len(slots) <= max_cards else slots[:max_cards]


def band_wp(bgr, y0, y1):
    """Brightness of the brightest neutral surface in this band, i.e. its white point."""
    return float(np.percentile(bgr[int(y0):int(y1)].min(axis=2), 95))


def paper_frac(rect, wp):
    """Fraction of a patch that is card paper: bright for this band, and colourless.

    Paper is the only thing on this table that is both bright and neutral, and the colour half of the
    test is what makes it survive an overlay. A result banner halves the hero area (f03034: white
    point 122 against the board's 250), so a fixed value threshold sees no paper there at all and
    reports no hero hand, while the saturated pattern of a dimmed card back stays out of the count
    either way — the back/faceup margins calibrated on normal frames still hold.
    """
    mn, mx = rect.min(axis=2).astype(np.int16), rect.max(axis=2).astype(np.int16)
    return float((((mx - mn) <= 45) & (mn > 0.55 * wp)).mean())


def paper_top(bgr, x0, x1, ya, yb, wp, frac=0.5, run=6):
    """Topmost row of card paper in a narrow column: the top edge of the card standing there.

    Measure it in the strip the NEXT card does not cover (a fanned hand overlaps by more than half a
    card, so only the left ~0.45*card_w of a slot is guaranteed to be this card's own paper). The
    first row where that strip is paper for `run` consecutive rows is the card's top edge, which is
    what the slot window should be anchored on: the calibrated row is off by up to half a card height
    in a staggered fan, and a vertical try from the wrong row lands on the neighbouring card.
    """
    x0, x1, ya, yb = int(x0), int(x1), max(0, int(ya)), int(yb)
    seg = bgr[ya:yb, x0:x1]
    if seg.size == 0 or seg.shape[0] <= run:
        return None
    mn, mx = seg.min(axis=2).astype(np.int16), seg.max(axis=2).astype(np.int16)
    rows = ((((mx - mn) <= 45) & (mn > 0.55 * wp))).mean(axis=1)
    for i in range(len(rows) - run + 1):
        if rows[i:i + run].min() >= frac:
            return float(ya + i)
    return None


def clipped_glyph(patch, edge=1):
    """True when this corner crop has rank ink running into its left or right border.

    A slot is a fixed pixel column, but a fanned hero hand slides across columns, so a slot window can
    straddle two cards: the crop then holds part of one rank glyph and part of the next one. The matcher
    still returns a nearest template for that mash-up, which is where invented cards come from (f01488
    slot@460 invented 3h and ah, f00373 slot@463 read a real kh as 9h) -- and the same crops are the ones
    the labeller marks junk, because there is no complete glyph in them to learn from. A well-placed crop
    has the rank glyph ~3 px inside its window, so ink touching a vertical border is the geometry tell.
    """
    rb = glyph.rank_bbox(glyph.components(patch)[1])
    if rb is None:
        return True, None
    x, y, w, h = rb
    pw = patch.shape[1]
    return (x <= edge or x + w >= pw - edge), rb


def glyph_margin(patch):
    """How completely the rank glyph sits inside this crop: the smaller of its left/right paper margin.

    The counterpart to clipped_glyph used as a *choice* rather than a veto. When several window offsets all
    return a rank, the one whose glyph has paper on both sides is the crop that actually shows the card's
    corner, while a window straddling two cards yields a glyph pressed against a border. Scoring is safer
    than rejecting: --clip-gate measured 187/217 because edge-touching ink is normal in correct crops too,
    but among candidates for the SAME slot the most centred glyph is still the best one to read.
    """
    rb = glyph.rank_bbox(glyph.components(patch)[1])
    if rb is None:
        return -1.0
    x, _y, w, _h = rb
    return float(min(x, patch.shape[1] - (x + w)))


def note_patch(patch, role, where, verdict):
    """--dump-patches: keep the exact array the matcher looked at, verdict attached.

    The misreads and the refusals are the useful labels, and they only exist at the geometry this
    script happens to choose, so the crop has to be saved here rather than re-derived afterwards.
    """
    if args.dump_patches:
        PATCHES.append({"frame": CURFRAME[0], "role": role, "where": where, "kind": verdict["kind"],
                        "code": verdict.get("rank") and verdict["rank"] + (verdict.get("suit") or "?")[:1],
                        "conf": verdict.get("rank_conf"), "patch": patch.copy()})


SUIT_BGR = {"h": (50, 56, 232), "d": (213, 110, 56), "c": (45, 142, 77), "s": (16, 24, 26)}
# measured by clustering the index-pip ink of the labelled frames (tools/_suit_colour4.py): the client does
# NOT use the usual red/black suits, it gives every suit its own colour, which makes the suit a colour lookup.


def colour_suit(bgr, box):
    """Suit from pip ink colour inside a card box. Returns a suit letter, or None when the sample is thin.

    h/d/c are decided from saturated ink only (red / blue / green). Spades are the black-ink case, so they are
    inferred from the ABSENCE of saturated ink on a card that does have dark ink — otherwise JPEG halos around
    coloured pips, which are also dark, would be read as spades.
    """
    H, W = bgr.shape[:2]
    x0, y0, x1, y1 = (int(round(v)) for v in box)
    cw, ch = x1 - x0, y1 - y0
    if cw < 8 or ch < 8:
        return None
    qx0, qy0, qx1, qy1 = cg.corner_of(x0, cw, y0, y1)
    qx0, qy0 = max(0, int(qx0)), max(0, int(qy0))
    qx1, qy1 = min(W, int(qx1)), min(H, int(qy1))
    if qx1 - qx0 < 4 or qy1 - qy0 < 4:
        return None
    p = bgr[qy0:qy1, qx0:qx1].reshape(-1, 3).astype(np.int16)
    white = int(((p.min(axis=1) > 175) & (p.max(axis=1) - p.min(axis=1) <= 45)).sum())
    if white < 25:
        return None                                   # no paper here: this is felt or a card back
    # Only STRONGLY saturated pixels vote. The pale halo JPEG paints around a pip is still "saturated"
    # at a floor of 45, and being close to grey it sits nearest the mid-blue centroid, which made every
    # heart and club read as a diamond. A floor of 90 keeps real ink and drops the halos.
    strong = p[(p.max(axis=1) - p.min(axis=1)) > 90]
    if len(strong) >= 6:
        m = np.median(strong, axis=0)
        dist = [float(((m - np.array(SUIT_BGR[k], np.float32)) ** 2).sum()) for k in "hdc"]
        if min(dist) < 3.0 * 60.0 ** 2:               # ink must actually look like one of the three hues
            return "hdc"[int(np.argmin(dist))]
    dark = int((p.max(axis=1) < 110).sum())
    return "s" if dark >= max(10, 0.05 * white) else None


def pip_reads(bgr, role, y0, y1, card_w, card_h, wp=250.0):
    """Find rank glyphs inside a band and read each one where it actually is.

    The fixed slot grid assumes every hand is dealt to the same pixels, but this client re-centres
    the hero fan when the player holds fewer than five cards and slides it under the result banner —
    that is what produced most of the audited misses. A rank pip is by definition ink standing on
    white paper, so the pip is the reliable landmark, and glyph.canvas normalises scale so the crop
    around it does not have to be exact.
    """
    y0, y1 = int(y0), int(y1)
    sub = bgr[y0:y1]
    mn, mx = sub.min(axis=2).astype(np.int16), sub.max(axis=2).astype(np.int16)
    white = ((((mx - mn) <= 45) & (mn > 0.55 * wp))).astype(np.uint8)
    n, _, st, _c = cv2.connectedComponentsWithStats(1 - white, 8)
    # An index block is a rank glyph with a smaller suit symbol directly under it. Only the rank
    # is worth reading, so drop any blob that has another blob a pip-block above it at the same x:
    # a window around that lower symbol holds a suit and no rank, which is where the "suit but no
    # rank" reads and the rank-less labelling queue came from.
    cands = []
    for i in range(1, n):
        x, yy, w, h, area = (int(v) for v in st[i])
        if not (40 <= area <= 900 and 10 <= h <= 46 and 6 <= w <= 44):
            continue
        if float(white[max(0, yy - 6):yy + h + 6, max(0, x - 6):x + w + 6].mean()) < 0.5:
            continue  # ink with no paper around it: text or an icon, not a card corner
        cands.append((x, yy))
    cands = [c for c in cands
             if not any(o[0] - 6 <= c[0] <= o[0] + 6 and 10 <= c[1] - o[1] <= 50
                        for o in cands)]
    out = []
    for x, yy in cands:
        # Cut the same window a calibrated slot would cut. In the labelled crops the rank glyph sits
        # ~3 px inside that window, so the pip anchors the window instead of the slot grid: a crop
        # offset from the trained geometry picks up the big centre pip, which then wins the suit cell.
        pw, ph = int(round(0.40 * card_w)), int(round(0.40 * card_h))
        px0, py0 = max(0, x - 3), max(0, yy - 3)
        patch = sub[py0:py0 + ph, px0:px0 + pw]
        if patch.size == 0:
            continue
        if wp < 170.0:
            # glyph's ink mask is calibrated on white paper; a popup-dimmed face would otherwise be ink.
            patch = np.clip(patch.astype(np.float32) * (235.0 / wp), 0, 255).astype(np.uint8)
        rb = glyph.rank_bbox(glyph.components(patch)[1])
        if rb is None or abs((py0 + rb[1]) - yy) > 8:
            continue  # the topmost ink in this crop is not this pip: it belongs to another card
        CORNERS.append((role, px0, y0 + py0))
        c = classify(patch)
        note_patch(patch, role, f"pip@{px0},{y0 + py0}", c)
        if c["kind"] != "faceup":
            continue
        c.update({"role": role, "start": px0, "pipx": int(x), "pipy": int(y0 + py0 + rb[1]), "src": "pip",
                  "box": [px0, y0 + py0, px0 + card_w, y0 + py0 + card_h]})
        out.append(c)
    return out


def read_frame(nm, bgr=None):
    if bgr is None:
        bgr = cv2.imread(os.path.join(RAW, nm)) if not os.path.isabs(nm) else cv2.imread(nm)
    if bgr is None:
        return None
    H, W = bgr.shape[:2]
    det = None
    if not SLOTS:
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        x = torch.from_numpy(np.asarray(rgb, dtype=np.float32) / 255.0).permute(2, 0, 1).contiguous().to(device)
        with torch.no_grad():
            det = stage1([x])[0]
    cards = []
    POT_INFO = None
    DIAG.clear()
    BRIGHT.clear()
    PATCHES.clear()
    CORNERS.clear()
    CURFRAME[0] = nm
    if SLOTS:
        # Fixed-layout mode: this client always deals to the same pixel slots, so sample the
        # known board/hero slots directly. Recovers cards the detector misses in the overlapping
        # hero fan; a slot with no readable glyph is simply treated as empty.
        for role, sl in SLOTS.items():
            if role == "pot":
                continue   # the pot slot is a text band, not a card slot; handled separately below
            y0, y1 = float(sl["y"][0]), float(sl["y"][1])
            wp = band_wp(bgr, y0, y1)
            if wp < 170.0:
                BRIGHT[role] = round(wp, 1)
            if wp < 90.0:
                continue  # nothing in this band is bright enough to be a card face
            cards += pip_reads(bgr, role, y0, y1, int(sl["card_w"]), int(y1 - y0), wp)
            cand = []
            if sl.get("pitch"):
                cand += band_slots(bgr, y0, y1, sl["card_w"], sl["pitch"], sl.get("max_cards", 5))
            cand += [list(x) for x in sl["x"]]  # the calibrated row, in case segmentation misses a card
            xs, seen = [], []
            for a, b in cand:
                if all(abs(a - s) > 12 for s in seen):
                    xs.append([a, b])
                    seen.append(a)
            for sx0, sx1 in xs:
                cw = sx1 - sx0
                ch = int(y1 - y0)
                c, dy_used, back, patch = None, 0, False, None
                best = -1.0          # glyph completeness of the best faceup candidate under --x-shift
                # Anchor choice: the pip pass has already found where this card's rank corner really
                # is, and in the hero fan that can be 30-50 px below the calibrated row. Re-anchoring
                # on it (corner_of(bx, cw, ay, ay+ch) with ay/bx backed off by the 0.05 offsets)
                # reproduces the pip crop exactly at dy=0 and refines the SAME card at dy!=0,
                # whereas a dy try on the nominal row slides onto the neighbouring card.
                ay = ax = gy = None
                near = [(abs(px - (sx0 + 0.05 * cw)), px, cy) for r, px, cy in CORNERS
                        if r == role and abs(px - (sx0 + 0.05 * cw)) <= args.nn_anchor_tol]
                if near:
                    _, px_near, ay = min(near)
                    ay -= 0.05 * ch
                    if args.slot_anchor == "pip":
                        ax = px_near - 0.05 * cw
                    if args.slot_anchor not in ("pip", "pip-y"):
                        gy = None      # band mode: keep the calibrated row, use the corner only as a veto
                    else:
                        gy = ay
                if args.slot_anchor == "paper":
                    # Anchor y on where this card actually starts rather than on the calibrated row.
                    top = paper_top(bgr, sx0, sx0 + max(12, int(0.45 * cw)), y0 - 0.35 * ch, y1, wp)
                    if top is not None:
                        gy = top
                # The rows slide vertically as well as horizontally, and the bottom of the hero fan
                # is clipped by the frame edge and by result banners, so a slot that yields no glyph
                # at the calibrated y gets a few vertical tries before it is called empty.
                for dy, dx in [(d, 0) for d in YSHIFT] if len(XSHIFT) == 1 else [(d, e) for d in YSHIFT for e in XSHIFT]:
                    if ay is not None and dy != 0 and args.slot_veto == "on":
                        break   # this slot's corner was already located by the pip pass; a vertical try
                        # here cuts the index out of the card beside it (f02333 slot@431,dy8 -> invented 7c)
                    bx = (sx0 if ax is None else ax) + dx
                    by = (gy + dy) if gy is not None else (y0 + dy)
                    ry0, ry1 = max(0, int(by)), min(H, int(by + ch))
                    rect = bgr[ry0:ry1, max(0, int(bx)):min(W, int(bx + cw))]
                    # Is a card here at all? Empty felt has no neutral-bright paper; a card back still
                    # shows 0.07-0.16 from its white border. Without this, an undealt slot reads as a back.
                    if rect.size == 0 or paper_frac(rect, wp) <= args.nn_card_white:
                        continue
                    qx0, qy0, qx1, qy1 = cg.corner_of(bx, cw, by, by + ch)
                    qx0, qy0 = max(0, int(qx0)), max(0, int(qy0))
                    qx1, qy1 = min(W, int(qx1)), min(H, int(qy1))
                    if qx1 - qx0 < 4 or qy1 - qy0 < 4:
                        continue
                    patch = bgr[qy0:qy1, qx0:qx1]
                    ref = wp
                    if args.card_wp == "patch":
                        # A winning hand dims the three hero cards the client is not using, so this crop's
                        # own paper is the only honest reference for it -- the band's is the bright pair's.
                        lp = float(np.percentile(patch.min(axis=2), 95))
                        if lp > args.card_wp_floor:
                            ref = lp
                    if paper_frac(patch, ref) <= args.nn_back_white:
                        back, dy_used = True, dy  # faceup still wins if another shift finds a readable corner
                        continue
                    if ref < 170.0:
                        # the ink mask and the template bank are calibrated on white paper
                        patch = np.clip(patch.astype(np.float32) * (235.0 / ref), 0, 255).astype(np.uint8)
                    trial = classify(patch)
                    note_patch(patch, role, f"slot@{int(sx0)},dy{dy},dx{dx}", trial)
                    if trial["kind"] == "faceup" and args.clip_gate == "on" and clipped_glyph(patch)[0]:
                        DIAG.append({"role": role, "start": int(sx0), "why": "clipped glyph",
                                     "dy": dy, "read": trial.get("rank") and trial["rank"] + (trial.get("suit") or "?")[:1]})
                        continue   # ink runs out of the crop: this window straddles two cards, refuse the read
                    if trial["kind"] == "faceup":
                        if len(XSHIFT) == 1:
                            c, dy_used = trial, dy
                            break
                        # Several offsets read a rank: keep the one whose glyph sits most completely inside
                        # its crop, not the first one that answered. A straddling window still returns a
                        # template, which is how a K-heart comes out as 9h on one frame and kd on another.
                        m = glyph_margin(patch)
                        if m > best:
                            c, dy_used, best, patch = trial, dy, m, patch
                        continue
                    if trial["kind"] == "back":
                        back, dy_used = True, dy
                if c is None and back:
                    cards.append({"kind": "back", "role": role, "start": int(sx0), "dy": dy_used,
                                  "rank_conf": 0.0,
                                  "box": [int(sx0), int(y0 + dy_used), int(sx0 + cw), int(y1 + dy_used)]})
                    continue
                if c is None:
                    if patch is None:
                        continue  # no card in this slot at all (empty table or slot outside the band)
                    loose = classify(patch, margin=0.0, suit_margin=0.0)
                    DIAG.append({"role": role, "start": int(sx0),
                                 "why": "margin" if loose["kind"] == "faceup" else "no glyph",
                                 "loose": (loose.get("rank"), loose.get("suit")) if loose["kind"] == "faceup" else None})
                    continue
                c.update({"box": [int(sx0), int(y0 + dy_used), int(sx0 + cw), int(y1 + dy_used)],
                          "corner": [qx0, qy0, qx1, qy1], "start": int(sx0), "dy": dy_used,
                          "cx": round((sx0 + cw / 2) / W, 3), "cy": round((y0 + y1) / 2 / H, 3)})
                rb = glyph.rank_bbox(glyph.components(patch)[1])
                c["pipx"] = int(qx0 + rb[0]) if rb else None
                c["pipy"] = int(qy0 + rb[1]) if rb else None
                c["role"] = role
                cards.append(c)
        # Pot amount: the client prints it at centre screen, just above the board, as
        # 'Pot: <value>'. This is a text band, not a card slot, so it has its own path in
        # pot_ocr; see that module for why the glyphs are sliced by column projection.
        # The value goes through as both the raw glyph string and the chip count, so a
        # partial read is visible as text rather than silently becoming a wrong number.
        if POT_BANK and SLOTS.get("pot"):
            POT_INFO = pot_ocr.read_pot(bgr, SLOTS["pot"], POT_BANK)
        # Suit by ink colour first: the client's four suit colours are unambiguous, and a colour read does
        # not depend on the crop matching the trained geometry. The glyph keeps its suit only where colour
        # abstains (too little saturated ink in the corner), and rank always still comes from the glyph.
        if args.suit_colour == "on":
            for c in cards:
                if c["kind"] != "faceup":
                    continue
                s = colour_suit(bgr, c["box"])
                c["suit_tpl"] = c.get("suit")
                if s:
                    c["suit"] = s
                    c["suit_src"] = "colour"
        # The slot grid and the pip search can both find the same card. Two reads are the same card
        # when their rank glyphs land on the same pixels, which is a better identity key than the slot
        # start: a fanned hand shifts its slots by tens of pixels while the glyph stays put.
        # The y matters as much as the x here: in the hero fan the cards overlap horizontally by more
        # than half a card and are staggered vertically by up to half a card, so two DIFFERENT cards
        # share an x and differ only in y (f02333: a correct qh at y=1040 was thrown away as a
        # duplicate of the 5d read at y=989, 14 px away in x).
        keep = []
        for c in sorted(cards, key=lambda c: -c.get("rank_conf", 0.0)):
            dup = False
            for o in keep:
                if c["role"] != o["role"]:
                    continue
                a, b = c.get("pipx"), o.get("pipx")
                if a is not None and b is not None:
                    near = abs(a - b) <= 20
                    ca, cb = c.get("pipy"), o.get("pipy")
                    if near and ca is not None and cb is not None and args.dedupe == "xy":
                        near = abs(ca - cb) <= 20
                else:  # a face-down card has no glyph, so fall back to the slot start
                    lim = 20 if (c["kind"] == "back" or o["kind"] == "back") else 12
                    near = abs(c["start"] - o["start"]) <= lim
                if near:
                    dup = True
                    break
            if not dup:
                keep.append(c)
        cards = sorted(keep, key=lambda c: c["start"])
        # The client deals at most five cards per role, and they are five distinct cards, so a sixth
        # read is a second window on something already read. Drop repeated rank+suit codes first —
        # they cannot both be real — then the weakest remainder.
        for role in ("board", "hero"):
            same = [c for c in cards if c["role"] == role]
            seen, drop = set(), []
            for c in sorted(same, key=lambda c: -c.get("rank_conf", 0.0)):
                if c["kind"] != "faceup" or not c.get("suit"):
                    continue  # a rank-only read could belong to either of two cards, so it cannot collide
                key = c["rank"] + c["suit"][:1]
                if key in seen:
                    drop.append(c)
                else:
                    seen.add(key)
            if len(same) - len(drop) > 5:
                rest = [c for c in same if id(c) not in {id(d) for d in drop}]
                drop += sorted(rest, key=lambda c: -c.get("rank_conf", 0.0))[5:]
            for c in drop:
                DIAG.append({"role": role, "start": c["start"], "why": "over five",
                             "loose": (c["rank"] + (c.get("suit") or "?")[:1])
                             if c["kind"] == "faceup" else c["kind"]})
            cards = [c for c in cards if id(c) not in {id(d) for d in drop}]
    else:
        for box, sc in zip(det["boxes"].cpu(), det["scores"].cpu()):
            if float(sc) < args.thresh:
                continue
            x0, y0, x1, y1 = [float(v) for v in box.tolist()]
            for sx0, cw in cg.split_slots(x0, y0, x1, y1):
                qx0, qy0, qx1, qy1 = cg.corner_of(sx0, cw, y0, y1)
                qx0, qy0 = max(0, int(qx0)), max(0, int(qy0))
                qx1, qy1 = min(W, int(qx1)), min(H, int(qy1))
                if qx1 - qx0 < 4 or qy1 - qy0 < 4:
                    continue
                c = classify(bgr[qy0:qy1, qx0:qx1])
                cy = (y0 + y1) / 2 / H
                cx = (sx0 + cw / 2) / W
                c.update({"box": [int(sx0), int(y0), int(sx0 + cw), int(y1)], "corner": [qx0, qy0, qx1, qy1],
                          "cx": round(cx, 3), "cy": round(cy, 3), "det_conf": round(float(sc), 3)})
                c["role"] = ("board" if args.board[0] <= cy <= args.board[1]
                             else "hero" if args.hero[0] <= cy <= args.hero[1] else "seat")
                c["side"] = "left" if cx < 0.35 else "right" if cx > 0.65 else "mid"
                cards.append(c)
    if args.draw:
        out_dir = os.path.join(BASE, "runs", "table_state")
        os.makedirs(out_dir, exist_ok=True)
        ann = bgr.copy()
        for c in cards:
            col = {"faceup": (0, 255, 0), "back": (255, 0, 0), "junk": (120, 120, 120)}.get(c["kind"], (0, 165, 255))
            cv2.rectangle(ann, (c["box"][0], c["box"][1]), (c["box"][2], c["box"][3]), col, 2)
            lab = c.get("rank", "?") + (c.get("suit", "")[:1] if c.get("suit") else "")
            cv2.putText(ann, f"{c['role'][:2]} {lab}", (c["box"][0], max(12, c["box"][1] - 5)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.45, col, 1, cv2.LINE_AA)
        cv2.imwrite(os.path.join(out_dir, os.path.basename(nm)), ann, [cv2.IMWRITE_JPEG_QUALITY, 90])
    readable = [c for c in cards if c["kind"] == "faceup" and c.get("rank")]
    board = [c for c in readable if c["role"] == "board"]
    hero = [c for c in readable if c["role"] == "hero"]
    def code(c):
        return c["rank"] + ((c.get("suit") or "?")[:1])
    res = {"frame": os.path.basename(nm), "cards": len(cards), "readable": len(readable),
           "board": [code(c) for c in board],
           "hero": [code(c) for c in hero],
           "backs": sum(1 for c in cards if c["kind"] == "back"),
           "junk": sum(1 for c in cards if c["kind"] in ("junk", "unsure"))}
    if POT_INFO:
        res["pot"] = POT_INFO
    suited = [c for c in (board + hero) if c.get("suit")]
    seven = [(he.RV[c["rank"]], c["suit"]) for c in suited]
    bs = [(he.RV[c["rank"]], c["suit"]) for c in board if c.get("suit")]
    hs = [(he.RV[c["rank"]], c["suit"]) for c in hero if c.get("suit")]
    if len(hs) >= 2 and len(bs) >= 3:
        # PLO rules: the hand must use exactly two hole cards and three board cards,
        # which is what the client's own readout does (a free best-of-9 would be optimistic).
        best = None
        for hh in itertools.combinations(hs, 2):
            for bb in itertools.combinations(bs, 3):
                s = he.score5(list(hh) + list(bb))
                if best is None or s > best:
                    best = s
        cat, tie = best
        res["hand"] = he.HAND_NAME[cat]
        res["hand_code"] = (cat, tie)
        res["hand_from"] = 5
    elif len(bs) >= 5:
        # With fewer than two readable hole cards there is no legal PLO hand to report — the client
        # shows no readout in that case either. Report the board's own hand and say why it is not
        # hero's, rather than letting a board-only best hand masquerade as a playable one.
        cat, tie = he.best_hand(bs)
        res["board_hand"] = he.HAND_NAME[cat]
        res["hand_note"] = "hero unread" if len(hs) < 2 else "incomplete hero"
    if args.diag:
        res["dropped"] = [{"role": d["role"], "start": d["start"], "why": d["why"], "loose": d["loose"]}
                          for d in DIAG]
        res["bright"] = dict(BRIGHT)
        res["reads"] = [{"role": c["role"], "kind": c["kind"],
                         "code": code(c) if c["kind"] == "faceup" else None, "start": c.get("start"),
                         "pipx": c.get("pipx"), "dy": c.get("dy"), "conf": c.get("rank_conf")}
                        for c in cards]
    if args.dump_patches and PATCHES:
        out = args.dump_patches if os.path.isabs(args.dump_patches) else os.path.join(BASE, args.dump_patches)
        os.makedirs(out, exist_ok=True)
        stem = os.path.splitext(os.path.basename(nm))[0]
        with open(os.path.join(out, "_meta.jsonl"), "a", encoding="utf-8") as fh:
            for i, p in enumerate(PATCHES):
                fn = f"{stem}_{i:02d}.jpg"
                cv2.imwrite(os.path.join(out, fn), p["patch"])
                fh.write(json.dumps({"file": fn, "frame": p["frame"], "role": p["role"],
                                     "where": p["where"], "kind": p["kind"], "code": p["code"],
                                     "conf": p["conf"]}, ensure_ascii=False) + "\n")
        print(f"  dumped {len(PATCHES)} corner patches -> {out}")
    return res


if args.watch:
    # Live mode. This is the same warm process the batch path uses: cardnn and the pot
    # glyph bank are already loaded, so a frame costs ~0.1s and there is no per-frame
    # torch/startup tax (that startup was 4.6s of the 4.65s a fresh single-frame call
    # used to take). The recording is re-opened per read because ReLive keeps appending to
    # it; the mp4 index makes the seek to `next_t` cheap rather than a rescan from zero.
    import av
    import time as _time

    vpath = args.watch if os.path.isabs(args.watch) else os.path.join(BASE, args.watch)
    jpath = args.watch_out or os.path.join(BASE, "runs", "table_state", "live.jsonl")
    jpath = jpath if os.path.isabs(jpath) else os.path.join(BASE, jpath)
    os.makedirs(os.path.dirname(jpath), exist_ok=True)
    print(f"watching {vpath} every {args.watch_interval}s -> {jpath}", flush=True)

    # The recording is the whole 2560x1440 desktop; slots.json coordinates are in the
    # 744x1130 PPPoker-window crop the dataset frames use. config/window.json (written by
    # tools/calib_window.py) maps one to the other.
    WIN = None
    wpath = os.path.join(BASE, "config", "window.json")
    if os.path.isfile(wpath):
        with open(wpath, encoding="utf-8") as fh:
            WIN = {k: v for k, v in json.load(fh).items() if not k.startswith("_")}

    def to_crop(bgr):
        if not WIN:
            return bgr
        c = bgr[WIN["y"]:WIN["y"] + WIN["h"], WIN["x"]:WIN["x"] + WIN["w"]]
        return cv2.resize(c, (WIN["read_w"], WIN["read_h"]), interpolation=cv2.INTER_AREA)

    next_t = 0.0 if args.watch_from is None else float(args.watch_from)
    done = 0
    misses = 0
    with open(jpath, "a", encoding="utf-8") as fh:
        while args.watch_frames == 0 or done < args.watch_frames:
            got = None
            try:
                with av.open(vpath) as c:
                    s = c.streams.video[0]
                    c.seek(int(next_t / s.time_base), stream=s, backward=True)
                    for f in c.decode(s):
                        t = float(f.pts * s.time_base)
                        if t < next_t:
                            continue
                        got = (t, f.to_ndarray(format="bgr24"))
                        break
            except av.Error as e:
                print(f"  decode error at t={next_t:.1f}: {e}", flush=True)
            if got is None:
                # The recording has not reached this far yet: it is still being written.
                misses += 1
                if misses > 120:
                    print("no new frames for 2 minutes, stopping", flush=True)
                    break
                _time.sleep(max(0.25, args.watch_interval))
                continue
            misses = 0
            t, bgr = got
            bgr = to_crop(bgr)
            res = read_frame(f"live_t{int(round(t * 100)):d}", bgr=bgr)
            if res:
                res["t"] = round(t, 2)
                fh.write(json.dumps(res, ensure_ascii=False) + "\n")
                fh.flush()
                print(f"t={t:8.2f} cards={res['cards']} readable={res['readable']} "
                      f"board={','.join(res['board']) or '-'} hero={','.join(res['hero']) or '-'} "
                      f"hand={res.get('hand', '-')} pot={(res.get('pot') or {}).get('text', '-')}",
                      flush=True)
            done += 1
            next_t = t + args.watch_interval
    sys.exit(0)

names = args.images
if not names:
    allnames = sorted(f for f in os.listdir(RAW) if f.endswith(".jpg"))
    names = allnames[:: max(1, len(allnames) // args.n)][: args.n]
results = [r for r in (read_frame(nm) for nm in names) if r]
for r in results:
    print(f"{r['frame']}: cards={r['cards']} readable={r['readable']} backs={r['backs']} "
          f"board={','.join(r['board']) or '-'} hero={','.join(r['hero']) or '-'} hand={r.get('hand', '-')}")
if args.json:
    jpath = args.json if os.path.isabs(args.json) else os.path.join(BASE, args.json)
    os.makedirs(os.path.dirname(jpath), exist_ok=True)
    with open(jpath, "w", encoding="utf-8") as fh:
        json.dump(results, fh, indent=1)
    print("->", jpath)
