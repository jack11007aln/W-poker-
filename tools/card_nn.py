"""Stage 2 as template matching instead of a neural net.

At ~200 labelled corners, nearest-neighbour over the scale-normalised glyph canvas
scores 0.88 rank / 0.93 suit on card faces that never appear in the labels, where the
small CNN only reaches 0.39. So table_state.py uses this by default and keeps the CNN
behind --cards-weights. Adding labels grows the template bank directly, which is the
cheapest way to buy accuracy here.

    py -3 tools/card_nn.py --eval          # accuracy + a distance cut worth using
"""
import argparse
import json
import os
from collections import Counter

import cv2
import numpy as np

import glyph  # same folder

HERE = os.path.dirname(os.path.abspath(__file__))
BASE = os.path.dirname(HERE)
CD = os.path.join(BASE, "dataset", "cards")
CROPS = os.path.join(CD, "crops")
LABELS = os.path.join(CD, "labels.jsonl")

RANKS = ["2", "3", "4", "5", "6", "7", "8", "9", "10", "j", "q", "k", "a"]
SUITS = ["club", "diamond", "heart", "spade"]


def load_labelled(path=LABELS):
    out = []
    for r in _rows(path):
        if not (r.get("rank") and r.get("suit")):
            continue
        p = os.path.join(CROPS, r["id"] + ".jpg")
        if not os.path.isfile(p):
            continue
        r["path"] = p
        out.append(r)
    return out


def load_backs(path=LABELS):
    """Patches labelled as a card back. They are not rank/suit templates: they exist so a
    face-down card is reported as a back instead of matching whichever face is closest."""
    out = []
    for r in _rows(path):
        if not r.get("back"):
            continue
        p = os.path.join(CROPS, r["id"] + ".jpg")
        if not os.path.isfile(p):
            continue
        r["path"] = p
        out.append(r)
    return out


def _rows(path=LABELS):
    if not os.path.isfile(path):
        return []
    out = []
    for line in open(path, encoding="utf-8"):
        try:
            out.append(json.loads(line))
        except ValueError:
            continue
    return out


class GlyphNN:
    """Nearest labelled rank glyph / suit pip, in normalised-canvas space."""

    def __init__(self, rows=None, cell=48, gap=8, k=3, backs=None, consensus=1, radius=0.0,
                 weight="centvar", wexp=1.0):
        self.rows = rows if rows is not None else load_labelled()
        self.cell, self.gap, self.k = cell, gap, k
        self.consensus = max(1, int(consensus))
        self.radius = float(radius)
        self.weight = str(weight)
        self.wexp = float(wexp)
        self.R, self.S, self.vmap = [], [], []
        for i, r in enumerate(self.rows):
            bgr = cv2.imread(r["path"])
            g = self._gray(bgr) if bgr is not None else None
            if g is None:
                continue
            self.R.append(g[0]); self.S.append(g[1])
            self.vmap.append(i)  # bank row -> rows index, so the two never drift apart
        self.R = np.stack(self.R).astype(np.float32) if self.R else np.zeros((0, cell * cell), np.float32)
        self.S = np.stack(self.S).astype(np.float32) if self.S else np.zeros((0, cell * cell), np.float32)
        # Per-template radius: how far this crop sits from the other crops of the same rank / suit.
        # A clipped or banner-dimmed crop is a poor template even when a human could read it: the new
        # 8h crop from the hero fan sat 0.051 from the other 8h crops while real 8h crops are 0.012-0.018
        # apart, and it went on to outvote four genuine qheart crops in two other frames.
        self.radR = self._radii(self.R, [self.rows[i]["rank"] for i in self.vmap])
        self.radS = self._radii(self.S, [self.rows[i]["suit"] for i in self.vmap])
        # Discriminative pixel weighting. Plain mean-squared error charges the same cost to blank
        # background as to the few columns that separate Q from 8, so a dim queen lost to a crisp
        # eight in three frames. Weighting by the variance of the class centroids at each pixel —
        # "positions where the ranks disagree" — put the queen back on top for both windows while
        # leaving the real 8 of the same frame closest to 8. Distances get larger, so --nn-dist
        # and --nn-margin are tuned against this scale, not the plain one.
        rlab = [self.rows[i]["rank"] for i in self.vmap]
        slab = [self.rows[i]["suit"] for i in self.vmap]
        self.wr = self._weights(self.R, rlab)
        self.ws = self._weights(self.S, slab)
        self.Rw = self.R * self.wr
        self.Sw = self.S * self.ws
        # Back templates use the whole patch, not the corner glyph: a face-down card has no rank
        # glyph to align on, but its printed pattern is the most consistent thing on the table.
        self.backs = backs if backs is not None else load_backs()
        self.B = []
        for r in self.backs:
            bgr = cv2.imread(r["path"])
            c = self._back_cell(bgr) if bgr is not None else None
            if c is not None:
                self.B.append(c)
        self.B = np.stack(self.B).astype(np.float32) if self.B else np.zeros((0, cell * cell), np.float32)

    def _radii(self, M, labels):
        """Median within-class distance for every template row; 0.0 for singletons and empty banks."""
        rad = np.zeros(len(labels), np.float32)
        for k in range(len(labels)):
            same = [j for j in range(len(labels)) if j != k and labels[j] == labels[k]]
            if same:
                rad[k] = float(np.median(np.mean((M[same] - M[k]) ** 2, axis=1)))
        return rad

    def _weights(self, M, labels):
        """sqrt of per-pixel variance across class centroids, normalised to mean 1.

        Multiplying bank and query by this turns the plain squared error into one that charges the
        pixels where the classes actually differ. "none" returns all ones, which is the plain metric.
        """
        if not len(M):
            return np.ones(self.cell * self.cell, np.float32)
        if self.weight == "none":
            return np.ones(M.shape[1], np.float32)
        cls = sorted(set(labels))
        cen = np.stack([M[[j for j, l in enumerate(labels) if l == c]].mean(axis=0) for c in cls])
        v = np.maximum(cen.var(axis=0), 1e-4 * max(float(cen.var(axis=0).max()), 1e-6))
        w = (v / v.mean()) ** self.wexp
        return np.sqrt(w / w.mean()).astype(np.float32)

    def _back_cell(self, patch):
        g = cv2.cvtColor(patch, cv2.COLOR_BGR2GRAY)
        g = cv2.resize(g, (self.cell, self.cell), interpolation=cv2.INTER_AREA)
        return g.astype(np.float32).ravel() / 255.0

    def _gray(self, patch):
        """Return (rank_cell, suit_cell) flattened 0..1, or None if no rank glyph is found."""
        comps = glyph.components(patch)[1]
        rb = glyph.rank_bbox(comps)
        if rb is None:
            return None
        sb = glyph.suit_bbox(comps, rb)
        canv, _ = glyph.canvas(patch, cell=self.cell, gap=self.gap)
        g = cv2.cvtColor(canv, cv2.COLOR_RGB2GRAY).astype(np.float32) / 255.0
        rank = g[:self.cell].ravel()
        suit = g[self.cell + self.gap:].ravel() if sb else np.full(self.cell * self.cell, 1.0, np.float32)
        return rank, suit

    def _vote(self, Q, T, labels, thresh, margin=0.0, rad=None):
        """Q: (n, dim) queries. Returns list of (label, best_distance, runner_up_distance).

        thresh rejects far glyphs outright. margin additionally refuses a match whose nearest
        template of a *different* label is almost as close — that is what a 10-vs-K or 3-vs-8
        mistake looks like, so refusing is cheaper than guessing.

        Two guards against a single untrustworthy template deciding the answer:
        consensus scores a class by its `consensus`-th closest template instead of its closest;
        radius (self.radius) adds each template's own within-class spread to its distance, so a
        clipped crop that sits far from the rest of its class has to be much closer to the query
        before it wins. Selection runs on the penalised score; thresh and margin stay on raw
        distances so the reported confidences keep their meaning.
        """
        res = []
        use = rad is not None and self.radius > 0.0
        for i in range(len(Q)):
            d = np.mean((T - Q[i]) ** 2, axis=1)
            s = d + self.radius * rad if use else d
            ok = np.nonzero(d <= thresh)[0] if thresh else np.argsort(d)[:max(self.k, 1)]
            if len(ok) == 0:
                srt = np.sort(d)
                res.append((None, float(srt[0]), float(srt[1]) if len(srt) > 1 else 1.0))
                continue
            byc, sc = {}, {}
            for j in ok:
                j = int(j)
                byc.setdefault(labels[j], []).append(float(d[j]))
                sc.setdefault(labels[j], []).append(float(s[j]))
            pick = {l: sorted(v)[min(self.consensus, len(v)) - 1] for l, v in sc.items()}
            lab = min(pick, key=lambda l: pick[l]) if pick else None
            if lab is None:
                srt = sorted(pick.values())
                res.append((None, srt[0], srt[1] if len(srt) > 1 else 1.0))
                continue
            d1 = min(byc[lab])
            d2 = min([x for l, v in byc.items() if l != lab for x in v] or [1.0])
            if margin and (d2 - d1) < margin:
                res.append((None, float(d1), float(d2)))
                continue
            res.append((lab, float(d1), float(d2)))
        return res

    def classify(self, patch, thresh=0.03, suit_thresh=None, margin=0.0, suit_margin=None,
                 back_thresh=0.10, white_thresh=0.18):
        """rank/suit for a corner patch; rank is None when nothing readable is found.

        The rank bank is 13-way and the suit bank 4-way, so their distance scales differ:
        pass suit_thresh separately. A card whose rank matches but whose suit does not is
        still reported as faceup with suit=None (rank-only read: good for pairs/quads, not flushes).

        Face-down cards are tested first, on paper colour: a faceup corner is white paper, this
        client's back is dark. Without that gate a back falls through to the nearest face template
        and invents a card, which is far worse than reporting nothing. (Whole-patch template
        matching on backs was measured and does not separate: the two labelled backs sit 0.107
        apart while the nearest real face is 0.061 from a back, so colour is the usable signal.)
        """
        white = float((patch.min(axis=2) > 170).mean())
        if white <= white_thresh:
            db = None
            if self.B.size:
                q = self._back_cell(patch)
                db = round(float(np.min(np.mean((self.B - q) ** 2, axis=1))), 4)
            return {"kind": "back", "rank": None, "suit": None, "white": round(white, 3),
                    "back_dist": db, "rank_dist": 1.0, "suit_dist": 1.0,
                    "rank_conf": 0.0, "suit_conf": 0.0}
        cells = self._gray(patch)
        if cells is None or not len(self.R):
            return {"kind": "unknown", "rank": None, "suit": None, "rank_dist": 1.0, "suit_dist": 1.0}
        rank, suit = cells
        rank_lab = [self.rows[i]["rank"] for i in self.vmap]
        suit_lab = [self.rows[i]["suit"] for i in self.vmap]
        sth = thresh if suit_thresh is None else suit_thresh
        smarg = 0.0 if suit_margin is None else suit_margin
        rv = self._vote(rank[None] * self.wr, self.Rw, rank_lab, thresh, margin, self.radR)[0]
        sv = self._vote(suit[None] * self.ws, self.Sw, suit_lab, sth, smarg, self.radS)[0]
        kind = "faceup" if rv[0] else "unsure"
        return {"kind": kind, "rank": rv[0], "suit": sv[0],
                "rank_dist": round(rv[1], 4), "suit_dist": round(sv[1], 4),
                "rank_margin": round(rv[2] - rv[1], 4), "suit_margin": round(sv[2] - sv[1], 4),
                "rank_conf": round(max(0.0, 1.0 - rv[1] / max(thresh, 1e-6)), 3) if rv[0] else 0.0,
                "suit_conf": round(max(0.0, 1.0 - sv[1] / max(sth, 1e-6)), 3) if sv[0] else 0.0}


def evaluate(nn, thresh_list, margin_list=(0.0,)):
    """Leave-one-face-out: a card face never votes on itself."""
    rows = nn.rows
    if not rows:
        raise SystemExit("no labelled patches — run tools/label_cards.py")
    Q = [None] * len(rows)
    for i, r in enumerate(rows):
        Q[i] = nn._gray(cv2.imread(r["path"]))
    bank = {i: b for b, i in enumerate(nn.vmap)}  # rows index -> template-bank row
    ident = [(r["rank"], r["suit"]) for r in rows]
    rank = [r["rank"] for r in rows]
    suit = [r["suit"] for r in rows]
    for th in thresh_list:
        for mg in margin_list:
            stats = {"rank": [0, 0, 0], "suit": [0, 0, 0]}  # correct, wrong, refused
            for i in bank:
                if Q[i] is None:
                    continue
                cand = [j for j in bank if j != i and ident[j] != ident[i]]
                if not cand:
                    continue
                for key, q, lab in (("rank", Q[i][0], [rank[j] for j in cand]),
                                    ("suit", Q[i][1], [suit[j] for j in cand])):
                    w = nn.wr if key == "rank" else nn.ws
                    bankm = nn.Rw if key == "rank" else nn.Sw
                    T = np.stack([bankm[bank[j]] for j in cand])
                    d = np.mean((T - (q * w)[None]) ** 2, axis=1)
                    rd = nn.radR[[bank[j] for j in cand]] if key == "rank" else nn.radS[[bank[j] for j in cand]]
                    s = d + nn.radius * rd if nn.radius > 0 else d
                    ok = [b for b in range(len(cand)) if not th or d[b] <= th]
                    if not ok:
                        stats[key][2] += 1
                        continue
                    byc, sc = {}, {}
                    for b in ok:
                        byc.setdefault(lab[b], []).append(float(d[b]))
                        sc.setdefault(lab[b], []).append(float(s[b]))
                    pick = {l: sorted(sv)[min(nn.consensus, len(sv)) - 1] for l, sv in sc.items()}
                    v = min(pick, key=lambda l: pick[l]) if pick else None
                    if v is None:
                        stats[key][2] += 1
                        continue
                    if mg:
                        same = [d[b] for b in range(len(cand)) if lab[b] == v]
                        diff = [d[b] for b in range(len(cand)) if lab[b] != v]
                        if not same or not diff or min(diff) - min(same) < mg:
                            stats[key][2] += 1
                            continue
                    stats[key][0 if v == (rank[i] if key == "rank" else suit[i]) else 1] += 1
            for key in ("rank", "suit"):
                c, w, r = stats[key]
                n = c + w + r
                cov = (c + w) / n if n else 0
                print(f"  dist<={th:<6} margin>={mg:<6} {key}: correct={c} wrong={w} refused={r} "
                      f"accuracy={c/max(c+w,1):.2f} coverage={cov:.2f} usable={c/max(n,1):.2f}")


def main():
    ap = argparse.ArgumentParser(description="template-match card corners against labelled glyphs")
    ap.add_argument("--eval", action="store_true")
    ap.add_argument("--k", type=int, default=3)
    ap.add_argument("--consensus", type=int, default=1,
                    help="score a class by its N-th closest template instead of its closest (1 = nearest)")
    ap.add_argument("--radius", type=float, default=0.0,
                    help="penalty multiplier on each template's within-class spread (0 = off)")
    ap.add_argument("--weight", default="centvar", choices=("centvar", "none"),
                    help="weight glyph pixels by variance across class centroids (none = plain squared error)")
    ap.add_argument("--wexp", type=float, default=1.0,
                    help="sharpen that weighting: exponent applied to the per-pixel centroid variance "
                         "(1 = as measured, 2-3 pushes confusable pairs like q-vs-9 further apart; distances grow)")
    ap.add_argument("--thresh", type=float, default=0.03)
    ap.add_argument("--margin", action="store_true", help="sweep runner-up margin thresholds")
    args = ap.parse_args()
    nn = GlyphNN(k=args.k, consensus=args.consensus, radius=args.radius, weight=args.weight, wexp=args.wexp)
    print(f"templates={len(nn.rows)} (rank bank {nn.R.shape}, suit bank {nn.S.shape})")
    if args.eval:
        margins = (0.0, 0.001, 0.002, 0.004, 0.008) if args.margin else (0.0,)
        evaluate(nn, [0.0, 0.004, 0.008, 0.015, 0.03, 0.06, 0.12], margins)


if __name__ == "__main__":
    main()
