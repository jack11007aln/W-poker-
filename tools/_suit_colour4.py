"""Suit by COLOUR, 4 classes, not 2.

This client does not use the usual red/black suits — each suit has its own colour, which is why the pips in
the annotated crops looked blue. So the suit decision can be a nearest-centroid colour lookup instead of a
glyph template. Proof: cluster the index-pip colour over the training frames (the f*.jpg set), label the 4
clusters by matching cluster counts to the labelled suit counts, then score on the 40 vid_t* frames and
compare against the template matcher.
"""
import collections
import itertools
import json
import os

import numpy as np
from PIL import Image

BASE = r"C:\Users\jacka\Documents\Strata\Workspace\poker"
RAW = os.path.join(BASE, "dataset", "raw")
RUNS = os.path.join(BASE, "runs")

slots = json.load(open(os.path.join(BASE, "config", "slots.json"), encoding="utf-8"))["hero"]
truth = {k: v for k, v in json.load(open(os.path.join(BASE, "config", "audit_truth.json"), encoding="utf-8")).items()
         if not k.startswith("_") and not v.get("skip") and v.get("hero")}
reads = {x["frame"]: x for x in json.load(open(os.path.join(RUNS, "ab_committed.json"), encoding="utf-8"))}

y0, y1, cw = slots["y"][0], slots["y"][1], slots["card_w"]


def pip_colour(path):
    """One colour vector per hero slot: mean RGB of the coloured ink in the index corner, or None if empty."""
    a = np.asarray(Image.open(path).convert("RGB")).astype(np.int16)
    out = []
    for sx in slots["x"]:
        cx0, cy0 = int(sx[0] + 0.05 * cw), int(y0 + 0.05 * (y1 - y0))
        cx1, cy1 = int(sx[0] + 0.45 * cw), int(y0 + 0.45 * (y1 - y0))
        p = a[cy0:cy1, cx0:cx1]
        sat = (p.max(axis=2) - p.min(axis=2)) > 45                 # coloured ink (rank + pip, printed in suit colour)
        dark = p.max(axis=2) < 110                                 # black ink
        white = (p.min(axis=2) > 175).mean()
        if white < 0.12:                                           # no card face here
            out.append(None)
            continue
        ink = p[sat | dark]
        out.append(ink.mean(axis=0) if len(ink) >= 4 else None)
    return out


train = [f for f in sorted(truth) if not f.startswith("vid_")]
test = [f for f in sorted(truth) if f.startswith("vid_")]
print(f"train {len(train)} frames / test {len(test)} frames")

X, owner = [], []
for f in train:
    for v in pip_colour(os.path.join(RAW, f)):
        if v is not None:
            X.append(v)
            owner.append(f)
X = np.array(X)
print(f"pip samples: {len(X)}")

rng = np.random.default_rng(0)
cen = X[rng.choice(len(X), 4, replace=False)].astype(float)
for _ in range(25):
    d = ((X[:, None, :] - cen[None]) ** 2).sum(-1)
    lab = d.argmin(1)
    new = np.array([X[lab == k].mean(0) if (lab == k).any() else cen[k] for k in range(4)])
    if np.allclose(new, cen, atol=0.5):
        break
    cen = new
d = ((X[:, None, :] - cen[None]) ** 2).sum(-1)
lab = d.argmin(1)

# label each cluster by the suit assignment that best explains the per-frame suit multisets
votes = collections.Counter()
for f in train:
    idx = [i for i, o in enumerate(owner) if o == f]
    if not idx:
        continue
    cs = collections.Counter(lab[i] for i in idx)
    ws = collections.Counter(c[-1] for c in truth[f]["hero"])
    best, bestn = None, -1
    for per in itertools.permutations(range(4)):                 # per[cluster] = suit index
        m = sum(min(cs[k], ws["shdc"[per[k]]]) for k in range(4))
        if m > bestn:
            best, bestn = per, m
    for k, s in enumerate(best):
        votes[(k, "shdc"[s])] += 1
best, bestn = None, -1
for per in itertools.permutations(range(4)):                     # per[cluster] = suit index
    n = sum(votes[(k, "shdc"[per[k]])] for k in range(4))
    if n > bestn:
        best, bestn = per, n
suit_of = {k: "shdc"[best[k]] for k in range(4)}
for k, sv in sorted(suit_of.items()):
    print(f"  cluster {k} -> {sv:>2}  colour RGB {tuple(int(v) for v in cen[k])}  "
          f"n={int((lab == k).sum())}")

tot = collections.Counter()
conf = collections.Counter()
for f in test:
    vecs = pip_colour(os.path.join(RAW, f))
    got = []
    for v in vecs:
        if v is None:
            continue
        k = int(np.argmin(((cen - v) ** 2).sum(-1)))
        got.append(suit_of[k])
    want = collections.Counter(c[-1] for c in truth[f]["hero"])
    gg = collections.Counter(got)
    tmpl = collections.Counter(c[-1] for c in reads[f]["hero"])
    both = collections.Counter(t for g, t in zip(got, (c[-1] for c in reads[f]["hero"])) if g)
    tot.update({"cards": sum(want.values()), "read": sum(gg.values()), "colour_ok": sum((gg & want).values()),
                "template_ok": sum((tmpl & want).values()), "template_read": sum(tmpl.values()),
                "hybrid_ok": sum((both & want).values())})
    for w in (want - gg).elements():
        conf[("missed_suit", w)] += 1
    for g in (gg - want).elements():
        conf[("extra_suit", g)] += 1

n = tot["cards"]
print(f"\ntest frames: {len(test)}, labelled hero cards: {n}")
print(f"colour: read {tot['read']}/{n} slots, of those right {tot['colour_ok']} "
      f"({tot['colour_ok']/max(tot['read'],1):.3f} when it speaks, {tot['colour_ok']/n:.3f} of all cards)")
print(f"template: read {tot['template_read']}/{n} slots, right {tot['template_ok']} "
      f"({tot['template_ok']/max(tot['template_read'],1):.3f} when it speaks, {tot['template_ok']/n:.3f} of all)")
print(f"colour first, template only where colour abstains: {tot['hybrid_ok']}/{n} ({tot['hybrid_ok']/n:.3f})")
print("colour errors:", dict(conf))
