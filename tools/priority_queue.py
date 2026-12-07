"""Rank the UNLABELLED card patches by how much labelling one of them would teach the matcher.

The template bank already holds ~51 distinct faces, i.e. nearly the whole deck, so new *faces* are
rare. What is missing is extra instances of the confusable ranks: the errors are 10-vs-K, 3-vs-8,
5-vs-6, where the winning template and the runner-up template are almost the same distance away.
Those patches, plus the ones whose suit the matcher refuses, are the cheapest accuracy left.

Usage:  py -3 tools/priority_queue.py [--n 40] [--ranks 10,K,3,8,5,6]
Writes dataset/cards/queue.json; feed it to the labeller with
  py -3 tools/label_cards.py --queue dataset/cards/queue.json
"""
import argparse
import json
import os

import cv2

import card_nn as cn
import rcnn

BASE = rcnn.BASE
CARDS = os.path.join(BASE, "dataset", "cards")

ap = argparse.ArgumentParser(description=__doc__)
ap.add_argument("--n", type=int, default=40, help="how many patches to put in the queue")
ap.add_argument("--ranks", default="10,K,3,8,5,6", help="ranks whose glyph shapes get confused")
ap.add_argument("--suit-weight", type=float, default=2.0, help="extra score for patches whose suit was refused")
args = ap.parse_args()

nn = cn.GlyphNN()
CONFUSABLE = set(args.ranks.split(","))

labels = {}
lp = os.path.join(CARDS, "labels.jsonl")
if os.path.exists(lp):
    with open(lp, encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                rec = json.loads(line)
                labels[rec["id"]] = rec

with open(os.path.join(CARDS, "manifest.json"), encoding="utf-8") as fh:
    man = json.load(fh)

rows = []
for p in man["patches"]:
    pid = p["id"]
    if pid in labels:
        continue                                    # already taught
    img = cv2.imread(os.path.join(CARDS, "crops", pid + ".jpg"))
    if img is None:
        continue
    r = nn.classify(img)
    d1 = r["rank_dist"]
    marg = r.get("rank_margin", 0.0)
    if r["rank"] is None:
        why, score = "no glyph", 0.0                # nothing for a template to add
    else:
        why = []
        score = float(p.get("count", 1))            # how often this appearance occurs
        if r["rank"] in CONFUSABLE:
            score *= 3.0
            why.append("rank " + r["rank"])
        if marg < 0.004:
            score *= 2.0                            # winner barely beats the runner-up
            why.append("margin %.4f" % marg)
        if r["suit"] is None:
            score += args.suit_weight * p.get("count", 1)
            why.append("suit refused")
        elif r["suit_dist"] > 0.03:
            score *= 1.5
            why.append("suit far")
        why = " ".join(why) or "clean"
    if p.get("seen_as"):
        # add_patches.py imported this crop because table_state.py failed on it in a frame whose cards
        # are known by eye, which is stronger evidence than any distance the matcher reports here.
        score = max(score, 100.0)
        why = ("audited miss: " + str(p.get("predicted") or p["seen_as"])).strip()
    rows.append({"id": pid, "count": p.get("count", 1), "pred_rank": r["rank"],
                 "pred_suit": r["suit"], "rank_dist": d1, "rank_margin": marg,
                 "why": why, "score": round(score, 2)})

rows.sort(key=lambda r: -r["score"])
queue = rows[: args.n]
out = os.path.join(CARDS, "queue.json")
with open(out, "w", encoding="utf-8") as fh:
    json.dump([{"id": q["id"], "score": q["score"], "why": q["why"],
                "pred_rank": q["pred_rank"], "pred_suit": q["pred_suit"]} for q in queue], fh, indent=1)

print(f"unlabelled patches={len(rows)}  queue={len(queue)} -> {out}")
print(f"{'id':>10} {'inst':>5} {'pred':>7} {'margin':>7}  why")
for q in queue:
    pred = (q["pred_rank"] or "?") + ((q["pred_suit"] or "?")[:1])
    print(f"{q['id']:>10} {q['count']:>5} {pred:>7} {q['rank_margin']:>7.4f}  {q['why']}")
