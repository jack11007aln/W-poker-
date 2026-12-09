"""Measure single-frame reads vs the temporal vote on the stream frames that now have truth labels.

hand_vote.py can only report internal disagreement without labels; this scores both readings against
config/audit_truth.json for the vid_t*.jpg frames reviewed in the frame reviewer, which are the first truth
frames that come in multi-frame hands (the old f*.jpg set is one frame per hand, where voting is a no-op).
"""
import json
import os
from collections import Counter

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
STREAM = os.path.join(BASE, "runs", "table_state", "stream.jsonl")
TRUTH = os.path.join(BASE, "config", "audit_truth.json")

recs = []
with open(STREAM, encoding="utf-8") as fh:
    for line in fh:
        r = json.loads(line)
        r["stem"] = os.path.splitext(r["frame"])[0]
        recs.append(r)
by_name = {r["stem"]: r for r in recs}

hands = []
cur = []
for r in recs:
    if not cur:
        cur = [r]
        continue
    prev = cur[-1]
    if len(r["board"]) < len(prev["board"]) or len(set(r["hero"]) & set(prev["hero"])) < 2:
        hands.append(cur)
        cur = [r]
    else:
        cur.append(r)
if cur:
    hands.append(cur)


def vote_hero(h, stem=None):
    """Modal card per hero slot, with three guards the naive vote needed after measuring.

    * only frames showing the SAME number of hero cards vote for each other. Pre-flop a hand has 3 hero
      cards and later frames have 5, so the naive vote gave the pre-flop frame two cards it never showed
      (vid_t00350 voted up to 10c,4d,7s,9d,kh against a truth of 4d,7s,kh).
    * a hand of 1-2 frames gets no vote at all: with two frames that disagree every card has support 1,
      so the support rule deleted the whole hero list (vid_t00100/00110 -> voted=empty).
    * an exact tie keeps this frame's own read rather than Counter's arbitrary pick (vid_t00330 went
      10h -> 10c on a 2-2 split).
    """
    if len(h) < 3:
        rec = by_name.get(stem)
        return list(rec["hero"]) if rec is not None else []
    own = by_name.get(stem)
    n = len(own["hero"]) if own is not None else max(len(r["hero"]) for r in h)
    pool = [r for r in h if len(r["hero"]) == n] or h
    slots = []
    for i in range(n):
        vals = [r["hero"][i] for r in pool if len(r["hero"]) > i]
        if not vals:
            slots.append(None)
            continue
        cnt = Counter(vals)
        top, k = cnt.most_common(1)[0]
        if k * 2 <= len(vals) and own is not None and i < len(own["hero"]):
            slots.append(own["hero"][i])          # no majority in this pool: trust this frame
            continue
        slots.append(top if k >= 2 or len(pool) == 1 else None)
    return [c for c in slots if c]


with open(TRUTH, encoding="utf-8") as fh:
    truth = json.load(fh)

rows = []
for fn, t in truth.items():
    if not fn.startswith("vid_t") or t.get("skip") or not isinstance(t, dict):
        continue
    stem = os.path.splitext(fn)[0]
    rec = by_name.get(stem)
    if rec is None:
        continue
    hand = next((h for h in hands if rec in h), None)
    rows.append((stem, set(t["hero"]), set(rec["hero"]), set(vote_hero(hand, stem)), len(hand)))

s_ok = v_ok = s_fp = v_fp = s_ms = v_ms = 0
tot = 0
for stem, want, single, voted, nf in rows:
    s_ok += len(single & want)
    v_ok += len(voted & want)
    s_fp += len(single - want)
    v_fp += len(voted - want)
    s_ms += len(want - single)
    v_ms += len(want - voted)
    tot += len(want)
    flag = "" if single == voted else "   <- vote changed it"
    if flag:
        print(f"{stem} ({nf}f) truth={','.join(sorted(want))}\n   single={','.join(sorted(single))}"
              f"\n   voted ={','.join(sorted(voted))}{flag}")

print(f"\nhero cards over {len(rows)} frames (expected {tot}):")
print(f"  single frame : correct={s_ok} invented={s_fp} missed={s_ms}"
      f"  recall={s_ok/tot:.3f} precision={s_ok/max(1,s_ok+s_fp):.3f}")
print(f"  voted hand   : correct={v_ok} invented={v_fp} missed={v_ms}"
      f"  recall={v_ok/tot:.3f} precision={v_ok/max(1,v_ok+v_fp):.3f}")
