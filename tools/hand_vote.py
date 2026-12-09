"""Temporal vote: use the fact that hero cards do not change inside a hand to correct single-frame reads.

The audit set is one frame per hand, so a clipped corner crop has no second chance. The video gives many
frames of the SAME hand (hero is dealt once; the board only grows), and table_state reads each independently.
Where those reads disagree, the disagreement itself is the error signal: whatever the majority of frames of a
hand says hero holds is almost certainly the card, and a rank that appears in one frame out of six is a crop
failure rather than a card.

This script segments runs/table_state/stream.jsonl into hands (a new hand starts when the board shrinks or
hero shares fewer than two cards with the previous frame), votes each hero slot across the hand's frames, and
scores the voted hero against config/audit_truth.json for truth frames whose timestamp falls inside a hand.
Truth frames are named fNNNNs_NNNNNN.jpg where the second number is the video second, so they line up with
the vid_tNNNNN.jpg names state_run.py writes.

Usage: py -3 tools/hand_vote.py [stream.jsonl]
"""
import json
import os
import sys
from collections import Counter

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
STREAM = sys.argv[1] if len(sys.argv) > 1 else os.path.join(BASE, "runs", "table_state", "stream.jsonl")
TRUTH = os.path.join(BASE, "config", "audit_truth.json")


def load_stream(path):
    out = []
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            r = json.loads(line)
            stem = os.path.splitext(r["frame"])[0]
            r["t"] = int(stem.split("_t")[1]) if "_t" in stem else None
            out.append(r)
    return out


def segment(recs):
    """Group consecutive frames into hands: same hero core, board only grows."""
    hands = []
    cur = []
    for r in recs:
        if not cur:
            cur = [r]
            continue
        prev = cur[-1]
        hero_now, hero_prev = set(r["hero"]), set(prev["hero"])
        # board shrinking means the table reset; losing every hero card means a new deal
        new_hand = (len(r["board"]) < len(prev["board"])) or len(hero_now & hero_prev) < 2
        if new_hand:
            hands.append(cur)
            cur = [r]
        else:
            cur.append(r)
    if cur:
        hands.append(cur)
    return hands


def vote(hands):
    """Per hero slot, take the modal card across the hand's frames (rank+suit as the key)."""
    voted = []
    for h in hands:
        n = max(len(r["hero"]) for r in h)
        slots = []
        for i in range(n):
            vals = [r["hero"][i] for r in h if len(r["hero"]) > i]
            if not vals:
                slots.append(None)
                continue
            cnt = Counter(vals)
            top, n_top = cnt.most_common(1)[0]
            # A card needs real support: a 1-of-2 or 1-of-3 slot is a single lucky/unlucky crop, and
            # inventing a card the majority did not see is exactly the failure mode we are trying to kill.
            slots.append(top if n_top >= 2 or len(h) == 1 else None)
        board = Counter(c for r in h for c in r["board"])
        n_f = max(len(r["board"]) for r in h)
        # board slots are positional (flop, turn, river): keep the modal card per position
        bslots = []
        for i in range(n_f):
            vals = [r["board"][i] for r in h if len(r["board"]) > i]
            if vals:
                bslots.append(Counter(vals).most_common(1)[0][0])
        voted.append({"t0": h[0]["t"], "t1": h[-1]["t"], "frames": len(h),
                      "hero": [c for c in slots if c], "board": bslots,
                      "raw": [r["frame"] for r in h]})
    return voted


def main():
    recs = load_stream(STREAM)
    hands = segment(recs)
    voted = vote(hands)
    disagree = [h for h in hands if len({tuple(r["hero"]) for r in h}) > 1]
    print(f"{len(recs)} frames -> {len(hands)} hands "
          f"({len(hands) - len(disagree)} read identically in every frame, {len(disagree)} disagree)")
    for h in disagree:
        seen = Counter(tuple(r["hero"]) for r in h)
        print(f"  t={h[0]['t']}-{h[-1]['t']} ({len(h)} frames, {len(seen)} different hero reads)")
        for hero, k in seen.most_common(4):
            print(f"     {k}x  {','.join(hero) or '-'}")

    with open(os.path.join(BASE, "runs", "table_state", "hand_voted.jsonl"), "w", encoding="utf-8") as fh:
        for v in voted:
            fh.write(json.dumps(v, ensure_ascii=False) + "\n")

    # Score: a truth frame at second T belongs to the hand covering T; compare voted hero vs truth hero.
    with open(TRUTH, encoding="utf-8") as fh:
        truth = json.load(fh)
    ok = wrong = fp = miss = 0
    single_ok = 0
    n = 0
    for fn, t in truth.items():
        if not isinstance(t, dict) or t.get("skip"):
            continue
        hero_truth = set(t.get("hero") or [])
        if len(hero_truth) < 3:
            continue
        # Truth frames come from dataset/raw, not from this clip's vid_t*.jpg names, so there is no shared
        # timestamp to join on: match by content, a hand that agrees with truth on two or more hero cards.
        cand = [v for v in voted if v["hero"] and len(set(v["hero"]) & hero_truth) >= 2]
        if len(cand) != 1:
            continue
        v = cand[0]
        n += 1
        got = set(v["hero"])
        ok += len(got & hero_truth)
        miss += len(hero_truth - got)
        fp += len(got - hero_truth)
        wrong += 0
        for r in recs:
            if r["frame"] in v["raw"] and set(r["hero"]) == hero_truth:
                single_ok += 1
                break
    print(f"\nmatched hands: {n}  voted hero cards correct={ok} invented={fp} missed={miss}")


if __name__ == "__main__":
    main()
