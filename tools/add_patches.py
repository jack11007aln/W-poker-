"""Turn table_state.py's --dump-patches output into label-ready crops in dataset/cards.

The remaining misreads and refusals only exist at the corner geometry table_state happens to choose
(pip-anchored crops inside the hero fan, patches dimmed by a result banner), so they never reach the
harvested crop set. This folds them in: each patch is dHashed and compared against the crops already
in dataset/cards/crops, an existing match just bumps that card's instance count, and a genuinely new
face is copied in as the next p##### id with a manifest entry. The web labeller and
tools/priority_queue.py then see them like any other crop.

Run:  py -3 tools/table_state.py <frames> --dump-patches runs/patches --json runs/x.json
      py -3 tools/add_patches.py runs/patches            # then label, then priority_queue
      --ham 6   Hamming distance that counts as the same card face (same as harvest_cards)
      --dry     report what would be added, write nothing
"""
import argparse
import glob
import json
import os
import shutil

import cv2

ap = argparse.ArgumentParser(description=__doc__)
ap.add_argument("src", help="folder written by table_state.py --dump-patches")
ap.add_argument("--ham", type=int, default=6)
ap.add_argument("--all", action="store_true", help="import every patch, not only the ones the matcher got wrong")
ap.add_argument("--dry", action="store_true")
args = ap.parse_args()

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CARDS = os.path.join(BASE, "dataset", "cards")
CROPS = os.path.join(CARDS, "crops")
MANIFEST = os.path.join(CARDS, "manifest.json")


def dhash(img_bgr, size=8):
    """Same signature as harvest_cards.py: 8x8 gradient bits, so hashes are directly comparable."""
    g = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    g = cv2.resize(g, (size + 1, size), interpolation=cv2.INTER_AREA)
    bits = 0
    for row in g:
        for i in range(size):
            bits = (bits << 1) | int(row[i] < row[i + 1])
    return bits


if not os.path.isfile(MANIFEST):
    raise SystemExit(f"no {MANIFEST} — run tools/harvest_cards.py first")
man = json.load(open(MANIFEST, encoding="utf-8"))
reps = man["patches"]
have = [(int(r["hash"], 16) if isinstance(r["hash"], str) else int(r["hash"]), r) for r in reps]
next_id = 1 + max(int(r["id"][1:]) for r in reps)
freq = max(int(r.get("freq_rank", 0)) for r in reps) + 1

metas = []
for line in open(os.path.join(args.src, "_meta.jsonl"), encoding="utf-8"):
    if line.strip():
        metas.append(json.loads(line))

TRUTH = {}
tp = os.path.join(BASE, "config", "audit_truth.json")
if os.path.isfile(tp):
    TRUTH = {k: v for k, v in json.load(open(tp, encoding="utf-8")).items() if not k.startswith("_")}


def worth(m):
    """Why this patch is worth a label, or None if it is not.

    A patch the matcher already read correctly is one more instance of a face the template bank
    holds; a refusal or a misread is the piece that is missing, and it is the one whose geometry only
    this run produced.
    """
    if args.all:
        return "imported anyway"
    if m["kind"] != "faceup":
        if ",dy" in m["where"] and not m["where"].endswith("dy0"):
            return None  # a vertical retry on a slot that holds nothing: near-duplicate of the dy0 window
        # A refusal is worth a label even when the matcher saw no rank: on the hero fan the rank is
        # often clipped by the next card but still readable by eye, and that is the case the bank lacks.
        return m["kind"]
    want = TRUTH.get(m["frame"], {}).get(m["role"])
    if want is None:
        return "frame not audited"
    if m["code"] not in want:
        return f"read {m['code']} but the hand was {','.join(want)}"
    return None


added, dupes, correct = [], 0, 0
for m in metas:
    why = worth(m)
    if why is None:
        correct += 1
        continue
    p = os.path.join(args.src, m["file"])
    img = cv2.imread(p)
    if img is None:
        continue
    h = dhash(img)
    hit = next((r for hv, r in have if bin(hv ^ h).count("1") <= args.ham), None)
    if hit is not None:
        dupes += 1
        if not args.dry:
            hit["count"] = int(hit.get("count", 1)) + 1
        continue
    cid = f"p{next_id:05d}"
    next_id += 1
    rep = {"hash": f"{h:016x}", "id": cid, "count": 1,
           "srcs": [f"{m['frame']}#{m['role']}#{m['where']}"],
           "w": img.shape[1], "h": img.shape[0], "k": 1, "freq_rank": freq,
           "seen_as": m["kind"], "predicted": m["code"]}
    freq += 1
    have.append((h, rep))
    added.append((rep, m, why))

print(f"{len(metas)} patches read: {len(added)} new faces, {dupes} already in the crop set, "
      f"{correct} skipped as already read correctly")
for rep, m, why in added:
    print(f"  {rep['id']}  {rep['w']}x{rep['h']}  {m['frame'][:7]} {m['role']:5s} {m['where']:18s} "
          f"said {m['kind']}{' ' + str(m['code']) if m['code'] else '':6s}  {why}")
if args.dry:
    print("dry run, nothing written")
    raise SystemExit(0)
if not added:
    print("nothing new to add")
    raise SystemExit(0)

for rep, m, _ in added:
    shutil.copy(os.path.join(args.src, m["file"]), os.path.join(CROPS, rep["id"] + ".jpg"))
    reps.append(rep)
man["unique"] = len(reps)
man["appended_by_add_patches"] = len(added)
with open(MANIFEST, "w", encoding="utf-8") as fh:
    json.dump(man, fh, indent=1)
print(f"manifest now holds {len(reps)} crops — queue them with tools/priority_queue.py")
