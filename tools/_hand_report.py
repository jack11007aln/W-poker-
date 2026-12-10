"""Print the per-hand ledger (runs/table_state/hands.jsonl) as a compact hand history."""
import json
import os
from collections import Counter

BASE = r"C:\Users\jacka\Documents\Strata\Workspace\poker"
rows = [json.loads(l) for l in open(os.path.join(BASE, "runs", "table_state", "hands.jsonl"), encoding="utf-8")]

print(f"{len(rows)} hands")
rated = [h for h in rows if h.get("hand_name")]
print(f"  rated: {len(rated)}   hero=5 in: {sum(1 for h in rows if len(h['hero']) == 5)}"
      f"   board<3 (pre-flop): {sum(1 for h in rows if len(h['board']) < 3)}"
      f"   frames total: {sum(h['frames'] for h in rows)}")
print(f"  hands where frames disagreed on a hero card: {sum(1 for h in rows if h.get('disagree'))}")
print(f"  hands with rank-only suits: {sum(1 for h in rows if any(c.endswith('?') for c in h['hero'] + h['board']))}")
print(f"  hands with a suit guess in the rating: {sum(1 for h in rows if h.get('suit_guess'))}")
print("\nhand distribution:")
for k, v in Counter(h["hand_name"] for h in rated).most_common():
    print(f"   {v:3d}  {k}")

print("\nfull history:")
for h in rows:
    tag = ""
    if h.get("suit_guess"):
        tag += " ~suit"
    if h.get("disagree"):
        tag += f" !{h['disagree']}"
    if h.get("backs"):
        tag += f" back={h['backs']}"
    if h.get("junk"):
        tag += f" junk={h['junk']}"
    print(f"#{h['hand']:<3} t{h['t0']}-{h['t1']} {h['frames']}f  "
          f"board={','.join(h['board']) or '-':<16} hero={','.join(h['hero']) or '-':<20} "
          f"{h.get('hand_name') or '-'}{tag}")
