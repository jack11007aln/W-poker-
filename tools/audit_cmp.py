"""Score a table_state run against the eye-audited ground truth in config/audit_truth.json.

Usage:
  py -3 tools/table_state.py <frames...> --json runs/table_state/diag.json
  py -3 tools/audit_cmp.py runs/table_state/diag.json

Card codes are rank + suit initial ("qh"); "q?" is a rank-only read, counted as a miss for
flush purposes but reported separately so a threshold change cannot hide behind it.
"""
import collections
import json
import os
import sys

import rcnn

BASE = rcnn.BASE
TRUTH = os.path.join(BASE, "config", "audit_truth.json")

res_path = sys.argv[1] if len(sys.argv) > 1 else os.path.join(BASE, "runs", "table_state", "diag.json")
truth = {k: v for k, v in json.load(open(TRUTH, encoding="utf-8")).items() if not k.startswith("_")}
runs = json.load(open(res_path, encoding="utf-8"))

tot = collections.Counter()
for r in runs:
    f = r["frame"]
    if f not in truth:
        continue
    if truth[f].get("skip"):          # marked "not a table state" in label_frames.py: popup, folded, ...
        print(f"{f} skipped ({truth[f]['skip']})")
        continue
    for role in ("board", "hero"):
        ct, cp = collections.Counter(truth[f][role]), collections.Counter(r[role])
        ok = sum((cp & ct).values())
        extra = list((cp - ct).elements())
        miss = list((ct - cp).elements())
        rank_only = [x for x in extra if x.endswith("?")]
        # an extra counts as a WRONG read when its rank is one this role really holds (right card,
        # wrong suit or a 9-read-as-5); anything else is an invented card (false positive).
        want = collections.Counter(x[:-1] for x in truth[f][role])
        wrong = [x for x in extra if x not in rank_only and want[x[:-1]] > 0]
        fp = [x for x in extra if x not in wrong and x not in rank_only]
        tot.update({"ok": ok, "true": sum(ct.values()), "wrong": len(wrong), "fp": len(fp),
                    "rank_only": len(rank_only), "miss": len(miss)})
        print(f"{f} {role:5} ok={ok}/{sum(ct.values())} wrong={wrong} fp={fp} "
              f"rank_only={rank_only} missed={miss}")
t = tot
print(f"\nTOTAL ok={t['ok']}/{t['true']}  recall={t['ok']/max(t['true'],1):.3f} "
      f"precision={t['ok']/max(t['ok']+t['wrong']+t['fp'],1):.3f} "
      f"wrong={t['wrong']} false_pos={t['fp']} rank_only={t['rank_only']} missed={t['miss']}")
