"""Why does the production colour suit read score worse than the offline one? Prints, per card, the truth code,
the glyph's suit and the colour's suit for a few audited frames."""
import json
import os
import sys

BASE = r"C:\Users\jacka\Documents\Strata\Workspace\poker"
TOOLS = os.path.join(BASE, "tools")
sys.path.insert(0, TOOLS)
sys.argv = ["table_state.py"]
import table_state as ts  # noqa: E402

truth = {k: v for k, v in json.load(open(os.path.join(BASE, "config", "audit_truth.json"), encoding="utf-8")).items()
         if not k.startswith("_") and not v.get("skip")}
frames = sorted(truth)[:8]
for f in frames:
    rec = ts.read_frame(f)
    if not rec:
        print(f, "unreadable")
        continue
    print(f"\n{f} truth hero={truth[f]['hero']} board={truth[f]['board']}")
    for role in ("hero", "board"):
        for c in rec["cards"]:
            if c.get("role") != role:
                continue
            print(f"  {role:5} box={c['box']} kind={c['kind']:6} "
                  f"code={c.get('rank','?')}{(c.get('suit') or '?')[:1]} tpl={(c.get('suit_tpl') or '?')[:1]} "
                  f"conf={c.get('rank_conf')} src={c.get('suit_src','-')}")
