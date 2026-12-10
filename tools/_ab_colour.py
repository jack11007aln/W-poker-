"""A/B the colour suit read against the glyph suit read, on the 97 audited frames.

Same committed slot file for both runs, so the only difference is --suit-colour. Reports the exact
rank+suit code the ledger consumes, and separately the rank / suit split, so a suit regression cannot be
hidden behind a rank gain (or the other way round).
"""
import collections
import json
import os
import subprocess
import sys

BASE = r"C:\Users\jacka\Documents\Strata\Workspace\poker"
TOOLS = os.path.join(BASE, "tools")
RUNS = os.path.join(BASE, "runs")

truth = {k: v for k, v in json.load(open(os.path.join(BASE, "config", "audit_truth.json"), encoding="utf-8")).items()
         if not k.startswith("_") and not v.get("skip")}
frames = sorted(truth)
print(f"audited frames: {len(frames)}\n", flush=True)

for name, extra in (("colour-off", ["--suit-colour", "off"]), ("colour-on", ["--suit-colour", "on"])):
    dpath = os.path.join(RUNS, f"abcol_{name}.json")
    if not os.path.exists(dpath):
        r = subprocess.run([sys.executable, os.path.join(TOOLS, "table_state.py"), *frames,
                            "--json", dpath, *extra], cwd=TOOLS, capture_output=True, text=True)
        if not os.path.exists(dpath):
            print(f"{name:12} FAILED: {r.stderr[-400:]}")
            continue
    reads = {x["frame"]: x for x in json.load(open(dpath, encoding="utf-8"))}
    tot = collections.Counter()
    suitflip = []
    for f in frames:
        if f not in reads:
            continue
        for role in ("hero", "board"):
            want, got = collections.Counter(truth[f][role]), collections.Counter(reads[f][role])
            tot.update({role: sum(want.values()), f"{role}_ok": sum((got & want).values()),
                        f"{role}_miss": len(list((want - got).elements())),
                        f"{role}_extra": len(list((got - want).elements()))})
            # rank right but suit wrong, and suit right but rank wrong, counted per role
            wr = collections.Counter(x[:-1] for x in truth[f][role])
            gr = collections.Counter(x[:-1] for x in reads[f][role])
            tot[f"{role}_rankok"] += sum((wr & gr).values())
            ws = collections.Counter(x[-1] for x in truth[f][role] if not x.endswith("?"))
            gs = collections.Counter(x[-1] for x in reads[f][role] if not x.endswith("?"))
            tot[f"{role}_suitok"] += sum((ws & gs).values())
            tot[f"{role}_suittot"] += sum(ws.values())
    line = f"{name:12}"
    for role in ("hero", "board"):
        t = tot[role]
        line += (f"  {role} exact {tot[f'{role}_ok']}/{t} ({tot[f'{role}_ok']/max(t,1):.3f})"
                 f" rank {tot[f'{role}_rankok']}/{t} suit {tot[f'{role}_suitok']}/{tot[f'{role}_suittot']}"
                 f" miss={tot[f'{role}_miss']} extra={tot[f'{role}_extra']}")
    print(line, flush=True)
