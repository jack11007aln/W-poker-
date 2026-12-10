"""A/B the hero slot band (y 983-1107 -> 983-1094): re-read the audited frames and the whole clip.

Runs, in order, and logs everything to runs/rerun_grid.log:
  1. table_state over the frames listed in config/audit_truth.json  -> audit_cmp score
  2. state_run --dry-run over all dataset/raw/vid_t*.jpg            -> stream.jsonl + hands.jsonl
Board slots are untouched by the config change under test.
"""
import glob
import json
import os
import subprocess
import sys

BASE = r"C:\Users\jacka\Documents\Strata\Workspace\poker"
TOOLS = os.path.join(BASE, "tools")
RAW = os.path.join(BASE, "dataset", "raw")
RUNS = os.path.join(BASE, "runs")
PY = sys.executable


def run(cmd, tag):
    print(f"\n=== {tag}: {' '.join(cmd[:4])} ...", flush=True)
    r = subprocess.run(cmd, cwd=TOOLS, capture_output=True, text=True)
    print(r.stdout[-4000:], flush=True)
    if r.returncode != 0:
        print(f"  rc={r.returncode} STDERR {r.stderr[-1500:]}", flush=True)
    return r


truth = json.load(open(os.path.join(BASE, "config", "audit_truth.json"), encoding="utf-8"))
audit = [k for k in truth if not k.startswith("_")]
print(f"audit frames: {len(audit)}", flush=True)

diag = os.path.join(RUNS, "table_state", "diag_grid.json")
run([PY, os.path.join(TOOLS, "table_state.py"), *audit, "--json", diag], "read audit set")
run([PY, os.path.join(TOOLS, "audit_cmp.py"), diag], "score audit set")

names = sorted(os.path.basename(p) for p in glob.glob(os.path.join(RAW, "vid_t*.jpg")))
print(f"\nclip frames to re-read: {len(names)}", flush=True)
run([PY, os.path.join(TOOLS, "state_run.py"), "--dry-run", *names], "re-read clip -> stream+hands")
run([PY, os.path.join(TOOLS, "vote_score.py")], "score voted hands vs labels")
