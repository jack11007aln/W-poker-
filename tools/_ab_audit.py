"""A/B hero slot grids on the 97 audited frames, without touching config/slots.json.

Each variant gets its own slot file under runs/ and is passed to table_state with --slots, so the committed
config never changes and the runs cannot clobber each other. Reports hero and board card totals separately,
plus the hero recall/precision that the ledger actually depends on.
"""
import collections
import json
import os
import subprocess
import sys

BASE = r"C:\Users\jacka\Documents\Strata\Workspace\poker"
TOOLS = os.path.join(BASE, "tools")
RUNS = os.path.join(BASE, "runs")

board = {"y": [427, 549], "x": [[156, 228], [247, 319], [338, 410], [429, 501], [520, 592]],
         "card_w": 72, "pitch": 91, "max_cards": 5}
HERO_BASE = {"y": [983, 1107], "x": [[428, 503], [460, 535], [492, 567], [524, 599], [556, 631]],
             "card_w": 75, "pitch": 32, "max_cards": 5}
# the boxes as drawn in the photo, mapped into frame pixels (2x zoom, snip origin x=409 y=912)
HERO_DRAWN = {"y": [944, 1036], "x": [[421, 461], [461, 501], [501, 541], [541, 581], [581, 621]],
              "card_w": 40, "pitch": 40, "max_cards": 5}
# drawn box HEIGHT, on the calibrated x positions and card width
HERO_YDRAWN = dict(HERO_BASE, y=[944, 1036])
# drawn one-window-per-card (non-overlapping), keeping the calibrated card width for the crop
HERO_STRIPS = dict(HERO_BASE, x=[[428, 460], [460, 492], [492, 524], [524, 556], [556, 631]])

# the bottom of the band, swept: 1094 is the measured card bottom, 1107 is what the glyph crops were cut at,
# shorter bands are what the drawn boxes asked for ("we don't need that part of the card")
VARIANTS = {f"bottom-{b}" if b != 1107 else "committed": dict(HERO_BASE, y=[983, b])
            for b in (1107, 1094, 1075, 1060, 1040)}

truth = {k: v for k, v in json.load(open(os.path.join(BASE, "config", "audit_truth.json"), encoding="utf-8")).items()
         if not k.startswith("_") and not v.get("skip")}
frames = sorted(truth)
print(f"audited frames: {len(frames)}\n", flush=True)

for name, hero in VARIANTS.items():
    spath = os.path.join(RUNS, f"slots_{name.replace(' ', '_').replace('-', '_')}.json")
    json.dump({"board": board, "hero": hero}, open(spath, "w", encoding="utf-8"), indent=2)
    dpath = os.path.join(RUNS, f"ab_{name.replace(' ', '_').replace('-', '_')}.json")
    if not os.path.exists(dpath):
        r = subprocess.run([sys.executable, os.path.join(TOOLS, "table_state.py"), *frames,
                            "--json", dpath, "--slots", spath], cwd=TOOLS, capture_output=True, text=True)
        if not os.path.exists(dpath):
            print(f"{name:26} FAILED: {r.stderr[-300:]}")
            continue
    reads = {x["frame"]: x for x in json.load(open(dpath, encoding="utf-8"))}
    tot = collections.Counter()
    for f in frames:
        if f not in reads:
            tot.update({"hero": 0})
            continue
        for role in ("hero", "board"):
            want, got = collections.Counter(truth[f][role]), collections.Counter(reads[f][role])
            rank_only = [x for x in (got - want).elements() if x.endswith("?")]
            want_rank = collections.Counter(x[:-1] for x in truth[f][role])
            extra = list((got - want).elements())
            wrong = [x for x in extra if x not in rank_only and want_rank[x[:-1]] > 0]
            fp = [x for x in extra if x not in wrong and x not in rank_only]
            tot.update({role: sum(want.values()), f"{role}_ok": sum((got & want).values()),
                        f"{role}_wrong": len(wrong), f"{role}_fp": len(fp),
                        f"{role}_ro": len(rank_only), f"{role}_miss": len(list((want - got).elements()))})
    h, t = tot["hero_ok"], tot["hero"]
    b, bt = tot["board_ok"], tot["board"]
    print(f"{name:26} hero {h}/{t} (recall {h/max(t,1):.3f} precision "
          f"{h/max(h+tot['hero_wrong']+tot['hero_fp'],1):.3f}) wrong={tot['hero_wrong']} "
          f"fp={tot['hero_fp']} rankonly={tot['hero_ro']} missed={tot['hero_miss']}"
          f"   board {b}/{bt} missed={tot['board_miss']}", flush=True)
