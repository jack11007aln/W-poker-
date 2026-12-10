"""The live structure, instrumented: every grid timed, its value and destination recorded.

Why this exists: live_loop.py reads the table through one call (dash_live.render) and prints
nothing per field, so there is no answer to "which grid costs the time", "which grid actually
returned a value this frame", or "where did that number go". This script makes the whole pass
explicit and measurable:

    grab -> felt detect + shape fit -> normalise to the extended canvas
         -> per grid: read, time it, record value / abstain reason / destination key
         -> trace.json + an overlay showing every box on the registered frame

Destinations are written out per grid, so the routing is part of the measurement rather than
implicit in a renderer. Grids that have no reader yet are recorded as 'no reader' with zero
cost - they are part of the structure and must be visible as gaps, not silently skipped.

Run:  py -3 tools/live_trace.py --live --once          (grab the real screen)
      py -3 tools/live_trace.py --replay --frames 3    (the three full-desktop frames)
"""
import argparse
import glob
import json
import os
import sys
import time

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.stdout.reconfigure(encoding="utf-8", errors="replace")
import bet_line as bl
import calibrate as cal
import pot_line as pl
import stack_ocr as so
import stack_read as sr

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUTD = os.path.join(BASE, "runs", "live")

# grid -> (reader, destination key in the record). The destination is explicit because
# "where the response goes" is part of what is being measured.
# Scope per the user: cards, pot, and what players add to the table. The bonus labels
# PPPoker draws under the hero amount ('pair', 'straight') and the showdown-profit numbers
# are marked 'out' - deliberately not built, but still listed so the gaps are visible.
PLAN = [
    ("seat_tl_stack",  "stack", "seats.tl.stack"),
    ("seat_tr_stack",  "stack", "seats.tr.stack"),
    ("seat_ml_stack",  "stack", "seats.ml.stack"),
    ("seat_mr_stack",  "stack", "seats.mr.stack"),
    ("hero_stack",     "stack", "hero.stack"),
    ("pot",            "pot",   "pot.amount"),
    ("blinds",         "none",  "blinds.text"),
    ("seat_tl_bet",    "bet",   "seats.tl.bet"),
    ("seat_tr_bet",    "bet",   "seats.tr.bet"),
    ("seat_ml_bet",    "bet",   "seats.ml.bet"),
    ("seat_mr_bet",    "bet",   "seats.mr.bet"),
    ("hero_bet",       "bet",   "hero.bet"),
    ("seat_tl_badge",  "out",   "seats.tl.action"),
    ("seat_tr_badge",  "out",   "seats.tr.action"),
    ("seat_ml_badge",  "out",   "seats.ml.action"),
    ("seat_mr_badge",  "out",   "seats.mr.action"),
    ("hero_badge",     "out",   "hero.action"),
    ("showdown_profit", "out",  "seats.tl.won"),
    ("showdown_profit_mr", "out", "seats.mr.won"),
    ("showdown_profit_ml", "out", "seats.ml.won"),
    ("showdown_profit_hero", "out", "hero.won"),
]


def read_stack(canon, box, engine):
    r = sr.read(canon, box)
    return (r.get("amount"), r.get("text"), r.get("conf"), r.get("why"))


def trace_frame(img, name, engine, grids):
    rec = {"frame": name, "stages": {}, "grids": []}
    t = time.perf_counter()
    reg = cal.register(img)
    rec["stages"]["register_ms"] = round((time.perf_counter() - t) * 1000, 1)
    if not reg.get("ok"):
        rec["register"] = reg
        return rec
    rec["register"] = {"scale": round(reg["scale"], 4), "dx": round(reg["dx"], 1),
                       "dy": round(reg["dy"], 1), "iou": round(reg["iou"], 4)}
    t = time.perf_counter()
    canon, _ = cal.normalise(img, reg, h=cal.CANON_EXT_H)
    rec["stages"]["normalise_ms"] = round((time.perf_counter() - t) * 1000, 1)

    overlay = canon.copy()
    for gname, kind, dest in PLAN:
        g = grids.get(gname)
        if g is None:
            rec["grids"].append({"grid": gname, "reader": kind, "dest": dest,
                                 "why": "grid missing from config"})
            continue
        box = (g["x0"], g["y0"], g["x1"], g["y1"])
        cv2.rectangle(overlay, (box[0], box[1]), (box[2], box[3]),
                      (0, 255, 0) if kind != "none" else (0, 0, 255), 1)
        cv2.putText(overlay, gname.replace("_", ".")[:22], (box[0], max(10, box[1] - 3)),
                    0, 0.32, (255, 255, 0), 1)
        t = time.perf_counter()
        if kind == "stack":
            amt, txt, conf, why = read_stack(canon, box, engine)
        elif kind == "pot":
            band = (g["x0"], g.get("_band_y", [g["y0"], g["y1"]])[0],
                    g["x1"], g.get("_band_y", [g["y0"], g["y1"]])[1])
            r = pl.read(canon, engine, band, so.parse_amount)
            amt, txt, conf, why = r["amount"], r["text"], r["conf"], r["why"]
        elif kind == "bet":
            r = bl.read(canon, box, engine, so.parse_amount)
            amt, txt, conf, why = r["amount"], r["text"], r["conf"], r["why"]
        elif kind == "out":
            amt = txt = conf = None
            why = "out of scope (bonus / showdown label)"
        else:
            amt = txt = conf = None
            why = "no reader implemented"
        ms = round((time.perf_counter() - t) * 1000, 1)
        rec["grids"].append({"grid": gname, "reader": kind, "dest": dest, "box": box,
                             "ms": ms, "amount": amt, "text": txt,
                             "conf": None if conf is None else round(float(conf), 3),
                             "why": why})
    rec["stages"]["total_ms"] = round(sum(v for k, v in rec["stages"].items()
                                          if k.endswith("_ms")), 1)
    rec["stages"]["read_ms"] = round(sum(g["ms"] for g in rec["grids"] if "ms" in g), 1)
    return rec, canon, overlay


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--live", action="store_true", help="grab the real screen")
    ap.add_argument("--replay", action="store_true", help="use dataset/full frames")
    ap.add_argument("--once", action="store_true")
    ap.add_argument("--frames", type=int, default=1)
    ap.add_argument("--interval", type=float, default=2.0)
    a = ap.parse_args()
    os.makedirs(OUTD, exist_ok=True)
    grids = cal.load_grids()
    engine = sr.engine()
    traces = []

    if a.replay:
        files = sorted(glob.glob(os.path.join(BASE, "dataset", "full", "*.png")))
        srcs = [(os.path.basename(f), cv2.imread(f, cv2.IMREAD_COLOR)) for f in files]
    else:
        import ctypes
        import live_loop
        u = ctypes.windll.user32
        u.GetSystemMetrics.restype = ctypes.c_int
        # The whole desktop, not config/window.json: that rectangle is a stale crop from one
        # old capture, and registration already finds the table anywhere on screen (measured
        # at scale 0.6467 on a desktop mirror and 1.4383 on an ADB phone frame).
        SW, SH = u.GetSystemMetrics(0), u.GetSystemMetrics(1)
        srcs = None
        print(f"live: capturing the full desktop {SW}x{SH} every {a.interval}s", flush=True)

    i = 0
    while True:
        cycle_t0 = time.perf_counter()
        if srcs is None:
            t = time.perf_counter()
            full = live_loop.grab_region(0, 0, SW, SH)
            grab_ms = round((time.perf_counter() - t) * 1000, 1)
            img, name = full, f"live_{time.strftime('%H%M%S')}"
        else:
            if i >= len(srcs):
                break
            name, img = srcs[i]
            grab_ms = 0.0
            i += 1
        out = trace_frame(img, name, engine, grids)
        # A failed registration returns the record dict alone, not the (rec, canon, overlay)
        # tuple, so index it as a dict instead of assuming a tuple.
        if isinstance(out, tuple):
            ok = out[0].get("register", {}).get("ok")
        elif isinstance(out, dict):
            ok = out.get("register", {}).get("ok")
        else:
            ok = None
        if ok is False:
            rec = out  # failed registration returns the record dict alone
            rec["stages"]["grab_ms"] = grab_ms
            traces.append(rec)
            print(f"{name}: register failed - {rec['register'].get('why')}")
        else:
            rec, canon, overlay = out
            rec["stages"]["grab_ms"] = grab_ms
            traces.append(rec)
            os.makedirs(OUTD, exist_ok=True)
            cv2.imwrite(os.path.join(OUTD, f"grids_{name}.png"), overlay)
            print(f"\n{name}  stages {rec['stages']}")
            for g in rec["grids"]:
                if g.get("reader") in ("none", "out"):
                    continue
                val = g["amount"] if g["amount"] is not None else f"abstain: {g['why']}"
                print(f"   {g['grid']:16s} -> {g['dest']:18s} {g['ms']:7.1f} ms  {val}"
                      + (f"  conf {g['conf']}" if g.get("conf") else ""))
            unbuilt = [g["grid"] for g in rec["grids"] if g.get("reader") == "none"]
            skipped = [g["grid"] for g in rec["grids"] if g.get("reader") == "out"]
            print(f"   not built ({len(unbuilt)}): " + ", ".join(unbuilt))
            print(f"   out of scope ({len(skipped)}): " + ", ".join(skipped))
        if a.once or len(traces) >= a.frames or (srcs is not None and i >= len(srcs)):
            break
        # Sleep the remainder of the interval, not the whole interval: a cycle that costs
        # 18s of reading should not add another 3s on top of it.
        time.sleep(max(0.0, a.interval - (time.perf_counter() - cycle_t0)))

    out = os.path.join(OUTD, "trace.json")
    json.dump(traces, open(out, "w", encoding="utf-8"), indent=1, default=str)
    print(f"\n{len(traces)} frame(s) -> {out}")
    if traces:
        read_ms = [t["stages"].get("read_ms", 0) for t in traces if "read_ms" in t["stages"]]
        reg_ms = [t["stages"].get("register_ms", 0) for t in traces]
        if read_ms:
            print(f"mean register {sum(reg_ms)/len(reg_ms):.0f} ms   "
                  f"mean grid reads {sum(read_ms)/len(read_ms):.0f} ms")
        per = {}
        for t in traces:
            for g in t["grids"]:
                if "ms" in g:
                    per.setdefault(g["grid"], []).append(g["ms"])
        if per:
            print("slowest grids: " + ", ".join(
                f"{k} {sum(v)/len(v):.0f}ms" for k, v in
                sorted(per.items(), key=lambda kv: -sum(kv[1]) / len(kv[1]))[:5]))


if __name__ == "__main__":
    main()
