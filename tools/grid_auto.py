"""Auto grid adjuster: detect ink spans and shift grids to match live layout.

The fixed grids in config/grids.json are calibrated on reference photos, but the hero fan
slides between frames and bet chips move with seat position. This tool segments white/yellow
ink runs in each band, finds where the text actually is, and adjusts the grid box accordingly.

Run: py -3 tools/grid_auto.py [--live] [--apply] [--frames 10]
"""
import argparse
import os
import sys
import time

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import calibrate as cal
import stack_ocr as so
import pot_line as pl
import bet_line as bl

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def detect_white_runs(canon, y0, y1):
    """Find white card/ text runs in a horizontal band."""
    hsv = cv2.cvtColor(canon[y0:y1], cv2.COLOR_BGR2HSV)
    white = ((hsv[..., 1] < 90) & (hsv[..., 2] > 175)).astype(np.uint8)
    white = cv2.morphologyEx(white, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    on = white.sum(0) > 0.35 * white.shape[0]
    slots, i = [], 0
    while i < len(on):
        if not on[i]:
            i += 1
            continue
        j = i
        while j < len(on) and on[j]:
            j += 1
        if j - i > 25:
            slots.append([i, i + j])
        i = j
    return slots


def detect_yellow_spans(canon, y0, y1):
    """Find yellow ink spans (stack/bet numerals) in a band."""
    hsv = cv2.cvtColor(canon[y0:y1], cv2.COLOR_BGR2HSV)
    m = cv2.inRange(hsv, so.YEL[0], so.YEL[1])
    n, labels, stats, _ = cv2.connectedComponentsWithStats(m, 8)
    out = []
    for i in range(1, n):
        x, y, w, h, a = stats[i][:5]
        if a < 12 or w < 3 or h < 6:
            continue
        out.append((x, y0 + y, x + w, y0 + y + h))
    return out


def adjust_hero_cards(canon, grid):
    """Adjust hero_cards box to match the actual fan position."""
    # Hero band is typically y=983-1107 in canonical space
    runs = detect_white_runs(canon, 983, 1107)
    if not runs:
        return grid
    
    # Find the leftmost card edge (fan slides)
    left_edge = min(r[0] for r in runs)
    right_edge = max(r[1] for r in runs)
    
    # Adjust box to cover the fan
    g = dict(grid)
    g["x0"] = int(left_edge - 5)  # small margin
    g["x1"] = int(right_edge + 5)
    return g


def adjust_stack_grids(canon, grids):
    """Adjust stack/bet grids based on detected yellow ink spans."""
    for name in ("seat_tl_stack", "seat_tr_stack", "seat_ml_stack", 
                 "seat_mr_stack", "hero_stack"):
        if name not in grids:
            continue
            
        g = dict(grids[name])
        y0, y1 = g["y0"], g["y1"]
        
        # Find yellow spans near this grid's position
        spans = detect_yellow_spans(canon, max(0, y0 - 40), min(canon.shape[0], y1 + 40))
        
        if not spans:
            continue
            
        # Find the span closest to the grid center
        cx, cy = (g["x0"] + g["x1"]) / 2, (g["y0"] + g["y1"]) / 2
        
        best = None
        for s in spans:
            scx, scy = (s[0] + s[2]) / 2, (s[1] + s[3]) / 2
            d = ((scx - cx) ** 2 + (scy - cy) ** 2) ** 0.5
            if best is None or d < best[0]:
                best = (d, s)
        
        if best and best[0] < 60:  # within reasonable distance
            _, span = best
            # Adjust box to match the detected span
            g["x0"] = int(span[0])
            g["y0"] = int(span[1])
            g["x1"] = int(span[2])
            g["y1"] = int(span[3])
            grids[name] = g
    
    return grids


def adjust_bet_grids(canon, grids):
    """Adjust bet grids based on detected chip ink."""
    for name in ("seat_tl_bet", "seat_tr_bet", "seat_ml_bet", 
                 "seat_mr_bet", "hero_bet"):
        if name not in grids:
            continue
            
        g = dict(grids[name])
        y0, y1 = g["y0"], g["y1"]
        
        # Detect light/yellow ink (bet chip values)
        runs = detect_white_runs(canon, max(0, y0 - 20), min(canon.shape[0], y1 + 20))
        
        if not runs:
            continue
            
        # Find the run closest to grid center
        cx = (g["x0"] + g["x1"]) / 2
        
        best = None
        for r in runs:
            rcx = (r[0] + r[1]) / 2
            d = abs(rcx - cx)
            if best is None or d < best[0]:
                best = (d, r)
        
        if best and best[0] < 80:
            _, run = best
            g["x0"] = int(run[0])
            g["x1"] = int(run[1])
            grids[name] = g
    
    return grids


def auto_adjust(canon, grids):
    """Apply all adjustments to the grid config."""
    if "hero_cards" in grids:
        grids["hero_cards"] = adjust_hero_cards(canon, grids["hero_cards"])
    grids = adjust_stack_grids(canon, grids)
    grids = adjust_bet_grids(canon, grids)
    return grids


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--live", action="store_true", help="grab the real screen")
    ap.add_argument("--apply", action="store_true", help="write adjusted grids to config")
    ap.add_argument("--frames", type=int, default=10)
    ap.add_argument("--interval", type=float, default=2.0)
    a = ap.parse_args()
    
    # Load current grids
    grids = cal.load_grids()
    
    if a.live:
        import ctypes
        import live_loop
        u = ctypes.windll.user32
        u.GetSystemMetrics.restype = ctypes.c_int
        SW, SH = u.GetSystemMetrics(0), u.GetSystemMetrics(1)
        
        for i in range(a.frames):
            t0 = time.perf_counter()
            full = live_loop.grab_region(0, 0, SW, SH)
            reg = cal.register(full)
            
            if not reg.get("ok"):
                print(f"frame {i}: registration failed - {reg.get('why')}")
                continue
            
            canon, _ = cal.normalise(full, reg, h=cal.CANON_EXT_H)
            
            # Auto-adjust grids based on detected ink
            adjusted = auto_adjust(canon, dict(grids))
            
            print(f"frame {i}: scale {reg['scale']:.4f} dx {reg['dx']:+.0f} dy {reg['dy']:+.0f}")
            for name in ("hero_cards", "seat_tl_stack", "seat_tr_stack"):
                if name in adjusted:
                    g = adjusted[name]
                    print(f"  {name}: x={g['x0']}-{g['x1']} y={g['y0']}-{g['y1']}")
            
            if a.apply:
                # Write adjusted grids back to config
                out_path = os.path.join(BASE, "config", "grids_auto.json")
                import json
                with open(out_path, "w", encoding="utf-8") as fh:
                    json.dump(adjusted, fh, indent=1)
                print(f"  -> wrote {out_path}")
            
            time.sleep(max(0.0, a.interval - (time.perf_counter() - t0)))
    
    else:
        # Use reference photos for testing
        import glob
        files = sorted(glob.glob(os.path.join(BASE, "dataset", "full", "*.png")))[:a.frames]
        
        for f in files:
            name = os.path.splitext(os.path.basename(f))[0]
            img = cv2.imread(f, cv2.IMREAD_COLOR)
            reg = cal.register(img)
            
            if not reg.get("ok"):
                print(f"{name}: registration failed")
                continue
            
            canon, _ = cal.normalise(img, reg, h=cal.CANON_EXT_H)
            adjusted = auto_adjust(canon, dict(grids))
            
            print(f"\n{name}")
            for gname in ("hero_cards", "seat_tl_stack"):
                if gname in adjusted:
                    g = adjusted[gname]
                    print(f"  {gname}: x={g['x0']}-{g['x1']} y={g['y0']}-{g['y1']}")
            
            if a.apply:
                out_path = os.path.join(BASE, "config", "grids_auto.json")
                import json
                with open(out_path, "w", encoding="utf-8") as fh:
                    json.dump(adjusted, fh, indent=1)


if __name__ == "__main__":
    main()