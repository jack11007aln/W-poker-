"""Edge anchor detection: find stable landmarks that grids can reference against.

Instead of patching individual grid boxes, this tool detects structural edges and anchors
in the frame — card borders, seat panel boundaries, text baselines — that serve as fixed
reference points. The model then adjusts grids relative to these anchors rather than
guessing pixel offsets.

Run: py -3 tools/edge_anchor.py [--live] [--draw]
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

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def detect_card_edges(canon, y0, y1):
    """Find card border edges (white paper boundaries) in a band."""
    hsv = cv2.cvtColor(canon[y0:y1], cv2.COLOR_BGR2HSV)
    white = ((hsv[..., 1] < 90) & (hsv[..., 2] > 175)).astype(np.uint8)
    
    # Use Canny edge detection on the white mask to find borders
    edges = cv2.Canny(white * 255, 50, 150)
    
    # Find vertical edges (card left/right borders)
    col_edges = np.sum(edges > 0, axis=0)
    strong_cols = np.flatnonzero(col_edges > 3)
    
    return strong_cols


def detect_seat_boundaries(canon):
    """Find seat panel boundaries by detecting dark/light transitions."""
    # Seats are typically darker panels on the felt
    gray = cv2.cvtColor(canon, cv2.COLOR_BGR2GRAY)
    
    # Canny edges reveal panel boundaries
    edges = cv2.Canny(gray, 30, 80)
    
    # Find horizontal edge clusters (seat top/bottom boundaries)
    row_edges = np.sum(edges > 0, axis=1)
    strong_rows = np.flatnonzero(row_edges > 5)
    
    # Filter to meaningful seat boundaries (exclude noise rows)
    # Seats typically have boundaries at y=262-392 (top), 652-792 (mid), etc.
    meaningful = [r for r in strong_rows if r > 100]  # exclude top/bottom noise
    
    return meaningful[:10]  # limit to key seat boundaries


def detect_text_baselines(canon, region):
    """Find text baseline positions by detecting consistent ink rows."""
    x0, y0, x1, y1 = region
    sub = canon[y0:y1, x0:x1]
    hsv = cv2.cvtColor(sub, cv2.COLOR_BGR2HSV)
    
    # Yellow ink (stack/bet numerals) has consistent baselines
    yellow = ((hsv[..., 0] >= 14) & (hsv[..., 0] <= 45) & 
              (hsv[..., 1] >= 60) & (hsv[..., 2] >= 100))
    
    # Find rows with consistent ink density
    row_ink = yellow.sum(axis=1)
    baseline_rows = np.flatnonzero(row_ink > 10)
    
    # Convert to absolute coordinates
    abs_baselines = baseline_rows + y0
    
    return abs_baselines


def detect_fan_structure(canon, hero_band):
    """Detect the hero fan's structural pattern: card overlap edges."""
    y0, y1 = hero_band
    
    # White runs indicate card positions
    hsv = cv2.cvtColor(canon[y0:y1], cv2.COLOR_BGR2HSV)
    white = ((hsv[..., 1] < 90) & (hsv[..., 2] > 175)).astype(np.uint8)
    
    # Each card shows a left sliver; detect the pitch pattern
    col_white = white.sum(axis=0)
    
    # Find repeating edge patterns (fan pitch ~32px)
    peaks = np.flatnonzero(col_white > 0.3 * white.shape[0])
    
    # Group into runs with consistent spacing
    groups = []
    prev = None
    for p in peaks:
        if prev is None or abs(p - prev) > 20:
            groups.append([p])
        else:
            groups[-1].append(p)
        prev = p
    
    return groups


def compute_anchor_offsets(canon, grids):
    """Compute anchor-based offsets for each grid using detected edges."""
    anchors = {}
    
    # Hero fan anchors
    hero_groups = detect_fan_structure(canon, (983, 1107))
    if hero_groups:
        # Each group represents a card position in the fan
        for i, g in enumerate(hero_groups):
            left_edge = min(g)
            anchors[f"hero_card_{i}"] = {"left": int(left_edge), "y": 983}
    
    # Seat panel anchors
    seat_rows = detect_seat_boundaries(canon)
    if len(seat_rows) > 0:
        # Group rows into seat panels
        for row in seat_rows[:20]:  # limit to top seats
            anchors[f"seat_row_{row}"] = {"y": int(row)}
    
    # Text baseline anchors for stacks
    for name in ("seat_tl_stack", "seat_tr_stack", "seat_ml_stack", 
                 "seat_mr_stack", "hero_stack"):
        if name not in grids:
            continue
            
        g = dict(grids[name])
        region = (g["x0"], g["y0"], g["x1"], g["y1"])
        
        baselines = detect_text_baselines(canon, region)
        if len(baselines) > 0:
            # The baseline row is where the text actually sits
            baseline_y = int(np.median(baselines))
            anchors[f"{name}_baseline"] = {"y": baseline_y}
    
    return anchors


def apply_anchor_adjustment(canon, grids, anchors):
    """Adjust grids using detected anchor positions."""
    adjusted = dict(grids)
    
    # Hero cards: use fan structure groups
    if "hero_cards" in adjusted and "hero_card_0" in anchors:
        a = anchors["hero_card_0"]
        g = dict(adjusted["hero_cards"])
        g["x0"] = a["left"] - 5
        # Extend to cover all fan cards
        for i in range(1, 5):
            if f"hero_card_{i}" in anchors:
                ai = anchors[f"hero_card_{i}"]
                g["x1"] = max(g["x1"], ai["left"] + 75)  # card width ~75px
        adjusted["hero_cards"] = g
    
    # Stack grids: use baseline anchors
    for name in ("seat_tl_stack", "seat_tr_stack", "seat_ml_stack", 
                 "seat_mr_stack", "hero_stack"):
        if name not in adjusted:
            continue
            
        baseline_key = f"{name}_baseline"
        if baseline_key in anchors:
            a = anchors[baseline_key]
            g = dict(adjusted[name])
            # Shift y to match detected baseline
            g["y0"] = a["y"] - 10
            g["y1"] = a["y"] + 20
            adjusted[name] = g
    
    return adjusted


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--live", action="store_true")
    ap.add_argument("--draw", action="store_true")
    ap.add_argument("--frames", type=int, default=5)
    ap.add_argument("--video", metavar="MP4", help="follow a screen recording instead of live grabs")
    ap.add_argument("--video-from", type=float, default=None, metavar="SEC", help="start offset in the recording")
    ap.add_argument("--video-interval", type=float, default=1.0, metavar="SEC", help="seconds of recording per read")
    a = ap.parse_args()
    
    grids = cal.load_grids()
    
    if a.live:
        import ctypes
        import live_loop
        u = ctypes.windll.user32
        u.GetSystemMetrics.restype = ctypes.c_int
        SW, SH = u.GetSystemMetrics(0), u.GetSystemMetrics(1)
        
        for i in range(a.frames):
            full = live_loop.grab_region(0, 0, SW, SH)
            reg = cal.register(full)
            
            if not reg.get("ok"):
                print(f"frame {i}: registration failed")
                continue
            
            canon, _ = cal.normalise(full, reg, h=cal.CANON_EXT_H)
            
            # Detect anchors
            anchors = compute_anchor_offsets(canon, grids)
            
            print(f"\nframe {i} anchors:")
            for key in sorted(anchors.keys()):
                a = anchors[key]
                print(f"  {key}: {a}")
            
            # Apply anchor-based adjustments
            adjusted = apply_anchor_adjustment(canon, dict(grids), anchors)
            
            # Always write the adjusted config (not just when --draw)
            import json
            out_path = os.path.join(BASE, "config", "grids_anchor.json")
            with open(out_path, "w", encoding="utf-8") as fh:
                json.dump(adjusted, fh, indent=1)
            
            # Show the adjusted grid values
            for name in ("hero_cards", "seat_tl_stack"):
                if name in adjusted:
                    g = adjusted[name]
                    print(f"  {name}: x={g['x0']}-{g['x1']} y={g['y0']}-{g['y1']}")
    
    elif a.video:
        # Follow a screen recording: decode frames as the file grows.
        import av
        import time as _time

        vpath = a.video if os.path.isabs(a.video) else os.path.join(BASE, a.video)
        next_t = 0.0 if a.video_from is None else float(a.video_from)
        done = 0
        misses = 0
        while done < a.frames or a.frames == 0:
            got = None
            try:
                with av.open(vpath) as c:
                    s = c.streams.video[0]
                    c.seek(int(next_t / s.time_base), stream=s, backward=True)
                    for f in c.decode(s):
                        t = float(f.pts * s.time_base)
                        if t < next_t:
                            continue
                        got = (t, f.to_ndarray(format="bgr24"))
                        break
            except av.error.FileNotFoundError as e:
                print(f"  file not found at t={next_t:.1f}: {e}", flush=True)
            except Exception as e:
                print(f"  decode error at t={next_t:.1f}: {e}", flush=True)
            if got is None:
                misses += 1
                if misses > 60:
                    print("no new frames, stopping", flush=True)
                    break
                _time.sleep(max(0.25, a.video_interval))
                continue
            misses = 0
            t, bgr = got
            reg = cal.register(bgr)
            if not reg.get("ok"):
                print(f"t={t:.1f}: registration failed - {reg.get('why')}", flush=True)
                next_t = t + a.video_interval
                done += 1
                continue
            canon, _ = cal.normalise(bgr, reg, h=cal.CANON_EXT_H)
            anchors = compute_anchor_offsets(canon, grids)
            adjusted = apply_anchor_adjustment(canon, dict(grids), anchors)

            print(f"\nt={t:.1f} anchors:", flush=True)
            for key in sorted(anchors.keys()):
                a_val = anchors[key]
                print(f"  {key}: {a_val}", flush=True)
            for name in ("hero_cards", "seat_tl_stack"):
                if name in adjusted:
                    g = adjusted[name]
                    print(f"  {name}: x={g['x0']}-{g['x1']} y={g['y0']}-{g['y1']}", flush=True)

            # Write the latest adjusted config each read.
            import json
            out_path = os.path.join(BASE, "config", "grids_anchor.json")
            with open(out_path, "w", encoding="utf-8") as fh:
                json.dump(adjusted, fh, indent=1)

            done += 1
            next_t = t + a.video_interval
    else:
        # Test on reference frames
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
            anchors = compute_anchor_offsets(canon, grids)
            adjusted = apply_anchor_adjustment(canon, dict(grids), anchors)
            
            print(f"\n{name} anchors:")
            for key in sorted(anchors.keys()):
                a_val = anchors[key]
                print(f"  {key}: {a_val}")


if __name__ == "__main__":
    main()