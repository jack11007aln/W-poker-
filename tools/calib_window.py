"""Find where the PPPoker window sits inside the 2560x1440 desktop recording.

The dataset frames (dataset/raw/*.jpg) are 744x1130 crops of the same recording that
table_state --watch reads at full 2560x1440, so every coordinate in config/slots.json is
already expressed in the crop's space. Rather than measuring the window by eye, this
matches a known dataset frame against the decoded desktop frame at the matching
timestamp: if the crop is a scaled copy of the window region, the best match gives the
exact offset and scale, and the score tells us whether the assumption even holds.

Run:  py -3 tools/calib_window.py [dataset_frame] [t_seconds]
Writes config/window.json = {"x","y","w","h","scale"} used by table_state --watch.
"""
import json
import os
import sys

import av
import cv2
import numpy as np

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
VIDEO = os.path.join(os.environ["USERPROFILE"], "Videos", "Radeon ReLive", "unknown",
                     "unknown_2026.12.06-13.46.mp4")


def decode_at(path, t):
    c = av.open(path)
    s = c.streams.video[0]
    c.seek(int(t / s.time_base), stream=s, backward=True)
    for f in c.decode(s):
        ts = float(f.pts * s.time_base)
        if ts < t:
            continue
        return ts, f.to_ndarray(format="bgr24")
    return None, None


def main():
    frame = sys.argv[1] if len(sys.argv) > 1 else "vid_t03601.jpg"
    t = float(sys.argv[2]) if len(sys.argv) > 2 else 3601.0
    jp = os.path.join(BASE, "dataset", "raw", frame)
    crop = cv2.imread(jp)
    if crop is None:
        sys.exit(f"no such dataset frame: {jp}")
    ts, full = decode_at(VIDEO, t)
    if full is None:
        sys.exit(f"nothing decodable at t={t}")
    print(f"crop {crop.shape[1]}x{crop.shape[0]}  full {full.shape[1]}x{full.shape[0]}  decoded t={ts:.2f}")

    gfull = cv2.cvtColor(full, cv2.COLOR_BGR2GRAY)
    gcrop = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    best = None
    # The window is a fraction of the desktop, so the dataset crop is an upscaled copy of
    # it: search scales below 1.0 for the downscale that maps crop -> desktop pixels.
    for scale in np.arange(0.40, 0.95, 0.01):
        tpl = cv2.resize(gcrop, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
        if tpl.shape[0] > gfull.shape[0] or tpl.shape[1] > gfull.shape[1]:
            continue
        r = cv2.matchTemplate(gfull, tpl, cv2.TM_CCOEFF_NORMED)
        _, mx, _, loc = cv2.minMaxLoc(r)
        if best is None or mx > best[0]:
            best = (mx, loc, scale, tpl.shape)
    mx, (x, y), scale, (th, tw) = best
    print(f"best match score={mx:.3f} at x={x} y={y}  desktop region {tw}x{th}  scale={scale:.3f}")
    if mx < 0.5:
        sys.exit("weak match: the crop is not a plain scaled copy of a desktop region — "
                 "the window was probably resized or the crop was taken from a different capture")
    inv = round(1.0 / scale, 4)
    out = {"x": int(x), "y": int(y), "w": int(tw), "h": int(th), "scale": inv,
           "read_w": int(crop.shape[1]), "read_h": int(crop.shape[0]),
            "_note": f"calibrated from {frame} at t={t:.0f}s, match score {mx:.3f}"}
    with open(os.path.join(BASE, "config", "window.json"), "w", encoding="utf-8") as fh:
        json.dump(out, fh, indent=2)
    print("-> config/window.json", out)


if __name__ == "__main__":
    main()
