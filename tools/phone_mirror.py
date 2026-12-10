"""Live phone mirror over ADB: capture the phone, draw the grids, refresh a page.

ADB is the cleaner capture path than the desktop mirror: the frame comes off the phone
directly (Oneplus CPH2573, 1080x2376), uncompressed, with no cursor or window chrome inside
the capture rectangle. The table is then found by felt registration, so the same grids work
at the phone's scale (measured 1.4383) and at a desktop mirror's scale (measured 0.6467).

Each cycle: adb screencap -> pull -> register -> draw grid boxes -> write runs/live/mirror.jpg
plus runs/live/mirror_grid.jpg, and refresh mirror.html which shows both and the last reads.

Run:  py -3 tools/phone_mirror.py                 (mirror until stopped)
      py -3 tools/phone_mirror.py --frames 5 --interval 1
"""
import argparse
import json
import os
import subprocess
import sys
import time

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.stdout.reconfigure(encoding="utf-8", errors="replace")
import calibrate as cal
import live_trace as lt
import stack_read as sr

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUTD = os.path.join(BASE, "runs", "live")
ADB = os.path.join(os.path.dirname(BASE), "android-sdk", "platform-tools", "adb.exe")
DEV_PNG = "/sdcard/strata_cap.png"

PAGE = """<!doctype html><meta charset=utf-8><title>phone mirror</title>
<style>body{{background:#14161a;color:#e8e8e8;font:14px/1.45 system-ui;margin:16px}}
img{{max-width:49%;border:1px solid #333;background:#000}} h1{{font-size:17px}}
pre{{background:#1d2025;padding:10px;border-radius:6px;white-space:pre-wrap}}</style>
<h1>Phone mirror — {t} ({w}x{h})</h1>
<div><img id=a src="mirror.jpg?n={n}"><img id=b src="mirror_grid.jpg?n={n}"></div>
<pre id=s>{status}</pre>
<script>setTimeout(()=>location.reload(), {ms});</script>
"""


def capture():
    subprocess.run([ADB, "shell", "screencap", "-p", DEV_PNG], check=True,
                   capture_output=True)
    local = os.path.join(OUTD, "mirror.png")
    subprocess.run([ADB, "pull", DEV_PNG, local], check=True, capture_output=True)
    img = cv2.imread(local, cv2.IMREAD_COLOR)
    if img is None:
        raise RuntimeError("captured frame could not be decoded")
    return img


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--frames", type=int, default=0, help="0 = forever")
    ap.add_argument("--interval", type=float, default=1.5)
    ap.add_argument("--grids", action="store_true", default=True,
                    help="draw grid boxes on the second panel")
    a = ap.parse_args()
    os.makedirs(OUTD, exist_ok=True)
    grids = cal.load_grids()
    n = 0
    while True:
        t0 = time.time()
        status = ""
        try:
            img = capture()
            h, w = img.shape[:2]
            cv2.imwrite(os.path.join(OUTD, "mirror.jpg"), img, [cv2.IMWRITE_JPEG_QUALITY, 86])
            reg = cal.register(img)
            if reg.get("ok"):
                canon, _ = cal.normalise(img, reg, h=cal.CANON_EXT_H)
                overlay = canon.copy()
                for gname, g in grids.items():
                    cv2.rectangle(overlay, (g["x0"], g["y0"]), (g["x1"], g["y1"]),
                                  (0, 255, 0), 1)
                    cv2.putText(overlay, gname.replace("_", ".")[:22],
                                (g["x0"], max(10, g["y0"] - 3)), 0, 0.32, (255, 255, 0), 1)
                cv2.imwrite(os.path.join(OUTD, "mirror_grid.jpg"), overlay,
                            [cv2.IMWRITE_JPEG_QUALITY, 88])
                status = (f"table found: scale {reg['scale']:.4f} iou {reg['iou']:.3f} "
                          f"canvas {canon.shape[1]}x{canon.shape[0]}")
            else:
                status = "TABLE NOT FOUND: " + str(reg.get("why"))
            n += 1
            print(f"frame {n}: {w}x{h} | {status}", flush=True)
        except Exception as exc:
            status = f"capture failed: {exc}"
            print(status, flush=True)
            h = w = 0
        with open(os.path.join(OUTD, "mirror.html"), "w", encoding="utf-8") as fh:
            fh.write(PAGE.format(t=time.strftime("%H:%M:%S"), w=w, h=h, n=n,
                                 ms=int(a.interval * 1000), status=status))
        if a.frames and n >= a.frames:
            break
        time.sleep(max(0.0, a.interval - (time.time() - t0)))
    print(f"page: {os.path.join(OUTD, 'mirror.html')}")


if __name__ == "__main__":
    main()
