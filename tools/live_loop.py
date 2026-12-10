"""Live loop: grab the screen, read the table, rewrite runs/live/dashboard.html.

The dashboard page used to refresh itself while the grab behind it stayed stale, so it
looked like it was not reading at all. This script owns the whole cycle: BitBlt the
screen region from config/window.json straight into memory (no temp PNG round trip),
run the card reader and pot OCR over it, and rewrite the page.

Run:  py -3 tools/live_loop.py [--interval 2] [--frames 0=forever] [--once]
"""
import argparse
import ctypes
import json
import os
import sys
import time

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import calibrate  # noqa: E402  (table registration: felt -> scale/offset)
import dash_live  # noqa: E402  (render_dashboard lives here)

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def grab_region(x, y, w, h):
    """Capture one screen rectangle into a BGR numpy array via GDI."""
    gdi, user = ctypes.windll.gdi32, ctypes.windll.user32
    VP = ctypes.c_void_p
    # Both restype and argtypes must be declared: without them a 64-bit handle is passed
    # as a C int and Windows rejects it ("int too long to convert").
    user.GetDesktopWindow.restype = VP
    user.GetDC.restype, user.GetDC.argtypes = VP, [VP]
    user.ReleaseDC.restype, user.ReleaseDC.argtypes = ctypes.c_int, [VP, VP]
    gdi.CreateCompatibleDC.restype, gdi.CreateCompatibleDC.argtypes = VP, [VP]
    gdi.CreateCompatibleBitmap.restype, gdi.CreateCompatibleBitmap.argtypes = VP, [VP, ctypes.c_int, ctypes.c_int]
    gdi.SelectObject.restype, gdi.SelectObject.argtypes = VP, [VP, VP]
    gdi.DeleteObject.restype, gdi.DeleteObject.argtypes = ctypes.c_int, [VP]
    gdi.DeleteDC.restype, gdi.DeleteDC.argtypes = ctypes.c_int, [VP]
    gdi.BitBlt.restype, gdi.BitBlt.argtypes = ctypes.c_int, [VP, ctypes.c_int, ctypes.c_int,
                                                             ctypes.c_int, ctypes.c_int, VP,
                                                             ctypes.c_int, ctypes.c_int, ctypes.c_uint32]
    gdi.GetDIBits.restype, gdi.GetDIBits.argtypes = ctypes.c_int, [
        VP, VP, ctypes.c_uint, ctypes.c_uint, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_uint]
    hwnd = user.GetDesktopWindow()
    sdc = user.GetDC(hwnd)
    hdc = gdi.CreateCompatibleDC(sdc)
    bmp = gdi.CreateCompatibleBitmap(sdc, w, h)
    old = gdi.SelectObject(hdc, bmp)
    SRCCOPY = 0x00CC0020
    if not gdi.BitBlt(hdc, 0, 0, w, h, sdc, x, y, SRCCOPY):
        raise ctypes.WinError()
    class BITMAPINFOHEADER(ctypes.Structure):
        _fields_ = [("biSize", ctypes.c_int32), ("biWidth", ctypes.c_int32),
                    ("biHeight", ctypes.c_int32), ("biPlanes", ctypes.c_uint16),
                    ("biBitCount", ctypes.c_uint16), ("biCompression", ctypes.c_uint32),
                    ("biSizeImage", ctypes.c_uint32), ("biXPelsPerMeter", ctypes.c_int32),
                    ("biYPelsPerMeter", ctypes.c_int32), ("biClrUsed", ctypes.c_uint32),
                    ("biClrImportant", ctypes.c_uint32)]
    bmi = BITMAPINFOHEADER()
    bmi.biSize = ctypes.sizeof(bmi)
    bmi.biWidth, bmi.biHeight, bmi.biPlanes = w, h, 1
    bmi.biBitCount, bmi.biCompression = 32, 0
    buf = (ctypes.c_ubyte * (w * h * 4))()
    got = gdi.GetDIBits(hdc, bmp, 0, h, buf, ctypes.byref(bmi), 0)
    gdi.SelectObject(hdc, old)
    gdi.DeleteObject(bmp)
    gdi.DeleteDC(hdc)
    user.ReleaseDC(hwnd, sdc)
    if got != h:
        raise RuntimeError(f"GetDIBits returned {got}, expected {h}")
    # bottom-up DIB, BGRA order
    arr = np.frombuffer(buf, dtype=np.uint8).reshape(h, w, 4)[::-1, :, :3]
    return arr.copy()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--interval", type=float, default=2.0)
    ap.add_argument("--frames", type=int, default=0, help="0 = run until stopped")
    ap.add_argument("--once", action="store_true")
    a = ap.parse_args()

    win = json.load(open(os.path.join(BASE, "config", "window.json"), encoding="utf-8"))
    print(f"looping over screen rect x={win['x']} y={win['y']} {win['w']}x{win['h']} "
          f"every {a.interval}s -> {dash_live.OUT}", flush=True)
    n = 0
    while True:
        t0 = time.time()
        try:
            crop = grab_region(win["x"], win["y"], win["w"], win["h"])
            # config/window.json is only a search rectangle now. The table's actual size
            # and position are re-derived from the felt every frame, so a different
            # monitor resolution, DPI scale or window size needs no new configuration.
            reg = calibrate.register(crop)
            if reg.get("ok"):
                crop, reg = calibrate.normalise(crop, reg)
                if reg.get("note"):
                    print(f"  registration: {reg['note']}", flush=True)
            else:
                # Never guess geometry. Fall back to the legacy fixed resize and say so.
                print(f"  registration failed: {reg.get('why')} -- using fixed crop", flush=True)
                if win.get("read_w") != crop.shape[1] or win.get("read_h") != crop.shape[0]:
                    crop = cv2.resize(crop, (win["read_w"], win["read_h"]),
                                      interpolation=cv2.INTER_AREA)
            dash_live.render(crop)
            n += 1
        except Exception as exc:  # keep the loop alive: a blank page is a visible failure
            print(f"  read failed: {exc}", flush=True)
        if a.once or (a.frames and n >= a.frames):
            break
        time.sleep(max(0.0, a.interval - (time.time() - t0)))


if __name__ == "__main__":
    main()
