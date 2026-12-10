"""Live feed: show, continuously, the exact frame the pipeline is capturing.

The dashboard page reports numbers, which answers "what did it read" but not "what is it
looking at". This page answers the second question: every cycle it writes three JPEGs -
    feed_full.jpg   the whole capture surface, with the detected table box drawn on it
    feed_raw.jpg    the table normalised to the canonical canvas (what the grids index into)
    feed_grid.jpg   the same canvas with every calibrated grid on it
and serves them over http on a localhost port, alongside the last read pass.

The feed and the reads are deliberately different rates. Registration + draw costs ~1.2 s,
so the feed runs at about that. A full grid read costs ~21 s (stacks dominate), so reads run
every --read-every seconds and their result ages on the page instead of the whole feed
freezing behind them. A feed that only shows a stale number is worse than one that admits
when the last read happened.

Run:  py -3 tools/live_feed.py                       (desktop, ~1 frame/s, read every 20s)
      py -3 tools/live_feed.py --source phone        (ADB frame instead)
      py -3 tools/live_feed.py --port 8765 --interval 1.5 --read-every 20
"""
import argparse
import ctypes
import functools
import http.server
import json
import os
import sys
import threading
import time

import cv2

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.stdout.reconfigure(encoding="utf-8", errors="replace")
import calibrate as cal  # noqa: E402
import live_trace as lt  # noqa: E402
import grid_auto as ga  # noqa: E402

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUTD = os.path.join(BASE, "runs", "live")
PAGE = os.path.join(OUTD, "feed.html")

TPL = """<!doctype html><meta charset=utf-8><title>live feed</title>
<style>
 body{{background:#101418;color:#e6ebf1;font:14px/1.45 system-ui;margin:14px}}
 h1{{font-size:16px;margin:0 0 4px}} .bar{{color:#8b9bb0;font-size:12px;margin-bottom:10px}}
 .row{{display:flex;gap:10px;flex-wrap:wrap;align-items:flex-start}}
 figure{{margin:0}} figcaption{{color:#8b9bb0;font-size:12px;margin-bottom:3px}}
 img{{border:1px solid #2a3340;background:#000;display:block}}
 .full{{max-height:560px}} .tab{{max-height:560px}}
 pre{{background:#1b2029;border:1px solid #2a3340;border-radius:6px;padding:9px 11px;
      white-space:pre-wrap;max-width:1180px}}
 table{{border-collapse:collapse;font-size:13px;margin-top:8px}}
 th,td{{padding:4px 10px;border-bottom:1px solid #232c37;text-align:left}}
 .ok{{color:#7fd6a2}} .ab{{color:#d8a07c}}
</style>
<h1>Live capture feed &mdash; {stamp}</h1>
<div class="bar">{status}</div>
<div class="row">
 <figure><figcaption>capture surface ({full_wh}) + detected table</figcaption>
  <img class="full" src="feed_full.jpg?n={n}"></figure>
 <figure><figcaption>registered table (canonical canvas {tab_wh})</figcaption>
  <img class="tab" src="feed_raw.jpg?n={n}"></figure>
 <figure><figcaption>grids on that canvas ({ngrid} boxes)</figcaption>
  <img class="tab" src="feed_grid.jpg?n={n}"></figure>
</div>
<pre>{readhead}</pre>
{readtable}
<script>setTimeout(()=>location.reload(), {ms});</script>
"""


def desktop_wh():
    u = ctypes.windll.user32
    u.GetSystemMetrics.restype = ctypes.c_int
    return u.GetSystemMetrics(0), u.GetSystemMetrics(1)


def draw_boxes(canon, grids):
    ov = canon.copy()
    for name, g in grids.items():
        if name.startswith("_"):
            continue
        cv2.rectangle(ov, (g["x0"], g["y0"]), (g["x1"], g["y1"]), (0, 220, 90), 1)
        cv2.putText(ov, name.replace("_", ".")[:22], (g["x0"], max(10, g["y0"] - 3)),
                    0, 0.32, (255, 255, 0), 1)
    return ov


def write_jpg(path, img, q=82):
    cv2.imwrite(path, img, [cv2.IMWRITE_JPEG_QUALITY, q])


def read_table_html(rec):
    if not rec:
        return "<pre>no read pass yet</pre>"
    rows = []
    for g in rec.get("grids", []):
        if g.get("reader") in ("none", "out"):
            continue
        if g.get("amount") is not None:
            val, cls = f"{g['amount']:,}", "ok"
        else:
            val, cls = f"abstain: {g.get('why')}", "ab"
        conf = f"{g['conf']:.3f}" if g.get("conf") else ""
        rows.append(f"<tr><td>{g['grid']}</td><td class={cls}>{val}</td>"
                    f"<td>{conf}</td><td>{g.get('ms', 0):.0f} ms</td></tr>")
    st = rec.get("stages", {})
    return ("<table><tr><th>grid</th><th>value</th><th>conf</th><th>cost</th></tr>"
            + "".join(rows) + f"</table><pre>stage timings {json.dumps(st)}</pre>")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", choices=["desktop", "phone"], default="desktop")
    ap.add_argument("--interval", type=float, default=1.5, help="feed cadence in seconds")
    ap.add_argument("--read-every", type=float, default=20.0)
    ap.add_argument("--frames", type=int, default=0, help="0 = until stopped")
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--no-serve", action="store_true")
    a = ap.parse_args()
    os.makedirs(OUTD, exist_ok=True)

    grids = cal.load_grids()
    ngrid = sum(1 for k in grids if not k.startswith("_"))
    engine = sr_engine = lt.sr.engine()

    if a.source == "phone":
        import phone_mirror as pm
        grab = lambda: pm.capture()  # noqa: E731
        sw = sh = 0
    else:
        import live_loop
        sw, sh = desktop_wh()
        grab = lambda: live_loop.grab_region(0, 0, sw, sh)  # noqa: E731

    if not a.no_serve:
        handler = functools.partial(http.server.SimpleHTTPRequestHandler,
                                    directory=OUTD)
        httpd = http.server.ThreadingHTTPServer(("127.0.0.1", a.port), handler)
        threading.Thread(target=httpd.serve_forever, daemon=True).start()
        print(f"serving {OUTD} on http://127.0.0.1:{a.port}/feed.html", flush=True)

    print(f"feed: {a.source} every {a.interval}s, full read every {a.read_every}s", flush=True)
    n, rec, last_read = 0, None, 0.0
    while True:
        t0 = time.perf_counter()
        status = ""
        try:
            img = grab()
            reg = cal.register(img)
            if not reg.get("ok"):
                status = f"TABLE NOT FOUND: {reg.get('why')}"
                full = img if a.source == "desktop" else None
                if full is not None:
                    write_jpg(os.path.join(OUTD, "feed_full.jpg"),
                              cv2.resize(full, (900, int(900 * sh / sw))), 70)
            else:
                canon, _ = cal.normalise(img, reg, h=cal.CANON_EXT_H)
                # Auto-adjust grids based on detected ink layout
                adjusted_grids = ga.auto_adjust(canon, dict(grids))
                write_jpg(os.path.join(OUTD, "feed_raw.jpg"), canon)
                write_jpg(os.path.join(OUTD, "feed_grid.jpg"), draw_boxes(canon, adjusted_grids), 84)
                status = (f"table found: scale {reg['scale']:.4f}  iou {reg['iou']:.3f}  "
                          f"offset {reg['dx']:+.0f},{reg['dy']:+.0f}  source {a.source}")
                if a.source == "desktop":
                    # reg["felt"] is the detected felt box in the capture's own pixels, so
                    # this rectangle is literally the region the grids were fit to.
                    full = img.copy()
                    fx0, fy0, fx1, fy1 = [int(v) for v in reg["felt"]]
                    cv2.rectangle(full, (fx0, fy0), (fx1, fy1), (0, 120, 255), 4)
                    write_jpg(os.path.join(OUTD, "feed_full.jpg"),
                              cv2.resize(full, (900, int(900 * sh / sw))), 70)
            if time.perf_counter() - last_read >= a.read_every:
                r = lt.trace_frame(img, f"feed_{time.strftime('%H%M%S')}", engine, grids)
                rec = r[0]
                last_read = time.perf_counter()
                for g in rec.get("grids", []):
                    if g.get("reader") in ("none", "out"):
                        continue
                    print(f"   {g['grid']:16s} {g.get('amount') if g.get('amount') is not None else 'abstain: ' + str(g.get('why'))}"
                          f"  {g.get('ms', 0):.0f} ms", flush=True)
            n += 1
            age = time.perf_counter() - last_read
            head = (f"last full read {age:.0f}s ago" if rec else "no full read yet")
            with open(PAGE, "w", encoding="utf-8") as fh:
                fh.write(TPL.format(stamp=time.strftime("%H:%M:%S"), status=status, n=n,
                                    full_wh=f"{sw}x{sh}" if sw else "phone frame",
                                    tab_wh=f"{canon.shape[1]}x{canon.shape[0]}"
                                    if reg.get("ok") else "-",
                                    ngrid=ngrid, readhead=head,
                                    readtable=read_table_html(rec),
                                    ms=int(a.interval * 1000)))
            print(f"{status} | feed frame {n}", flush=True)
        except Exception as exc:
            print(f"feed cycle failed: {exc}", flush=True)
        if a.frames and n >= a.frames:
            break
        time.sleep(max(0.05, a.interval - (time.perf_counter() - t0)))
    print(f"page: {PAGE}")


if __name__ == "__main__":
    main()
