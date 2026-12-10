"""Render the current PPPoker table crop as runs/live/dashboard.html.

shared by tools/dash_live.py (one shot, from runs/live/window.png) and
tools/live_loop.py (continuous BitBlt capture). Anything the reader cannot resolve is
shown as '—' with a reason, never a guessed number: a fabricated stack or pot is worse
than a blank cell.
"""
import json
import os
import sys
import time

import cv2

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import pot_ocr  # noqa: E402

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
GRAB = os.path.join(BASE, "runs", "live", "window.png")
OUT = os.path.join(BASE, "runs", "live", "dashboard.html")
CROP = os.path.join(BASE, "runs", "live", "crop_now.png")
GLYPH = {"h": "\u2665", "d": "\u2666", "c": "\u2663", "s": "\u2660"}
RED = {"h", "d"}
SEATS = ["Top left", "Top right", "Mid left", "Mid right", "Hero"]


def card(code):
    if not code:
        return '<span class="card empty">?</span>'
    rank, suit = code[:-1].upper(), code[-1:]
    if len(suit) == 1 and suit in GLYPH:
        col = "#c0392b" if suit in RED else "#1b1b1b"
        return f'<span class="card" style="color:{col}"><b>{rank}</b>{GLYPH[suit]}</span>'
    return f'<span class="card bad" title="rank not readable">{code}</span>'


def money(v):
    if v is None:
        return "—"
    if v >= 1_000_000:
        return f"{v / 1_000_000:g}M"
    if v >= 1_000:
        return f"{v / 1_000:g}K"
    return str(v)


def render(crop, win=None):
    """Read one already-cropped table image and rewrite the dashboard page."""
    import table_state as ts
    grids = {k: v for k, v in json.load(open(os.path.join(BASE, "config", "grids.json"),
                                             encoding="utf-8")).items() if not k.startswith("_")}
    st = ts.read_frame("live", bgr=crop)
    g = grids["pot"]
    pot = pot_ocr.read_pot(crop[g["y0"]:g["y1"], g["x0"]:g["x1"]],
                           {"y": [0, g["y1"] - g["y0"]]}, pot_ocr.load_bank())
    cv2.imwrite(CROP, crop)

    seatrows = "".join(
        f"<tr><td>{s}</td><td class='bad'>stack reader not fitted yet</td><td>—</td></tr>"
        for s in SEATS)
    stamp = time.strftime("%H:%M:%S")
    meta = (f"crop x={win['x']} y={win['y']} {win['w']}×{win['h']} scale {win['scale']}"
            if win else "one-shot grab")

    html = f"""<!doctype html><html lang="en"><head><meta charset="utf-8">
<meta http-equiv="refresh" content="3"><title>Live table</title>
<style>
 body{{margin:0;background:#0e1319;color:#e8edf2;font:15px/1.5 system-ui,sans-serif}}
 header{{padding:16px 24px;background:#141c26;border-bottom:1px solid #253040;
        display:flex;gap:16px;align-items:baseline;flex-wrap:wrap}}
 h1{{margin:0;font-size:18px}} .ts{{color:#8b9bb0;font-size:13px}}
 .zone{{display:grid;grid-template-columns:1fr;gap:14px;max-width:980px;padding:18px 24px}}
 .panel{{background:#161e28;border:1px solid #253040;border-radius:10px;padding:14px 16px}}
 .panel h2{{margin:0 0 10px;font-size:13px;color:#8b9bb0;text-transform:uppercase;letter-spacing:.06em}}
 .card{{display:inline-block;min-width:38px;padding:7px 8px;margin:0 5px 5px 0;background:#f7f9fb;
       border-radius:6px;font-size:17px;text-align:center}}
 .card.empty{{background:#222c38;color:#7c8a9c}}
 .card.bad{{background:#3a2b2b;color:#e2a9a0;border:1px solid #6b3a34;font-size:14px}}
 .big{{font-size:30px;font-weight:700}} .raw{{color:#8b9bb0;font-weight:400;font-size:14px}}
 .rankpill{{display:inline-block;background:#1e3a52;color:#8fd0ff;padding:4px 12px;border-radius:20px;font-size:14px}}
 table{{width:100%;border-collapse:collapse;font-size:14px}}
 th,td{{text-align:left;padding:6px 8px;border-bottom:1px solid #202b38}}
 .bad{{color:#c98b7f}} .none{{color:#7c8a9c;font-style:italic}}
 .warn{{background:#2a2118;border:1px solid #4a3a22;color:#d9b98c;padding:12px 16px;
       border-radius:10px;max-width:932px;margin:0 24px 26px;font-size:13px}}
</style></head><body>
<header><h1>Live PPPoker table</h1><span class="ts">read {stamp} · {meta} · capture every 2s</span></header>
<div class="zone">
 <div class="panel"><h2>Board</h2>
   <div>{''.join(card(c) for c in (st.get('board') or [])) or "<span class='none'>no board cards</span>"}</div></div>
 <div class="panel"><h2>Hero</h2>
   <div>{''.join(card(c) for c in (st.get('hero') or [])) or "<span class='none'>no hero cards</span>"}</div>
   <div style="margin-top:8px"><span class="rankpill">{st.get('hand') or 'not rated'}</span>
   <span class="ts">{st.get('cards',0)} card slots · {st.get('readable',0)} readable</span></div></div>
 <div class="panel"><h2>Pot</h2>
   <div class="big">{money(pot['value']) if pot else '—'}
   {f"<span class='raw'>({pot['text']})</span>" if pot else ''}</div>
   {'' if pot else "<div class='none'>no pot line on screen (some hands show no pot)</div>"}</div>
 <div class="panel"><h2>Seats</h2><table><tr><th>Seat</th><th>Stack</th><th>Bet this street</th></tr>
   {seatrows}</table></div>
</div>
<div class="warn"><b>Read reliability:</b> board and hero slot x-positions in
<code>config/slots.json</code> are still offset from where the client draws cards, so some
slots land between cards and decode wrong or unreadable. Stacks are blank because no glyph
bank exists for the yellow outlined seat numerals yet. Blanks mean “not read”, never “zero”.</div>
</body></html>"""
    with open(OUT, "w", encoding="utf-8") as fh:
        fh.write(html)
    print(f"  {stamp} board={','.join(st.get('board') or []) or '-'} "
          f"hero={','.join(st.get('hero') or []) or '-'} hand={st.get('hand')} "
          f"pot={(pot['text'] if pot else '-')} slots={st.get('cards')}/{st.get('readable')}",
          flush=True)
    return st


def main():
    win = json.load(open(os.path.join(BASE, "config", "window.json"), encoding="utf-8"))
    grab = cv2.imread(GRAB)
    if grab is None:
        sys.exit(f"no grab at {GRAB}")
    crop = grab[win["y"]:win["y"] + win["h"], win["x"]:win["x"] + win["w"]]
    if crop.shape[1] != win["read_w"] or crop.shape[0] != win["read_h"]:
        crop = cv2.resize(crop, (win["read_w"], win["read_h"]), interpolation=cv2.INTER_AREA)
    render(crop, win)
    print(f"-> {OUT}")


if __name__ == "__main__":
    main()
