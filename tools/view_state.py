"""Render runs/table_state/hands.jsonl as a single self-contained HTML page.

The page exists so the pipeline output can be eyeballed without reading jsonl by hand.
Everything shown is what the pipeline actually produced: a hand with no pot read shows
'no pot read' rather than a zero, and a pot series lists each distinct value with the
delta it represents, because a jump is only an action if a sampled frame landed on both
sides of it.

Run:  py -3 tools/view_state.py [hands.jsonl] [out.html]
"""
import json
import os
import sys

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SUITS = {"h": ("heart", "#c0392b"), "d": ("diamond", "#c0392b"),
         "c": ("club", "#1b1b1b"), "s": ("spade", "#1b1b1b")}
GLYPH = {"h": "\u2665", "d": "\u2666", "c": "\u2663", "s": "\u2660"}


def card(code):
    if not code:
        return '<span class="card empty">?</span>'
    rank, suit = code[:-1].upper(), code[-1]
    _, col = SUITS.get(suit, ("", "#1b1b1b"))
    return f'<span class="card" style="color:{col}"><b>{rank}</b>{GLYPH.get(suit, "?")}</span>'


def money(v):
    if v is None:
        return "—"
    if v >= 1_000_000:
        return f"{v / 1_000_000:g}M"
    if v >= 1_000:
        return f"{v / 1_000:g}K"
    return str(v)


def main():
    src = sys.argv[1] if len(sys.argv) > 1 else os.path.join(BASE, "runs", "table_state", "hands.jsonl")
    out = sys.argv[2] if len(sys.argv) > 2 else os.path.join(BASE, "runs", "table_state", "view.html")
    rows = [json.loads(l) for l in open(src, encoding="utf-8") if l.strip()]

    cards_html = []
    for r in rows:
        acts = r.get("pot_actions") or []
        if acts:
            chain = " <span class='arrow'>→</span> ".join(
                f"<span class='pot'>{a['text']}</span>"
                + (f"<span class='delta'>+{money(a['delta'])}</span>" if a["delta"] and a["delta"] > 0
                   else f"<span class='delta neg'>{money(a['delta'])}</span>" if a["delta"] is not None else "")
                for a in acts)
        else:
            chain = "<span class='none'>no pot read in this hand</span>"
        board = "".join(card(c) for c in (r["board"] or [])) or '<span class="none">no board</span>'
        hero = "".join(card(c) for c in (r["hero"] or [])) or '<span class="none">no hero cards</span>'
        cards_html.append(f"""
  <section class="hand">
    <header><h2>Hand {r['hand']}</h2>
      <span class="time">t={r['t0']}s – {r['t1']}s · {r['frames']} frame{'s' if r['frames'] != 1 else ''}
      · {r['pot_reads']} pot read{'s' if r['pot_reads'] != 1 else ''}</span>
      <span class="rank">{r['hand_name'] or 'not rated'}</span></header>
    <div class="row"><label>Board</label><div>{board}</div></div>
    <div class="row"><label>Hero</label><div>{hero}</div></div>
    <div class="row"><label>Pot</label><div class="series">{chain}</div></div>
    <div class="row"><label>Final</label><div class="final">{money(r['pot'])}
      {f"<span class='raw'>({r['pot_text']})</span>" if r['pot_text'] else ''}</div></div>
  </section>""")

    html = f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><title>Table state — {len(rows)} hands</title>
<meta name="viewport" content="width=device-width,initial-scale=1">
<style>
 body{{margin:0;background:#10151b;color:#e8edf2;font:15px/1.5 system-ui,sans-serif}}
 header.page{{padding:22px 28px;border-bottom:1px solid #253040;background:#151c25}}
 h1{{margin:0;font-size:19px}} .sub{{color:#8b9bb0;font-size:13px;margin-top:4px}}
 main{{padding:22px 28px;display:grid;gap:16px;max-width:1000px}}
 section.hand{{background:#161e28;border:1px solid #253040;border-radius:10px;padding:16px 18px}}
 section.hand header{{display:flex;align-items:baseline;gap:14px;flex-wrap:wrap;margin-bottom:12px}}
 h2{{margin:0;font-size:16px}} .time{{color:#8b9bb0;font-size:13px}}
 .rank{{margin-left:auto;background:#1e3a52;color:#8fd0ff;padding:3px 10px;border-radius:20px;font-size:13px}}
 .row{{display:flex;gap:14px;align-items:center;padding:5px 0;border-top:1px solid #202b38}}
 label{{width:52px;color:#8b9bb0;font-size:12px;text-transform:uppercase;letter-spacing:.05em}}
 .card{{display:inline-block;min-width:34px;padding:5px 7px;margin-right:5px;background:#f7f9fb;
        border-radius:5px;font-size:15px;text-align:center}}
 .card b{{margin-right:2px}} .card.empty{{background:#222c38;color:#7c8a9c}}
 .pot{{background:#22303f;padding:3px 9px;border-radius:6px;font-weight:600}}
 .delta{{color:#5fd08a;font-size:13px;margin-left:5px}} .delta.neg{{color:#e2725b}}
 .arrow{{color:#5c6b7d;margin:0 2px}} .none{{color:#7c8a9c;font-style:italic}}
 .final{{font-weight:700;font-size:17px}} .raw{{color:#8b9bb0;font-weight:400;font-size:13px}}
 .note{{color:#8b9bb0;font-size:13px;max-width:1000px;padding:0 28px 26px}}
</style></head><body>
<header class="page"><h1>Poker table state</h1>
<div class="sub">{len(rows)} hands from <code>{os.path.basename(src)}</code> · pot values are OCR reads, shown as the client displayed them</div></header>
<main>{''.join(cards_html)}</main>
<p class="note">A pot series lists every distinct value the reader saw, with the change each step represents.
Single-frame hands cannot have a series — the sampler only visits one minute of the hand.
Stacks are not shown: the per-seat number reader is not working yet, so contributions cannot be attributed to a player.</p>
</body></html>"""
    with open(out, "w", encoding="utf-8") as fh:
        fh.write(html)
    print(f"{len(rows)} hands -> {out}")


if __name__ == "__main__":
    main()
