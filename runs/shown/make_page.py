"""Build an inspection page for a list of crop ids served by label_cards.py.

Usage: py -3 poker/runs/shown/make_page.py p00457 p00587 ...
"""
import base64
import json
import os
import sys
import urllib.request

IDS = sys.argv[1:] or ["p00457", "p00587", "p00597", "p00629"]
HERE = os.path.dirname(os.path.abspath(__file__))
BASE = os.path.dirname(os.path.dirname(HERE))          # .../poker

q = {x["id"]: x for x in json.load(open(os.path.join(BASE, "dataset/cards/queue.json"), encoding="utf-8"))}
lab = {}
for line in open(os.path.join(BASE, "dataset/cards/labels.jsonl"), encoding="utf-8"):
    r = json.loads(line)
    lab[r["id"]] = r

rows = []
for pid in IDS:
    img = urllib.request.urlopen("http://127.0.0.1:8771/img/" + pid, timeout=20).read()
    rows.append((pid, base64.b64encode(img).decode(), q.get(pid, {}), lab.get(pid)))

CSS = """
body{background:#15171b;color:#e8eaed;font:14px/1.5 system-ui;padding:24px}
h1{font-size:18px;margin:0 0 4px} p.sub{color:#9aa4b2;margin:0 0 20px}
.grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(300px,1fr));gap:18px}
.card{background:#1f2229;border:1px solid #2c313a;border-radius:10px;padding:14px}
img{image-rendering:pixelated;width:100%;max-width:340px;background:#fff;border-radius:6px;display:block}
table{margin-top:10px;border-collapse:collapse}
td{padding:2px 10px 2px 0;color:#aab2bd;vertical-align:top}
b{color:#e8eaed}
"""

parts = ['<!doctype html><meta charset=utf-8><title>Crops waiting for labels</title>',
         "<style>" + CSS + "</style>",
         "<h1>Crops waiting for a label</h1>",
         "<p class=sub>Upscaled nearest-neighbour, exactly as the matcher sees them. "
         "Blank or half-a-card crops are the ones you mark junk with <b>x</b> in the labeller.</p>",
         '<div class="grid">']
for pid, img, qq, lb in rows:
    if lb is None:
        label = "not labelled"
    elif lb.get("junk"):
        label = "junk (discarded)"
    else:
        label = "%s %s" % (lb.get("rank"), lb.get("suit"))
    parts.append(
        '<div class="card"><img src="data:image/png;base64,%s" alt="%s">'
        "<table><tr><td>id</td><td><b>%s</b></td></tr>"
        "<tr><td>matcher says</td><td><b>%s</b> &middot; margin %s</td></tr>"
        "<tr><td>why queued</td><td>%s</td></tr>"
        "<tr><td>your label</td><td><b>%s</b></td></tr></table></div>"
        % (img, pid, pid, qq.get("pred"), qq.get("margin"), qq.get("why"), label)
    )
parts.append("</div>")

out = os.path.join(HERE, "crops.html")
open(out, "w", encoding="utf-8").write("".join(parts))
for pid, _img, qq, lb in rows:
    print(pid, qq.get("pred"), qq.get("margin"), qq.get("why"), "| label:", lb)
print("wrote", out)
