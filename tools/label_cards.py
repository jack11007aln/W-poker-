"""Fast web labeller for the card corner patches harvested by harvest_cards.py.

Usage:  py -3 tools/label_cards.py [--port 8771]

Open http://127.0.0.1:8771. Each patch is one card slot's index pip, and each is
labelled once for rank and once for suit; labelling is written straight to
dataset/cards/labels.jsonl and reused for every duplicate instance of that patch.

Keys:  2 3 4 5 6 7 8 9 0 j q k a   rank (0 = ten)
       s h d c                     suit (spade heart diamond club)
       b                           card back (face down)      x  junk / not a card
       u                           unsure (skipped by training)
       Space / Right               next unlabelled            Left  previous patch
       g                           toggle: all patches vs unlabelled only
A rank+suit pair saves and advances automatically.
"""
import argparse
import json
import os
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CARDS = os.path.join(BASE, "dataset", "cards")
CROPS = os.path.join(CARDS, "crops")
MANIFEST = os.path.join(CARDS, "manifest.json")
LABELS = os.path.join(CARDS, "labels.jsonl")

ap = argparse.ArgumentParser()
ap.add_argument("--port", type=int, default=8771)
ap.add_argument("--queue", default=os.path.join(CARDS, "queue.json"),
                help="priority order written by tools/priority_queue.py (missing file = most-frequent-first)")
args = ap.parse_args()

if not os.path.isfile(MANIFEST):
    raise SystemExit(f"no {MANIFEST} — run tools/harvest_cards.py first")


def load_labels():
    out = {}
    if os.path.isfile(LABELS):
        for line in open(LABELS, encoding="utf-8"):
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                continue
            out[rec["id"]] = rec
    return out


def save_label(rec):
    labels = load_labels()
    labels[rec["id"]] = rec
    tmp = LABELS + ".tmp"
    with open(tmp, "w", encoding="utf-8") as fh:
        for rec in labels.values():
            fh.write(json.dumps(rec) + "\n")
    os.replace(tmp, LABELS)


def items():
    man = json.load(open(MANIFEST, encoding="utf-8"))
    labels = load_labels()
    hints = {}
    if args.queue and os.path.isfile(args.queue):
        for n, q in enumerate(json.load(open(args.queue, encoding="utf-8"))):
            hints[q["id"]] = (n, q)
    out = []
    for p in man["patches"]:
        pid = p["id"]
        if not os.path.isfile(os.path.join(CROPS, pid + ".jpg")):
            continue
        rec = {"id": pid, "count": p["count"], "w": p["w"], "h": p["h"], "label": labels.get(pid)}
        h = hints.get(pid)
        if h and not rec["label"]:
            rec["pred"] = {"rank": h[1].get("pred_rank"), "suit": h[1].get("pred_suit"),
                           "why": h[1].get("why", "")}
        out.append(rec)
    out.sort(key=lambda r: (hints.get(r["id"], (10 ** 9,))[0], -r["count"]))
    return out


PAGE = """<!doctype html><html><head><meta charset=utf-8><title>card patch labeller</title>
<style>
 body{background:#15171b;color:#e8eaed;font-family:system-ui,sans-serif;margin:0;padding:18px}
 h1{font-size:16px;margin:0 0 10px} #bar{height:6px;background:#2b2f36;border-radius:3px;margin:8px 0 14px}
 #fill{height:6px;background:#4ec97a;border-radius:3px;width:0}
 #stage{display:flex;gap:22px;align-items:flex-start;flex-wrap:wrap}
 #big{background:#fff;border:3px solid #4ec97a;border-radius:6px;image-rendering:pixelated;max-width:340px}
 #side{min-width:300px} .pill{display:inline-block;padding:6px 10px;margin:3px;border-radius:5px;background:#2b2f36;font-size:14px}
 .pill b{color:#4ec97a} #grid{margin-top:14px;display:grid;grid-template-columns:repeat(10,1fr);gap:6px}
 .cell{background:#fff;border:2px solid #3a3f47;border-radius:4px;padding:0;cursor:pointer}
 .cell img{width:100%;display:block;image-rendering:pixelated} .cell.cur{border-color:#4ec97a}
 .cell.done{border-color:#2e7d4f;opacity:.55} .cell.junk{border-color:#a33;opacity:.4}
 #msg{color:#ffd166;font-size:14px;min-height:20px;margin-top:10px}
 #legend{color:#9aa0a6;font-size:12px;margin-top:12px;line-height:1.6}
</style></head><body>
<h1>card index pips — <span id="pos"></span></h1>
<div id=bar><div id=fill></div></div>
<div id=stage><div id=stage2>
 <img id=big alt="">
 <div id=side><div id=pills></div><div id=msg></div>
 <div id=legend>rank: 2 3 4 5 6 7 8 9 0(=10) j q k a &nbsp; suit: s h d c<br>
 b = card back &nbsp; x = junk &nbsp; u = unsure &nbsp; e = accept the matcher's guess &nbsp; space = skip &nbsp; ←→ = move &nbsp; g = show all/labeled</div></div>
</div></div>
<div id=grid></div>
<script>
let L=[], i=0, pend={}, all=false;
async function boot(){
  L = await (await fetch('/api/list')).json();
  i = L.findIndex(r=>!r.label); if(i<0) i=0;
  draw();
}
function draw(){
  const r=L[i]; const n=L.filter(x=>x.label).length;
  document.getElementById('pos').textContent=(i+1)+' / '+L.length+'   ('+n+' labelled, '+(L.length-n)+' to go)';
  document.getElementById('fill').style.width=(100*n/L.length)+'%';
  document.getElementById('big').src='/img/'+r.id;
  const l=r.label;
  const t=l?(l.junk?'JUNK':l.unsure?'unsure':l.back?'back':((l.rank||'?')+' / '+(l.suit||'?'))):'unlabelled';
  document.getElementById('pills').innerHTML='<span class=pill>'+r.id+' &times;<b>'+r.count+'</b></span>'
    +'<span class=pill>'+r.w+'x'+r.h+'</span><span class=pill>now: <b>'+t+'</b></span>'
    +(r.pred&&r.pred.rank?('<span class=pill>matcher says <b>'+r.pred.rank+' / '+(r.pred.suit||'?')
      +'</b>'+(r.pred.suit?' \u2014 e accepts':' (no suit)')+'</span>'):'');
  document.getElementById('grid').innerHTML=L.slice(0,200).map((x,k)=>
    '<div class="cell '+(k===i?'cur ':'')+(x.label?(x.label.junk||x.label.unsure?'junk':'done'):'')
    +'"><img src=/img/'+x.id+'></div>').join('');
}
function set(i2){ i=Math.max(0,Math.min(L.length-1,i2)); pend={}; document.getElementById('msg').textContent=''; draw(); }
async function commit(rec){
  await fetch('/api/label',{method:'POST',headers:{'content-type':'application/json'},body:JSON.stringify(rec)});
  L[i].label=rec;
  let j=i+1; while(j<L.length && L[j].label && !all) j++;
  if(j<L.length) set(j); else { draw(); document.getElementById('msg').textContent='all done'; }
}
function tap(k){
  const r=L[i];
  if(RANK[k]){ pend.rank=RANK[k]; document.getElementById('msg').textContent='rank '+pend.rank+' — now suit (s h d c)'; draw(); return; }
  if(SUIT[k]){
    if(!pend.rank){ document.getElementById('msg').textContent='rank first'; return; }
    commit({id:r.id, rank:pend.rank, suit:SUIT[k]}); return;
  }
  if(k==='b') return commit({id:r.id, back:true});
  if(k==='x') return commit({id:r.id, junk:true});
  if(k==='u') return commit({id:r.id, unsure:true});
  if(k==='e'){
    if(!r.pred||!r.pred.rank){ document.getElementById('msg').textContent='no prediction here'; return; }
    if(!r.pred.suit){ document.getElementById('msg').textContent='prediction has no suit — type rank + suit'; return; }
    return commit({id:r.id, rank:r.pred.rank, suit:r.pred.suit});
  }
}
const RANK=RANKKEYS(), SUIT=SUITKEYS();
function RANKKEYS(){return {'2':'2','3':'3','4':'4','5':'5','6':'6','7':'7','8':'8','9':'9','0':'10','j':'j','q':'q','k':'k','a':'a'};}
function SUITKEYS(){return {'s':'spade','h':'heart','d':'diamond','c':'club'};}
document.addEventListener('keydown',e=>{
  const k=e.key.toLowerCase();
  if(k===' '||k==='arrowright'){ e.preventDefault(); set(i+1); return; }
  if(k==='arrowleft'){ e.preventDefault(); set(i-1); return; }
  if(k==='g'){ all=!all; document.getElementById('msg').textContent='show '+(all?'all':'unlabelled'); return; }
  if(k==='backspace'){ e.preventDefault(); set(i-1); return; }
  tap(k);
});
document.getElementById('grid').addEventListener('click',e=>{
  const c=e.target.closest('.cell'); if(!c) return;
  set([...c.parentNode.children].indexOf(c));
});
boot();
</script></body></html>"""


class H(BaseHTTPRequestHandler):
    def log_message(self, *a):  # quiet
        pass

    def _send(self, code, body, ctype="text/html; charset=utf-8"):
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if self.path in ("/", "/index.html"):
            self._send(200, PAGE.encode())
        elif self.path == "/api/list":
            self._send(200, json.dumps(items()).encode(), "application/json")
        elif self.path.startswith("/img/"):
            pid = os.path.basename(self.path[5:])
            p = os.path.join(CROPS, pid + ".jpg")
            if pid.replace("p", "").isdigit() and os.path.isfile(p):
                self._send(200, open(p, "rb").read(), "image/jpeg")
            else:
                self._send(404, b"no such patch")
        else:
            self._send(404, b"n/a")

    def do_POST(self):
        if self.path != "/api/label":
            self._send(404, b"n/a")
            return
        n = int(self.headers.get("Content-Length", 0))
        try:
            rec = json.loads(self.rfile.read(n))
            assert isinstance(rec.get("id"), str)
        except Exception as e:  # noqa: BLE001
            self._send(400, str(e).encode())
            return
        save_label(rec)
        self._send(200, b'{"ok":true}', "application/json")


print(f"http://127.0.0.1:{args.port}  ({len(items())} patches, {len(load_labels())} already labelled)")
ThreadingHTTPServer(("127.0.0.1", args.port), H).serve_forever()
