"""Frame-level ground truth: correct the whole board/hero read in one pass per frame.

Why this exists next to label_cards.py: the 10 frames in config/audit_truth.json are what every
threshold in table_state.py has been tuned against, and 40 more frames have NO truth at all, so a
change can move the audited number and the unaudited sample in opposite directions and nothing says
which one is right. Labelling crops one glyph at a time is the wrong shape for that: a frame-level
pass costs one edit of two short lists per frame, and it is exactly what audit_cmp.py consumes.

Run:
  py -3 tools/label_frames.py --sample 20            # 20 new frames, spread across dataset/raw
  py -3 tools/label_frames.py --audited              # re-check the frames already in the truth file
  py -3 tools/label_frames.py --frames f02904s_...jpg f01488s_...jpg
Then open http://127.0.0.1:8780 and correct the lists; Enter saves and advances.

Each frame is rendered three ways: the annotated frame table_state drew for itself (so a MISSED card
shows as an empty slot you can see), the raw frame, and magnified crops of the board and hero bands,
because the index glyphs are ~24 px and unreadable at frame scale.
"""
import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from PIL import Image

TOOLS = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, TOOLS)
import rcnn  # noqa: E402

BASE = rcnn.BASE
RAW = os.path.join(BASE, "dataset", "raw")
TRUTH = os.path.join(BASE, "config", "audit_truth.json")
OUT = os.path.join(BASE, "runs", "truth_review")
CODE = re.compile(r"^(10|[2-9tjqka])([shdc])$", re.I)


def norm(tok):
    """'10h' / 'th' / 'QH' -> canonical '10h' (audit_cmp takes the rank as code[:-1])."""
    tok = tok.strip().lower().replace("t", "10")
    return tok if CODE.match(tok) else None


def parse(text):
    """Space/comma separated card codes -> (codes, first_bad_token_or_None)."""
    out = []
    for tok in re.split(r"[,\s]+", text.strip()):
        if not tok:
            continue
        c = norm(tok)
        if c is None:
            return None, tok
        out.append(c)
    return out, None


def load_truth():
    try:
        return json.load(open(TRUTH, encoding="utf-8"))
    except Exception:
        return {}


def save_truth(t):
    tmp = TRUTH + ".tmp"
    with open(tmp, "w", encoding="utf-8") as fh:
        json.dump(t, fh, indent=1, ensure_ascii=False)
    os.replace(tmp, TRUTH)


def band_crops(nm, slots):
    """Magnified strips of the two bands: the glyphs are too small to audit at frame scale."""
    stem = os.path.splitext(nm)[0]
    src = os.path.join(RAW, nm)
    if not os.path.exists(src):
        return {}
    img = Image.open(src)
    got = {}
    for role, scale in (("hero", 3), ("board", 2)):
        sl = slots.get(role)
        if not sl:
            continue
        y0, y1 = int(sl["y"][0]), int(sl["y"][1])
        xs = [tuple(x) for x in sl["x"]]
        x0 = min(a for a, _ in xs) - 10
        x1 = max(b for _, b in xs) + 10
        pad = 24 if role == "hero" else 12
        crop = img.crop((max(0, x0), max(0, y0 - pad), min(img.width, x1), min(img.height, y1 + pad)))
        crop = crop.resize((crop.width * scale, crop.height * scale), Image.LANCZOS)
        p = os.path.join(OUT, "band", f"{stem}_{role}.jpg")
        crop.save(p, quality=92)
        got[role] = f"band/{stem}_{role}.jpg"
    return got


class Store:
    lock = threading.Lock()

    def __init__(self, frames, slots):
        self.frames = frames
        self.by_name = {f["frame"]: f for f in frames}
        self.slots = slots

    def api(self):
        t = load_truth()
        out = []
        for f in self.frames:
            nm = f["frame"]
            stem = os.path.splitext(nm)[0]
            tr = t.get(nm)
            out.append({
                "frame": nm, "board": f["board"], "hero": f["hero"],
                "readable": f.get("readable"), "backs": f.get("backs"),
                "truth": tr, "skip": (tr or {}).get("skip") if isinstance(tr, dict) else None,
                "saved": nm in t, "ovl": f.get("ovl"), "bands": f.get("bands", {}),
                "stem": stem,
            })
        return out


class H(BaseHTTPRequestHandler):
    store = None

    def log_message(self, *a):
        pass

    def _send(self, code, body, ctype="application/json"):
        if ctype == "application/json":
            body = json.dumps(body).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        p = self.path.split("?", 1)[0]
        if p == "/":
            self._send(200, PAGE.encode("utf-8"), "text/html; charset=utf-8")
        elif p == "/api/frames":
            self._send(200, self.store.api())
        elif p.startswith("/img/"):
            kind, _, name = p[len("/img/"):].partition("/")
            if kind == "frame":
                f = os.path.join(RAW, os.path.basename(name))
            else:
                f = os.path.join(OUT, kind, os.path.basename(name))
            if not f.startswith(OUT + os.sep) and not f.startswith(RAW + os.sep) or not os.path.exists(f):
                self._send(404, {"err": "no such image"})
                return
            with open(f, "rb") as fh:
                self._send(200, fh.read(), "image/jpeg")
        else:
            self._send(404, {"err": p})

    def do_POST(self):
        p = self.path.split("?", 1)[0]
        n = int(self.headers.get("Content-Length") or 0)
        try:
            body = json.loads(self.rfile.read(n) or b"{}")
        except Exception:
            self._send(400, {"err": "bad json"})
            return
        if p != "/api/save":
            self._send(404, {"err": p})
            return
        nm = body.get("frame", "")
        if nm not in self.store.by_name:
            self._send(400, {"err": "unknown frame " + str(nm)})
            return
        if body.get("skip"):
            why = str(body.get("skip"))
            with Store.lock:
                t = load_truth()
                t[nm] = {"skip": why, "board": [], "hero": []}
                save_truth(t)
            self._send(200, {"saved": nm, "skip": why})
            return
        ent, bad = {}, None
        for role in ("board", "hero"):
            cards, b = parse(body.get(role, "") or "")
            if b:
                bad = f"{role}: {b!r} is not a card (use 2-9 10 j q k a + s h d c)"
            ent[role] = cards
        if bad:
            self._send(400, {"err": bad})
            return
        with Store.lock:
            t = load_truth()
            t[nm] = ent
            save_truth(t)
        self._send(200, {"saved": nm, "board": ent["board"], "hero": ent["hero"]})


PAGE = """<!doctype html><html><head><meta charset="utf-8"><title>frame truth</title><style>
body{background:#14161a;color:#e8eaed;font:14px/1.45 system-ui;margin:0}
header{position:sticky;top:0;background:#1b1e24;padding:8px 14px;display:flex;gap:10px;align-items:center;
 border-bottom:1px solid #2b3038;z-index:5}
main{display:flex;gap:14px;padding:14px;align-items:flex-start}
.col{display:flex;flex-direction:column;gap:10px}
img{background:#000;border:1px solid #2b3038;max-width:100%;cursor:zoom-in}
.lab{color:#8b93a1;font-size:12px;text-transform:uppercase;letter-spacing:.06em}
input[type=text]{width:100%;background:#0e1013;border:1px solid #3a4150;color:#fff;padding:7px;
 font:15px ui-monospace,Consolas,monospace;border-radius:4px}
input:focus{outline:2px solid #4d9fff;border-color:#4d9fff}
button{background:#262b33;border:1px solid #3a4150;color:#e8eaed;padding:6px 10px;border-radius:4px;cursor:pointer}
button.on{background:#2f6df0;border-color:#2f6df0;color:#fff}
.pred{font:13px ui-monospace,Consolas,monospace;color:#9fb3c8}
.row{display:flex;gap:8px;align-items:center;flex-wrap:wrap}
#msg{color:#ffd35c;font-size:13px}
.box{border:1px solid #2b3038;border-radius:6px;padding:10px;background:#171a1f;width:560px}
.done{color:#78d07f}.skip{color:#e57373}
kbd{background:#262b33;border:1px solid #3a4150;border-radius:3px;padding:1px 5px;font:12px monospace}
</style></head><body>
<header><b id="pos">?</b><span id="name"></span>
<button id="ovlbtn">overlay</button><span class="pred" id="pred"></span>
<span style="flex:1"></span><span id="msg"></span>
<button onclick="go(-1)">prev</button><button onclick="go(1)">next</button>
<button id="save" class="on">save + next (Enter)</button></header>
<main><div class="col"><div class="lab">frame</div><img id="big" alt=""></div>
<div class="col box">
 <div class="lab">board (top band)</div><input type="text" id="board" spellcheck="false">
 <img id="bboard" alt="">
 <div class="lab" style="margin-top:8px">hero hand</div><input type="text" id="hero" spellcheck="false">
 <img id="bhero" alt="">
 <div class="row" style="margin-top:10px">
  <button id="skipbtn">not a table state (skip)</button>
  <span class="pred">codes: 6d 9d 10h jc &nbsp;·&nbsp; <kbd>b</kbd>/<kbd>h</kbd> jump to a field ·
   <kbd>o</kbd> overlay · <kbd>x</kbd> skip · <kbd>Enter</kbd> save+next · <kbd>j</kbd>/<kbd>k</kbd> step</span>
 </div>
</div></main>
<script>
let F=[],i=0,ovl=true;
function show(){
 const f=F[i];document.getElementById('pos').textContent=(i+1)+'/'+F.length+
  '  ('+F.filter(x=>x.saved).length+' saved)';
 document.getElementById('name').innerHTML=f.frame+(f.skip?' <span class="skip">[skipped: '+f.skip+']</span>'
  :(f.saved?' <span class="done">[in truth file]</span>':''));
 document.getElementById('big').src='/img/'+(ovl&&f.ovl?'ovl/':'frame/')+f.frame;
 document.getElementById('pred').textContent='read: board '+f.board.join(' ')+' | hero '+f.hero.join(' ')
  +' | '+f.readable+' readable, '+f.backs+' backs';
 const t=f.truth&&!f.skip?f.truth:null;
 document.getElementById('board').value=(t?t.board:f.board).join(' ');
 document.getElementById('hero').value=(t?t.hero:f.hero).join(' ');
 document.getElementById('bboard').src=f.bands.board?('/img/'+f.bands.board):'';
 document.getElementById('bhero').src=f.bands.hero?('/img/'+f.bands.hero):'';
 document.getElementById('skipbtn').classList.toggle('on',!!f.skip);
 msg('');
}
function msg(s,ok){const m=document.getElementById('msg');m.textContent=s;m.style.color=ok?'#78d07f':'#ffd35c';}
async function save(adv){
 const f=F[i];const body={frame:f.frame,board:document.getElementById('board').value,
  hero:document.getElementById('hero').value};
 if(document.getElementById('skipbtn').classList.contains('on')&&adv&&!body.board.trim()&&!body.hero.trim())
   body.skip='not a table state';
 const r=await fetch('/api/save',{method:'POST',headers:{'Content-Type':'application/json'},
  body:JSON.stringify(body)});
 const j=await r.json();
 if(!r.ok){msg(j.err||'rejected');return;}
 f.saved=true;f.truth={board:j.board,hero:j.hero};msg('saved '+f.frame,true);
 if(adv)go(1);
}
function go(d){i=Math.max(0,Math.min(F.length-1,i+d));show();}
document.getElementById('save').onclick=()=>save(true);
document.getElementById('ovlbtn').onclick=()=>{ovl=!ovl;show();};
document.getElementById('skipbtn').onclick=async()=>{
 const f=F[i];const b=document.getElementById('board'),h=document.getElementById('hero');
 const on=document.getElementById('skipbtn').classList.toggle('on');
 if(on){b.value='';h.value='';}else{b.value=f.board.join(' ');h.value=f.hero.join(' ');}
};
addEventListener('keydown',e=>{
 if(e.key==='Enter'){e.preventDefault();save(true);return;}
 const inField=/INPUT|TEXTAREA/.test(document.activeElement.tagName);
 if(inField&&e.key!=='Escape')return;
 if(e.key==='b'){e.preventDefault();document.getElementById('board').focus();}
 if(e.key==='h'){e.preventDefault();document.getElementById('hero').focus();}
 if(e.key==='o'){ovl=!ovl;show();}
 if(e.key==='x'){document.getElementById('skipbtn').click();}
 if(e.key==='j'||e.key==='ArrowRight')go(1);
 if(e.key==='k'||e.key==='ArrowLeft')go(-1);
});
fetch('/api/frames').then(r=>r.json()).then(d=>{F=d;show();});
</script></body></html>"""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--frames", nargs="*", default=[], help="frame files in dataset/raw")
    ap.add_argument("--sample", type=int, default=0, help="take N frames NOT yet in the truth file, "
                                                          "spread evenly across dataset/raw")
    ap.add_argument("--audited", action="store_true", help="include the frames already in audit_truth.json")
    ap.add_argument("--port", type=int, default=8780)
    args = ap.parse_args()

    slots = {k: v for k, v in json.load(open(os.path.join(BASE, "config", "slots.json"), encoding="utf-8")).items()
             if not k.startswith("_")}
    truth = {k for k in load_truth() if not k.startswith("_")}
    have = sorted(os.listdir(RAW))
    picked = [f if f.endswith(".jpg") else f + ".jpg" for f in args.frames]
    if args.audited:
        picked = sorted(set(picked) | truth)
    if args.sample:
        pool = [f for f in have if f not in truth]
        step = max(1, len(pool) // args.sample)
        picked = sorted(set(picked) | set(pool[::step][: args.sample]))
    if not picked:
        picked = sorted(truth)
    if not picked:
        sys.exit("no frames selected: pass --frames / --sample / --audited")

    os.makedirs(os.path.join(OUT, "ovl"), exist_ok=True)
    os.makedirs(os.path.join(OUT, "band"), exist_ok=True)
    js = os.path.join(OUT, "read.json")
    print("running table_state on %d frames ..." % len(picked))
    subprocess.run([sys.executable, os.path.join(TOOLS, "table_state.py"), *picked, "--draw",
                    "--json", js], cwd=BASE, check=True)
    rows = json.load(open(js, encoding="utf-8"))
    frames = []
    for r in rows:
        stem = os.path.splitext(r["frame"])[0]
        src = os.path.join(BASE, "runs", "table_state", stem + ".jpg")
        ovl = None
        if os.path.exists(src):
            shutil.copy(src, os.path.join(OUT, "ovl", stem + ".jpg"))
            ovl = "ovl/" + stem + ".jpg"
        r["ovl"] = ovl
        r["bands"] = band_crops(r["frame"], slots)
        frames.append(r)
    H.store = Store(frames, slots)
    print("frame truth on http://127.0.0.1:%d  (%d frames, %d already in the truth file)"
          % (args.port, len(frames), len(truth)))
    print("saving into", TRUTH)
    ThreadingHTTPServer(("127.0.0.1", args.port), H).serve_forever()


if __name__ == "__main__":
    main()
