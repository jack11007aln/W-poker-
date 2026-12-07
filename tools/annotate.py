"""Local web annotator for the poker dataset (stdlib only).

Usage:  py -3 tools/annotate.py [--port 8770] [--data dataset/raw] [--labels dataset/labels]

Open http://127.0.0.1:8770 in a browser.
Keys: 1-9,0,-,= ... select class | drag = draw box | click box + Del = delete
      Left/Right or ,/. = prev/next image | S = save | A = save & next
Labels are written as YOLO txt: cls cx cy w h (normalised to image size).
"""
import argparse
import json
import os
import re
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ap = argparse.ArgumentParser()
ap.add_argument("--port", type=int, default=8770)
ap.add_argument("--data", default=os.path.join(BASE, "dataset", "raw"))
ap.add_argument("--labels", default=os.path.join(BASE, "dataset", "labels"))
args = ap.parse_args()
os.makedirs(args.labels, exist_ok=True)

CLASSES = json.load(open(os.path.join(BASE, "config", "classes.json"), encoding="utf-8"))["classes"]
IMAGES = sorted(f for f in os.listdir(args.data) if f.lower().endswith((".jpg", ".png")))

PAGE = """<!doctype html><html><head><meta charset=utf-8><title>Poker Annotator</title>
<style>
body{background:#14161a;color:#dfe3e8;font:13px/1.4 system-ui;margin:0}
#bar{position:sticky;top:0;background:#1d2025;padding:6px 10px;display:flex;gap:6px;flex-wrap:wrap;align-items:center;border-bottom:1px solid #2b3038}
.cls{padding:3px 6px;border:1px solid #333a44;border-radius:4px;background:#22262d;cursor:pointer}
.cls.sel{background:#2f6feb;border-color:#2f6feb;color:#fff}
.cls .k{opacity:.6;font-size:10px}
#stage{position:relative;margin:10px;line-height:0}
img{max-width:calc(100vw - 40px);max-height:calc(100vh - 140px);border:1px solid #2b3038}
.box{position:absolute;border:1.5px solid #ffd166;background:rgba(255,209,102,.12)}
.box.sel{border-color:#ff5d5d;background:rgba(255,93,93,.2)}
.box span{position:absolute;top:-16px;left:0;font:11px system-ui;color:#ffd166;white-space:nowrap}
.box.sel span{color:#ff5d5d}
#stat{color:#8b94a1}
button{background:#22262d;color:#dfe3e8;border:1px solid #333a44;border-radius:4px;padding:4px 9px;cursor:pointer}
</style></head><body>
<div id=bar><button id=prev>◀ prev</button><b id=idx></b><button id=next>next ▶</button>
<button id=save>Save (S)</button><button id=saven>Save+Next (A)</button><span id=stat></span></div>
<div id=bar class=clsrow></div>
<div id=stage><img id=img><div id=overlay></div></div>
<script>
const KEYS=['1','2','3','4','5','6','7','8','9','0','-','=','q','w','e','r','t','y','u','i','o','p','[',']','a','s','d','f','g','h'];
const CLS=__CLS_JSON__;const IMGL=__IMGL__;let imgIdx=0,boxes=[],cur=30,sel=-1,scale=1;
function keyLabel(i){return i<KEYS.length?KEYS[i]:''}
function bar(){const b=document.querySelectorAll('.clsrow')[0];b.innerHTML='';CLS.forEach((c,i)=>{const d=document.createElement('div');d.className='cls'+(i===cur?' sel':'');d.innerHTML=`<span class=k>${keyLabel(i)}</span> ${c}`;d.onclick=()=>{cur=i;bar()};b.appendChild(d)})}
function labelPath(){return document.getElementById('img').dataset.name.replace(/\\.(jpg|png)$/i,'.txt')}
function draw(){const o=document.getElementById('overlay');o.innerHTML='';const im=document.getElementById('img');
 scale=im.clientWidth/im.naturalWidth;
 boxes.forEach((b,i)=>{const d=document.createElement('div');d.className='box'+(i===sel?' sel':'');
  d.style.left=(b[1]*im.naturalWidth*scale)+'px';d.style.top=(b[2]*im.naturalHeight*scale)+'px';
  d.style.width=(b[3]*im.naturalWidth*scale)+'px';d.style.height=(b[4]*im.naturalHeight*scale)+'px';
  d.innerHTML=`<span>${CLS[b[0]]}</span>`;d.onclick=e=>{e.stopPropagation();sel=i;draw()};o.appendChild(d)})
 document.getElementById('stat').textContent=`${boxes.length} boxes · ${imgIdx+1}/${IMGL.length}`;}
async function load(){const im=document.getElementById('img');im.src='/img/'+IMGL[imgIdx];im.dataset.name=IMGL[imgIdx];
 await new Promise(r=>im.onload=r);document.getElementById('idx').textContent=IMGL[imgIdx];
 const r=await fetch('/labels?file='+IMGL[imgIdx]);const t=await r.text();
 boxes=t.trim()?t.trim().split('\\n').map(l=>l.trim().split(/\\s+/).map(Number)):[];sel=-1;draw()}
async function save(){const r=await fetch('/labels',{method:'POST',headers:{'content-type':'application/json'},
 body:JSON.stringify({file:IMGL[imgIdx],lines:boxes.map(b=>b.map(v=>v.toFixed(6)).join(' '))})});
 document.getElementById('stat').textContent='saved '+(await r.text())}
document.getElementById('prev').onclick=()=>{if(imgIdx)  {imgIdx--;load()}};
document.getElementById('next').onclick=()=>{if(imgIdx<IMGL.length-1){imgIdx++;load()}};
document.getElementById('save').onclick=save;
document.getElementById('saven').onclick=async()=>{await save();if(imgIdx<IMGL.length-1){imgIdx++;load()}};
const st=document.getElementById('stage');
let drag=null;
st.addEventListener('mousedown',e=>{if(e.target.closest('.box'))return;const im=document.getElementById('img');
 const r=im.getBoundingClientRect();drag={x0:(e.clientX-r.left)/scale,y0:(e.clientY-r.top)/scale,cls:cur};
 boxes.push([drag.cls,drag.x0/im.naturalWidth,drag.y0/im.naturalHeight,0,0]);sel=boxes.length-1;draw()});
st.addEventListener('mousemove',e=>{if(!drag)return;const im=document.getElementById('img');const r=im.getBoundingClientRect();
 const x=(e.clientX-r.left)/scale,y=(e.clientY-r.top)/scale;const b=boxes[sel];
 const x0=Math.min(drag.x0,x),y0=Math.min(drag.y0,y),w=Math.abs(x-drag.x0),h=Math.abs(y-drag.y0);
 b[1]=x0/im.naturalWidth;b[2]=y0/im.naturalHeight;b[3]=w/im.naturalWidth;b[4]=h/im.naturalHeight;draw()});
window.addEventListener('mouseup',()=>{if(!drag)return;const b=boxes[sel];
 if(b[3]<0.005||b[4]<0.005){boxes.splice(sel,1)}drag=null;draw()});
window.addEventListener('keydown',e=>{const k=KEYS.indexOf(e.key);
 if(k>=0&&k<CLS.length){cur=k;bar()}
 else if(e.key==='ArrowLeft'||e.key===','){if(imgIdx){imgIdx--;load()}}
 else if(e.key==='ArrowRight'||e.key==='.'){if(imgIdx<IMGL.length-1){imgIdx++;load()}}
 else if(e.key==='Delete'||e.key==='Backspace'){if(sel>=0){boxes.splice(sel,1);sel=-1;draw()}}
 else if(e.key==='s'||e.key==='S'){e.preventDefault();save()}
 else if(e.key==='a'||e.key==='A'){e.preventDefault();document.getElementById('saven').click()}});
window.__ready=()=>{bar();load()};window.__ready();
</script></body></html>"""


class H(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def _send(self, code, body, ctype="text/html; charset=utf-8"):
        data = body.encode() if isinstance(body, str) else body
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        if self.path in ("/", "/index.html"):
            page = (PAGE.replace("__CLS_JSON__", json.dumps(CLASSES))
                        .replace("__IMGL__", json.dumps(IMAGES)))
            self._send(200, page)
        elif self.path.startswith("/img/"):
            name = os.path.basename(self.path[5:])
            p = os.path.join(args.data, name)
            if not os.path.isfile(p):
                self._send(404, b"missing")
                return
            with open(p, "rb") as fh:
                self._send(200, fh.read(), "image/jpeg")
        elif self.path.startswith("/labels"):
            q = self.path.split("?", 1)[1] if "?" in self.path else ""
            m = re.search(r"file=([^&]+)", q)
            name = os.path.basename(m.group(1)) if m else ""
            p = os.path.join(args.labels, re.sub(r"\.(jpg|png)$", ".txt", name, flags=re.I))
            self._send(200, open(p, encoding="utf-8").read() if os.path.isfile(p) else "")
        else:
            self._send(404, b"nope")

    def do_POST(self):
        if not self.path.startswith("/labels"):
            self._send(404, b"nope")
            return
        n = int(self.headers.get("Content-Length", 0))
        payload = json.loads(self.rfile.read(n))
        name = re.sub(r"\.(jpg|png)$", ".txt", os.path.basename(payload["file"]), flags=re.I)
        p = os.path.join(args.labels, name)
        with open(p, "w", encoding="utf-8") as fh:
            fh.write("\n".join(payload["lines"]) + ("\n" if payload["lines"] else ""))
        self._send(200, f"{name} ({len(payload['lines'])} boxes)")


if __name__ == "__main__":
    print(f"{len(IMAGES)} images, {len(CLASSES)} classes -> http://127.0.0.1:{args.port}")
    print(f"labels: {args.labels}")
    ThreadingHTTPServer(("127.0.0.1", args.port), H).serve_forever()
