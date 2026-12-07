"""Build the poker frame dataset from the screen recording.

Decodes the video sequentially (seeking is broken for this AV1 file), crops to the
app window from config/window.json, keeps frames whose table state changed, and
writes poker/dataset/raw/*.jpg plus dataset/manifest.json.

Env knobs:
  STEP_S       seconds between candidate frames (default 1.0)
  DIFF_THRESH  min mean-abs change in the crop to keep a frame (default 0.02)
  MIN_GAP_S    min seconds between kept frames (default 1.0)
  MAX_FRAMES   cap on kept frames (default 4000)
  START_S / END_S   time range (default whole video)
"""
import json
import os

import av
import numpy as np

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CFG = json.load(open(os.path.join(BASE, "config", "window.json"), encoding="utf-8"))
RAW = os.path.join(BASE, "dataset", os.environ.get("RAW_SUBDIR", "raw"))
os.makedirs(RAW, exist_ok=True)

STEP_S = float(os.environ.get("STEP_S", "1.0"))
DIFF_THRESH = float(os.environ.get("DIFF_THRESH", "0.02"))
MIN_GAP_S = float(os.environ.get("MIN_GAP_S", "1.0"))
MAX_FRAMES = int(os.environ.get("MAX_FRAMES", "4000"))
START_S = float(os.environ.get("START_S", "0"))
END_S = float(os.environ.get("END_S", "3712"))

box = (CFG["x"], CFG["y"], CFG["w"], CFG["h"])
x, y, w, h = box
print(f"crop box = {box}", flush=True)

c = av.open(CFG["video"])
s = c.streams.video[0]
s.thread_type = "AUTO"
fps = float(s.average_rate)
step_frames = max(1, int(round(STEP_S * fps)))
small_size = (186, 282)  # crop downscaled for diffing

prev = None
last_kept = -1e9
kept = []
n = 0
for frame in c.decode(s):
    t = frame.pts * s.time_base if (frame.pts is not None and s.time_base) else n / fps
    if t < START_S:
        n += 1
        continue
    if t > END_S:
        break
    n += 1
    if n % step_frames:
        continue
    img = frame.to_image()
    crop = img.crop((x, y, x + w, y + h))
    small = np.asarray(crop.resize(small_size), dtype=np.float32) / 255.0
    diff = 1.0 if prev is None else float(np.abs(small - prev).mean())
    prev = small
    if diff < DIFF_THRESH or (t - last_kept) < MIN_GAP_S:
        continue
    name = f"f{int(t):05d}s_{n:06d}.jpg"
    crop.save(os.path.join(RAW, name), quality=93)
    kept.append({"file": name, "t": round(float(t), 2), "frame": n, "diff": round(diff, 4)})
    last_kept = t
    if len(kept) % 100 == 0:
        print(f"  t={t:7.1f}s kept={len(kept)} diff={diff:.3f}", flush=True)
    if len(kept) >= MAX_FRAMES:
        print(f"hit MAX_FRAMES={MAX_FRAMES} at t={t:.1f}s", flush=True)
        break

with open(os.path.join(BASE, "dataset", os.environ.get("MANIFEST_NAME", "manifest.json")), "w", encoding="utf-8") as fh:
    json.dump({"video": CFG["video"], "crop": CFG, "count": len(kept), "frames": kept}, fh, indent=1)
print(f"DONE decoded_frames={n} kept={len(kept)} -> {RAW}", flush=True)
c.close()
