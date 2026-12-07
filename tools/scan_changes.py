"""Sequentially decode a video and report per-sample frame difference, saving previews.

Seeks can be unreliable (identical frames), so this walks the stream in order.
"""
import os
import sys
import hashlib
import av
import numpy as np

VIDEO = r"C:\Users\jacka\Videos\Radeon ReLive\unknown\unknown_2026.12.06-13.46.mp4"
OUT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "preview")
if len(sys.argv) > 1:
    OUT = sys.argv[1]
os.makedirs(OUT, exist_ok=True)

START_S = float(os.environ.get("START_S", "0"))
DURATION_S = float(os.environ.get("DURATION_S", "3712"))
STEP_S = float(os.environ.get("STEP_S", "60"))
THRESH = float(os.environ.get("DIFF_THRESH", "0.012"))

c = av.open(VIDEO)
s = c.streams.video[0]
s.thread_type = "AUTO"
fps = float(s.average_rate)
start_pts = int(START_S * s.time_base) if s.time_base else 0
if start_pts:
    c.seek(start_pts, stream=s)

prev = None
last_saved_t = -1e9
saved = 0
tested = 0
step_frames = int(STEP_S * fps)
count = 0
t0 = 0.0
for frame in c.decode(s):
    pts = frame.pts
    t = pts * s.time_base if (pts is not None and s.time_base) else 0.0
    if t > DURATION_S:
        break
    count += 1
    if count % 15:
        continue  # sample ~2 fps of the timeline for change detection
    small = np.asarray(frame.to_image().resize((160, 90)), dtype=np.float32) / 255.0
    tested += 1
    if prev is None:
        diff = 1.0
    else:
        diff = float(np.abs(small - prev).mean())
    prev = small
    if diff > THRESH or (t - last_saved_t) > 900:
        img = frame.to_image()
        img.thumbnail((1600, 900))
        out = os.path.join(OUT, f"seq_t{int(t):05d}s_d{diff:.3f}.jpg")
        img.save(out, quality=85)
        last_saved_t = t
        saved += 1
        print(f"t={t:8.1f}s diff={diff:.4f} -> {out}", flush=True)
print(f"tested={tested} saved={saved}")
c.close()
