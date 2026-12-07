"""Grab evenly spaced preview frames from a video into poker/preview/."""
import os
import sys
import av
from PIL import Image

VIDEO = r"C:\Users\jacka\Videos\Radeon ReLive\unknown\unknown_2026.12.06-13.46.mp4"
OUT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "preview")
N = int(sys.argv[1]) if len(sys.argv) > 1 else 8

os.makedirs(OUT, exist_ok=True)
c = av.open(VIDEO)
s = c.streams.video[0]
duration = c.duration / av.time_base
for i in range(N):
    t = duration * (i + 0.5) / N
    c.seek(int(t * av.time_base), stream=s)
    frame = None
    for packet in c.demux(s):
        for f in packet.decode():
            frame = f
            break
        if frame:
            break
    if frame is None:
        print(f"frame {i}: nothing decoded at t={t:.1f}s")
        continue
    img = frame.to_image()
    img.thumbnail((1280, 720))
    out = os.path.join(OUT, f"prev_{i:02d}_t{int(t)}s.jpg")
    img.save(out, quality=88)
    print(out)
c.close()
