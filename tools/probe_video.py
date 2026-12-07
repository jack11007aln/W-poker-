"""Print basic properties of a video file using PyAV."""
import sys
import av

path = sys.argv[1] if len(sys.argv) > 1 else r"C:\Users\jacka\Videos\Radeon ReLive\unknown\unknown_2026.12.06-13.46.mp4"
c = av.open(path)
s = c.streams.video[0]
dur = c.duration / av.time_base if c.duration else s.duration / s.time_base
print(f"path      : {path}")
print(f"codec     : {s.codec_context.name}")
print(f"size      : {s.codec_context.width}x{s.codec_context.height}")
print(f"fps       : {float(s.average_rate):.3f}")
print(f"frames    : {s.frames}")
print(f"duration  : {dur:.1f} s = {dur/60:.1f} min")
print(f"bitrate   : {s.bit_rate/1e6:.2f} Mbps" if s.bit_rate else "bitrate   : n/a")
c.close()
