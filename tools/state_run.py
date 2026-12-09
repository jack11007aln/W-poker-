"""End-to-end run: video -> changed frames -> dataset/raw -> table_state -> per-frame hand readout.

This is the piece that connects the detector to something usable. Everything before it (sample_preview,
scan_changes) produced previews for humans; everything after it (table_state, audit_cmp) expects frames that
are already sitting in dataset/raw with names it can pass around. This script is the seam between the two:
it decodes the video in order (seeks are unreliable, so it walks the stream), keeps only frames whose
difference from the previous kept frame passes a threshold -- a hand is dealt, the turn comes, a result
banner appears -- writes those as the .jpg names table_state expects, and then calls table_state in batches
so the output is one record per frame with board, hero and the PLO hand.

Usage:
    py -3 tools/state_run.py [video]                    # 60 s steps over the whole clip
    STEP_S=10 MAX_FRAMES=40 py -3 tools/state_run.py    # denser, capped
    py -3 tools/state_run.py --dry-run f00123s_003690.jpg   # skip the video, just read existing frames
"""
import json
import os
import subprocess
import sys

import av
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
BASE = os.path.dirname(HERE)
RAW = os.path.join(BASE, "dataset", "raw")
RUNS = os.path.join(BASE, "runs", "table_state")
DEFAULT_VIDEO = r"C:\Users\jacka\Videos\Radeon ReLive\unknown\unknown_2026.12.06-13.46.mp4"

STEP_S = float(os.environ.get("STEP_S", "60"))
MAX_FRAMES = int(os.environ.get("MAX_FRAMES", "0"))         # 0 = no cap
DIFF_THRESH = float(os.environ.get("DIFF_THRESH", "0.012"))
BATCH = int(os.environ.get("BATCH", "16"))                  # frames per table_state call


def crop_box(shape):
    """The app window in config/window.json is measured at the video's native size; scale it to this frame.

    dataset/raw frames are the portrait client window (744x1130), and table_state's --board/--hero fractions
    and config/slots.json are all calibrated in that frame. A raw 1280x720 desktop screenshot has no such
    band at all, so an uncropped video frame makes the band slice empty and table_state dies inside np.percentile.
    """
    h, w = shape
    with open(os.path.join(BASE, "config", "window.json"), encoding="utf-8") as fh:
        win = json.load(fh)
    sx, sy = w / float(win.get("native_w", 2560)), h / float(win.get("native_h", 1440))
    x0, y0 = int(win["x"] * sx), int(win["y"] * sy)
    x1, y1 = int((win["x"] + win["w"]) * sx), int((win["y"] + win["h"]) * sy)
    return x0, y0, x1, y1


def grab(path, step_s, cap):
    """Yield (t_seconds, PIL.Image) at >= step_s spacing, skipping frames that look unchanged."""
    c = av.open(path)
    s = c.streams.video[0]
    s.thread_type = "AUTO"
    last = None
    next_t = 0.0
    out = []
    for frame in c.decode(s):
        t = float(frame.pts * s.time_base)
        if t + 1e-6 < next_t:
            continue
        next_t = t + step_s
        img = frame.to_image()
        box = crop_box((img.height, img.width))
        img = img.crop(box)                    # the portrait client window, as dataset/raw stores it
        a = np.asarray(img.convert("L"), dtype=np.float32)
        if last is not None:
            diff = float(np.abs(a - last).mean()) / 255.0
            if diff < DIFF_THRESH:
                continue          # same board, same hero: nothing new to read
        last = a
        out.append((t, img))
        if cap and len(out) >= cap:
            break
    c.close()
    return out


def table_state(names, tag):
    """One table_state call over a batch of frame names; returns its JSON records."""
    jpath = os.path.join(RUNS, f"{tag}_{names[0][:6]}.json")
    cmd = [sys.executable, os.path.join(HERE, "table_state.py"), *names, "--json",
           os.path.relpath(jpath, BASE)]
    r = subprocess.run(cmd, cwd=HERE, capture_output=True, text=True)
    if not os.path.exists(jpath):
        print(f"  table_state failed: {r.stderr.strip()[:300]}")
        return []
    with open(jpath, encoding="utf-8") as fh:
        recs = json.load(fh)
    os.remove(jpath)
    return recs


def main():
    argv = [a for a in sys.argv[1:] if a != "--dry-run"]
    dry = "--dry-run" in sys.argv
    os.makedirs(RAW, exist_ok=True)
    os.makedirs(RUNS, exist_ok=True)

    names = []
    if dry:
        names = argv
    else:
        video = argv[0] if argv else DEFAULT_VIDEO
        print(f"scanning {video} every {STEP_S:g}s (diff >= {DIFF_THRESH:g})")
        stamps = grab(video, STEP_S, MAX_FRAMES)
        print(f"  {len(stamps)} frames changed enough to read")
        for t, img in stamps:
            fn = f"vid_t{int(t):05d}.jpg"
            img.save(os.path.join(RAW, fn), quality=90)
            names.append(fn)

    out_path = os.path.join(RUNS, "stream.jsonl")
    n_hand = 0
    with open(out_path, "w", encoding="utf-8") as fh:
        for i in range(0, len(names), BATCH):
            batch = names[i:i + BATCH]
            for rec in table_state(batch, "stream"):
                rec["hand"] = rec.get("hand") or rec.get("board_hand") or None
                fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
                if rec.get("hand"):
                    n_hand += 1
                print(f"{rec['frame']}: board={','.join(rec['board']) or '-'} "
                      f"hero={','.join(rec['hero']) or '-'} hand={rec.get('hand') or '-'} "
                      f"backs={rec['backs']} junk={rec['junk']}")
    print(f"-> {out_path}   ({len(names)} frames, {n_hand} with a readable hand)")


if __name__ == "__main__":
    main()
