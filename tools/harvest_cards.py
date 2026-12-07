"""Stage-2 prep: harvest per-card corner patches and deduplicate them.

Stage 1 (runs/frcnn_r50_v2) gives card_any boxes, but a fan of overlapping cards comes
back as one wide box. We split each box into card slots (card_w = h / 1.6) and crop the
top-left index pip of every slot, which is where rank+suit are readable even when the
card is partly hidden behind its neighbour. Frames repeat the same board for many
seconds, so the same physical card is detected hundreds of times: we dHash each patch
and keep one representative per distinct-looking patch, with an instance count, so
hand-labelling cost is bounded by distinct card faces, not detections.

Outputs dataset/cards/crops/p#####.jpg (corner patch, the labelling unit),
dataset/cards/full/p#####.jpg (the whole card slot, for face-up/back checks),
dataset/cards/manifest.json and index.csv.

Run:  py -3 tools/harvest_cards.py [--thresh 0.5] [--min-px 14] [--draw] [--reset]
      [--write-labels] also dump model card_any boxes as pseudo labels (--overwrite-labels
      backs up dataset/labels first)
"""
import argparse
import datetime as dt
import json
import os
import shutil
import sys
import time

import cv2
import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import rcnn  # noqa: E402

BASE = rcnn.BASE
RAW = os.path.join(BASE, "dataset", "raw")
OUT = os.path.join(BASE, "dataset", "cards")
LAB = os.path.join(BASE, "dataset", "labels")

ap = argparse.ArgumentParser()
ap.add_argument("--weights", default=os.path.join(BASE, "runs", "frcnn_r50_v2", "best.pt"))
ap.add_argument("--thresh", type=float, default=0.5)
ap.add_argument("--pad", type=float, default=0.06, help="grow each box by this fraction before cropping")
ap.add_argument("--min-px", type=int, default=14, help="drop card slots narrower than this (opponent card fans)")
ap.add_argument("--ham", type=int, default=6, help="dHash Hamming distance that counts as the same card")
ap.add_argument("--n", type=int, default=0, help="limit frames (0 = all)")
ap.add_argument("--reset", action="store_true", help="clear dataset/cards before writing")
ap.add_argument("--draw", action="store_true", help="write overlaid frames to dataset/cards_preview")
ap.add_argument("--write-labels", action="store_true", help="dump model card_any boxes as pseudo labels")
ap.add_argument("--overwrite-labels", action="store_true", help="replace dataset/labels (backs it up first)")
ap.add_argument("--mem-floor", type=float, default=3.0)
args = ap.parse_args()

if not os.path.isfile(args.weights):
    sys.exit(f"no weights at {args.weights}")

model, device = rcnn.load(args.weights)
print(f"weights={os.path.relpath(args.weights, BASE)} device={device}")

CROPS = os.path.join(OUT, "crops")
FULL = os.path.join(OUT, "full")
if args.reset:
    for d in (CROPS, FULL):
        if os.path.isdir(d):
            shutil.rmtree(d)
            print(f"cleared {d}")
os.makedirs(CROPS, exist_ok=True)
os.makedirs(FULL, exist_ok=True)
PREV = os.path.join(BASE, "dataset", "cards_preview")
if args.draw:
    os.makedirs(PREV, exist_ok=True)
if args.write_labels and args.overwrite_labels:
    bak = os.path.join(BASE, "dataset", "labels_backup_" + dt.datetime.now().strftime("%Y%m%d_%H%M%S"))
    if os.path.isdir(LAB):
        shutil.move(LAB, bak)
        print(f"backed up labels -> {bak}")
    os.makedirs(LAB, exist_ok=True)


def free_ram_gb():
    try:
        import ctypes

        class _MSX(ctypes.Structure):
            _fields_ = [("dwLength", ctypes.c_uint32), ("dwMemoryLoad", ctypes.c_uint32),
                        ("ullTotalPhys", ctypes.c_uint64), ("ullAvailPhys", ctypes.c_uint64),
                        ("ullTotalPageFile", ctypes.c_uint64), ("ullAvailPageFile", ctypes.c_uint64),
                        ("ullTotalVirtual", ctypes.c_uint64), ("ullAvailVirtual", ctypes.c_uint64),
                        ("ullAvailExtendedVirtual", ctypes.c_uint64)]

        m = _MSX()
        m.dwLength = ctypes.sizeof(m)
        if not ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(m)):
            return -1.0
        return m.ullAvailPhys / 2**30
    except Exception:  # noqa: BLE001
        return -1.0


def dhash(img_bgr, size=8):
    g = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    g = cv2.resize(g, (size + 1, size), interpolation=cv2.INTER_AREA)
    bits = 0
    for row in g:
        for i in range(size):
            bits = (bits << 1) | int(row[i] < row[i + 1])
    return bits


def ham(a, b):
    return bin(a ^ b).count("1")


names = sorted(f for f in os.listdir(RAW) if f.endswith(".jpg"))
if args.n:
    names = names[:: max(1, len(names) // args.n)][: args.n]

reps = []          # [{"hash", "id", "count", "srcs", ...}]
cards = []         # every kept card slot, with its patch rep
n_boxes = 0
skipped_tiny = 0
skipped_cls = 0
t0 = time.time()
for fi, nm in enumerate(names):
    free = free_ram_gb()
    if 0 <= free < args.mem_floor:
        sys.exit(f"ABORT frame {fi}: free RAM {free:.1f}GB below floor {args.mem_floor}GB")
    p = os.path.join(RAW, nm)
    bgr = cv2.imread(p)
    H, W = bgr.shape[:2]
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    x = torch.from_numpy(np.asarray(rgb, dtype=np.float32) / 255.0).permute(2, 0, 1).contiguous().to(device)
    with torch.no_grad():
        out = model([x])[0]
    det_lines = []
    for box, sc, lb in zip(out["boxes"].cpu(), out["scores"].cpu(), out["labels"].cpu()):
        sc = float(sc)
        if sc < args.thresh:
            continue
        if int(lb) - 1 != rcnn.CARD_ANY:
            skipped_cls += 1
            continue
        x0, y0, x1, y1 = [float(v) for v in box.tolist()]
        bw, bh = x1 - x0, y1 - y0
        n_boxes += 1
        det_lines.append(f"{rcnn.CARD_ANY} {(x0+bw/2)/W:.6f} {(y0+bh/2)/H:.6f} {bw/W:.6f} {bh/H:.6f}")
        px, py = bw * args.pad, bh * args.pad
        cx0, cy0 = max(0, int(x0 - px)), max(0, int(y0 - py))
        cx1, cy1 = min(W, int(x1 + px)), min(H, int(y1 + py))
        # A box wider than one card is a fan/overlap of cards: split it into card slots
        # using the client's card aspect (card_w = h / 1.6), same convention as auto_label.py.
        card_w = bh / 1.6
        # a fan of n cards is card_w wide plus (n-1) partial overlaps of ~0.65 * card_w
        if bw < 1.35 * card_w:
            k = 1
        else:
            k = max(1, min(6, 1 + int(round((bw - card_w) / (0.65 * card_w)))))
        step = card_w if k == 1 else (bw - card_w) / (k - 1)
        for si in range(k):
            sx0 = x0 + si * step
            fx0, fx1 = max(0, int(sx0 - px)), min(W, int(sx0 + card_w + px))
            if fx1 - fx0 < args.min_px:
                skipped_tiny += 1
                continue
            # the rank+suit index pip lives in the top-left corner of a face-up card
            qx0 = int(min(W - 2, sx0 + 0.05 * card_w))
            qy0 = int(min(H - 2, y0 + 0.05 * bh))
            qx1 = int(max(qx0 + 2, min(W, sx0 + 0.45 * card_w)))
            qy1 = int(max(qy0 + 2, min(H, y0 + 0.45 * bh)))
            patch = bgr[qy0:qy1, qx0:qx1]
            h = dhash(patch)
            ch, cw = patch.shape[:2]
            rep = None
            # only compare against reps of similar size: cards at the same scale look alike
            for r in reps:
                if abs(r["h"] - ch) > 0.25 * ch or abs(r["w"] - cw) > 0.25 * cw:
                    continue
                if ham(r["hash"], h) <= args.ham:
                    rep = r
                    break
            if rep is None:
                rep = {"hash": h, "id": f"p{len(reps):05d}", "count": 0, "srcs": [],
                       "w": cw, "h": ch, "k": k}
                reps.append(rep)
                cv2.imwrite(os.path.join(CROPS, rep["id"] + ".jpg"), patch, [cv2.IMWRITE_JPEG_QUALITY, 96])
                full = bgr[cy0:cy1, fx0:fx1]
                cv2.imwrite(os.path.join(FULL, rep["id"] + ".jpg"), full, [cv2.IMWRITE_JPEG_QUALITY, 96])
            rep["count"] += 1
            if len(rep["srcs"]) < 4:
                rep["srcs"].append(f"{nm}#{si}")
            cards.append({"src": nm, "slot": si, "of": k, "rep": rep["id"], "conf": round(sc, 3),
                          "card": [int(v) for v in (fx0, cy0, fx1, cy1)],
                          "corner": [qx0, qy0, qx1, qy1],
                          "cx": round((sx0 + card_w / 2) / W, 4), "cy": round((y0 + bh / 2) / H, 4)})
    if args.write_labels:
        with open(os.path.join(LAB, os.path.splitext(nm)[0] + ".txt"), "w", encoding="utf-8") as fh:
            fh.write("\n".join(det_lines) + ("\n" if det_lines else ""))
    if args.draw:
        ann = bgr.copy()
        for box, sc, lb in zip(out["boxes"].cpu(), out["scores"].cpu(), out["labels"].cpu()):
            if float(sc) < args.thresh:
                continue
            bx0, by0, bx1, by1 = map(int, box.tolist())
            cv2.rectangle(ann, (bx0, by0), (bx1, by1), (0, 255, 0), 2)
            cv2.putText(ann, f"{rcnn.CLASSES[int(lb)-1]} {float(sc):.2f}", (bx0, max(12, by0 - 5)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 255, 0), 1, cv2.LINE_AA)
        cv2.imwrite(os.path.join(PREV, nm), ann, [cv2.IMWRITE_JPEG_QUALITY, 86])
    if fi % 100 == 0:
        if device == "cuda":
            torch.cuda.empty_cache()
        print(f"  {fi}/{len(names)} unique={len(reps)} slots={len(cards)} "
              f"free_ram={free_ram_gb():.1f}GB {time.time()-t0:.0f}s", flush=True)

reps.sort(key=lambda r: -r["count"])
for i, r in enumerate(reps):
    r["freq_rank"] = i
    r["hash"] = f"{r['hash']:016x}"

meta = {"generated": dt.datetime.now().isoformat(timespec="seconds"),
        "weights": os.path.relpath(args.weights, BASE), "thresh": args.thresh, "pad": args.pad,
        "min_px": args.min_px, "ham": args.ham, "frames": len(names),
        "boxes": n_boxes, "slots": len(cards),
        "skipped_slots": skipped_tiny, "skipped_other_class": skipped_cls,
        "unique": len(reps), "patches": reps}
with open(os.path.join(OUT, "manifest.json"), "w", encoding="utf-8") as fh:
    json.dump(meta, fh, indent=1)
with open(os.path.join(OUT, "index.csv"), "w", encoding="utf-8") as fh:
    fh.write("id,count,w,h,srcs\n")
    for r in reps:
        fh.write(f"{r['id']},{r['count']},{r['w']},{r['h']},{';'.join(r['srcs'])}\n")

print(f"frames={len(names)} boxes={meta['boxes']} slots={len(cards)} "
      f"tiny={skipped_tiny} unique={len(reps)} -> {OUT}")
