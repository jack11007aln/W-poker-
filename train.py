"""Train the poker table-state detector (torchvision Faster R-CNN fine-tune).

Dataset: dataset/raw/*.jpg with dataset/labels/*.txt in YOLO format
(cls cx cy w h, normalised). Classes come from config/classes.json.

Examples:
  py -3 train.py --epochs 40 --batch 8
  py -3 train.py --smoke            # 3 epochs, few images, just proves the loop runs on the GPU
"""
import argparse
import json
import os
import random
import sys
import time

import torch
import torch.nn as nn
import torchvision
import numpy as np
from torch.utils.data import DataLoader, Dataset
from torchvision.models.detection.transform import GeneralizedRCNNTransform
from torchvision.transforms import ColorJitter
from torchvision.transforms import functional as T
from PIL import Image

BASE = os.path.dirname(os.path.abspath(__file__))
RAW = os.path.join(BASE, "dataset", "raw")
LABELS = os.path.join(BASE, "dataset", "labels")
OUT = os.path.join(BASE, "runs")

CLASSES = json.load(open(os.path.join(BASE, "config", "classes.json"), encoding="utf-8"))["classes"]


class PokerDataset(Dataset):
    def __init__(self, names, train=False, short_side=800, max_side=1152):
        self.names = names
        self.train = train
        self.jitter = ColorJitter(brightness=0.2, contrast=0.2, saturation=0.15)
        self.tf = GeneralizedRCNNTransform(short_side, max_side, [0.485, 0.456, 0.406], [0.229, 0.224, 0.225])

    def __len__(self):
        return len(self.names)

    def __getitem__(self, i):
        name = self.names[i]
        img = Image.open(os.path.join(RAW, name)).convert("RGB")
        W, H = img.size
        boxes, labels = [], []
        lp = os.path.join(LABELS, os.path.splitext(name)[0] + ".txt")
        if os.path.isfile(lp):
            for line in open(lp, encoding="utf-8"):
                p = line.split()
                if len(p) < 5:
                    continue
                c = int(float(p[0]))
                vals = tuple(map(float, p[1:5]))
                cx, cy, w, h = vals
                x0, y0, x1, y1 = (cx - w / 2) * W, (cy - h / 2) * H, (cx + w / 2) * W, (cy + h / 2) * H
                if x1 - x0 < 2 or y1 - y0 < 2:
                    continue
                boxes.append([x0, y0, x1, y1])
                labels.append(c + 1)  # 0 is reserved for background
        tgt = {
            "boxes": torch.tensor(boxes, dtype=torch.float32).reshape(-1, 4),
            "labels": torch.tensor(labels, dtype=torch.int64),
            "image_id": torch.tensor([i]),
        }
        tgt["area"] = ((tgt["boxes"][:, 2] - tgt["boxes"][:, 0]) *
                       (tgt["boxes"][:, 3] - tgt["boxes"][:, 1])) if boxes else torch.zeros(0)
        if self.train and random.random() < 0.5:
            img = T.hflip(img)
            b = tgt["boxes"].clone()
            b[:, [0, 2]] = W - b[:, [2, 0]]
            tgt["boxes"] = b
        if self.train:
            if random.random() < 0.5:
                img = self.jitter(img)
        arr = np.asarray(img, dtype=np.float32) / 255.0
        tensor = torch.from_numpy(arr).permute(2, 0, 1).contiguous()
        return tensor, tgt


def collate(batch):
    return [b[0] for b in batch], [b[1] for b in batch]


class FrozenNorm(nn.Module):
    """BatchNorm replaced by pure elementwise ops.

    This ROCm/MIOpen build cannot JIT-compile batch-norm kernels (no MSVC headers on
    the machine), so BN is frozen to its running stats — mathematically identical to
    eval-mode BN, with trainable scale/shift.
    """

    def __init__(self, bn):
        super().__init__()
        self.weight = nn.Parameter(bn.weight.detach().clone())
        self.bias = nn.Parameter(bn.bias.detach().clone())
        self.register_buffer("mean", bn.running_mean.detach().clone())
        self.register_buffer("std", torch.sqrt(bn.running_var.detach() + bn.eps))

    def forward(self, x):
        return ((x - self.mean.view(1, -1, 1, 1)) / self.std.view(1, -1, 1, 1)
                * self.weight.view(1, -1, 1, 1) + self.bias.view(1, -1, 1, 1))


def replace_bn(model):
    def walk(mod):
        for name, child in mod.named_children():
            if isinstance(child, (nn.BatchNorm2d, nn.SyncBatchNorm)):
                setattr(mod, name, FrozenNorm(child))
            else:
                walk(child)
    walk(model)
    n = sum(1 for m in model.modules() if isinstance(m, FrozenNorm))
    return n


def build_model(nc, weights=True, arch="rcnn"):
    if arch == "retinanet":
        model = torchvision.models.detection.retinanet_resnet50_fpn(weights="DEFAULT" if weights else None,
                                                                   num_classes=nc + 1)
    else:
        model = torchvision.models.detection.fasterrcnn_resnet50_fpn_v2(weights="DEFAULT" if weights else None,
                                                                        box_detections_per_img=300)
        # COCO head has 91 classes; swap in our own head (background + our classes).
        from torchvision.models.detection.faster_rcnn import FastRCNNPredictor
        in_features = model.roi_heads.box_predictor.cls_score.in_features
        model.roi_heads.box_predictor = FastRCNNPredictor(in_features, nc + 1)
    return model


def free_ram_gb():
    """Free physical RAM in GB (Windows GlobalMemoryStatusEx); -1 if unavailable."""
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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--batch", type=int, default=2)
    ap.add_argument("--lr", type=float, default=0.01)
    ap.add_argument("--workers", type=int, default=0, help="0 keeps dataloading in-process (no worker RAM)")
    ap.add_argument("--short", type=int, default=640, help="short side images are resized to")
    ap.add_argument("--max-side", type=int, default=896)
    ap.add_argument("--gpu-frac", type=float, default=0.75, help="VRAM cap so the GPU cannot spill into system RAM")
    ap.add_argument("--mem-floor", type=float, default=4.0, help="stop the run if free system RAM drops below this GB")
    ap.add_argument("--tag", default="frcnn_r50")
    ap.add_argument("--arch", choices=["rcnn", "retinanet"], default="rcnn")
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cuda":
        try:
            torch.cuda.set_per_process_memory_fraction(args.gpu_frac)
        except Exception as e:  # noqa: BLE001
            print(f"VRAM cap not applied: {e}")
    print(f"device={device} {torch.cuda.get_device_name(0) if device=='cuda' else ''} free_ram={free_ram_gb():.1f}GB")
    labeled = sorted(f for f in os.listdir(RAW)
                     if os.path.isfile(os.path.join(LABELS, os.path.splitext(f)[0] + ".txt")))
    if not labeled:
        sys.exit("no labelled frames in dataset/labels — annotate with tools/annotate.py first")
    random.seed(0)
    random.shuffle(labeled)
    n_val = max(1, len(labeled) // 5)
    val, train = labeled[:n_val], labeled[n_val:]
    if args.smoke:
        train, val, args.epochs = train[:16], val[:4], 3
    print(f"train={len(train)} val={len(val)} classes={len(CLASSES)}")

    ts = PokerDataset(train, train=True, short_side=args.short, max_side=args.max_side)
    vs = PokerDataset(val, train=False, short_side=args.short, max_side=args.max_side)
    dl = DataLoader(ts, batch_size=args.batch, shuffle=True, num_workers=args.workers, collate_fn=collate,
                    pin_memory=False, drop_last=True, persistent_workers=False)
    vl = DataLoader(vs, batch_size=1, shuffle=False, num_workers=0, collate_fn=collate, pin_memory=False)

    model = build_model(len(CLASSES), weights=not args.smoke, arch=args.arch)
    print(f"batchnorm->FrozenNorm: {replace_bn(model)} layers (MIOpen BN kernels unavailable on this GPU build)")
    model.to(device)

    pg = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.SGD(pg, lr=args.lr, momentum=0.9, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.MultiStepLR(opt, milestones=[max(1, args.epochs * 2 // 3)], gamma=0.1)
    scaler = torch.amp.GradScaler("cuda", enabled=device == "cuda")

    os.makedirs(OUT, exist_ok=True)
    run = os.path.join(OUT, args.tag)
    os.makedirs(run, exist_ok=True)
    best = -1.0
    for ep in range(args.epochs):
        model.train()
        t0, tot, nb = time.time(), 0.0, 0
        for it, (imgs, tgts) in enumerate(dl):
            free = free_ram_gb()
            if 0 <= free < args.mem_floor:
                print(f"ABORT ep{ep+1} iter{it}: free RAM {free:.1f}GB below floor {args.mem_floor}GB", flush=True)
                sys.exit(3)
            imgs = [i.to(device) for i in imgs]
            tgts = [{k: v.to(device) for k, v in t.items()} for t in tgts]
            with torch.autocast("cuda", enabled=device == "cuda"):
                loss = model(imgs, tgts)
            losses = sum(loss.values())
            opt.zero_grad(set_to_none=True)
            scaler.scale(losses).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(pg, 5.0)
            scaler.step(opt)
            scaler.update()
            tot += float(losses.detach())
            nb += 1
            if it % 50 == 0:
                print(f"  ep{ep+1:02d} iter{it}/{len(dl)} loss={float(losses.detach()):.3f} "
                      f"free_ram={free_ram_gb():.1f}GB", flush=True)
        sched.step()
        if device == "cuda":
            torch.cuda.empty_cache()
        vm = evaluate(model, vl, device)
        dt = time.time() - t0
        print(f"ep{ep+1:02d} loss={tot/max(1,nb):.4f} (cls={vm['cls']:.3f} box={vm['box']:.3f}) "
              f"map50={vm['map50']:.3f} {dt:.0f}s free_ram={free_ram_gb():.1f}GB", flush=True)
        if vm["map50"] >= best:
            best = vm["map50"]
            torch.save({"model": model.state_dict(), "classes": CLASSES, "arch": args.arch, "epoch": ep + 1},
                       os.path.join(run, "best.pt"))
    print(f"best map50={best:.3f} -> {run}\best.pt")


@torch.no_grad()
def evaluate(model, vl, device):
    tot = {"cls": 0.0, "box": 0.0, "map50": 0.0}
    n = 0
    for imgs, tgts in vl:
        imgs = [i.to(device) for i in imgs]
        tgts = [{k: v.to(device) for k, v in t.items()} for t in tgts]
        model.train()  # loss path (FrozenNorm ignores train/eval, so stats stay frozen)
        loss = model(imgs, tgts)
        model.eval()
        tot["cls"] += float(loss.get("loss_classifier", torch.tensor(0.0)))
        tot["box"] += float(loss.get("loss_box_reg", torch.tensor(0.0)))
        out = model(imgs)
        for o, t in zip(out, tgts):
            tot["map50"] += approx_map50(o, t)
        n += 1
    return {k: v / max(1, n) for k, v in tot.items()}


def approx_map50(o, t, tf=None):
    gt = t["boxes"]
    if len(gt) == 0:
        return 0.0
    sc = o["scores"]
    bx = o["boxes"]
    keep = sc > 0.3
    bx, sc, lb = bx[keep], sc[keep], o["labels"][keep]
    order = torch.argsort(sc, descending=True)
    bx, lb = bx[order], lb[order]
    used = torch.zeros(len(gt), dtype=torch.bool)
    tp = 0
    for b, c in zip(bx[:300], lb):
        ious = iou(b.unsqueeze(0), gt)[0]
        if len(ious) == 0:
            continue
        j = int(torch.argmax(ious))
        if ious[j] > 0.5 and not used[j] and int(t["labels"][j]) == int(c):
            used[j] = True
            tp += 1
    return tp / len(gt)


def iou(a, b):
    xa1, ya1, xa2, ya2 = a[:, 0], a[:, 1], a[:, 2], a[:, 3]
    xb1, yb1, xb2, yb2 = b[:, 0], b[:, 1], b[:, 2], b[:, 3]
    xx1 = torch.maximum(xa1.unsqueeze(1), xb1.unsqueeze(0))
    yy1 = torch.maximum(ya1.unsqueeze(1), yb1.unsqueeze(0))
    xx2 = torch.minimum(xa2.unsqueeze(1), xb2.unsqueeze(0))
    yy2 = torch.minimum(ya2.unsqueeze(1), yb2.unsqueeze(0))
    inter = (xx2 - xx1).clamp(min=0) * (yy2 - yy1).clamp(min=0)
    ua = (xa2 - xa1) * (ya2 - ya1)
    ub = (xb2 - xb1) * (yb2 - yb1)
    return inter / (ua.unsqueeze(1) + ub.unsqueeze(0) - inter).clamp(min=1e-6)


if __name__ == "__main__":
    main()