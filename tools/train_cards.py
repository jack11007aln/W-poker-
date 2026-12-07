"""Stage 2: classify rank + suit + face-up/back from the corner patches label_cards.py labelled.

Dataset: dataset/cards/crops/p#####.jpg + dataset/cards/labels.jsonl (one label per
distinct-looking patch; harvest_cards.py already collapsed the duplicates).

Validation is grouped by card identity (rank+suit), so a card that appears in the
validation fold never appears in training — that measures generalisation to unseen
cards, not memorised pixels.

Run:  py -3 tools/train_cards.py [--epochs 40] [--arch tiny|resnet18] [--tag cards]
"""
import argparse
import datetime as dt
import json
import os
import random
import time

import torch
import torch.nn as nn
import torchvision
import cv2
import glyph  # same folder: scale-normalised rank/pip canvas
import rcnn  # same folder; provides FrozenNorm for BatchNorm-free training
import numpy as np
from PIL import Image
from torch.utils.data import DataLoader, Dataset

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CARDS = os.path.join(BASE, "dataset", "cards")
CROPS = os.path.join(CARDS, "crops")
LABELS = os.path.join(CARDS, "labels.jsonl")

RANKS = ["2", "3", "4", "5", "6", "7", "8", "9", "10", "j", "q", "k", "a"]
SUIT = ["spade", "heart", "diamond", "club"]
KIND = ["faceup", "back", "junk"]
RANK_IX = {r: i for i, r in enumerate(RANKS)}
SUIT_IX = {s: i for i, s in enumerate(SUIT)}
KIND_IX = {k: i for i, k in enumerate(KIND)}


def load_rows(min_labelled=1):
    man = json.load(open(os.path.join(CARDS, "manifest.json"), encoding="utf-8"))
    counts = {p["id"]: p["count"] for p in man["patches"]}
    rows = []
    for line in open(LABELS, encoding="utf-8"):
        line = line.strip()
        if not line:
            continue
        rec = json.loads(line)
        pid = rec["id"]
        p = os.path.join(CROPS, pid + ".jpg")
        if not os.path.isfile(p):
            continue
        if rec.get("junk"):
            kind = "junk"
        elif rec.get("back"):
            kind = "back"
        elif rec.get("rank") in RANK_IX and rec.get("suit") in SUIT_IX:
            kind = "faceup"
        else:
            continue  # 'unsure' or partial labels are left out of training
        rows.append({"id": pid, "path": p, "kind": kind,
                     "rank": rec.get("rank") if kind == "faceup" else None,
                     "suit": rec.get("suit") if kind == "faceup" else None,
                     "count": counts.get(pid, 1)})
    return rows


class PatchDS(Dataset):
    def __init__(self, rows, train=False, size=64, norm=True, cell=48, gap=8):
        self.rows = rows
        self.train = train
        self.size = size
        self.norm = norm
        self.cell = cell
        self.gap = gap
        self.tf = torchvision.transforms.Compose([
            torchvision.transforms.Resize((size, size)),
            torchvision.transforms.ToTensor(),
            torchvision.transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
        ])

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        r = self.rows[i]
        if self.norm:
            rgb, _ = glyph.canvas(cv2.imread(r["path"]), cell=self.cell, gap=self.gap)
            img = Image.fromarray(rgb)
        else:
            img = Image.open(r["path"]).convert("RGB")
        if self.train:
            import torchvision.transforms.functional as F
            ang = random.uniform(-8, 8)
            img = F.rotate(img, ang, fill=(255, 255, 255))
            if random.random() < 0.5:
                w, h = img.size
                dx, dy = int(random.uniform(-0.06, 0.06) * w), int(random.uniform(-0.06, 0.06) * h)
                img = img.crop((max(0, dx), max(0, dy), min(w, w + dx), min(h, h + dy)))
            img = F.adjust_brightness(img, random.uniform(0.85, 1.15))
            img = F.adjust_contrast(img, random.uniform(0.85, 1.15))
        x = self.tf(img)
        y = {"kind": KIND_IX[r["kind"]],
             "rank": RANK_IX[r["rank"]] if r["rank"] else -1,
             "suit": SUIT_IX[r["suit"]] if r["suit"] else -1}
        return x, y


def tiny_net():
    def blk(ci, co):
        return nn.Sequential(nn.Conv2d(ci, co, 3, padding=1), nn.ReLU(),
                             nn.Conv2d(co, co, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2))
    # 64x64 -> 32 -> 16 -> 8. Deliberately no global average pool: GAP keeps the big
    # saturated suit pip but washes out the thin rank glyph, which is what the rank head
    # needs. Flatten keeps the 8x8x128 map.
    return nn.Sequential(blk(3, 32), blk(32, 64), blk(64, 128), nn.Flatten())


def build(arch, size=64):
    if arch == "mobilenet":
        # torchvision mobilenet_v3_small weights are already in the local torch cache
        body = torchvision.models.mobilenet_v3_small(weights="DEFAULT").features
    elif arch == "resnet18":
        body = torchvision.models.resnet18(weights="DEFAULT")
        body.fc = nn.Identity()
    else:
        body = tiny_net()
    if arch != "tiny":
        rcnn.replace_bn(body)          # this ROCm/MIOpen build cannot JIT BatchNorm kernels
    if body(torch.zeros(1, 3, size, size)).dim() == 4:
        body = nn.Sequential(body, nn.AdaptiveAvgPool2d(1), nn.Flatten())
    feat = body(torch.zeros(1, 3, size, size)).shape[1]
    return body, nn.Linear(feat, 256), nn.Linear(256, len(RANKS)), nn.Linear(256, len(SUIT)), nn.Linear(256, len(KIND))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--lr", type=float, default=3e-3)
    ap.add_argument("--arch", choices=["tiny", "mobilenet", "resnet18"], default="tiny")
    ap.add_argument("--size", type=int, default=64)
    ap.add_argument("--raw", action="store_true",
                    help="classify the raw corner patch instead of the scale-normalised glyph canvas")
    ap.add_argument("--split", choices=["identity", "random"], default="identity",
                    help="identity: no card face appears in both folds (hardest, unseen faces). "
                         "random: any split (matches deployment, where the same faces recur).")
    ap.add_argument("--tag", default="cards")
    args = ap.parse_args()

    if not os.path.isfile(LABELS):
        raise SystemExit(f"no {LABELS} — label patches with tools/label_cards.py first")
    rows = load_rows()
    faceup = [r for r in rows if r["kind"] == "faceup"]
    print(f"labelled patches={len(rows)} faceup={len(faceup)} "
          f"back={sum(1 for r in rows if r['kind']=='back')} junk={sum(1 for r in rows if r['kind']=='junk')}")
    if len(faceup) < 20:
        raise SystemExit("too few face-up labelled patches — keep labelling")

    groups = sorted({(r["rank"], r["suit"]) for r in faceup})
    random.seed(0)
    if args.split == "identity":
        random.shuffle(groups)
        val_ids = set(groups[:max(1, len(groups) // 5)])
        val = [r for r in rows if (r["rank"], r["suit"]) in val_ids]
        train = [r for r in rows if (r["rank"], r["suit"]) not in val_ids]
        how = f"identity split: {len(groups)} faces, {len(val_ids)} unseen faces held out"
    else:
        pool = rows[:]
        random.shuffle(pool)
        cut = max(1, len(pool) // 5)
        val, train = pool[:cut], pool[cut:]
        how = "random split: the same card face can recur at the table, so this is the deployment metric"
    print(f"train={len(train)} val={len(val)} ({how})")

    device = "cuda" if torch.cuda.is_available() else "cpu"
    vs = PatchDS(val, train=False, size=args.size, norm=not args.raw)
    ts = PatchDS(train, train=True, size=args.size, norm=not args.raw)
    dl = DataLoader(ts, batch_size=args.batch, shuffle=True, num_workers=0, drop_last=False)
    vl = DataLoader(vs, batch_size=16, shuffle=False, num_workers=0)

    body, proj, h_rank, h_suit, h_kind = build(args.arch, args.size)
    model = nn.ModuleDict({"body": body, "proj": proj, "rank": h_rank, "suit": h_suit, "kind": h_kind}).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)
    ce = nn.CrossEntropyLoss()

    run = os.path.join(BASE, "runs", args.tag)
    os.makedirs(run, exist_ok=True)
    best = -1.0
    for ep in range(args.epochs):
        model.train()
        tot, nb = 0.0, 0
        for x, y in dl:
            x = x.to(device)
            k = y["kind"].to(device)
            rk, st = y["rank"].to(device), y["suit"].to(device)
            f = model["proj"](model["body"](x))
            lk = ce(model["kind"](f), k)
            m = rk >= 0
            lr_ = ce(model["rank"](f[m]), rk[m]) if bool(m.any()) else torch.tensor(0.0, device=device)
            ls = ce(model["suit"](f[m]), st[m]) if bool(m.any()) else torch.tensor(0.0, device=device)
            loss = lk + lr_ + ls
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            tot += float(loss.detach())
            nb += 1
        sched.step()
        m = evaluate(model, vl, device)
        print(f"ep{ep+1:02d} loss={tot/max(1,nb):.3f} kind={m['kind']:.2f} rank={m['rank']:.2f} "
              f"suit={m['suit']:.2f} card_exact={m['card']:.2f}", flush=True)
        score = m["rank"] + m["suit"] + m["kind"]
        if score >= best:
            best = score
            torch.save({"model": model.state_dict(), "arch": args.arch, "size": args.size,
                        "norm": not args.raw, "cell": 48, "gap": 8,
                        "ranks": RANKS, "suits": SUIT, "kinds": KIND, "epoch": ep + 1,
                        "saved": dt.datetime.now().isoformat(timespec="seconds")},
                       os.path.join(run, "best.pt"))
    print(f"best (kind+rank+suit acc)={best:.3f} -> {run}\\best.pt")


@torch.no_grad()
def evaluate(model, vl, device):
    model.eval()
    ok = {"kind": 0, "rank": 0, "suit": 0, "card": 0}
    n = {"kind": 0, "rank": 0, "suit": 0, "card": 0}
    for x, y in vl:
        x = x.to(device)
        f = model["proj"](model["body"](x))
        pk = model["kind"](f).argmax(1)
        pr = model["rank"](f).argmax(1)
        ps = model["suit"](f).argmax(1)
        k, rk, st = y["kind"].to(device), y["rank"].to(device), y["suit"].to(device)
        n["kind"] += len(k)
        ok["kind"] += int((pk == k).sum())
        m = rk >= 0
        n["rank"] += int(m.sum())
        n["suit"] += int(m.sum())
        n["card"] += int(m.sum())
        ok["rank"] += int((pr[m] == rk[m]).sum())
        ok["suit"] += int((ps[m] == st[m]).sum())
        ok["card"] += int(((pr[m] == rk[m]) & (ps[m] == st[m])).sum())
    return {k: ok[k] / max(1, n[k]) for k in ok}


if __name__ == "__main__":
    main()
