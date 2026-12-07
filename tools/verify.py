"""Run the trained detector on frames and save annotated previews.

Usage: py -3 tools/verify.py --weights runs/frcnn_r50/best.pt [--n 12] [--thresh 0.5]
"""
import argparse
import json
import os

import cv2
import torch
import torchvision
from PIL import Image

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RAW = os.path.join(BASE, "dataset", "raw")
CLASSES = json.load(open(os.path.join(BASE, "config", "classes.json"), encoding="utf-8"))["classes"]

ap = argparse.ArgumentParser()
ap.add_argument("--weights", default=os.path.join(BASE, "runs", "frcnn_r50", "best.pt"))
ap.add_argument("--n", type=int, default=12)
ap.add_argument("--thresh", type=float, default=0.5)
ap.add_argument("--out", default=os.path.join(BASE, "runs", "verify"))
args = ap.parse_args()

ckpt = torch.load(args.weights, map_location="cpu", weights_only=False)
arch = ckpt.get("arch", "rcnn")
if arch == "retinanet":
    model = torchvision.models.detection.retinanet_resnet50_fpn(weights=None, num_classes=len(CLASSES) + 1)
else:
    model = torchvision.models.detection.fasterrcnn_resnet50_fpn_v2(weights=None)
from torchvision.models.detection.faster_rcnn import FastRCNNPredictor
model.roi_heads.box_predictor = FastRCNNPredictor(model.roi_heads.box_predictor.cls_score.in_features,
                                                  len(CLASSES) + 1)


class FrozenNorm(torch.nn.Module):
    def __init__(self, bn):
        super().__init__()
        self.weight = torch.nn.Parameter(bn.weight.detach().clone())
        self.bias = torch.nn.Parameter(bn.bias.detach().clone())
        self.register_buffer("mean", bn.running_mean.detach().clone())
        self.register_buffer("std", torch.sqrt(bn.running_var.detach() + bn.eps))

    def forward(self, x):
        return ((x - self.mean.view(1, -1, 1, 1)) / self.std.view(1, -1, 1, 1)
                * self.weight.view(1, -1, 1, 1) + self.bias.view(1, -1, 1, 1))


def replace_bn(mod):
    for name, child in list(mod.named_children()):
        if isinstance(child, (torch.nn.BatchNorm2d, torch.nn.SyncBatchNorm)):
            setattr(mod, name, FrozenNorm(child))
        else:
            replace_bn(child)


replace_bn(model)
model.load_state_dict(ckpt["model"])
model.eval()
device = "cuda" if torch.cuda.is_available() else "cpu"
model.to(device)

allnames = sorted(f for f in os.listdir(RAW) if f.endswith(".jpg"))
names = allnames[:: max(1, len(allnames) // args.n)][: args.n]
os.makedirs(args.out, exist_ok=True)
for nm in names:
    img = Image.open(os.path.join(RAW, nm)).convert("RGB")
    import numpy as np
    arr = np.asarray(img, dtype=np.float32) / 255.0
    x = torch.from_numpy(arr).permute(2, 0, 1).contiguous().to(device)
    with torch.no_grad():
        out = model([x])[0]
    ann = cv2.cvtColor(np.asarray(img), cv2.COLOR_RGB2BGR)
    H, W = ann.shape[:2]
    kept = 0
    for box, sc, lb in zip(out["boxes"].cpu(), out["scores"].cpu(), out["labels"].cpu()):
        if float(sc) < args.thresh:
            continue
        x0, y0, x1, y1 = map(int, box.tolist())
        cv2.rectangle(ann, (x0, y0), (x1, y1), (0, 255, 0), 2)
        cv2.putText(ann, f"{CLASSES[int(lb)-1]} {sc:.2f}", (x0, max(12, y0 - 5)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 255, 0), 1, cv2.LINE_AA)
        kept += 1
    cv2.imwrite(os.path.join(args.out, nm), ann, [cv2.IMWRITE_JPEG_QUALITY, 88])
    print(f"{nm}: {kept} detections")
print("->", args.out)
