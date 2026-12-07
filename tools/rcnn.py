"""Shared loader for the poker table detector (stage 1: card_any boxes).

FrozenNorm replaces BatchNorm because this ROCm/MIOpen build cannot JIT batch-norm
kernels; it is mathematically identical to eval-mode BN. Mirrors train.py.
"""
import json
import os

import torch
import torch.nn as nn
import torchvision
from torchvision.models.detection.faster_rcnn import FastRCNNPredictor

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CLASSES = json.load(open(os.path.join(BASE, "config", "classes.json"), encoding="utf-8"))["classes"]
CARD_ANY = CLASSES.index("card_any")


class FrozenNorm(nn.Module):
    def __init__(self, bn):
        super().__init__()
        self.weight = nn.Parameter(bn.weight.detach().clone())
        self.bias = nn.Parameter(bn.bias.detach().clone())
        self.register_buffer("mean", bn.running_mean.detach().clone())
        self.register_buffer("std", torch.sqrt(bn.running_var.detach() + bn.eps))

    def forward(self, x):
        return ((x - self.mean.view(1, -1, 1, 1)) / self.std.view(1, -1, 1, 1)
                * self.weight.view(1, -1, 1, 1) + self.bias.view(1, -1, 1, 1))


def replace_bn(mod):
    for name, child in list(mod.named_children()):
        if isinstance(child, (nn.BatchNorm2d, nn.SyncBatchNorm)):
            setattr(mod, name, FrozenNorm(child))
        else:
            replace_bn(child)


def split_slots(x0, y0, x1, y1, max_cards=6):
    """Split a card_any box into per-card slots.

    A fan of n overlapping cards is card_w wide plus (n-1) partial overlaps of about
    0.65 * card_w, where the client's card aspect is card_w = h / 1.6. Returns
    [(slot_x0, slot_w), ...] left to right.
    """
    bw, bh = x1 - x0, y1 - y0
    card_w = bh / 1.6
    if bw < 1.35 * card_w:
        k = 1
    else:
        k = max(1, min(max_cards, 1 + int(round((bw - card_w) / (0.65 * card_w)))))
    step = card_w if k == 1 else (bw - card_w) / (k - 1)
    return [(x0 + i * step, card_w) for i in range(k)]


def corner_of(sx0, card_w, y0, y1):
    """Index-pip window of a face-up card slot (top-left corner)."""
    bh = y1 - y0
    return (sx0 + 0.05 * card_w, y0 + 0.05 * bh, sx0 + 0.45 * card_w, y0 + 0.45 * bh)


def load(weights=os.path.join(BASE, "runs", "frcnn_r50_v2", "best.pt"), device=None):
    """Build the checkpoint's architecture, load weights, return (model, ckpt)."""
    ckpt = torch.load(weights, map_location="cpu", weights_only=False)
    arch = ckpt.get("arch", "rcnn")
    if arch == "retinanet":
        model = torchvision.models.detection.retinanet_resnet50_fpn(weights=None, num_classes=len(CLASSES) + 1)
    else:
        model = torchvision.models.detection.fasterrcnn_resnet50_fpn_v2(weights=None)
        model.roi_heads.box_predictor = FastRCNNPredictor(
            model.roi_heads.box_predictor.cls_score.in_features, len(CLASSES) + 1)
    replace_bn(model)
    model.load_state_dict(ckpt["model"])
    model.eval()
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    return model, device
