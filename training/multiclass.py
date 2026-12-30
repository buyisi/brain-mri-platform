"""2D BraTS GLI。冻结全肿瘤基线，用四序列和基线概率共同学习边界修正与互斥分区。"""

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from .model import UNet2D

THRESHOLD = 0.50


class BraTSNet(nn.Module):
    def __init__(self, base=16):
        super().__init__()
        self.binary = UNet2D(4, base)
        self.binary.requires_grad_(False).eval()
        self.regions = UNet2D(5, base)
        self.regions.head = nn.Identity()
        self.output = nn.Sequential(
            nn.Conv2d(base + 5, 24, 3, padding=1, bias=False),
            nn.BatchNorm2d(24),
            nn.ReLU(inplace=True),
            nn.Conv2d(24, 4, 1),
        )
        # 第一通道初始修正量为零，输出整例掩码与原 2D 权重一致。
        with torch.no_grad():
            self.output[-1].weight[0].zero_()
            self.output[-1].bias[0].zero_()

    def initialize(self, state):
        self.binary.load_state_dict(state)
        transfer = {k: v for k, v in state.items() if not k.startswith("head.")}
        key = "encoders.0.0.weight"
        w = transfer[key]
        transfer[key] = torch.cat([w, torch.zeros_like(w[:, :1])], dim=1)
        self.regions.load_state_dict(transfer)

    def train(self, mode=True):
        super().train(mode)
        self.binary.eval()
        return self

    def forward(self, x):
        if x.ndim != 4 or x.shape[1] != 4:
            raise ValueError("只接收 T1、T1ce、T2、FLAIR 四个通道")
        with torch.no_grad():
            prior = self.binary(x).float()
        image = torch.cat([x, prior.sigmoid().to(x.dtype)], dim=1)
        features = self.regions(image)
        raw = self.output(torch.cat([features, image.to(features.dtype)], dim=1)).float()
        # 有界残差保留原网络置信度较高区域，修正边界附近的前景概率。
        whole = prior + 2 * torch.tanh(raw[:, :1])
        return whole, raw[:, 1:], prior


def loss_fn(whole, parts, y):
    # 只在有真实前景处计算条件交叉熵。背景仍参与 WT、TC、ET 和各类 Dice。
    whole, parts = whole.float(), parts.float()
    y = y[:, 0].long()
    mask = (y > 0).float()
    labels = torch.stack([y == i for i in (1, 2, 3)], dim=1).float()
    logp = parts.log_softmax(1)
    ce = -(logp * labels).sum() / mask.sum().clamp_min(1)
    wt = whole.sigmoid()
    sub = wt * logp.exp()
    pred = torch.cat((sub, sub[:, 0:1] + sub[:, 2:3], wt), dim=1)
    targets = torch.cat((labels, labels[:, 0:1] + labels[:, 2:3], mask[:, None]), dim=1)
    dims = (0, 2, 3)
    hit = (pred * targets).sum(dims)
    size = targets.sum(dims)
    dice = (2 * hit + 1) / (pred.sum(dims) + size + 1)
    valid = (size > 0).float()
    region_loss = ((1 - dice) * valid).sum() / valid.sum().clamp_min(1)
    bce = F.binary_cross_entropy_with_logits(whole[:, 0], mask)
    return ce + region_loss + 0.5 * (1 - dice[-1]) + bce


def decode(whole, parts):
    if whole.shape[1] != 1 or parts.shape != (whole.shape[0], 3, *whole.shape[2:]):
        raise ValueError("输出形状异常")
    # softmax 不改变 argmax。先以 0.50 判定 WT，再明确唯一的 1/2/3 类。
    return ((whole[:, 0].float().sigmoid() >= THRESHOLD) * (parts.argmax(1) + 1)).to(torch.uint8)


@torch.inference_mode()
def predict(model, images, device, batch=8, progress=None):
    if images.ndim != 4 or images.shape[1] != 4 or len(images) == 0 or batch <= 0:
        raise ValueError("需要非空的四通道切片")
    model.eval()
    amp = device.type == "cuda"
    labels, baseline = [], []
    for start in range(0, len(images), batch):
        x = torch.from_numpy(images[start : start + batch].copy()).to(
            device, dtype=torch.float16 if amp else torch.float32, memory_format=torch.channels_last
        )
        with torch.autocast(device.type, enabled=amp):
            wt, parts, prior = model(x)
        if not all(torch.isfinite(a).all() for a in (wt, parts, prior)):
            raise ValueError("分割概率异常")
        labels.append(decode(wt, parts).cpu().numpy())
        baseline.append((prior[:, 0].sigmoid() >= THRESHOLD).cpu().numpy())
        if progress:
            progress(min(start + batch, len(images)), len(images))
    return np.concatenate(labels), np.concatenate(baseline)
