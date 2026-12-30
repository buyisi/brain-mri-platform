"""损失用连续的概率，记录的 Dice 和 IoU 用阈值为 0.5 的二值预测。"""

import torch
from torch import nn


class SegLoss(nn.Module):
    def __init__(self, pos_weight):
        super().__init__()
        self.bce = nn.BCEWithLogitsLoss(pos_weight=torch.tensor(float(pos_weight)))

    def forward(self, logits, target):
        # 半精度累加大量像素容易溢出，损失和统计都使用单精度或更高精度。
        logits, target = logits.float(), target.float()
        prob = logits.sigmoid()
        overlap = (prob * target).sum()
        soft_dice = (2 * overlap + 1) / (prob.sum() + target.sum() + 1)
        return self.bce(logits, target) + 1 - soft_dice


class Meter:
    def __init__(self, device):
        self.total = torch.zeros(5, dtype=torch.float64, device=device)

    @torch.no_grad()
    def update(self, logits, target, loss):
        # sigmoid(logit) >= 0.5 等价于 logit >= 0。
        pred, label = logits >= 0, target.bool()
        n = len(target)
        self.total[0] += loss.detach().double() * n
        self.total[1] += n
        self.total[2] += (pred & label).sum()
        self.total[3] += pred.sum()
        self.total[4] += label.sum()

    def scores(self):
        loss, n, overlap, predicted, true = self.total.tolist()
        # 全集合累计交集与并集，避免大量空切片使平均分虚高。
        union = predicted + true - overlap
        return {
            "loss": loss / n,
            "dice": 2 * overlap / (predicted + true) if union else 1.0,
            "iou": overlap / union if union else 1.0,
        }
