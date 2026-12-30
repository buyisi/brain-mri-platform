"""保持挖掘组的层、顺序和训练预算，单独增加小面积阳性像素的漏分代价。"""
import argparse
from pathlib import Path

import torch
from torch.nn import functional as F

from .expanded import read, sha, write_json
from .hard_negative_data import OUT, PARENT, START
from .hard_negatives import checked_rows, paired_plan
from .metrics import SegLoss
from .sampling import SMALL
from .train_sampling import run_arm

EXTRA = 0.5


class GuardedLoss(SegLoss):
    """仅对标注 1–299 像素的层，增加 50% 的前景 BCE，背景项和 Dice 不变。"""
    def forward(self, logits, target):
        loss = super().forward(logits, target)
        truth = target.float()
        area = truth.sum(dim=(1, 2, 3), keepdim=True)
        positives = truth * ((area > 0) & (area < SMALL))
        extra = (F.softplus(-logits.float()) * positives).mean()
        return loss + EXTRA * self.bce.pos_weight * extra


def train_guarded(out):
    root = out / "guarded"
    root.mkdir(exist_ok=True)
    if any(p.name != "holdout.json" for p in root.iterdir()):
        raise FileExistsError("请勿覆盖已有的补充实验")
    lock = read(out/"locked.json")
    if (lock["mining_sha256"] != sha(out/"mining.json") or lock["plan_sha256"] != sha(out/"sampling.json")
            or lock["config_sha256"] != sha(out/"config.json") or lock["split_sha256"] != sha(out/"split.json")):
        raise ValueError("挖掘组记录不一致")
    torch.set_num_threads(4)
    train, val = checked_rows(out)
    _, hard, plan = paired_plan(train, read(out/"mining.json"))
    settings = read(out/"config.json")
    if plan != read(out/"sampling.json") or sha(START) != settings["base_sha256"]:
        raise ValueError("挖掘计划或初始权重不一致")
    settings.update(small_fg_bce_multiplier=1+EXTRA, small_lt=SMALL)
    ckpt = torch.load(START, weights_only=True, map_location="cpu")
    guarded = run_arm(out, ckpt, train, val, hard, "guarded-hard-negative", settings,
                      parent=PARENT, objective_factory=GuardedLoss, destination=root)
    write_json(root/"locked.json", dict(**guarded, parent_lock=sha(out/"locked.json")))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=OUT)
    train_guarded(parser.parse_args().out)
