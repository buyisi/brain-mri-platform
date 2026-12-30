"""2.5D 续训。原始四序列 × 相邻三层，只学习中心层。"""

from collections import Counter
import argparse
from pathlib import Path
from time import monotonic

import numpy as np
import torch
from torch.nn import functional as F
from torch.optim.swa_utils import AveragedModel, get_ema_multi_avg_fn

from .context import OFFSETS, predict_context
from .context_v2_data import OUT, START, PREVIOUS
from .expanded import read, sha, write_json
from .finetune import load_rows, volume
from .metrics import SegLoss
from .model import UNet2D
from .sampling import SMALL, schedule, strata
from .train import run_epoch
from .train_context import batches
from evaluation.guarded import measure
from evaluation.select_web_model import summarize

SEED = 252
RATE = 3e-5
DECAY = 0.99
RULE = dict(
    dice_slack=0.002,
    max_extra_empty_fp=0.015,
    small_dice_weight=0.10,
    small_recall_weight=0.05,
    empty_fp_penalty=0.10,
)


class ContextLoss(SegLoss):
    """保留全局 Dice，另在每张阳性层单独计分，降低大面积层对损失的支配。"""

    def forward(self, logits, target):
        x, y = logits.float(), target.float()
        p = x.sigmoid()
        hit = p * y
        area = y.sum((1, 2, 3))
        global_loss = 1 - (2 * hit.sum() + 1) / (p.sum() + y.sum() + 1)
        # FN 权重 0.6，FP 权重 0.4。无标注层仍参与全局 Dice 和全部背景 BCE。
        local_loss = 1 - (hit.sum((1, 2, 3)) + 1) / (0.6 * area + 0.4 * p.sum((1, 2, 3)) + 1)
        pos = area > 0
        local_loss = (pos * local_loss).sum() / pos.sum().clamp_min(1)
        small = (pos & (area < SMALL))[:, None, None, None]
        missed = (F.softplus(-x) * y * small).mean()
        return (
            self.bce(x, y) + 0.5 * self.bce.pos_weight * missed + 0.85 * global_loss + 0.15 * local_loss
        )


def plan_slices(rows, seed):
    parts, original = schedule(rows, "stratified", seed)
    rng = np.random.default_rng(seed + 1)
    counts = [Counter() for _ in parts]
    changed = 0
    for row in rows:
        name = row["case"]
        group = strata(row)
        used = np.concatenate([part[name] for part in parts])
        spare = rng.permutation(np.setdiff1d(np.flatnonzero(group == "small"), used)).tolist()
        for r in rng.permutation(len(parts)):
            ids = parts[r][name]
            # 每次检查每轮最多增加一层，保留近病灶阴性和至少一层普通阴性。
            background = np.flatnonzero(group[ids] == "other")
            if spare and len(background) >= 2 and np.count_nonzero(group[ids] == "small") < 3:
                ids = ids.copy()
                ids[rng.choice(background)] = spare.pop()
                parts[r][name] = np.sort(ids)
                changed += 1
            counts[r].update(group[ids].tolist())
        final = np.concatenate([part[name] for part in parts])
        if len(final) != len(used) or len(set(final)) != len(final):
            raise ValueError("切片重复或数目异常")
    return parts, dict(
        original=original,
        counts=counts,
        added_small=changed,
        indices=[{name: ids.tolist() for name, ids in p.items()} for p in parts],
    )


def validate(out, rows, model, device):
    records = []
    for row in rows:
        a = volume(out, row)
        truth = a[:, 4].astype(bool)
        if row["split"] != "val" or truth.sum() != row["foreground"]:
            raise ValueError("验证分组或标注有误")
        mask = predict_context(model, a[:, :4], row["z"], device)
        records.append(dict(case=row["case"], patient=row["patient"], val=measure(truth, mask)))
    if len(set(r["patient"] for r in records)) != len(rows):
        raise ValueError("验证集有重复患者")
    return records, summarize(records, ["val"])["val"]


def selection(base, row):
    ok = (
        row["dice"] >= base["dice"] - RULE["dice_slack"]
        and row["empty_fp_rate"] <= base["empty_fp_rate"] + RULE["max_extra_empty_fp"]
    )
    score = (
        row["dice"]
        + RULE["small_dice_weight"] * row["small_dice"]
        + RULE["small_recall_weight"] * row["small_recall"]
        - RULE["empty_fp_penalty"] * row["empty_fp_rate"]
    )
    return bool(ok), float(score)


def describe(rows):
    return dict(
        patients=len({r["patient"] for r in rows}),
        cases=len(rows),
        slices=sum(r["slices"] for r in rows),
    )


def run(out):
    if any((out / f).exists() for f in ("best.pt", "history.json", "locked.json")):
        raise FileExistsError("续训目录已使用，请指定新目录")
    torch.set_num_threads(4)
    torch.manual_seed(SEED)
    device = torch.device("cuda")
    spec = read(out / "split.json")
    train, val = load_rows(out, START)
    ckpt = torch.load(START, map_location="cpu", weights_only=True)
    cfg0 = ckpt["config"]
    lock = read(PREVIOUS / "locked.json")
    if (
        cfg0["offsets"] != OFFSETS
        or cfg0["padding"] != "center"
        or cfg0["model"]["in_channels"] != 12
        or cfg0["channels"] != ["t1", "t1ce", "t2", "flair"]
        or cfg0["threshold"] != 0.5
        or lock["best_sha256"] != spec["base_sha256"]
        or lock["split_sha256"] != spec["previous_split_sha256"]
    ):
        raise ValueError("三层起点不匹配")
    parts, stats = plan_slices(train, SEED)
    write_json(out / "sampling.json", stats)
    cfg = dict(
        cfg0,
        seed=SEED,
        sampling="context-v2",
        epochs=len(parts),
        lr=RATE,
        min_lr=RATE / 10,
        splits=dict(train=describe(train), val=describe(val)),
        selection=RULE,
        ema_decay=DECAY,
        loss="BCE + 0.5 extra small positive BCE + 0.85 global Dice + 0.15 positive slice Tversky",
        base_epoch=ckpt["epoch"],
        base_sha256=sha(START),
        manifest_sha256=sha(out / "split.json"),
        samples_by_round=[sum(map(len, p.values())) for p in parts],
    )
    write_json(out / "config.json", cfg)
    print(
        "start", cfg["splits"], cfg["samples_by_round"], "extra small", stats["added_small"], flush=True
    )
    net = UNet2D(**cfg["model"])
    net.load_state_dict(ckpt["state_dict"])
    net.to(device, memory_format=torch.channels_last)
    avg = AveragedModel(net, multi_avg_fn=get_ema_multi_avg_fn(DECAY), use_buffers=True)
    avg.update_parameters(net)
    opt = torch.optim.AdamW(net.parameters(), lr=RATE, weight_decay=1e-4, fused=True)
    opt.register_step_post_hook(lambda *_: avg.update_parameters(net))
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, len(parts), eta_min=RATE / 10)
    scaler = torch.amp.GradScaler("cuda")
    loss = ContextLoss(cfg["pos_weight"]).to(device)
    rng = np.random.default_rng(SEED)
    history = []
    best = None
    rows, base = validate(out, val, net, device)
    write_json(out / "validation-0.json", rows)
    write_json(out / "baseline.json", base)
    print("baseline", base, flush=True)
    for r, part in enumerate(parts, 1):
        start = monotonic()
        rng.shuffle(train)
        info = run_epoch(net, batches(out, train, part, rng, True), loss, device, True, opt, scaler)
        sched.step()
        for kind, model in (("raw", net), ("ema", avg.module)):
            rows, metrics = validate(out, val, model, device)
            ok, score = selection(base, metrics)
            record = dict(
                round=r,
                kind=kind,
                eligible=ok,
                score=score,
                train=info,
                **metrics,
                seconds=round(monotonic() - start, 2),
            )
            history.append(record)
            write_json(out / f"validation-{r}-{kind}.json", rows)
            write_json(out / "history.json", history)
            print(
                r,
                kind,
                {
                    k: record[k]
                    for k in (
                        "eligible",
                        "score",
                        "dice",
                        "recall",
                        "small_recall",
                        "small_dice",
                        "empty_fp_rate",
                        "seconds",
                    )
                },
                flush=True,
            )
            if best is None or (ok, score) > (best["eligible"], best["score"]):
                best = record
                temp = out / "best.tmp"
                torch.save(
                    dict(
                        config=cfg,
                        epoch=ckpt["epoch"] + r,
                        kind=kind,
                        val=metrics,
                        state_dict=model.state_dict(),
                    ),
                    temp,
                )
                temp.replace(out / "best.pt")
    write_json(
        out / "locked.json",
        dict(
            best_sha256=sha(out / "best.pt"),
            base_sha256=sha(START),
            web_2d_sha256=spec["web_2d_sha256"],
            config_sha256=sha(out / "config.json"),
            split_sha256=sha(out / "split.json"),
            sampling_sha256=sha(out / "sampling.json"),
            threshold=0.5,
            round=best["round"],
            kind=best["kind"],
            eligible=best["eligible"],
            score=best["score"],
            baseline_score=selection(base, base)[1],
            val_dice=best["dice"],
        ),
    )
    print("locked", best["round"], best["kind"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=OUT)
    run(parser.parse_args().out)
