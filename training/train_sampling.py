"""从相同的 304 人末轮快照做两组等量续训。固定三轮终点，再锁定两组权重。"""
import argparse
import csv
from pathlib import Path
import time

import numpy as np
import torch

from .expanded import read, sha, write_json
from .finetune import full_batches, load_rows, validate
from .metrics import SegLoss
from .model import UNet2D
from .sampling import schedule, QUOTA, SMALL, RADIUS, ROUNDS
from .sampling_data import INITIAL, OUT, RUN
from .train import run_epoch

START = RUN / "full.pt"
SEED = 42
RATE = 5e-5


def run_arm(out, ckpt, train, val, parts, strategy, settings, *, parent=RUN, control=False,
            objective_factory=SegLoss, destination=None):
    # 重置模型、优化器、批次顺序、翻转和强度扰动的种子，只改变取哪些层。
    torch.manual_seed(settings["seed"])
    rng = np.random.default_rng(settings["seed"])
    rows = list(train)
    device = torch.device("cuda")
    model = UNet2D(**settings["model"])
    model.load_state_dict(ckpt["state_dict"])
    model.to(device, memory_format=torch.channels_last)
    objective = objective_factory(settings["pos_weight"]).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=settings["lr"], weight_decay=settings["weight_decay"], fused=True)
    lr = torch.optim.lr_scheduler.CosineAnnealingLR(opt, ROUNDS, eta_min=settings["min_lr"])
    scaler = torch.amp.GradScaler("cuda")
    output = destination or (out / "control" if control else out)
    output.mkdir(exist_ok=True)
    config = dict(settings, sampling=strategy)
    write_json(output / "config.json", config)
    used = 0
    with (output / "history.csv").open("x", encoding="utf-8", newline="") as f:
        for r in range(ROUNDS+1):
            start = time.monotonic()
            metrics = {}
            rate = opt.param_groups[0]["lr"] if r else 0
            if r:
                rng.shuffle(rows)
                stream = full_batches(out, rows, rng, parts[r-1], settings["batch_size"])
                metrics = run_epoch(model, stream, objective, device, True, opt, scaler)
                used += sum(map(len, parts[r-1].values()))
                lr.step()
            summary, details = validate(out, model, val, device)
            if not r and details != read(parent / f"validation-{ckpt['config']['epochs']}.json"):
                raise ValueError("未复现起始权重的验证结果，停止对照实验")
            write_json(output / f"validation-{r}.json", details)
            record = dict(round=r, lr=rate, train_dice=metrics.get("dice"),
                          train_loss=metrics.get("loss"), **summary, unique_slices=used,
                          seconds=round(time.monotonic()-start, 1))
            if not r:
                writer = csv.DictWriter(f, fieldnames=record.keys())
                writer.writeheader()
            writer.writerow(record)
            f.flush()
            print(strategy, record, flush=True)
    # 不依据测试结果或两组中间轮的好坏改变终点。best.pt 是实验平台的加载文件名。
    tmp = output / "weights.tmp"
    torch.save(dict(config=config, epoch=ckpt["epoch"]+ROUNDS, val=summary,
                    state_dict=model.state_dict()), tmp)
    tmp.replace(output / "best.pt")
    return dict(best_sha256=sha(output/"best.pt"), config_sha256=sha(output/"config.json"),
                round=ROUNDS, val_dice=summary["dice"], split_sha256=settings["manifest_sha256"])


def run(out):
    train, val = load_rows(out, INITIAL)
    if (out / "locked.json").exists() or (out / "history.csv").exists() or (out / "control").exists():
        raise FileExistsError("请在新的实验目录生成缓存和模型")
    torch.set_num_threads(4)
    ckpt = torch.load(START, weights_only=True, map_location="cpu")
    old = ckpt["config"]
    if (old != read(RUN/"config.json") or old["threshold"] != .5
            or old["manifest_sha256"] != read(out/"split.json")["parent_split"]
            or ckpt["epoch"] != old["base_epoch"] + old["epochs"]
            or old["full_passes"] != 1):
        raise ValueError("共同起点与 304 人训练清单不符")
    schedules, stats = {}, {}
    for key in ("uniform", "stratified"):
        schedules[key], stats[key] = schedule(train, key, SEED)
    if any(len(a[k]) != len(b[k]) for a,b in zip(schedules["uniform"],schedules["stratified"]) for k in a):
        raise ValueError("两组训练预算不相同")
    settings = {k: old[k] for k in ("model", "channels", "size", "threshold", "target", "params",
                                    "splits", "pos_weight", "weight_decay", "optimizer", "batch_size",
                                    "schedule", "amp")}
    settings.update(device=torch.cuda.get_device_name(), torch=str(torch.__version__), seed=SEED,
                    base_epoch=ckpt["epoch"], base_sha256=sha(START), lr=RATE, min_lr=RATE/10,
                    epochs=ROUNDS, selection="fixed endpoint", manifest_sha256=sha(out/"split.json"),
                    samples_by_round=[sum(c.values()) for c in stats["uniform"]["counts"]])
    write_json(out/"sampling.json", dict(**stats, seed=SEED, small_lt=SMALL, radius=RADIUS, quota=QUOTA))
    print(stats, flush=True)
    locks = {}
    for key, parts in schedules.items():
        locks[key] = run_arm(out, ckpt, train, val, parts, key, settings, control=key=="uniform")
    write_json(out/"locked.json", dict(**locks["stratified"], control=locks["uniform"],
                                       plan_sha256=sha(out/"sampling.json")))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=OUT)
    run(parser.parse_args().out)
