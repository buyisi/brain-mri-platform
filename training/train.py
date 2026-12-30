"""训练和验证循环。验证集只用于选取最佳轮次，测试集保持封存。"""

import csv
import hashlib
import json
import math
import random
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset

from .dataset import CHANNELS, augment, load_split, read_manifest
from .metrics import Meter, SegLoss
from .model import UNet2D


def run_epoch(model, loader, criterion, device, amp, optimizer=None, scaler=None, predictions=None):
    training = optimizer is not None
    model.train(training)
    meter = Meter(device)
    with torch.set_grad_enabled(training):
        for x, y in loader:
            x = x.to(device, memory_format=torch.channels_last)
            y = y.to(device, dtype=torch.float32)
            if training:
                x, y = augment(x, y)
                optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device.type, enabled=amp):
                logits = model(x)
            loss = criterion(logits, y)
            if training:
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
            meter.update(logits, y, loss)
            if predictions is not None and not training:
                predictions.append((logits >= 0).cpu())
    scores = meter.scores()
    if not all(math.isfinite(v) for v in scores.values()):
        raise FloatingPointError("损失或指标非有限值，请降低学习率或使用 --fp32")
    return scores


def train(data, out, epochs=12, batch_size=8, lr=0.001, base=16, seed=42,
          device="auto", fp32=False):
    data, out = Path(data), Path(out)
    if min(epochs, batch_size, base) < 1 or not math.isfinite(lr) or lr <= 0:
        raise ValueError("轮数、批量大小、基础通道数和学习率必须为正数")
    if out.exists() and any(out.iterdir()):
        raise FileExistsError("为保留旧结果，请用 --out 指定新的空目录")
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    device = torch.device(device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("当前 PyTorch 无法使用 CUDA，请检查环境或使用 --device cpu")
    amp = device.type == "cuda" and not fp32
    torch.set_num_threads(min(4, torch.get_num_threads()))
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    splits, summary = read_manifest(data)
    gpu = torch.cuda.get_device_name() if device.type == "cuda" else "CPU"
    print(f"{gpu} | torch {torch.__version__} | AMP={amp} | seed={seed}", flush=True)
    loaders = {}
    for name, rows in splits.items():
        dataset = TensorDataset(*load_split(data, rows, half=amp))
        # 在 Windows 使用单进程加载已缓存的张量，避免复制多份病例。
        loaders[name] = DataLoader(dataset, batch_size=batch_size, shuffle=name == "train",
                                   num_workers=0, drop_last=False)
        print(f"{name}: {len(rows)} scans, {len(dataset)} slices", flush=True)

    # 只用训练集计算正类权重，不再叠加切片重采样。
    counts = summary["splits"]["train"]
    pixels = len(loaders["train"].dataset) * splits["train"][0]["size"]**2
    fg = counts["foreground"]
    if not 0 < fg < pixels:
        raise ValueError("训练集需要同时包含前景和背景")
    weight = math.sqrt((pixels - fg) / fg)
    model_config = {"in_channels": 4, "base": base}
    model = UNet2D(**model_config).to(device, memory_format=torch.channels_last)
    criterion = SegLoss(weight).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4,
                                  fused=device.type == "cuda")
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=lr/20)
    scaler = torch.amp.GradScaler(device.type, enabled=amp)
    config = {
        "model": model_config, "channels": CHANNELS, "target": "whole tumor (label > 0)",
        "threshold": 0.5, "size": splits["train"][0]["size"], "seed": seed,
        "epochs": epochs, "batch_size": batch_size, "lr": lr, "pos_weight": weight,
        "optimizer": "AdamW", "weight_decay": 1e-4, "schedule": "cosine", "min_lr": lr/20,
        "torch": str(torch.__version__), "device": gpu, "amp": amp,
        "params": sum(p.numel() for p in model.parameters()),
        "manifest_sha256": hashlib.sha256((data / "manifest.json").read_bytes()).hexdigest(),
        "splits": {k: summary["splits"][k] for k in ("train", "val")},
    }
    out.mkdir(parents=True, exist_ok=True)
    (out / "config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
    print(f"U-Net: {config['params']:,} parameters | pos_weight={weight:.4f}", flush=True)
    best = -1
    with (out / "history.csv").open("x", newline="", encoding="utf-8") as f:
        for epoch in range(1, epochs + 1):
            start = time.perf_counter()
            rate = optimizer.param_groups[0]["lr"]
            train_metrics = run_epoch(model, loaders["train"], criterion, device, amp, optimizer, scaler)
            val = run_epoch(model, loaders["val"], criterion, device, amp)
            scheduler.step()
            row = {"epoch": epoch, "lr": rate}
            for prefix, scores in (("train", train_metrics), ("val", val)):
                row.update({f"{prefix}_{k}": v for k, v in scores.items()})
            row["seconds"] = round(time.perf_counter() - start, 2)
            improved = val["dice"] > best
            if improved:
                best = val["dice"]
                # 先写临时文件，避免中断时覆盖上一份完整模型。
                tmp = out / "best.tmp"
                torch.save({"config": config, "epoch": epoch, "val": val,
                            "state_dict": model.state_dict()}, tmp)
                tmp.replace(out / "best.pt")
            if epoch == 1:
                writer = csv.DictWriter(f, fieldnames=row.keys())
                writer.writeheader()
            writer.writerow(row)
            f.flush()
            print(f"{epoch:02d}/{epochs}  lr={rate:.6f}  "
                  f"train loss={train_metrics['loss']:.4f} Dice={train_metrics['dice']:.4f}  "
                  f"val loss={val['loss']:.4f} Dice={val['dice']:.4f} IoU={val['iou']:.4f}  "
                  f"{row['seconds']}s" + (" *" if improved else ""), flush=True)
    print(f"Best validation Dice={best:.4f} | {out / 'best.pt'}", flush=True)
