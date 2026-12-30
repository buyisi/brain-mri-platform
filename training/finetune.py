"""从第 4 步最佳模型继续训练。只用验证集逐患者平均 Dice 选模。"""
import argparse
import csv
import math
from pathlib import Path
import random
import time

import numpy as np
import torch

from .expanded import BASE, OUT, read, sha, write_json
from .metrics import SegLoss
from .model import UNet2D
from .train import run_epoch
from evaluation.metrics import scores


def load_rows(out, initial=BASE):
    spec = read(out / "split.json")
    prepared = read(out / "prepared.json")
    if sha(initial) != spec["base_sha256"] or sha(out / "split.json") != prepared["split_sha256"]:
        raise ValueError("划分或起始权重已变动")
    owners = {}
    for row in spec["cases"]:
        if owners.setdefault(row["patient"], row["split"]) != row["split"]:
            raise ValueError("发现跨集合患者")
    allowed = [r for r in spec["cases"] if r["split"] in ("train", "val")]
    if allowed != [{k: r[k] for k in ("case", "patient", "split")} for r in prepared["cases"]]:
        raise ValueError("缓存不符合预先登记的训练和验证划分")
    return [[r for r in prepared["cases"] if r["split"] == group] for group in ("train", "val")]


def volume(out, row):
    data = np.load(out / "cache" / (row["case"] + ".npy"), mmap_mode="r")
    if data.shape != (row["slices"], 5, 224, 224) or data.dtype != np.float16:
        raise ValueError("缓存形状或类型异常")
    return data


def batches(out, rows, rng, slices=24, batch_size=8):
    # 每次检查沿 z 轴分层随机抽样，包含无瘤层。分块交错不同患者，避免一次读入数 GB。
    for start in range(0, len(rows), 16):
        block = rows[start:start+16]
        buf = np.empty((len(block) * slices, 5, 224, 224), dtype=np.float16)
        for i, row in enumerate(block):
            a = volume(out, row)
            indices = ((np.arange(slices) + rng.random(slices)) * len(a) / slices).astype(int)
            buf[i*slices:(i+1)*slices] = a[indices]
        order = rng.permutation(len(buf))
        for j in range(0, len(order), batch_size):
            chunk = torch.from_numpy(buf[order[j:j+batch_size]])
            yield chunk[:, :4], chunk[:, 4:]


def partition(rows, rounds, seed):
    """沿轴位连续分段。每段的切片在不同轮次各出现一次，不用标注决定抽样。"""
    rng = np.random.default_rng(seed)
    parts = [{} for _ in range(rounds)]
    for row in rows:
        n = row["slices"]
        if n < rounds:
            raise ValueError("有效层数不能少于轮数")
        # 每组打乱顺序，末尾不足一组的层轮流分配，避免某轮总是更多。
        order = np.concatenate([rng.permutation(np.arange(i, min(n, i+rounds)))
                                for i in range(0, n, rounds)])
        offset = int(rng.integers(rounds))
        for i in range(rounds):
            parts[(i+offset) % rounds][row["case"]] = order[i::rounds]
    return parts


def full_batches(out, rows, rng, indices, batch_size=16):
    """只缓存每个块选中的层，跨块保留尾批。每张图与其标注共用索引。"""
    carry = np.empty((0, 5, 224, 224), dtype=np.float16)
    for start in range(0, len(rows), 16):
        block = rows[start:start+16]
        count = len(carry) + sum(len(indices[r["case"]]) for r in block)
        buf = np.empty((count, 5, 224, 224), dtype=np.float16)
        pos = len(carry)
        buf[:pos] = carry
        for row in block:
            selected = indices[row["case"]]
            buf[pos:pos + len(selected)] = volume(out, row)[selected]
            pos += len(selected)
        order = rng.permutation(count)
        stop = count - count % batch_size
        if start + len(block) == len(rows):
            stop = count
        carry = buf[order[stop:]]
        for j in range(0, stop, batch_size):
            chunk = torch.from_numpy(buf[order[j:j+batch_size]])
            yield chunk[:, :4], chunk[:, 4:]
        del buf


@torch.inference_mode()
def predict(model, images, device, batch_size=8):
    model.eval()
    amp = device.type == "cuda"
    result = []
    with torch.autocast(device.type, enabled=amp):
        for i in range(0, len(images), batch_size):
            x = torch.from_numpy(images[i:i+batch_size].copy())
            x = x.to(device, dtype=torch.float16 if amp else torch.float32,
                     memory_format=torch.channels_last)
            result.append(model(x)[:, 0].float())
    logits = torch.cat(result)
    if not torch.isfinite(logits).all():
        raise ValueError("预测出现非有限值")
    return (logits.sigmoid() >= 0.50).cpu().numpy()


def measure(pred, truth):
    if pred.shape != truth.shape or not truth.any():
        raise ValueError("检查层数不一致或缺少前景标注")
    tp = int(np.count_nonzero(pred & truth))
    return scores(tp, np.count_nonzero(pred) - tp, np.count_nonzero(truth) - tp)


def validate(out, model, val, device):
    results = []
    for row in val:
        a = volume(out, row)
        pred = predict(model, a[:, :4], device)
        truth = a[:, 4].astype(bool)
        if np.count_nonzero(truth) != row["foreground"]:
            raise ValueError("验证标注与清单不一致")
        results.append({"case": row["case"], **measure(pred, truth)})
    return {k: float(np.mean([r[k] for r in results])) for k in ("dice", "iou", "recall")}, results


def finetune(out, epochs=5, seed=42, rate=0.0003, *, full_pass=False):
    initial = BASE
    if full_pass:
        from .scale_data import INITIAL
        initial = INITIAL
    train, val = load_rows(out, initial)
    if len(val) != len({row["patient"] for row in val}):
        raise ValueError("验证集应为每人一次检查")
    if any((out / f).exists() for f in ("history.csv", "best.pt", "locked.json")):
        raise FileExistsError("请保留旧实验，使用新的空目录")
    random.seed(seed)
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    torch.set_num_threads(4)
    device = torch.device("cuda")
    ckpt = torch.load(initial, weights_only=True, map_location="cpu")
    old = ckpt["config"]
    parent = "parent_split" if full_pass else "original_manifest"
    if old["threshold"] != 0.5 or old["manifest_sha256"] != read(out / "split.json")[parent]:
        raise ValueError("请核对原始模型的清单与阈值")
    model = UNet2D(**old["model"])
    model.load_state_dict(ckpt["state_dict"])
    model.to(device, memory_format=torch.channels_last)
    pixels = sum(r["slices"] for r in train) * 224**2
    fg = sum(r["foreground"] for r in train)
    weight = math.sqrt((pixels - fg) / fg)
    criterion = SegLoss(weight).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=rate, weight_decay=1e-4, fused=True)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs, eta_min=rate/10)
    scaler = torch.amp.GradScaler("cuda")
    config = {k: old[k] for k in ("model", "channels", "size", "target", "threshold", "params")}
    config.update(amp=True, device=torch.cuda.get_device_name(), torch=str(torch.__version__),
                  batch_size=8, seed=seed, epochs=epochs, lr=rate, min_lr=rate/10,
                  optimizer="AdamW", weight_decay=1e-4, schedule="cosine", pos_weight=weight,
                  base_sha256=sha(initial), base_epoch=ckpt["epoch"], slices_per_scan=24,
                  manifest_sha256=sha(out / "split.json"), selection="macro patient Dice",
                  splits={k: dict(patients=len({r["patient"] for r in group}), cases=len(group),
                                  slices=sum(r["slices"] for r in group))
                          for k, group in (("train", train), ("val", val))})
    if full_pass:
        parts = partition(train, epochs, seed)
        config.pop("slices_per_scan")
        config.update(batch_size=16, sampling="disjoint axial partitions", full_passes=1,
                      samples_by_round=[sum(map(len, part.values())) for part in parts])
        if sum(config["samples_by_round"]) != config["splits"]["train"]["slices"]:
            raise ValueError("轮次未完整覆盖清单")
    write_json(out / "config.json", config)
    print(config["device"], config["splits"], flush=True)
    best, chosen = -1., 0
    with (out / "history.csv").open("x", encoding="utf-8", newline="") as f:
        for epoch in range(epochs + 1):
            start = time.monotonic()
            row = {"round": epoch, "lr": opt.param_groups[0]["lr"] if epoch else 0}
            metrics = {}
            if epoch:
                rng.shuffle(train)
                stream = (full_batches(out, train, rng, parts[epoch-1], config["batch_size"])
                          if full_pass else batches(out, train, rng))
                metrics = run_epoch(model, stream, criterion, device, True, opt, scaler)
                scheduler.step()
            row.update(train_dice=metrics.get("dice"), train_loss=metrics.get("loss"))
            summary, details = validate(out, model, val, device)
            write_json(out / f"validation-{epoch}.json", details)
            row.update(summary, seconds=round(time.monotonic() - start, 1))
            if full_pass:
                row["unique_slices"] = sum(config["samples_by_round"][:epoch])
            if not epoch:
                writer = csv.DictWriter(f, fieldnames=row.keys())
                writer.writeheader()
            writer.writerow(row)
            f.flush()
            snapshot = dict(config=config, epoch=ckpt["epoch"] + epoch, val=summary,
                            state_dict=model.state_dict())
            if full_pass and epoch == epochs:
                torch.save(snapshot, out / "full.pt")
            if summary["dice"] > best:
                best, chosen = summary["dice"], epoch
                tmp = out / "best.tmp"
                torch.save(snapshot, tmp)
                tmp.replace(out / "best.pt")
            print(row, "selected:", chosen, flush=True)
    write_json(out / "locked.json", dict(best_sha256=sha(out / "best.pt"), round=chosen,
                                         config_sha256=sha(out / "config.json"), val_dice=best,
                                         split_sha256=config["manifest_sha256"]))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--full-pass", action="store_true", help="从 104 人权重续训，分 6 轮遍历全部切片")
    args = parser.parse_args()
    if args.full_pass:
        from .scale_data import RUN
        finetune(args.out or RUN, epochs=6, rate=.00018, full_pass=True)
    else:
        finetune(args.out or OUT)
