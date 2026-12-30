"""微调 BraTS 四分类分割网络，按验证组的 WT、TC、ET 平均 Dice 选轮次。"""

import argparse
import time
from pathlib import Path
import torch
import numpy as np
from evaluation.multiclass_metrics import evaluate, summarize, PRIMARY
from .expanded import read, sha, write_json, discover, RAW, ROOT
from .multiclass_data import OUT, SEED, EPOCHS, PER_ROUND, LABELS, register
from .multiclass import BraTSNet, loss_fn, predict
from .dataset import augment

BATCH = 8
RATE = 0.001


def load_cache(out, row, verify=False):
    path = out / "cache" / (row["case"] + ".npy")
    if verify and sha(path) != row["sha256"]:
        raise ValueError("缓存校验失败")
    data = np.load(path, mmap_mode="r", allow_pickle=False)
    if data.dtype != np.float16 or data.shape != (len(row["z"]), 5, 224, 224):
        raise ValueError("四分类缓存形状或数据类型不正确")
    return data


def batches(out, train, r, rng):
    for start in range(0, len(train), 12):
        parts = []
        for row in train[start : start + 12]:
            if row["split"] != "train" or len(row["z"]) != PER_ROUND * EPOCHS:
                raise ValueError("训练病例或样本数不一致")
            volume = load_cache(out, row, verify=r == 0)
            parts.append(volume[r * PER_ROUND : (r + 1) * PER_ROUND])
        block = np.concatenate(parts)
        idx = rng.permutation(len(block))
        for i in range(0, len(idx), BATCH):
            x = torch.from_numpy(block[idx[i : i + BATCH]])
            yield x[:, :4], x[:, 4:5]


def validation(out, val, model, device, step):
    records = []
    for row in val:
        if row["split"] != "val" or len(row["z"]) != row["original_slices"]:
            raise ValueError("验证时必须使用完整验证病例")
        a = load_cache(out, row, verify=step == 1)
        labels, wt = predict(model, a[:, :4], device)
        records.append(evaluate(row, a[:, 4].astype(np.uint8), labels, wt))
    write_json(out / f"validation-{step}.json", records)
    return summarize(records)


def checked(out):
    spec = read(out / "split.json")
    prep = read(out / "prepared.json")
    if spec != register(discover(RAW)) or prep["split_sha256"] != sha(out / "split.json"):
        raise ValueError("实验分组发生变化")
    expected = [r for r in spec["cases"] if r["split"] in ("train", "val")]
    if expected != [{k: r[k] for k in ("case", "patient", "split")} for r in prep["cases"]]:
        raise ValueError("缓存与训练、验证患者清单不一致")
    return spec, [[r for r in prep["cases"] if r["split"] == g] for g in ("train", "val")]


def run(out):
    if any((out / p).exists() for p in ("locked.json", "comparison.json", "history.json", "best.pt")):
        raise FileExistsError("实验已运行，请使用新目录")
    spec, (train, val) = checked(out)
    torch.set_num_threads(4)
    torch.manual_seed(SEED)
    rng = np.random.default_rng(SEED)
    device = torch.device("cuda")
    prior = torch.load(ROOT / spec["base"], map_location="cpu", weights_only=True)
    c = prior["config"]
    if (
        c["model"]["in_channels"] != 4
        or c["channels"] != ["t1", "t1ce", "t2", "flair"]
        or c["threshold"] != 0.5
        or c["size"] != 224
    ):
        raise ValueError("网页基线配置不符")
    model = BraTSNet(c["model"]["base"])
    model.initialize(prior["state_dict"])
    model.to(device, memory_format=torch.channels_last)
    cfg = dict(
        labels=LABELS,
        base=c["model"]["base"],
        base_sha256=spec["base_sha256"],
        threshold=0.5,
        channels=c["channels"],
        size=224,
        seed=SEED,
        epochs=EPOCHS,
        batch=BATCH,
        samples_per_epoch=len(train) * PER_ROUND,
        lr=RATE,
        lr_min=RATE / 20,
        optimizer="AdamW",
        weight_decay=0.0001,
        amp=True,
        schedule="cosine per batch",
        objective="conditional CE + region Dice + 0.5 WT Dice + WT BCE",
        selection=list(PRIMARY),
        architecture="BraTSNet-v1",
        device=torch.cuda.get_device_name(),
        torch=str(torch.__version__),
        train_patients=len({r["patient"] for r in train}),
        val_patients=len(val),
    )
    write_json(out / "config.json", cfg)
    print("training", len(train), len(val), cfg["samples_per_epoch"], flush=True)
    opt = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad],
        lr=RATE,
        weight_decay=cfg["weight_decay"],
        fused=True,
    )
    steps = cfg["samples_per_epoch"] // BATCH
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps * EPOCHS, eta_min=cfg["lr_min"])
    scaler = torch.amp.GradScaler("cuda")
    best = None
    history = []
    for r in range(EPOCHS):
        start = time.monotonic()
        rng.shuffle(train)
        model.train()
        total = torch.zeros((), device=device)
        for step, (x, y) in enumerate(batches(out, train, r, rng), 1):
            x, y = augment(x.to(device, memory_format=torch.channels_last), y.to(device))
            opt.zero_grad(set_to_none=True)
            with torch.autocast("cuda"):
                whole, regions, _ = model(x)
            loss = loss_fn(whole, regions, y)
            if not torch.isfinite(loss):
                raise FloatingPointError("非有限损失")
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            sched.step()
            total += loss.detach()
            if step % 120 == 0:
                print(r + 1, step, "/", steps, "mean loss", round(total.item() / step, 5), flush=True)
        if step != steps:
            raise ValueError("迭代次数不匹配")
        summary = validation(out, val, model, device, r + 1)
        entry = dict(
            epoch=r + 1,
            loss=total.item() / steps,
            seconds=round(time.monotonic() - start, 2),
            **summary,
        )
        history.append(entry)
        write_json(out / "history.json", history)
        print(
            "validation",
            r + 1,
            entry["seconds"],
            {k: g["dice"] for k, g in summary["regions"].items()},
            "web",
            entry["web"]["dice"],
            "mean",
            entry["score"],
            flush=True,
        )
        if best is None or entry["score"] > best["score"]:
            best = entry
            tmp = out / "weights.tmp"
            torch.save(dict(config=cfg, state_dict=model.state_dict(), epoch=r + 1), tmp)
            tmp.replace(out / "best.pt")
    write_json(
        out / "locked.json",
        dict(
            epoch=best["epoch"],
            score=best["score"],
            threshold=0.5,
            best_sha256=sha(out / "best.pt"),
            base_sha256=spec["base_sha256"],
            inputs={k: sha(out / (k + ".json")) for k in ["split", "prepared", "config", "history"]},
        ),
    )
    print("locked", best["epoch"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=OUT)
    run(parser.parse_args().out)
