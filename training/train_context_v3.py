"""从锁定的 2.5D V2 出发，等预算比较常规阳性和困难阳性采样。"""

import argparse
from pathlib import Path
from time import monotonic
import numpy as np
import torch
from torch.optim.swa_utils import AveragedModel, get_ema_multi_avg_fn

from evaluation.context_v3_metrics import aggregate, metrics
from evaluation.expanded import load
from .context import predict_context, OFFSETS
from .context_v3_data import OUT, START, PARENT
from .context_v3_sampling import paired_plan, SEED, ROUNDS, MIN_MISSED
from .expanded import read, sha, write_json
from .finetune import volume
from .hard_positives import checked_rows
from .model import UNet2D
from .train import run_epoch
from .train_context import batches
from .train_context_v2 import ContextLoss, describe

ARMS = ("control", "candidate")
RATE = 1e-5
DECAY = 0.998
RULE = dict(slack_dice=0.002, slack_fp=0.015, weight_severe=0.15, weight_fp=0.1)


def check_plan(out):
    train, val = checked_rows(out)
    mining = read(out / "mining.json")
    if (
        mining["base_sha256"] != sha(START)
        or mining["split_sha256"] != sha(out / "split.json")
        or mining["prepared_sha256"] != sha(out / "prepared.json")
        or mining["source_sha256"] != sha(PARENT / "prepared.json")
        or mining["threshold"] != 0.5
        or mining["recall_below"] != 0.5
    ):
        raise ValueError("训练掩码、分组、阈值或挖掘模型发生变化")
    ctrl, hard, stats = paired_plan(train, mining)
    if not stats["added"] or not stats["added"].get("large"):
        raise ValueError("未新增大面积困难阳性，不能进行有效对照")
    return train, val, ctrl, hard, stats


def evaluate_val(out, val, net, device, tag):
    records = []
    for row in val:
        if row["split"] != "val":
            raise ValueError("验证组不符")
        data = volume(out, row)
        truth = data[:, 4].astype(bool)
        if truth.sum() != row["foreground"]:
            raise ValueError("验证集标注不一致")
        mask = predict_context(net, data[:, :4], row["z"], device)
        records.append(dict(case=row["case"], patient=row["patient"], val=metrics(truth, mask)))
    if len({r["patient"] for r in records}) != len(val):
        raise ValueError("重复验证患者")
    write_json(out / ("validation-" + tag + ".json"), records)
    result = aggregate(records, ["val"])["val"]
    print(
        tag,
        {
            k: round(result[k], 6)
            for k in ("dice", "recall", "severe_rate", "empty_fp_rate", "severe_slices")
        },
        flush=True,
    )
    return result


def eligible(base, r):
    return (
        r["dice"] >= base["dice"] - RULE["slack_dice"]
        and r["empty_fp_rate"] <= base["empty_fp_rate"] + RULE["slack_fp"]
    )


def score(r):
    return r["dice"] - RULE["weight_severe"] * r["severe_rate"] - RULE["weight_fp"] * r["empty_fp_rate"]


def matched_round(base, histories):
    # 两组必须同轮比较。先比较是否都通过限制，再按两组的平均分排序。
    if len(histories) != 2 or len(histories[0]) != len(histories[1]) or not histories[0]:
        raise ValueError("两组轮次不一致")
    rankings = []
    for i, pair in enumerate(zip(*histories)):
        if any(item["round"] != i + 1 for item in pair):
            raise ValueError("轮次不连续")
        vals = [item["metrics"] for item in pair]
        rankings.append((all(eligible(base, m) for m in vals), sum(map(score, vals)) / 2))
    return max(range(len(rankings)), key=rankings.__getitem__)


def run_arm(out, arm, train, val, parts, cfg, device):
    folder = out / arm
    folder.mkdir(exist_ok=True)
    done = folder / "history.json"
    if done.exists():
        hist = read(done)
        if len(hist) == len(parts) and all(
            h["sha256"] == sha(folder / f"round-{i}.pt")
            and h["config_sha256"] == sha(out / "config.json")
            for i, h in enumerate(hist, 1)
        ):
            return hist
        raise ValueError("已有权重与本次设置不符")
    torch.manual_seed(SEED)
    rng = np.random.default_rng(SEED)
    train = train.copy()
    ckpt = torch.load(START, map_location="cpu", weights_only=True)
    net = UNet2D(**cfg["model"])
    net.load_state_dict(ckpt["state_dict"])
    net.to(device, memory_format=torch.channels_last)
    avg = AveragedModel(net, multi_avg_fn=get_ema_multi_avg_fn(DECAY), use_buffers=True)
    avg.update_parameters(net)
    opt = torch.optim.AdamW(net.parameters(), lr=RATE, weight_decay=cfg["weight_decay"], fused=True)
    opt.register_step_post_hook(lambda *_: avg.update_parameters(net))
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, len(parts), eta_min=cfg["min_lr"])
    scaler = torch.amp.GradScaler("cuda")
    criterion = ContextLoss(cfg["pos_weight"]).to(device)
    history = []
    for i, part in enumerate(parts, 1):
        start = monotonic()
        rng.shuffle(train)
        lr = opt.param_groups[0]["lr"]
        print("training", arm, i, "lr", lr, flush=True)
        measured = run_epoch(
            net, batches(out, train, part, rng, True), criterion, device, True, opt, scaler
        )
        sched.step()
        scores = evaluate_val(out, val, avg.module, device, f"{arm}-{i}")
        path = folder / f"round-{i}.pt"
        tmp = folder / "next.tmp"
        torch.save(
            dict(
                config=dict(cfg, sampling=arm),
                epoch=ckpt["epoch"] + i,
                kind="ema",
                val=scores,
                state_dict=avg.module.state_dict(),
            ),
            tmp,
        )
        tmp.replace(path)
        history.append(
            dict(
                round=i,
                lr=lr,
                train=measured,
                metrics=scores,
                sha256=sha(path),
                seconds=round(monotonic() - start, 2),
                config_sha256=sha(out / "config.json"),
            )
        )
        print(arm, i, "seconds", history[-1]["seconds"], flush=True)
    write_json(done, history)
    return history


def run(out):
    if (out / "locked.json").exists() or (out / "comparison.json").exists():
        raise FileExistsError("实验已锁定，请另建目录")
    device = torch.device("cuda")
    torch.set_num_threads(4)
    train, val, ctrl, hard, stats = check_plan(out)
    ckpt = torch.load(START, map_location="cpu", weights_only=True)
    c = ckpt["config"]
    if (
        c["offsets"] != OFFSETS
        or c["padding"] != "center"
        or c["model"]["in_channels"] != 12
        or c["channels"] != ["t1", "t1ce", "t2", "flair"]
        or c["threshold"] != 0.5
    ):
        raise ValueError("V2 配置不匹配")
    write_json(out / "sampling.json", stats)
    cfg = {
        k: c[k]
        for k in (
            "model",
            "channels",
            "size",
            "threshold",
            "target",
            "params",
            "pos_weight",
            "weight_decay",
            "optimizer",
            "batch_size",
            "schedule",
            "amp",
            "padding",
            "offsets",
            "loss",
        )
    }
    cfg.update(
        seed=SEED,
        epochs=ROUNDS,
        lr=RATE,
        min_lr=RATE / 10,
        ema_decay=DECAY,
        base_epoch=ckpt["epoch"],
        device=torch.cuda.get_device_name(),
        torch=str(torch.__version__),
        selection=RULE,
        min_missed=MIN_MISSED,
        base_sha256=sha(START),
        splits=dict(train=describe(train), val=describe(val)),
        samples_by_round=[sum(map(len, p.values())) for p in hard],
        inputs={f: sha(out / (f + ".json")) for f in ("split", "prepared", "mining", "sampling")},
    )
    print("added", stats["added"], "budget", cfg["samples_by_round"], flush=True)
    write_json(out / "config.json", cfg)
    base = evaluate_val(out, val, load(START, device), device, "v2")
    reference = read(PARENT / "selected.json")["metrics"]
    if not all(base[k] == v for k, v in reference.items()):
        raise ValueError("无法复现 V2 验证基线")
    write_json(out / "baseline.json", base)
    histories = [
        run_arm(out, arm, train, val, parts, cfg, device) for arm, parts in zip(ARMS, (ctrl, hard))
    ]
    idx = matched_round(base, histories)
    lock = dict(
        base_sha256=sha(START),
        config_sha256=sha(out / "config.json"),
        threshold=0.5,
        round=idx + 1,
        baseline_sha256=sha(out / "baseline.json"),
        web_sha256=read(out / "split.json")["web_sha256"],
    )
    for arm, hist in zip(ARMS, histories):
        item = hist[idx]
        best = out / arm / "best.pt"
        best.write_bytes((out / arm / f"round-{idx+1}.pt").read_bytes())
        if sha(best) != item["sha256"]:
            raise ValueError("锁定权重失败")
        lock[arm] = dict(
            best_sha256=sha(best),
            history_sha256=sha(out / arm / "history.json"),
            eligible=eligible(base, item["metrics"]),
            score=score(item["metrics"]),
        )
    write_json(out / "locked.json", lock)
    print("locked matched round", idx + 1, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=OUT)
    run(parser.parse_args().out)
