"""锁定等轮次的两组 2.5D 模型后，在全新患者上一次性配对评估。"""

import argparse
import csv
from pathlib import Path
import SimpleITK as sitk
import torch
from training.context import predict_context
from training.context_v3_data import OUT, START, PARENT, COUNT, register
from training.expanded import discover, RAW, read, sha, write_json
from training.finetune import predict
from training.web_weights import resolve_weights
from training.train_context_v3 import matched_round, ARMS, eligible, score
from .context_v2 import paired_inputs
from .context_v3_metrics import metrics, aggregate, EXTRA, FIELDS
from .expanded import load, paired_change


def new_rows(rows, old):
    known = {r["patient"] for r in old} | {r["patient"] for r in rows if r["split"] != "test"}
    tests = [r for r in rows if r["split"] == "test"]
    for r in tests:
        if r["patient"] in known:
            raise ValueError("测试集存在重复患者或混入历史病例")
        known.add(r["patient"])
    return tests


def verify(out, scans):
    lock = read(out / "locked.json")
    cfg = read(out / "config.json")
    spec = read(out / "split.json")
    if (
        lock["threshold"] != 0.5
        or cfg["threshold"] != 0.5
        or lock["config_sha256"] != sha(out / "config.json")
        or lock["baseline_sha256"] != sha(out / "baseline.json")
        or spec != register(scans)
        or lock["base_sha256"] != sha(START)
        or lock["web_sha256"] != sha(resolve_weights())
        or cfg["base_sha256"] != sha(START)
        or any(
            sha(out / (f + ".json")) != cfg["inputs"][f]
            for f in ("mining", "sampling", "prepared", "split")
        )
    ):
        raise ValueError("数据、配置或权重与锁定记录不同")
    paths = dict(web=resolve_weights(), v2=START)
    histories = []
    base = read(out / "baseline.json")
    for arm in ARMS:
        path = out / arm / "best.pt"
        history = read(out / arm / "history.json")
        item = history[lock["round"] - 1]
        if (
            len(history) != cfg["epochs"]
            or sha(out / arm / "history.json") != lock[arm]["history_sha256"]
            or sha(path) != lock[arm]["best_sha256"]
            or item["sha256"] != sha(path)
            or item["config_sha256"] != lock["config_sha256"]
            or lock[arm]["eligible"] != eligible(base, item["metrics"])
            or lock[arm]["score"] != score(item["metrics"])
        ):
            raise ValueError("对照或挖掘权重、验证记录不匹配")
        histories.append(history)
        paths[arm] = path
    if matched_round(base, histories) + 1 != lock["round"]:
        raise ValueError("验证选择不可复现")
    rows = new_rows(spec["cases"], read(PARENT / "split.json")["cases"])
    if len(rows) != COUNT:
        raise ValueError("测试样本数量异常")
    return lock, paths, rows


def transitions(truth, masks):
    # 对齐同一患者、同一层，分开统计改善和新出现的严重漏分。
    from training.sampling import SMALL

    area = truth.sum(axis=(1, 2))
    severe = {
        key: (area >= SMALL) & (2 * (truth & mask).sum(axis=(1, 2)) < area)
        for key, mask in masks.items()
    }
    dest = severe["candidate"]
    return {
        key: dict(
            recovered=int((prev & ~dest).sum()),
            new=int((~prev & dest).sum()),
            persistent=int((prev & dest).sum()),
        )
        for key, prev in severe.items()
        if key != "candidate"
    }


def score_case(row, data, models, device):
    x, z, y = data["images"], data["z_index"], data["mask"].astype(bool)
    result = dict(row)
    masks = {}
    for key, model in models.items():
        mask = predict(model, x, device) if key == "web" else predict_context(model, x, z, device)
        result[key] = metrics(y, mask)
        masks[key] = mask
    result["transitions"] = transitions(y, masks)
    return result


def audit(out, lock, models, device, scans):
    # 只复查先前已讨论的旧例，禁止混入本轮测试统计。
    names = {"BraTS-GLI-00002-000", "BraTS-GLI-00009-001", "BraTS-GLI-00331-000"}
    old = read(PARENT / "comparison.json")["results"]
    prior = {r["case"]: r for r in old if r["case"] in names}
    rows = [r for r in read(out / "split.json")["cases"] if r["case"] in names]
    if len(rows) != len(names) or set(prior) != names or any(r["split"] != "reserved" for r in rows):
        raise ValueError("复查组与训练、验证或新测试组未隔离")
    checks = []
    for row, data in paired_inputs(rows, {s.name: s for s in scans}):
        r = score_case(row, data, models, device)
        for key, original in [("v2", "candidate"), ("web", "web")]:
            expected = prior[row["case"]][original]
            if any(r[key][m] != v for m, v in expected.items()):
                raise ValueError("历史标注或起点结果不同，请核查输入")
        checks.append(r)
    write_json(out / "audit.json", dict(locked=lock, results=checks))
    print("historical cases checked", len(checks))


def compare(out):
    scans = discover(RAW)
    lock, paths, rows = verify(out, scans)
    sitk.ProcessObject.SetGlobalDefaultNumberOfThreads(2)
    torch.set_num_threads(4)
    device = torch.device("cuda")
    models = {k: load(v, device) for k, v in paths.items()}
    # 只保存逐例统计，异常中断后按锁定的权重、患者和阈值恢复。
    progress = out / "test-progress.json"
    prior = read(progress) if progress.exists() else dict(locked=lock, results=[])
    results = prior["results"]
    if (
        prior["locked"] != lock
        or len(results) > len(rows)
        or any(any(r[k] != v for k, v in row.items()) for r, row in zip(results, rows))
    ):
        raise ValueError("已有测试进度与锁定实验不符")
    if len(results) < len(rows):
        for row, data in paired_inputs(rows[len(results) :], {s.name: s for s in scans}):
            results.append(score_case(row, data, models, device))
            if len(results) % 5 == 0 or len(results) == len(rows):
                write_json(progress, prior)
                print("scored", len(results), "/", len(rows), flush=True)
    summary = aggregate(results, paths)
    changes = {
        k: {m: paired_change(results, k, m) for m in FIELDS + EXTRA} for k in ("web", "v2", "control")
    }
    fields = FIELDS + EXTRA + ("large_slices", "severe_slices", "missed_slices")
    with (out / "comparison.csv").open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.writer(f)
        writer.writerow(["case", "split"] + [k + "_" + m for k in paths for m in fields])
        for r in results:
            writer.writerow([r["case"], r["split"]] + [r[k][m] for k in paths for m in fields])
    write_json(
        out / "comparison.json",
        dict(
            locked=lock,
            threshold=0.5,
            patients=len(rows),
            summary=summary,
            changes=changes,
            results=results,
        ),
    )
    print(
        {
            k: {f: v[f] for f in ("dice", "severe_rate", "severe_slices", "empty_fp_rate")}
            for k, v in summary.items()
        }
    )
    print("vs control", changes["control"]["dice"], flush=True)
    audit(out, lock, models, device, scans)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=OUT)
    compare(parser.parse_args().out)
