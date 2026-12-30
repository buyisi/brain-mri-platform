"""在未参与训练和选模的新患者上，比较多类别模型与固定的网页 2D 模型。"""

import argparse
import csv
from pathlib import Path
import SimpleITK as sitk
import torch
from training.multiclass_data import OUT, PARENT, PREV, TEST, register
from training.expanded import discover, RAW, ROOT, read, sha, write_json
from training.multiclass import predict
from training.multiclass_predict import load_model
from .context_v2 import paired_inputs
from .context_v3 import new_rows
from .expanded import paired_change
from .multiclass_metrics import REGIONS, evaluate, summarize


def verify(out, scans):
    lock = read(out / "locked.json")
    spec = read(out / "split.json")
    if (
        spec != register(scans)
        or lock["threshold"] != 0.5
        or lock["base_sha256"] != spec["base_sha256"]
        or lock["best_sha256"] != sha(out / "best.pt")
        or any(
            lock["inputs"][k] != sha(out / (k + ".json"))
            for k in ("split", "prepared", "config", "history")
        )
    ):
        raise ValueError("权重、配置或患者划分变更")
    val = [r for r in spec["cases"] if r["split"] == "val"]
    hist = read(out / "history.json")
    if len(hist) != read(out / "config.json")["epochs"]:
        raise ValueError("训练轮数不完整")
    for step, item in enumerate(hist, 1):
        records = read(out / f"validation-{step}.json")
        if (
            item["epoch"] != step
            or len(records) != len(val)
            or any(any(a[k] != v for k, v in b.items()) for a, b in zip(records, val))
            or any(item[k] != v for k, v in summarize(records).items())
        ):
            raise ValueError("验证组或指标不一致")
    best = max(hist, key=lambda r: r["score"])
    if best["epoch"] != lock["epoch"] or best["score"] != lock["score"]:
        raise ValueError("选模结果无法复现")
    rows = new_rows(spec["cases"], read(PREV / "split.json")["cases"])
    if len(rows) != TEST:
        raise ValueError("独立测试人数异常")
    return lock, spec, rows


def export(out, lock, results):
    summary = summarize(results)
    changes = {
        key: paired_change(results, "web", key)
        for key in ("dice", "precision", "recall", "small_recall", "empty_fp_rate", "severe_rate")
    }
    with (out / "comparison.csv").open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f)
        items = ("dice", "reference", "predicted", "tp", "fp", "fn")
        w.writerow(["case", "split", "web_WT_dice"] + [key + "_" + k for key in REGIONS for k in items])
        for r in results:
            w.writerow(
                [r["case"], r["split"], r["web"]["dice"]]
                + [r["regions"][key][k] for key in REGIONS for k in items]
            )
    write_json(
        out / "comparison.json", dict(locked=lock, summary=summary, changes=changes, results=results)
    )
    print("test", summary["regions"], "WT gain", changes["dice"], flush=True)


def audit(out, model, device, byname, lock, spec):
    # 预先讨论过的三个病例只列入历史复查。
    prior = {r["case"]: r for r in read(PARENT / "audit.json")["results"]}
    rows = [r for r in spec["cases"] if r["case"] in prior]
    if len(rows) != len(prior) or any(r["split"] != "reserved" for r in rows):
        raise ValueError("复查病例必须与训练、验证、新测试组完全隔离")
    result = []
    for row, data in paired_inputs(rows, byname):
        pred, base = predict(model, data["images"], device)
        item = evaluate(row, data["labels"], pred, base)
        if item["web"] != prior[row["case"]]["web"]:
            raise ValueError("历史网页基线与原结果不一致")
        result.append(item)
    write_json(out / "audit.json", dict(locked=lock, results=result))
    print("audit", len(result), flush=True)


def compare(out):
    torch.set_num_threads(4)
    sitk.ProcessObject.SetGlobalDefaultNumberOfThreads(2)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    scans = discover(RAW)
    byname = {s.name: s for s in scans}
    lock, spec, rows = verify(out, scans)
    model = load_model(out, device)
    original = torch.load(ROOT / spec["base"], map_location="cpu", weights_only=True)["state_dict"]
    if any(not torch.equal(original[k], v.cpu()) for k, v in model.binary.state_dict().items()):
        raise ValueError("嵌入的 2D 网络与网页基线权重不一致")
    checkpoint = out / "test-progress.json"
    state = read(checkpoint) if checkpoint.exists() else dict(locked=lock, results=[])
    results = state["results"]
    if (
        state["locked"] != lock
        or len(results) > len(rows)
        or any(any(entry[k] != v for k, v in row.items()) for entry, row in zip(results, rows))
    ):
        raise ValueError("测试进度与锁定结果不匹配")
    if len(results) < len(rows):
        for row, data in paired_inputs(rows[len(results) :], byname):
            pred, base = predict(model, data["images"], device)
            results.append(evaluate(row, data["labels"], pred, base))
            if len(results) % 5 == 0 or len(results) == len(rows):
                write_json(checkpoint, state)
                print("scored", len(results), "/", len(rows), flush=True)
    export(out, lock, results)
    audit(out, model, device, byname, lock, spec)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=OUT)
    compare(parser.parse_args().out)
