"""固定 2D 与 2.5D V3 的概率权重，逐人配对评估并单独复查旧例。"""

import argparse
import csv
from pathlib import Path
from training.expanded import RAW, discover, read, sha, write_json
from training.probability_fusion import blend, load_fusion, probabilities, THRESHOLD
from .context_v2 import paired_inputs
from .context_v3 import transitions
from .context_v3_metrics import metrics, aggregate, EXTRA, FIELDS
from .expanded import paired_change
from .select_fusion import OUT, PARENT, GRID, TEST, label, register, configure, decision

KEYS = ("web", "v3", "candidate")
FIELDS_CSV = FIELDS + EXTRA + ("large_slices", "severe_slices", "missed_slices")


def verify(out, scans):
    spec = read(out / "split.json")
    val = read(out / "validation.json")
    lock = read(out / "locked.json")
    if spec != register(scans):
        raise ValueError("模型、患者分组或候选集合已变更")
    val_rows = [r for r in spec["cases"] if r["split"] == "val"]
    if len(val_rows) != len(val["results"]) or any(
        any(row[k] != v for k, v in expected.items()) for row, expected in zip(val["results"], val_rows)
    ):
        raise ValueError("未严格按验证名单选融合比例")
    summary = aggregate(val["results"], ["web", *[label(p) for p in GRID], "v3"])
    if summary != val["summary"] or lock != decision(
        spec, summary, sha(out / "split.json"), sha(out / "validation.json")
    ):
        raise ValueError("融合比例或验证评分与锁定结果不一致")
    return lock, [r for r in spec["cases"] if r["split"] == "test"]


def evaluate(row, data, models, device):
    web, v3, weight = models
    a, b = probabilities(web, v3, data["images"], data["z_index"], device)
    masks = dict(web=a >= THRESHOLD, v3=b >= THRESHOLD, candidate=blend(a, b, weight) >= THRESHOLD)
    y = data["mask"].astype(bool)
    result = dict(row, **{k: metrics(y, v) for k, v in masks.items()})
    result["transitions"] = transitions(y, masks)
    return result


def audit(out, by_name, models, device, lock):
    prior = read(PARENT / "audit.json")
    if prior["locked"] != read(PARENT / "locked.json"):
        raise ValueError("历史模型记录不一致")
    old = {r["case"]: r for r in prior["results"]}
    rows = [r for r in read(out / "split.json")["cases"] if r["case"] in old]
    if len(rows) != len(old) or any(r["split"] != "reserved" for r in rows):
        raise ValueError("历史复查组未隔离")
    results = []
    for row, data in paired_inputs(rows, by_name):
        result = evaluate(row, data, models, device)
        ref = old[row["case"]]
        if result["web"] != ref["web"] or result["v3"] != ref["candidate"]:
            raise ValueError("历史案例单模型评分不一致")
        results.append(result)
    write_json(out / "audit.json", dict(locked=lock, results=results))


def export(out, lock, results):
    if len(results) != TEST or len({r["patient"] for r in results}) != TEST:
        raise ValueError("测试清单不完整")
    summary = aggregate(results, KEYS)
    changes = {k: {f: paired_change(results, k, f) for f in FIELDS + EXTRA} for k in KEYS[:2]}
    with (out / "comparison.csv").open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["case", "split"] + [k + "_" + m for k in KEYS for m in FIELDS_CSV])
        for row in results:
            writer.writerow([row["case"], row["split"]] + [row[k][m] for k in KEYS for m in FIELDS_CSV])
    write_json(
        out / "comparison.json",
        dict(
            locked=lock,
            patients=len(results),
            threshold=THRESHOLD,
            summary=summary,
            changes=changes,
            results=results,
        ),
    )
    print("Mean Dice", {k: v["dice"] for k, v in summary.items()}, flush=True)
    print("vs 2D", changes["web"]["dice"], flush=True)


def compare(out):
    device = configure()
    scans = discover(RAW)
    lock, rows = verify(out, scans)
    models = load_fusion(out / "locked.json", device)
    by_name = {s.name: s for s in scans}
    progress = out / "test-progress.json"
    saved = read(progress) if progress.exists() else dict(locked=lock, results=[])
    results = saved["results"]
    if (
        saved["locked"] != lock
        or len(results) > len(rows)
        or any(any(entry[k] != v for k, v in row.items()) for entry, row in zip(results, rows))
    ):
        raise ValueError("测试进度与锁定方案不符")
    if len(results) < len(rows):
        for row, data in paired_inputs(rows[len(results) :], by_name):
            results.append(evaluate(row, data, models, device))
            if len(results) % 5 == 0 or len(results) == len(rows):
                write_json(progress, saved)
                print("scored", len(results), "/", len(rows), flush=True)
    export(out, lock, results)
    audit(out, by_name, models, device, lock)
    print("historical cases verified", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=OUT)
    compare(parser.parse_args().out)
