"""只执行预先确定的两种方案，保存测试结果，供重算和离线报告使用。"""

import csv

import numpy as np

from .metrics import analyze, pooled
from .protocol import load_case, save_json

VARIANTS = ("baseline", "selected")


def save_csv(path, rows):
    with path.open("w", encoding="utf-8-sig", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def aggregate(cases, variant):
    """重叠指标合并计数，距离先逐组计算，再求有定义的病例均值。"""
    rows = [case[variant]["metrics"] for case in cases]
    result = pooled(rows)
    valid = [r for r in rows if r["hd_mm"] is not None]
    result["valid_distances"] = len(valid)
    for key in ("hd_mm", "hd95_mm"):
        result[key] = sum(r[key] for r in valid) / len(valid) if valid else None
    return result


def evaluate(exp, out):
    plan = exp.locked_plan(out)
    rows = exp.splits["test"]
    cases, table, slices = [], [], []
    for index, row in enumerate(rows, start=1):
        x, y, z = load_case(exp.data, row, "test", exp.cfg["size"])
        prob = exp.predict(x)
        del x
        name = f"test-{index:03d}"
        masks = {k: prob >= plan[k] for k in VARIANTS}
        case = dict(name=name, z=z.tolist(), spacing_xyz=row["lps_grid"]["spacing_xyz"])
        for key, mask in masks.items():
            case[key] = analyze(mask, y, z, row)
            table.append(dict(case=name, variant=key, threshold=plan[key], **case[key]["metrics"]))
            for layer, score in zip(z, case[key]["layers"]):
                slices.append(dict(case=name, z=int(layer), variant=key, threshold=plan[key], **score))
        # 只写入忽略版本控制的本地输出目录。报告可从这两份掩码重建，无需再次推理。
        np.savez_compressed(out / f"{name}.npz", z_index=z, **masks)
        cases.append(case)
        print(f"Evaluated {name}, {len(z)} slices", flush=True)
    overall = {k: aggregate(cases, k) for k in VARIANTS}
    result = dict(plan=plan, test=exp.summary["splits"]["test"], size=exp.cfg["size"],
                  overall=overall, cases=cases)
    save_csv(out / "metrics.csv", table)
    save_csv(out / "slices.csv", slices)
    save_csv(out / "validation.csv", plan["curve"])
    save_json(out / "results.json", result)
    for k in VARIANTS:
        print(k, plan[k], overall[k])
    return result
