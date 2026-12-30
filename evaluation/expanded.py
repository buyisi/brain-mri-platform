"""锁定候选模型后，在全新测试患者、历史测试及指定复查病例上配对比较。"""
import argparse
import csv
from pathlib import Path

import numpy as np
import torch

from preprocessing.pipeline import discover, convert
from training.expanded import RAW, BASE, OUT, read, write_json, sha
from training.finetune import predict
from training.model import UNet2D
from training.sampling import RADIUS
from .metrics import analyze


def baseline(out):
    spec = read(out / "split.json")
    if "parent_split" not in spec:
        return BASE
    if "parent_round" in spec:
        if spec.get("experiment") == "hard-negative":
            from training.sampling_data import OUT as parent_dir
        else:
            from training.scale_data import RUN as parent_dir
        remap = {"test": "previous_test", "previous_test": "legacy_test"}
    else:
        parent_dir = OUT
        remap = {"test": "previous_test"}
    if sha(parent_dir / "split.json") != spec["parent_split"]:
        raise ValueError("上一版分组清单已变更")
    parent = read(parent_dir / "split.json")
    roles = {r["case"]: (r["patient"], r["split"]) for r in spec["cases"]}
    for row in parent["cases"]:
        split = remap.get(row["split"], row["split"])
        if roles.get(row["case"]) != (row["patient"], split):
            raise ValueError("原有患者划分被修改")
    return parent_dir / "best.pt"


def verify(out):
    lock = read(out / "locked.json")
    spec = read(out / "split.json")
    if (lock["best_sha256"] != sha(out / "best.pt") or lock["split_sha256"] != sha(out / "split.json")
            or lock["config_sha256"] != sha(out / "config.json") or spec["base_sha256"] != sha(baseline(out))):
        raise ValueError("实验权重、配置或患者划分已变动")
    if "parent_round" in spec:
        ref = lock["control"]
        if (ref["best_sha256"] != sha(out/"control/best.pt")
                or ref["config_sha256"] != sha(out/"control/config.json")
                or lock["plan_sha256"] != sha(out/"sampling.json")
                or ref["split_sha256"] != lock["split_sha256"]):
            raise ValueError("配对对照模型或采样计划已变动")
        a, b = read(out/"config.json"), read(out/"control/config.json")
        mining = spec.get("experiment") == "hard-negative"
        if mining:
            from training.hard_negatives import checked_rows, paired_plan
            if lock["mining_sha256"] != sha(out / "mining.json"):
                raise ValueError("阴性挖掘记录已变动")
            records = read(out / "mining.json")
            train, _ = checked_rows(out)
            if (records["weights_sha256"] != spec["base_sha256"] or records["threshold"] != .5
                    or records["prepared_sha256"] != sha(out / "prepared.json")
                    or paired_plan(train, records)[2] != read(out / "sampling.json")):
                raise ValueError("无法从训练集重建误报层抽样记录")
        strategies = ("hard-negative", "stratified-control") if mining else ("stratified", "uniform")
        start = baseline(out) if mining else baseline(out).parent/"full.pt"
        if ((a.pop("sampling"), b.pop("sampling")) != strategies or a != b
                or sha(start) != a["base_sha256"] or a["threshold"] != .5):
            raise ValueError("两组起点或训练条件不一致")
    used = {r["patient"] for r in spec["cases"] if r["split"] in ("train", "val", "legacy_test")}
    rows = [r for r in spec["cases"] if r["split"] in ("test", "original_test", "audit", "previous_test")]
    for row in rows:
        if row["patient"] in used:
            raise ValueError("重复患者或训练、测试患者重叠")
        used.add(row["patient"])
    return rows


def paired_change(rows, reference, key):
    values = np.array([r["candidate"][key] - r[reference][key] for r in rows
                       if r["candidate"][key] is not None and r[reference][key] is not None])
    if not len(values):
        return None
    means = np.random.default_rng(42).choice(values, (10000, len(values))).mean(axis=1)
    return dict(patients=len(values), delta=float(values.mean()),
                lower=int((values < 0).sum()), higher=int((values > 0).sum()),
                same=int((values == 0).sum()), bootstrap95=np.quantile(means, [.025, .975]).tolist())


def summarize(rows, reference="base"):
    """先逐人配对，再对患者重采样。独立测试患者不与曾查看过的病例合并。"""
    delta = np.array([r["candidate"]["dice"] - r[reference]["dice"] for r in rows])
    bootstrap = np.random.default_rng(42).choice(delta, (10000, len(rows))).mean(axis=1)
    summary = dict(patients=len(rows), improved=int((delta > 0).sum()), worse=int((delta < 0).sum()),
                   mean_gain=float(delta.mean()), bootstrap95=np.quantile(bootstrap, [.025, .975]).tolist())
    if "empty_fp_slices" in rows[0]["candidate"]:
        summary["changes"] = {k: paired_change(rows, reference, k)
                              for k in ("empty_fp_rate", "small_recall", "small_dice", "precision",
                                        "near_fp_rate", "far_fp_rate") if k in rows[0]["candidate"]}
    for variant in (reference, "candidate"):
        summary[variant] = {}
        fields = ["dice", "iou", "recall", "precision", "hd95_mm", "small_recall"]
        if "empty_fp_rate" in rows[0][variant]:
            fields += ["small_dice", "small_precision", "empty_fp_rate"]
        if "empty_fp_slices" in rows[0][variant]:
            fields += [k for k in ("near_fp_rate", "far_fp_rate") if k in rows[0][variant]]
            summary[variant].update({k: sum(r[variant][k] for r in rows)
                                     for k in ("empty_slices", "empty_fp_slices", "empty_fp_voxels")})
        for key in fields:
            data = [r[variant][key] for r in rows if r[variant][key] is not None]
            summary[variant][key] = float(np.mean(data)) if data else None
            summary[variant][key+"_n"] = len(data)
        summary[variant]["median_dice"] = float(np.median([r[variant]["dice"] for r in rows]))
    return summary


def sampling_metrics(groups):
    small, empty = groups["small"], groups["empty"]
    return dict(small_dice=small["dice"] if small["slices"] else None,
                small_precision=small["precision"] if small["slices"] else None,
                empty_fp_rate=empty["false_alarm_slices"] / empty["slices"] if empty["slices"] else None)


def empty_metrics(stats, z):
    """根据真实层号分开报告紧邻阳性层和其他空白层的误报。"""
    empty = stats["groups"]["empty"]
    pos = np.array([x["tp"] + x["fn"] > 0 for x in stats["layers"]])
    alarm = np.array([x["fp"] > 0 for x in stats["layers"]])
    z = np.asarray(z, dtype=int)
    near = (np.abs(z[:, None] - z[pos][None, :]) <= RADIUS).any(axis=1)
    def rate(group):
        return float(alarm[group].mean()) if group.any() else None
    return dict(empty_slices=empty["slices"], empty_fp_slices=empty["false_alarm_slices"],
                empty_fp_voxels=empty["fp"], near_fp_rate=rate(~pos & near), far_fp_rate=rate(~pos & ~near))


def load(path, device):
    ckpt = torch.load(path, map_location="cpu", weights_only=True)
    config = ckpt["config"]
    if config["threshold"] != .5 or config["channels"] != ["t1", "t1ce", "t2", "flair"]:
        raise ValueError("只比较相同通道顺序、阈值为 0.50 的权重")
    net = UNet2D(**config["model"])
    net.load_state_dict(ckpt["state_dict"])
    return net.to(device, memory_format=torch.channels_last).eval()


def compare(out):
    rows = verify(out)
    cases = {c.name: c for c in discover(RAW)}
    torch.set_num_threads(4)
    device = torch.device("cuda")
    models = dict(base=load(baseline(out), device), candidate=load(out / "best.pt", device))
    mining = "mining_sha256" in read(out / "locked.json")
    if "control" in read(out/"locked.json"):
        models["control"] = load(out/"control/best.pt", device)
    results = []
    for row in rows:
        case = cases[row["case"]]
        if case.patient != row["patient"]:
            raise ValueError("患者与清单不一致")
        arrays, meta = convert(case, 224)
        truth, z = arrays["mask"].astype(bool), arrays["z_index"]
        if not truth.any():
            raise ValueError(f"{case.name} 真值为空")
        result = dict(**row, target=int(truth.sum()))
        masks = {}
        for key, model in models.items():
            masks[key] = pred = predict(model, arrays["images"], device)
            stats = analyze(pred, truth, z, meta)
            result[key] = {**stats["metrics"], "small_recall": stats["groups"]["small"]["recall"]}
            if "control" in models:
                result[key].update(sampling_metrics(stats["groups"]))
            if mining:
                result[key].update(empty_metrics(stats, z))
        if row["split"] == "audit":
            np.savez_compressed(out / (case.name + ".npz"), z=z, reference=truth, **masks)
        results.append(result)
        print(row["split"], case.name, *(round(result[k]["dice"], 4) for k in models), flush=True)
        del arrays
    test = [r for r in results if r["split"] == "test"]
    report = dict(threshold=0.50, locked=read(out / "locked.json"), test=summarize(test), results=results)
    previous = [r for r in results if r["split"] == "previous_test"]
    if previous:
        report["previous_test"] = summarize(previous)
    if "control" in models:
        report["sampling"] = read(out/"sampling.json")
        if mining:
            report["experiment"] = "hard-negative"
            report["sampling"].pop("changes")
        report["paired"] = summarize(test, "control")
        report["previous_paired"] = summarize(previous, "control")
    with (out / "comparison.csv").open("w", newline="", encoding="utf-8-sig") as handle:
        for i, row in enumerate(results):
            values = {k: row[k] for k in ("case", "split", "target")}
            for key in models:
                values.update({key+"_"+k: v for k, v in row[key].items()})
            values["delta_dice"] = row["candidate"]["dice"] - row["base"]["dice"]
            if "control" in models:
                values["sampling_delta_dice"] = row["candidate"]["dice"] - row["control"]["dice"]
            if mining:
                for k in ("empty_fp_rate", "small_recall"):
                    a, b = row["control"][k], row["candidate"][k]
                    values["sampling_delta_"+k] = None if a is None or b is None else b - a
            if not i:
                writer = csv.DictWriter(handle, fieldnames=values.keys())
                writer.writeheader()
            writer.writerow(values)
    write_json(out / "comparison.json", report)
    print(report["test"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=OUT)
    compare(parser.parse_args().out)
