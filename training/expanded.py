"""在原有患者划分之外抽取真实 GLI 检查。先登记测试编号，锁定模型后才能跑测试。"""
import argparse
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import random

import numpy as np
from preprocessing.pipeline import discover, convert

ROOT = Path("outputs")
RAW = Path("archive/ASNR-MICCAI-BraTS2023-GLI-Challenge-TrainingData")
BASE = ROOT / "step4/best.pt"
OUT = ROOT / "expanded-v1"


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_json(path, data):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    tmp.replace(path)


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def plan(cases, previous, audit, seed=20261229, extra=(96, 15, 24)):
    by_name = {c.name: c for c in cases}
    groups = defaultdict(list)
    for case in cases:
        if case.scheme != "gli":
            raise ValueError("请提供 GLI 数据集")
        groups[case.patient].append(case.name)
    owners, rows = {}, []

    def add(name, split):
        p = by_name[name].patient
        if owners.setdefault(p, split) != split:
            raise ValueError("同一患者不能出现在不同集合")
        rows.append(dict(case=name, patient=p, split=split))

    for row in previous:
        if row["patient"] != by_name[row["case"]].patient:
            raise ValueError("原始患者编号不符")
        add(row["case"], "original_test" if row["split"] == "test" else row["split"])
    for name in audit:
        add(name, "audit")
    rng = random.Random(seed)
    pool = sorted(set(groups) - owners.keys())
    rng.shuffle(pool)
    if len(pool) < sum(extra):
        raise ValueError("未使用的患者不足")
    for split, count in zip(("train", "val", "test"), extra):
        for _ in range(count):
            patient = pool.pop()
            add(rng.choice(sorted(groups[patient])), split)
    return rows


def prepare(out, audit):
    old = ROOT / "step3/manifest.json"
    if (read(old)["synthetic"] or not read(ROOT / "step3/summary.json")["verified"]
            or sha(old) != read(ROOT / "step4/config.json")["manifest_sha256"]):
        raise ValueError("原始训练清单与第 4 步记录不一致")
    cases = discover(RAW)
    rows = plan(cases, read(old)["cases"], audit)
    spec = dict(base_sha256=sha(BASE), original_manifest=sha(old), cases=rows)
    prepare_cache(out, cases, spec)


def prepare_cache(out, cases, spec, workers=1, *, slice_stats=False, keep_z=False):
    by_name = {c.name: c for c in cases}
    out.mkdir(parents=True, exist_ok=True)
    cache = out / "cache"
    cache.mkdir(exist_ok=True)
    split_file = out / "split.json"
    if split_file.exists() and read(split_file) != spec:
        raise ValueError("划分或权重不一致，请指定新的实验目录")
    write_json(split_file, spec)
    def prepare_scan(row):
        name = row["case"]
        data = cache / (name + ".npy")
        info = cache / (name + ".json")
        need_stats = slice_stats and row["split"] == "train"
        if (not (info.exists() and data.exists()) or (need_stats and "area" not in read(info))
                or (keep_z and "z" not in read(info))):
            arrays, meta = convert(by_name[name], 224)
            # FP16 与推理服务输入一致。掩码仅供损失和评价，网络只能看到前四个通道。
            pack = np.empty((len(arrays["mask"]), 5, 224, 224), dtype=np.float16)
            pack[:, :4] = arrays["images"]
            pack[:, 4] = arrays["mask"]
            if not np.isfinite(pack).all() or not meta["foreground"]:
                raise ValueError(f"{name} 数据异常")
            np.save(data, pack)
            counts = {key: meta[key] for key in ("slices", "positive", "foreground")}
            if keep_z:
                counts["z"] = arrays["z_index"].tolist()
            if need_stats:
                counts.update(area=arrays["mask"].sum(axis=(1, 2)).tolist(),
                              z=arrays["z_index"].tolist())
            write_json(info, counts)
            del arrays, pack
        return {**row, **read(info)}

    records = []
    selected = [r for r in spec["cases"] if r["split"] in ("train", "val")]
    if len(set(r["case"] for r in selected)) != len(selected):
        raise ValueError("训练清单存在重复检查")
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for record in pool.map(prepare_scan, selected):
            records.append(record)
            if len(records) % 10 == 0:
                print(f"Prepared {len(records)}/{len(selected)} scans", flush=True)
    write_json(out / "prepared.json", dict(split_sha256=sha(split_file), cases=records))
    print("Preparation complete", len(records), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=OUT)
    parser.add_argument("--audit", nargs="+", required=True)
    args = parser.parse_args()
    prepare(args.out, args.audit)
