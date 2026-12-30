"""回读 NPZ 和切片表，核对划分、坐标、归一化和类别权重。"""
from collections import defaultdict
import csv
import json

import numpy as np

from .pipeline import CHANNELS, discover, read_volume, split_cases


def require(condition, message):
    if not condition:
        raise ValueError("数据核对失败：" + message)


def validate(root, out):
    index = json.loads((out / "manifest.json").read_text(encoding="utf8"))
    require(tuple(index["channels"]) == CHANNELS, "通道顺序错误")
    selected = split_cases(discover(root), index["seed"], index["limit"])
    records = index["cases"]
    require(len(records) == len(selected) > 0, "检查组数不一致")
    with (out / "slices.csv").open(encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    table = defaultdict(list)
    for row in rows:
        table[row["case"]].append(row)
    require(len(table) == len(records), "切片表的检查数不符")

    patients = {}
    mass = [0., 0.]
    splits = {}
    for (case, split), r in zip(selected, records):
        require(case.name == r["case"] and case.patient == r["patient"] and split == r["split"],
                "固定种子重建的划分不同")
        require(patients.setdefault(case.patient, split) == split, "同一患者跨集合")
        with np.load(out / r["file"], allow_pickle=False) as data:
            images, mask, labels, z = (data[k] for k in ("images","mask","labels","z_index"))
        n, size = r["slices"], r["size"]
        require(images.shape == (n,4,size,size) and images.dtype == np.float32, "影像形状或类型错误")
        require(mask.shape == labels.shape == (n,size,size) and mask.dtype == labels.dtype == np.uint8,
                "标签形状或类型错误")
        require(np.isfinite(images).all() and np.array_equal(labels > 0, mask), "灰度异常或二值掩码错误")
        require(z.shape == (n,) and (np.diff(z)>0).all() and z[0]>=0 and z[-1]<r["source_slices"],
                "原始层号错误")
        # 用全局坐标回投标签，独立核对切片号和偏移量，避免只比对像素总数。
        _, _, original = read_volume(case.files["seg"])
        iz, iy, ix = np.nonzero(labels)
        y, x = iy + r["top"], ix + r["left"]
        require(len(iz) == np.count_nonzero(original) == r["foreground"], "前景体素丢失")
        require(np.all((0 <= y) & (y < original.shape[1]) & (0 <= x) & (x < original.shape[2])),
                "标签位置越界")
        require(np.array_equal(original[z[iz], y, x], labels[iz,iy,ix]), "原始标签和训练标签位置不同")
        for channel, key in enumerate(CHANNELS):
            v = images[:,channel]
            count = r["stats"][key]["nonzero"]
            require(count and abs(v.sum(dtype=np.float64) / count) < 1e-4 and
                    abs(np.square(v).sum(dtype=np.float64)/count-1) < 1e-4, f"{key} 的标准化异常")
        entries = table[case.name]
        positive = mask.sum(axis=(1,2))
        require(len(entries) == n and np.count_nonzero(positive) == r["positive"], "切片统计有误")
        for j, entry in enumerate(entries):
            require(entry["split"] == split and entry["patient"] == case.patient and entry["file"] == r["file"]
                    and int(entry["index"]) == j and int(entry["z"]) == z[j]
                    and int(entry["foreground"]) == positive[j], "切片索引与 NPZ 不一致")
            if split == "train":
                weight = float(entry["weight"])
                require(np.isfinite(weight) and weight > 0, "训练权重异常")
                mass[int(positive[j] > 0)] += weight
            else:
                require(entry["weight"] == "", "评估集不应有采样权重")
        totals = splits.setdefault(split, dict(patients=0, cases=0, slices=0, positive=0,
                                               foreground=0, pixels=0, removed=0))
        totals["cases"] += 1
        for k in ("slices", "positive", "foreground", "pixels"):
            totals[k] += r[k]
        totals["removed"] += r["source_slices"] - n
        del images, v

    if min(mass)>0:
        require(np.isclose(mass[0],mass[1]), "训练集两类切片的采样权重总和不一致")
    for split, totals in splits.items():
        totals["patients"] = sum(group == split for group in patients.values())
        totals["foreground_fraction"] = totals["foreground"]/totals["pixels"]
    result = dict(verified=True, synthetic=index["synthetic"], seed=index["seed"],
                  patients=len(patients), cases=len(records), slices=len(rows), splits=splits)
    # 只用训练集估算像素权重。平方根用于缓和稀少类别的权重放大，不自动叠加切片重采样。
    train = splits.get("train")
    if train and 0 < train["foreground"] < train["pixels"]:
        ratio = (train["pixels"] - train["foreground"]) / train["foreground"]
        result["pixel_weights"] = dict(background=1.0, foreground=round(ratio**0.5, 6),
                                       source="train", rule="sqrt(background/foreground)")
    report = out / "summary.json"
    report.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf8")
    return result
