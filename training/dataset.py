"""只从第 3 步已验证的清单中读取训练、验证数据。"""

import json
from pathlib import Path

import numpy as np
import torch

CHANNELS = ["t1", "t1ce", "t2", "flair"]


def read_manifest(root):
    root = Path(root)
    manifest = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
    summary = json.loads((root / "summary.json").read_text(encoding="utf-8"))
    if (summary.get("verified") is not True or manifest["synthetic"] or summary["synthetic"]
            or summary["seed"] != manifest["seed"]):
        raise ValueError("需要第 3 步验证通过的真实数据和配套摘要")
    if manifest["channels"] != CHANNELS or manifest["task"] != "whole tumor (label > 0)":
        raise ValueError("需要 T1、T1ce、T2、FLAIR 四通道和全肿瘤二值目标")
    owners, paths = {}, set()
    splits = {"train": [], "val": []}
    for row in manifest["cases"]:
        split, patient = row["split"], row["patient"]
        if split not in {"train", "val", "test"} or not patient:
            raise ValueError("缺失患者编号或集合名称无效")
        if owners.setdefault(patient, split) != split:
            raise ValueError("同一患者跨集合，停止训练")
        # 测试集只检查分组信息，不打开其病例文件。
        if split not in splits:
            continue
        path = (root / row["file"]).resolve()
        if path.parent != (root / split).resolve() or path in paths:
            raise ValueError("病例文件重复或不属于指定集合")
        paths.add(path)
        splits[split].append(row)
    sizes = {r["size"] for rows in splits.values() for r in rows}
    if len(sizes) != 1 or next(iter(sizes)) % 16:
        raise ValueError("训练与验证切片尺寸需相同且为 16 的倍数")
    for split, rows in splits.items():
        counts = summary["splits"][split]
        if (not rows or len(rows) != counts["cases"]
                or len({r["patient"] for r in rows}) != counts["patients"]
                or sum(r["slices"] for r in rows) != counts["slices"]
                or sum(r["foreground"] for r in rows) != counts["foreground"]):
            raise ValueError(f"{split} 数据与摘要不符或为空")
    return splits, summary


def load_split(root, rows, half=False):
    """每组检查只解压一次。CUDA 混合精度时用 FP16 缓存，节约内存。"""
    n = sum(row["slices"] for row in rows)
    size = rows[0]["size"]
    images = torch.empty((n, 4, size, size), dtype=torch.float16 if half else torch.float32)
    masks = torch.empty((n, 1, size, size), dtype=torch.uint8)
    start = 0
    for row in rows:
        if row["split"] not in ("train", "val"):
            raise ValueError("训练阶段仅允许读取训练集和验证集")
        end = start + row["slices"]
        with np.load(Path(root) / row["file"], allow_pickle=False) as data:
            x, y = data["images"], data["mask"]
            if (x.shape != images[start:end].shape or y.shape != masks[start:end, 0].shape
                    or x.dtype != np.float32 or y.dtype != np.uint8
                    or not np.isfinite(x).all() or y.max() > 1 or y.sum() != row["foreground"]):
                raise ValueError(f"切片或二值掩码异常，请重新检查 {row['file']}")
            images[start:end].copy_(torch.from_numpy(x))
            masks[start:end, 0].copy_(torch.from_numpy(y))
            del x, y
        start = end
    return images, masks


def augment(x, y):
    """随机左右翻转，四个模态与掩码共用同一空间变换。只对图像做强度扰动。"""
    flip = torch.rand((len(x), 1, 1, 1), device=x.device) < 0.5
    x = torch.where(flip, x.flip(-1), x)
    y = torch.where(flip, y.flip(-1), y)
    gain = torch.empty((len(x), 4, 1, 1), device=x.device, dtype=x.dtype).uniform_(0.9, 1.1)
    if x.shape[1] == 12:
        # 同一模态的三层共享强度扰动，保留层间对比关系。
        gain = gain.repeat(1, 3, 1, 1)
    return x * gain, y
