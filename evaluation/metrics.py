"""像素重叠与三维表面距离。所有距离都以毫米计。"""

import numpy as np
from scipy.ndimage import binary_erosion, generate_binary_structure
from scipy.spatial import cKDTree


def scores(tp, fp, fn):
    """计算前景指标。两侧均为空时不记作满分，分母为零的项留空。"""
    tp, fp, fn = int(tp), int(fp), int(fn)
    union = tp + fp + fn
    return dict(tp=tp, fp=fp, fn=fn,
                dice=2 * tp / (union + tp) if union else None,
                iou=tp / union if union else None,
                precision=tp / (tp + fp) if tp + fp else None,
                recall=tp / (tp + fn) if tp + fn else None)


def pooled(items):
    """先合并计数再算分，不把每张切片当成一个独立患者。"""
    return scores(*(sum(x[k] for x in items) for k in ("tp", "fp", "fn")))


def per_slice(pred, truth):
    tp = (pred & truth).sum(axis=(1, 2))
    fp = pred.sum(axis=(1, 2)) - tp
    fn = truth.sum(axis=(1, 2)) - tp
    return [scores(*v) for v in zip(tp, fp, fn)]


def surface(mask, z, depth, spacing_xyz):
    """先放回原始 LPS 层号，防止不连续的两张切片在三维中变成相邻层。"""
    volume = np.zeros((depth, *mask.shape[1:]), dtype=bool)
    volume[z] = mask
    border = volume & ~binary_erosion(volume, structure=generate_binary_structure(3, 1))
    coords = np.argwhere(border)
    # 两个掩码共用同一裁剪偏移、原点与正交方向，它们不改变点间欧氏距离。
    return coords, coords * np.asarray(spacing_xyz, dtype=float)[::-1]


def distances(pred, truth, z, depth, spacing_xyz):
    """对称 HD 取双向最近邻距离的最大值。HD95 取双向合并后的第 95 百分位。"""
    if not pred.any() or not truth.any():
        return dict(hd_mm=None, hd95_mm=None, worst_z=None, worst_side=None)
    pi, p = surface(pred, z, depth, spacing_xyz)
    gi, g = surface(truth, z, depth, spacing_xyz)
    from_pred = cKDTree(g).query(p)[0]
    from_truth = cKDTree(p).query(g)[0]
    all_dist = np.concatenate([from_pred, from_truth])
    if from_pred.max() >= from_truth.max():
        worst_z, side = pi[from_pred.argmax(), 0], "prediction"
    else:
        worst_z, side = gi[from_truth.argmax(), 0], "label"
    return dict(hd_mm=float(all_dist.max()), hd95_mm=float(np.percentile(all_dist, 95)),
                worst_z=int(worst_z), worst_side=side)


def analyze(pred, truth, z, row):
    """整组检查按三维评估，另按标注面积分组，定位容易误报或漏报的层。"""
    layers = per_slice(pred, truth)
    totals = pooled(layers)
    grid = row["lps_grid"]
    totals.update(distances(pred, truth, z, row["source_slices"], grid["spacing_xyz"]))
    areas = truth.sum(axis=(1, 2))
    groups = {}
    for name, select in (("empty", areas == 0), ("small", (areas > 0) & (areas < 300)),
                         ("large", areas >= 300)):
        subset = [r for r, keep in zip(layers, select) if keep]
        groups[name] = dict(slices=len(subset), false_alarm_slices=sum(r["fp"] > 0 for r in subset),
                            **pooled(subset))
    return dict(metrics=totals, groups=groups, layers=layers)
