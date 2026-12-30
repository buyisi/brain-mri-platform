"""四类混淆矩阵、逐患者区域 Dice。两边均空时单列，避免用满分抬高均值。"""

import numpy as np
from .metrics import scores
from .context_v3_metrics import metrics as whole_metrics, aggregate

REGIONS = {"WT": (1, 2, 3), "TC": (1, 3), "ET": (3,), "NCR": (1,), "ED": (2,)}
PRIMARY = ("WT", "TC", "ET")


def evaluate(row, truth, pred, base):
    if (
        truth.ndim != 3
        or truth.shape != pred.shape
        or base.shape != truth.shape
        or truth.dtype != np.uint8
        or pred.dtype != np.uint8
        or base.dtype != np.bool_
        or truth.max() > 3
        or pred.max() > 3
        or not truth.any()
    ):
        raise ValueError("GLI 标签、基线或维度不符")
    matrix = np.bincount((4 * truth + pred).reshape(-1), minlength=16).reshape(4, 4)
    regions = {}
    for key, ids in REGIONS.items():
        hit = matrix[np.ix_(ids, ids)].sum()
        n = matrix[list(ids)].sum()
        size = matrix[:, list(ids)].sum()
        regions[key] = dict(**scores(hit, size - hit, n - hit), reference=int(n), predicted=int(size))
    return dict(
        case=row["case"],
        patient=row["patient"],
        split=row["split"],
        web=whole_metrics(truth > 0, base),
        candidate=whole_metrics(truth > 0, pred > 0),
        regions=regions,
        confusion=matrix.tolist(),
    )


def summarize(rows):
    if len(set(r["patient"] for r in rows)) != len(rows):
        raise ValueError("同一患者被重复计分")
    summary = aggregate(rows, ["web", "candidate"])
    groups = {}
    for key in REGIONS:
        entries = [r["regions"][key] for r in rows]
        values = [r["dice"] for r in entries if r["dice"] is not None]
        groups[key] = dict(
            dice=float(np.mean(values)) if values else None,
            valid=len(values),
            both_empty=sum(r["dice"] is None for r in entries),
            positive=sum(r["reference"] > 0 for r in entries),
            false_positive_only=sum(r["reference"] == 0 and r["predicted"] > 0 for r in entries),
        )
    if groups["WT"]["dice"] != summary["candidate"]["dice"]:
        raise ValueError("四类合并的 WT 统计与二值评价不一致")
    score = float(np.mean([groups[k]["dice"] for k in PRIMARY if groups[k]["dice"] is not None]))
    return dict(**summary, regions=groups, score=score, patients=len(rows))
