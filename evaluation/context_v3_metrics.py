"""整例指标与严重漏分统计。面积按训练网格计算，分母为零时返回 None。"""

import numpy as np
from training.sampling import SMALL
from .guarded import measure
from .select_web_model import summarize, FIELDS

EXTRA = ("large_recall", "severe_rate", "missed_layer_rate")


def metrics(truth, pred):
    if (
        truth.shape != pred.shape
        or pred.dtype != np.bool_
        or truth.dtype != np.bool_
        or not truth.any()
    ):
        raise ValueError("整例掩码尺寸、类型或真值异常")
    a = truth.sum(axis=(1, 2))
    hits = (truth & pred).sum(axis=(1, 2))
    large = a >= SMALL
    count = int(large.sum())
    severe = int((large & (hits * 2 < a)).sum())
    missed = int(((a > 0) & (hits == 0)).sum())
    return dict(
        **measure(truth, pred),
        large_slices=count,
        severe_slices=severe,
        missed_slices=missed,
        large_recall=float(hits[large].sum() / a[large].sum()) if count else None,
        severe_rate=severe / count if count else None,
        missed_layer_rate=missed / int((a > 0).sum())
    )


def aggregate(rows, keys):
    summary = summarize(rows, keys)
    for key in keys:
        for m in EXTRA:
            values = [r[key][m] for r in rows if r[key][m] is not None]
            summary[key][m] = float(np.mean(values)) if values else None
            summary[key][m + "_n"] = len(values)
        for m in ("severe_slices", "large_slices", "missed_slices"):
            summary[key][m] = sum(r[key][m] for r in rows)
    return summary
