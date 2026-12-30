"""使用已保存的二值预测构建离线报告，不需要再次调用网络。"""

import json
from pathlib import Path

import numpy as np

from training.report import encode_slices, example
from .evaluate import VARIANTS, aggregate
from .metrics import analyze
from .protocol import digest


def examples_for(row, data, out, case, size):
    """重新核对两个阈值的预测文件、每层统计和三维距离，防止混用运行结果。"""
    path = (data / row["file"]).resolve()
    if (row["split"] != "test" or path.parent != (data / "test").resolve()
            or row["size"] != size):
        raise ValueError("报告需使用原始测试集")
    with np.load(path, allow_pickle=False) as raw:
        truth, z = raw["mask"].astype(bool), raw["z_index"]
    with np.load(out / (case["name"] + ".npz"), allow_pickle=False) as saved:
        if not np.array_equal(z, saved["z_index"]) or case["z"] != z.tolist():
            raise ValueError("预测层号与标签不匹配")
        masks = {key: saved[key] for key in VARIANTS}
    for key, mask in masks.items():
        if (mask.dtype != bool or mask.shape != truth.shape
                or analyze(mask, truth, z, row) != case[key]):
            raise ValueError("预测与原始评分不一致，停止生成报告")
    if np.any(masks["selected"] & ~masks["baseline"]):
        raise ValueError("提高阈值后出现了新的前景像素")
    # 复用第 4 步的 FLAIR 灰度映射。每层二值掩码按位打包，页面无需外部资源。
    view = example(data, row, masks["baseline"])
    return dict(gray=view["gray"], label=view["label"], baseline=view["prediction"],
                selected=encode_slices(np.packbits(masks["selected"], axis=2)))


def build_report(data, out):
    data, out = Path(data), Path(out)
    result = json.loads((out / "results.json").read_text(encoding="utf-8"))
    plan = json.loads((out / "selection.json").read_text(encoding="utf-8"))
    if plan != result["plan"] or digest(data / "manifest.json") != plan["identity"]["manifest_sha256"]:
        raise ValueError("测试记录和验证选择或清单不匹配")
    manifest = json.loads((data / "manifest.json").read_text(encoding="utf-8"))
    rows = [r for r in manifest["cases"] if r["split"] == "test"]
    cases = result["cases"]
    if len(cases) != len(rows) or any(aggregate(cases, k) != result["overall"][k] for k in VARIANTS):
        raise ValueError("报告与测试汇总不匹配")
    template = Path(__file__).with_name("report.html").read_text(encoding="utf-8")
    # 每组检查单独一个页面，避免多组病例一起载入浏览器。
    for i, (row, case) in enumerate(zip(rows, cases), start=1):
        if case["name"] != f"test-{i:03d}":
            raise ValueError("检查顺序不匹配")
        images = examples_for(row, data, out, case, result["size"])
        payload = dict(plan=plan, test=result["test"], size=result["size"], current=i,
                       overall=result["overall"], case=case, images=images)
        blob = json.dumps(payload, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
        page = out / ("index.html" if i == 1 else f"case-{i:03d}.html")
        page.write_text(template.replace("__PAYLOAD__", blob.replace("<", r"\u003c")), encoding="utf-8")
    print(f"Report: {(out / 'index.html').resolve()}")
