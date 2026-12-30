"""离线实验页。同一层上展示参考标注和各模型的实际输出。"""
import argparse
import csv
from pathlib import Path
import json

import numpy as np

from preprocessing.pipeline import discover, convert
from training.expanded import RAW, OUT, read, sha
from training.report import encode_slices
from .expanded import verify


def make_preview(out, result, focus):
    target = next(r for r in result["results"] if r["case"] == focus and r["split"] == "audit")
    case, = discover(RAW / target["case"])
    raw, _ = convert(case, 224)
    flair = raw["images"][:, 3]
    low, high = np.percentile(flair[flair != 0], [1, 99])
    gray = np.clip((flair-low)*235/(high-low)+10, 1, 255).astype(np.uint8)
    gray[flair == 0] = 0
    with np.load(out / (focus + ".npz")) as layers:
        if (not np.array_equal(layers["reference"], raw["mask"])
                or not np.array_equal(layers["z"], raw["z_index"])):
            raise ValueError("分割与底图不一致")
        preview = dict(gray=encode_slices(gray), z=layers["z"].tolist(),
                       peak=int(raw["mask"].sum(axis=(1, 2)).argmax()))
        order = ["reference", "base"]
        if "paired" in result:
            order.append("control")
        for name in order + ["candidate"]:
            preview[name] = encode_slices(np.packbits(layers[name], axis=2))
        if result.get("experiment") == "hard-negative":
            areas = {k: layers[k].sum(axis=(1, 2)) for k in order + ["candidate"]}
            empty = areas["reference"] == 0
            fp = np.where(empty, areas["base"], 0)
            preview.update(areas={k: v.tolist() for k,v in areas.items()},
                           worst=int(fp.argmax()) if fp.any() else None)
            missed = {k: (layers["reference"] & ~layers[k]).sum(axis=(1, 2), dtype=int)
                      for k in ("base", "control", "candidate")}
            delta = missed["candidate"] - missed["control"]
            preview.update(missed={k: v.tolist() for k,v in missed.items()},
                           loss_layer=int(delta.argmax()) if delta.max() > 0 else None)
            for name in ("base", "control", "candidate"):
                if (int(missed[name].sum()) != target[name]["fn"]
                        or int(areas[name][empty].sum()) != target[name]["empty_fp_voxels"]
                        or int(np.count_nonzero(areas[name][empty])) != target[name]["empty_fp_slices"]):
                    raise ValueError("误报统计与原始掩码不一致")
    return preview


def build(out, focus):
    verify(out)
    result = read(out / "comparison.json")
    if result["locked"] != read(out / "locked.json"):
        raise ValueError("请使用同一次实验的比较结果")
    mining = result.get("experiment") == "hard-negative"
    prior = "BraTS-GLI-00009-001"
    if not focus:
        # 只按挖掘前的误报体素数选示例，不看新模型的表现。
        focus = (max((r for r in result["results"] if r["split"] == "audit"),
                     key=lambda r: r["base"]["empty_fp_voxels"])["case"] if mining else prior)
    preview = make_preview(out, result, focus)
    with (out / "history.csv").open(encoding="utf-8") as f:
        history = list(csv.DictReader(f))
    data = dict(**result, history=history, focus=focus, preview=preview,
                config=read(out / "config.json"))
    source = Path(__file__).with_name("expanded_report.html").read_text(encoding="utf-8")
    topic = "续训前后对比"
    labels = ["参考标注", "原模型", "续训模型"]
    if "paired" in result:
        with (out / "control/history.csv").open(encoding="utf-8") as f:
            data.update(control_history=list(csv.DictReader(f)))
        topic = "切片采样对照"
        labels = ["参考标注", "原 304 人版", "普通抽样", "分层抽样"]
        if mining:
            topic = "困难阴性挖掘对照"
            labels = ["参考标注", "上次分层版", "常规续训", "困难阴性挖掘"]
            if prior != focus and any(r["case"] == prior and r["split"] == "audit" for r in result["results"]):
                data.update(alternate=prior, secondary=make_preview(out, result, prior))
            extra = out / "guarded"
            if (extra / "validation.json").exists():
                validation = read(extra/"validation.json")
                lock = read(extra/"locked.json")
                if (lock["parent_lock"] != sha(out/"locked.json") or lock["best_sha256"] != sha(extra/"best.pt")
                        or validation["holdout_sha256"] != sha(extra/"holdout.json")):
                    raise ValueError("补充实验记录不匹配")
                data["guarded"] = dict(val=validation["summary"], passed=validation["passed"])
                if validation["passed"] and (extra/"comparison.json").exists():
                    new = read(extra/"comparison.json")
                    if new["locked"] != lock or new["holdout_sha256"] != validation["holdout_sha256"]:
                        raise ValueError("补充测试与选定权重不一致")
                    data["guarded"].update(test=new["summary"], patients=len(new["results"]))
    panels = "".join(f'<figure>{label}<canvas width="224" height="224"></canvas></figure>'
                     for label in labels)
    source = source.replace("__TOPIC__", topic).replace("__PANELS__", panels)
    payload = json.dumps(data, separators=(",", ":"), allow_nan=False).replace("<", r"\u003c")
    (out / "index.html").write_text(source.replace("__EXPERIMENT__", payload), encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=OUT)
    parser.add_argument("--focus")
    args = parser.parse_args()
    build(args.out, args.focus)
