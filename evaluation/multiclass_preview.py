"""用独立测试或历史复查病例离线展示真实三分区掩码和参考标注。"""

import argparse
import base64
import gzip
import json
from pathlib import Path
import numpy as np
import torch
from preprocessing.pipeline import convert, read_volume, extract
from training.multiclass_predict import infer, load_model, save_prediction
from training.multiclass_data import OUT
from training.expanded import RAW, discover, read

CASE = "BraTS-GLI-00002-000"


def display_intensity(plane):
    # 与预测独立的显示窗，输入为原有四模态的 z 分数。
    return np.where(plane == 0, 0, np.clip((plane + 2.2) * 43, 0, 255)).astype(np.uint8)


def render(out, name):
    selection = read(out / "comparison.json")
    audit = read(out / "audit.json")
    if audit["locked"] != read(out / "locked.json") or selection["locked"] != audit["locked"]:
        raise ValueError("测试、复查与模型记录不符")
    if name == "median":
        def rank(row):
            values = [row["regions"][key]["dice"] for key in ("WT","TC","ET")]
            return float(np.mean([x for x in values if x is not None])), row["case"]

        ordered = sorted(selection["results"], key=rank)
        item = ordered[(len(ordered)-1)//2]
        name = item["case"]
    else:
        item = next(x for x in audit["results"] + selection["results"] if x["case"] == name)
    print(name, {k: v["dice"] for k, v in item["regions"].items()}, flush=True)
    scan = next(c for c in discover(RAW) if c.name == name)
    torch.set_num_threads(3)
    model = load_model(out, torch.device("cuda" if torch.cuda.is_available() else "cpu"))
    device = next(model.parameters()).device
    pred, z, meta = infer(model, scan, device)
    # 完成无标注推理后再载入同一份检查的参考掩码，逐体素比较并核验方向。
    data, _ = convert(scan, 224)
    truth = data["labels"]
    matrix = np.bincount((4 * truth + pred).ravel(), minlength=16).reshape(4, 4)
    if matrix.tolist() != item["confusion"] or not np.array_equal(data["z_index"], z):
        raise ValueError("无标注预测与复查记录不一致")
    path = out / (name + "-pred.nii.gz")
    if not path.exists():
        save_prediction(path, scan, pred, z, meta)
    source, _, _ = read_volume(scan.files["t1"])
    _, _, volume = read_volume(path, source)
    if not np.array_equal(extract(volume, z, meta["top"], meta["left"], 224), pred):
        raise ValueError("还原的多类别掩码与原裁剪范围不一致")
    packed = np.stack(
        [display_intensity(data["images"][:, 1]), display_intensity(data["images"][:, 3]), pred, truth],
        axis=1,
    )
    encoded = base64.b64encode(gzip.compress(packed.tobytes(), compresslevel=4, mtime=0)).decode(
        "ascii"
    )
    info = dict(
        name=name,
        z=(z + 1).tolist(),
        start=int(((pred == 1) | (pred == 3)).sum((1, 2)).argmax()),
        scores={k: v["dice"] for k, v in item["regions"].items()},
    )
    html = Path(__file__).with_name("multiclass_view.html").read_text(encoding="utf-8")
    page = html.replace("__INFO__", json.dumps(info)).replace("__PACKED__", encoded)
    (out / (name + ".html")).write_text(page, encoding="utf8", newline="\n")
    print(
        name,
        volume.shape,
        "labels",
        np.bincount(volume.ravel(), minlength=4),
        "html",
        len(page),
        flush=True,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=OUT)
    parser.add_argument("--case", default=CASE)
    args = parser.parse_args()
    render(args.out, args.case)
