"""从保存的权重重新跑验证集，并生成不需要联网的训练报告。"""

import argparse
import base64
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset

from .dataset import CHANNELS, load_split, read_manifest
from .metrics import SegLoss
from .model import UNet2D
from .train import run_epoch


def encode_slices(array):
    return [base64.b64encode(layer.tobytes()).decode("ascii") for layer in array]


def example(data, row, pred):
    """仅预览验证清单的首组检查，显示窗口不参与网络计算。"""
    with np.load(data / row["file"], allow_pickle=False) as case:
        flair = case["images"][:, 3]
        mask = case["mask"]
        z = case["z_index"]
    values = flair[flair != 0]
    lo, hi = np.percentile(values, [1, 99]) if values.size else (0, 1)
    gray = np.clip((flair - lo) * 240 / max(hi - lo, 1e-6) + 10, 1, 255).astype(np.uint8)
    gray[flair == 0] = 0
    return {
        "z": z.tolist(), "gray": encode_slices(gray),
        "label": encode_slices(np.packbits(mask, axis=2)),
        "prediction": encode_slices(np.packbits(pred, axis=2)),
        "area": mask.sum(axis=(1, 2)).tolist(),
        "predicted": pred.sum(axis=(1, 2)).tolist(),
    }


def build_report(data, out, device="auto"):
    data, out = Path(data), Path(out)
    torch.set_num_threads(min(4, torch.get_num_threads()))
    checkpoint = torch.load(out / "best.pt", map_location="cpu", weights_only=True)
    cfg = checkpoint["config"]
    if (cfg["manifest_sha256"] != hashlib.sha256((data / "manifest.json").read_bytes()).hexdigest()
            or cfg["channels"] != CHANNELS or cfg["threshold"] != 0.5):
        raise ValueError("模型与当前清单、通道或阈值不匹配，请选择原始数据目录")
    with (out / "history.csv").open(encoding="utf-8") as f:
        history = [{key: float(v) for key, v in row.items()} for row in csv.DictReader(f)]
    best = max(history, key=lambda row: row["val_dice"])
    if (best["epoch"] != checkpoint["epoch"]
            or any(best["val_" + k] != v for k, v in checkpoint["val"].items())):
        raise ValueError("权重与最佳轮次记录不一致，请检查输出目录")
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    device = torch.device(device)
    amp = cfg["amp"] and device.type == "cuda"
    splits, _ = read_manifest(data)
    rows = splits["val"]
    dataset = TensorDataset(*load_split(data, rows, half=amp))
    loader = DataLoader(dataset, batch_size=cfg["batch_size"], shuffle=False)
    model = UNet2D(**cfg["model"])
    model.load_state_dict(checkpoint["state_dict"], strict=True)
    model.to(device, memory_format=torch.channels_last)
    predictions = []
    scores = run_epoch(model, loader, SegLoss(cfg["pos_weight"]).to(device), device,
                       amp, predictions=predictions)
    validation = {
        "epoch": checkpoint["epoch"], "val": scores, "device": str(device), "amp": amp,
        "absolute_difference": {k: abs(scores[k] - checkpoint["val"][k]) for k in scores},
    }
    print("Reloaded best.pt:", json.dumps(validation), flush=True)
    if max(validation["absolute_difference"].values()) > 0.001:
        raise ValueError("重算结果与保存的指标差异超过 0.001，请检查数据和运行精度")
    pred = torch.cat(predictions)[:rows[0]["slices"], 0].numpy()
    report = {
        "config": cfg, "history": history, "best": checkpoint["epoch"],
        "example": example(data, rows[0], pred), "validation": validation,
    }
    template = Path(__file__).with_name("report.html").read_text(encoding="utf-8")
    payload = json.dumps(report, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
    html = template.replace("__PAYLOAD__", payload.replace("<", r"\u003c"))
    (out / "verification.json").write_text(json.dumps(validation, indent=2), encoding="utf-8")
    (out / "index.html").write_text(html, encoding="utf-8")
    print(f"Report: {(out / 'index.html').resolve()}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="从已有训练结果重新生成离线报告")
    parser.add_argument("--data", type=Path, default=Path("outputs/step3"))
    parser.add_argument("--out", type=Path, default=Path("outputs/step4"))
    parser.add_argument("--device", choices=("auto", "cuda", "cpu"), default="auto")
    build_report(**vars(parser.parse_args()))
