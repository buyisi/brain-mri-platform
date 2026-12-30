"""四通道推理。输入必须使用与第 3 步相同的预处理、通道顺序和切片网格。"""

from pathlib import Path
import sys

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from training.dataset import CHANNELS
from training.model import UNet2D
from training.context import OFFSETS, predict_context

from mri_arrays import MAX_BYTES, MAX_SLICES, InputError, read_input, grayscale, reference_metrics


class Segmenter:
    def __init__(self, weights, device="auto", *, context=False):
        self.device = torch.device(("cuda" if torch.cuda.is_available() else "cpu")
                                   if device == "auto" else device)
        torch.set_num_threads(min(4, torch.get_num_threads()))
        # 权重固定从本机服务配置读取，客户端只提交影像数组。
        saved = torch.load(weights, map_location="cpu", weights_only=True)
        cfg = saved["config"]
        self.context = context
        if context and (cfg.get("offsets") != OFFSETS or cfg.get("padding") != "center"):
            raise ValueError("2.5D 模型需要相邻三层和中心层补边。")
        if (cfg["channels"] != CHANNELS or cfg["target"] != "whole tumor (label > 0)"
                or cfg["threshold"] != 0.5 or cfg["model"]["in_channels"] != (12 if context else 4)
                or cfg["size"] != 224):
            raise ValueError("需要阈值 0.50 的四模态 224 × 224 全肿瘤模型。")
        self.model = UNet2D(**cfg["model"])
        self.model.load_state_dict(saved["state_dict"], strict=True)
        self.model.to(self.device, memory_format=torch.channels_last).eval()
        self.amp = cfg["amp"] and self.device.type == "cuda"
        self.batch = min(8, cfg["batch_size"])
        name = "2D U-Net"
        methods = {"uniform": "普通采样", "stratified": "分层采样",
                   "stratified-control": "分层续训", "hard-negative": "困难阴性挖掘",
                   "guarded-hard-negative": "困难阴性挖掘＋小面积加权"}
        if context:
            name = f"2.5D U-Net · {cfg['splits']['train']['patients']} 人 · 相邻三层"
        elif cfg.get("sampling") in methods:
            method = methods[cfg["sampling"]]
            name += f" · {cfg['splits']['train']['patients']} 人 · {method}"
        elif cfg.get("full_passes"):
            name += f" · {cfg['splits']['train']['patients']} 人版"
        elif cfg.get("base_sha256") and cfg.get("base_epoch") is not None:
            name += f" · 扩展训练 +{saved['epoch'] - cfg['base_epoch']}"
        self.info = dict(model=name, epoch=saved["epoch"], channels=CHANNELS,
                         size=cfg["size"], threshold=cfg["threshold"], device=str(self.device),
                         amp=self.amp, max_bytes=MAX_BYTES, max_slices=MAX_SLICES)

    @torch.inference_mode()
    def run(self, payload, progress):
        images, z = read_input(payload, self.info["size"])
        n = len(images)
        progress(0, n)
        if self.context:
            if not np.any(np.diff(z) == 1):
                raise InputError("2.5D 至少需要两层连续的 MRI，请上传完整检查或选择 2D。")
            pred = predict_context(self.model, images, z, self.device, self.batch, progress)
            return pred.astype(np.uint8), z, grayscale(images)
        mask = np.empty((n, *images.shape[-2:]), dtype=np.uint8)
        for start in range(0, n, self.batch):
            end = min(start + self.batch, n)
            # 每批单独复制，NPY 解码后的只读缓冲区不会被原位修改。
            x = torch.from_numpy(images[start:end].copy())
            if self.amp:
                x = x.half()
            with torch.autocast(self.device.type, enabled=self.amp):
                logits = self.model(x.to(self.device, memory_format=torch.channels_last))
            if not torch.isfinite(logits).all():
                raise RuntimeError("Non-finite model output")
            mask[start:end] = (logits[:, 0].float().sigmoid() >= self.info["threshold"]).cpu().numpy()
            progress(end, n)
        return mask, z, grayscale(images)


class MulticlassSegmenter:
    """只加载已评估的四分类模型。模型自带冻结的 WT 分支，输出互斥类别。"""

    def __init__(self, folder, device):
        from hashlib import sha256
        import json
        from training.multiclass import BraTSNet, THRESHOLD
        lock = json.loads((folder / "locked.json").read_text(encoding="utf-8"))
        report = json.loads((folder / "comparison.json").read_text(encoding="utf-8"))
        weights = folder / "best.pt"
        if (lock != report["locked"] or lock["threshold"] != THRESHOLD
                or sha256(weights.read_bytes()).hexdigest() != lock["best_sha256"]):
            raise ValueError("多类别权重和评估记录不一致")
        saved = torch.load(weights, map_location="cpu", weights_only=True)
        cfg = saved["config"]
        if (cfg["architecture"] != "BraTSNet-v1" or cfg["channels"] != CHANNELS
                or cfg["labels"] != ["background", "NCR", "ED", "ET"]
                or cfg["size"] != 224 or cfg["threshold"] != THRESHOLD
                or cfg["base_sha256"] != lock["base_sha256"] or saved["epoch"] != lock["epoch"]):
            raise ValueError("多类别模型配置或标签定义不匹配")
        self.device = torch.device(device)
        self.model = BraTSNet(cfg["base"])
        self.model.load_state_dict(saved["state_dict"])
        self.model.to(self.device, memory_format=torch.channels_last).eval()
        self.info = dict(model="BraTS 多类别分割 · 2D", epoch=saved["epoch"], size=224,
                         channels=CHANNELS, threshold=THRESHOLD, labels=cfg["labels"],
                         device=str(self.device), amp=self.device.type=="cuda")

    def run(self, payload, progress):
        from training.multiclass import predict
        images, z = read_input(payload, self.info["size"])
        progress(0, len(z))
        labels, _ = predict(self.model, images, self.device, progress=progress)
        return labels, z, grayscale(images)
