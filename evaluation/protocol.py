"""同一模型、同一批次顺序。选择阶段只调用验证集，测试阶段只读取已锁定的选择。"""

import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from training.dataset import CHANNELS, read_manifest
from training.model import UNet2D
from .metrics import pooled, scores

# 事先固定候选值。第 4 步验证图存在较多误报，因此只比较原阈值和更严格的阈值。
THRESHOLDS = tuple(i / 100 for i in range(50, 91, 5))


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def save_json(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False),
                    encoding="utf-8")


def choose(curve):
    """依据验证集全局 Dice 选择。相同分数时保留较低的阈值。"""
    if [r["threshold"] for r in curve] != list(THRESHOLDS) or not all(
            r["tp"] + r["fn"] > 0 and np.isfinite(r["dice"]) for r in curve):
        raise ValueError("验证集没有前景或阈值记录不完整")
    return max(curve, key=lambda r: (r["dice"], -r["threshold"]))["threshold"]


def load_case(data, row, split, size):
    """校验影像、二值标签与物理网格，拒绝从其他集合借用切片。"""
    path = (data / row["file"]).resolve()
    if row["split"] != split or path.parent != (data / split).resolve() or row["size"] != size:
        raise ValueError("病例路径、集合或尺寸不符")
    with np.load(path, allow_pickle=False) as f:
        x, y, z = f["images"], f["mask"], f["z_index"]
        if not np.array_equal(y, f["labels"] > 0):
            raise ValueError("全肿瘤掩码与分区标签不一致")
    n = row["slices"]
    if (x.shape != (n, 4, size, size) or x.dtype != np.float32 or not np.isfinite(x).all()
            or y.shape != (n, size, size) or y.dtype != np.uint8 or y.sum() != row["foreground"]
            or z.shape != (n,) or not np.issubdtype(z.dtype, np.integer) or not n
            or z[0] < 0 or z[-1] >= row["source_slices"] or np.any(z[1:] <= z[:-1])):
        raise ValueError("病例影像、标注计数或层号异常")
    grid = row["lps_grid"]
    spacing = np.asarray(grid["spacing_xyz"])
    direction = np.asarray(grid["direction"]).reshape(3, 3)
    if (spacing.shape != (3,) or not np.isfinite(spacing).all() or np.any(spacing <= 0)
            or grid["size_xyz"][2] != row["source_slices"]
            or not np.allclose(direction.T @ direction, np.eye(3), atol=1e-5)):
        raise ValueError("无法使用当前空间信息计算毫米距离")
    return x, y.astype(bool), z


class Experiment:
    def __init__(self, data, weights, device="auto"):
        self.data = Path(data)
        self.device = torch.device(("cuda" if torch.cuda.is_available() else "cpu")
                                   if device == "auto" else device)
        torch.set_num_threads(min(4, torch.get_num_threads()))
        self.splits, self.summary = read_manifest(self.data)
        path = self.data / "manifest.json"
        manifest = json.loads(path.read_text(encoding="utf-8"))
        checkpoint = torch.load(weights, weights_only=True, map_location="cpu")
        cfg = checkpoint["config"]
        if (cfg["manifest_sha256"] != digest(path) or cfg["channels"] != CHANNELS
                or cfg["threshold"] != THRESHOLDS[0] or cfg["target"] != manifest["task"]):
            raise ValueError("权重、清单、任务、通道或初始阈值不匹配")
        self.cfg = cfg
        self.baseline = checkpoint["val"]
        self.model = UNet2D(**cfg["model"])
        self.model.load_state_dict(checkpoint["state_dict"], strict=True)
        self.model.to(self.device, memory_format=torch.channels_last).eval()
        self.amp = cfg["amp"] and self.device.type == "cuda"
        self.identity = dict(model_sha256=digest(weights), manifest_sha256=digest(path),
                             epoch=checkpoint["epoch"], amp=self.amp, device=str(self.device))
        # 仅保存测试清单，选阈值时不会加载测试病例。
        self.splits["test"] = [r for r in manifest["cases"] if r["split"] == "test"]

    @torch.inference_mode()
    def predict(self, x):
        """与第 4 步保持相同输入精度。每组检查只推理一次，两个阈值共用概率图。"""
        outputs = []
        for batch in torch.from_numpy(x).split(self.cfg["batch_size"]):
            if self.amp:
                batch = batch.half()
            with torch.autocast(self.device.type, enabled=self.amp):
                logits = self.model(batch.to(self.device, memory_format=torch.channels_last))
            outputs.append(logits[:, 0].float().sigmoid().cpu())
        prob = torch.cat(outputs).numpy()
        if not np.isfinite(prob).all():
            raise ValueError("模型输出含非有限值")
        return prob

    def select(self, out):
        curve = {t: [] for t in THRESHOLDS}
        for row in self.splits["val"]:
            x, truth, _ = load_case(self.data, row, "val", self.cfg["size"])
            prob = self.predict(x)
            fg = int(truth.sum())
            for t in THRESHOLDS:
                pred = prob >= t
                tp = int((pred & truth).sum())
                curve[t].append(scores(tp, int(pred.sum()) - tp, fg - tp))
            del x, truth, prob
        rows = [dict(threshold=t, **pooled(curve[t])) for t in THRESHOLDS]
        selected = choose(rows)
        if any(abs(rows[0][k] - self.baseline[k]) > 0.001 for k in ("dice", "iou")):
            raise ValueError("阈值 0.50 没有复现第 4 步验证指标，请复核权重与数据")
        plan = dict(identity=self.identity, source="val", objective="max_pooled_dice",
                    baseline=THRESHOLDS[0], selected=selected, curve=rows)
        save_json(out / "selection.json", plan)
        print(f"Validation selection saved: {selected:.2f}", flush=True)

    def locked_plan(self, out):
        plan = json.loads((out / "selection.json").read_text(encoding="utf-8"))
        if (plan["identity"] != self.identity or plan["source"] != "val"
                or plan["baseline"] != THRESHOLDS[0] or plan["selected"] != choose(plan["curve"])):
            raise ValueError("验证选择与当前模型、数据、设备或阈值不符")
        rows = self.splits["test"]
        counts = self.summary["splits"]["test"]
        if (not rows or len(rows) != counts["cases"]
                or len({row["patient"] for row in rows}) != counts["patients"]
                or len({row["file"] for row in rows}) != len(rows)
                or any(sum(r[k] for r in rows) != counts[k] for k in ("slices", "foreground"))):
            raise ValueError("测试集为空或与摘要不一致")
        return plan
