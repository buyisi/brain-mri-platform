"""同一次检查的 2D 和三层 2.5D 概率融合，按中心层输出全肿瘤掩码。"""

from pathlib import Path
import numpy as np
import torch
from .context import neighbors, stack_slices
from .expanded import read, sha

THRESHOLD = 0.50


@torch.inference_mode()
def probabilities(web, v3, images, z, device, batch=8):
    """两个模型共用同一序列、相同空间网格和中心层索引。独立计算 float32 的 sigmoid。"""
    if images.ndim != 4 or images.shape[1] != 4 or len(images) != len(z) or batch < 1:
        raise ValueError("需要同一检查的四模态影像和原始层号")
    idx = neighbors(z)
    web.eval()
    v3.eval()
    amp = device.type == "cuda"

    def forward(net, array):
        x = torch.from_numpy(np.ascontiguousarray(array)).to(
            device, dtype=torch.float16 if amp else torch.float32, memory_format=torch.channels_last
        )
        with torch.autocast(device.type, enabled=amp):
            logits = net(x)
        if tuple(logits.shape) != (len(x), 1, *x.shape[2:]) or not torch.isfinite(logits).all():
            raise ValueError("输出层号、形状或数值异常")
        return logits[:, 0].float().sigmoid().cpu().numpy()

    shape = (len(images), *images.shape[2:])
    left = np.empty(shape, dtype=np.float32)
    right = np.empty_like(left)
    for start in range(0, len(images), batch):
        ids = slice(start, start + batch)
        left[ids] = forward(web, images[ids])
        right[ids] = forward(v3, stack_slices(images, idx[ids]))
    return left, right


def blend(p2d, pv3, v3_weight):
    if p2d.shape != pv3.shape or p2d.ndim != 3 or not 0 <= v3_weight <= 1:
        raise ValueError("概率体形状或融合系数有误")
    for p in (p2d, pv3):
        if p.dtype.kind != "f" or not p.size or not (p.min() >= 0 and p.max() <= 1):
            raise ValueError("只接受有限的前景概率")
    # 先在同一体素上平均概率，再统一二值化。端点可复现单模型。
    return (1 - v3_weight) * p2d + v3_weight * pv3


def predict_fusion(web, v3, images, z, device, v3_weight, batch=8):
    a, b = probabilities(web, v3, images, z, device, batch)
    return blend(a, b, v3_weight) >= THRESHOLD


def load_fusion(manifest, device):
    """从本地权重和锁定的比例还原离线推理器，不依赖验证标注。"""
    from .expanded import ROOT
    from .model import UNet2D

    conf = read(Path(manifest))
    w = conf["v3_weight"]
    if (
        conf["threshold"] != THRESHOLD
        or not 0 < w < 1
        or conf["web_weight"] != round(1 - w, 8)
        or conf["method"] != "sigmoid_weighted_mean"
    ):
        raise ValueError("融合方式、阈值或比例不匹配")
    models = []
    for key, channels in (("web", 4), ("v3", 12)):
        ref = conf["models"][key]
        path = (ROOT / ref["path"]).resolve()
        if (
            not path.is_relative_to(ROOT.resolve())
            or path.suffix != ".pt"
            or sha(path) != ref["sha256"]
        ):
            raise ValueError("本地权重与融合记录不符")
        ckpt = torch.load(path, map_location="cpu", weights_only=True)
        cfg = ckpt["config"]
        if (
            cfg["threshold"] != THRESHOLD
            or cfg["channels"] != ["t1", "t1ce", "t2", "flair"]
            or cfg["size"] != 224
            or cfg["model"]["in_channels"] != channels
            or (key == "v3" and (cfg["offsets"] != [-1, 0, 1] or cfg["padding"] != "center"))
        ):
            raise ValueError("模型结构、预处理或层序不匹配")
        net = UNet2D(**cfg["model"])
        net.load_state_dict(ckpt["state_dict"])
        models.append(net.to(device, memory_format=torch.channels_last).eval())
    return models[0], models[1], w
