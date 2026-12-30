"""三层轴位输入。每行固定为上一层、中心层、下一层，各四模态。"""
import numpy as np
import torch

OFFSETS = [-1, 0, 1]


def neighbors(z):
    z = np.asarray(z)
    if z.ndim != 1 or not len(z) or z.dtype.kind not in "iu":
        raise ValueError("需要有序的原始层号")
    z = z.astype(np.int64)
    if (z < 0).any() or (np.diff(z) <= 0).any():
        raise ValueError("层号必须严格递增")
    ids = np.arange(len(z))
    pairs = np.diff(z) == 1
    # 缺层和首尾用中心层补齐。对每次检查单独处理，不能在拼成 batch 后取相邻项。
    return np.stack((ids - np.r_[False, pairs], ids, ids + np.r_[pairs, False]), axis=1)


def stack_slices(images, triples):
    if images.ndim != 4 or images.shape[1] != 4 or triples.ndim != 2 or triples.shape[1] != 3:
        raise ValueError("需要三层索引和四个影像通道")
    return images[triples].reshape(len(triples), 12, *images.shape[-2:])


def inflate(state):
    # 初始化时网络与原 2D 模型等价，训练时允许两侧卷积核学习。
    key = "encoders.0.0.weight"
    w = state[key]
    if w.shape[1] != 4:
        raise ValueError("初始网络须为四模态 2D 模型")
    return {**state, key:torch.cat((torch.zeros_like(w), w, torch.zeros_like(w)), dim=1)}


@torch.inference_mode()
def predict_context(model, images, z, device, batch=8, progress=None):
    if len(images) != len(z):
        raise ValueError("影像与层号数量不符")
    idx = neighbors(z)
    model.eval()
    masks = []
    for start in range(0,len(idx),batch):
        x = torch.from_numpy(stack_slices(images, idx[start:start+batch]))
        amp = device.type == "cuda"
        x = x.to(device, dtype=torch.float16 if amp else torch.float32, memory_format=torch.channels_last)
        with torch.autocast(device.type, enabled=amp):
            logits = model(x)[:,0].float()
        if not torch.isfinite(logits).all():
            raise ValueError("模型输出存在非有限值")
        masks.append((logits.sigmoid() >= .50).cpu().numpy())
        if progress:
            progress(start + len(x), len(idx))
    return np.concatenate(masks)
