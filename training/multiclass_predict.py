"""单个 BraTS 2023 GLI 检查的四分类离线推理，不读取 seg 内容。"""

import argparse
from dataclasses import replace
from pathlib import Path
import numpy as np
import SimpleITK as sitk
import torch
from preprocessing.pipeline import CHANNELS, convert, match_cases, read_volume
from .expanded import read, sha
from .multiclass import BraTSNet, predict, THRESHOLD
from .multiclass_data import LABELS, OUT


def load_model(out, device):
    lock = read(out / "locked.json")
    weights = out / "best.pt"
    if lock["best_sha256"] != sha(weights) or lock["threshold"] != THRESHOLD:
        raise ValueError("四分类模型或阈值与锁定记录不一致")
    ckpt = torch.load(weights, map_location="cpu", weights_only=True)
    c = ckpt["config"]
    if (
        ckpt["epoch"] != lock["epoch"]
        or c["threshold"] != THRESHOLD
        or c["labels"] != LABELS
        or c["channels"] != list(CHANNELS)
        or c["size"] != 224
        or c["architecture"] != "BraTSNet-v1"
        or c["base_sha256"] != lock["base_sha256"]
    ):
        raise ValueError("类别、通道、起点或模型配置不匹配")
    model = BraTSNet(c["base"])
    model.load_state_dict(ckpt["state_dict"])
    return model.to(device, memory_format=torch.channels_last).eval()


def restore(labels, z, top, left, reference, canonical):
    """逆向移除填充、还原裁剪和空层，最后恢复输入的轴序与方向。"""
    nx, ny, nz = canonical.GetSize()
    z = np.asarray(z)
    if (
        labels.ndim != 3
        or len(z) != len(labels)
        or labels.dtype != np.uint8
        or labels.max() > 3
        or z.dtype.kind not in "iu"
        or z.min() < 0
        or z.max() >= nz
        or (np.diff(z.astype(np.int64)) <= 0).any()
    ):
        raise ValueError("输出分类体或原始层号无效")
    y0, x0 = max(0, top), max(0, left)
    y1, x1 = min(ny, top + labels.shape[1]), min(nx, left + labels.shape[2])
    if y0 >= y1 or x0 >= x1:
        raise ValueError("裁剪窗口与原始影像不相交")
    volume = np.zeros((nz, ny, nx), np.uint8)
    volume[z, y0:y1, x0:x1] = labels[:, y0 - top : y1 - top, x0 - left : x1 - left]
    image = sitk.GetImageFromArray(volume)
    image.CopyInformation(canonical)
    orientation = sitk.DICOMOrientImageFilter_GetOrientationFromDirectionCosines(
        reference.GetDirection()
    )
    native = sitk.DICOMOrient(image, orientation)
    if any(
        not np.allclose(getattr(native, k)(), getattr(reference, k)(), atol=1e-4, rtol=0)
        for k in ("GetSize", "GetOrigin", "GetSpacing", "GetDirection")
    ):
        raise ValueError("无法还原输入空间")
    native.CopyInformation(reference)
    return native


def save_prediction(path, case, labels, z, meta):
    ref, canonical, _ = read_volume(case.files["t1"])
    result = restore(labels, z, meta["top"], meta["left"], ref, canonical)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        raise FileExistsError(path)
    sitk.WriteImage(result, str(path), True)
    _, _, check = read_volume(path, ref)
    if not np.array_equal(check, sitk.GetArrayFromImage(sitk.DICOMOrient(result, "LPS"))):
        raise ValueError("NIfTI 写入后校验失败")


def infer(model, case, device):
    if case.scheme != "gli":
        raise ValueError("需要 BraTS GLI 的 4 个序列")
    clean = replace(case, files={k: case.files[k] for k in CHANNELS})
    data, meta = convert(clean, 224, require_seg=False)
    labels, _ = predict(model, data["images"], device)
    return labels, data["z_index"], meta


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", type=Path, required=True)
    parser.add_argument("--model", type=Path, default=OUT)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if not args.out.name.lower().endswith((".nii.gz", ".nii")) or args.out.exists():
        raise ValueError("请指定新的 .nii 或 .nii.gz 文件")
    cases = match_cases(sorted(args.case.rglob("*")), require_seg=False)
    if len(cases) != 1:
        raise ValueError("输入目录只应包含一次检查")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.set_num_threads(4)
    result, z, meta = infer(load_model(args.model, device), cases[0], device)
    save_prediction(args.out, cases[0], result, z, meta)
    print(cases[0].name, args.out, flush=True)


if __name__ == "__main__":
    main()
