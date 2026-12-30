"""独立读取历史 2D 报告。只依赖 NumPy，重建库或 GPU 不可用时仍可回放。"""
import hashlib
import io
import json
from pathlib import Path
import struct
import sys
import zipfile
import zlib

import numpy as np

from mri_arrays import MAX_BYTES, grayscale, read_input, read_array, read_reference, score_reference, region_summary

SIZE = 224
GRID = (155, 240, 240)  # z,y,x, LPS, 1 mm


def member(archive, name, shape, dtype):
    """限定附加成员的形状和类型，拒绝压缩炸弹或对象数组。"""
    if archive.namelist().count(name) != 1:
        raise ValueError("缺失或重复的空间数据")
    with archive.open(name) as src:
        fmt = np.lib.format
        if fmt.read_magic(src) != (1, 0):
            raise ValueError("无效的数组头")
        dims, fortran, kind = fmt.read_array_header_1_0(src)
        if dims != shape or fortran or kind != dtype:
            raise ValueError("数组规格不符")
        n = int(np.prod(dims)) * kind.itemsize
        raw = src.read(n+1)
        if len(raw) != n:
            raise ValueError("数组长度不符")
        return np.frombuffer(raw, dtype=kind).reshape(dims)


def paired(image, prediction):
    images, z = read_input(image, SIZE)
    shape = (len(z), SIZE, SIZE)
    with zipfile.ZipFile(io.BytesIO(prediction)) as archive:
        with archive.open("mask.npy") as stream:
            mask = read_array(stream, SIZE, label_shape=shape)
        with archive.open("z_index.npy") as stream:
            saved_z = read_array(stream, SIZE, indices=True)
        with archive.open("threshold.npy") as stream:
            threshold = np.load(io.BytesIO(stream.read(512)), allow_pickle=False)
        bound = "input_sha256.npy" in archive.namelist()
        if bound and member(archive, "input_sha256.npy", (32,), np.uint8).tobytes() != hashlib.sha256(image).digest():
            raise ValueError("预测与检查不匹配")
    if mask.max() > 1 or not np.array_equal(saved_z, z) or threshold.shape or float(threshold) != .5:
        raise ValueError("存档格式或层号不匹配")
    # 这个标识同时约束原始影像与预测，旧版无指纹的预测仅支持二维显示。
    return images, z, mask, hashlib.sha256(prediction).hexdigest() if bound else None


def restore(image, images, z, mask):
    with zipfile.ZipFile(io.BytesIO(image)) as archive:
        left, top = map(int, member(archive, "crop_xy.npy", (2,), np.int32))
        t1ce = member(archive, "t1ce_lps_1mm.npy", GRID, np.float32)
    if z[-1] >= GRID[0] or not np.isfinite(t1ce).all():
        raise ValueError("无效的 LPS 网格")
    region, native = crop_regions(left, top, z)
    crop = np.zeros_like(images[:, 1])
    crop[region] = t1ce[native]
    valid = crop != 0
    values = crop[valid]
    std = float(values.std(dtype=np.float64)) if values.size else 0
    if std < 1e-7 or values.size != np.count_nonzero(t1ce):
        raise ValueError("T1ce 空间信息不完整")
    crop[valid] = (values - float(values.mean(dtype=np.float64))) / std
    if not np.allclose(crop, images[:, 1], rtol=1e-5, atol=1e-6):
        raise ValueError("T1ce 与模型实际输入不符")
    return t1ce, place_mask(mask, region, native)


def crop_regions(left, top, z):
    y0, y1 = max(0, top), min(GRID[1], top+SIZE)
    x0, x1 = max(0, left), min(GRID[2], left+SIZE)
    if y0 >= y1 or x0 >= x1:
        raise ValueError("无效的裁剪范围")
    region = np.s_[:, y0-top:y1-top, x0-left:x1-left]
    native = np.s_[z, y0:y1, x0:x1]
    return region, native


def restore_mask(image, z, mask):
    """只在同一输入已通过 restore 的 T1ce 和空间校验后使用。"""
    with zipfile.ZipFile(io.BytesIO(image)) as archive:
        left, top = map(int, member(archive, "crop_xy.npy", (2,), np.int32))
    return place_mask(mask, *crop_regions(left, top, z))


def place_mask(mask, region, native):
    tumor = np.zeros(GRID, dtype=np.uint8)
    tumor[native] = mask[region]
    if np.count_nonzero(tumor) != np.count_nonzero(mask):
        raise ValueError("预测超出原图")
    return tumor


def measure(tumor):
    count = int(np.count_nonzero(tumor))
    if not count:
        return dict(volume_ml=0, size_mm=[0, 0, 0], side=None, z_range=None)
    axes = [np.flatnonzero(tumor.any(axis=dims)) for dims in [(0, 1), (0, 2), (1, 2)]]
    x, _, z = axes
    # LPS 中 X 正方向指向患者左侧。仅描述相对图像中线的位置，不推断脑叶。
    side = "左侧" if x[0] >= 120 else "右侧" if x[-1] < 120 else "跨图像中线"
    return dict(volume_ml=count/1000, size_mm=[int(a[-1]-a[0]+1) for a in axes],
                side=side, z_range=[int(z[0]), int(z[-1])])


def secondary(prediction, shape):
    """只从与原图绑定的预测包读取 2D 结果。上传包中的 mask 仅用于对照。"""
    with zipfile.ZipFile(io.BytesIO(prediction)) as archive:
        if "mask2d.npy" not in archive.namelist():
            return None
        other = member(archive, "mask2d.npy", shape, np.uint8)
    if other.max() > 1:
        raise ValueError("比较掩码无效")
    return other


def multiclass_labels(prediction, mask):
    with zipfile.ZipFile(io.BytesIO(prediction)) as archive:
        if "labels.npy" not in archive.namelist():
            return None
        if "mask2d.npy" in archive.namelist():
            raise ValueError("不能混用分区和双模型存档")
        labels = member(archive, "labels.npy", mask.shape, np.uint8)
    if labels.max() > 3 or not np.array_equal(labels != 0, mask):
        raise ValueError("预测标签和全肿瘤不一致")
    return labels


def write_preview(image, prediction, output):
    if image.stat().st_size > MAX_BYTES or prediction.stat().st_size > MAX_BYTES:
        raise ValueError("文件过大")
    raw = image.read_bytes()
    saved = prediction.read_bytes()
    images, z, mask, pair = paired(raw, saved)
    info = dict(size=SIZE, z=z.tolist(), threshold=.5, counts=mask.sum(axis=(1, 2)).tolist())
    other = secondary(saved, mask.shape) if pair else None
    labels = multiclass_labels(saved, mask) if pair else None
    reference = None
    if labels is not None:
        info["multiclass"], reference = region_summary(raw, labels)
    truth = None
    if other is not None:
        counts = other.sum(axis=(1, 2)).tolist()
        common = (mask & other).sum(axis=(1, 2)).tolist()
        dual = info["comparison"] = dict(counts=counts, common=common)
        truth, meta = read_reference(raw, mask.shape)
        if truth is not None:
            meta = score_reference(truth, other, meta["source"])
            dual["seg_counts"] = truth.sum(axis=(1, 2)).tolist()
        dual.update(reference_state=meta.pop("state"), reference_source=meta.pop("source", None), **meta)
    if pair:
        try:
            _, tumor = restore(raw, images, z, mask)
            info.update(pair=pair, measurements=measure(tumor))
            if other is not None:
                dual["measurements"] = measure(restore_mask(raw, z, other))
        except (ValueError, KeyError, OSError, EOFError, zipfile.BadZipFile, RuntimeError, zlib.error, OverflowError):
            # 空间信息缺失时保留逐层预测，绝不借用另一模型的测量值。
            pass
    header = json.dumps(info).encode("ascii")
    output.write(struct.pack("<I", len(header)))
    output.write(header)
    output.write(memoryview(grayscale(images)).cast("B"))
    for layer in (mask, other, truth):
        if layer is not None:
            output.write(np.packbits(layer))
    # 两个独立位平面完整表示 0/1/2/3，不改变旧版二值预览的布局。
    for values in (labels, reference):
        if values is not None:
            output.write(np.packbits(values & 1))
            output.write(np.packbits(values >> 1))


if __name__ == "__main__":
    write_preview(Path(sys.argv[1]), Path(sys.argv[2]), sys.stdout.buffer)
