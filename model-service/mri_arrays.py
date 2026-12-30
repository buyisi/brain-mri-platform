"""推理和历史检查回放共用的数组解码与灰度映射，无需加载模型。"""

import io
import zipfile
import zlib

import numpy as np

MAX_BYTES = 48 * 1024**2
MAX_SLICES = 192


class InputError(ValueError):
    """允许直接返回给用户的输入格式提示。"""


def read_array(stream, size, *, indices=False, label_shape=None):
    """先限制 NPY 头部、形状和字节数，再读取数值。永远不反序列化对象。"""
    fmt = np.lib.format
    version = fmt.read_magic(stream)
    if version not in ((1, 0), (2, 0)):
        raise InputError("请选择 NumPy NPY v1 或 v2 数值数组。")
    header = fmt.read_array_header_1_0 if version == (1, 0) else fmt.read_array_header_2_0
    shape, fortran, dtype = header(stream)
    if label_shape is not None:
        if shape != label_shape or dtype != np.uint8:
            raise InputError("参考掩码必须是同尺寸的 uint8 数组。")
    elif indices:
        if len(shape) != 1 or not 1 <= shape[0] <= MAX_SLICES or dtype.kind not in "iu":
            raise InputError("z_index 应为一维整数数组。")
    elif (len(shape) not in (3, 4) or shape[-3:] != (4, size, size)
          or not 1 <= shape[0] <= MAX_SLICES or dtype != np.float32):
        raise InputError(f"需要 float32 四通道数组 [4,{size},{size}] 或 [N,4,{size},{size}]，最多 {MAX_SLICES} 层。")
    length = int(np.prod(shape)) * dtype.itemsize
    raw = stream.read(length + 1)
    if len(raw) != length:
        raise InputError("数组长度不符，请检查文件是否完整。")
    return np.frombuffer(raw, dtype=dtype).reshape(shape, order="F" if fortran else "C")


def read_input(payload, size):
    """只取影像和层号，不读取 NPZ 中的 mask、labels 或其他成员。"""
    try:
        stream = io.BytesIO(payload)
        z = None
        if payload.startswith(b"\x93NUMPY"):
            images = read_array(stream, size)
        else:
            with zipfile.ZipFile(stream) as archive:
                names = archive.namelist()
                if (len(names) > 16 or names.count("images.npy") != 1
                        or names.count("z_index.npy") > 1):
                    raise InputError("NPZ 需要唯一的 images 数组，可选 z_index。")
                with archive.open("images.npy") as src:
                    images = read_array(src, size)
                if "z_index.npy" in names:
                    with archive.open("z_index.npy") as src:
                        z = read_array(src, size, indices=True)
    except InputError:
        raise
    except Exception as exc:
        raise InputError("无法读取影像，请使用预处理后的 NPZ 或 NPY 文件。") from exc
    if images.ndim == 3:
        images = images[None]
    if z is None:
        z = np.arange(len(images), dtype=np.int32)
    if (len(z) != len(images) or z[0] < 0 or z[-1] > 2**31 - 1
            or np.any(z[1:] <= z[:-1])):
        raise InputError("z_index 需与切片数一致，且为非负、严格递增的层号。")
    if not np.isfinite(images).all() or images.max() > 65504 or images.min() < -65504:
        raise InputError("影像中有非有限值或超出混合精度范围的值。")
    return images, z.astype(np.int32)


def grayscale(images):
    """各通道单独按非零值拉伸，仅用于网页显示，不回传给模型。"""
    display = np.zeros(images.shape, dtype=np.uint8)
    for i in range(4):
        x = images[:, i]
        brain = x != 0
        if brain.any():
            values = x[brain]
            lo, hi = np.percentile(values, [1, 99])
            display[:, i][brain] = np.clip((values - lo) * 240 / max(hi - lo, 1e-6) + 10, 1, 255)
    return display


def read_reference(payload, shape):
    """只用于已完成预测的病例报告。没有合规参考时不虚构准确率。"""
    if payload.startswith(b"\x93NUMPY"):
        return None, {"state": "absent"}
    try:
        with zipfile.ZipFile(io.BytesIO(payload)) as archive:
            keys = archive.namelist()
            source = "seg" if "seg_source.npy" in keys else "mask"
            if "invalid_seg.npy" in keys:
                return None, {"state": "invalid", "source": "seg"}
            if "mask.npy" not in keys:
                if "labels.npy" not in keys:
                    return None, {"state": "absent"}
                if keys.count("labels.npy") != 1:
                    return None, {"state": "invalid", "source": source}
                with archive.open("labels.npy") as stream:
                    labels = read_array(stream, shape[-1], label_shape=shape)
                if labels.max() > 3:
                    return None, {"state": "invalid", "source": source}
                return (labels > 0).astype(np.uint8), {"source": source}
            if keys.count("mask.npy") != 1:
                return None, {"state": "invalid", "source": source}
            with archive.open("mask.npy") as stream:
                truth = read_array(stream, shape[-1], label_shape=shape)
        if truth.max() > 1:
            return None, {"state": "invalid", "source": source}
    except (InputError, ValueError, EOFError, OSError, RuntimeError, zipfile.BadZipFile, zlib.error):
        return None, {"state": "invalid"}
    return truth, {"source": source}


def score_reference(truth, pred, source):
    # 对整次检查汇总体素。同一份标注的所有非零类别均已合并为全肿瘤。
    tp = int(np.count_nonzero(truth & pred))
    actual = int(np.count_nonzero(truth))
    predicted = int(np.count_nonzero(pred))
    total = actual + predicted
    if not total:
        return {"state": "empty", "source": source}
    return dict(state="scored", source=source, dice=2 * tp / total, iou=tp / (total - tp),
                reference_voxels=actual, overlap_voxels=tp,
                precision=tp / predicted if predicted else None,
                recall=tp / actual if actual else None)


def reference_metrics(payload, pred):
    truth, meta = read_reference(payload, pred.shape)
    return meta if truth is None else score_reference(truth, pred, meta["source"])

def read_region_reference(payload, shape):
    """只在预测后读取上传包。旧二值参考不推测具体类别。"""
    if payload is None:
        return None, "absent"
    wt, info = read_reference(payload, shape)
    if wt is None:
        return None, info["state"]
    try:
        with zipfile.ZipFile(io.BytesIO(payload)) as archive:
            count = archive.namelist().count("labels.npy")
            if not count:
                return None, "binary"
            if count != 1:
                return None, "invalid"
            with archive.open("labels.npy") as src:
                labels = read_array(src, shape[-1], label_shape=shape)
        if labels.max() > 3 or not np.array_equal(labels != 0, wt):
            return None, "invalid"
        return labels, "available"
    except (InputError, ValueError, EOFError, OSError, RuntimeError, zipfile.BadZipFile, zlib.error):
        return None, "invalid"


def region_summary(payload, labels):
    if labels.dtype != np.uint8 or labels.max() > 3:
        raise InputError("多类别预测标签无效。")
    truth, state = read_region_reference(payload, labels.shape)
    regions = {}
    for key, code in (("NCR", 1), ("ED", 2), ("ET", 3), ("TC", None)):
        pred = labels == code if code else (labels == 1) | (labels == 3)
        item = dict(voxels=int(pred.sum()))
        if truth is not None:
            target = truth == code if code else (truth == 1) | (truth == 3)
            item.update(score_reference(target, pred, "labels"))
        regions[key] = item
    return dict(reference=state, regions=regions), truth

