"""BraTS GLI 预处理。按病例处理，每次只在内存中保留一个病例。"""
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
import csv
import json
import random
import re

import numpy as np
import SimpleITK as sitk

CHANNELS = ("t1", "t1ce", "t2", "flair")
# 传统 BraTS 用下划线，2023 GLI 的文件名和标签编码有变化。
SCHEMES = {
    "classic": {"t1":"t1", "t1ce":"t1ce", "t2":"t2", "flair":"flair", "seg":"seg"},
    "gli": {"t1n":"t1", "t1c":"t1ce", "t2w":"t2", "t2f":"flair", "seg":"seg"},
}


@dataclass
class Case:
    name: str
    patient: str
    scheme: str
    files: dict


def discover(root: Path):
    """用文件名前缀配对，不能只按目录中的排列顺序匹配通道。"""
    if not root.is_dir():
        raise ValueError(f"找不到数据目录 {root}")
    return match_cases(p for p in sorted(root.rglob("*")) if p.is_file())


def match_cases(paths, *, require_seg=True):
    """部分解压工具会把外层 .nii 当作目录，实际影像保存在里面。"""
    cases, folders = {}, {}
    for path in paths:
        if path.name.startswith(".") or "__MACOSX" in path.parts:
            continue
        logical = path
        inner = re.fullmatch(r".+_brain_(t1ce|t1|t2|flair)\.nii(?:\.gz)?", path.name, re.I)
        if inner and re.fullmatch(r"BraTS-GLI-\d+-\d+-(t1c|t1n|t2w|t2f)\.nii", path.parent.name, re.I):
            logical = path.parent
        match = re.fullmatch(r"(.+)([_-])(t1n|t1c|t2w|t2f|t1|t1ce|t2|flair|seg)\.nii(?:\.gz)?",
                             logical.name, re.I)
        if match is None:
            continue
        name, separator, tag = match.groups()
        scheme = "gli" if separator == "-" else "classic"
        key = SCHEMES[scheme].get(tag.lower())
        if inner and logical != path and inner.group(1).lower() != key:
            raise ValueError(f"{name} 内外层影像的模态不一致。")
        if not key:
            raise ValueError(f"{name} 的文件名混用了不同命名规则。")
        # 同一 GLI 患者的多个时间点必须在同一集合；传统版每个标准病例号代表一位患者。
        patient = re.sub(r"^(BraTS-GLI-\d+)-\d+$", r"\1", name, flags=re.I).casefold()
        case = cases.setdefault(name.casefold(), Case(name, patient, scheme, {}))
        if key in case.files or case.scheme != scheme:
            raise ValueError(f"{name} 的通道 {key} 重复，或同一病例有不同命名规则。")
        if folders.setdefault(name.casefold(), logical.parent) != logical.parent:
            raise ValueError(f"{name} 的文件来自不同目录。")
        case.files[key] = path
    if not cases:
        raise ValueError("没有识别到 BraTS NIfTI 文件，请解压带 seg 标注的训练数据。")
    for case in cases.values():
        missing = set((*CHANNELS, "seg") if require_seg else CHANNELS) - case.files.keys()
        if missing:
            raise ValueError(f"{case.name} 缺少 {', '.join(sorted(missing))}。请选择有标注的训练数据。")
    if len({c.scheme for c in cases.values()}) != 1:
        raise ValueError("请分开处理不同版本的 BraTS，以防相同受试者重复出现。")
    return list(cases.values())


def split_cases(cases, seed=42, limit=10):
    """先按患者分组再打乱。limit=0 表示全部；不足三人时只输出质检数据。"""
    by_patient = defaultdict(list)
    for case in cases:
        by_patient[case.patient].append(case)
    people = sorted(by_patient)
    random.Random(seed).shuffle(people)
    if limit < 0:
        raise ValueError("患者上限不能为负数。")
    if limit:
        people = people[:limit]
    count = len(people)
    reserved = max(1, round(count * .1))
    result = []
    for i, patient in enumerate(people):
        if count < 3:
            split = "preview"
        elif i >= count - reserved:
            split = "test"
        elif i >= count - 2 * reserved:
            split = "val"
        else:
            split = "train"
        for case in sorted(by_patient[patient], key=lambda c: c.name):
            result.append((case, split))
    return result


def read_volume(path, ref=None):
    """检查空间网格。只有形状相同不能证明每个像素对应相同的位置。"""
    image = sitk.ReadImage(str(path))
    if image.GetDimension() != 3 or image.GetNumberOfComponentsPerPixel() != 1:
        raise ValueError(f"{path.name} 需要三维单通道 NIfTI。")
    if ref is not None:
        for field in ("GetSize", "GetSpacing", "GetOrigin", "GetDirection"):
            if not np.allclose(getattr(ref, field)(), getattr(image, field)(), rtol=0, atol=1e-4):
                raise ValueError(f"{path.name} 空间网格不一致（{field}），请核对配准。")
    # 仅排列或翻转坐标轴，不对离散标签做插值。数组顺序为 [z, y, x]。
    canonical = sitk.DICOMOrient(image, "LPS")
    data = sitk.GetArrayFromImage(canonical)
    if not np.isfinite(data).all():
        raise ValueError(f"{path.name} 存在 NaN 或无穷值。")
    return image, canonical, data


def crop_box(brain, size):
    """按影像的非零范围选择窗口，绝不使用肿瘤标签决定裁剪位置。"""
    if size < 16 or size % 16:
        raise ValueError("输出边长必须为 16 的正整数倍。")
    keep = np.flatnonzero(brain.any(axis=(1, 2)))
    if not len(keep):
        raise ValueError("全部输入影像均为空。")
    y, x = np.nonzero(brain.any(axis=0))
    spans = [int(a.max()-a.min()+1) for a in (y, x)]
    if max(spans) > size:
        raise ValueError(f"脑区范围 {spans} 超过边长 {size}，请增大 --size，避免截断脑组织。")
    # 允许窗口延伸到原图外部，超出的部分补零。
    top, left = (int((a.max()+a.min()+1-size)//2) for a in (y,x))
    return keep, top, left


def extract(array, indices, top, left, size):
    """相同的裁剪参数同时用于四个通道和标注。"""
    _, h, w = array.shape
    y0, y1 = max(0,top), min(h,top+size)
    x0, x1 = max(0,left), min(w,left+size)
    result = np.zeros((len(indices), size, size), dtype=array.dtype)
    result[:, y0-top:y1-top, x0-left:x1-left] = array[indices, y0:y1, x0:x1]
    return result


def geometry(image):
    return dict(size_xyz=image.GetSize(), spacing_xyz=image.GetSpacing(),
                origin_xyz=image.GetOrigin(), direction=image.GetDirection())


def convert(case, size, *, require_seg=True, keep_source=False):
    """输出 float32 的 [切片,通道,高,宽] 与两种 uint8 标签。"""
    # 用第一幅影像确定参照网格。训练必须有标注，在线推理可完全不提供。
    ref, canonical, first = read_volume(case.files[CHANNELS[0]])
    volumes = [first]
    brain = first != 0
    for key in CHANNELS[1:]:
        _, _, data = read_volume(case.files[key], ref)
        if data.shape != first.shape:
            raise ValueError(f"{case.name} 重排方向后形状不匹配。")
        brain |= data != 0
        volumes.append(data)

    keep, top, left = crop_box(brain, size)
    labels = None
    if "seg" in case.files:
        _, _, seg = read_volume(case.files["seg"], ref)
        allowed = [0,1,2,3] if case.scheme == "gli" else [0,1,2,4]
        if not np.isin(seg, allowed).all():
            raise ValueError(f"{case.name} 标签超出允许值 {allowed}，请核对数据版本。")
        labels = extract(seg.astype(np.uint8), keep, top, left, size)
        if np.count_nonzero(labels) != np.count_nonzero(seg):
            raise ValueError(f"{case.name} 裁剪或去空层会丢失标签，请检查配准和标注。")
    elif require_seg:
        raise ValueError("训练数据必须有 seg 标注。")
    images = np.zeros((len(keep), len(CHANNELS), size, size), dtype=np.float32)
    stats = {}
    for channel, (key, data) in enumerate(zip(CHANNELS, volumes)):
        # 在该患者该模态的所有非零体素上计算 z-score。背景仍为 0。
        plane = extract(data, keep, top, left, size).astype(np.float32)
        valid = plane != 0
        values = plane[valid]
        if not values.size or not np.isfinite(values).all():
            raise ValueError(f"{case.name} 的 {key} 为空或越界。")
        mean, std = float(values.mean(dtype=np.float64)), float(values.std(dtype=np.float64))
        if std < 1e-7:
            raise ValueError(f"{case.name} 的 {key} 非零区域没有灰度变化。")
        images[:, channel][valid] = (values - mean) / std
        stats[key] = dict(mean=mean, std=std, nonzero=int(values.size))
    arrays = dict(images=images, z_index=keep.astype(np.int32))
    # 在线存档只给经过空间校验的标准 GLI 网格附加物理标尺。保留采集强度，绝不使用 seg 重建。
    if (keep_source and canonical.GetSize() == (240, 240, 155)
            and np.allclose(canonical.GetSpacing(), 1, atol=1e-5, rtol=0)
            and np.allclose(canonical.GetDirection(), np.eye(3).ravel(), atol=1e-5, rtol=0)):
        arrays["t1ce_lps_1mm"] = volumes[1].astype(np.float32)
        arrays["crop_xy"] = np.array([left, top], dtype=np.int32)
    meta = dict(source_grid=geometry(ref), lps_grid=geometry(canonical), top=top, left=left,
                size=size, stats=stats, source_slices=int(first.shape[0]), slices=len(keep))
    if labels is not None:
        mask = (labels > 0).astype(np.uint8)
        arrays.update(mask=mask, labels=labels)
        meta.update(positive=int(mask.any(axis=(1,2)).sum()),
                    foreground=int(mask.sum()), pixels=int(mask.size))
    return arrays, meta


def weights(rows):
    """只有训练集用平衡采样权重。保留所有非空切片，不人为改变评估分布。"""
    training = [row for row in rows if row["split"] == "train"]
    n_pos = sum(row["foreground"] > 0 for row in training)
    n_neg = len(training) - n_pos
    for row in rows:
        if row["split"] != "train":
            row["weight"] = ""
        elif n_pos and n_neg:
            n = n_pos if row["foreground"] else n_neg
            row["weight"] = len(training) / (2*n)
        else:
            row["weight"] = 1.0


def prepare(root, out, *, size=224, seed=42, limit=10, synthetic=False):
    """输出病例级压缩包和两个索引。已有目录不会被覆盖。"""
    cases = discover(root)
    if not synthetic and any(c.name.upper().startswith("SYN-") for c in cases):
        raise ValueError("检测到教学体模，请使用 demo 模式，避免与正式数据混合。")
    selected = split_cases(cases, seed, limit)
    out.mkdir(parents=True, exist_ok=False)
    rows, records = [], []
    for i, (case, split) in enumerate(selected, 1):
        arrays, meta = convert(case, size)
        folder = out / split
        folder.mkdir(exist_ok=True)
        relative = f"{split}/case-{i:03d}.npz"
        np.savez_compressed(out / relative, **arrays)
        record = dict(case=case.name, patient=case.patient, split=split, file=relative,
                      scheme=case.scheme, **meta)
        records.append(record)
        for j, z in enumerate(arrays["z_index"]):
            rows.append(dict(case=case.name, patient=case.patient, split=split, file=relative,
                             index=j, z=int(z), foreground=int(arrays["mask"][j].sum())))
        del arrays
        print(f"[{i}/{len(selected)}] {split}  {meta['slices']} slices, {meta['positive']} positive",
              flush=True)
    weights(rows)
    with (out / "slices.csv").open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    index = dict(synthetic=synthetic, seed=seed, limit=limit, channels=CHANNELS,
                 available_cases=len(cases), available_patients=len({c.patient for c in cases}),
                 task="whole tumor (label > 0)", orientation="LPS", cases=records)
    (out / "manifest.json").write_text(json.dumps(index, ensure_ascii=False, indent=2), encoding="utf8")
    return index
