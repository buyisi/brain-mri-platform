"""将一批 DICOM 单帧灰度影像转换成 JSON 索引与连续像素块。"""
from collections import defaultdict
from io import BytesIO
import json
import math
import struct
import sys
import warnings

import numpy as np
import pydicom
from pydicom.uid import ExplicitVRLittleEndian, ImplicitVRLittleEndian, ExplicitVRBigEndian


class InputError(ValueError):
    """可安全展示的错误，避免向网页、日志输出文件名和患者内容。"""


def number(value, fallback=None):
    try:
        x = float(value)
        return x if math.isfinite(x) else fallback
    except (ValueError, TypeError):
        return fallback


def vector(value, length):
    try:
        v = np.asarray(value, dtype=float)
        if v.shape == (length,) and np.isfinite(v).all():
            return v
    except (TypeError, ValueError):
        pass
    return None


def first(ds, name):
    elem = ds.data_element(name) if name in ds else None
    if not elem or not elem.VM:
        return None
    return number(elem.value[0] if elem.VM > 1 else elem.value)


def decode(content):
    """仅接收标准 Part 10、无压缩、单帧灰度文件，保留像素的正负号。"""
    ds = pydicom.dcmread(BytesIO(content))
    if ds.file_meta.get("TransferSyntaxUID") not in (
        ExplicitVRLittleEndian, ImplicitVRLittleEndian, ExplicitVRBigEndian
    ):
        raise InputError("目前只支持未压缩的 DICOM，请先导出为无压缩格式。")
    if int(ds.get("NumberOfFrames", 1)) != 1:
        raise InputError("暂不支持多帧文件，请使用每张切片一个文件的序列。")
    if ds.PhotometricInterpretation not in ("MONOCHROME1", "MONOCHROME2") or ds.SamplesPerPixel != 1:
        raise InputError("只支持单通道灰度影像。")
    if ds.BitsAllocated not in (8, 16) or not (1 <= ds.BitsStored <= ds.BitsAllocated):
        raise InputError("仅支持 8 位或 16 位存储的灰度切片。")
    if ds.HighBit != ds.BitsStored - 1 or ds.PixelRepresentation not in (0, 1):
        raise InputError("像素位深或符号字段不合法。")
    if "ModalityLUTSequence" in ds or ds.get("VOILUTFunction", "LINEAR") != "LINEAR":
        raise InputError("当前仅支持线性灰度映射。")
    if not all(ds.get(k) for k in ("StudyInstanceUID", "SeriesInstanceUID", "SOPInstanceUID")):
        raise InputError("缺少检查、序列或切片的唯一标识。")
    size = ds.Rows * ds.Columns * ds.BitsAllocated // 8
    if not (0 < ds.Rows <= 4096 and 0 < ds.Columns <= 4096) or len(ds.PixelData) != size + size % 2:
        raise InputError("影像尺寸过大，或像素数据长度与图像尺寸不符。")

    pixels = ds.pixel_array
    signed = bool(ds.PixelRepresentation)
    data = pixels.astype("<i2" if signed else "<u2", copy=False).tobytes()
    slope, intercept = number(ds.get("RescaleSlope", 1)), number(ds.get("RescaleIntercept", 0))
    if not slope or intercept is None:
        raise InputError("灰度转换参数异常。")
    low, high = int(pixels.min()), int(pixels.max())
    a, b = sorted((low * slope + intercept, high * slope + intercept))
    if not np.isfinite([a, b, b-a]).all():
        raise InputError("灰度值超出显示范围。")
    spacing = vector(ds.get("PixelSpacing"), 2)
    if spacing is not None and not np.all(spacing > 0):
        spacing = None
    meta = dict(
        rows=int(ds.Rows), columns=int(ds.Columns), signed=signed,
        invert=ds.PhotometricInterpretation == "MONOCHROME1",
        spacing=spacing.tolist() if spacing is not None else None,
        slope=slope, intercept=intercept, minimum=low, maximum=high,
        low=a, high=b, width=first(ds, "WindowWidth"), center=first(ds, "WindowCenter"),
        instance=number(ds.get("InstanceNumber")), position=None,
    )
    return dict(
        case=(str(ds.StudyInstanceUID), str(ds.get("PatientID", "")), str(ds.get("PatientName", ""))),
        study=dict(patientId=str(ds.get("PatientID", ""))[:64], sex=str(ds.get("PatientSex", "")),
                   age=str(ds.get("PatientAge", "")), date=str(ds.get("StudyDate", "")),
                   description=str(ds.get("StudyDescription", ""))[:80]),
        series=str(ds.SeriesInstanceUID), uid=str(ds.SOPInstanceUID),
        name=str(ds.get("SeriesDescription", ""))[:80], modality=str(ds.get("Modality", ""))[:12],
        seriesNumber=number(ds.get("SeriesNumber")), orientation=vector(ds.get("ImageOrientationPatient"), 6),
        origin=vector(ds.get("ImagePositionPatient"), 3), meta=meta, data=data,
    )


def sort_stack(items):
    """斜切层面也按法向量的投影排序，缺少几何信息再用层号。"""
    base = items[0]
    ref = base["orientation"]
    for item in items:
        if any(item["meta"][key] != base["meta"][key] for key in ("rows", "columns", "spacing")):
            raise InputError("同一序列的尺寸或像素间距不同，请分开导入。")
        orientation = item["orientation"]
        if ref is not None and orientation is not None and not np.allclose(ref, orientation, atol=1e-4):
            raise InputError("同一序列存在不同扫描方向，请分开导入。")
    if len(items) == 1:
        return "single"
    if ref is not None and all(x["origin"] is not None and x["orientation"] is not None for x in items):
        normal = np.cross(ref[:3], ref[3:])
        if not np.isclose(np.linalg.norm(normal), 1, atol=1e-3):
            raise InputError("影像方向向量异常，无法确定切片顺序。")
        for x in items:
            x["meta"]["position"] = round(float(np.dot(x["origin"], normal)), 5)
        items.sort(key=lambda x: x["meta"]["position"])
        if len({x["meta"]["position"] for x in items}) != len(items):
            raise InputError("同一序列有重复层面，请按时相或回波分开导入。")
        return "geometry"
    instances = [x["meta"]["instance"] for x in items]
    if None in instances or len(set(instances)) != len(items):
        raise InputError("缺少空间位置，且切片序号缺失或重复，无法可靠排序。")
    items.sort(key=lambda x: x["meta"]["instance"])
    return "instance"


def parse(files):
    groups, seen = defaultdict(list), set()
    case, study, total = None, None, 0
    for i, content in enumerate(files, 1):
        if i > 512:
            raise InputError("一次最多选择 512 张切片。")
        try:
            item = decode(content)
        except InputError as exc:
            raise InputError(f"第 {i} 个文件：{exc}") from None
        except Exception:
            raise InputError(f"第 {i} 个文件不是有效的单帧 DICOM，或缺少必需字段。") from None
        total += len(item["data"])
        if total > 128 * 1024**2:
            raise InputError("展开后的像素超过 128 MiB，请减少切片数量。")
        if case is None:
            case, study = item["case"], item["study"]
        if case != item["case"]:
            raise InputError("检测到不同患者或不同检查，请每次只导入同一次检查。")
        if item["uid"] in seen:
            raise InputError("检测到重复切片，请去重后再导入。")
        seen.add(item["uid"])
        groups[item["series"]].append(item)
    if not groups:
        raise InputError("请至少选择一个 DICOM 文件。")

    series, buffers = [], []
    for items in sorted(groups.values(), key=lambda g: (g[0]["seriesNumber"] or 0, g[0]["series"])):
        order = sort_stack(items)
        top = items[0]
        series.append(dict(name=top["name"], number=top["seriesNumber"], modality=top["modality"],
                           order=order, slices=[item["meta"] for item in items]))
        buffers.extend(item["data"] for item in items)
    return {"study": study, "series": series}, buffers


def read_stream(stream):
    # Java 将每个文件编码成 4 字节大端长度和原始内容，不传客户端文件路径。
    while header := stream.read(4):
        size = struct.unpack(">I", header)[0]
        if not 0 < size <= 16 * 1024**2:
            raise InputError("单个文件应在 0 到 16 MiB 之间。")
        data = stream.read(size)
        if len(data) != size:
            raise InputError("上传数据不完整。")
        yield data


def packet(index):
    # JSON 尾部按偶数字节对齐，使前端能直接用 16 位类型数组读取像素。
    header = json.dumps(index, ensure_ascii=False, separators=(",", ":"), allow_nan=False).encode()
    header += b" " * (len(header) % 2)
    return struct.pack("<I", len(header)) + header


def main():
    warnings.simplefilter("ignore", UserWarning)
    try:
        if "--demo" in sys.argv:
            from demo import sample_files
            files = (data for _, data in sample_files())
        else:
            files = read_stream(sys.stdin.buffer)
        index, blocks = parse(files)
        sys.stdout.buffer.write(packet(index))
        for block in blocks:
            sys.stdout.buffer.write(block)
    except InputError as exc:
        sys.stdout.buffer.write(str(exc).encode("utf-8"))
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
