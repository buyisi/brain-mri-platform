"""把一次 BraTS GLI 检查转为平台内部格式。临时目录只由本机 Java 创建。"""
import gzip
from pathlib import Path
import struct
import sys
import zlib

import numpy as np

from .pipeline import convert, match_cases


def validate_volume(path):
    """限定单文件 NIfTI-1 与展开规模，在交给 SimpleITK 之前拒绝异常头和截断输入。"""
    limit = 64 * 1024 ** 2
    opener = gzip.open if path.suffix.lower() == ".gz" else open
    with opener(path, "rb") as stream:
        head = stream.read(352)
        if len(head) != 352 or head[344:348] != b"n+1\0":
            raise ValueError("请上传完整的单文件 NIfTI-1 影像。")
        order = "<" if struct.unpack_from("<i", head)[0] == 348 else ">"
        if struct.unpack_from(order+"i", head)[0] != 348:
            raise ValueError("无法读取 NIfTI-1 文件头。")
        dim, x, y, z, *extra = struct.unpack_from(order+"8h", head, 40)
        dtype, bits = struct.unpack_from(order+"hh", head, 70)
        offset = struct.unpack_from(order+"f", head, 108)[0]
        expected = {2:8, 4:16, 8:32, 16:32, 256:8, 512:16, 768:32}
        if (dim != 3 or not 1 <= min(x,y,z) or max(x,y,z) > 512 or x*y*z > 16_000_000
                or any(v not in (0,1) for v in extra) or expected.get(dtype) != bits
                or not 352 <= offset <= limit or not offset.is_integer()):
            raise ValueError("需要 BraTS 三维单通道影像，请检查尺寸、数据类型和文件头。")
        need = int(offset) + x*y*z*(bits//8)
        if need > limit:
            raise ValueError("展开后每个 NIfTI 文件最多 64 MiB。")
        total = len(head)
        while total <= limit and (block := stream.read(1024**2)):
            total += len(block)
        if total < need or total > limit:
            raise ValueError("NIfTI 文件被截断或展开后过大。")


def prepare_upload(folder):
    # 仅临床前教学用的 GLI 命名约定。seg 不存在时完全省略 mask，不创建全零真值。
    inputs = list(folder.glob("*.nii*"))
    cases = match_cases(inputs, require_seg=False)
    if len(cases) != 1 or cases[0].scheme != "gli" or len(cases[0].files) != len(inputs):
        raise ValueError("请只选择同一次 BraTS GLI 检查的四个模态，可另加 seg。")
    case = cases[0]
    reference = case.files.get("seg")
    for p in inputs:
        if p != reference:
            validate_volume(p)
    try:
        if reference:
            validate_volume(reference)
        arrays, _ = convert(case, 224, require_seg=False, keep_source=True)
    except (ValueError, OSError, EOFError, RuntimeError, zlib.error):
        if not reference:
            raise
        # 标注不可用时单独复验全部 MRI，四通道自身有错误仍须拒绝。
        del case.files["seg"]
        arrays, _ = convert(case, 224, require_seg=False, keep_source=True)
        arrays["invalid_seg"] = np.uint8(1)
    if reference:
        arrays["seg_source"] = np.uint8(1)
    if len(arrays["images"]) > 192:
        raise ValueError("保留层数超过 192，当前模型无法处理这次检查。")
    # labels 保存 GLI 互斥类别，mask 仍为旧版全肿瘤对照。预测前仅解码 images 和 z_index。
    path = folder / "input.npz"
    np.savez_compressed(path, **arrays)
    if path.stat().st_size > 48 * 1024**2 and "t1ce_lps_1mm" in arrays:
        # 可选原图过大时仍然保留原来的二维推理通路。
        del arrays["t1ce_lps_1mm"], arrays["crop_xy"]
        np.savez_compressed(path, **arrays)
    if path.stat().st_size > 48 * 1024**2:
        raise ValueError("预处理结果超过 48 MiB，请核对 BraTS 输入。")
    return path


if __name__ == "__main__":
    try:
        prepare_upload(Path(sys.argv[1]))
    except ValueError as error:
        print(str(error)[:180])
        sys.exit(2)
    except (OSError, EOFError, RuntimeError, zlib.error):
        print("无法读取这组 NIfTI，请检查文件是否完整、已解压且属于同一次检查。")
        sys.exit(2)
