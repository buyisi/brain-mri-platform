"""在独立暂存目录内建立原始 MR 序列索引和按空间排序的像素缓存。"""
from collections import Counter, defaultdict
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
import re
import shutil
import sys
import warnings

import pydicom

from .dicom_reader import InputError, decode, sort_stack

MAX_FILES = 2048
MAX_TOTAL = 512 * 1024**2
LOCALIZER = re.compile(r"survey|scout|locali[zs]er|(?:^|[\W_])loc(?:$|[\W_])|定位", re.I)


def digest(text):
    return sha256(text.encode("utf8")).hexdigest()


def prepare(folder):
    """输入文件名由服务器生成。仅返回不带患者身份的状态和索引。"""
    stacks = defaultdict(list)
    skipped = Counter()
    seen = {}
    owner = study = None
    source_bytes = received = decoded = 0
    files = sorted(folder.glob("*.dcm"))
    if not 1 <= len(files) <= MAX_FILES:
        raise InputError("一次请提交 1 到 2048 个文件。")
    for path in files:
        size = path.stat().st_size
        received += size
        if not 0 < size <= 16 * 1024**2 or received > MAX_TOTAL:
            raise InputError("单个 DICOM 限 16 MiB，整次检查限 512 MiB。")
        content = path.read_bytes()
        if content[128:132] != b"DICM":
            raise InputError("发现无效文件。目前仅支持带标准文件头的 DICOM。")
        ds = pydicom.dcmread(BytesIO(content), stop_before_pixels=True)
        if ds.get("Modality") != "MR":
            raise InputError("仅接受 MR 影像，请移除 CT 或其他非 MR 文件。")
        if str(ds.get("BodyPartExamined", "")).strip().upper() in {
            "KNEE", "ABDOMEN", "PELVIS", "SPINE", "CHEST", "BREAST", "LIVER", "SHOULDER", "ANKLE"
        }:
            raise InputError("部位信息与脑部 MRI 不符，请核对检查。")
        identity = tuple(str(ds.get(k, "")).strip() for k in (
            "StudyInstanceUID", "PatientID", "PatientName", "IssuerOfPatientID", "PatientBirthDate"))
        if not identity[0]:
            raise InputError("缺少检查 UID，无法核对归属。")
        if owner is not None and identity != owner:
            raise InputError("发现不同患者或不同检查，请一次仅选择一次检查。")
        owner = identity
        uid = str(ds.get("SOPInstanceUID", ""))
        if not uid or not ds.get("SeriesInstanceUID"):
            raise InputError("缺少序列或实例 UID。")
        checksum = sha256(content).digest()
        if uid in seen:
            if seen[uid] != checksum:
                raise InputError("同一实例 UID 对应不同文件，请核对来源。")
            skipped["重复实例"] += 1
            path.unlink()
            continue
        seen[uid] = checksum
        if any(LOCALIZER.search(str(ds.get(k, ""))) for k in ("SeriesDescription", "ProtocolName", "ImageType")):
            skipped["定位片"] += 1
            path.unlink()
            continue
        item = decode(content)
        block = item.pop("data")
        decoded += len(block)
        if decoded > MAX_TOTAL:
            raise InputError("展开后的像素超过 512 MiB。")
        source_bytes += size
        if study is None:
            study = {"date": item["study"]["date"], "description": "脑部 MRI"}
        # 逐片解码，排序完成后顺序拼接文件，不把整套检查装入解释器内存。
        item["cache"] = path.with_suffix(".part")
        item["cache"].write_bytes(block)
        item["meta"]["source"] = path.stem
        stacks[item["series"]].append(item)

    if not stacks:
        raise InputError("没有可阅片的 MR 序列，请检查是否只选择了定位片。")
    groups = []
    for items in sorted(stacks.values(), key=lambda group: (group[0]["seriesNumber"] or 0, group[0]["series"])):
        order = sort_stack(items)
        first = items[0]
        with (folder / f"{len(groups)}.raw").open("xb") as output:
            for item in items:
                with item["cache"].open("rb") as f:
                    shutil.copyfileobj(f, output)
                item["cache"].unlink()
        groups.append(dict(name=first["name"], number=first["seriesNumber"], modality="MR",
                           order=order, slices=[it["meta"] for it in items]))
    count = sum(map(len, stacks.values()))
    reason = (f"仅有 {len(groups)} 组序列，分割需要 T1、T1ce、T2、FLAIR 四组影像。"
              if len(groups) < 4 else "尚未完成 T1、T1ce、T2、FLAIR 四序列核验。")
    message = "暂不能分割。" + reason
    index = dict(study=study, series=groups, total=count, message=message,
                 warnings=[f"已忽略{key} {n} 张" for key, n in skipped.items()])
    (folder / "index.json").write_text(json.dumps(index, ensure_ascii=False, allow_nan=False), encoding="utf8")
    return dict(total=count, size=source_bytes, message=message, studyKey=digest(owner[0]),
                patientKey=digest(owner[1] + "\0" + owner[3]) if owner[1] else "")


def main():
    warnings.simplefilter("ignore", UserWarning)
    try:
        result = prepare(Path(sys.argv[1]))
    except InputError as exc:
        print(str(exc))
        return 2
    except OSError:
        print("无法保存检查，请检查本机磁盘空间。")
        return 3
    except Exception:
        print("DICOM 解析失败，请检查文件是否完整并包含必要字段。")
        return 2
    print(json.dumps(result, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
