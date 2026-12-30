"""仅打包本机已核对的 59 张公开教学片，不保留原始 DICOM 文件头。"""
from hashlib import sha256
from pathlib import Path
import argparse

from .dicom_reader import packet, parse


# 本机 Zenodo 16956 的 T1W_FFE / T2W_TSE 子集，排除定位片。
# 与文件名和顺序无关。拒绝把其他目录或恰巧同名的私人检查发布为示例。
SAMPLE = "fe425ea03514421dfdf898bcd8d7ddc411828eb6ef6adb4b3884ee166660f270"
DEST = Path(__file__).resolve().parents[1] / "outputs" / "reading" / "head-mri.bin"


def pack(folder):
    paths = sorted(folder.glob("*.dcm"))
    if len(paths) != 59 or any(p.is_symlink() or p.stat().st_size > 200_000 for p in paths):
        raise ValueError("仅支持指定的 T1/T2 教学数据。其他检查请从 MRI 阅片导入。")
    files = [p.read_bytes() for p in paths]
    signature = sha256(b"".join(sorted(sha256(data).digest() for data in files))).hexdigest()
    if signature != SAMPLE:
        raise ValueError("未匹配公开教学子集，未写入任何影像。")
    index, blocks = parse(files)
    index["study"] = {"description": "头部 MRI · T1 / T2", "total": len(files)}
    return packet(index) + b"".join(blocks)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    content = pack(parser.parse_args().folder)
    DEST.parent.mkdir(parents=True, exist_ok=True)
    temp = DEST.with_suffix(".tmp")
    temp.write_bytes(content)
    temp.replace(DEST)
    print("教学阅片数据已就绪，T1 32 张、T2 27 张。")
