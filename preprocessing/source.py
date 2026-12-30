"""支持已解压的目录，以及仅提取选中患者文件的 ZIP 模式。"""
from contextlib import contextmanager
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory
from zipfile import ZipFile

from .pipeline import match_cases, split_cases


@contextmanager
def open_source(path, seed, limit, scratch):
    if path.is_dir():
        yield path
        return
    if path.suffix.lower() != ".zip" or not path.is_file():
        raise ValueError("请指定训练数据目录或官方训练集 ZIP 文件。")
    with ZipFile(path) as zf, TemporaryDirectory(dir=scratch) as temp:
        members = {}
        for info in zf.infolist():
            if info.is_dir() or not info.filename.lower().endswith((".nii", ".nii.gz")):
                continue
            part = Path(info.filename)
            if part.is_absolute() or part.drive or ".." in part.parts or part in members:
                raise ValueError("压缩包内存在异常路径或重复文件。")
            members[part] = info
        chosen = split_cases(match_cases(sorted(members)), seed, limit)
        for i, (case, _) in enumerate(chosen):
            # 只写入新生成的临时文件夹，不使用压缩包内的目录作为落盘路径。
            folder = Path(temp) / str(i)
            folder.mkdir()
            for part in case.files.values():
                info = members[part]
                if info.file_size > 256*1024**2:
                    raise ValueError("单个体积超过 256 MiB，请确认格式。")
                dest = part.name
                if part.parent.name.lower().endswith(".nii"):
                    dest = part.parent.name + (".gz" if dest.lower().endswith(".gz") else "")
                if ":" in dest or Path(dest).name != dest:
                    raise ValueError("不支持的文件名。")
                with zf.open(info) as src, (folder/dest).open("xb") as dst:
                    shutil.copyfileobj(src, dst)
        yield Path(temp)
