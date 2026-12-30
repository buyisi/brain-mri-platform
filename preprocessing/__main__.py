"""在项目根目录运行 python -m preprocessing，默认读取 archive 中的 10 位患者。"""
import argparse
from contextlib import ExitStack
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import webbrowser
from zipfile import BadZipFile

from .demo import generate
from .pipeline import prepare
from .review import build_review
from .source import open_source
from .verify import validate


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=Path("archive"), help="训练数据文件夹或 ZIP")
    parser.add_argument("--out", type=Path, help="新的输出文件夹")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--limit", type=int, default=10, help="患者人数上限，0 表示全量")
    parser.add_argument("--size", type=int, help="裁剪边长，默认 224，演示数据默认 128")
    parser.add_argument("--demo", action="store_true", help="只使用合成体模")
    parser.add_argument("--show", action="store_true", help="处理后打开离线标签检查页")
    args = parser.parse_args()
    size = args.size if args.size is not None else (128 if args.demo else 224)
    out = (args.out or Path("outputs/step3-demo" if args.demo else "outputs/step3")).resolve()
    if out.exists():
        raise ValueError("输出目录已存在，请打开其中的 qc/index.html 或用 --out 指定新目录。")
    out.parent.mkdir(parents=True, exist_ok=True)
    # 所有核对成功后才发布结果。中断时临时目录会被清理，源文件不会改动。
    with ExitStack() as stack:
        tmp = Path(stack.enter_context(TemporaryDirectory(dir=out.parent)))
        if args.demo:
            root = tmp / "demo"
            generate(root)
        else:
            root = stack.enter_context(open_source(args.source, args.seed, args.limit, tmp))
        staging = tmp / "processed"
        prepare(root, staging, size=size, seed=args.seed, limit=args.limit, synthetic=args.demo)
        result = validate(root, staging)
        build_review(root, staging)
        staging.rename(out)
    print(f"完成：{result['patients']} 位患者，{result['cases']} 组检查，{result['slices']} 张切片。")
    page = out / "qc/index.html"
    print(f"本机检查页：{page}")
    if args.show:
        webbrowser.open(page.as_uri())


if __name__ == "__main__":
    try:
        main()
    except (OSError, RuntimeError, ValueError, BadZipFile) as error:
        sys.exit(f"预处理失败：{error}")
