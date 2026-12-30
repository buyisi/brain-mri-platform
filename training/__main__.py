"""在项目根目录运行 python -m training。"""

import argparse
from pathlib import Path

from .train import train
from .report import build_report


def main():
    cli = argparse.ArgumentParser(description="训练 BraTS 四通道 2D U-Net")
    cli.add_argument("--data", type=Path, default=Path("outputs/step3"))
    cli.add_argument("--out", type=Path, default=Path("outputs/step4"))
    cli.add_argument("--epochs", type=int, default=12)
    cli.add_argument("--batch-size", type=int, default=8)
    cli.add_argument("--lr", type=float, default=1e-3)
    cli.add_argument("--seed", type=int, default=42)
    cli.add_argument("--base", type=int, default=16)
    cli.add_argument("--device", choices=("auto", "cuda", "cpu"), default="auto")
    cli.add_argument("--fp32", action="store_true", help="关闭 CUDA 混合精度")
    args = cli.parse_args()
    train(**vars(args))
    build_report(args.data, args.out, args.device)


if __name__ == "__main__":
    main()
