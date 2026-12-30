"""从项目根目录执行 python -m evaluation。"""

import argparse
from pathlib import Path

from .evaluate import evaluate
from .protocol import Experiment
from .report import build_report


def main():
    parser = argparse.ArgumentParser(description="BraTS 全肿瘤分割评估与阈值对照")
    parser.add_argument("--data", type=Path, default=Path("outputs/step3"))
    parser.add_argument("--weights", type=Path, default=Path("outputs/step4/best.pt"))
    parser.add_argument("--out", type=Path, default=Path("outputs/step5"))
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--select-only", action="store_true", help="仅在验证集选择并保存阈值")
    group.add_argument("--evaluate-only", action="store_true", help="使用当前目录已保存的阈值评估")
    group.add_argument("--report-only", action="store_true", help="从已有预测复核并重建页面")
    args = parser.parse_args()
    out = args.out
    if args.report_only:
        build_report(args.data, out)
        return
    out.mkdir(parents=True, exist_ok=True)
    if args.evaluate_only:
        if not (out / "selection.json").is_file() or (out / "results.json").exists():
            raise ValueError("需要已保存的选择且尚未生成测试结果。已有结果可用 --report-only")
    elif any(out.iterdir()):
        raise FileExistsError("为避免覆盖已有结果，请指定新的 --out 目录")
    exp = Experiment(args.data, args.weights, args.device)
    if not args.evaluate_only:
        exp.select(out)
    if not args.select_only:
        evaluate(exp, out)
        build_report(args.data, out)


if __name__ == "__main__":
    main()
