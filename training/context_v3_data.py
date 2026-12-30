"""登记 2.5D 困难阳性挖掘分组，沿用 V2 训练和验证患者，封存所有既往测试。"""

from pathlib import Path
import argparse
import SimpleITK as sitk
from .expanded import RAW, ROOT, read, sha, plan, prepare_cache, discover
from .context_v2_data import OUT as PARENT
from .web_weights import resolve_weights

OUT = ROOT / "context-v3"
START = PARENT / "selected.pt"
SEED = 30423
COUNT = 50


def register(scans):
    selected = read(PARENT / "selected.json")
    prior = read(PARENT / "split.json")
    if (
        selected != read(PARENT / "comparison.json")["locked"]
        or sha(START) != selected["best_sha256"]
        or sha(PARENT / "split.json") != selected["trained"]["split_sha256"]
        or sha(resolve_weights()) != selected["trained"]["web_2d_sha256"]
        or selected["threshold"] != 0.50
    ):
        raise ValueError("V2 最终权重、分组或网页基线不匹配")
    prior_rows = [
        dict(r, split=r["split"] if r["split"] in ("train", "val") else "reserved")
        for r in prior["cases"]
    ]
    rows = plan(scans, prior_rows, [], seed=SEED, extra=(0, 0, COUNT))
    return dict(
        seed=SEED,
        base_sha256=sha(START),
        base=START.relative_to(ROOT).as_posix(),
        parent_split=sha(PARENT / "split.json"),
        threshold=0.50,
        web_sha256=sha(resolve_weights()),
        cases=rows,
    )


def prepare(out):
    sitk.ProcessObject.SetGlobalDefaultNumberOfThreads(1)
    scans = discover(RAW)
    spec = register(scans)
    if (out / "locked.json").exists():
        raise FileExistsError("实验已锁定")
    prepare_cache(out, scans, spec, workers=4, slice_stats=True, keep_z=True)
    if read(out / "prepared.json")["cases"] != read(PARENT / "prepared.json")["cases"]:
        raise ValueError("预处理结果与 V2 记录不一致")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=OUT)
    prepare(parser.parse_args().out)
