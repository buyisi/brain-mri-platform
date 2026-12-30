"""保留上一轮患者划分，只新增未参与以往实验的独立测试患者。"""
import argparse
from pathlib import Path

import SimpleITK as sitk

from .expanded import RAW, ROOT, discover, prepare_cache, read, sha
from .sampling_data import OUT as PARENT, sampling_split

OUT = ROOT / "hard-negative-v1"
START = PARENT / "best.pt"
SEED = 30418


def prepare(out):
    lock = read(PARENT / "locked.json")
    if (sha(START) != lock["best_sha256"] or sha(PARENT / "split.json") != lock["split_sha256"]
            or sha(PARENT / "config.json") != lock["config_sha256"]
            or read(PARENT / "config.json")["sampling"] != "stratified"):
        raise ValueError("上次分层采样实验文件不匹配")
    sitk.ProcessObject.SetGlobalDefaultNumberOfThreads(2)
    cases = discover(RAW)
    rows = sampling_split(cases, read(PARENT / "split.json")["cases"], test=60, seed=SEED)
    spec = dict(experiment="hard-negative", base_sha256=sha(START), parent_split=lock["split_sha256"],
                parent_round=lock["round"], seed=SEED, cases=rows)
    prepare_cache(out, cases, spec, workers=2, slice_stats=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=OUT)
    prepare(parser.parse_args().out)
