"""沿用 104 人实验的全部分组，把新患者加入训练或新的独立测试。"""
import argparse
from pathlib import Path
import random
import SimpleITK as sitk

from .expanded import BASE, OUT, RAW, ROOT, discover, plan, prepare_cache, read, sha

RUN = ROOT / "expanded-v2"
INITIAL = OUT / "best.pt"
SEED = 20261230


def extend(cases, previous, extra=200, test=40):
    # 上次测试集已看过，单独分组，禁止进入新训练、验证或独立测试。
    protected = [{**r, "split": "previous_test" if r["split"] == "test" else r["split"]}
                 for r in previous]
    rows = plan(cases, protected, [], seed=SEED, extra=(extra, 0, test))
    train = [r for r in rows if r["split"] == "train"]
    random.Random(SEED).shuffle(train)
    return ([r for r in rows if r["split"] == "val"] + train
            + [r for r in rows if r["split"] not in ("train", "val")])


def prepare(out):
    previous, lock = read(OUT / "split.json"), read(OUT / "locked.json")
    if (sha(INITIAL) != lock["best_sha256"] or sha(OUT / "split.json") != lock["split_sha256"]
            or sha(BASE) != previous["base_sha256"]):
        raise ValueError("上一版模型或数据划分不一致")
    sitk.ProcessObject.SetGlobalDefaultNumberOfThreads(2)
    cases = discover(RAW)
    rows = extend(cases, previous["cases"])
    spec = dict(base_sha256=sha(INITIAL), parent_split=lock["split_sha256"], seed=SEED, cases=rows)
    prepare_cache(out, cases, spec, workers=2)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=RUN)
    prepare(parser.parse_args().out)
