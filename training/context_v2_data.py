"""三层 U-Net 续训分组。继承 v1 训练和验证患者，封存既往测试组。"""

import argparse
from pathlib import Path
import SimpleITK as sitk
from .expanded import ROOT, RAW, discover, plan, prepare_cache, read, sha
from .context_data import OUT as PREVIOUS

OUT = ROOT / "context-v2"
START = PREVIOUS / "best.pt"
SEED = 30422


def split(cases, old, extra=(120, 16, 60)):
    protected = [
        dict(r, split=r["split"] if r["split"] in ("train", "val", "audit") else "reserved")
        for r in old
    ]
    rows = plan(cases, protected, [], seed=SEED, extra=extra)
    # 先处理验证检查，准备好后即可单独复核基线。
    return sorted(rows, key=lambda r: r["split"] != "val")


def prepare(out):
    sitk.ProcessObject.SetGlobalDefaultNumberOfThreads(1)
    lock = read(PREVIOUS / "locked.json")
    parent = PREVIOUS / "split.json"
    if (
        sha(START) != lock["best_sha256"]
        or sha(parent) != lock["split_sha256"]
        or read(PREVIOUS / "comparison.json")["locked"] != lock
        or lock["threshold"] != 0.5
    ):
        raise ValueError("原三层模型、历史分组或评估记录不匹配")
    cases = discover(RAW)
    rows = split(cases, read(parent)["cases"])
    spec = dict(
        seed=SEED,
        base_sha256=sha(START),
        base=START.relative_to(ROOT).as_posix(),
        previous_split_sha256=sha(parent),
        web_2d_sha256=lock["base_sha256"],
        threshold=0.5,
        cases=rows,
    )
    for name in ("train", "val", "test", "audit"):
        print(name, len({r["patient"] for r in rows if r["split"] == name}), "patients", flush=True)
    prepare_cache(out, cases, spec, workers=4, slice_stats=True, keep_z=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=OUT)
    prepare(parser.parse_args().out)
