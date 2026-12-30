"""继承 304 人训练组和 16 人验证组，另留出未参与历次实验的患者。"""
import argparse
from pathlib import Path

import SimpleITK as sitk

from .expanded import RAW, ROOT, discover, plan, prepare_cache, read, sha
from .scale_data import RUN

OUT = ROOT / "sampling-v1"
INITIAL = RUN / "best.pt"


def sampling_split(cases, previous, test=40, seed=30417):
    roles = {"test": "previous_test", "previous_test": "legacy_test"}
    protected = [{**r, "split": roles.get(r["split"], r["split"])} for r in previous]
    return plan(cases, protected, [], seed=seed, extra=(0, 0, test))


def prepare(out):
    locked = read(RUN / "locked.json")
    if (sha(INITIAL) != locked["best_sha256"] or sha(RUN / "split.json") != locked["split_sha256"]
            or sha(RUN / "config.json") != locked["config_sha256"]):
        raise ValueError("304 人模型或其分组清单发生了变化")
    sitk.ProcessObject.SetGlobalDefaultNumberOfThreads(2)
    cases = discover(RAW)
    rows = sampling_split(cases, read(RUN / "split.json")["cases"])
    spec = dict(base_sha256=sha(INITIAL), parent_split=locked["split_sha256"],
                parent_round=locked["round"], seed=30417, cases=rows)
    prepare_cache(out, cases, spec, workers=2, slice_stats=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=OUT)
    prepare(parser.parse_args().out)
