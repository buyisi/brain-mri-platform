"""为三层输入保留原始层号。同一患者的所有历次检查均属同一集合。"""
from pathlib import Path
import argparse
import SimpleITK as sitk
from .expanded import ROOT, RAW, discover, plan, prepare_cache, read, sha
from .web_weights import resolve_weights

OUT = ROOT / "context-v1"
SEED = 30421


def context_split(cases, previous, other, count=50):
    protected = [{**r, "split":r["split"] if r["split"] in ("train","val","audit") else "reserved"}
                 for r in previous]
    protected.extend(dict(r, split="reserved") for r in other)
    return plan(cases, protected, [], seed=SEED, extra=(0,0,count))


def prepare(out):
    sitk.ProcessObject.SetGlobalDefaultNumberOfThreads(2)
    source = ROOT / "hard-negative-v1"
    base = resolve_weights()
    cases = discover(RAW)
    if sha(base) != read(ROOT/"web-selection-v1/locked.json")["sha256"]:
        raise ValueError("请核对入选的二维基线")
    rows = context_split(cases,read(source/"split.json")["cases"],
                         read(source/"guarded/holdout.json")["cases"]+
                         read(ROOT/"web-selection-v1/split.json")["cases"])
    spec = dict(seed=SEED,base_sha256=sha(base),base=base.relative_to(ROOT.resolve()).as_posix(),
                cases=rows)
    prepare_cache(out,cases,spec,workers=2,slice_stats=True,keep_z=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out",type=Path,default=OUT)
    prepare(parser.parse_args().out)
