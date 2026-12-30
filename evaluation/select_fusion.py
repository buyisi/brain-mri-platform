"""不改动原模型，在 V3 验证集选择一个全局 2D / V3 概率融合比例。"""

import argparse
from pathlib import Path
import SimpleITK as sitk
import torch
from training.context_v3_data import OUT as PARENT
from training.expanded import RAW, ROOT, read, write_json, discover, sha, plan
from training.probability_fusion import probabilities, blend, THRESHOLD
from .context_v3 import verify as verify_v3, new_rows
from .context_v2 import paired_inputs
from .context_v3_metrics import metrics, aggregate
from .expanded import load

OUT = ROOT / "fusion-v1"
SEED = 30424
TEST = 50
GRID = tuple(range(10, 100, 10))
RULE = "max mean patient Dice, then min severe rate, then min empty FP, then min V3 weight"


def partition(scans, old, count=TEST):
    reserved = [dict(r, split="val" if r["split"] == "val" else "reserved") for r in old]
    rows = plan(scans, reserved, [], seed=SEED, extra=(0, 0, count))
    if len(new_rows(rows, old)) != count:
        raise ValueError("新测试组存在重复患者")
    val = [r["patient"] for r in rows if r["split"] == "val"]
    if not val or len(val) != len(set(val)):
        raise ValueError("缺少独立的逐人验证记录")
    return rows


def register(scans):
    lock, paths, _ = verify_v3(PARENT, scans)
    if read(PARENT / "comparison.json")["locked"] != lock:
        raise ValueError("V3 结果与权重不匹配")
    old = read(PARENT / "split.json")["cases"]
    models = {
        k: dict(path=p.resolve().relative_to(ROOT.resolve()).as_posix(), sha256=sha(p))
        for k, p in (("web", paths["web"]), ("v3", paths["candidate"]))
    }
    return dict(
        models=models,
        seed=SEED,
        threshold=THRESHOLD,
        parent_split=sha(PARENT / "split.json"),
        grid_percent=list(GRID),
        selection=RULE,
        cases=partition(scans, old),
    )


def label(percent):
    return f"v3_{percent:02d}"


def pick(summary):
    def order(p):
        m = summary[label(p)]
        severe = m["severe_rate"] if m["severe_rate"] is not None else 1.0
        fp = m["empty_fp_rate"] if m["empty_fp_rate"] is not None else 1.0
        return -m["dice"], severe, fp, p

    return min(GRID, key=order)


def configure():
    sitk.ProcessObject.SetGlobalDefaultNumberOfThreads(2)
    torch.set_num_threads(4)
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def decision(spec, summary, split_hash, val_hash):
    pct = pick(summary)
    return dict(
        method="sigmoid_weighted_mean",
        threshold=THRESHOLD,
        web_weight=(100 - pct) / 100,
        v3_weight=pct / 100,
        models=spec["models"],
        split_sha256=split_hash,
        validation_sha256=val_hash,
        selection=RULE,
        validation_dice=summary[label(pct)]["dice"],
        beats_both_on_validation=summary[label(pct)]["dice"]
        > max(summary[k]["dice"] for k in ("web", "v3")),
    )


def select(out):
    device = configure()
    scans = discover(RAW)
    spec = register(scans)
    out.mkdir(exist_ok=True, parents=True)
    split = out / "split.json"
    if (
        (out / "locked.json").exists()
        or (out / "comparison.json").exists()
        or (out / "test-progress.json").exists()
    ):
        raise FileExistsError("禁止根据测试结果重选权重")
    if split.exists() and read(split) != spec:
        raise ValueError("预登记分组或比例已变动")
    write_json(split, spec)
    val = [r for r in spec["cases"] if r["split"] == "val"]
    print("validation", len(val), "test reserved", TEST, "grid", GRID, flush=True)
    web, v3 = [load(ROOT / spec["models"][k]["path"], device) for k in ("web", "v3")]
    step = read(PARENT / "locked.json")["round"]
    reference = {r["case"]: r["val"] for r in read(PARENT / f"validation-candidate-{step}.json")}
    rows = []
    for r, data in paired_inputs(val, {s.name: s for s in scans}):
        y = data["mask"].astype(bool)
        a, b = probabilities(web, v3, data["images"], data["z_index"], device)
        row = dict(r, web=metrics(y, a >= THRESHOLD), v3=metrics(y, b >= THRESHOLD))
        if row["v3"] != reference[r["case"]]:
            raise ValueError("V3 验证基线未复现")
        for p in GRID:
            row[label(p)] = metrics(y, blend(a, b, p / 100) >= THRESHOLD)
        rows.append(row)
        if len(rows) % 8 == 0:
            print("validation", len(rows), "/", len(val), flush=True)
    summary = aggregate(rows, ["web", *[label(p) for p in GRID], "v3"])
    val_path = out / "validation.json"
    write_json(val_path, dict(summary=summary, results=rows))
    lock = decision(spec, summary, sha(split), sha(val_path))
    write_json(out / "locked.json", lock)
    print("locked", lock, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=OUT)
    select(parser.parse_args().out)
