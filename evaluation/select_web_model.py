"""在共同的新验证组选择网页权重，锁定后单独复核，不覆盖原实验。"""
import argparse
from concurrent.futures import ThreadPoolExecutor
import csv
from pathlib import Path

import numpy as np
import SimpleITK as sitk
import torch

from preprocessing.pipeline import discover, convert
from training.expanded import ROOT, RAW, plan, sha, read, write_json
from training.finetune import predict
from training.web_weights import ACTIVE
from .expanded import load, paired_change, verify
from .guarded import measure

OUT = ROOT / "web-selection-v1"
SEED = 30420
CANDIDATES = {
    "step4": "step4/best.pt",
    "expanded104": "expanded-v1/best.pt",
    "expanded304": "expanded-v2/best.pt",
    "full304": "expanded-v2/full.pt",
    "uniform": "sampling-v1/control/best.pt",
    "stratified": "sampling-v1/best.pt",
    "continued": "hard-negative-v1/control/best.pt",
    "hard": "hard-negative-v1/best.pt",
    "guarded": "hard-negative-v1/guarded/best.pt",
}
FIELDS = ("dice","iou","precision","recall","small_recall","small_dice","empty_fp_rate")


def candidates():
    for name in ("expanded-v1", "expanded-v2", "sampling-v1", "hard-negative-v1"):
        verify(ROOT / name)
    extra = ROOT / "hard-negative-v1/guarded"
    if (sha(extra/"best.pt") != read(extra/"locked.json")["best_sha256"]
            or sha(extra/"holdout.json") != read(extra/"comparison.json")["holdout_sha256"]):
        raise ValueError("补充实验权重或分组不匹配")
    return {key: dict(path=rel, sha256=sha(ROOT / rel)) for key,rel in CANDIDATES.items()}


def split_cases(cases, prior, counts=(80,40)):
    reserved = [dict(r, split="reserved") for r in prior]
    rows = plan(cases, reserved, [], seed=SEED, extra=(0,*counts))[len(reserved):]
    old = {r["patient"] for r in prior}
    new = {r["patient"] for r in rows}
    if len(new) != sum(counts) or old.intersection(new):
        raise ValueError("发现重复患者")
    return rows


def summarize(rows, keys):
    stats = {}
    for key in keys:
        metrics = {}
        for field in FIELDS:
            values = [r[key][field] for r in rows if r[key][field] is not None]
            metrics[field] = float(np.mean(values)) if values else None
            metrics[field+"_n"] = len(values)
        if metrics["dice_n"] != len(rows):
            raise ValueError("整例评分缺失")
        stats[key] = metrics
    return stats


def rank(summary):
    # 以逐患者平均整例 Dice 为主，完全同分时才比较小面积召回率和空白层误报率。
    return sorted(summary, key=lambda k: (-summary[k]["dice"], -(summary[k]["small_recall"] or 0),
                                         summary[k]["empty_fp_rate"] or 0, k))


def evaluate(rows, scans, models, device, out):
    results = []
    with ThreadPoolExecutor(max_workers=1) as pool:
        task = pool.submit(convert, scans[rows[0]["case"]], 224)
        for i,row in enumerate(rows):
            case = scans[row["case"]]
            arrays, _ = task.result()
            if i+1 < len(rows):
                task = pool.submit(convert, scans[rows[i+1]["case"]], 224)
            y = arrays["mask"].astype(bool)
            if row["patient"] != case.patient or not y.any():
                raise ValueError("病例或标注不符")
            result = dict(**row)
            for key, model in models.items():
                mask = predict(model, arrays["images"],device)
                result[key] = measure(y, mask)
            results.append(result)
            if (i+1)%10 == 0:
                print(row["split"],i+1,"/",len(rows),flush=True)
            del arrays
    write_json(out/ (rows[0]["split"] + ".json"), results)
    return results


def select(out):
    sitk.ProcessObject.SetGlobalDefaultNumberOfThreads(2)
    torch.set_num_threads(4)
    device = torch.device("cuda")
    cases = discover(RAW)
    scans = {c.name:c for c in cases}
    previous = ROOT/"hard-negative-v1"
    prior = read(previous/"split.json")["cases"] + read(previous/"guarded/holdout.json")["cases"]
    rows = split_cases(cases,prior)
    info = candidates()
    spec = dict(seed=SEED, threshold=.5, metric="patient mean whole-tumor Dice", models=info, cases=rows)
    out.mkdir(exist_ok=True,parents=True)
    if (out/"split.json").exists() and read(out/"split.json") != spec:
        raise ValueError("登记清单有变化，请使用新的输出目录")
    write_json(out/"split.json",spec)
    val = [r for r in rows if r["split"]=="val"]
    test = [r for r in rows if r["split"]=="test"]
    print("registered",len(val),len(test),len(info),flush=True)
    models = {k:load(ROOT/v["path"],device) for k,v in info.items()}
    locked = out/"locked.json"
    if not locked.exists():
        summary = summarize(evaluate(val,scans,models,device,out),models)
        order = rank(summary)
        winner = order[0]
        write_json(locked,dict(selected=winner, **info[winner], threshold=.5, ranking=order, summary=summary,
                               split_sha256=sha(out/"split.json"), val_sha256=sha(out/"val.json")))
    decision = read(locked)
    if decision["split_sha256"] != sha(out/"split.json") or decision["val_sha256"] != sha(out/"val.json"):
        raise ValueError("选模记录已变更")
    winner = decision["selected"]
    with (out/"ranking.csv").open("w",encoding="utf-8-sig",newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["model","path",*FIELDS])
        for key in decision["ranking"]:
            metrics = decision["summary"][key]
            print(key,*(round(metrics[k],6) for k in FIELDS),flush=True)
            writer.writerow([key, info[key]["path"], *(metrics[k] for k in FIELDS)])
    finalists = {"step4":models["step4"],"candidate":models[winner]}
    results = evaluate(test,scans,finalists,device,out)
    changes = {k:paired_change(results,"step4",k) for k in FIELDS}
    report = dict(selected=winner, locked_sha256=sha(locked), patients=len(results),
                  summary=summarize(results,finalists), changes=changes)
    write_json(out/"comparison.json",report)
    print("verified",winner,report["summary"],changes["dice"])


def activate(out, root=ROOT):
    choice = read(out / "locked.json")
    test = read(out / "comparison.json")
    spec = read(out / "split.json")
    winner = choice["selected"]
    path = CANDIDATES[winner]
    if (test["selected"] != winner or test["locked_sha256"] != sha(out/"locked.json")
            or choice["split_sha256"] != sha(out/"split.json") or choice["val_sha256"] != sha(out/"val.json")
            or test["patients"] != sum(r["split"]=="test" for r in spec["cases"])
            or winner != rank(choice["summary"])[0] or path != choice["path"]
            or choice["sha256"] != sha(root / path) or choice["threshold"] != .5):
        raise ValueError("权重、选模或复核记录发生变化")
    write_json(root / ACTIVE, dict(selected=winner, path=path, threshold=.5,
                                   sha256=choice["sha256"], locked_sha256=test["locked_sha256"]))
    print("Activated", winner, path)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out",type=Path,default=OUT)
    parser.add_argument("--activate", action="store_true", help="启用已锁定且经过独立复核的模型")
    args=parser.parse_args()
    (activate if args.activate else select)(args.out)
