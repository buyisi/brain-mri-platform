"""小面积前景加权的补充实验。先检查验证结果，达标后仅在另一批新患者上比较。"""
import argparse
import csv
from pathlib import Path
import numpy as np
import torch

from preprocessing.pipeline import convert, discover
from training.expanded import RAW, plan, read, sha, write_json
from training.finetune import predict, volume
from training.hard_negative_data import OUT, START
from training.hard_negatives import checked_rows
from .expanded import load, paired_change, verify
from .metrics import scores


def register(out):
    root = out/"guarded"
    root.mkdir(exist_ok=True)
    target = root/"holdout.json"
    if target.exists():
        raise FileExistsError("补充实验已登记")
    previous = read(out/"split.json")["cases"]
    known = [dict(r, split="reserved") for r in previous]
    rows = plan(discover(RAW), known, [], seed=30419, extra=(0, 0, 40))
    test = [r for r in rows if r["split"] == "test"]
    write_json(target, dict(seed=30419, parent_split=sha(out/"split.json"), cases=test,
                            rule="lower empty FP than control, higher small recall than hard, Dice >= control"))


def measure(truth, pred):
    area = truth.sum(axis=(1,2))
    tp = (pred & truth).sum(axis=(1,2))
    size = pred.sum(axis=(1,2))
    empty, small = area == 0, (area > 0) & (area < 300)
    def segment(select):
        hit = int(tp[select].sum())
        return scores(hit, int(size[select].sum()) - hit, int(area[select].sum()) - hit)
    whole, subset = segment(slice(None)), segment(small)
    return dict(**whole, empty_fp_rate=float((size[empty] > 0).mean()) if empty.any() else None,
                empty_slices=int(empty.sum()), empty_fp_slices=int((size[empty] > 0).sum()),
                empty_fp_voxels=int(size[empty].sum()), small_recall=subset["recall"], small_dice=subset["dice"])


def summary(rows):
    result = {}
    for model in ("base", "control", "hard", "candidate"):
        stats = {}
        for key in ("dice","empty_fp_rate","small_recall","small_dice","precision","recall"):
            values = [r[model][key] for r in rows if r[model][key] is not None]
            stats[key] = float(np.mean(values)) if values else None
            stats[key+"_n"] = len(values)
        result[model] = stats
    return result


def qualifies(metrics):
    guard, ref, hard = metrics["candidate"], metrics["control"], metrics["hard"]
    return (guard["empty_fp_rate"] < ref["empty_fp_rate"] and guard["dice"] >= ref["dice"]
            and guard["small_recall"] > hard["small_recall"])


def compare(out):
    root = out/"guarded"
    verify(out)
    registry = read(root/"holdout.json")
    locked = read(root/"locked.json")
    if (registry["parent_split"] != sha(out/"split.json") or locked["parent_lock"] != sha(out/"locked.json")
            or locked["config_sha256"] != sha(root/"config.json")
            or locked["best_sha256"] != sha(root/"best.pt")):
        raise ValueError("补充实验文件不一致")
    patients = {r["patient"] for r in read(out/"split.json")["cases"]}
    for row in registry["cases"]:
        if row["split"] != "test" or row["patient"] in patients:
            raise ValueError("补充测试组有患者重叠")
        patients.add(row["patient"])
    torch.set_num_threads(4)
    device = torch.device("cuda")
    paths = dict(base=START, control=out/"control/best.pt", hard=out/"best.pt", candidate=root/"best.pt")
    nets = {k:load(path,device) for k,path in paths.items()}

    def evaluate(row, images, truth):
        return dict(**row, **{k:measure(truth,predict(net,images,device)) for k,net in nets.items()})

    _, val = checked_rows(out)
    validation = []
    for row in val:
        data = volume(out, row)
        validation.append(evaluate(dict(case=row["case"]), data[:,:4], data[:,4].astype(bool)))
    metrics = summary(validation)
    for key, value in metrics.items():
        print("validation", key, value, flush=True)
    passed = qualifies(metrics)
    write_json(root/"validation.json",dict(summary=metrics, results=validation, passed=passed,
                                           holdout_sha256=sha(root/"holdout.json")))
    if not passed:
        print("Validation criteria not met. New test set remains unused.", flush=True)
        return
    cases = {r.name:r for r in discover(RAW)}
    results = []
    for row in registry["cases"]:
        case = cases[row["case"]]
        if row["patient"] != case.patient:
            raise ValueError("患者与影像不符")
        arrays, _ = convert(case,224)
        results.append(evaluate(row, arrays["images"], arrays["mask"].astype(bool)))
        if len(results)%10==0:
            print("new holdout", len(results),flush=True)
    changes = {ref:{key:paired_change(results,ref,key) for key in ("dice","empty_fp_rate","small_recall")}
               for ref in ("base","control","hard")}
    report = dict(threshold=.5, locked=locked, holdout_sha256=sha(root/"holdout.json"),
                  summary=summary(results), results=results, changes=changes)
    write_json(root/"comparison.json",report)
    with (root/"guarded-comparison.csv").open("w",newline="",encoding="utf-8-sig") as stream:
        for i, row in enumerate(results):
            fields = {"case":row["case"]}
            for m in nets:
                fields.update({m+"_"+k:v for k,v in row[m].items()})
            if i==0:
                writer=csv.DictWriter(stream,fieldnames=fields.keys())
                writer.writeheader()
            writer.writerow(fields)
    print(report["summary"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out",type=Path,default=OUT)
    parser.add_argument("--register",action="store_true")
    args=parser.parse_args()
    (register if args.register else compare)(args.out)
