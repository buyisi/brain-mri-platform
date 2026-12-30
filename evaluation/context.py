"""比较现有二维权重、等量二维续训与三层模型。固定独立测试组和阈值。"""
import argparse
from pathlib import Path
import csv

import numpy as np
import torch
import SimpleITK as sitk

from training.context_data import OUT
from training.context import predict_context
from training.expanded import RAW, ROOT, discover, read, sha, write_json
from training.finetune import predict
from preprocessing.pipeline import convert
from .expanded import load, paired_change
from .guarded import measure
from .select_web_model import summarize, FIELDS


def compare(out):
    lock = read(out/"locked.json")
    spec = read(out/"split.json")
    paths = dict(base=ROOT/spec["base"],control=out/"control/best.pt",candidate=out/"best.pt")
    if (sha(paths["base"])!=lock["base_sha256"] or sha(paths["control"])!=lock["control"]["best_sha256"]
            or sha(paths["candidate"])!=lock["best_sha256"] or sha(out/"split.json")!=lock["split_sha256"]
            or lock["threshold"]!=.5):
        raise ValueError("模型或分组已改变")
    used = {r["patient"] for r in spec["cases"] if r["split"] not in ("test","audit")}
    rows = [r for r in spec["cases"] if r["split"] in ("test","audit")]
    for row in rows:
        if row["patient"] in used:
            raise ValueError("测试患者重叠")
        used.add(row["patient"])
    sitk.ProcessObject.SetGlobalDefaultNumberOfThreads(2)
    torch.set_num_threads(4)
    device = torch.device("cuda")
    models = {k:load(path, device) for k,path in paths.items()}
    cases = {c.name:c for c in discover(RAW)}
    results = []
    for row in rows:
        scan = cases[row["case"]]
        if row["patient"]!=scan.patient:
            raise ValueError("患者编号不匹配")
        data, _ = convert(scan,224)
        truth, x, z = data["mask"].astype(bool), data["images"], data["z_index"]
        if not truth.any():
            raise ValueError("真值为空")
        masks = {k:(predict_context(net,x,z,device) if k=="candidate" else predict(net,x,device))
                 for k,net in models.items()}
        results.append(dict(**row,**{k:measure(truth,pred) for k,pred in masks.items()}))
        if row["split"]=="audit":
            np.savez_compressed(out/(scan.name+".npz"),reference=truth,z=z,**masks)
        if len(results)%10==0:
            print("scored",len(results),"/",len(rows),flush=True)
    test = [r for r in results if r["split"]=="test"]
    summary = summarize(test,models)
    changes = {k:{m:paired_change(test,k,m) for m in FIELDS} for k in ("base","control")}
    with (out/"comparison.csv").open("w",encoding="utf-8-sig",newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["case","split"]+[k+"_"+m for k in models for m in FIELDS])
        for r in results:
            writer.writerow([r["case"],r["split"]]+[r[k][m] for k in models for m in FIELDS])
    write_json(out/"comparison.json",dict(locked=lock, threshold=.5, patients=len(test),
                                          summary=summary,changes=changes,results=results))
    print(summary,changes["base"]["dice"],changes["control"]["dice"])


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out",type=Path,default=OUT)
    compare(parser.parse_args().out)
