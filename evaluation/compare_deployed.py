"""在已锁定的 40 人复核组追加网页实际运行的分层模型。结果不影响选模。"""
import csv
import torch
import SimpleITK as sitk

from .select_web_model import OUT, ROOT, RAW, FIELDS, read, sha, write_json, summarize, evaluate
from .expanded import load, paired_change
from preprocessing.pipeline import discover


def compare(out=OUT):
    spec = read(out/"split.json")
    locked = read(out/"locked.json")
    report = read(out/"comparison.json")
    previous = spec["models"]["stratified"]
    weights = ROOT / previous["path"]
    if (sha(weights) != previous["sha256"] or report["locked_sha256"] != sha(out/"locked.json")
            or locked["split_sha256"] != sha(out/"split.json")):
        raise ValueError("复核模型或分组不一致")
    device = torch.device("cuda")
    torch.set_num_threads(4)
    sitk.ProcessObject.SetGlobalDefaultNumberOfThreads(2)
    reference = read(out/"test.json")
    rows = [dict(r,split="prior_web") for r in spec["cases"] if r["split"]=="test"]
    scans = {r.name:r for r in discover(RAW)}
    scores = evaluate(rows, scans, {"stratified":load(weights,device)}, device, out)
    for r,s in zip(reference, scores, strict=True):
        if r["patient"] != s["patient"] or r["case"] != s["case"]:
            raise ValueError("配对检查不一致")
        r.update(stratified=s["stratified"])
    summary = summarize(reference, ["stratified", "candidate"])
    if summary["candidate"] != report["summary"]["candidate"]:
        raise ValueError("入选权重复核结果不一致")
    changes = {k:paired_change(reference,"stratified",k) for k in FIELDS}
    write_json(out/"live-comparison.json",dict(locked_sha256=report["locked_sha256"],
                                              summary=summary,changes=changes))
    with (out/"web-comparison.csv").open("w", encoding="utf-8-sig",newline="") as fp:
        writer = csv.writer(fp)
        writer.writerow(["case"] + [m+"_"+k for m in summary for k in FIELDS])
        for r in reference:
            writer.writerow([r["case"]] + [r[m][k] for m in summary for k in FIELDS])
    print(summary,changes["dice"],changes["small_recall"])


if __name__=="__main__":
    compare()
