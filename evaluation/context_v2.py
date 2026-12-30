"""锁定验证选择后，在同一批新患者上逐人比较网页 2D、2.5D v1 与 v2。"""

import argparse
from concurrent.futures import ThreadPoolExecutor
import csv
from pathlib import Path

import numpy as np
import SimpleITK as sitk
import torch

from preprocessing.pipeline import discover, convert
from training.context import predict_context
from training.context_v2_data import OUT, PREVIOUS, START, split
from training.expanded import RAW, read, sha, write_json
from training.finetune import predict
from training.web_weights import resolve_weights
from training.select_context_v2 import choose
from .expanded import load, paired_change
from .guarded import measure
from .select_web_model import FIELDS, summarize


def held_out_rows(rows, previous):
    old = {r["patient"] for r in previous}
    used = {r["patient"] for r in rows if r["split"] not in ("test", "audit")}
    selected = [r for r in rows if r["split"] in ("test", "audit")]
    for row in selected:
        p = row["patient"]
        if p in used or (row["split"] == "test" and p in old):
            raise ValueError("旧患者进入新测试组或患者重复")
        used.add(p)
    return selected


def verify(out, cases):
    lock, spec = read(out / "locked.json"), read(out / "split.json")
    paths = dict(web=resolve_weights(), previous=START, candidate=out / "best.pt")
    parent = PREVIOUS / "split.json"
    history = read(out / "history.json")
    winner = max(history, key=lambda r: (r["eligible"], r["score"]))
    if (
        sha(paths["web"]) != lock["web_2d_sha256"]
        or sha(START) != lock["base_sha256"]
        or sha(paths["candidate"]) != lock["best_sha256"]
        or sha(parent) != spec["previous_split_sha256"]
        or spec["base_sha256"] != lock["base_sha256"]
        or spec["web_2d_sha256"] != lock["web_2d_sha256"]
        or any(
            sha(out / (key + ".json")) != lock[key + "_sha256"]
            for key in ("config", "sampling", "split")
        )
        or any(winner[key] != lock[key] for key in ("round", "kind", "eligible", "score"))
        or spec["threshold"] != 0.5
        or lock["threshold"] != 0.5
    ):
        raise ValueError("实验权重、选模结果、分组或阈值异常")
    old = read(parent)["cases"]
    if split(cases, old) != spec["cases"]:
        raise ValueError("无法复现预先登记的分组")
    return paths, held_out_rows(spec["cases"], old), lock


def paired_inputs(rows, cases):
    # CPU 只预取下一例，避免全部 3D 数组常驻内存。
    def prepare(row):
        scan = cases[row["case"]]
        if scan.patient != row["patient"]:
            raise ValueError("患者编号不符")
        return convert(scan, 224)[0]

    with ThreadPoolExecutor(max_workers=1) as pool:
        future = pool.submit(prepare, rows[0])
        for i, row in enumerate(rows):
            data = future.result()
            if i + 1 < len(rows):
                future = pool.submit(prepare, rows[i + 1])
            yield row, data


def audit(out, row, truth, z, masks):
    name = row["case"] + ".npz"
    with np.load(PREVIOUS / name, allow_pickle=False) as prior:
        checks = {"reference": truth, "z": z, "base": masks["web"], "candidate": masks["previous"]}
        if any(not np.array_equal(prior[key], arr) for key, arr in checks.items()):
            raise ValueError("复查病例与历史记录不符 " + row["case"])
    np.savez_compressed(out / name, reference=truth, z=z, **masks)


def compare(out):
    scans = discover(RAW)
    paths, rows, lock = verify(out, scans)
    sitk.ProcessObject.SetGlobalDefaultNumberOfThreads(2)
    torch.set_num_threads(4)
    device = torch.device("cuda")
    paths["candidate"], selection = choose(out, lock, device)
    models = {k: load(path, device) for k, path in paths.items()}
    results = []
    for row, data in paired_inputs(rows, {c.name: c for c in scans}):
        truth, x, z = data["mask"].astype(bool), data["images"], data["z_index"]
        if not truth.any():
            raise ValueError("缺少真实前景")
        masks = {
            k: predict(net, x, device) if k == "web" else predict_context(net, x, z, device)
            for k, net in models.items()
        }
        if any(mask.shape != truth.shape for mask in masks.values()):
            raise ValueError("预测与真值尺寸不符")
        if row["split"] == "audit":
            audit(out, row, truth, z, masks)
        results.append(dict(**row, **{k: measure(truth, pred) for k, pred in masks.items()}))
        if len(results) % 10 == 0:
            print("scored", len(results), "/", len(rows), flush=True)
    test = [r for r in results if r["split"] == "test"]
    summary = summarize(test, models)
    changes = {k: {m: paired_change(test, k, m) for m in FIELDS} for k in ("web", "previous")}
    with (out / "comparison.csv").open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["case", "split"] + [k + "_" + m for k in models for m in FIELDS])
        for r in results:
            writer.writerow([r["case"], r["split"]] + [r[k][m] for k in models for m in FIELDS])
    write_json(
        out / "comparison.json",
        dict(
            locked=selection,
            threshold=0.5,
            patients=len(test),
            summary=summary,
            changes=changes,
            results=results,
        ),
    )
    print("Mean Dice", {name: metrics["dice"] for name, metrics in summary.items()})
    print("v2 minus v1", changes["previous"]["dice"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=OUT)
    compare(parser.parse_args().out)
