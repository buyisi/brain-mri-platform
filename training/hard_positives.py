"""冻结 2.5D V2，在训练组内识别召回不足一半的阳性层和空白误报层。"""

import argparse
from pathlib import Path
import time
import numpy as np
import torch
from evaluation.expanded import load
from .expanded import RAW, read, sha, write_json, discover
from .context_v3_data import register, START, PARENT, OUT
from .context import predict_context
from .finetune import volume, load_rows
from .sampling import strata


def score(row, data, infer):
    groups = strata(row)  # 在读取影像与调用网络前拒绝非训练行
    truth = data[:, 4].astype(bool)
    area = truth.sum((1, 2))
    if not np.array_equal(area, row["area"]):
        raise ValueError("标注与历史记录不一致")
    pred = infer(data[:, :4], row["z"])
    if pred.shape != truth.shape or pred.dtype != np.bool_:
        raise ValueError("分割掩码无效")
    hit = (truth & pred).sum((1, 2))
    size = pred.sum((1, 2))
    # 分母为零的切片只用于识别困难阴性。恰好一半不属于困难阳性。
    selected = (2 * hit < area) | ((area == 0) & (size > 0))
    return [
        dict(
            index=int(i),
            z=int(row["z"][i]),
            group=str(groups[i]),
            area=int(area[i]),
            hit=int(hit[i]),
            missed=int(area[i] - hit[i]),
            fp=int(size[i] - hit[i]),
        )
        for i in np.flatnonzero(selected)
    ]


def checked_rows(out):
    train, val = load_rows(out, START)
    if (
        read(out / "split.json") != register(discover(RAW))
        or read(out / "prepared.json")["cases"] != read(PARENT / "prepared.json")["cases"]
    ):
        raise ValueError("患者分组、预处理或起点权重变动")
    return train, val


def wait_for(path, deadline):
    while not path.exists():
        if time.monotonic() >= deadline:
            raise FileNotFoundError(path)
        time.sleep(1)


def mine(out, wait=0):
    deadline = time.monotonic() + wait
    wait_for(out / "split.json", deadline)
    spec = register(discover(RAW))
    if read(out / "split.json") != spec or (out / "locked.json").exists():
        raise ValueError("分组有变动或实验已锁定")
    parent = read(PARENT / "prepared.json")
    train = [r for r in parent["cases"] if r["split"] == "train"]
    if [{k: r[k] for k in ("case", "patient", "split")} for r in train] != [
        r for r in spec["cases"] if r["split"] == "train"
    ]:
        raise ValueError("挖掘清单与训练组不同")
    torch.set_num_threads(3)
    device = torch.device("cuda")
    model = load(START, device)
    marker = dict(
        base_sha256=sha(START),
        split_sha256=sha(out / "split.json"),
        threshold=0.5,
        recall_below=0.5,
        source_sha256=sha(PARENT / "prepared.json"),
    )
    cache = out / "mined"
    cache.mkdir(exist_ok=True)
    meta = cache / "source.json"
    if meta.exists() and read(meta) != marker:
        raise ValueError("已有记录来自另一个模型或分组")
    write_json(meta, marker)
    scans = {}
    for row in train:
        name = row["case"]
        wait_for(out / "cache" / (name + ".json"), deadline)
        record = cache / (name + ".json")
        if record.exists():
            errors = read(record)
        else:
            errors = score(row, volume(out, row), lambda x, z: predict_context(model, x, z, device))
            write_json(record, errors)
        scans[name] = errors
        if len(scans) % 40 == 0 or len(scans) == len(train):
            print(
                "mined",
                len(scans),
                "/",
                len(train),
                "hard positives",
                sum(e["area"] > 0 for rows in scans.values() for e in rows),
                flush=True,
            )
    wait_for(out / "prepared.json", deadline)
    if train != checked_rows(out)[0]:
        raise ValueError("训练集变更")
    write_json(
        out / "mining.json", dict(**marker, prepared_sha256=sha(out / "prepared.json"), scans=scans)
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=OUT)
    parser.add_argument("--wait", type=int, default=0, help="可选：并行准备数据时的最长等待秒数")
    args = parser.parse_args()
    mine(args.out, args.wait)
