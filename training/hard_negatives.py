"""用冻结的分层模型给训练集空白层打分，固定对照组的阳性层和近邻比例。"""
import argparse
from collections import Counter
from pathlib import Path

import numpy as np
import torch

from .expanded import read, sha, write_json
from .finetune import load_rows, predict, volume
from .hard_negative_data import OUT, PARENT, START
from .model import UNet2D
from .sampling import strata, schedule, ROUNDS

SEED = 73
NEAR_LIMIT = 1


def checked_rows(out):
    train, val = load_rows(out, START)
    parent = read(PARENT / "prepared.json")
    if (parent["split_sha256"] != sha(PARENT / "split.json")
            or read(out / "split.json")["parent_split"] != parent["split_sha256"]
            or read(out / "prepared.json")["cases"] != parent["cases"]):
        raise ValueError("训练、验证分组或掩码统计与分层版不符")
    return train, val


def score_case(row, data, infer):
    """只对真实掩码为空的层推理。记录 0.50 阈值下的误报像素数。"""
    kinds = strata(row)
    mask = data[:, 4]
    if not np.array_equal(np.count_nonzero(mask, axis=(1, 2)), row["area"]):
        raise ValueError("训练掩码与分层记录不一致")
    idx = np.flatnonzero((kinds == "near") | (kinds == "other"))
    if not len(idx):
        return []
    pred = infer(data[idx, :4])
    if pred.dtype != np.bool_ or pred.shape != (len(idx), *mask.shape[1:]):
        raise ValueError("推理输出与空白层不匹配")
    area = np.count_nonzero(pred, axis=(1, 2))
    return [dict(index=int(i), z=row["z"][i], fp=int(fp), group=str(kinds[i]))
            for i, fp in zip(idx, area) if fp]


def mine(out):
    train, _ = checked_rows(out)
    target = out / "mining.json"
    if target.exists() or (out / "locked.json").exists():
        raise FileExistsError("请勿覆盖已有的挖掘记录")
    torch.set_num_threads(4)
    device = torch.device("cuda")
    ckpt = torch.load(START, map_location="cpu", weights_only=True)
    cfg = ckpt["config"]
    if (cfg != read(PARENT/"config.json") or cfg["threshold"] != .5
            or cfg["sampling"] != "stratified" or sha(START) != read(PARENT/"locked.json")["best_sha256"]):
        raise ValueError("挖掘模型必须与上次锁定的分层模型一致")
    model = UNet2D(**cfg["model"])
    model.load_state_dict(ckpt["state_dict"])
    model.to(device, memory_format=torch.channels_last).eval()
    scans, empty, flagged = {}, 0, Counter()
    for row in train:
        errors = score_case(row, volume(out, row), lambda x: predict(model, x, device))
        scans[row["case"]] = errors
        empty += row["slices"] - row["positive"]
        flagged.update(e["group"] for e in errors)
        if len(scans) % 40 == 0 or len(scans) == len(train):
            print("scans", len(scans), "empty", empty, "false alarms", dict(flagged), flush=True)
    write_json(target, dict(weights_sha256=sha(START), prepared_sha256=sha(out / "prepared.json"),
                            threshold=.5, empty=empty, false_alarms=dict(flagged), scans=scans))


def replace_negatives(row, selected, errors, rng):
    """每轮每次检查最多替换一个同类阴性，优先远离标注的误报层，三轮不重复。"""
    kinds = strata(row)
    score = np.zeros(len(kinds), dtype=int)
    for entry in errors:
        i, fp = entry["index"], entry["fp"]
        if (not 0 <= i < len(kinds) or kinds[i] not in ("near", "other") or score[i]
                or entry["group"] != kinds[i] or entry["z"] != row["z"][i]
                or not isinstance(fp, int) or not 0 < fp <= 224**2):
            raise ValueError("误报层记录不合法")
        score[i] = fp
    modified = [v.copy() for v in selected]
    used = set(np.concatenate(selected).tolist())
    if len(used) != sum(map(len, selected)):
        raise ValueError("对照组有重复层")
    available = list(rng.permutation(len(selected)))
    changes = []
    # 不挤掉已抽中的误报层。层号相同分数时用原序号打破平局。
    for i in sorted((int(v) for v in np.flatnonzero(score) if v not in used),
                    key=lambda v: (kinds[v] == "near", -score[v], v)):
        if not available:
            break
        if kinds[i] == "near" and sum(c["group"] == "near" for c in changes) >= NEAR_LIMIT:
            break
        for r in available:
            ids = selected[r]
            slots = np.flatnonzero((kinds[ids] == kinds[i]) & (score[ids] == 0))
            if not len(slots):
                continue
            j = int(rng.choice(slots))
            # 保持槽位不变，确保同批阳性样本接收相同数据增强。
            modified[r][j] = i
            changes.append(dict(round=int(r)+1, group=str(kinds[i]), old_z=row["z"][ids[j]],
                                new_z=row["z"][i], fp=int(score[i])))
            available.remove(r)
            break
    if (len(np.unique(np.concatenate(modified))) != len(used)
            or any(not np.array_equal(kinds[a], kinds[b]) for a,b in zip(selected, modified))):
        raise ValueError("挖掘后存在重复或配额变化")
    before = sum(int(np.count_nonzero(score[v])) for v in selected)
    return modified, changes, before


def paired_plan(rows, mining):
    if {r["case"] for r in rows} != set(mining["scans"]):
        raise ValueError("误报记录与训练检查不符")
    rng = np.random.default_rng(SEED)
    control, stats = schedule(rows, "stratified", SEED)
    hard = [{} for _ in range(ROUNDS)]
    changes, groups, before = {}, Counter(), 0
    for row in rows:
        name = row["case"]
        ids, swaps, seen = replace_negatives(row, [part[name] for part in control],
                                            mining["scans"][name], rng)
        for part, indices in zip(hard, ids):
            part[name] = indices
        before += seen
        if swaps:
            changes[name] = swaps
            groups.update(s["group"] for s in swaps)
    summary = dict(seed=SEED, strata=stats, empty=mining["empty"], false_alarms=mining["false_alarms"],
                   near_limit=NEAR_LIMIT, changed_cases=len(changes), swaps=dict(groups),
                   control_hard=before, candidate_hard=before+sum(groups.values()), changes=changes)
    return control, hard, summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=OUT)
    mine(parser.parse_args().out)
