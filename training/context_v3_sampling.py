"""两组共用困难阴性、数据顺序和切片预算，只替换同类阳性中心层。"""

from collections import Counter
import numpy as np
from .sampling import schedule, strata
from .hard_negatives import replace_negatives

SEED = 253
ROUNDS = 2
MIN_MISSED = 32


def verify_errors(row, errors):
    group = strata(row)
    seen = set()
    for e in errors:
        i = e["index"]
        if (
            type(i) is not int
            or not 0 <= i < len(group)
            or i in seen
            or row["z"][i] != e["z"]
            or e["group"] != group[i]
            or row["area"][i] != e["area"]
        ):
            raise ValueError("挖掘记录的层号、分组或前景面积不一致")
        a, t, f = e["area"], e["hit"], e["fp"]
        if (
            not all(type(v) is int for v in (a, t, f, e["missed"]))
            or not 0 <= t <= a
            or not 0 <= f <= 224**2 - a
            or e["missed"] != a - t
            or (a and 2 * t >= a)
            or (not a and not f)
        ):
            raise ValueError("无效的低召回层或误报层")
        seen.add(i)
    return group


def add_positives(row, parts, errors, rng):
    kinds = verify_errors(row, errors)
    positives = {e["index"]: e for e in errors if e["area"]}
    used = set(np.concatenate(parts).tolist())
    if len(used) != sum(map(len, parts)):
        raise ValueError("基础采样有重复层")
    result = [part.copy() for part in parts]
    slots = list(rng.permutation(len(parts)))
    swaps = []
    # 同次检查每轮最多替换一张。优先补回漏分体素多的层，不重复复制微小标注。
    for i, e in sorted(positives.items(), key=lambda item: (-item[1]["missed"], item[0])):
        if not slots or e["missed"] < MIN_MISSED:
            break
        if i in used:
            continue
        for r in slots:
            options = [k for k, j in enumerate(parts[r]) if kinds[j] == kinds[i] and j not in positives]
            if not options:
                continue
            k = int(rng.choice(options))
            old = int(parts[r][k])
            result[r][k] = i
            swaps.append(
                dict(
                    round=int(r) + 1,
                    old_z=row["z"][old],
                    new_z=e["z"],
                    group=e["group"],
                    missed=e["missed"],
                )
            )
            slots.remove(r)
            break
    if len(np.unique(np.concatenate(result))) != len(used) or any(
        not np.array_equal(kinds[x], kinds[y])
        or not np.array_equal(x[row_area(row, x) == 0], y[row_area(row, y) == 0])
        for x, y in zip(parts, result)
    ):
        raise ValueError("阳性挖掘改变了阴性、切片类型或去重条件")
    return result, swaps


def row_area(row, ids):
    return np.asarray(row["area"])[ids]


def paired_plan(rows, mining):
    scans = mining["scans"]
    if {row["case"] for row in rows} != set(scans):
        raise ValueError("挖掘记录和训练集不匹配")
    initial = schedule(rows, "stratified", SEED)[0][:ROUNDS]
    rng = np.random.default_rng(SEED + 1)
    control = [{} for _ in initial]
    candidate = [{} for _ in initial]
    totals = Counter()
    before = Counter()
    additions = Counter()
    changes = {}
    for row in rows:
        name = row["case"]
        errors = scans[name]
        verify_errors(row, errors)
        hard = {e["index"]: e["group"] for e in errors}
        totals.update(hard.values())
        neg = [e for e in errors if not e["area"]]
        selected = [p[name] for p in initial]
        shared, negatives, _ = replace_negatives(row, selected, neg, rng)
        updated, positives = add_positives(row, shared, errors, rng)
        for r, (ctrl, cand) in enumerate(zip(shared, updated)):
            before.update(hard[i] for i in ctrl if i in hard)
            control[r][name] = ctrl
            candidate[r][name] = cand
        additions.update(s["group"] for s in positives)
        changes[name] = dict(shared_negatives=negatives, positives=positives)
    return (
        control,
        candidate,
        dict(
            seed=SEED,
            rounds=ROUNDS,
            min_missed=MIN_MISSED,
            mined=dict(totals),
            control_hard=dict(before),
            candidate_hard=dict(before + additions),
            added=dict(additions),
            changes=changes,
            control=[{n: i.tolist() for n, i in p.items()} for p in control],
            candidate=[{n: i.tolist() for n, i in p.items()} for p in candidate],
        ),
    )
