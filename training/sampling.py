"""按检查抽样。只访问训练掩码，参考标注与网络四个输入通道分离。"""
from collections import Counter

import numpy as np

SMALL = 300
RADIUS = 3
QUOTA = {"small": 2, "large": 3, "near": 1, "other": 2}
ROUNDS = 3


def strata(row):
    if row["split"] != "train":
        raise ValueError("只能对训练集抽样")
    area, z = np.asarray(row["area"]), np.asarray(row["z"])
    if (area.ndim != 1 or len(area) != row["slices"] or area.shape != z.shape
            or not np.issubdtype(area.dtype, np.integer) or not np.issubdtype(z.dtype, np.integer)
            or (np.diff(z) <= 0).any() or (area < 0).any() or (area > 224**2).any()
            or area.sum() != row["foreground"] or (area > 0).sum() != row["positive"]):
        raise ValueError("训练层号或掩码统计不一致")
    # 用原始 z 层号判断距离，避免把已去除的层当作相邻层。
    pos = area > 0
    near = (~pos) & (np.abs(z[:, None] - z[pos][None, :]) <= RADIUS).any(axis=1)
    return np.select([pos & (area < SMALL), pos, near], ["small", "large", "near"], default="other")


def sample_case(group, rng, strategy):
    """每次检查在三轮中共抽 24 张，整组无放回。短病例最多用一次每张图。"""
    n = len(group)
    if n < ROUNDS:
        raise ValueError("有效切片数少于轮次")
    k = min(sum(QUOTA.values()) * ROUNDS, n)
    if strategy == "uniform":
        # 与原先按轴位分段的方式一致，各段随机取一张，分给不同轮次。
        edges = np.arange(k + 1) * n // k
        indices = rng.integers(edges[:-1], edges[1:])
        return [indices[r::ROUNDS] for r in range(ROUNDS)]
    if strategy != "stratified":
        raise ValueError("未知抽样策略")
    pools = {name: rng.permutation(np.flatnonzero(group == name)).tolist() for name in QUOTA}
    draws = [[] for _ in range(ROUNDS)]
    missing = []
    # 先保障每轮的原始配额。数量不足的层在各轮间轮流分，不重复复制稀有切片。
    for name, quota in QUOTA.items():
        for _ in range(quota):
            for r in rng.permutation(ROUNDS):
                if pools[name]:
                    draws[r].append(pools[name].pop())
                else:
                    missing.append((r, name))
    # 优先保持正负比例。没有足够阳性或阴性时，使用同一检查内剩余层补齐。
    fallback = {"small": "large", "large": "small", "near": "other", "other": "near"}
    for r, name in missing:
        for key in (fallback[name], *QUOTA):
            if pools[key]:
                draws[r].append(pools[key].pop())
                break
    # 正常 GLI 检查每轮有 8 张。极短输入按轮次均分，避免空轮。
    if n < ROUNDS * sum(QUOTA.values()):
        order = rng.permutation([i for seq in draws for i in seq])
        return [order[r::ROUNDS] for r in range(ROUNDS)]
    return [np.asarray(sorted(seq), dtype=int) for seq in draws]


def schedule(rows, strategy, seed):
    rng = np.random.default_rng(seed)
    parts = [{} for _ in range(ROUNDS)]
    counts = [Counter() for _ in range(ROUNDS)]
    population = Counter()
    for row in rows:
        group = strata(row)
        name = row["case"]
        if name in parts[0]:
            raise ValueError("检查重复")
        population.update(group.tolist())
        selected = sample_case(group, rng, strategy)
        all_ids = np.concatenate(selected)
        if (len(all_ids) != min(len(group), ROUNDS * sum(QUOTA.values()))
                or len(np.unique(all_ids)) != len(all_ids)):
            raise ValueError("抽样数量异常或存在重复层")
        for r, ids in enumerate(selected):
            parts[r][name] = ids
            counts[r].update(group[ids].tolist())
    return parts, dict(population=dict(population), counts=list(map(dict, counts)),
                       total=dict(sum(counts, Counter())))
