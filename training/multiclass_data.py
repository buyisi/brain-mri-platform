"""BraTS 2023 GLI 四分类训练数据。仅缓存训练切片和完整验证检查，不打开测试影像。"""

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import argparse
import numpy as np
import SimpleITK as sitk

from preprocessing.pipeline import convert
from .expanded import RAW, ROOT, discover, plan, read, sha, write_json
from .web_weights import resolve_weights
from .sampling import strata

OUT = ROOT / "multiclass-v1"
PREV = ROOT / "fusion-v1"
PARENT = ROOT / "context-v3"
SEED = 30425
TEST = 50
EPOCHS = 3
PER_ROUND = 8
LABELS = ["background", "NCR", "ED", "ET"]


def register(scans):
    prior = read(PREV / "split.json")
    lock = read(PREV / "locked.json")
    base = resolve_weights()
    if (
        sha(PREV / "split.json") != lock["split_sha256"]
        or read(PREV / "comparison.json")["locked"] != lock
        or sha(PARENT / "split.json") != prior["parent_split"]
        or sha(base) != lock["models"]["web"]["sha256"]
        or lock["threshold"] != 0.50
    ):
        raise ValueError("历史患者分组或网页权重不符")
    source = read(PARENT / "split.json")["cases"]
    groups = {r["case"]: r["split"] for r in source if r["split"] in ("train", "val")}
    protected = [dict(r, split=groups.get(r["case"], "reserved")) for r in prior["cases"]]
    rows = plan(scans, protected, [], seed=SEED, extra=(0, 0, TEST))
    return dict(
        seed=SEED,
        base=base.relative_to(ROOT.resolve()).as_posix(),
        base_sha256=sha(base),
        parent_sha256=sha(PREV / "split.json"),
        threshold=0.5,
        labels=LABELS,
        cases=rows,
    )


def sample(row, counts, seed):
    kinds = strata(row)
    if counts.shape != (len(kinds), 3) or not np.array_equal(counts.sum(1), row["area"]):
        raise ValueError("各区域面积与全肿瘤标注不一致")
    n = len(kinds)
    if n < EPOCHS * PER_ROUND:
        raise ValueError("检查切片不足")
    rng = np.random.default_rng(seed)
    available = np.ones(n, dtype=bool)
    pos = counts.sum(1) > 0
    ncr, ed, et = counts.T
    requested = [
        ncr >= 32,
        et >= 32,
        ed >= 100,
        (et + ncr) >= 100,
        kinds == "small",
        kinds == "large",
        kinds == "near",
        kinds == "other",
    ]
    rounds = [[] for _ in range(EPOCHS)]
    for slot, mask in enumerate(requested):
        for r in rng.permutation(EPOCHS):
            for pool in (mask, pos if slot < 6 else ~pos, np.ones(n, dtype=bool)):
                possible = np.flatnonzero(pool & available)
                if len(possible):
                    idx = int(rng.choice(possible))
                    available[idx] = False
                    rounds[r].append(idx)
                    break
    return np.array(rounds, dtype=int)


def prepare(out):
    sitk.ProcessObject.SetGlobalDefaultNumberOfThreads(1)
    scans = discover(RAW)
    spec = register(scans)
    cache = out / "cache"
    cache.mkdir(parents=True, exist_ok=True)
    if (out / "locked.json").exists() or (
        (out / "split.json").exists() and read(out / "split.json") != spec
    ):
        raise FileExistsError("分组有变化或实验已锁定")
    write_json(out / "split.json", spec)
    byname = {s.name: s for s in scans}
    expected = read(PARENT / "prepared.json")["cases"]
    rows = [r for r in spec["cases"] if r["split"] in ("train", "val")]
    if rows != [{k: r[k] for k in ("case", "patient", "split")} for r in expected]:
        raise ValueError("历史训练或验证集不一致")

    def one(item):
        i, row = item
        name = row["case"]
        path = cache / (name + ".npy")
        record = cache / (name + ".json")
        if record.exists() and path.exists():
            meta = read(record)
            if meta["sha256"] == sha(path) and all(meta[k] == row[k] for k in row):
                return meta
        scan = byname[name]
        if scan.scheme != "gli" or scan.patient != row["patient"]:
            raise ValueError("只支持本项目 GLI 0/1/2/3 标签")
        a, _ = convert(scan, 224)
        y = a["labels"]
        if (
            a["z_index"].tolist() != expected[i]["z"]
            or np.count_nonzero(y) != expected[i]["foreground"]
        ):
            raise ValueError("标签或层号与历史预处理不符")
        counts = np.stack([np.sum(y == k, axis=(1, 2)) for k in (1, 2, 3)], 1)
        ids = (
            sample(expected[i], counts, SEED + i).ravel()
            if row["split"] == "train"
            else np.arange(len(y))
        )
        packed = np.empty((len(ids), 5, 224, 224), dtype=np.float16)
        packed[:, :4] = a["images"][ids]
        packed[:, 4] = y[ids]
        if not np.isfinite(packed).all() or not np.array_equal(packed[:, 4], y[ids]):
            raise ValueError("缓存数据无效")
        np.save(path, packed)
        meta = dict(
            **row,
            sha256=sha(path),
            z=a["z_index"][ids].tolist(),
            original_slices=len(y),
            voxels=counts.sum(0).tolist(),
            selected_voxels=counts[ids].sum(0).tolist(),
            selected_positive=(counts[ids] > 0).sum(0).tolist()
        )
        write_json(record, meta)
        return meta

    cases = []
    with ThreadPoolExecutor(max_workers=4) as pool:
        for result in pool.map(one, enumerate(rows)):
            cases.append(result)
            if len(cases) % 40 == 0 or len(cases) == len(rows):
                print("prepared", len(cases), "/", len(rows), flush=True)
    write_json(out / "prepared.json", dict(split_sha256=sha(out / "split.json"), cases=cases))
    print("ready", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=OUT)
    prepare(parser.parse_args().out)
