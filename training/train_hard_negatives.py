"""在固定的分层权重上，对照随机阴性与适量困难阴性。"""
import argparse
from pathlib import Path

import torch

from .expanded import read, sha, write_json
from .hard_negative_data import OUT, PARENT, START
from .hard_negatives import SEED, checked_rows, paired_plan
from .sampling import ROUNDS
from .train_sampling import run_arm

RATE = 2e-5


def run(out):
    if any((out / name).exists() for name in ("control", "history.csv", "locked.json", "best.pt")):
        raise FileExistsError("请勿覆盖已有的对照实验")
    train, val = checked_rows(out)
    mining = read(out / "mining.json")
    if (mining["weights_sha256"] != sha(START) or mining["prepared_sha256"] != sha(out/"prepared.json")
            or mining["threshold"] != .5 or sha(START) != read(PARENT / "locked.json")["best_sha256"]):
        raise ValueError("缓存、模型或阈值与误报挖掘阶段不一致")
    torch.set_num_threads(4)
    ckpt = torch.load(START, weights_only=True, map_location="cpu")
    old = ckpt["config"]
    if (old != read(PARENT / "config.json") or old["threshold"] != .5
            or old["manifest_sha256"] != sha(PARENT / "split.json")
            or old["sampling"] != "stratified" or ckpt["epoch"] != old["base_epoch"] + old["epochs"]):
        raise ValueError("上次分层版训练快照不符")
    control, hard, plan = paired_plan(train, mining)
    if not plan["changed_cases"]:
        raise ValueError("没有可替换的误报层，不执行相同的重复训练")
    write_json(out/"sampling.json", plan)
    print({k:v for k,v in plan.items() if k != "changes"}, flush=True)
    settings = dict(old, device=torch.cuda.get_device_name(), torch=str(torch.__version__), seed=SEED,
                    base_epoch=ckpt["epoch"], base_sha256=sha(START), lr=RATE, min_lr=RATE/10,
                    epochs=ROUNDS, selection="fixed endpoint", manifest_sha256=sha(out/"split.json"),
                    samples_by_round=[sum(map(len, part.values())) for part in control])
    ref = run_arm(out, ckpt, train, val, control, "stratified-control", settings,
                  parent=PARENT, control=True)
    new = run_arm(out, ckpt, train, val, hard, "hard-negative", settings, parent=PARENT)
    write_json(out / "locked.json", dict(**new, control=ref, plan_sha256=sha(out / "sampling.json"),
                                         mining_sha256=sha(out / "mining.json")))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=OUT)
    run(parser.parse_args().out)
