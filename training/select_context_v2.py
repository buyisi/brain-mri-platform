"""在旧版与续训练权重之间插值。仅在验证组选择，推理仍为单个 U-Net。"""

import torch

from .context_v2_data import START
from .expanded import read, sha, write_json
from .finetune import load_rows
from .model import UNet2D
from .train_context_v2 import selection, validate

FRACTIONS = (0.125, 0.25, 0.5, 0.75, 1.0)


def interpolate(old, new, fraction):
    if not 0 <= fraction <= 1 or old.keys() != new.keys():
        raise ValueError("插值系数或网络结构不符")
    result = {}
    for k, a in old.items():
        b = new[k]
        if a.shape != b.shape or a.dtype != b.dtype:
            raise ValueError("权重尺寸或类型不匹配")
        # 包括 BatchNorm 浮点统计量。整数计数不参与插值与推理。
        result[k] = torch.lerp(a, b, fraction) if a.is_floating_point() else b.clone()
    return result


def choose(out, lock, device):
    decision, target = out / "selected.json", out / "selected.pt"
    if decision.exists():
        saved = read(decision)
        if (
            saved["trained"] != lock
            or saved["best_sha256"] != sha(target)
            or saved["threshold"] != 0.50
        ):
            raise ValueError("最终权重或选择记录不匹配")
        return target, saved
    if (out / "comparison.json").exists():
        raise ValueError("测试组已打开，禁止重新选择")
    _, val = load_rows(out, START)
    old = torch.load(START, map_location="cpu", weights_only=True)
    new = torch.load(out / "best.pt", map_location="cpu", weights_only=True)
    if (
        sha(START) != lock["base_sha256"]
        or sha(out / "best.pt") != lock["best_sha256"]
        or new["config"] != read(out / "config.json")
        or old["config"]["model"] != new["config"]["model"]
    ):
        raise ValueError("权重或结构不一致")
    baseline = read(out / "baseline.json")
    model = UNet2D(**new["config"]["model"]).to(device, memory_format=torch.channels_last)
    options = []
    for fraction in FRACTIONS:
        if fraction == 1:
            metrics = new["val"]
        else:
            model.load_state_dict(interpolate(old["state_dict"], new["state_dict"], fraction))
            rows, metrics = validate(out, val, model, device)
            write_json(out / f"validation-mix-{fraction}.json", rows)
        ok, score = selection(baseline, metrics)
        options.append(dict(fraction=fraction, eligible=ok, score=score, metrics=metrics))
        print(
            "validation",
            fraction,
            ok,
            metrics["dice"],
            metrics["small_recall"],
            metrics["empty_fp_rate"],
            flush=True,
        )
    winner = max(options, key=lambda r: (r["eligible"], r["score"]))
    fraction = winner["fraction"]
    weights = interpolate(old["state_dict"], new["state_dict"], fraction)
    config = dict(new["config"], interpolation=fraction, trained_sha256=lock["best_sha256"])
    tmp = target.with_suffix(".tmp")
    torch.save(dict(new, config=config, val=winner["metrics"], state_dict=weights), tmp)
    tmp.replace(target)
    saved = dict(
        best_sha256=sha(target),
        trained=lock,
        threshold=0.50,
        candidates=options,
        improved_validation=winner["eligible"] and winner["score"] > lock["baseline_score"],
        **winner,
    )
    write_json(decision, saved)
    print("locked selection", fraction, saved["best_sha256"], flush=True)
    return target, saved
