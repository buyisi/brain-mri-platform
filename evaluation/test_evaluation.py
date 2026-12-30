"""使用微型数组测试物理距离、阈值隔离、评估和报告重建，无需下载影像。"""

import json

import numpy as np
import pytest
import torch

from training.dataset import CHANNELS
from training.model import UNet2D
from .evaluate import aggregate, evaluate
from .metrics import analyze, distances, per_slice, pooled, scores
from .protocol import Experiment, THRESHOLDS, choose, digest, load_case, save_json
from .report import build_report


def test_counts_are_pooled_and_empty_handled():
    truth = np.array([[[1, 0, 1]], [[0, 0, 0]]], dtype=bool)
    pred = np.array([[[1, 1, 0]], [[0, 0, 0]]], dtype=bool)
    layers = per_slice(pred, truth)
    assert layers[1]["dice"] is None
    assert pooled(layers) == dict(tp=1, fp=1, fn=1, dice=.5, iou=1/3, precision=.5, recall=.5)
    assert scores(0, 0, 2)["precision"] is None
    assert scores(0, 0, 2)["dice"] == 0


def test_nonconsecutive_slices_and_spacing_xyz():
    a = np.zeros((2, 5, 5), dtype=bool)
    b = a.copy()
    a[0, 1, 1] = True
    b[1, 3, 2] = True
    # z 方向相差 3 层，y 相差 2 个像素，x 方向错开 1 个像素。
    result = distances(a, b, np.array([1, 4]), 5, (2, 3, 4))
    assert result["hd_mm"] == pytest.approx(np.sqrt(2**2 + 6**2 + 12**2))
    assert result["hd95_mm"] == result["hd_mm"]
    assert result["worst_z"] == 1


def test_distance_symmetry_outlier_and_empty():
    a = np.zeros((3, 16, 16), dtype=bool)
    a[1, 1:8, 1:8] = True
    b = a.copy()
    b[1, 7, 15] = True
    args = np.arange(3), 3, (1, 1, 1)
    assert distances(a, a, *args)["hd_mm"] == 0
    assert distances(b, a, *args)["hd_mm"] == distances(a, b, *args)["hd_mm"] == 8
    assert distances(a, b, *args)["hd95_mm"] == 0
    assert distances(a, b, *args)["worst_side"] == "label"
    assert distances(a, np.zeros_like(b), *args)["hd_mm"] is None


def test_size_groups_and_undefined_distances():
    y = np.zeros((3, 20, 20), dtype=bool)
    y[1].flat[:299] = True
    y[2].flat[:300] = True
    row = dict(source_slices=3, lps_grid=dict(spacing_xyz=[1, 1, 1]))
    r = analyze(np.zeros_like(y), y, np.arange(3), row)
    assert [r["groups"][k]["slices"] for k in ("empty", "small", "large")] == [1, 1, 1]
    assert r["groups"]["small"]["fn"] == 299
    assert r["groups"]["large"]["fn"] == 300
    assert aggregate([dict(baseline=r)], "baseline")["valid_distances"] == 0


def test_validation_selection_and_tie_rule():
    rows = [dict(threshold=t, **scores(2, 1, 1)) for t in THRESHOLDS]
    assert choose(rows) == .5
    rows[2].update(scores(3, 1, 0))
    assert choose(rows) == .6
    with pytest.raises(ValueError):
        choose(rows[1:])


def make_case(path, z=(0, 1)):
    x = np.ones((2, 4, 32, 32), dtype=np.float32)
    y = np.zeros((2, 32, 32), dtype=np.uint8)
    y[0, 0, 0] = 1
    np.savez(path, images=x, mask=y, labels=y, z_index=np.array(z))


def fixture(tmp_path):
    cases, counts = [], {}
    for i, split in enumerate(("train", "val", "test")):
        path = tmp_path / split / "fixture.npz"
        path.parent.mkdir()
        # 故意不创建测试文件，先证明选择阶段不需要测试集。
        if split == "val":
            make_case(path)
        cases.append(dict(patient=str(i), split=split, file=f"{split}/fixture.npz", slices=2,
                          size=32, source_slices=2, foreground=1,
                          lps_grid=dict(direction=np.eye(3).ravel().tolist(), size_xyz=[32, 32, 2],
                                        spacing_xyz=[1, 1, 1])))
        counts[split] = dict(patients=1, cases=1, slices=2, foreground=1)
    save_json(tmp_path / "summary.json", dict(verified=True, seed=42, synthetic=False, splits=counts))
    manifest = tmp_path / "manifest.json"
    save_json(manifest, dict(synthetic=False, seed=42, channels=CHANNELS,
                             task="whole tumor (label > 0)", cases=cases))
    model = UNet2D(base=2)
    config = dict(model={"base": 2}, manifest_sha256=digest(manifest), channels=CHANNELS,
                  threshold=.5, target="whole tumor (label > 0)", size=32, amp=False, batch_size=2)
    torch.save(dict(epoch=1, state_dict=model.state_dict(), config=config, val=scores(1, 1, 0)),
               tmp_path / "fixture.pt")
    return cases


def test_select_before_test_and_regenerate(tmp_path):
    fixture(tmp_path)
    exp = Experiment(tmp_path, tmp_path / "fixture.pt", "cpu")
    out = tmp_path / "result"
    out.mkdir()
    probs = np.zeros((2, 32, 32), dtype=np.float32)
    probs[0, 0, :2] = [.95, .5]
    exp.predict = lambda x: probs
    exp.select(out)
    plan = exp.locked_plan(out)
    assert plan["selected"] == .55
    make_case(tmp_path / "test/fixture.npz")
    res = evaluate(exp, out)
    assert res["overall"]["baseline"]["dice"] == 2/3
    assert res["overall"]["selected"]["dice"] == 1
    assert res["overall"]["selected"]["hd_mm"] == 0
    build_report(tmp_path, out)
    assert "__PAYLOAD__" not in (out / "index.html").read_text(encoding="utf-8")
    assert json.loads((out / "results.json").read_text(encoding="utf-8")) == res
    plan["selected"] = .9
    save_json(out / "selection.json", plan)
    with pytest.raises(ValueError, match="验证选择"):
        exp.locked_plan(out)
    with pytest.raises(ValueError, match="不匹配"):
        build_report(tmp_path, out)


def test_reject_invalid_geometry_and_mixed_splits(tmp_path):
    row = fixture(tmp_path)[-1]
    make_case(tmp_path / "test/fixture.npz", (1, 1))
    with pytest.raises(ValueError, match="层号"):
        load_case(tmp_path, row, "test", 32)
    make_case(tmp_path / "test/fixture.npz")
    row["lps_grid"]["spacing_xyz"][2] = -1
    with pytest.raises(ValueError, match="毫米"):
        load_case(tmp_path, row, "test", 32)
    with pytest.raises(ValueError, match="集合"):
        load_case(tmp_path, row, "val", 32)
