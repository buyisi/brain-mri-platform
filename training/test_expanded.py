"""扩展训练的分组、分层采样、模型锁定与整例统计回归。"""
from types import SimpleNamespace

import numpy as np
import pytest

from evaluation import expanded as experiment
from evaluation.expanded import summarize, verify
from .expanded import plan, write_json, sha
from .finetune import batches, measure, partition, full_batches
from .scale_data import extend


def test_plan_respects_existing_and_followups():
    cases = [SimpleNamespace(name=f"{p}-{i}", patient=str(p), scheme="gli")
             for p in range(11) for i in (0, 1)]
    old = [dict(case=f"{p}-0", patient=str(p), split=s)
           for p, s in enumerate(["train", "val", "test"])]
    rows = plan(cases, old, ["3-1"], extra=(3, 2, 2))
    assert rows == plan(list(reversed(cases)), old, ["3-1"], extra=(3, 2, 2))
    assert len({r["patient"] for r in rows}) == len(rows) == 11
    assert [r["split"] for r in rows[:4]] == ["train", "val", "original_test", "audit"]
    with pytest.raises(ValueError, match="同一患者"):
        plan(cases, old, ["0-1"], extra=(3, 2, 2))


def test_preserve_old_allocation_and_reserve_new_test():
    cases = [SimpleNamespace(name=f"{p}-{i}", patient=str(p), scheme="gli")
             for p in range(11) for i in (0, 1)]
    old = [dict(case=f"{p}-0", patient=str(p), split=s)
           for p, s in enumerate(["train", "val", "test", "original_test", "audit"])]
    enlarged = extend(cases, old, extra=4, test=2)
    roles = {r["patient"]:r["split"] for r in enlarged}
    assert len(roles) == len(enlarged) == 11
    assert [roles[str(p)] for p in range(5)] == ["train", "val", "previous_test",
                                               "original_test", "audit"]
    assert list(roles.values()).count("train") == 5
    assert list(roles.values()).count("test") == 2


def test_partitions_cover_every_slice_once_with_tails(monkeypatch):
    # 跨分块尾批和每张切片的四通道、标签均保持对应。
    rows = [dict(case=str(i), slices=9+i%4) for i in range(19)]
    def mock_volume(out, row):
        ids = np.arange(row["slices"]) + 20*int(row["case"])
        return np.broadcast_to(ids[:,None,None,None], (len(ids),5,224,224))
    monkeypatch.setattr("training.finetune.volume", mock_volume)
    parts = partition(rows, 6, 42)
    expected = sorted(i*20+z for i,r in enumerate(rows) for z in range(r["slices"]))
    seen = []
    for indices in parts:
        assert len(indices) == len(rows) and all(len(k) for k in indices.values())
        for x, y in full_batches(None, rows, np.random.default_rng(5), indices, 16):
            assert x.shape[1] == 4
            assert np.array_equal(x[:, 3, 0, 0], y[:, 0, 0, 0])
            seen.extend(y[:, 0, 0, 0].tolist())
    assert sorted(seen) == expected


def test_input_excludes_reference(tmp_path):
    (tmp_path / "cache").mkdir()
    x = np.zeros((8, 5, 224, 224), dtype=np.float16)
    x[:, 4, 50:80] = 1
    np.save(tmp_path / "cache/a.npy", x)
    inputs, labels = next(batches(tmp_path, [dict(case="a", slices=8)],
                                  np.random.default_rng(1), slices=8))
    assert inputs.shape == (8, 4, 224, 224) and inputs.count_nonzero() == 0
    assert labels.shape == (8, 1, 224, 224) and labels.sum().item() > 0


def test_equal_weight_patient_scores():
    def result(n, hit):
        truth = np.ones(n, dtype=bool)
        return dict(**measure(np.arange(n) < hit, truth), hd95_mm=1, small_recall=hit/n)
    summary = summarize([dict(base=result(3, 1), candidate=result(3, 3)),
                         dict(base=result(300, 300), candidate=result(300, 100))])
    assert summary["improved"] == summary["worse"] == 1
    assert summary["base"]["dice"] == summary["candidate"]["dice"] == .75
    assert summary["mean_gain"] == 0


def test_refuse_unlocked_or_changed_checkpoint(tmp_path):
    with pytest.raises(FileNotFoundError):
        verify(tmp_path)
    write_json(tmp_path / "locked.json", {"best_sha256": "0"*64})
    write_json(tmp_path / "split.json", {})
    (tmp_path / "best.pt").write_bytes(b"changed")
    with pytest.raises(ValueError, match="已变动"):
        verify(tmp_path)


def test_benchmark_uses_parent_and_keeps_old_test_separate(tmp_path, monkeypatch):
    parent, out = tmp_path / "first", tmp_path / "next"
    parent.mkdir()
    out.mkdir()
    monkeypatch.setattr(experiment, "OUT", parent)
    prior = dict(patient="A", case="A-001", split="test")
    write_json(parent/"split.json", dict(cases=[prior]))
    (parent/"best.pt").write_bytes(b"baseline")
    (out/"best.pt").write_bytes(b"candidate")
    write_json(out/"config.json", {})
    rows = [dict(prior, split="previous_test"), dict(patient="B", case="B-000", split="test")]
    def seal():
        write_json(out/"split.json", dict(parent_split=sha(parent/"split.json"),
                                         base_sha256=sha(parent/"best.pt"), cases=rows))
        write_json(out/"locked.json", dict(best_sha256=sha(out/"best.pt"),
                                          config_sha256=sha(out/"config.json"),
                                          split_sha256=sha(out/"split.json")))
    seal()
    assert experiment.baseline(out) == parent/"best.pt"
    assert verify(out) == rows
    rows[0]["split"] = "train"
    seal()
    with pytest.raises(ValueError, match="原有患者"):
        verify(out)
