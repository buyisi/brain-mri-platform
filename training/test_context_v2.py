from types import SimpleNamespace

import numpy as np
import pytest
import torch

from evaluation.context_v2 import held_out_rows
from .context_v2_data import split
from .sampling import strata
from .train_context_v2 import ContextLoss, plan_slices, selection


def test_split_excludes_old_patients_and_other_visits():
    scans = [SimpleNamespace(name=f"case{i}", patient=i, scheme="gli") for i in range(10)]
    scans.append(SimpleNamespace(name="revisit", patient=1, scheme="gli"))
    old = [
        dict(case=f"case{i}", patient=i, split=name)
        for i, name in enumerate(["train", "test", "audit", "val", "reserved"])
    ]
    rows = split(scans, old, extra=(1, 1, 3))
    assert len(rows) == 10
    assert rows == split(scans[::-1], old, extra=(1, 1, 3))
    assert {r["patient"] for r in rows if r["split"] == "reserved"} == {1, 4}
    selected = held_out_rows(rows, old)
    assert len(selected) == 4
    assert all(r["patient"] >= 5 for r in selected if r["split"] == "test")
    with pytest.raises(ValueError):
        held_out_rows([dict(case="revisit", patient=1, split="test")], old)
    with pytest.raises(ValueError):
        held_out_rows(rows + [selected[0]], old)


def test_budget_and_small_slice_selection():
    area = [0] * 12 + [299] * 12 + [300] * 12 + [0] * 12
    row = dict(
        case="scan",
        split="train",
        z=list(range(len(area))),
        area=area,
        slices=len(area),
        positive=24,
        foreground=sum(area),
    )
    parts, info = plan_slices([row], 5)
    assert info == plan_slices([row], 5)[1]
    assert info["added_small"] == 3
    assert len(np.unique(np.concatenate([part["scan"] for part in parts]))) == 24
    for part in parts:
        group = strata(row)[part["scan"]].tolist()
        assert len(group) == 8 and group.count("small") == 3
        assert group.count("near") == group.count("other") == 1
    with pytest.raises(ValueError):
        plan_slices([{**row, "split": "test"}], 5)


@pytest.mark.parametrize("empty", [False, True])
def test_loss_under_mixed_precision(empty):
    x = torch.zeros((2, 1, 32, 32), dtype=torch.float16, requires_grad=True)
    y = torch.zeros_like(x)
    if not empty:
        y[0, 0, 0, 0] = 1
        y[1, 0, :20, :20] = 1
    loss = ContextLoss(8)(x, y)
    loss.backward()
    assert loss.ndim == 0 and torch.isfinite(loss) and torch.isfinite(x.grad).all()
    assert (x.grad[y == 0] > 0).all()
    if not empty:
        assert x.grad[0, 0, 0, 0] < x.grad[1, 0, 0, 0] < 0


def test_validation_guards():
    base = dict(dice=0.88, small_dice=0.48, small_recall=0.40, empty_fp_rate=0.03)
    up = dict(base, small_recall=0.46)
    assert selection(base, up) > selection(base, base)
    assert not selection(base, dict(up, dice=0.877))[0]
    assert not selection(base, dict(up, empty_fp_rate=0.046))[0]


def test_interpolation_preserves_shape_and_integer_buffers():
    from .select_context_v2 import interpolate

    old = dict(weight=torch.tensor([1.0, 2.0]), batches=torch.tensor(4))
    new = dict(weight=torch.tensor([3.0, 0.0]), batches=torch.tensor(7))
    blended = interpolate(old, new, 0.25)
    assert blended["weight"].tolist() == [1.5, 1.5]
    assert blended["batches"].item() == 7 and blended["batches"].dtype == torch.long
    assert torch.equal(interpolate(old, new, 1.0)["weight"], new["weight"])
    assert torch.equal(interpolate(old, new, 0.0)["weight"], old["weight"])
    with pytest.raises(ValueError):
        interpolate(old, new, 1.25)
    with pytest.raises(ValueError):
        interpolate(old, dict(new, weight=torch.tensor([[0.0, 1.0]])), 0.5)


def test_selected_weights_cannot_be_replaced_after_testing(tmp_path):
    from .select_context_v2 import choose
    from .expanded import write_json, sha

    selected = tmp_path / "selected.pt"
    selected.write_bytes(b"initial")
    lock = {"threshold": 0.50}
    saved = dict(trained=lock, threshold=0.50, best_sha256=sha(selected))
    write_json(tmp_path / "selected.json", saved)
    write_json(tmp_path / "comparison.json", {})
    assert choose(tmp_path, lock, "cpu") == (selected, saved)
    selected.write_bytes(b"changed")
    with pytest.raises(ValueError):
        choose(tmp_path, lock, "cpu")
    (tmp_path / "selected.json").unlink()
    with pytest.raises(ValueError):
        choose(tmp_path, lock, "cpu")


def test_audit_requires_the_same_scan_and_both_predictions(tmp_path, monkeypatch):
    import evaluation.context_v2 as experiment

    previous = tmp_path / "v1"
    previous.mkdir()
    monkeypatch.setattr(experiment, "PREVIOUS", previous)
    truth = np.array([[[False, True]], [[True, False]]])
    masks = dict(web=truth, previous=~truth, candidate=truth)
    row = dict(case="scan")
    np.savez(previous / "scan.npz", reference=truth, z=[1, 2], base=truth, candidate=~truth)
    experiment.audit(tmp_path, row, truth, [1, 2], masks)
    with pytest.raises(ValueError):
        experiment.audit(tmp_path, row, truth, [2, 3], masks)
    with pytest.raises(ValueError):
        experiment.audit(tmp_path, row, truth, [1, 2], dict(masks, previous=truth))
