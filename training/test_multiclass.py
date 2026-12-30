import numpy as np
import pytest
import SimpleITK as sitk
import torch

from .model import UNet2D
from .multiclass import BraTSNet, decode, loss_fn, predict
from .multiclass_data import sample, EPOCHS, PER_ROUND
from .multiclass_predict import restore
from evaluation.multiclass_metrics import evaluate, summarize


def test_threshold_and_exclusive_labels():
    wt = torch.tensor([[[[-0.01, 0.0, 1.0, 10.0]]]])
    parts = torch.tensor([[[[0.0, 9.0, 0.0, 0.0]], [[0.0, 0.0, 4.0, 0.0]], [[3.0, 0.0, 0.0, 6.0]]]])
    result = decode(wt, parts)
    assert result.tolist() == [[[0, 1, 2, 3]]]
    assert result.dtype == torch.uint8


def test_frozen_baseline_and_gradients():
    device = torch.device("cpu")
    original = UNet2D(4, base=2).eval()
    model = BraTSNet(2)
    model.initialize(original.state_dict())
    model.train()
    assert not model.binary.training and model.regions.training
    x = torch.randn(2, 4, 32, 32)
    wt, parts, prior = model(x)
    torch.testing.assert_close(prior, original(x))
    torch.testing.assert_close(wt, prior)
    y = torch.randint(0, 4, (2, 1, 32, 32))
    loss = loss_fn(wt, parts, y)
    loss.backward()
    assert loss.isfinite() and all(p.grad is None for p in model.binary.parameters())
    assert model.output[-1].weight.grad.isfinite().all()
    assert model.output[-1].weight.grad.abs().sum() > 0
    pred, base = predict(model, x.numpy(), device)
    np.testing.assert_array_equal(pred > 0, base)
    with pytest.raises(ValueError):
        model(torch.zeros(1, 5, 32, 32))


@pytest.mark.parametrize("label", [0, 1, 2, 3])
def test_empty_or_absent_parts_remain_finite(label):
    wt = torch.zeros(1, 1, 16, 16, requires_grad=True)
    parts = torch.randn(1, 3, 16, 16, requires_grad=True)
    value = loss_fn(wt, parts, torch.full_like(wt, label))
    value.backward()
    assert value.isfinite() and wt.grad.isfinite().all() and parts.grad.isfinite().all()


def test_confusion_and_overlapping_regions():
    y = np.array([[[0, 1, 2, 3]]], np.uint8)
    pred = np.array([[[0, 3, 2, 1]]], np.uint8)
    r = evaluate(dict(case="a", patient="a", split="val"), y, pred, y > 0)
    assert r["regions"]["WT"]["dice"] == r["regions"]["TC"]["dice"] == 1
    assert r["regions"]["NCR"]["dice"] == r["regions"]["ET"]["dice"] == 0
    assert r["regions"]["ED"]["dice"] == 1
    assert summarize([r])["score"] == pytest.approx(2 / 3)
    with pytest.raises(ValueError):
        summarize([r, r])
    with pytest.raises(ValueError):
        evaluate(r, y, pred + 1, y > 0)


def test_both_empty_excluded_false_positive_counted():
    y = np.array([[[2, 2, 0]]], np.uint8)
    pred = np.array([[[2, 3, 0]]], np.uint8)
    row = evaluate(dict(case="x", patient="x", split="test"), y, pred, y > 0)
    summary = summarize([row])["regions"]
    assert summary["NCR"]["valid"] == 0 and summary["NCR"]["dice"] is None
    assert summary["ET"]["false_positive_only"] == 1 and summary["ET"]["dice"] == 0


def test_no_repeats_and_validation_not_sampled():
    counts = np.zeros((40, 3), dtype=np.int32)
    counts[6:16, 0] = 130
    counts[12:25, 1] = 310
    counts[16:34, 2] = 190
    area = counts.sum(1)
    row = dict(
        split="train",
        area=area.tolist(),
        z=list(range(40)),
        slices=40,
        positive=int((area > 0).sum()),
        foreground=int(area.sum()),
    )
    s = sample(row, counts, 13)
    assert s.shape == (EPOCHS, PER_ROUND) and len(np.unique(s)) == s.size
    assert (counts[s].sum(1) > 0).all()
    np.testing.assert_array_equal(sample(row, counts, 13), s)
    with pytest.raises(ValueError):
        sample(dict(row, split="val"), counts, 13)
    with pytest.raises(ValueError):
        sample(row, counts * 0, 13)


def test_native_orientation_and_padding_restored():
    native = sitk.Image([7, 9, 6], sitk.sitkFloat32)
    native.SetDirection((-1.0, 0.0, 0.0, 0.0, -1.0, 0.0, 0.0, 0.0, 1.0))
    native.SetOrigin((2.0, 3.0, 4.0))
    native.SetSpacing((1.1, 1.2, 1.3))
    canonical = sitk.DICOMOrient(native, "LPS")
    a = np.zeros((2, 8, 8), np.uint8)
    a[1, 3, 2] = 3
    a[0, 0, 0] = 2
    img = restore(a, [1, 4], -1, 1, native, canonical)
    result = sitk.GetArrayFromImage(sitk.DICOMOrient(img, "LPS"))
    assert result.shape == (6, 9, 7) and result[4, 2, 3] == 3 and np.count_nonzero(result) == 1
    assert img.GetDirection() == native.GetDirection() and img.GetOrigin() == native.GetOrigin()
    with pytest.raises(ValueError):
        restore(a, [5, 5], 0, 0, native, canonical)
