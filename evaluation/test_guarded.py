import numpy as np
import pytest
import torch

from training.metrics import SegLoss
from training.train_guarded import GuardedLoss
from .guarded import measure, qualifies


def test_guard_is_foreground_only_and_exactly_matches_bce_scaling():
    logits=torch.zeros((4,1,20,20), requires_grad=True)
    target=torch.zeros_like(logits)
    for i,n in enumerate([0,1,299,300]):
        target[i].view(-1)[:n]=1
    original=SegLoss(8)(logits,target)
    guarded=GuardedLoss(8)(logits,target)
    change=guarded-original
    expected=4*300*np.log(2)/target.numel()
    assert change.item()==pytest.approx(expected)
    delta=torch.autograd.grad(change,logits)[0]
    expected_grad = torch.zeros_like(delta)
    expected_grad[1:3] = -2 * target[1:3] / target.numel()
    torch.testing.assert_close(delta, expected_grad, atol=1e-9, rtol=1e-6)


def test_guarded_metrics_skip_empty_small_group_and_measure_empty_slices():
    y=np.zeros((3,20,20),dtype=bool)
    y[0]=True
    p=y.copy()
    p[1,1,1]=True
    metrics=measure(y,p)
    assert metrics["empty_fp_rate"]==.5 and metrics["empty_fp_voxels"]==1
    assert metrics["small_recall"] is None
    assert metrics["dice"]==pytest.approx(800/801)
    y[1,1,:2]=True
    assert measure(y,p)["small_recall"]==.5


def test_validation_gate_enforces_all_three_criteria():
    ref=dict(empty_fp_rate=.05,dice=.85)
    hard=dict(small_recall=.5)
    good=dict(empty_fp_rate=.04,small_recall=.52,dice=.85)
    def passes(**override):
        return qualifies(dict(control=ref,hard=hard,candidate={**good,**override}))
    assert passes()
    assert not passes(empty_fp_rate=.05)
    assert not passes(small_recall=.5)
    assert not passes(dice=.84)
