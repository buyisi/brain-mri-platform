"""分层策略和普通对照使用等量的训练切片，均不触及验证和测试数据。"""
from types import SimpleNamespace

import numpy as np
import pytest

from evaluation.expanded import sampling_metrics, summarize
from evaluation.metrics import scores
from .sampling import schedule, strata, QUOTA, ROUNDS
from .sampling_data import sampling_split


def record(values, z=None):
    return dict(case="example", split="train", area=values, slices=len(values),
                foreground=sum(values), positive=sum(v > 0 for v in values),
                z=list(range(len(values))) if z is None else z)


def test_boundaries_use_native_z():
    item = record([0, 1, 299, 300, 0, 0], [0, 7, 8, 9, 12, 13])
    assert strata(item).tolist() == ["other", "small", "small", "large", "near", "other"]
    item["z"][3] = 8
    with pytest.raises(ValueError, match="层号"):
        strata(item)


def test_every_round_receives_requested_strata_and_is_reproducible():
    item = record([0]*30 + [200]*10 + [500]*30 + [0]*30)
    first, stats = schedule([item], "stratified", 42)
    second, _ = schedule([item], "stratified", 42)
    assert stats["counts"] == [QUOTA]*ROUNDS
    for i, part in enumerate(first):
        assert np.array_equal(part["example"], second[i]["example"])


@pytest.mark.parametrize("values", [[0]*139, [400]*133, [0]*15+[100]*2+[700]*46,
                                    [0]*9+[1]+[0]*4, [25]*24, [0, 1, 300]])
def test_fallback_and_integer_edges(values):
    item = record(values)
    for seed in range(16):
        plans = []
        for mode in ("stratified", "uniform"):
            parts, _ = schedule([item], mode, seed)
            ids = np.concatenate([p["example"] for p in parts])
            assert len(ids) == len(set(ids)) == min(24, len(values))
            assert min(ids) >= 0 and max(ids) < len(values)
            plans.append(sorted(len(p["example"]) for p in parts))
        assert plans[0] == plans[1]


@pytest.mark.parametrize("role", ["val", "test", "previous_test", "audit", "original_test", "legacy_test"])
def test_no_sampling_held_out_scans(role):
    with pytest.raises(ValueError, match="训练集"):
        schedule([dict(split=role)], "stratified", 9)


def test_parent_and_holdout_patients_are_not_reused():
    cases = [SimpleNamespace(patient=str(p), name=f"{p}-{j}", scheme="gli")
             for p in range(9) for j in (0,1)]
    prior = [dict(patient=str(i), case=f"{i}-1", split=s)
             for i,s in enumerate(("train", "val", "test", "previous_test", "audit", "original_test"))]
    rows = sampling_split(cases, prior, test=3)
    assert len({r["patient"] for r in rows}) == len(rows) == 9
    assert {r["patient"] for r in rows if r["split"]=="test"} == {"6", "7", "8"}
    assert [r["split"] for r in rows[:4]] == ["train", "val", "previous_test", "legacy_test"]


def test_primary_contrast_excludes_the_old_checkpoint_and_missing_strata():
    extras = sampling_metrics(dict(small=dict(slices=0), empty=dict(slices=0, false_alarm_slices=0)))
    assert all(v is None for v in extras.values())
    def item(tp):
        return {**scores(tp,0,4-tp), **extras, "hd95_mm":None, "small_recall":None}
    paired = summarize([dict(base=item(0), control=item(4), candidate=item(2))], "control")
    assert paired["worse"]==1 and paired["mean_gain"] < 0
    assert paired["candidate"]["small_dice_n"] == 0
