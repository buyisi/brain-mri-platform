"""按患者对照，空白层数不同的两人权重相同。"""
import pytest

from .expanded import empty_metrics, paired_change, summarize
from .metrics import scores


def metrics(empty, fp_layers, small):
    return dict(**scores(9, 1, 1), hd95_mm=2, small_recall=small, small_precision=.8,
                small_dice=.7, empty_fp_rate=fp_layers/empty, empty_slices=empty,
                empty_fp_slices=fp_layers, empty_fp_voxels=3*fp_layers)


def test_mean_patient_rate_is_distinct_from_pooled_counts():
    rows = [dict(control=metrics(10, 4, None), candidate=metrics(10, 2, None)),
            dict(control=metrics(90, 0, .7), candidate=metrics(90, 9, .6))]
    result = summarize(rows, "control")
    assert result["candidate"]["empty_fp_rate"] == pytest.approx(.15)
    assert result["candidate"]["empty_fp_slices"] == 11
    assert result["candidate"]["empty_fp_voxels"] == 33
    change = result["changes"]["empty_fp_rate"]
    assert change["delta"] == pytest.approx(-.05)
    assert change["lower"] == change["higher"] == 1
    assert result["changes"]["small_recall"]["patients"] == 1
    assert result["changes"]["small_recall"]["delta"] == pytest.approx(-.1)
    assert paired_change(rows[:1], "control", "small_recall") is None


def test_counts_ties_and_patient_pairing():
    rows = [dict(control={"rate": a}, candidate={"rate": b})
            for a,b in ((None,.3),(.1,.1),(.3,None),(.2,.15),(.1,.09))]
    result = paired_change(rows, "control", "rate")
    assert result["patients"] == 3
    assert result["lower"] == 2 and result["higher"] == 0 and result["same"] == 1
    assert result["bootstrap95"][1] <= 0


def test_empty_layers_use_original_coordinates_and_exclude_missed_positives():
    layers = [scores(0, 1, 0), scores(0, 2, 5), scores(0, 3, 0), scores(0, 0, 0)]
    stats = dict(groups={"empty": dict(slices=3, false_alarm_slices=2, fp=4)}, layers=layers)
    metrics = empty_metrics(stats, [1, 9, 12, 14])
    assert metrics["near_fp_rate"] == 1
    assert metrics["far_fp_rate"] == .5
    assert empty_metrics(stats, [1, 9, 13, 14])["near_fp_rate"] is None
