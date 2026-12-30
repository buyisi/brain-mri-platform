"""训练集挖掘、配额与对照公平性。"""
import copy

import numpy as np
import pytest

from .hard_negatives import paired_plan, replace_negatives, score_case
from .sampling import strata
from .test_sampling import record


def example():
    row = record([0]*12 + [1]*12 + [666]*12 + [0]*14)
    choices = [np.array([i, i+3, i+9, i+12, i+15, i+24, i+27, i+30]) for i in range(3)]
    return row, choices


def alarm(row, i, count=1):
    return dict(index=i, fp=count, z=row["z"][i], group=str(strata(row)[i]))


def test_mining_only_runs_on_four_channels_of_truly_empty_slices():
    row = record([0, 1, 0, 2])
    data = np.zeros((4, 5, 2, 2))
    data[:, 0, 0, 0] = np.arange(4)
    data[1, 4, 0, 0] = data[3, 4, 0, :] = 1
    def infer(x):
        assert x.shape == (2, 4, 2, 2)
        assert x[:,0,0,0].tolist() == [0, 2]
        return x[:,0] > 0
    assert score_case(row, data, infer) == [alarm(row, 2)]
    data[0,4,0,0] = 1
    with pytest.raises(ValueError, match="掩码"):
        score_case(row, data, infer)


@pytest.mark.parametrize("split", ["val", "test", "previous_test", "legacy_test", "audit", "original_test"])
def test_mining_refuses_heldout_data(split):
    row, _ = example()
    row["split"] = split
    with pytest.raises(ValueError, match="训练集"):
        score_case(row, None, None)


def test_largest_unused_errors_replace_only_matching_empty_slots():
    row, ids = example()
    original = copy.deepcopy(ids)
    errors = [alarm(row, i, fp) for i, fp in [(0,90), (8,1), (7,3), (6,2), (40,4), (36,100)]]
    out, changes, before = replace_negatives(row, ids, errors, np.random.default_rng(1))
    assert before == 1 and [s["new_z"] for s in changes] == [40, 7, 6]
    assert len(set(np.concatenate(out))) == 24 and 0 in np.concatenate(out)
    kinds = strata(row)
    for a, b, c in zip(original, ids, out):
        assert np.array_equal(a, b)
        assert np.count_nonzero(a != c) == 1
        assert np.array_equal(kinds[a], kinds[c])
        assert all(row["area"][i] == 0 for i in c[a != c])


def test_near_limit_and_no_swap_when_already_hard():
    row, ids = example()
    errors = [alarm(row, i, i) for i in (36, 37, 38)]
    _, swaps, _ = replace_negatives(row, ids, errors, np.random.default_rng(4))
    assert len(swaps) == 1 and swaps[0]["new_z"] == 38
    errors.extend(alarm(row, i) for i in (9, 10, 11))
    out, swaps, _ = replace_negatives(row, ids, errors, np.random.default_rng(4))
    assert not swaps and np.array_equal(out, ids)


@pytest.mark.parametrize("kind", ["positive", "wrong_z", "duplicate", "zero", "outside"])
def test_invalid_mining_metadata(kind):
    row, ids = example()
    errors = [alarm(row, 7)]
    if kind == "positive":
        errors = [alarm(row, 12)]
    elif kind == "wrong_z":
        errors[0]["z"] += 1
    elif kind == "duplicate":
        errors *= 2
    elif kind == "zero":
        errors[0]["fp"] = 0
    else:
        errors[0]["index"] = -1
    with pytest.raises(ValueError, match="误报层"):
        replace_negatives(row, ids, errors, np.random.default_rng(4))


def test_empty_mining_result_uses_control_and_no_cross_case_swaps():
    row, _ = example()
    info = dict(scans={row["case"]: []}, empty=26, false_alarms={})
    control, candidate, plan = paired_plan([row], info)
    assert plan["candidate_hard"] == 0 and plan["changes"] == {}
    for a,b in zip(control, candidate):
        assert np.array_equal(a[row["case"]], b[row["case"]])
    info["scans"]["heldout"] = []
    with pytest.raises(ValueError, match="训练检查"):
        paired_plan([row], info)
