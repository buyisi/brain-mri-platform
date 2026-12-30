import numpy as np
import pytest
from evaluation.context_v3 import new_rows
from evaluation.context_v3_metrics import metrics
from .hard_positives import score
from .context_v3_sampling import add_positives, paired_plan, verify_errors
from .train_context_v3 import matched_round


def scan(area, split="train"):
    return dict(
        case="A",
        split=split,
        patient="P",
        area=area,
        slices=len(area),
        positive=sum(n > 0 for n in area),
        foreground=sum(area),
        z=list(range(3, 3 + len(area))),
    )


def test_mine_only_train_no_label_input_and_strict_half():
    data = np.zeros((5, 5, 20, 20), np.float16)
    data[1:4, 4] = 1
    row = scan([0, 400, 400, 400, 0])

    def infer(x, z):
        assert not x.any() and x.shape == (5, 4, 20, 20) and z == [3, 4, 5, 6, 7]
        pred = np.zeros_like(x[:, 0], dtype=bool)
        pred[0, 0, 0] = True
        pred[1, :10] = True
        pred[2, :9] = True
        return pred

    result = score(row, data, infer)
    assert [e["index"] for e in result] == [0, 2, 3]
    assert [e["missed"] for e in result] == [0, 220, 400]
    assert result[0]["fp"] == 1
    for split in ("test", "val", "reserved"):
        with pytest.raises(ValueError):
            score(dict(row, split=split), data, lambda *_: pytest.fail("访问了非训练数据"))
    with pytest.raises(ValueError):
        score(row, data * 0, infer)


def event(i, hit=0, area=400):
    return dict(
        index=i,
        z=i + 3,
        hit=hit,
        area=area,
        missed=area - hit,
        fp=0,
        group="large" if area >= 300 else "small",
    )


def test_positive_priority_and_strata_preserved():
    row = scan([0] * 10 + [6] * 6 + [400] * 15 + [0] * 9)
    original = [np.array([0, 12, 16, 19]), np.array([4, 14, 20, 21])]
    errors = [event(16), event(17, 80), event(18, 12), event(22, 190), event(11, 0, 6)]
    result, swaps = add_positives(row, original, errors, np.random.default_rng(1))
    assert [s["missed"] for s in swaps] == [388, 320]
    assert len({s["round"] for s in swaps}) == 2
    assert all(np.array_equal(a[:2], b[:2]) for a, b in zip(original, result))
    assert 16 in result[0] and 11 not in np.concatenate(result)
    assert len(np.unique(np.concatenate(result))) == 8
    assert original[0].tolist() == [0, 12, 16, 19]


def test_all_hard_or_no_eligible_slots_unchanged():
    row = scan([0, 1, 400, 400, 400, 400])
    initial = [np.array([0, 1, 2, 3])]
    result, swaps = add_positives(
        row, initial, [event(i) for i in (2, 3, 4, 5)], np.random.default_rng(5)
    )
    assert not swaps and np.array_equal(initial, result)


def test_reject_stale_labels_and_leakage():
    row = scan([0, 400, 400])
    e = event(1)
    for bad in (
        [e, e],
        [dict(e, z=9)],
        [event(1, 200)],
        [dict(e, area=2)],
        [dict(e, missed=-1)],
        [dict(e, index=-1)],
        [dict(e, group="small")],
    ):
        with pytest.raises(ValueError):
            verify_errors(row, bad)
    with pytest.raises(ValueError):
        paired_plan([row], dict(scans={"other": []}))
    with pytest.raises(ValueError):
        new_rows([dict(row, split="test", case="revisit")], [row])
    with pytest.raises(ValueError):
        new_rows([dict(row, split="test")] * 2, [])


def test_reproducible_pairs_keep_hard_negative_positions():
    row = scan([0] * 12 + [120] * 8 + [400] * 16 + [0] * 12)
    errors = [event(i) for i in (20, 21, 22, 23, 24)]
    errors.append(dict(index=1, z=4, group="other", fp=10, area=0, hit=0, missed=0))
    records = {"scans": {"A": errors}}
    ctrl, hard, summary = paired_plan([row], records)
    assert paired_plan([row], records)[2] == summary
    assert summary["candidate_hard"]["other"] == summary["control_hard"]["other"] == 1
    assert summary["candidate_hard"]["large"] >= summary["control_hard"].get("large", 0)
    for a, b in zip(ctrl, hard):
        negative = np.asarray(row["area"])[a["A"]] == 0
        assert np.array_equal(a["A"][negative], b["A"][negative])


def test_severe_denominator_excludes_empty_and_tiny():
    truth = np.zeros((4, 20, 20), bool)
    truth[1:, 0, 0] = True
    truth[2:] = True
    mask = np.zeros_like(truth)
    mask[2, :10, :] = True
    m = metrics(truth, mask)
    assert m["large_slices"] == 2 and m["severe_slices"] == 1 and m["severe_rate"] == 0.5
    assert m["missed_slices"] == 2 and m["missed_layer_rate"] == 2 / 3
    assert metrics(truth[:2], mask[:2])["severe_rate"] is None


def test_matched_selection_is_symmetric_and_guards_both_arms():
    base = dict(dice=0.88, empty_fp_rate=0.04, severe_rate=0.05)
    bad = dict(base, dice=0.90, empty_fp_rate=0.08)
    a = [dict(round=1, metrics=base), dict(round=2, metrics=bad)]
    b = [dict(round=1, metrics=base), dict(round=2, metrics=dict(base, dice=0.92))]
    assert matched_round(base, [a, b]) == matched_round(base, [b, a]) == 0
    with pytest.raises(ValueError):
        matched_round(base, [a, b[:1]])


def test_new_errors_are_separate_from_recovered_layers():
    from evaluation.context_v3 import transitions

    truth = np.ones((5, 20, 20), bool)
    truth[4, 1:] = False
    first = np.zeros_like(truth)
    first[1] = True
    first[3, :10] = True
    second = np.zeros_like(truth)
    second[0] = True
    second[3, :10] = True
    second[4] = True
    t = transitions(truth, {"v2": first, "candidate": second})
    assert t == {"v2": {"recovered": 1, "new": 1, "persistent": 1}}
