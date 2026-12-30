from types import SimpleNamespace
import numpy as np
import pytest
import torch
from .context import predict_context
from .expanded import write_json
from .finetune import predict
from .probability_fusion import probabilities, blend, predict_fusion, load_fusion
from evaluation.select_fusion import partition, pick, GRID, label


class Center(torch.nn.Module):
    def forward(self, x):
        return x[:, :1]


class Adjacent(torch.nn.Module):
    def forward(self, x):
        return x[:, 8:9]


def test_probabilities_follow_layer_numbers_across_batches():
    images = np.random.default_rng(42).normal(size=(5, 4, 8, 8)).astype(np.float32)
    z = [3, 4, 5, 8, 9]
    device = torch.device("cpu")
    models = Center(), Adjacent()
    a, b = probabilities(*models, images, z, device, batch=2)
    assert np.array_equal(a >= 0.5, predict(models[0], images, device))
    assert np.array_equal(b >= 0.5, predict_context(models[1], images, z, device))
    np.testing.assert_allclose(
        b, torch.from_numpy(images[[1, 2, 2, 4, 4], 0]).sigmoid().numpy(), atol=1e-7
    )
    np.testing.assert_array_equal(
        predict_fusion(*models, images, z, device, 0.3, 1), (0.7 * a + 0.3 * b) >= 0.5
    )


def test_fuse_probabilities_prior_to_threshold():
    a = np.array([[[0.51, 0.49, 0.25, 0.99]]], np.float32)
    b = np.array([[[0.01, 0.99, 0.75, 0.01]]], np.float32)
    np.testing.assert_array_equal(blend(a, b, 0), a)
    np.testing.assert_array_equal(blend(a, b, 1), b)
    assert (blend(a, b, 0.1) >= 0.5).tolist() == [[[False, True, False, True]]]
    assert (blend(a, b, 0.5) >= 0.5).tolist() == [[[False, True, True, True]]]


@pytest.mark.parametrize("bad", [np.nan, np.inf, -0.3, 1.01])
def test_invalid_values_and_weights_rejected(bad):
    a = np.zeros((2, 4, 4), np.float32)
    with pytest.raises(ValueError):
        blend(a, a, bad)
    with pytest.raises(ValueError):
        blend(a, np.full_like(a, bad), 0.4)
    with pytest.raises(ValueError):
        blend(a, a[:1], 0.4)
    with pytest.raises(ValueError):
        blend(a.astype(bool), a, 0.4)


def test_refuse_misaligned_or_nonfinite_inputs():
    x = np.zeros((2, 4, 2, 2), np.float32)
    for z in ([3], [2, 2], [2, 1]):
        with pytest.raises(ValueError):
            probabilities(Center(), Adjacent(), x, z, torch.device("cpu"))
    x[1, 0, 0, 0] = np.nan
    with pytest.raises(ValueError):
        probabilities(Center(), Adjacent(), x, [2, 3], torch.device("cpu"))


def test_holdout_excludes_all_old_patients_and_visits():
    scans = [SimpleNamespace(name=str(i), patient=i, scheme="gli") for i in range(10)]
    scans.append(SimpleNamespace(name="revisit", patient=1, scheme="gli"))
    prior = [
        dict(case=str(i), patient=i, split=group)
        for i, group in enumerate(["train", "val", "test", "reserved"])
    ]
    rows = partition(scans, prior, count=5)
    assert rows == partition(scans[::-1], prior, count=5)
    assert [r["patient"] for r in rows if r["split"] == "val"] == [1]
    test = {r["patient"] for r in rows if r["split"] == "test"}
    assert len(test) == 5 and test.isdisjoint(range(4))


def test_selection_is_one_interior_weight_with_deterministic_ties():
    summary = {label(p): dict(dice=0.88, severe_rate=0.05, empty_fp_rate=0.01) for p in GRID}
    summary["web"] = dict(dice=0.99)
    assert pick(summary) == 10
    summary[label(80)]["severe_rate"] = 0.04
    assert pick(summary) == 80
    summary[label(40)]["dice"] = 0.89
    assert pick(summary) == 40


def test_manifest_rejects_changed_models_or_threshold(tmp_path, monkeypatch):
    import training.expanded as paths

    monkeypatch.setattr(paths, "ROOT", tmp_path)
    (tmp_path / "dummy.pt").write_bytes(b"invalid")
    manifest = tmp_path / "lock.json"
    conf = dict(
        web_weight=0.9,
        v3_weight=0.1,
        threshold=0.5,
        method="sigmoid_weighted_mean",
        models=dict(web=dict(path="dummy.pt", sha256="changed")),
    )
    write_json(manifest, conf)
    with pytest.raises(ValueError, match="权重"):
        load_fusion(manifest, torch.device("cpu"))
    write_json(manifest, dict(conf, threshold=0.9))
    with pytest.raises(ValueError, match="阈值"):
        load_fusion(manifest, torch.device("cpu"))
