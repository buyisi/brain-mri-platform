"""回放必须与同一次模型预测一致，不能把上传文件里的参考标注当成结果。"""

from io import BytesIO
import json

import numpy as np
import pytest

from mri_arrays import grayscale
from preview import write_preview


def inputs(tmp_path):
    image, prediction = tmp_path/"scan.npz", tmp_path/"prediction.npz"
    x = np.zeros((2,4,224,224), dtype=np.float32)
    x[0,:,4,4:8] = [1,2,3,4]
    mask = np.zeros((2,224,224), dtype=np.uint8)
    mask[1,11,23:25] = 1
    np.savez_compressed(image, images=x, z_index=[7,12], mask=1-mask)
    np.savez_compressed(prediction, mask=mask, z_index=[7,12], threshold=.5)
    return image, prediction, x, mask


def test_saved_prediction_is_distinct_from_labels(tmp_path):
    image, prediction, x, mask = inputs(tmp_path)
    out = BytesIO()
    write_preview(image, prediction, out)
    blob = out.getvalue()
    end = 4 + int.from_bytes(blob[:4], "little")
    assert json.loads(blob[4:end]) == {"size":224, "z":[7,12], "threshold":.5, "counts":[0,2]}
    assert blob[end:end+x.size] == grayscale(x).tobytes()
    assert blob[end+x.size:] == np.packbits(mask).tobytes()


@pytest.mark.parametrize("problem", ["index","value","threshold","shape"])
def test_mismatched_prediction_does_not_write_output(tmp_path, problem):
    image, prediction, _, mask = inputs(tmp_path)
    if problem == "value":
        mask[0,0,0] = 2
    if problem == "shape":
        mask = mask[:, :-1]
    np.savez(prediction, mask=mask, z_index=[7,13] if problem == "index" else [7,12],
             threshold=.9 if problem == "threshold" else .5)
    out = BytesIO()
    with pytest.raises(ValueError):
        write_preview(image, prediction, out)
    assert not out.getvalue()


def test_single_npy_has_implicit_z_zero(tmp_path):
    image, prediction = tmp_path/"scan.npy", tmp_path/"mask.npz"
    np.save(image, np.zeros((4,224,224),dtype=np.float32))
    np.savez(prediction, mask=np.zeros((1,224,224),dtype=np.uint8), z_index=[0], threshold=.5)
    out = BytesIO()
    write_preview(image, prediction, out)
    blob = out.getvalue()
    end = 4 + int.from_bytes(blob[:4],"little")
    assert json.loads(blob[4:end])["z"] == [0]
    assert not any(blob[end:])


@pytest.mark.parametrize("valid", [False, True])
def test_dual_replay_recomputes_from_same_seg(tmp_path, valid):
    import hashlib

    image, prediction, x, primary = inputs(tmp_path)
    other = np.zeros_like(primary)
    other[0, 0, :3] = 1
    other[1, 11, 23] = 1
    truth = other.copy()
    truth[0, 0, 0] = 0
    truth[1, 11, 24] = 1
    np.savez_compressed(image, images=x, mask=truth, z_index=[7, 12], seg_source=1,
                        **({} if valid else {"invalid_seg": 1}))
    digest = np.frombuffer(hashlib.sha256(image.read_bytes()).digest(), np.uint8)
    np.savez_compressed(prediction, mask=primary, mask2d=other, scores2d=[0., 0.],
                        z_index=[7, 12], threshold=.5, input_sha256=digest)
    out = BytesIO()
    write_preview(image, prediction, out)
    blob = out.getvalue()
    end = 4 + int.from_bytes(blob[:4], "little")
    meta = json.loads(blob[4:end])
    comp = meta["comparison"]
    assert meta["counts"] == [0, 2] and comp["counts"] == [3, 1] and comp["common"] == [0, 1]
    assert "measurements" not in comp
    layers = [primary, other]
    if valid:
        assert comp["reference_state"] == "scored" and comp["reference_source"] == "seg"
        assert comp["dice"] == comp["precision"] == comp["recall"] == .75
        assert comp["iou"] == .6
        layers.append(truth)
    else:
        assert comp["reference_state"] == "invalid"
        assert all(k not in comp for k in ("dice", "precision", "recall", "iou", "seg_counts"))
    assert blob[end+x.size:] == b"".join(np.packbits(layer).tobytes() for layer in layers)
