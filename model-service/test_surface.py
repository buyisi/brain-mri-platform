"""独立验证体素映射、输入配对和 3D 失败边界。真实患者集成检查由 check_surface.py 负责。"""
import hashlib
import io
import struct

import numpy as np
import pytest
from fastapi.testclient import TestClient

import main
import preview
import surface

PATH = "/inference/surface/" + "a"*32 + "/" + "b"*32


def archive(**arrays):
    stream = io.BytesIO()
    np.savez_compressed(stream, **arrays)
    return stream.getvalue()


def test_geometry_restores_negative_offset_and_noncontiguous_z():
    z = np.array([6, 12], dtype=np.int32)
    t1ce = np.zeros(preview.GRID, dtype=np.float32)
    t1ce[z, 7, 12] = [1, 3]
    images = np.zeros((2, 4, 224, 224), dtype=np.float32)
    images[:, 1, 4, 14] = [-1, 1]
    mask = np.zeros((2, 224, 224), dtype=np.uint8)
    mask[:, 4, 14] = 1
    raw = archive(t1ce_lps_1mm=t1ce, crop_xy=np.array([-2, 3], dtype=np.int32))
    _, restored = preview.restore(raw, images, z, mask)
    assert restored[z, 7, 12].all()
    assert preview.measure(restored) == dict(side="右侧", z_range=[6, 12], size_mm=[1, 1, 7], volume_ml=.002)
    # 小至一个体素的孤立区域也保留，不把两层中间的空层填满。
    positions, _, _ = surface.mesh(restored, False)
    np.testing.assert_allclose(positions[:, 1].min(), -.0715, atol=1e-7)
    np.testing.assert_allclose(positions[:, 1].max(), -.0645, atol=1e-7)
    images[0, 1, 4, 14] = 0
    with pytest.raises(ValueError, match="模型实际输入"):
        preview.restore(raw, images, z, mask)


def test_prediction_from_same_shape_other_image_is_rejected():
    images = np.zeros((1, 4, 224, 224), dtype=np.float32)
    a = archive(images=images)
    b = archive(images=images+1)
    pred = archive(mask=np.zeros((1, 224, 224), np.uint8), z_index=[0], threshold=.5,
                   input_sha256=np.frombuffer(hashlib.sha256(a).digest(), np.uint8))
    with pytest.raises(ValueError, match="预测与检查不匹配"):
        surface.generate(b, pred, "a", "b")


def test_surface_job_failure_does_not_touch_inference(monkeypatch):
    def unavailable(*_args):
        raise RuntimeError("simulated reconstruction error")

    monkeypatch.setattr(surface, "generate", unavailable)
    client = TestClient(main.app)
    assert client.post(PATH, content=b"").status_code == 400
    response = client.post(PATH, content=struct.pack("<I", 3)+b"abc123")
    assert response.status_code == 422
    assert response.json() == {"detail": "3D 生成失败，请查看 2D 结果"}
    assert main.surface_slot.acquire(False)
    main.surface_slot.release()


def test_size_cap_includes_json_and_alignment(monkeypatch):
    monkeypatch.setattr(surface, "LIMIT", 100)
    with pytest.raises(ValueError, match="20 MB"):
        surface.glb([], {})
