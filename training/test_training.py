"""使用临时构造的小数组验证训练逻辑，不需要原始 BraTS 或显卡。"""

import csv
import json

import numpy as np
import pytest
import torch

from .dataset import CHANNELS, augment, load_split, read_manifest
from .metrics import Meter, SegLoss
from .model import UNet2D
from .report import build_report
from .train import train


def fixture_data(root):
    """模拟第 3 步文件格式。测试集条目故意没有对应的文件。"""
    rows = []
    counts = {}
    for i, split in enumerate(["train", "val", "test"]):
        file = f"{split}/fixture.npz"
        x = np.random.default_rng(i).normal(size=(3, 4, 32, 32)).astype("float32")
        mask = np.zeros((3, 32, 32), dtype="uint8")
        mask[1, 10:20, 10:20] = 1
        if split != "test":
            (root / split).mkdir()
            np.savez(root / file, images=x, mask=mask, z_index=np.arange(3))
        rows.append(dict(patient=str(i), file=file, split=split, slices=3, size=32, foreground=100))
        counts[split] = dict(patients=1, cases=1, slices=3, foreground=100)
    meta = dict(synthetic=False, seed=42, channels=CHANNELS, cases=rows,
                task="whole tumor (label > 0)")
    summary = dict(synthetic=False, seed=42, verified=True, splits=counts)
    (root / "manifest.json").write_text(json.dumps(meta), encoding="utf-8")
    (root / "summary.json").write_text(json.dumps(summary), encoding="utf-8")
    return meta


def test_unet_gradient():
    torch.set_num_threads(2)
    model = UNet2D(base=4)
    out = model(torch.randn(2, 4, 32, 48))
    assert out.shape == (2, 1, 32, 48)
    criterion = SegLoss(2)
    loss = criterion(out, torch.zeros_like(out))
    loss.backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters())
    with pytest.raises(ValueError):
        model(torch.zeros(1, 4, 31, 32))


def test_metrics_are_pooled_over_all_pixels():
    meter = Meter("cpu")
    # 一张切片有 1 个真阳性、1 个假阳性、1 个假阴性，其余两张全空。
    meter.update(torch.tensor([0., 1., -1.]).reshape(1, 1, 1, 3),
                 torch.tensor([1, 0, 1]).reshape(1, 1, 1, 3), torch.tensor(1.))
    meter.update(-torch.ones(2, 1, 1, 3), torch.zeros(2, 1, 1, 3), torch.tensor(4.))
    assert meter.scores() == {"loss": 3.0, "dice": 0.5, "iou": 1/3}


def test_augmentation_preserves_alignment():
    torch.manual_seed(123)
    mask = torch.zeros(16, 1, 8, 8)
    mask[:, :, 2, 1] = 1
    x, y = augment(mask.repeat(1, 4, 1, 1), mask)
    assert (x.bool() == y.bool()).all()
    assert 0 < y[:, :, 2, 1].sum() < 16
    assert 0.9 <= x[x > 0].min() and x.max() <= 1.1


@pytest.mark.parametrize("reason", ["leak", "channels", "synthetic", "bad_path"])
def test_reject_bad_manifest(tmp_path, reason):
    meta = fixture_data(tmp_path)
    if reason == "leak":
        meta["cases"][2]["patient"] = meta["cases"][0]["patient"]
    elif reason == "channels":
        meta["channels"] = CHANNELS[::-1]
    elif reason == "synthetic":
        meta["synthetic"] = True
    else:
        meta["cases"][0]["file"] = "test/fixture.npz"
    (tmp_path / "manifest.json").write_text(json.dumps(meta), encoding="utf-8")
    with pytest.raises(ValueError):
        read_manifest(tmp_path)


def test_reject_nonbinary_mask(tmp_path):
    meta = fixture_data(tmp_path)
    row = meta["cases"][0]
    y = np.zeros((3, 32, 32), dtype=np.uint8)
    y[0, 0, 0] = 2
    np.savez(tmp_path / row["file"], mask=y, images=np.zeros((3, 4, 32, 32), dtype=np.float32))
    with pytest.raises(ValueError):
        load_split(tmp_path, [row])


def test_train_and_reload_without_test_files(tmp_path):
    fixture_data(tmp_path)
    out = tmp_path / "run"
    train(tmp_path, out, epochs=2, batch_size=2, base=2, device="cpu")
    ckpt = torch.load(out / "best.pt", map_location="cpu", weights_only=True)
    with (out / "history.csv").open(encoding="utf-8") as f:
        history = list(csv.DictReader(f))
    assert len(history) == 2
    assert ckpt["val"]["dice"] == max(float(row["val_dice"]) for row in history)
    assert ckpt["config"]["pos_weight"] == pytest.approx(((3*32**2 - 100)/100)**0.5)
    build_report(tmp_path, out, "cpu")
    check = json.loads((out / "verification.json").read_text(encoding="utf-8"))
    assert check["val"] == pytest.approx(ckpt["val"])
    assert "__PAYLOAD__" not in (out / "index.html").read_text(encoding="utf-8")
    with pytest.raises(FileExistsError):
        train(tmp_path, out)
    with (tmp_path / "manifest.json").open("a", encoding="utf-8") as f:
        f.write("\n")
    with pytest.raises(ValueError, match="清单"):
        build_report(tmp_path, out, "cpu")
