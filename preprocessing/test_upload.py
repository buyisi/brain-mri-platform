"""仅用小型体模验证在线导入不会把标签作为输入或把无标签当作阴性。"""
import numpy as np
import pytest
import SimpleITK as sitk
from .upload import prepare_upload, validate_volume


def write(folder, tag, data, ext=".nii"):
    path = folder / ("BraTS-GLI-00001-000-"+tag+ext)
    sitk.WriteImage(sitk.GetImageFromArray(data), str(path))
    return path


def test_brats_with_and_without_reference(tmp_path):
    base = np.arange(3*12*16, dtype=np.int16).reshape(3,12,16)
    for i, key in enumerate(("t1n", "t1c", "t2w", "t2f")):
        write(tmp_path, key, base+i, ".nii.gz" if i % 2 else ".nii")
    with np.load(prepare_upload(tmp_path)) as a:
        assert set(a.files) == {"images","z_index"}
        before = a["images"]
        assert before.shape == (3,4,224,224)
    write(tmp_path, "seg", (base>15).astype(np.uint8)*3)
    with np.load(prepare_upload(tmp_path)) as b:
        np.testing.assert_array_equal(b["images"], before)
        assert b["mask"].sum() == np.count_nonzero(base>15)
        assert b["seg_source"] == 1
    write(tmp_path, "seg", (base>15).astype(np.uint8)*9)
    with np.load(prepare_upload(tmp_path)) as c:
        np.testing.assert_array_equal(c["images"], before)
        assert c["invalid_seg"] == 1 and "mask" not in c


def test_reject_truncated_nifti(tmp_path):
    p = write(tmp_path, "t1n", np.ones((3,8,8),dtype=np.int16))
    p.write_bytes(p.read_bytes()[:-1])
    with pytest.raises(ValueError,match="截断"):
        validate_volume(p)


def test_missing_modality(tmp_path):
    write(tmp_path, "t2f", np.ones((3,8,8),dtype=np.int16))
    with pytest.raises(ValueError,match="缺少"):
        prepare_upload(tmp_path)
