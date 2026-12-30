"""合成数据回归测试，不需要下载任何 BraTS 文件。"""
from pathlib import Path
import zipfile

import numpy as np
import pytest
import SimpleITK as sitk

from .demo import generate
from .pipeline import (Case, CHANNELS, convert, crop_box, discover, extract,
                       match_cases, prepare, split_cases, weights)
from .source import open_source
from .verify import validate


def test_nested_gli_and_visit_grouping():
    paths = []
    for n in range(6):
        for visit in (0, 1):
            key = f"BraTS-GLI-{n:05d}-{visit:03d}"
            for name, old in [("t1n","t1"), ("t1c","t1ce"), ("t2w","t2"), ("t2f","flair"), ("seg","seg")]:
                path = Path(key) / f"{key}-{name}.nii"
                if visit == 0 and name != "seg":
                    path = path / f"001_brain_{old}.nii"
                paths.append(path)
    cases = match_cases(paths)
    run = split_cases(cases, 42)
    assert run == split_cases(list(reversed(cases)), 42)
    assert len(run) == 12
    assert len({(c.patient,s) for c,s in run}) == 6
    assert len({s for c,s in run}) == 3
    with pytest.raises(ValueError, match="模态不一致"):
        match_cases([paths[0].with_name("001_brain_t2.nii")] + paths[1:])


def test_classic_gzip_and_missing():
    paths = [Path(f"BraTS2021_00001_{name}.nii.gz") for name in (*CHANNELS,"seg")]
    assert match_cases(paths)[0].scheme == "classic"
    with pytest.raises(ValueError,match="缺少"):
        match_cases(paths[:-1])
    with pytest.raises(ValueError,match="重复"):
        match_cases(paths + [paths[-1]])


def test_crop_near_corner_and_empty_slice():
    data = np.zeros((4,30,30),dtype=np.uint8)
    data[[0,3],0:4,1:6] = 1
    z, top, left = crop_box(data>0,16)
    result = extract(data,z,top,left,16)
    assert result.sum()==data.sum()
    assert result.shape==(2,16,16)
    assert z.tolist()==[0,3] and top<0 and left<0
    with pytest.raises(ValueError):
        crop_box(np.ones_like(data),16)


def test_training_only_weights():
    rows = [{"split":"train", "foreground":x} for x in [0,0,0,5]]
    rows.append({"split":"val", "foreground":400})
    weights(rows)
    assert sum(r["weight"] for r in rows[:3]) == rows[3]["weight"]
    assert rows[4]["weight"]==""


def write_array(path, volume, origin=(0.,0.,0.)):
    img = sitk.GetImageFromArray(volume)
    img.SetOrigin(origin)
    sitk.WriteImage(img,str(path))


@pytest.fixture
def toy(tmp_path):
    raw = np.zeros((5,20,20), dtype=np.int16)
    raw[1:4,3:15,3:15] = np.arange(1,145).reshape(12,12)
    labels = np.zeros_like(raw)
    labels[2,6:8,9:11]=4
    files={}
    for tag in (*CHANNELS,"seg"):
        files[tag]=tmp_path/f"toy_{tag}.nii.gz"
        write_array(files[tag],labels if tag=="seg" else raw)
    return Case("toy","toy","classic",files), raw, labels


def test_nonzero_normalization_and_whole_tumor(toy):
    case,raw,labels=toy
    data,stats=convert(case,16)
    assert data["images"].shape==(3,4,16,16)
    assert data["mask"].sum()==4 and data["labels"].max()==4
    assert stats["positive"]==1 and stats["source_slices"]==5
    x = data["images"][:,0]
    nz = extract(raw,data["z_index"],stats["top"],stats["left"],16)!=0
    assert np.all(x[~nz]==0)
    assert abs(x[nz].mean())<1e-5 and abs(x[nz].std()-1)<1e-5


def test_geometry_mismatch(toy):
    case,raw,_=toy
    write_array(case.files["t2"],raw,(2.,0.,0.))
    with pytest.raises(ValueError,match="空间网格"):
        convert(case,16)


@pytest.mark.parametrize("z,label,reason", [(0,1,"丢失"),(2,3,"允许值")])
def test_outside_mask_or_wrong_class(toy,z,label,reason):
    case,_,labels=toy
    labels[z,8,8]=label
    write_array(case.files["seg"],labels)
    with pytest.raises(ValueError,match=reason):
        convert(case,16)


def test_zip_has_same_patient_split_and_arrays(tmp_path):
    src, dest = tmp_path/"src",tmp_path/"data.zip"
    generate(src,count=4)
    with zipfile.ZipFile(dest,"w") as z:
        for p in src.rglob("*.nii.gz"):
            z.write(p,p.relative_to(src))
    with open_source(dest,42,3,tmp_path) as extracted:
        assert len(discover(extracted))==3
        assert [(c.name,s) for c,s in split_cases(discover(extracted),42,3)] == [
            (c.name,s) for c,s in split_cases(discover(src),42,3)]
        out=tmp_path/"out"
        prepare(extracted,out,size=128,synthetic=True)
        summary=validate(extracted,out)
        assert summary["verified"] and summary["patients"]==3
        assert summary["slices"]==51
        assert summary["pixel_weights"]["foreground"]>1
        with pytest.raises(FileExistsError):
            prepare(extracted,out,size=128,synthetic=True)
    assert not extracted.exists()
