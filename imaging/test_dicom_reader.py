"""基于合成数据测试解析逻辑，不读取外部影像。"""
from io import BytesIO
import json
import struct

import numpy as np
import pydicom
import pytest

from demo import sample_files
from dicom_reader import InputError, packet, parse


@pytest.fixture(scope="module")
def sample():
    return [content for _, content in sample_files()]


def change(content, **fields):
    ds = pydicom.dcmread(BytesIO(content))
    for key, value in fields.items():
        if value is None:
            del ds[key]
        else:
            setattr(ds, key, value)
    out = BytesIO()
    ds.save_as(out, enforce_file_format=True)
    return out.getvalue()


def test_stack_and_packet(sample):
    index, raw = parse(sample)
    header = packet(index)
    assert len(header) % 2 == 0
    assert struct.unpack("<I", header[:4])[0] == len(header) - 4
    assert json.loads(header[4:]) == index
    assert [s["name"] for s in index["series"]] == ["T1 AX", "T2 AX"]
    assert len(raw) == 18
    for s in index["series"]:
        assert [f["instance"] for f in s["slices"]] == list(range(1, 10))
    original = pydicom.dcmread(BytesIO(sample[8])).pixel_array
    assert np.array_equal(original, np.frombuffer(raw[0], "<u2").reshape(320, 320))
    assert b"SYNTHETIC^PHANTOM" not in header


def test_sagittal_position_overrides_instance(sample):
    # 该序列沿 x 轴走行，两层 z 相同，按 InstanceNumber 或 z 排序都会出错。
    pair = [change(sample[i], ImageOrientationPatient=[0,1,0,0,0,1],
                   ImagePositionPatient=[i,0,0]) for i in range(2)]
    series = parse(pair)[0]["series"][0]
    assert [f["instance"] for f in series["slices"]] == [9, 8]
    assert series["order"] == "geometry"


def test_missing_geometry(sample):
    pair = [change(b, ImagePositionPatient=None) for b in sample[:2]]
    series = parse(pair)[0]["series"][0]
    assert series["order"] == "instance"
    assert [f["instance"] for f in series["slices"]] == [8, 9]
    with pytest.raises(InputError):
        parse([pair[0], change(pair[1], InstanceNumber=None)])


def test_signed_values_and_window(sample):
    a = np.array([-100, -10, 20, 200], dtype="<i2")
    value = change(sample[0], Rows=2, Columns=2, PixelRepresentation=1, BitsStored=16, HighBit=15,
                   RescaleSlope=2, RescaleIntercept=-100, PixelData=a.tobytes(),
                   WindowWidth=[350,500], WindowCenter=[30,50], PixelSpacing=None,
                   PhotometricInterpretation="MONOCHROME1")
    index, blocks = parse([value])
    frame = index["series"][0]["slices"][0]
    assert blocks[0] == a.tobytes()
    assert frame["signed"] and frame["invert"] and frame["spacing"] is None
    assert (frame["low"], frame["high"]) == (-300, 300)
    assert (frame["width"], frame["center"]) == (350, 30)


@pytest.mark.parametrize("fields", [
    {"NumberOfFrames": 2}, {"PatientID": "ANOTHER"}, {"StudyInstanceUID": "1.2.3.4"},
    {"PixelData": b"bad"}, {"PhotometricInterpretation": "RGB"},
    {"ImagePositionPatient": [-96, -96, 16]}, {"SeriesInstanceUID": None},
])
def test_reject_invalid_or_mixed(sample, fields):
    with pytest.raises(InputError):
        parse([sample[0], change(sample[1], **fields)])


def test_reject_repeated_and_invalid(sample):
    for values in [[], [b"not DICOM"], [sample[0], sample[0]]]:
        with pytest.raises(InputError):
            parse(values)
