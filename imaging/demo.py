"""生成教学用几何体模。所有像素、编号和日期均为虚构，不使用患者数据。"""
from io import BytesIO
from pathlib import Path

import numpy as np
from pydicom.dataset import FileDataset, FileMetaDataset
from pydicom.uid import ExplicitVRLittleEndian, MRImageStorage, generate_uid


def phantom(index, t2):
    """椭圆和周期纹理构造不同高度的横断面，两种对比度共用一套几何形状。"""
    y, x = np.mgrid[-160:160, -160:160] / 144
    z = (index - 5) / 6
    x = x / (1 - 0.25*z*z)
    y = y / (1 - 0.30*z*z)
    r = np.hypot(x / .82, y)
    angle = np.arctan2(y, x)
    image = np.zeros_like(r)
    # 外层轮廓及带有弯曲边缘的左右区域。
    image[r < 1.03] = 190
    image[r < .994] = 790 if not t2 else 500
    image[r < .955] = 45
    image[r < .90] = 900 if t2 else 160
    groove = np.cos(angle * 28 + 2.5*np.sin(11*angle + z) + 6*r + z)
    edge = r + .083 * np.maximum(0, groove)**5 + .014*np.sin(15*angle)
    tissue = (edge < .865) & (abs(x + .009*np.cos(y*12)) > .011)
    image[tissue] = 530 if not t2 else 660
    image[tissue & (edge + .05*groove < .73)] = 720 if not t2 else 495
    # 中央低 / 高信号腔隙，供窗宽窗位练习。
    d = abs(x) - (.09 + .51*(y + .1)**2)
    cavities = (d / (.055 + .015*np.cos(y*21)))**2 + ((y-.02)/.32)**2 + z*z*2.35
    image[cavities < 1] = 1100 if t2 else 90
    rng = np.random.default_rng(400 + index)
    image *= 1 + .045*np.sin(4*x + y) + .015*np.cos(y*73 + 3*np.sin(26*x))
    image += rng.normal(0, 14, image.shape) * (image > 0)
    return np.clip(image, 0, 4095).astype("<u2")


def sample_files():
    """每次生成一个检查、两个序列。故意逆序输出，验证阅片器按空间位置排序。"""
    study_uid, frame_uid = generate_uid(), generate_uid()
    for series_no, contrast in enumerate(("T1", "T2"), 1):
        series_uid = generate_uid()
        for i in range(9, 0, -1):
            meta = FileMetaDataset()
            meta.TransferSyntaxUID = ExplicitVRLittleEndian
            meta.MediaStorageSOPClassUID = MRImageStorage
            meta.MediaStorageSOPInstanceUID = generate_uid()
            ds = FileDataset(None, {}, file_meta=meta, preamble=bytes(128))
            ds.SOPClassUID, ds.SOPInstanceUID = MRImageStorage, meta.MediaStorageSOPInstanceUID
            ds.StudyInstanceUID, ds.SeriesInstanceUID = study_uid, series_uid
            ds.FrameOfReferenceUID = frame_uid
            ds.PatientName, ds.PatientID = "SYNTHETIC^PHANTOM", "DEMO-001"
            ds.PatientSex, ds.PatientBirthDate = "", ""
            ds.StudyDescription, ds.StudyDate = "Synthetic phantom", "20250101"
            ds.SeriesNumber, ds.SeriesDescription = series_no, f"{contrast} AX"
            ds.Modality, ds.InstanceNumber = "MR", i
            ds.ImageType = ["DERIVED", "SECONDARY", "OTHER"]
            ds.ImageOrientationPatient = [1, 0, 0, 0, 1, 0]
            ds.ImagePositionPatient = [-96, -96, (i - 5)*4]
            ds.PixelSpacing, ds.SliceThickness = [.6, .6], 4
            ds.Rows = ds.Columns = 320
            ds.PhotometricInterpretation, ds.SamplesPerPixel = "MONOCHROME2", 1
            ds.BitsAllocated, ds.BitsStored, ds.HighBit = 16, 12, 11
            ds.PixelRepresentation = 0
            ds.WindowCenter, ds.WindowWidth = 550, 1100
            ds.PixelData = phantom(i, contrast == "T2").tobytes()
            output = BytesIO()
            ds.save_as(output, enforce_file_format=True)
            yield f"{contrast}_{10-i:02d}.dcm", output.getvalue()


if __name__ == "__main__":
    # 每次生成到空目录，避免覆盖既有影像或把两次生成的 UID 混在一起。
    folder = Path(__file__).resolve().parents[1] / "examples" / "synthetic-mri"
    folder.mkdir(parents=True, exist_ok=True)
    if any(folder.iterdir()):
        raise SystemExit("示例目录已有文件，请直接使用原有示例。")
    for filename, content in sample_files():
        (folder / filename).write_bytes(content)
    print(folder)
