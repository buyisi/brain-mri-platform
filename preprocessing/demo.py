"""构造四通道 NIfTI 体模和对应的几何标签，供流程测试。"""
from pathlib import Path

import numpy as np
import SimpleITK as sitk


def generate(root: Path, count=10):
    """体模无临床含义。刻意保留背景、无前景标签的脑区切片以及全空切片。"""
    root.mkdir(parents=True, exist_ok=False)
    for i in range(count):
        name = f"SYN-{i+1:03}"
        folder = root / name
        folder.mkdir()
        rng = np.random.default_rng(3100 + i)
        z, y, x = np.ogrid[-10:11, -80:80, -80:80]
        x = x - rng.integers(-9, 10)
        y = y - rng.integers(-8, 9)
        radial = np.sqrt((x / 48)**2 + (y / 57)**2 + (z / 8)**2)
        brain = radial <= 1
        wave = np.sin(24*np.arctan2(y, x) + 3*np.sin(x/8) + z/2)
        white = (radial + wave * .06 < .82) & (np.abs(x) > 1)
        fluid = ((np.abs(x)-6)**2/12 + (y+1)**2/130 + z**2/17) < 1
        # 编号 1、2、3 只是几何分区。右侧与左侧交替，方便发现图像翻转错位。
        side = (-1)**i
        lesion = ((x-side*22)/rng.uniform(8,14))**2 + ((y-(i-5)*2)/13)**2 + ((z-(i%3-1))/3.5)**2
        seg = np.zeros(brain.shape, dtype=np.uint8)
        seg[(lesion <= 1) & brain] = 2
        seg[(lesion <= .42) & brain] = 3
        seg[(lesion <= .15) & brain] = 1

        sources = {"seg":seg}
        # 四组不同对比度，共用同一空间网格。
        for key, levels in {
            "t1n": (500, 730, 105, 345, 475, 440),
            "t1c": (515, 705, 100, 310, 475, 1020),
            "t2w": (625, 450, 970, 850, 920, 770),
            "t2f": (610, 460, 100, 560, 970, 820),
        }.items():
            mri = np.where(white, levels[1], levels[0]).astype(float)
            mri[fluid] = levels[2]
            for label in (1, 2, 3):
                mri[seg == label] = levels[label+2]
            mri *= (1 + .05 * wave + .04*np.sin(y/12))
            mri += rng.normal(0, 15, size=brain.shape)
            sources[key] = np.where(brain, mri, 0).astype(np.int16)

        for key, volume in sources.items():
            image = sitk.GetImageFromArray(volume)
            image.SetSpacing((1., 1., 2.))
            image.SetOrigin((-80., -80., -20.))
            sitk.WriteImage(image, str(folder / f"{name}-{key}.nii.gz"))
