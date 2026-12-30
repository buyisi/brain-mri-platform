"""构建离线检查页。展示原始 MRI 灰度和从训练包重新读出的标签。"""
import base64
import zlib
from collections import Counter
import json
from pathlib import Path

import numpy as np

from .pipeline import CHANNELS, discover, extract, read_volume


def encode(array):
    # 逐切片压缩，避免每翻一层就解码整个三维体积。
    return [base64.b64encode(zlib.compress(layer.tobytes(), level=2)).decode("ascii")
            for layer in array]


def grayscale(volume):
    """仅用于显示，按非零像素的百分位拉伸，不修改训练文件中的浮点值。"""
    values = volume[volume != 0]
    low, high = np.percentile(values, [1, 99])
    if low == high:
        low, high = values.min(), values.max()
    display = np.clip((volume.astype(np.float64) - low) * 240 / (high - low) + 10, 1, 255)
    display[volume == 0] = 0
    return display.astype(np.uint8)


def page_name(i):
    return "index.html" if i == 0 else f"case-{i+1:03d}.html"


def build_review(source: Path, out: Path):
    index = json.loads((out / "manifest.json").read_text(encoding="utf8"))
    cases = {case.name: case for case in discover(source)}
    records = index["cases"]
    folder = out / "qc"
    folder.mkdir(exist_ok=True)
    options = [dict(name=r["case"], split=r["split"], page=page_name(i)) for i,r in enumerate(records)]
    summary = dict(
        people=dict(Counter(split for _, split in {(r["patient"],r["split"]) for r in records})),
        slices=sum(r["slices"] for r in records),
        positive=sum(r["positive"] for r in records),
        skipped=sum(r["source_slices"]-r["slices"] for r in records),
    )
    template = Path(__file__).with_name("review.html").read_text(encoding="utf8")
    for i, record in enumerate(records):
        with np.load(out / record["file"], allow_pickle=False) as arrays:
            labels, z = arrays["labels"], arrays["z_index"]
            if not np.array_equal(arrays["mask"], labels > 0):
                raise ValueError("二值掩码与原始标签不一致。")
        case = cases[record["case"]]
        payload = dict(demo=index["synthetic"], summary=summary, options=options, current=i,
                       size=record["size"], z=z.tolist(), labels=encode(labels), images=[],
                       counts=np.count_nonzero(labels, axis=(1,2)).tolist(),
                       codes=[1,2,3 if record["scheme"]=="gli" else 4])
        for key in CHANNELS:
            _, _, full = read_volume(case.files[key])
            raw = extract(full, z, record["top"], record["left"], record["size"])
            payload["images"].append(encode(grayscale(raw)))
        # 文件名可能含 HTML 字符，禁止它们结束 JSON 节点。
        blob = json.dumps(payload, ensure_ascii=False, separators=(",",":")).replace("<", r"\u003c")
        (folder / page_name(i)).write_text(template.replace("__DATA__", blob), encoding="utf8")
        print(f"[QC {i+1}/{len(records)}] {page_name(i)}", flush=True)
    return folder / "index.html"
