"""在 dev.py --check-inference 中运行，实际经过 Vite、Java 和 FastAPI。"""

from base64 import b64decode
from io import BytesIO
import json
from pathlib import Path
import time
from urllib.request import build_opener, ProxyHandler, Request

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
BASE = "http://127.0.0.1:5173/api/inference"
HTTP = build_opener(ProxyHandler({}))


def request(path, data=None, binary=False):
    headers = {"Content-Type": "application/octet-stream"} if data is not None else {}
    with HTTP.open(Request(BASE + path, data=data, headers=headers), timeout=50) as reply:
        assert reply.status == (202 if data is not None else 200)
        assert reply.headers["Cache-Control"] == "no-store"
        return reply.read() if binary else json.load(reply)


def wait(job):
    path = "/jobs/" + job["id"]
    deadline = time.monotonic() + 180
    while time.monotonic() < deadline:
        meta = request(path)
        if meta["state"] == "failed":
            raise RuntimeError(meta["message"])
        if meta["state"] == "succeeded":
            assert meta["completed"] == meta["total"]
            return path, meta
        time.sleep(0.3)
    raise RuntimeError("模型未按时返回结果")


def main():
    info = request("/info")
    print("Model:", info, flush=True)
    demo = sorted((ROOT / "outputs/step3/test").glob("case-*.npz"))[0]
    path, meta = wait(request("/demo", b""))
    with np.load(BytesIO(request(path + "/mask", binary=True)), allow_pickle=False) as result:
        mask, z = result["mask"], result["z_index"]
        assert result["threshold"] == info["threshold"] == .5
    assert mask.shape == (meta["total"], info["size"], info["size"])
    assert mask.sum() == meta["foreground"] and mask.max() <= 1
    reference = ROOT / "outputs/step5/test-001.npz"
    if reference.exists():
        with np.load(reference, allow_pickle=False) as prev:
            assert np.array_equal(mask, prev["baseline"]), "与第 5 步掩码不符，检查权重和运行精度"
            assert np.array_equal(z, prev["z_index"])
        print("[OK] Step 5 reference, all voxels match", flush=True)
    for i in range(len(z)):
        layer = request(f"{path}/slices/{i}")
        assert layer["id"] == meta["id"] and layer["index"] == i and layer["z"] == z[i]
        assert len(layer["gray"]) == 4 and all(len(b64decode(s)) == mask[i].size for s in layer["gray"])
        decoded = np.unpackbits(np.frombuffer(b64decode(layer["mask"]), dtype=np.uint8))
        assert np.array_equal(decoded, mask[i].ravel()) and layer["foreground"] == mask[i].sum()
    print("[OK] 4-channel previews and overlay alignment:", len(z), "slices", flush=True)
    # 再上传一个不带任何标签的四通道切片，验证用户文件入口。
    i = meta["peak"]
    buf = BytesIO()
    with np.load(demo, allow_pickle=False) as source:
        np.savez_compressed(buf, images=source["images"][i], z_index=z[i:i+1])
    single, state = wait(request("/jobs", buf.getvalue()))
    assert state["total"] == 1
    with np.load(BytesIO(request(single + "/mask", binary=True)), allow_pickle=False) as result:
        assert result["z_index"].tolist() == [int(z[i])]
        delta = np.count_nonzero(mask[i] != result["mask"][0])
        print("[OK] Single slice Z =", z[i], "changed pixels vs batched inference =", delta, flush=True)
        # 混合精度在不同批量下的舍入可能使少数阈值附近像素发生变化。
        assert delta <= max(1, mask[i].size // 1000)


if __name__ == "__main__":
    main()
