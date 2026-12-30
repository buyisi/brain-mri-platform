"""真实 GLI → FastAPI → 病例库 → 2D / GLB。临时数据库退出即清理。"""
import hashlib
import io
import json
import os
from pathlib import Path
import struct
import subprocess
import sys
import tempfile
import time
from urllib.error import HTTPError
from urllib.request import Request
from uuid import uuid4

import numpy as np
from preprocessing.pipeline import read_volume

for key, port in (("WEB", 25173), ("BACK", 20880), ("MYSQL", 23307), ("MODEL", 28000)):
    os.environ.setdefault(f"MRI_{key}_PORT", str(port))
os.environ["MRI_MODEL_URL"] = "http://127.0.0.1:" + os.environ["MRI_MODEL_PORT"]
import case_server
import dev


def get(path, body=None, ctype=None, status=200):
    req = Request(dev.HOME+"api/"+path, data=body, headers={"Content-Type":ctype} if ctype else {})
    with dev.HTTP.open(req, timeout=150) as r:
        data = r.read()
        assert r.status == status, r.status
        if path.endswith("/surface"):
            assert r.headers.get_content_type() == "model/gltf-binary"
        return json.loads(data) if r.headers.get_content_type() == "application/json" else data


def submit(paths):
    boundary = uuid4().hex
    body = io.BytesIO()
    for f in paths:
        body.write((f'--{boundary}\r\nContent-Disposition: form-data; name="files"; filename="{f.name}"'
                    '\r\nContent-Type: application/octet-stream\r\n\r\n').encode())
        body.write(f.read_bytes())
        body.write(b'\r\n')
    body.write(('--'+boundary+'--\r\n').encode())
    return get('cases/ai', body.getvalue(), 'multipart/form-data; boundary='+boundary, 202)


def expect_error(path, status):
    try:
        get(path)
        raise AssertionError(path)
    except HTTPError as exc:
        assert exc.code == status, exc.code


def check(with_seg):
    case = next((dev.ROOT/'archive').glob('*/BraTS-GLI-01666-000'))
    paths = sorted(f for f in case.glob('*.nii') if '-seg.' not in f.name)
    assert len(paths) == 4
    info = get('inference/info')
    assert info['threshold'] == .50
    print('[OK]', case.name, info['model'], info['epoch'], info['device'], flush=True)
    if with_seg:
        paths.append(case/(case.name+"-seg.nii"))
    else:
        assert get("cases") == []
        try:
            submit(paths[:3])
            raise AssertionError("incomplete study accepted")
        except HTTPError as exc:
            assert exc.code == 400 and not get("cases")
    ticket = submit(paths)
    cid, sid = ticket['case_id'], ticket['scan_id']
    assert get("cases")[0]["latest_scan"] == sid
    for _ in range(600):
        item = get("cases/"+cid)
        assert item["state"] != "FAILED", item["scans"][0]["message"]
        if item["state"] == "COMPLETED":
            break
        time.sleep(.3)
    report = get("reports/"+sid)
    assert report["case_id"] == cid and report["threshold"] == .50
    path = "cases/"+cid+"/scans/"+sid+"/"
    image = get(path+"image")
    mask = get(path+"mask")
    with np.load(io.BytesIO(image)) as src, np.load(io.BytesIO(mask)) as pred:
        assert ("mask" in src.files) == with_seg
        original = read_volume(next(case.glob('*-t1c.nii')))[2]
        assert np.array_equal(src["t1ce_lps_1mm"], original)
        assert pred["input_sha256"].tobytes() == hashlib.sha256(image).digest()
        z, binary = src["z_index"], pred["mask"]
        assert np.array_equal(pred["z_index"], z)
        left, top = src["crop_xy"]
    if with_seg:
        # 单独从原始 NIfTI 校验，含空层，避免用同一段评分逻辑自证。
        truth = read_volume(paths[-1])[2] > 0
        restored = np.zeros(truth.shape, dtype=bool)
        restored[z, top:top+224, left:left+224] = binary
        tp, actual, predicted = [int(a.sum()) for a in (truth & restored, truth, restored)]
        assert report["reference_state"] == "scored" and report["reference_source"] == "seg"
        assert report["reference_voxels"] == actual and report["overlap_voxels"] == tp
        assert np.isclose(report["dice"], 2*tp/(actual+predicted))
        assert np.isclose(report["iou"], tp/(actual+predicted-tp))
        assert np.isclose(report["precision"], tp/predicted)
        assert np.isclose(report["recall"], tp/actual)
        print("[OK] seg", {k:report[k] for k in ("reference_voxels","overlap_voxels","dice","iou","precision","recall")})
    else:
        assert report["reference_state"] == "absent"
        assert all(report.get(key) is None for key in ("dice","iou","precision","recall","reference_voxels"))
    preview = get(path+"preview")
    n, = struct.unpack_from("<I", preview)
    header = json.loads(preview[4:4+n])
    assert header["counts"] == binary.sum(axis=(1, 2)).tolist()
    assert preview[4+n+binary.size*4:] == np.packbits(binary).tobytes()
    assert header["measurements"]["volume_ml"] == report["foreground"]/1000
    print("[OK] 2D", binary.shape, "offset", left, top, header["measurements"], flush=True)
    model = get(path+"surface")
    assert 0 < len(model) <= 20_000_000
    magic, version, size, length, typ = struct.unpack_from("<4sIII4s", model)
    assert (magic, version, size, typ) == (b"glTF", 2, len(model), b"JSON")
    doc = json.loads(model[20:20+length])
    meta = doc["scenes"][0]["extras"]
    assert (meta["case_id"], meta["scan_id"]) == (cid, sid)
    assert meta["pair"] == header["pair"] == hashlib.sha256(mask).hexdigest()
    assert meta["grid_xyz"] == [240, 240, 155] and meta["z_index"] == z.tolist()
    assert [a["name"] for a in doc["nodes"]] == ["Brain", "Tumor"]
    assert [a["alphaMode"] for a in doc["materials"]] == ["BLEND", "OPAQUE"]
    a = doc["accessors"][doc["meshes"][1]["primitives"][0]["attributes"]["POSITION"]]
    k, y, x = np.nonzero(binary)
    centers = np.column_stack([x+left-119.5, z[k]-77, 119.5-y-top])
    assert np.allclose(np.array(a["min"])*1000, centers.min(0)-.5, atol=1)
    assert np.allclose(np.array(a["max"])*1000, centers.max(0)+.5, atol=1)
    assert model == get(path+"surface")
    expect_error("cases/"+uuid4().hex+"/scans/"+sid+"/surface", 404)
    print("[OK] GLB", size, "bytes, triangles", [doc["accessors"][m["primitives"][0]["indices"]]["count"]//3
                                                  for m in doc["meshes"]], flush=True)
    print(dev.HOME+"#report/"+cid+"/"+sid, flush=True)
    return path, report, preview, model


def main():
    with tempfile.TemporaryDirectory(prefix="surface-", dir=dev.ROOT/".local") as folder:
        java = dev.prepare_java(False)
        with case_server.services(java, Path(folder), True):
            plain = check(False)
            scored = check(True)
            # 校验标注只影响评分。比较原始灰度和预测位流、三维网格的 BIN 区。
            def pixels(blob):
                return blob[4+struct.unpack_from("<I",blob)[0]:]
            def geometry(blob):
                return blob[28+struct.unpack_from("<I",blob,12)[0]:]
            assert pixels(plain[2]) == pixels(scored[2])
            assert geometry(plain[3]) == geometry(scored[3])
            print("[OK] identical prediction and GLB geometry with / without seg")
        for path, report, preview, model in (plain,scored):
            tmp = tempfile.mkdtemp(dir=folder)
            p = Path(tmp)
            (p/"sample.glb").write_bytes(model)
            (p/"preview.bin").write_bytes(preview)
            (p/"report.json").write_text(json.dumps(report))
            export = ["--export"] if "--export" in sys.argv else []
            subprocess.run(["node", "platform/surface-check.mjs", tmp, *export], cwd=dev.FRONTEND, check=True)
        with case_server.services(java, Path(folder), True, True):
            assert get("reports/"+plain[1]["scan_id"]) == plain[1]
            assert get(path+"surface") == model
            assert get(path+"preview") == preview
            assert get("reports/"+report["scan_id"]) == report
            print("[OK] model offline after restart, report and 3D cache unchanged")
            # 只移走本次一次性测试库里的缓存，制造一次真正的 3D 生成请求失败。
            cached, = Path(folder).rglob(report["scan_id"]+"-*.glb")
            cached.rename(cached.with_suffix(".held"))
            expect_error(path+"surface", 502)
            assert get(path+"preview") == preview
            assert get("reports/"+report["scan_id"]) == report
            print("[OK] 3D failure leaves 2D pixels and measurements unchanged")


if __name__ == "__main__":
    main()
